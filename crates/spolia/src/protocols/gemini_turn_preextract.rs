//! Per-turn `Content` and `Part` pre-extractor for Google Gemini `generateContent` payloads.
//!
//! Dissects `thought`/`thoughtSignature`, `functionCall`, `functionResponse` (including multimodal
//! `.parts`), `executableCode`, `codeExecutionResult`, `inlineData`, `fileData`, and inline prose.

use serde_json::Value;

use crate::media::slot::{ObjectSlot, ValueSlot};
use crate::protocols::anthropic_media::{ExtractedBlockBody, MediaExtractEnv};
use crate::protocols::gemini_media::{
    get_camel_or_snake, push_gemini_file_data_part, push_gemini_inline_data_part,
};
use crate::protocols::gemini_parts::{
    GeminiTurnEvent, PreparedGeminiContent, extract_function_response_body,
    extract_plain_part_into, extract_plain_slot_into, extract_response_struct_error_hint,
    infer_gemini_role, measure_thought_sig_chars,
};
use crate::registry::protocol::JsonObject;
use crate::tools::json_repair::{
    parse_tool_arguments_from_slot, parse_tool_arguments_once, value_to_trimmed_string,
};
use crate::tools::linkage::{AssistantCallEntry, CausalStep, RegisterToolCall, ToolCallRegistry};
use crate::tools::linkage_emit::extract_wire_error_hint;
use crate::tools::preextract::{
    ExpandableProseTurn, InlineAssistantEventAdapter, estimate_char_div4_tokens,
    expand_inline_thought_and_xml_calls,
};
use crate::types::json_util::{first_non_empty_str, format_bounded_json};
use crate::types::media_scope::MediaElideScope;
use crate::types::{ChunkBody, MediaSlotCounter, ModalityWeights, WireRole};

pub(crate) struct TurnPreExtractCtx<'a> {
    pub(crate) env: &'a MediaExtractEnv<'a>,
    pub(crate) slot_counter: &'a mut MediaSlotCounter,
    pub(crate) registry: &'a mut ToolCallRegistry,
    pub(crate) causal_step: &'a mut CausalStep,
}

fn flush_gemini_body(
    is_model: bool,
    turn_step: CausalStep,
    body: &mut ExtractedBlockBody,
    sig_tokens: &mut u64,
    locator: String,
    scope: MediaElideScope<'_>,
    events: &mut Vec<GeminiTurnEvent>,
) {
    let extra_sig = std::mem::take(sig_tokens);
    if body.is_empty() && extra_sig == 0 {
        return;
    }
    let extracted = std::mem::take(body).into_body_parts(scope);
    if is_model {
        events.push(GeminiTurnEvent::ModelText {
            content: extracted.content,
            precomputed_span_id: extracted.precomputed_span_id,
            sig_tokens: extra_sig,
            weights: extracted.modality_weights,
            media: extracted.media,
            hash_override: extracted.hash_override,
            locator,
        });
    } else {
        events.push(GeminiTurnEvent::UserSegment {
            turn_step,
            content: extracted.content,
            precomputed_span_id: extracted.precomputed_span_id,
            weights: extracted.modality_weights,
            media: extracted.media,
            hash_override: extracted.hash_override,
            locator,
        });
    }
}

fn build_function_response_event(
    p_slot: ObjectSlot<'_>,
    is_model: bool,
    turn_step: CausalStep,
    part_loc: String,
    ctx: &mut TurnPreExtractCtx<'_>,
) -> GeminiTurnEvent {
    let (call_id, fallback_name, wire_error_hint) = {
        let fr_ref = get_camel_or_snake(p_slot.as_ref(), "functionResponse", "function_response")
            .and_then(Value::as_object);
        let call_id = fr_ref
            .and_then(|fr| first_non_empty_str(fr, &["id", "call_id"]))
            .map(str::to_string);
        let fallback_name = fr_ref
            .map(|fr| value_to_trimmed_string(fr.get("name")))
            .filter(|s| !s.is_empty());
        let hint = fr_ref.and_then(|fr| {
            extract_wire_error_hint(fr).or_else(|| {
                fr.get("response")
                    .and_then(Value::as_object)
                    .and_then(extract_response_struct_error_hint)
            })
        });
        (call_id, fallback_name, hint)
    };

    let mut fr_media = ExtractedBlockBody::default();
    let (mut content, mut precomputed_span_id, mut compact) = if let Some(mut fr_slot) =
        p_slot.get_camel_or_snake_object_slot("functionResponse", "function_response")
    {
        let res = extract_function_response_body(&mut fr_slot, ctx.env.scope);
        for np in fr_slot.get_array_slots("parts") {
            extract_plain_slot_into(np, 1, ctx.env, ctx.slot_counter, &mut fr_media);
        }
        res
    } else {
        (ChunkBody::default(), None, None)
    };

    let nested = fr_media.into_body_parts(ctx.env.scope);
    let nested_text = nested.content.into_text();
    let mut hash_override = None;
    if !nested_text.is_empty() {
        let base_text = content.into_text();
        if let Some(en_nested) = nested.hash_override {
            hash_override = Some(if base_text.is_empty() {
                en_nested
            } else {
                format!("{base_text}\n{en_nested}")
            });
        }
        let combined = if base_text.is_empty() {
            nested_text
        } else {
            format!("{base_text}\n{nested_text}")
        };
        content = ChunkBody::Text(combined);
        precomputed_span_id = None;
        compact = None;
    }

    let result_step = if is_model {
        ctx.causal_step.next()
    } else {
        turn_step
    };
    GeminiTurnEvent::ToolResult {
        causal_step: result_step,
        call_id,
        fallback_name,
        content,
        precomputed_span_id,
        compact_token_text: compact,
        weights: nested.modality_weights,
        media: nested.media,
        hash_override,
        locator: part_loc,
        wire_error_hint,
        allow_file_promotion: true,
    }
}

struct GeminiInlineAdapter;

impl InlineAssistantEventAdapter<GeminiTurnEvent> for GeminiInlineAdapter {
    type Meta = u64;

    fn into_prose(ev: GeminiTurnEvent) -> Result<ExpandableProseTurn<Self::Meta>, GeminiTurnEvent> {
        match ev {
            GeminiTurnEvent::ModelText {
                content,
                precomputed_span_id,
                sig_tokens,
                weights,
                media,
                hash_override,
                locator,
            } => Ok(ExpandableProseTurn {
                content,
                precomputed_span_id,
                weights,
                media,
                hash_override,
                locator,
                meta: sig_tokens,
            }),
            other => Err(other),
        }
    }

    fn make_thinking(text: String, locator: String) -> GeminiTurnEvent {
        GeminiTurnEvent::Thinking {
            text,
            sig_tokens: 0,
            locator,
        }
    }

    fn make_prose(turn: ExpandableProseTurn<Self::Meta>, carry_meta: bool) -> GeminiTurnEvent {
        GeminiTurnEvent::ModelText {
            content: turn.content,
            precomputed_span_id: turn.precomputed_span_id,
            sig_tokens: if carry_meta { turn.meta } else { 0 },
            weights: turn.weights,
            media: turn.media,
            hash_override: turn.hash_override,
            locator: turn.locator,
        }
    }

    fn make_tool_call(
        call_entry: AssistantCallEntry,
        locator: String,
        meta: Option<Self::Meta>,
    ) -> GeminiTurnEvent {
        GeminiTurnEvent::FunctionCall {
            call_entry,
            sig_tokens: meta.unwrap_or(0),
            locator,
        }
    }
}

fn build_function_call_event(
    mut fc_slot: ObjectSlot<'_>,
    content_idx: usize,
    part_idx: usize,
    turn_step: CausalStep,
    sig_chars: usize,
    part_loc: String,
    registry: &mut ToolCallRegistry,
) -> GeminiTurnEvent {
    let valid_id = first_non_empty_str(fc_slot.as_ref(), &["id", "call_id"]).map(str::to_string);
    let raw_name = value_to_trimmed_string(fc_slot.as_ref().get("name"));
    let call_name = if raw_name.is_empty() {
        "unknown_tool".to_string()
    } else {
        raw_name.clone()
    };
    let parsed_args =
        parse_tool_arguments_from_slot(&mut fc_slot, &["args", "arguments", "input"], false)
            .unwrap_or_else(|| parse_tool_arguments_once(None));
    let link_id = valid_id
        .clone()
        .unwrap_or_else(|| format!("functionCall@contents[{content_idx}][{part_idx}]"));
    registry.register_call(RegisterToolCall {
        raw_name: &raw_name,
        parsed_args: &parsed_args,
        link_id: link_id.clone(),
        call_id: valid_id.clone(),
        causal_step: turn_step,
        is_xml: false,
        resolve_files: true,
    });
    GeminiTurnEvent::FunctionCall {
        call_entry: AssistantCallEntry {
            call_id: valid_id,
            name: call_name,
            parsed_args,
            link_id: Some(link_id),
            raw_token_text: None,
        },
        sig_tokens: estimate_char_div4_tokens(sig_chars),
        locator: part_loc,
    }
}

fn build_executable_code_event(
    mut part_slot: ObjectSlot<'_>,
    content_idx: usize,
    part_idx: usize,
    turn_step: CausalStep,
    sig_chars: usize,
    part_loc: String,
    registry: &mut ToolCallRegistry,
) -> GeminiTurnEvent {
    let parsed_args = parse_tool_arguments_from_slot(
        &mut part_slot,
        &["executableCode", "executable_code"],
        false,
    )
    .unwrap_or_else(|| parse_tool_arguments_once(None));
    let link_id = format!("code_execution@contents[{content_idx}][{part_idx}]");
    registry.register_call(RegisterToolCall {
        raw_name: "code_execution",
        parsed_args: &parsed_args,
        link_id: link_id.clone(),
        call_id: None,
        causal_step: turn_step,
        is_xml: false,
        resolve_files: false,
    });
    GeminiTurnEvent::FunctionCall {
        call_entry: AssistantCallEntry {
            call_id: None,
            name: "code_execution".to_string(),
            parsed_args,
            link_id: Some(link_id),
            raw_token_text: None,
        },
        sig_tokens: estimate_char_div4_tokens(sig_chars),
        locator: part_loc,
    }
}

fn build_code_exec_result_event(
    cer: &JsonObject,
    part_loc: String,
    causal_step: &mut CausalStep,
) -> GeminiTurnEvent {
    let outcome = value_to_trimmed_string(cer.get("outcome")).to_ascii_uppercase();
    let wire_error_hint = match outcome.as_str() {
        "OUTCOME_FAILED" | "OUTCOME_DEADLINE_EXCEEDED" => Some(true),
        "OUTCOME_OK" => Some(false),
        _ => None,
    };
    let output_text = cer
        .get("output")
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format_bounded_json(&Value::Object(cer.clone())));
    GeminiTurnEvent::ToolResult {
        causal_step: causal_step.next(),
        call_id: None,
        fallback_name: Some("code_execution".to_string()),
        content: ChunkBody::Text(output_text),
        precomputed_span_id: None,
        compact_token_text: None,
        weights: ModalityWeights::default(),
        media: Vec::new(),
        hash_override: None,
        locator: part_loc,
        wire_error_hint,
        allow_file_promotion: false,
    }
}

struct GeminiTurnAcc {
    is_model: bool,
    turn_step: CausalStep,
    base_locator: String,
    body: ExtractedBlockBody,
    pending_sig: u64,
    events: Vec<GeminiTurnEvent>,
    has_structured_tool_use: bool,
    has_structured_thinking: bool,
}

impl GeminiTurnAcc {
    fn flush_base(&mut self, scope: MediaElideScope<'_>) {
        flush_gemini_body(
            self.is_model,
            self.turn_step,
            &mut self.body,
            &mut self.pending_sig,
            self.base_locator.clone(),
            scope,
            &mut self.events,
        );
    }

    fn process_part(
        &mut self,
        content_idx: usize,
        part_idx: usize,
        part_slot: ValueSlot<'_>,
        ctx: &mut TurnPreExtractCtx<'_>,
    ) {
        let part_loc = format!("contents[{content_idx}].parts[{part_idx}]");
        let mut p_slot = match part_slot.into_object() {
            Ok(obj) => obj,
            Err(other) => {
                extract_plain_slot_into(other, 0, ctx.env, ctx.slot_counter, &mut self.body);
                return;
            }
        };

        if get_camel_or_snake(p_slot.as_ref(), "functionResponse", "function_response")
            .is_some_and(Value::is_object)
        {
            self.flush_base(ctx.env.scope);
            self.events.push(build_function_response_event(
                p_slot,
                self.is_model,
                self.turn_step,
                part_loc,
                ctx,
            ));
            return;
        }
        if get_camel_or_snake(p_slot.as_ref(), "inlineData", "inline_data")
            .is_some_and(Value::is_object)
        {
            push_gemini_inline_data_part(p_slot, ctx.env, ctx.slot_counter, &mut self.body);
            return;
        }
        if get_camel_or_snake(p_slot.as_ref(), "fileData", "file_data")
            .is_some_and(Value::is_object)
        {
            push_gemini_file_data_part(p_slot.as_ref(), ctx.env, &mut self.body);
            return;
        }

        let sig_chars = measure_thought_sig_chars(p_slot.as_ref(), ctx.env.scope);
        if p_slot.as_ref().get("thought").and_then(Value::as_bool) == Some(true) {
            self.flush_base(ctx.env.scope);
            self.has_structured_thinking = true;
            let text = p_slot.take_non_empty_str(&["text"]).unwrap_or_default();
            if !text.is_empty() {
                self.events.push(GeminiTurnEvent::Thinking {
                    text,
                    sig_tokens: estimate_char_div4_tokens(sig_chars),
                    locator: part_loc,
                });
            } else if sig_chars > 0 {
                self.events.push(GeminiTurnEvent::EncryptedReasoning {
                    enc_chars: sig_chars,
                    locator: part_loc,
                });
            }
            return;
        }

        if get_camel_or_snake(p_slot.as_ref(), "functionCall", "function_call")
            .is_some_and(Value::is_object)
        {
            self.flush_base(ctx.env.scope);
            self.has_structured_tool_use = true;
            if let Some(fc_slot) =
                p_slot.get_camel_or_snake_object_slot("functionCall", "function_call")
            {
                self.events.push(build_function_call_event(
                    fc_slot,
                    content_idx,
                    part_idx,
                    self.turn_step,
                    sig_chars,
                    part_loc,
                    ctx.registry,
                ));
            }
            return;
        }

        if get_camel_or_snake(p_slot.as_ref(), "executableCode", "executable_code")
            .is_some_and(Value::is_object)
        {
            self.flush_base(ctx.env.scope);
            self.has_structured_tool_use = true;
            self.events.push(build_executable_code_event(
                p_slot,
                content_idx,
                part_idx,
                self.turn_step,
                sig_chars,
                part_loc,
                ctx.registry,
            ));
            return;
        }

        if let Some(cer) = get_camel_or_snake(
            p_slot.as_ref(),
            "codeExecutionResult",
            "code_execution_result",
        )
        .and_then(Value::as_object)
        {
            self.flush_base(ctx.env.scope);
            self.events
                .push(build_code_exec_result_event(cer, part_loc, ctx.causal_step));
            return;
        }

        if let Some(text) = p_slot.take_non_empty_str(&["text"]) {
            self.body.text.push_text(text);
            self.pending_sig += estimate_char_div4_tokens(sig_chars);
        } else if sig_chars > 0 {
            self.flush_base(ctx.env.scope);
            self.has_structured_thinking = true;
            self.events.push(GeminiTurnEvent::EncryptedReasoning {
                enc_chars: sig_chars,
                locator: part_loc,
            });
        } else {
            extract_plain_part_into(p_slot, 0, ctx.env, ctx.slot_counter, &mut self.body);
        }
    }
}

pub(crate) fn preextract_single_content(
    content_idx: usize,
    content_slot: ValueSlot<'_>,
    ctx: &mut TurnPreExtractCtx<'_>,
) -> PreparedGeminiContent {
    let base_locator = format!("contents[{content_idx}]");
    let turn_step = ctx.causal_step.next();
    let obj_slot = match content_slot.into_object() {
        Ok(obj) => obj,
        Err(other) => {
            let mut acc = ExtractedBlockBody::default();
            extract_plain_slot_into(other, 0, ctx.env, ctx.slot_counter, &mut acc);
            let mut events = Vec::new();
            let mut sig = 0u64;
            flush_gemini_body(
                false,
                turn_step,
                &mut acc,
                &mut sig,
                base_locator,
                ctx.env.scope,
                &mut events,
            );
            return PreparedGeminiContent {
                content_idx,
                role: WireRole::User,
                events,
            };
        }
    };

    let role = infer_gemini_role(obj_slot.as_ref());
    let is_model = role.is_assistant_or_model();
    if is_model {
        ctx.registry.record_assistant_step(turn_step);
    }

    if !obj_slot.as_ref().get("parts").is_some_and(Value::is_array) {
        let mut acc = ExtractedBlockBody::default();
        extract_plain_part_into(obj_slot, 0, ctx.env, ctx.slot_counter, &mut acc);
        let mut events = Vec::new();
        let mut sig = 0u64;
        flush_gemini_body(
            is_model,
            turn_step,
            &mut acc,
            &mut sig,
            base_locator,
            ctx.env.scope,
            &mut events,
        );
        return PreparedGeminiContent {
            content_idx,
            role,
            events,
        };
    }

    let mut turn_acc = GeminiTurnAcc {
        is_model,
        turn_step,
        base_locator,
        body: ExtractedBlockBody::default(),
        pending_sig: 0,
        events: Vec::new(),
        has_structured_tool_use: false,
        has_structured_thinking: false,
    };
    for (part_idx, part_slot) in obj_slot.get_array_slots("parts").into_iter().enumerate() {
        turn_acc.process_part(content_idx, part_idx, part_slot, ctx);
    }
    turn_acc.flush_base(ctx.env.scope);

    let mut events = turn_acc.events;
    if is_model && (!turn_acc.has_structured_tool_use || !turn_acc.has_structured_thinking) {
        events = expand_inline_thought_and_xml_calls::<_, GeminiInlineAdapter>(
            &format!("tool_call@contents[{content_idx}]"),
            turn_step,
            events,
            turn_acc.has_structured_tool_use,
            turn_acc.has_structured_thinking,
            ctx.registry,
        );
    }

    PreparedGeminiContent {
        content_idx,
        role,
        events,
    }
}
