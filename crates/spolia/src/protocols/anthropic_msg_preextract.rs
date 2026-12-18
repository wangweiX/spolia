//! Per-message block pre-extractor for Anthropic Messages `user`, `assistant`, and tool blocks.
//!
//! Splits thinking, tool_use/server_tool_use/mcp_tool_use, tool_result, compaction, and
//! `cache_control`-bounded prose runs while maintaining causal step ordering in `ToolCallRegistry`.

use serde_json::Value;

use crate::media::slot::ObjectSlot;
use crate::protocols::anthropic_blocks::{AnthropicMsgEvent, PreparedAnthropicMessage};
use crate::protocols::anthropic_media::{ExtractedBlockBody, MediaExtractEnv};
use crate::protocols::anthropic_media_extract::{
    extract_content_block_into, extract_content_slot_into,
};
use crate::protocols::detect::is_anthropic_server_tool_result_type;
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
use crate::types::json_util::first_non_empty_str;
use crate::types::media_scope::MediaElideScope;
use crate::types::request_config::parse_cache_control;
use crate::types::{ChunkCacheBreakpoint, MediaSlotCounter, WireRole, count_utf8_chars};

fn detect_server_tool_result_error(obj: &JsonObject) -> Option<bool> {
    if let Some(hint) = extract_wire_error_hint(obj) {
        return Some(hint);
    }
    if let Some(content_obj) = obj.get("content").and_then(Value::as_object) {
        if content_obj
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| {
                let b = t.trim().as_bytes();
                b.len() >= 6 && b[b.len() - 6..].eq_ignore_ascii_case(b"_error")
            })
            || content_obj
                .get("error_code")
                .is_some_and(|v| !v.is_null() && v.as_str() != Some(""))
        {
            return Some(true);
        }
        if let Some(hint) = extract_wire_error_hint(content_obj) {
            return Some(hint);
        }
    }
    None
}

fn canonical_mcp_tool_name(obj: &JsonObject) -> String {
    let raw_name = value_to_trimmed_string(obj.get("name"));
    let server = value_to_trimmed_string(obj.get("server_name"));
    if !server.is_empty() && !raw_name.is_empty() && !raw_name.starts_with("mcp__") {
        format!("mcp__{server}__{raw_name}")
    } else if !raw_name.is_empty() {
        raw_name
    } else if !server.is_empty() {
        server
    } else {
        "mcp_tool".to_string()
    }
}

fn flush_role_body(
    is_assistant: bool,
    turn_step: CausalStep,
    body: &mut ExtractedBlockBody,
    locator: String,
    cache_breakpoint: Option<ChunkCacheBreakpoint>,
    scope: MediaElideScope<'_>,
    events: &mut Vec<AnthropicMsgEvent>,
) {
    if body.is_empty() && cache_breakpoint.is_none() {
        return;
    }
    let extracted = std::mem::take(body).into_body_parts(scope);
    if is_assistant {
        events.push(AnthropicMsgEvent::AssistantText {
            content: extracted.content,
            precomputed_span_id: extracted.precomputed_span_id,
            weights: extracted.modality_weights,
            media: extracted.media,
            hash_override: extracted.hash_override,
            locator,
            cache_breakpoint,
        });
    } else {
        events.push(AnthropicMsgEvent::UserSegment {
            turn_step,
            content: extracted.content,
            precomputed_span_id: extracted.precomputed_span_id,
            weights: extracted.modality_weights,
            media: extracted.media,
            hash_override: extracted.hash_override,
            locator,
            cache_breakpoint,
        });
    }
}

pub(crate) struct MessagePreExtractCtx<'a> {
    pub(crate) env: &'a MediaExtractEnv<'a>,
    pub(crate) slot_counter: &'a mut MediaSlotCounter,
    pub(crate) registry: &'a mut ToolCallRegistry,
    pub(crate) causal_step: &'a mut CausalStep,
}

struct AnthropicInlineAdapter;

impl InlineAssistantEventAdapter<AnthropicMsgEvent> for AnthropicInlineAdapter {
    type Meta = Option<ChunkCacheBreakpoint>;

    fn into_prose(
        ev: AnthropicMsgEvent,
    ) -> Result<ExpandableProseTurn<Self::Meta>, AnthropicMsgEvent> {
        match ev {
            AnthropicMsgEvent::AssistantText {
                content,
                precomputed_span_id,
                weights,
                media,
                hash_override,
                locator,
                cache_breakpoint,
            } => Ok(ExpandableProseTurn {
                content,
                precomputed_span_id,
                weights,
                media,
                hash_override,
                locator,
                meta: cache_breakpoint,
            }),
            other => Err(other),
        }
    }

    fn make_thinking(text: String, locator: String) -> AnthropicMsgEvent {
        AnthropicMsgEvent::Thinking {
            text,
            sig_tokens: 0,
            locator,
            cache_breakpoint: None,
        }
    }

    fn make_prose(turn: ExpandableProseTurn<Self::Meta>, carry_meta: bool) -> AnthropicMsgEvent {
        AnthropicMsgEvent::AssistantText {
            content: turn.content,
            precomputed_span_id: turn.precomputed_span_id,
            weights: turn.weights,
            media: turn.media,
            hash_override: turn.hash_override,
            locator: turn.locator,
            cache_breakpoint: carry_meta.then_some(turn.meta).flatten(),
        }
    }

    fn make_tool_call(
        call_entry: AssistantCallEntry,
        locator: String,
        meta: Option<Self::Meta>,
    ) -> AnthropicMsgEvent {
        AnthropicMsgEvent::ToolUse {
            call_entry,
            locator,
            cache_breakpoint: meta.flatten(),
        }
    }
}

struct AnthropicTurnAcc {
    msg_idx: usize,
    is_assistant: bool,
    turn_step: CausalStep,
    base_locator: String,
    body: ExtractedBlockBody,
    events: Vec<AnthropicMsgEvent>,
    has_structured_tool_use: bool,
    has_structured_thinking: bool,
}

impl AnthropicTurnAcc {
    fn flush(
        &mut self,
        locator: String,
        bp: Option<ChunkCacheBreakpoint>,
        scope: MediaElideScope<'_>,
    ) {
        flush_role_body(
            self.is_assistant,
            self.turn_step,
            &mut self.body,
            locator,
            bp,
            scope,
            &mut self.events,
        );
    }

    fn flush_base(&mut self, scope: MediaElideScope<'_>) {
        let loc = self.base_locator.clone();
        self.flush(loc, None, scope);
    }

    fn handle_tool_result(
        &mut self,
        obj_slot: ObjectSlot<'_>,
        btype: &str,
        block_loc: String,
        bp: Option<ChunkCacheBreakpoint>,
        ctx: &mut MessagePreExtractCtx<'_>,
    ) {
        self.flush_base(ctx.env.scope);
        let res_step = if self.is_assistant {
            ctx.causal_step.next()
        } else {
            self.turn_step
        };
        let call_id =
            first_non_empty_str(obj_slot.as_ref(), &["tool_use_id", "call_id"]).map(str::to_string);
        let wire_error_hint = if is_anthropic_server_tool_result_type(btype) {
            detect_server_tool_result_error(obj_slot.as_ref())
        } else {
            extract_wire_error_hint(obj_slot.as_ref())
        };
        let fallback_name =
            (btype != "tool_result").then(|| btype.trim_end_matches("_tool_result").to_string());
        let mut res_acc = ExtractedBlockBody::default();
        if let Some(content_slot) = obj_slot.get_slot("content") {
            extract_content_slot_into(content_slot, 1, ctx.env, ctx.slot_counter, &mut res_acc);
        }
        let extracted = res_acc.into_body_parts(ctx.env.scope);
        self.events.push(AnthropicMsgEvent::ToolResult {
            causal_step: res_step,
            call_id,
            fallback_name,
            content: extracted.content,
            precomputed_span_id: extracted.precomputed_span_id,
            weights: extracted.modality_weights,
            media: extracted.media,
            hash_override: extracted.hash_override,
            locator: block_loc,
            wire_error_hint,
            allow_file_promotion: btype == "tool_result",
            cache_breakpoint: bp,
        });
    }

    fn handle_tool_use(
        &mut self,
        block_idx: usize,
        mut obj_slot: ObjectSlot<'_>,
        btype: &str,
        block_loc: String,
        bp: Option<ChunkCacheBreakpoint>,
        ctx: &mut MessagePreExtractCtx<'_>,
    ) {
        self.flush_base(ctx.env.scope);
        self.has_structured_tool_use = true;
        let (valid_id, raw_name) = {
            let obj = obj_slot.as_ref();
            let valid_id = first_non_empty_str(obj, &["id", "call_id"]).map(str::to_string);
            let raw_name = if btype == "mcp_tool_use" {
                canonical_mcp_tool_name(obj)
            } else {
                value_to_trimmed_string(obj.get("name"))
            };
            (valid_id, raw_name)
        };
        let call_name = if raw_name.is_empty() {
            "unknown_tool".to_string()
        } else {
            raw_name.clone()
        };
        let parsed_args =
            parse_tool_arguments_from_slot(&mut obj_slot, &["input", "arguments"], false)
                .unwrap_or_else(|| parse_tool_arguments_once(None));
        let link_id = valid_id
            .clone()
            .unwrap_or_else(|| format!("{btype}@messages[{}][{block_idx}]", self.msg_idx));
        ctx.registry.register_call(RegisterToolCall {
            raw_name: &raw_name,
            parsed_args: &parsed_args,
            link_id: link_id.clone(),
            call_id: valid_id.clone(),
            causal_step: self.turn_step,
            is_xml: false,
            resolve_files: btype == "tool_use",
        });
        self.events.push(AnthropicMsgEvent::ToolUse {
            call_entry: AssistantCallEntry {
                call_id: valid_id,
                name: call_name,
                parsed_args,
                link_id: Some(link_id),
                raw_token_text: None,
            },
            locator: block_loc,
            cache_breakpoint: bp,
        });
    }

    fn process_block(
        &mut self,
        msg_idx: usize,
        block_idx: usize,
        mut obj_slot: ObjectSlot<'_>,
        ctx: &mut MessagePreExtractCtx<'_>,
    ) {
        let block_loc = format!("messages[{msg_idx}].content[{block_idx}]");
        let bp = parse_cache_control(obj_slot.as_ref().get("cache_control"));
        let btype = obj_slot
            .as_ref()
            .get("type")
            .and_then(Value::as_str)
            .map_or("", str::trim)
            .to_ascii_lowercase();

        if btype == "tool_result"
            || btype == "mcp_tool_result"
            || is_anthropic_server_tool_result_type(&btype)
        {
            self.handle_tool_result(obj_slot, &btype, block_loc, bp, ctx);
            return;
        }
        if btype == "thinking" {
            self.flush_base(ctx.env.scope);
            self.has_structured_thinking = true;
            let sig_chars = obj_slot
                .as_ref()
                .get("signature")
                .and_then(Value::as_str)
                .map_or(0, count_utf8_chars);
            let text = obj_slot
                .take_non_empty_str(&["thinking", "text"])
                .unwrap_or_default();
            if !text.is_empty() || sig_chars > 0 {
                self.events.push(AnthropicMsgEvent::Thinking {
                    text,
                    sig_tokens: estimate_char_div4_tokens(sig_chars),
                    locator: block_loc,
                    cache_breakpoint: bp,
                });
            }
            return;
        }
        if btype == "redacted_thinking" {
            self.flush_base(ctx.env.scope);
            self.has_structured_thinking = true;
            let enc_chars = obj_slot
                .as_ref()
                .get("data")
                .and_then(Value::as_str)
                .map_or(0, |s| {
                    ctx.env
                        .scope
                        .precomputed_chars(s)
                        .unwrap_or_else(|| count_utf8_chars(s))
                });
            if enc_chars > 0 {
                self.events.push(AnthropicMsgEvent::RedactedThinking {
                    enc_chars,
                    locator: block_loc,
                    cache_breakpoint: bp,
                });
            }
            return;
        }
        if matches!(
            btype.as_str(),
            "tool_use" | "server_tool_use" | "mcp_tool_use"
        ) {
            self.handle_tool_use(block_idx, obj_slot, &btype, block_loc, bp, ctx);
            return;
        }
        if btype == "compaction" {
            self.flush_base(ctx.env.scope);
            let text = obj_slot
                .take_non_empty_str(&["content", "summary", "text"])
                .unwrap_or_default();
            if !text.trim().is_empty() {
                self.events.push(AnthropicMsgEvent::Compaction {
                    text,
                    locator: block_loc,
                    cache_breakpoint: bp,
                });
            }
            return;
        }

        extract_content_block_into(obj_slot, 0, ctx.env, ctx.slot_counter, &mut self.body);
        if bp.is_some() {
            self.flush(block_loc, bp, ctx.env.scope);
        }
    }
}

pub(crate) fn preextract_single_message(
    msg_idx: usize,
    msg_slot: ObjectSlot<'_>,
    ctx: &mut MessagePreExtractCtx<'_>,
) -> PreparedAnthropicMessage {
    let role = WireRole::from_json(msg_slot.as_ref().get("role"));
    let is_assistant = role == WireRole::Assistant;
    let msg_cache_control = parse_cache_control(msg_slot.as_ref().get("cache_control"));
    let turn_step = ctx.causal_step.next();
    if is_assistant {
        ctx.registry.record_assistant_step(turn_step);
    }

    let mut turn_acc = AnthropicTurnAcc {
        msg_idx,
        is_assistant,
        turn_step,
        base_locator: format!("messages[{msg_idx}]"),
        body: ExtractedBlockBody::default(),
        events: Vec::new(),
        has_structured_tool_use: false,
        has_structured_thinking: false,
    };

    if !msg_slot
        .as_ref()
        .get("content")
        .is_some_and(Value::is_array)
    {
        if let Some(content_slot) = msg_slot.get_slot("content") {
            extract_content_slot_into(
                content_slot,
                0,
                ctx.env,
                ctx.slot_counter,
                &mut turn_acc.body,
            );
        }
        turn_acc.flush_base(ctx.env.scope);
    } else {
        for (block_idx, block_slot) in msg_slot.get_array_slots("content").into_iter().enumerate() {
            match block_slot.into_object() {
                Ok(obj) => turn_acc.process_block(msg_idx, block_idx, obj, ctx),
                Err(other) => extract_content_slot_into(
                    other,
                    0,
                    ctx.env,
                    ctx.slot_counter,
                    &mut turn_acc.body,
                ),
            }
        }
        turn_acc.flush_base(ctx.env.scope);
    }

    let mut events = turn_acc.events;
    if is_assistant && (!turn_acc.has_structured_tool_use || !turn_acc.has_structured_thinking) {
        events = expand_inline_thought_and_xml_calls::<_, AnthropicInlineAdapter>(
            &format!("tool_call@messages[{msg_idx}]"),
            turn_step,
            events,
            turn_acc.has_structured_tool_use,
            turn_acc.has_structured_thinking,
            ctx.registry,
        );
    }

    PreparedAnthropicMessage {
        msg_idx,
        role,
        msg_cache_control,
        events,
    }
}
