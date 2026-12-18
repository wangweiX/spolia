//! Per-item dispatch for single-pass OpenAI Responses API pre-extraction.
//!
//! Produces typed [`PreExtractedResponsesItem`] records without mutating state machine internals,
//! keeping item extraction decoupled and strictly unidirectional below `responses_preextract`.

use serde_json::Value;

use crate::media::elide_dom::parse_elided_media_token;
use crate::media::slot::{ObjectSlot, ValueSlot};
use crate::media::source::CONTENT_PART_TYPES;
use crate::media::weights::{extract_content_body_slot, extract_generated_image_media_slot};
use crate::media::weights_parts::extract_assistant_audio_owned_scoped;
use crate::protocols::responses_items::{
    PreparedMediaOutput, PreparedReasoningItem, RESPONSES_TOOL_CALL_TYPES,
    RESPONSES_TOOL_OUTPUT_TYPES, classify_item_type, extract_reasoning_item, mcp_display_name,
    parse_call_args_slot, resolve_call_name, resolve_message_role,
};
use crate::registry::protocol::{ExtractContext, JsonObject};
use crate::tools::definitions::is_tool_only_system_message;
use crate::tools::json_repair::{parse_tool_arguments_from_slot, parse_tool_arguments_once};
use crate::tools::linkage::{AssistantCallEntry, CausalStep, RegisterToolCall, ToolCallRegistry};
use crate::tools::preextract::{
    AssistantPreExtractInput, PreExtractedMessage, finalize_assistant_preextraction_scoped,
    finalize_assistant_preextraction_with_audio,
};
use crate::tools::xml_defs::extract_xml_tools_with_override;
use crate::types::json_util::first_non_empty_str;
use crate::types::{ChunkBody, MediaSlotCounter, WireRole};

/// Typed pre-extraction result emitted for one `input[idx]` element.
pub(super) enum PreExtractedResponsesItem {
    Message(PreExtractedMessage),
    Reasoning(PreparedReasoningItem),
    ToolCall(AssistantCallEntry),
    MediaOutput(PreparedMediaOutput),
}

/// Shared mutable collaborators passed across per-item Responses pre-extractors.
pub(super) struct ItemPreExtractCtx<'a, 'b> {
    pub(super) model_name: &'a str,
    pub(super) ctx: &'a ExtractContext<'a>,
    pub(super) slot_counter: &'b mut MediaSlotCounter,
    pub(super) registry: &'b mut ToolCallRegistry,
    pub(super) extra_tools: &'b mut Vec<Value>,
}

fn collect_object_tools(item: &JsonObject, extra_tools: &mut Vec<Value>) {
    if let Some(arr) = item.get("tools").and_then(Value::as_array) {
        for t in arr {
            if t.is_object() {
                extra_tools.push(t.clone());
            }
        }
    }
}

fn extract_media_output_slot(
    field_slot: Option<ValueSlot<'_>>,
    ic: &mut ItemPreExtractCtx<'_, '_>,
) -> PreparedMediaOutput {
    let extracted = extract_content_body_slot(
        field_slot,
        ic.model_name,
        ic.ctx.vision_registry,
        Some(ic.slot_counter),
        ic.ctx.locale,
        ic.ctx.elide_scope(),
    );
    PreparedMediaOutput {
        content: extracted.content,
        precomputed_span_id: extracted.precomputed_span_id,
        modality_weights: extracted.modality_weights,
        media: extracted.media,
        hash_override: extracted.hash_override,
        fallback_chars: None,
    }
}

fn preextract_message_item(
    idx: usize,
    mut slot: ValueSlot<'_>,
    item_type: &str,
    ic: &mut ItemPreExtractCtx<'_, '_>,
) -> Option<PreExtractedMessage> {
    let item = slot.as_object()?;
    collect_object_tools(item, ic.extra_tools);
    if item_type == "message" && is_tool_only_system_message(item) {
        return None;
    }
    let role = resolve_message_role(item, item_type);
    let scope = ic.ctx.elide_scope();
    let extracted = extract_content_body_slot(
        slot.get_field_slot_mut("content"),
        ic.model_name,
        ic.ctx.vision_registry,
        Some(ic.slot_counter),
        ic.ctx.locale,
        scope,
    );
    if role.is_system_or_developer() {
        let (cleaned, cleaned_ov, found_tools) =
            extract_xml_tools_with_override(extracted.content.into_text(), extracted.hash_override);
        let kept_span_id = found_tools
            .is_empty()
            .then_some(extracted.precomputed_span_id)
            .flatten();
        if !found_tools.is_empty() {
            ic.extra_tools.extend(found_tools);
        }
        return Some(PreExtractedMessage {
            msg_idx: idx,
            role,
            content: ChunkBody::Text(cleaned),
            precomputed_span_id: kept_span_id,
            modality_weights: extracted.modality_weights,
            media: extracted.media,
            reasoning_text: String::new(),
            sealed_tokens: 0,
            hash_override: cleaned_ov,
        });
    }
    if role != WireRole::Assistant {
        return Some(PreExtractedMessage {
            msg_idx: idx,
            role,
            content: extracted.content,
            precomputed_span_id: extracted.precomputed_span_id,
            modality_weights: extracted.modality_weights,
            media: extracted.media,
            reasoning_text: String::new(),
            sealed_tokens: 0,
            hash_override: extracted.hash_override,
        });
    }

    let pre_audio = match &mut slot {
        ValueSlot::Owned(v) => Some(extract_assistant_audio_owned_scoped(
            v.as_object_mut().and_then(|o| o.get_mut("audio")),
            Some(ic.slot_counter),
            ic.ctx.locale,
            scope,
        )),
        ValueSlot::Borrowed(_) => None,
    };
    let item = slot.as_object()?;
    ic.registry.record_assistant_step(CausalStep::new(idx));
    let pre_input = AssistantPreExtractInput {
        msg: item,
        msg_idx: idx,
        role,
        content: extracted.content,
        precomputed_span_id: extracted.precomputed_span_id,
        modality_weights: extracted.modality_weights,
        media: extracted.media,
        hash_override: extracted.hash_override,
        structured_entries: Vec::new(),
        xml_link_prefix: format!("tool_call@input[{idx}]"),
        locale: ic.ctx.locale,
    };
    let pre = match pre_audio {
        Some(audio) => finalize_assistant_preextraction_with_audio(pre_input, audio, ic.registry),
        None => {
            finalize_assistant_preextraction_scoped(pre_input, ic.slot_counter, ic.registry, scope)
        }
    };
    Some(pre)
}

fn preextract_tool_call_item(
    idx: usize,
    mut item_slot: ObjectSlot<'_>,
    item_type: &str,
    registry: &mut ToolCallRegistry,
) -> AssistantCallEntry {
    let call_id =
        first_non_empty_str(item_slot.as_ref(), &["call_id", "id"]).map(ToString::to_string);
    let call_name = resolve_call_name(item_slot.as_ref(), item_type);
    let parsed_args = parse_call_args_slot(&mut item_slot, item_type);
    let link_id = call_id
        .clone()
        .unwrap_or_else(|| format!("{item_type}@input[{idx}]"));
    registry.record_assistant_step(CausalStep::new(idx));
    registry.register_call(RegisterToolCall {
        raw_name: &call_name,
        parsed_args: &parsed_args,
        link_id: link_id.clone(),
        call_id: call_id.clone(),
        causal_step: CausalStep::new(idx),
        is_xml: false,
        resolve_files: true,
    });
    AssistantCallEntry {
        call_id,
        name: call_name,
        parsed_args,
        link_id: Some(link_id),
        raw_token_text: None,
    }
}

fn preextract_mcp_approval_item(
    idx: usize,
    mut item_slot: ObjectSlot<'_>,
    registry: &mut ToolCallRegistry,
) -> AssistantCallEntry {
    let req_id =
        first_non_empty_str(item_slot.as_ref(), &["id", "call_id"]).map(ToString::to_string);
    let req_name = mcp_display_name(item_slot.as_ref());
    let parsed_args = parse_tool_arguments_from_slot(&mut item_slot, &["arguments"], false)
        .unwrap_or_else(|| parse_tool_arguments_once(None));
    let link_id = req_id
        .clone()
        .unwrap_or_else(|| format!("mcp_approval_request@input[{idx}]"));
    registry.record_assistant_step(CausalStep::new(idx));
    registry.register_call(RegisterToolCall {
        raw_name: &req_name,
        parsed_args: &parsed_args,
        link_id: link_id.clone(),
        call_id: req_id.clone(),
        causal_step: CausalStep::new(idx),
        is_xml: false,
        resolve_files: false,
    });
    AssistantCallEntry {
        call_id: req_id,
        name: req_name,
        parsed_args,
        link_id: Some(link_id),
        raw_token_text: None,
    }
}

fn preextract_image_generation_item(
    mut slot: ValueSlot<'_>,
    ic: &mut ItemPreExtractCtx<'_, '_>,
) -> Option<PreparedMediaOutput> {
    let scope = ic.ctx.elide_scope();
    let obj_slot = match &mut slot {
        ValueSlot::Borrowed(v) => v.as_object().map(ObjectSlot::Borrowed),
        ValueSlot::Owned(v) => v.as_object_mut().map(ObjectSlot::Owned),
    }?;
    let (gen_text, gen_hash_override, gen_mm, gen_media) = extract_generated_image_media_slot(
        obj_slot,
        ic.model_name,
        ic.ctx.vision_registry,
        Some(ic.slot_counter),
        ic.ctx.locale,
        scope,
    );
    let fallback_chars = if gen_text.is_empty() && gen_media.is_empty() {
        slot.as_object()
            .and_then(|o| o.get("result"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(
                |raw_res| match parse_elided_media_token(raw_res, scope.tag) {
                    Some(tok) => tok.original_char_count(),
                    None => scope
                        .precomputed_chars(raw_res)
                        .unwrap_or_else(|| raw_res.chars().count()),
                },
            )
    } else {
        None
    };
    Some(PreparedMediaOutput {
        content: ChunkBody::Text(gen_text),
        precomputed_span_id: None,
        modality_weights: gen_mm,
        media: gen_media,
        hash_override: gen_hash_override,
        fallback_chars,
    })
}

/// Pre-extracts one `input[idx]` element into a typed [`PreExtractedResponsesItem`], updating
/// `ic.registry` and `ic.extra_tools` in chronological order.
pub(super) fn preextract_responses_item(
    idx: usize,
    mut slot: ValueSlot<'_>,
    ic: &mut ItemPreExtractCtx<'_, '_>,
) -> Option<PreExtractedResponsesItem> {
    let item_type = slot.as_object().map(classify_item_type)?;
    match item_type.as_str() {
        "additional_tools" => {
            if let Some(obj) = slot.as_object() {
                collect_object_tools(obj, ic.extra_tools);
            }
            None
        }
        "mcp_list_tools" => {
            ic.extra_tools.push(slot.as_value().clone());
            None
        }
        "message" | "agent_message" => preextract_message_item(idx, slot, &item_type, ic)
            .map(PreExtractedResponsesItem::Message),
        "reasoning" => slot
            .as_object()
            .map(|item| PreExtractedResponsesItem::Reasoning(extract_reasoning_item(item, idx))),
        "code_interpreter_call" => {
            let has_outputs_arr = slot
                .as_object()
                .and_then(|o| o.get("outputs"))
                .is_some_and(Value::is_array);
            has_outputs_arr.then(|| {
                PreExtractedResponsesItem::MediaOutput(extract_media_output_slot(
                    slot.get_field_slot_mut("outputs"),
                    ic,
                ))
            })
        }
        "image_generation_call" => {
            preextract_image_generation_item(slot, ic).map(PreExtractedResponsesItem::MediaOutput)
        }
        "mcp_call" => Some(PreExtractedResponsesItem::MediaOutput(
            extract_media_output_slot(slot.get_field_slot_mut("output"), ic),
        )),
        "mcp_approval_request" => slot.into_object().ok().map(|item_slot| {
            PreExtractedResponsesItem::ToolCall(preextract_mcp_approval_item(
                idx,
                item_slot,
                ic.registry,
            ))
        }),
        t if CONTENT_PART_TYPES.contains(&t) => {
            let extracted = extract_content_body_slot(
                Some(slot),
                ic.model_name,
                ic.ctx.vision_registry,
                Some(ic.slot_counter),
                ic.ctx.locale,
                ic.ctx.elide_scope(),
            );
            Some(PreExtractedResponsesItem::Message(PreExtractedMessage {
                msg_idx: idx,
                role: WireRole::User,
                content: extracted.content,
                precomputed_span_id: extracted.precomputed_span_id,
                modality_weights: extracted.modality_weights,
                media: extracted.media,
                reasoning_text: String::new(),
                sealed_tokens: 0,
                hash_override: extracted.hash_override,
            }))
        }
        t if RESPONSES_TOOL_CALL_TYPES.contains(&t) => slot.into_object().ok().map(|item_slot| {
            PreExtractedResponsesItem::ToolCall(preextract_tool_call_item(
                idx,
                item_slot,
                &item_type,
                ic.registry,
            ))
        }),
        t if RESPONSES_TOOL_OUTPUT_TYPES.contains(&t) => {
            if item_type == "tool_search_output"
                && let Some(obj) = slot.as_object()
            {
                collect_object_tools(obj, ic.extra_tools);
            }
            Some(PreExtractedResponsesItem::MediaOutput(
                extract_media_output_slot(slot.get_field_slot_mut("output"), ic),
            ))
        }
        _ => None,
    }
}
