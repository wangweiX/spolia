//! Single-pass pre-extraction state and reasoning coalescing for OpenAI Responses API payloads.
//!
//! Owns encapsulated [`PreparedResponsesState`] maps populated from typed
//! [`crate::protocols::responses_preextract_item::PreExtractedResponsesItem`] records.

use rustc_hash::FxHashMap;
use serde_json::Value;

use crate::media::slot::ValueSlot;
use crate::media::weights::extract_content_body_slot;
use crate::media::weights_parts::ExtractedContentBody;
use crate::protocols::responses_items::{PreparedMediaOutput, PreparedReasoningItem};
use crate::protocols::responses_preextract_item::{
    ItemPreExtractCtx, PreExtractedResponsesItem, preextract_responses_item,
};
use crate::registry::protocol::{ExtractContext, JsonObject};
use crate::tools::json_repair::format_encrypted_reasoning_placeholder;
use crate::tools::linkage::{AssistantCallEntry, ToolCallRegistry};
use crate::tools::preextract::PreExtractedMessage;
use crate::tools::xml_defs::extract_xml_tools_with_override;
use crate::types::{ChunkBody, MediaSlotCounter, ModalityWeights, WireRole};

/// Single-pass pre-extracted Responses payload state with encapsulated collections.
#[derive(Default)]
pub(crate) struct PreparedResponsesState {
    instructions: Option<PreExtractedMessage>,
    string_input: Option<PreExtractedMessage>,
    messages: FxHashMap<usize, PreExtractedMessage>,
    reasonings: FxHashMap<usize, PreparedReasoningItem>,
    tool_calls: FxHashMap<usize, AssistantCallEntry>,
    media_outputs: FxHashMap<usize, PreparedMediaOutput>,
    registry: ToolCallRegistry,
    extra_tools: Vec<Value>,
}

impl PreparedResponsesState {
    fn record_item(&mut self, idx: usize, item: PreExtractedResponsesItem) {
        match item {
            PreExtractedResponsesItem::Message(msg) => {
                self.messages.insert(idx, msg);
            }
            PreExtractedResponsesItem::Reasoning(rs) => {
                self.reasonings.insert(idx, rs);
            }
            PreExtractedResponsesItem::ToolCall(call) => {
                self.tool_calls.insert(idx, call);
            }
            PreExtractedResponsesItem::MediaOutput(out) => {
                self.media_outputs.insert(idx, out);
            }
        }
    }

    pub(super) fn take_instructions(&mut self) -> Option<PreExtractedMessage> {
        self.instructions.take()
    }

    pub(super) fn take_string_input(&mut self) -> Option<PreExtractedMessage> {
        self.string_input.take()
    }

    pub(super) fn take_message(&mut self, idx: usize) -> Option<PreExtractedMessage> {
        self.messages.remove(&idx)
    }

    pub(super) fn take_assistant_message(&mut self, idx: usize) -> Option<PreExtractedMessage> {
        if self
            .messages
            .get(&idx)
            .is_some_and(|m| m.role == WireRole::Assistant)
        {
            self.messages.remove(&idx)
        } else {
            None
        }
    }

    pub(super) fn take_non_empty_reasoning(&mut self, idx: usize) -> Option<PreparedReasoningItem> {
        self.reasonings
            .remove(&idx)
            .filter(|rs| !rs.text.is_empty() || rs.encrypted_bytes > 0)
    }

    pub(super) fn tool_call_at(&self, idx: usize) -> Option<&AssistantCallEntry> {
        self.tool_calls.get(&idx)
    }

    pub(super) fn take_media_output(&mut self, idx: usize) -> Option<PreparedMediaOutput> {
        self.media_outputs.remove(&idx)
    }

    pub(super) fn extra_tools(&self) -> &[Value] {
        &self.extra_tools
    }

    pub(super) fn registry(&self) -> &ToolCallRegistry {
        &self.registry
    }

    pub(super) fn registry_mut(&mut self) -> &mut ToolCallRegistry {
        &mut self.registry
    }

    pub(super) fn into_registry(self) -> ToolCallRegistry {
        self.registry
    }
}

fn preextract_instructions_slot(
    slot: Option<ValueSlot<'_>>,
    model_name: &str,
    ctx: &ExtractContext<'_>,
    slot_counter: &mut MediaSlotCounter,
    extra_tools: &mut Vec<Value>,
) -> Option<PreExtractedMessage> {
    let slot = slot?;
    let scope = ctx.elide_scope();
    match slot {
        ValueSlot::Borrowed(Value::String(raw_ins)) => {
            let (content, precomputed_span_id) = scope.resolve_chunk_body_borrowed(raw_ins);
            finalize_instructions_body(
                ExtractedContentBody {
                    content,
                    precomputed_span_id,
                    ..ExtractedContentBody::default()
                },
                extra_tools,
            )
        }
        ValueSlot::Owned(Value::String(raw_ins)) => {
            let (content, precomputed_span_id) =
                scope.resolve_chunk_body_owned(std::mem::take(raw_ins));
            finalize_instructions_body(
                ExtractedContentBody {
                    content,
                    precomputed_span_id,
                    ..ExtractedContentBody::default()
                },
                extra_tools,
            )
        }
        arr_slot if arr_slot.as_value().is_array() => {
            let extracted = extract_content_body_slot(
                Some(arr_slot),
                model_name,
                ctx.vision_registry,
                Some(slot_counter),
                ctx.locale,
                scope,
            );
            finalize_instructions_body(extracted, extra_tools)
        }
        _ => None,
    }
}

fn finalize_instructions_body(
    extracted: ExtractedContentBody,
    extra_tools: &mut Vec<Value>,
) -> Option<PreExtractedMessage> {
    let ExtractedContentBody {
        content: ins_body,
        precomputed_span_id: ins_span_id,
        modality_weights: ins_mm,
        media: ins_media,
        hash_override,
    } = extracted;
    let (cleaned_ins, cleaned_ov, found_tools) =
        extract_xml_tools_with_override(ins_body.into_text(), hash_override);
    let kept_span_id = found_tools.is_empty().then_some(ins_span_id).flatten();
    extra_tools.extend(found_tools);
    if !cleaned_ins.trim().is_empty() || ins_mm.total() > 0 || !ins_media.is_empty() {
        Some(PreExtractedMessage {
            msg_idx: usize::MAX,
            role: WireRole::System,
            content: ChunkBody::Text(cleaned_ins),
            precomputed_span_id: kept_span_id,
            modality_weights: ins_mm,
            media: ins_media,
            reasoning_text: String::new(),
            sealed_tokens: 0,
            hash_override: cleaned_ov,
        })
    } else {
        None
    }
}

fn string_input_message(body: ChunkBody, span_id: Option<u32>) -> Option<PreExtractedMessage> {
    (!body.is_blank()).then(|| PreExtractedMessage {
        msg_idx: 0,
        role: WireRole::User,
        content: body,
        precomputed_span_id: span_id,
        modality_weights: ModalityWeights::default(),
        media: Vec::new(),
        reasoning_text: String::new(),
        sealed_tokens: 0,
        hash_override: None,
    })
}

/// Pre-extracts `instructions` and `input[0..N]` in strict chronological slot order.
pub(crate) fn preextract_responses_state(
    payload: &JsonObject,
    model_name: &str,
    ctx: &ExtractContext<'_>,
    slot_counter: &mut MediaSlotCounter,
) -> PreparedResponsesState {
    let mut state = PreparedResponsesState::default();
    state.instructions = preextract_instructions_slot(
        payload.get("instructions").map(ValueSlot::Borrowed),
        model_name,
        ctx,
        slot_counter,
        &mut state.extra_tools,
    );

    if let Some(raw_str) = payload.get("input").and_then(Value::as_str) {
        let (body, span_id) = ctx.elide_scope().resolve_chunk_body_borrowed(raw_str);
        state.string_input = string_input_message(body, span_id);
        return state;
    }

    if let Some(input_items) = payload.get("input").and_then(Value::as_array) {
        for (idx, item_val) in input_items.iter().enumerate() {
            let extracted = {
                let mut ic = ItemPreExtractCtx {
                    model_name,
                    ctx,
                    slot_counter,
                    registry: &mut state.registry,
                    extra_tools: &mut state.extra_tools,
                };
                preextract_responses_item(idx, ValueSlot::Borrowed(item_val), &mut ic)
            };
            if let Some(item) = extracted {
                state.record_item(idx, item);
            }
        }
    }
    state
}

/// Mutable zero-copy variant of [`preextract_responses_state`] moving plain string payloads out of `payload`.
pub(crate) fn preextract_responses_state_owned(
    payload: &mut JsonObject,
    model_name: &str,
    ctx: &ExtractContext<'_>,
    slot_counter: &mut MediaSlotCounter,
) -> PreparedResponsesState {
    let mut state = PreparedResponsesState::default();
    state.instructions = preextract_instructions_slot(
        payload.get_mut("instructions").map(ValueSlot::Owned),
        model_name,
        ctx,
        slot_counter,
        &mut state.extra_tools,
    );

    if let Some(Value::String(raw_str)) = payload.get_mut("input") {
        let (body, span_id) = ctx
            .elide_scope()
            .resolve_chunk_body_owned(std::mem::take(raw_str));
        state.string_input = string_input_message(body, span_id);
        return state;
    }

    if let Some(input_items) = payload.get_mut("input").and_then(Value::as_array_mut) {
        for (idx, item_val) in input_items.iter_mut().enumerate() {
            let extracted = {
                let mut ic = ItemPreExtractCtx {
                    model_name,
                    ctx,
                    slot_counter,
                    registry: &mut state.registry,
                    extra_tools: &mut state.extra_tools,
                };
                preextract_responses_item(idx, ValueSlot::Owned(item_val), &mut ic)
            };
            if let Some(item) = extracted {
                state.record_item(idx, item);
            }
        }
    }
    state
}

/// Coalesces pending reasoning items immediately preceding an assistant message into that turn.
pub(crate) fn coalesce_pending_reasonings(
    mut prepared_msg: PreExtractedMessage,
    pending: &mut Vec<PreparedReasoningItem>,
) -> (PreExtractedMessage, bool) {
    let mut merged_texts: Vec<String> = Vec::with_capacity(pending.len() + 1);
    let mut total_sealed: u64 = prepared_msg.sealed_tokens;
    let mut total_enc_bytes: usize = 0;
    for rs in pending.drain(..) {
        total_sealed += rs.sealed_tokens;
        total_enc_bytes += rs.encrypted_bytes;
        if !rs.text.is_empty() {
            merged_texts.push(rs.text);
        }
    }
    if !prepared_msg.reasoning_text.is_empty() {
        merged_texts.push(std::mem::take(&mut prepared_msg.reasoning_text));
    }
    let mut is_placeholder = false;
    let merged_reasoning = if !merged_texts.is_empty() {
        merged_texts.join("\n\n")
    } else if total_enc_bytes > 0 {
        is_placeholder = true;
        format_encrypted_reasoning_placeholder(total_enc_bytes)
    } else {
        String::new()
    };
    prepared_msg.reasoning_text = merged_reasoning;
    prepared_msg.sealed_tokens = total_sealed;
    (prepared_msg, is_placeholder)
}
