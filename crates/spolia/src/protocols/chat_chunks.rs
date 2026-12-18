//! Reusable cross-protocol message chunk builders for system, user, assistant, tool-call, and fallback turns.
//!
//! Shared by `OpenAiChatProtocol`, `OpenAiResponsesProtocol`, and external Phase-2 protocol adapters.

use std::borrow::Cow;

use serde::Serialize;
use serde_json::Value;

use crate::harness::SplitTextRequest;
use crate::harness::splitter::split_annotated_text_batched;
use crate::locale::Locale;
use crate::protocols::turn_sink::TurnCursor;
use crate::registry::protocol::{ExtractContext, JsonObject};
use crate::tokenizer::ChunkTokenBatch;
use crate::tools::json_repair::{ENCRYPTED_REASONING_PREFIX, REASONING_HEADER};
use crate::tools::linkage::AssistantCallEntry;
use crate::tools::preextract::PreExtractedMessage;
use crate::types::json_util::format_bounded_serializable;
use crate::types::{
    ChunkBody, ChunkFlags, ContextCategory, ExtractedChunk, ExtractedChunkCold,
    MESSAGE_OVERHEAD_TOKENS, ModalityWeights, OriginRole, badge,
};

/// Resolves the effective model name used for vision pricing (`upstream_model_name` > `payload.model` > fallback).
#[must_use]
pub fn resolve_effective_model_name(
    payload: &JsonObject,
    fallback_model_name: &str,
    upstream_model_name: Option<&str>,
) -> String {
    if let Some(upstream) = upstream_model_name.map(str::trim).filter(|s| !s.is_empty()) {
        return upstream.to_string();
    }
    if let Some(raw_model) = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return raw_model.to_string();
    }
    fallback_model_name.trim().to_string()
}

/// Options for [`extract_system_message_chunks`].
#[derive(Debug, Clone, Copy)]
pub struct SystemMessageExtractOptions<'a> {
    /// 1-based system prompt sequence number.
    pub system_seq: usize,
    /// Optional fallback subtitle for non-leading system prompts.
    pub fallback_subtitle: Option<&'a str>,
    /// Optional fallback badge (`system` / `developer`).
    pub fallback_badge: Option<&'a str>,
    /// Starting chronological `order_index`.
    pub order: usize,
    /// True when this system prompt belongs to the leading prefix.
    pub is_leading_prefix: bool,
}

/// Owned zero-copy batched variant of [`extract_system_message_chunks`] moving `prepared_msg.content` directly.
pub(crate) fn extract_system_message_chunks_owned_batched(
    prepared_msg: PreExtractedMessage,
    opts: SystemMessageExtractOptions<'_>,
    ctx: &ExtractContext<'_>,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> (usize, bool) {
    if prepared_msg.content.is_blank()
        && prepared_msg.modality_weights.total() == 0
        && prepared_msg.media.is_empty()
    {
        return (opts.order, false);
    }
    let title = ctx.locale.format_system_title(opts.system_seq);
    let origin_role = prepared_msg.role.origin_role().or(Some(OriginRole::System));
    let (emitted_count, next_order) = split_annotated_text_batched(
        SplitTextRequest {
            text: Cow::Owned(prepared_msg.content.into_text()),
            precomputed_span_id: prepared_msg.precomputed_span_id,
            is_system: true,
            fallback_category: ContextCategory::System,
            fallback_title: &title,
            fallback_subtitle: opts.fallback_subtitle,
            fallback_badge: opts.fallback_badge,
            locale: ctx.locale,
            modality_weights: prepared_msg.modality_weights,
            media: prepared_msg.media,
            start_order: opts.order,
            registry: ctx.harness_registry,
            is_leading_prefix: opts.is_leading_prefix,
        },
        None,
        origin_role,
        false,
        prepared_msg.hash_override,
        out_chunks,
        batch,
    );
    (next_order, emitted_count > 0)
}

/// Splits a pre-extracted `system`/`developer` message through the active [`crate::registry::harness::HarnessRegistry`].
pub fn extract_system_message_chunks(
    prepared_msg: &PreExtractedMessage,
    opts: SystemMessageExtractOptions<'_>,
    ctx: &ExtractContext<'_>,
) -> (Vec<ExtractedChunk>, usize, bool) {
    let mut chunks = Vec::new();
    let mut batch = ChunkTokenBatch::new();
    let (next_order, emitted) = extract_system_message_chunks_owned_batched(
        prepared_msg.clone(),
        opts,
        ctx,
        &mut chunks,
        &mut batch,
    );
    batch.resolve_scoped(&mut chunks, ctx.tokenizer, ctx.elide_scope());
    (chunks, next_order, emitted)
}

#[derive(Serialize)]
struct ToolCallDisplayEntry<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    name: &'a str,
    arguments: &'a Value,
}

/// Appends a `tool_call` [`ExtractedChunk`] into `out_chunks` and defers its token count into `batch`.
pub(crate) fn push_tool_call_chunk_batched(
    call_entry: &AssistantCallEntry,
    source_locator: &str,
    order: usize,
    locale: Locale,
    overhead: u64,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) {
    let entry_view = ToolCallDisplayEntry {
        id: call_entry.call_id.as_deref(),
        name: &call_entry.name,
        arguments: &call_entry.parsed_args.unpacked,
    };
    let entry_content = format_bounded_serializable(&entry_view, true);
    let chunk_idx = out_chunks.len();
    out_chunks.push(ExtractedChunk {
        category: ContextCategory::ToolCall,
        title: locale.format_tool_call_title(&call_entry.name),
        subtitle: Some(source_locator.to_string()),
        badge: Some(badge::TOOL_CALL.to_string()),
        content: ChunkBody::Text(entry_content),
        raw_tokens: 0,
        order_index: order,
        merge_key: Some(format!("tool_call:{}", call_entry.name)),
        source_ref: Some(source_locator.to_string()),
        unit_count: 1,
        modality_weights: ModalityWeights::default(),
        media: Vec::new(),
        tool_call_ids: call_entry.link_id.clone().into_iter().collect(),
        is_leading_prefix: false,
        origin_role: Some(OriginRole::Assistant),
        tool_name: Some(call_entry.name.clone()),
        ..ExtractedChunk::default()
    });
    if let Some(ref raw_xml) = call_entry.raw_token_text {
        batch.push_side_text(chunk_idx, raw_xml.clone(), 0, overhead, 1);
    } else {
        batch.push_two_texts(
            chunk_idx,
            call_entry.name.clone(),
            call_entry.parsed_args.compact.clone(),
            3 + overhead,
            1,
        );
    }
}

/// Internal request arguments for [`extract_assistant_chunks_owned_batched`].
#[derive(Clone, Copy)]
pub(crate) struct AssistantChunkArgs<'a> {
    pub(crate) cursor: TurnCursor,
    pub(crate) call_entries: &'a [AssistantCallEntry],
    pub(crate) source_locator: Option<&'a str>,
    pub(crate) reasoning_is_placeholder: bool,
}

pub(crate) fn extract_assistant_chunks_owned_batched(
    mut prepared_msg: PreExtractedMessage,
    args: AssistantChunkArgs<'_>,
    ctx: &ExtractContext<'_>,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> TurnCursor {
    let mut cursor = args.cursor;
    let default_locator = format!("messages[{}]", prepared_msg.msg_idx);
    let locator = args.source_locator.unwrap_or(&default_locator);
    let mut emitted_text = false;

    if !prepared_msg.reasoning_text.is_empty()
        || !prepared_msg.content.is_empty()
        || prepared_msg.sealed_tokens > 0
        || prepared_msg.modality_weights.total() > 0
        || !prepared_msg.media.is_empty()
    {
        cursor.dialog_seq += 1;
        let chunk_idx = out_chunks.len();
        let fixed_offset = prepared_msg.sealed_tokens
            + prepared_msg.modality_weights.total()
            + MESSAGE_OVERHEAD_TOKENS;
        let (display_body, span_id, raw_tokens, chunk_hash_ov) = if prepared_msg
            .reasoning_text
            .is_empty()
        {
            if prepared_msg.content.is_empty() {
                (ChunkBody::default(), None, fixed_offset, None)
            } else {
                batch.push_content(chunk_idx, 0, fixed_offset, 0);
                (
                    std::mem::take(&mut prepared_msg.content),
                    prepared_msg.precomputed_span_id,
                    0,
                    prepared_msg.hash_override.take(),
                )
            }
        } else {
            let include_reasoning = !args.reasoning_is_placeholder
                && (prepared_msg.sealed_tokens == 0
                    || !prepared_msg
                        .reasoning_text
                        .starts_with(ENCRYPTED_REASONING_PREFIX));
            let body_str = prepared_msg.content.as_str();
            let has_text = !body_str.is_empty();
            let ov = if has_text {
                prepared_msg.hash_override.take().map(|en_body| {
                    format!(
                        "{REASONING_HEADER}{}\n\n{en_body}",
                        prepared_msg.reasoning_text
                    )
                })
            } else {
                None
            };
            let display = if has_text {
                format!(
                    "{REASONING_HEADER}{}\n\n{body_str}",
                    prepared_msg.reasoning_text
                )
            } else {
                format!("{REASONING_HEADER}{}", prepared_msg.reasoning_text)
            };
            match (include_reasoning, has_text) {
                (false, false) => (ChunkBody::Text(display), None, fixed_offset, ov),
                (true, _) => {
                    batch.push_content_slice(
                        chunk_idx,
                        REASONING_HEADER.len(),
                        display.len(),
                        0,
                        fixed_offset,
                        0,
                    );
                    (ChunkBody::Text(display), None, 0, ov)
                }
                (false, true) => {
                    let start = display.len() - body_str.len();
                    batch.push_content_slice(chunk_idx, start, display.len(), 0, fixed_offset, 0);
                    (ChunkBody::Text(display), None, 0, ov)
                }
            }
        };
        let flags = if !prepared_msg.reasoning_text.is_empty() || prepared_msg.sealed_tokens > 0 {
            ChunkFlags::REASONING
        } else {
            ChunkFlags::EMPTY
        };
        out_chunks.push(ExtractedChunk {
            category: ContextCategory::Message,
            title: ctx
                .locale
                .format_message_title(cursor.dialog_seq, "assistant"),
            subtitle: Some(locator.to_string()),
            badge: Some(badge::ASSISTANT.to_string()),
            content: display_body,
            precomputed_span_id: span_id,
            raw_tokens,
            order_index: cursor.order,
            merge_key: None,
            source_ref: None,
            unit_count: 1,
            modality_weights: prepared_msg.modality_weights,
            media: prepared_msg.media,
            tool_call_ids: Vec::new(),
            is_leading_prefix: false,
            origin_role: Some(OriginRole::Assistant),
            flags,
            cold: chunk_hash_ov.and_then(ExtractedChunkCold::from_hash_override),
            ..ExtractedChunk::default()
        });
        cursor.order += 1;
        emitted_text = true;
    }

    for (idx_call, call_entry) in args.call_entries.iter().enumerate() {
        let overhead = if idx_call == 0 && !emitted_text {
            MESSAGE_OVERHEAD_TOKENS
        } else {
            0
        };
        push_tool_call_chunk_batched(
            call_entry,
            locator,
            cursor.order,
            ctx.locale,
            overhead,
            out_chunks,
            batch,
        );
        cursor.order += 1;
    }

    cursor
}

/// Appends a fallback `message` chunk when `prepared_msg` carries non-empty text, weights, or media.
pub(crate) fn emit_nonempty_fallback_role_chunk_batched(
    prepared_msg: PreExtractedMessage,
    cursor: TurnCursor,
    source_locator: &str,
    locale: Locale,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> TurnCursor {
    if prepared_msg.content.is_blank()
        && prepared_msg.modality_weights.total() == 0
        && prepared_msg.media.is_empty()
    {
        return cursor;
    }
    let next_dialog = cursor.dialog_seq + 1;
    push_fallback_role_chunk_owned_batched(
        prepared_msg,
        next_dialog,
        source_locator,
        cursor.order,
        locale,
        out_chunks,
        batch,
    );
    TurnCursor {
        dialog_seq: next_dialog,
        order: cursor.order + 1,
    }
}

/// Appends a fallback `message` chunk into `out_chunks`, deferring tokenization into `batch`.
pub(crate) fn push_fallback_role_chunk_owned_batched(
    prepared_msg: PreExtractedMessage,
    dialog_seq: usize,
    source_locator: &str,
    order: usize,
    locale: Locale,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) {
    let role = prepared_msg.role.fallback_label();
    let offset = prepared_msg.modality_weights.total() + MESSAGE_OVERHEAD_TOKENS;
    let chunk_idx = out_chunks.len();
    let title = locale.format_message_title(dialog_seq, role);
    let badge = Some(role.to_string());
    let origin_role = prepared_msg.role.origin_role();
    out_chunks.push(ExtractedChunk {
        category: ContextCategory::Message,
        title,
        subtitle: Some(source_locator.to_string()),
        badge,
        content: prepared_msg.content,
        precomputed_span_id: prepared_msg.precomputed_span_id,
        raw_tokens: 0,
        order_index: order,
        merge_key: None,
        source_ref: None,
        unit_count: 1,
        modality_weights: prepared_msg.modality_weights,
        media: prepared_msg.media,
        tool_call_ids: Vec::new(),
        is_leading_prefix: false,
        origin_role,
        cold: prepared_msg
            .hash_override
            .and_then(ExtractedChunkCold::from_hash_override),
        ..ExtractedChunk::default()
    });
    batch.push_content(chunk_idx, 0, offset, 0);
}
