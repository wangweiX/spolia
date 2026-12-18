//! Batched chunk emitters for OpenAI Responses reasoning, compaction, tool-output, and misc items.
//!
//! Pairs with [`crate::protocols::responses_items`] to keep every protocol module strictly below 600 lines.

use serde_json::{Map, Value};

use crate::locale::Locale;
use crate::protocols::responses_items::{
    PreparedMediaOutput, PreparedReasoningItem, summarize_discovered_tools,
};
use crate::protocols::turn_sink::TurnCursor;
use crate::registry::protocol::JsonObject;
use crate::tokenizer::ChunkTokenBatch;
use crate::tools::json_repair::{
    REASONING_HEADER, format_encrypted_reasoning_placeholder, value_to_trimmed_string,
};
use crate::tools::linkage::{CausalStep, ToolCallRegistry};
use crate::tools::linkage_emit::{
    EmitToolResultRequest, ToolResultProvenance, ToolResultTokenSource,
    emit_tool_result_chunks_batched, extract_wire_error_hint,
};
use crate::tools::preextract::estimate_char_div4_tokens;
use crate::types::json_util::{
    dump_bounded_json_split, dump_bounded_serializable_split, first_non_empty_str,
};
use crate::types::{
    ChunkBody, ChunkFlags, ContextCategory, ExtractedChunk, MESSAGE_OVERHEAD_TOKENS,
    ModalityWeights, OriginRole, badge,
};

/// Appends standalone reasoning chunks directly into `out_chunks` and defers tokenization into `batch`.
pub(crate) fn flush_standalone_reasonings_batched(
    pending: &mut Vec<PreparedReasoningItem>,
    mut cursor: TurnCursor,
    locale: Locale,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> TurnCursor {
    for rs in pending.drain(..) {
        let locator = format!("input[{}]", rs.item_idx);
        if !rs.text.is_empty() {
            cursor.dialog_seq += 1;
            let chunk_idx = out_chunks.len();
            let content = format!("{REASONING_HEADER}{}", rs.text);
            batch.push_content_slice(
                chunk_idx,
                REASONING_HEADER.len(),
                content.len(),
                0,
                rs.sealed_tokens + MESSAGE_OVERHEAD_TOKENS,
                0,
            );
            out_chunks.push(ExtractedChunk {
                category: ContextCategory::Message,
                title: locale.format_message_title(cursor.dialog_seq, "assistant"),
                subtitle: Some(locator),
                badge: Some(badge::ASSISTANT.to_string()),
                content: ChunkBody::Text(content),
                raw_tokens: 0,
                order_index: cursor.order,
                merge_key: None,
                source_ref: None,
                unit_count: 1,
                modality_weights: ModalityWeights::default(),
                media: Vec::new(),
                tool_call_ids: Vec::new(),
                is_leading_prefix: false,
                origin_role: Some(OriginRole::Assistant),
                flags: ChunkFlags::REASONING,
                ..ExtractedChunk::default()
            });
            cursor.order += 1;
        } else if rs.encrypted_bytes > 0 {
            out_chunks.push(ExtractedChunk {
                category: ContextCategory::Message,
                title: locale.labels().encrypted_reasoning_title.to_string(),
                subtitle: Some(locator.clone()),
                badge: Some(badge::REASONING.to_string()),
                content: ChunkBody::Text(format_encrypted_reasoning_placeholder(
                    rs.encrypted_bytes,
                )),
                raw_tokens: rs.sealed_tokens + MESSAGE_OVERHEAD_TOKENS,
                order_index: cursor.order,
                merge_key: Some("reasoning:encrypted".to_string()),
                source_ref: Some(locator),
                unit_count: 1,
                modality_weights: ModalityWeights::default(),
                media: Vec::new(),
                tool_call_ids: Vec::new(),
                is_leading_prefix: false,
                origin_role: Some(OriginRole::Assistant),
                flags: ChunkFlags::REASONING,
                ..ExtractedChunk::default()
            });
            cursor.order += 1;
        }
    }
    cursor
}

/// Appends compaction summary chunks directly into `out_chunks` and defers tokenization into `batch`.
pub(crate) fn emit_compaction_chunk_batched(
    item: &JsonObject,
    idx: usize,
    order: usize,
    locale: Locale,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let locator = format!("input[{idx}]");
    let mut readable_parts: Vec<&str> = Vec::new();
    for key in ["summary", "content"] {
        if let Some(val) = item.get(key).and_then(Value::as_str) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                readable_parts.push(trimmed);
            }
        }
    }
    let readable = readable_parts.join("\n\n");
    let enc_bytes = item
        .get("encrypted_content")
        .and_then(Value::as_str)
        .map_or(0, |s| s.chars().count());
    let enc_tokens = estimate_char_div4_tokens(enc_bytes);

    if readable.is_empty() && enc_bytes == 0 {
        return order;
    }
    let chunk_idx = out_chunks.len();
    let (content, raw_tokens) = if readable.is_empty() {
        (
            format!("[encrypted compaction: {enc_bytes} bytes]"),
            (enc_tokens + MESSAGE_OVERHEAD_TOKENS).max(1),
        )
    } else {
        batch.push_content(chunk_idx, 0, enc_tokens + MESSAGE_OVERHEAD_TOKENS, 1);
        (readable, 0)
    };
    let origin_role = item
        .get("role")
        .and_then(Value::as_str)
        .and_then(OriginRole::from_wire_role)
        .or(Some(OriginRole::Assistant));
    out_chunks.push(ExtractedChunk {
        category: ContextCategory::Message,
        title: locale.labels().compaction_summary_title.to_string(),
        subtitle: Some(locator.clone()),
        badge: Some(badge::COMPACTED.to_string()),
        content: ChunkBody::Text(content),
        raw_tokens,
        order_index: order,
        merge_key: Some("message:compacted".to_string()),
        source_ref: Some(locator),
        unit_count: 1,
        modality_weights: ModalityWeights::default(),
        media: Vec::new(),
        tool_call_ids: Vec::new(),
        is_leading_prefix: false,
        origin_role,
        flags: ChunkFlags::COMPACTION,
        ..ExtractedChunk::default()
    });
    order + 1
}

/// Request arguments for [`emit_tool_output_chunks_batched`].
#[derive(Debug)]
pub(crate) struct EmitResponsesToolOutputArgs<'a> {
    pub(crate) item: &'a JsonObject,
    pub(crate) item_type: &'a str,
    pub(crate) idx: usize,
    pub(crate) prepared_output: Option<PreparedMediaOutput>,
    pub(crate) order: usize,
    pub(crate) locale: Locale,
}

/// Emits Responses tool output items directly into `out_chunks`, deferring tokenization into `batch`.
pub(crate) fn emit_tool_output_chunks_batched(
    args: EmitResponsesToolOutputArgs<'_>,
    registry: &mut ToolCallRegistry,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let locator = format!("input[{}]", args.idx);
    if args.item_type == "mcp_approval_response" {
        let req_id = first_non_empty_str(args.item, &["approval_request_id", "call_id"]);
        let mut body_obj = Map::new();
        for (k, v) in args.item {
            if k != "type" {
                body_obj.insert(k.clone(), v.clone());
            }
        }
        let (pretty, distinct_compact) = dump_bounded_json_split(&Value::Object(body_obj));
        let token_source = match distinct_compact {
            Some(compact) => ToolResultTokenSource::SideText {
                text: compact,
                min_text: 0,
                offset: MESSAGE_OVERHEAD_TOKENS,
            },
            None => ToolResultTokenSource::VerbatimText {
                offset: MESSAGE_OVERHEAD_TOKENS,
            },
        };
        return emit_tool_result_chunks_batched(
            EmitToolResultRequest {
                causal_step: CausalStep::new(args.idx),
                content: ChunkBody::Text(pretty),
                precomputed_span_id: None,
                call_id: req_id,
                legacy_name: Some("mcp_approval"),
                order: args.order,
                modality_weights: ModalityWeights::default(),
                media: Vec::new(),
                hash_override: None,
                allow_positional_xml: false,
                allow_file_promotion: false,
                source_locator: Some(locator),
                locale: args.locale,
            },
            token_source,
            ToolResultProvenance {
                origin_role: OriginRole::Tool,
                wire_error_hint: extract_wire_error_hint(args.item),
            },
            registry,
            out_chunks,
            batch,
        );
    }

    let (mut out_content, mut out_span_id, out_mm, out_media, mut out_hash_ov) =
        match args.prepared_output {
            Some(out) => (
                out.content,
                out.precomputed_span_id,
                out.modality_weights,
                out.media,
                out.hash_override,
            ),
            None => (
                ChunkBody::default(),
                None,
                ModalityWeights::default(),
                Vec::new(),
                None,
            ),
        };
    let token_source =
        if args.item_type == "tool_search_output" && out_content.is_blank() && out_media.is_empty()
        {
            out_content = ChunkBody::Text(summarize_discovered_tools(args.item.get("tools")));
            out_span_id = None;
            out_hash_ov = None;
            ToolResultTokenSource::Fixed(MESSAGE_OVERHEAD_TOKENS)
        } else {
            if args.item_type == "apply_patch_call_output"
                && out_content.is_blank()
                && out_media.is_empty()
                && let Some(status) = args
                    .item
                    .get("status")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                out_content = ChunkBody::Text(format!("status: {status}"));
                out_span_id = None;
                out_hash_ov = None;
            }
            ToolResultTokenSource::VerbatimText {
                offset: out_mm.total() + MESSAGE_OVERHEAD_TOKENS,
            }
        };
    let legacy_name_owned = value_to_trimmed_string(args.item.get("name"));
    let legacy_name = (!legacy_name_owned.is_empty()).then_some(legacy_name_owned.as_str());
    emit_tool_result_chunks_batched(
        EmitToolResultRequest {
            causal_step: CausalStep::new(args.idx),
            content: out_content,
            precomputed_span_id: out_span_id,
            call_id: first_non_empty_str(args.item, &["call_id", "tool_call_id"]),
            legacy_name,
            order: args.order,
            modality_weights: out_mm,
            media: out_media,
            hash_override: out_hash_ov,
            allow_positional_xml: false,
            allow_file_promotion: true,
            source_locator: Some(locator),
            locale: args.locale,
        },
        token_source,
        ToolResultProvenance {
            origin_role: OriginRole::Tool,
            wire_error_hint: extract_wire_error_hint(args.item),
        },
        registry,
        out_chunks,
        batch,
    )
}

struct DumpedMiscMeta<'a> {
    category: ContextCategory,
    title: String,
    locator: String,
    badge: &'a str,
    order: usize,
}

fn push_dumped_misc_chunk(
    item: &JsonObject,
    meta: DumpedMiscMeta<'_>,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let (pretty, distinct_compact) = dump_bounded_serializable_split(item, !item.is_empty());
    let chunk_idx = out_chunks.len();
    out_chunks.push(ExtractedChunk {
        category: meta.category,
        title: meta.title,
        subtitle: Some(meta.locator),
        badge: Some(meta.badge.to_string()),
        content: ChunkBody::Text(pretty),
        raw_tokens: 0,
        order_index: meta.order,
        merge_key: None,
        source_ref: None,
        unit_count: 1,
        modality_weights: ModalityWeights::default(),
        media: Vec::new(),
        tool_call_ids: Vec::new(),
        is_leading_prefix: false,
        ..ExtractedChunk::default()
    });
    match distinct_compact {
        Some(compact) => batch.push_side_text(chunk_idx, compact, 0, 0, 1),
        None => batch.push_content(chunk_idx, 0, 0, 1),
    }
    meta.order + 1
}

/// Emits `configuration_update`, `item_reference`, or fallback misc Responses items into `out_chunks`.
pub(crate) fn emit_misc_item_chunk_batched(
    item: &JsonObject,
    item_type: &str,
    idx: usize,
    order: usize,
    locale: Locale,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let locator = format!("input[{idx}]");
    if item_type == "configuration_update" {
        return push_dumped_misc_chunk(
            item,
            DumpedMiscMeta {
                category: ContextCategory::System,
                title: "configuration_update".to_string(),
                locator,
                badge: badge::HARNESS,
                order,
            },
            out_chunks,
            batch,
        );
    }
    if item_type == "item_reference" {
        const REF_PREFIX: &str = "item_reference: ";
        let chunk_idx = out_chunks.len();
        let ref_id = first_non_empty_str(item, &["id"]).unwrap_or(&locator);
        let content = format!("{REF_PREFIX}{ref_id}");
        batch.push_content_slice(
            chunk_idx,
            REF_PREFIX.len(),
            content.len(),
            0,
            MESSAGE_OVERHEAD_TOKENS,
            0,
        );
        out_chunks.push(ExtractedChunk {
            category: ContextCategory::Message,
            title: locale.labels().item_reference_title.to_string(),
            subtitle: Some(locator.clone()),
            badge: Some(badge::HELD.to_string()),
            content: ChunkBody::Text(content),
            raw_tokens: 0,
            order_index: order,
            merge_key: Some("message:item_reference".to_string()),
            source_ref: Some(locator),
            unit_count: 1,
            modality_weights: ModalityWeights::default(),
            media: Vec::new(),
            tool_call_ids: Vec::new(),
            is_leading_prefix: false,
            ..ExtractedChunk::default()
        });
        return order + 1;
    }
    let label_type = if item_type.is_empty() {
        "item"
    } else {
        item_type
    };
    push_dumped_misc_chunk(
        item,
        DumpedMiscMeta {
            category: ContextCategory::Message,
            title: locale.format_misc_event_title(label_type),
            locator,
            badge: label_type,
            order,
        },
        out_chunks,
        batch,
    )
}
