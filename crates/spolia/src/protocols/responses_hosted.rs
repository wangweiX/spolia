//! Server-hosted tool replay chunk emitters for OpenAI Responses API items.
//!
//! Emits context chunks for hosted tool replays (`web_search`, `file_search`, `code_interpreter`, `image_generation`, `mcp_call`).

use serde_json::{Map, Value};

use crate::locale::Locale;
use crate::media::weights_parts::LocalizedTextAcc;
use crate::protocols::chat_chunks::push_tool_call_chunk_batched;
use crate::protocols::responses_items::{HostedToolKind, PreparedMediaOutput, mcp_display_name};
use crate::registry::protocol::JsonObject;
use crate::tokenizer::ChunkTokenBatch;
use crate::tools::json_repair::{
    parse_tool_arguments_once, parse_tool_arguments_owned, try_pretty_print_tool_result,
};
use crate::tools::linkage::AssistantCallEntry;
use crate::tools::linkage_emit::extract_wire_error_hint;
use crate::types::json_util::{
    dump_bounded_json_split, dump_bounded_serializable_split, first_non_empty_str,
    format_bounded_json,
};
use crate::types::{
    ChunkBody, ChunkFlags, ContextCategory, ExtractedChunk, ExtractedChunkCold, ExtractedMedia,
    MESSAGE_OVERHEAD_TOKENS, ModalityWeights, OriginRole, badge,
};

fn unpack_prepared_output(
    prepared_output: Option<PreparedMediaOutput>,
) -> (
    ChunkBody,
    Option<u32>,
    ModalityWeights,
    Vec<ExtractedMedia>,
    Option<String>,
) {
    match prepared_output {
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
    }
}

/// Arguments for [`emit_hosted_item_chunks_batched`].
pub(crate) struct HostedItemArgs<'a> {
    pub(crate) item: &'a JsonObject,
    pub(crate) kind: HostedToolKind,
    pub(crate) idx: usize,
    pub(crate) prepared_output: Option<PreparedMediaOutput>,
    pub(crate) order: usize,
    pub(crate) locale: Locale,
}

struct ChunkSink<'a> {
    chunks: &'a mut Vec<ExtractedChunk>,
    batch: &'a mut ChunkTokenBatch,
}

#[derive(Clone, Copy)]
struct HostedEmitCtx<'a> {
    item: &'a JsonObject,
    item_id: Option<&'a str>,
    locator: &'a str,
    order: usize,
    locale: Locale,
}

struct ToolResultEmit<'a> {
    body: ChunkBody,
    precomputed_span_id: Option<u32>,
    title: String,
    merge_key: String,
    locator: &'a str,
    order: usize,
    out_mm: ModalityWeights,
    out_media: Vec<ExtractedMedia>,
    hash_override: Option<String>,
    link_id: String,
    wire_error_hint: Option<bool>,
}

fn push_formatted_tool_result_chunk(emit: ToolResultEmit<'_>, sink: &mut ChunkSink<'_>) {
    let chunk_idx = sink.chunks.len();
    let offset = emit.out_mm.total() + MESSAGE_OVERHEAD_TOKENS;
    let (content, span_id) = match emit.body {
        elided @ ChunkBody::ElidedSummary { .. } => {
            sink.batch.push_content(chunk_idx, 0, offset, 0);
            (elided, emit.precomputed_span_id)
        }
        ChunkBody::Text(raw_text) => {
            if let Some(pretty) = try_pretty_print_tool_result(&raw_text) {
                sink.batch.push_side_text_with_span(
                    chunk_idx,
                    raw_text,
                    emit.precomputed_span_id,
                    0,
                    offset,
                    0,
                );
                (ChunkBody::Text(pretty), None)
            } else {
                sink.batch.push_content(chunk_idx, 0, offset, 0);
                (ChunkBody::Text(raw_text), emit.precomputed_span_id)
            }
        }
    };
    let tool_name = emit.title.clone();
    sink.chunks.push(ExtractedChunk {
        category: ContextCategory::ToolResult,
        title: emit.title,
        subtitle: None,
        badge: Some(badge::RESULT.to_string()),
        content,
        precomputed_span_id: span_id,
        raw_tokens: 0,
        order_index: emit.order,
        merge_key: Some(emit.merge_key),
        source_ref: Some(emit.locator.to_string()),
        unit_count: 1,
        modality_weights: emit.out_mm,
        media: emit.out_media,
        tool_call_ids: vec![emit.link_id],
        is_leading_prefix: false,
        origin_role: Some(OriginRole::Tool),
        tool_name: Some(tool_name),
        wire_error_hint: emit.wire_error_hint,
        flags: ChunkFlags::TOOL_RESULT_ORIGIN,
        cold: emit
            .hash_override
            .and_then(ExtractedChunkCold::from_hash_override),
    });
}

fn emit_web_search_chunks_batched(ctx: HostedEmitCtx<'_>, sink: &mut ChunkSink<'_>) -> usize {
    let parsed_args = if let Some(action) = ctx.item.get("action").filter(|v| !v.is_null()) {
        parse_tool_arguments_once(Some(action))
    } else {
        let mut obj = Map::new();
        for (k, v) in ctx.item {
            if k != "type" {
                obj.insert(k.clone(), v.clone());
            }
        }
        parse_tool_arguments_owned(Some(Value::Object(obj)))
    };
    let link_id = ctx
        .item_id
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("web_search_call@{}", ctx.locator));
    let entry = AssistantCallEntry {
        call_id: ctx.item_id.map(ToString::to_string),
        name: "web_search".to_string(),
        parsed_args,
        link_id: Some(link_id),
        raw_token_text: None,
    };
    push_tool_call_chunk_batched(
        &entry,
        ctx.locator,
        ctx.order,
        ctx.locale,
        MESSAGE_OVERHEAD_TOKENS,
        sink.chunks,
        sink.batch,
    );
    ctx.order + 1
}

fn emit_file_search_chunks_batched(mut ctx: HostedEmitCtx<'_>, sink: &mut ChunkSink<'_>) -> usize {
    let link_id = ctx
        .item_id
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("file_search_call@{}", ctx.locator));
    let mut payload_map = Map::new();
    if let Some(queries) = ctx.item.get("queries").filter(|v| !v.is_null()) {
        payload_map.insert("queries".to_string(), queries.clone());
    }
    let payload_val = Value::Object(payload_map);
    let entry = AssistantCallEntry {
        call_id: ctx.item_id.map(ToString::to_string),
        name: "file_search".to_string(),
        parsed_args: parse_tool_arguments_owned(Some(payload_val)),
        link_id: Some(link_id.clone()),
        raw_token_text: None,
    };
    push_tool_call_chunk_batched(
        &entry,
        ctx.locator,
        ctx.order,
        ctx.locale,
        MESSAGE_OVERHEAD_TOKENS,
        sink.chunks,
        sink.batch,
    );
    ctx.order += 1;

    if let Some(results) = ctx.item.get("results").and_then(Value::as_array)
        && !results.is_empty()
    {
        let (pretty, distinct_compact) = dump_bounded_serializable_split(results.as_slice(), true);
        let chunk_idx = sink.chunks.len();
        sink.chunks.push(ExtractedChunk {
            category: ContextCategory::ToolResult,
            title: "file_search".to_string(),
            subtitle: None,
            badge: Some(badge::RESULT.to_string()),
            content: ChunkBody::Text(pretty),
            raw_tokens: 0,
            order_index: ctx.order,
            merge_key: Some("file_search".to_string()),
            source_ref: Some(ctx.locator.to_string()),
            unit_count: 1,
            modality_weights: ModalityWeights::default(),
            media: Vec::new(),
            tool_call_ids: vec![link_id],
            is_leading_prefix: false,
            origin_role: Some(OriginRole::Tool),
            tool_name: Some("file_search".to_string()),
            wire_error_hint: extract_wire_error_hint(ctx.item),
            flags: ChunkFlags::TOOL_RESULT_ORIGIN,
            ..ExtractedChunk::default()
        });
        match distinct_compact {
            Some(compact) => sink.batch.push_side_text(chunk_idx, compact, 0, 0, 1),
            None => sink.batch.push_content(chunk_idx, 0, 0, 1),
        }
        ctx.order += 1;
    }
    ctx.order
}

fn emit_code_interpreter_chunks_batched(
    mut ctx: HostedEmitCtx<'_>,
    prepared_output: Option<PreparedMediaOutput>,
    sink: &mut ChunkSink<'_>,
) -> usize {
    let link_id = ctx
        .item_id
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("code_interpreter_call@{}", ctx.locator));
    let code_payload = match ctx.item.get("code") {
        Some(Value::String(s)) => {
            let mut m = Map::new();
            m.insert("code".to_string(), Value::String(s.clone()));
            Value::Object(m)
        }
        Some(val) if !val.is_null() => val.clone(),
        _ => Value::Object(Map::new()),
    };
    let entry = AssistantCallEntry {
        call_id: ctx.item_id.map(ToString::to_string),
        name: "code_interpreter".to_string(),
        parsed_args: parse_tool_arguments_owned(Some(code_payload)),
        link_id: Some(link_id.clone()),
        raw_token_text: None,
    };
    push_tool_call_chunk_batched(
        &entry,
        ctx.locator,
        ctx.order,
        ctx.locale,
        MESSAGE_OVERHEAD_TOKENS,
        sink.chunks,
        sink.batch,
    );
    ctx.order += 1;

    let (out_body, out_span_id, out_mm, out_media, out_hash_override) =
        unpack_prepared_output(prepared_output);
    if !out_body.is_blank() || out_mm.total() > 0 || !out_media.is_empty() {
        push_formatted_tool_result_chunk(
            ToolResultEmit {
                body: out_body,
                precomputed_span_id: out_span_id,
                title: "code_interpreter".to_string(),
                merge_key: "code_interpreter".to_string(),
                locator: ctx.locator,
                order: ctx.order,
                out_mm,
                out_media,
                hash_override: out_hash_override,
                link_id,
                wire_error_hint: extract_wire_error_hint(ctx.item),
            },
            sink,
        );
        ctx.order += 1;
    }
    ctx.order
}

fn emit_image_generation_chunks_batched(
    ctx: HostedEmitCtx<'_>,
    prepared_output: Option<PreparedMediaOutput>,
    sink: &mut ChunkSink<'_>,
) -> usize {
    let link_id = ctx
        .item_id
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("image_generation_call@{}", ctx.locator));
    let mut meta_fields = Map::new();
    for (k, v) in ctx.item {
        if k != "type" && k != "result" && !v.is_null() && v.as_str() != Some("") {
            meta_fields.insert(k.clone(), v.clone());
        }
    }
    let has_prepared = prepared_output.is_some();
    let (img_text, img_hash_override, img_mm, img_media, fallback_chars) = match prepared_output {
        Some(out) => (
            out.content.into_text(),
            out.hash_override,
            out.modality_weights,
            out.media,
            out.fallback_chars,
        ),
        None => (
            String::new(),
            None,
            ModalityWeights::default(),
            Vec::new(),
            None,
        ),
    };
    let mut content_acc = LocalizedTextAcc::default();
    let mut billing_meta: Option<String> = None;
    if !meta_fields.is_empty() {
        let (pretty, distinct_compact) = dump_bounded_json_split(&Value::Object(meta_fields));
        billing_meta = Some(distinct_compact.unwrap_or_else(|| pretty.clone()));
        content_acc.push_text(pretty);
    }
    if !img_text.is_empty() {
        content_acc.push_placeholder(img_text, img_hash_override);
    } else if img_media.is_empty() {
        let chars_opt = fallback_chars.or_else(|| {
            (!has_prepared)
                .then(|| ctx.item.get("result").and_then(Value::as_str))
                .flatten()
                .filter(|raw| !raw.trim().is_empty())
                .map(|raw| raw.chars().count())
        });
        if let Some(chars) = chars_opt {
            content_acc.push_placeholder(
                ctx.locale.format_generated_image_fallback(chars),
                (ctx.locale != Locale::En)
                    .then(|| Locale::En.format_generated_image_fallback(chars)),
            );
        }
    }
    let (content, hash_override) = if content_acc.is_empty() {
        ("[image_generation]".to_string(), None)
    } else {
        content_acc.into_joined("\n\n")
    };
    let offset = img_mm.total() + MESSAGE_OVERHEAD_TOKENS;
    let chunk_idx = sink.chunks.len();
    let raw_tokens = if let Some(meta_compact) = billing_meta {
        sink.batch
            .push_side_text(chunk_idx, meta_compact, 0, offset, 0);
        0
    } else {
        offset
    };
    sink.chunks.push(ExtractedChunk {
        category: ContextCategory::ToolResult,
        title: "image_generation".to_string(),
        subtitle: None,
        badge: Some(badge::RESULT.to_string()),
        content: ChunkBody::Text(content),
        raw_tokens,
        order_index: ctx.order,
        merge_key: Some("image_generation".to_string()),
        source_ref: Some(ctx.locator.to_string()),
        unit_count: 1,
        modality_weights: img_mm,
        media: img_media,
        tool_call_ids: vec![link_id],
        is_leading_prefix: false,
        origin_role: Some(OriginRole::Tool),
        tool_name: Some("image_generation".to_string()),
        wire_error_hint: extract_wire_error_hint(ctx.item),
        flags: ChunkFlags::TOOL_RESULT_ORIGIN,
        cold: hash_override.and_then(ExtractedChunkCold::from_hash_override),
        ..ExtractedChunk::default()
    });
    ctx.order + 1
}

fn emit_mcp_call_chunks_batched(
    mut ctx: HostedEmitCtx<'_>,
    prepared_output: Option<PreparedMediaOutput>,
    sink: &mut ChunkSink<'_>,
) -> usize {
    let link_id = ctx
        .item_id
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("mcp_call@{}", ctx.locator));
    let mcp_name = mcp_display_name(ctx.item);
    let entry = AssistantCallEntry {
        call_id: ctx.item_id.map(ToString::to_string),
        name: mcp_name.clone(),
        parsed_args: parse_tool_arguments_once(ctx.item.get("arguments")),
        link_id: Some(link_id.clone()),
        raw_token_text: None,
    };
    push_tool_call_chunk_batched(
        &entry,
        ctx.locator,
        ctx.order,
        ctx.locale,
        MESSAGE_OVERHEAD_TOKENS,
        sink.chunks,
        sink.batch,
    );
    ctx.order += 1;

    let (out_body, out_span_id, out_mm, out_media, out_hash_override) =
        unpack_prepared_output(prepared_output);
    let err_text = match ctx.item.get("error") {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(v) if !v.is_null() => format_bounded_json(v),
        _ => String::new(),
    };
    let (combined_body, combined_span_id, combined_hash_override) = if err_text.is_empty() {
        (out_body, out_span_id, out_hash_override)
    } else if !out_body.is_empty() {
        let ov = out_hash_override.map(|en| format!("{en}\n\n[error]\n{err_text}"));
        (
            ChunkBody::Text(format!("{}\n\n[error]\n{err_text}", out_body.as_str())),
            None,
            ov,
        )
    } else {
        (ChunkBody::Text(err_text), None, None)
    };
    if !combined_body.is_blank() || out_mm.total() > 0 || !out_media.is_empty() {
        push_formatted_tool_result_chunk(
            ToolResultEmit {
                body: combined_body,
                precomputed_span_id: combined_span_id,
                title: mcp_name.clone(),
                merge_key: mcp_name,
                locator: ctx.locator,
                order: ctx.order,
                out_mm,
                out_media,
                hash_override: combined_hash_override,
                link_id,
                wire_error_hint: extract_wire_error_hint(ctx.item),
            },
            sink,
        );
        ctx.order += 1;
    }
    ctx.order
}

/// Appends hosted tool replay chunks directly into `out_chunks` and defers tokenization into `batch`.
pub(crate) fn emit_hosted_item_chunks_batched(
    args: HostedItemArgs<'_>,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let item_id = first_non_empty_str(args.item, &["call_id", "id"]);
    let locator = format!("input[{}]", args.idx);
    let ctx = HostedEmitCtx {
        item: args.item,
        item_id,
        locator: &locator,
        order: args.order,
        locale: args.locale,
    };
    let mut sink = ChunkSink {
        chunks: out_chunks,
        batch,
    };
    match args.kind {
        HostedToolKind::WebSearch => emit_web_search_chunks_batched(ctx, &mut sink),
        HostedToolKind::FileSearch => emit_file_search_chunks_batched(ctx, &mut sink),
        HostedToolKind::CodeInterpreter => {
            emit_code_interpreter_chunks_batched(ctx, args.prepared_output, &mut sink)
        }
        HostedToolKind::ImageGeneration => {
            emit_image_generation_chunks_batched(ctx, args.prepared_output, &mut sink)
        }
        HostedToolKind::McpCall => {
            emit_mcp_call_chunks_batched(ctx, args.prepared_output, &mut sink)
        }
    }
}
