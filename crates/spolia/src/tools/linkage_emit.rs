//! Tool-result file/skill promotion and deferred batched chunk emission.
//!
//! Pairs with [`crate::tools::linkage`] to emit `file`, `skill`, or `tool_result` chunks linked
//! to their causal tool call without cloning verbatim tool outputs.

use crate::harness::paths::{
    canonicalize_file_path, is_skill_file_path, skill_title_from_path, split_file_path,
};
use crate::locale::Locale;
use crate::tokenizer::ChunkTokenBatch;
use crate::tools::json_repair::{format_tool_result_content_owned, try_pretty_print_tool_result};
use crate::tools::linkage::{CausalStep, ToolCallRegistry, is_file_read_tool};
use crate::tools::tool_error::inspect_json_object_wire_error;
use crate::types::{
    ChunkBody, ChunkFlags, ContextCategory, ExtractedChunk, ExtractedChunkCold, ExtractedMedia,
    JsonObject, ModalityWeights, OriginRole, badge,
};

/// Wire-level provenance carried onto emitted tool result and promoted file/skill chunks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ToolResultProvenance {
    pub(crate) origin_role: OriginRole,
    pub(crate) wire_error_hint: Option<bool>,
}

/// Inspects wire-level tool output fields (`is_error`, `status`, `error`) for native failure marks.
#[must_use]
pub(crate) fn extract_wire_error_hint(obj: &JsonObject) -> Option<bool> {
    inspect_json_object_wire_error(obj)
}

/// Request parameters for [`emit_tool_result_chunks_batched`].
#[derive(Debug, Clone)]
pub(crate) struct EmitToolResultRequest<'a> {
    pub(crate) causal_step: CausalStep,
    pub(crate) content: ChunkBody,
    pub(crate) precomputed_span_id: Option<u32>,
    pub(crate) call_id: Option<&'a str>,
    pub(crate) legacy_name: Option<&'a str>,
    pub(crate) order: usize,
    pub(crate) modality_weights: ModalityWeights,
    pub(crate) media: Vec<ExtractedMedia>,
    pub(crate) hash_override: Option<String>,
    pub(crate) allow_positional_xml: bool,
    pub(crate) allow_file_promotion: bool,
    pub(crate) source_locator: Option<String>,
    pub(crate) locale: Locale,
}

/// Deferred token source for [`emit_tool_result_chunks_batched`].
pub(crate) enum ToolResultTokenSource {
    Fixed(u64),
    VerbatimText {
        offset: u64,
    },
    SideText {
        text: String,
        min_text: u64,
        offset: u64,
    },
}

struct PromotedFileEmitCtx<'a> {
    files: &'a [String],
    tool_name: &'a str,
    result_call_ids: &'a [String],
    locator: &'a str,
    prov: ToolResultProvenance,
}

fn emit_promoted_file_chunks(
    req: EmitToolResultRequest<'_>,
    token_source: ToolResultTokenSource,
    ctx: PromotedFileEmitCtx<'_>,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let file_count = ctx.files.len();
    let read_badge = if is_file_read_tool(ctx.tool_name) {
        badge::READ
    } else {
        badge::SHELL
    };
    let primary_path = &ctx.files[0];
    let primary_title = if is_skill_file_path(primary_path) {
        skill_title_from_path(primary_path, req.locale).0
    } else {
        split_file_path(primary_path).0
    };

    let mut order = req.order;
    let first_chunk_idx = out_chunks.len();
    out_chunks.reserve(file_count);
    let mut first_media = Some(req.media);
    let mut first_content = Some(req.content);
    let mut first_hash_override = req.hash_override;
    let fixed_split = match token_source {
        ToolResultTokenSource::Fixed(total) => {
            let fc = file_count as u64;
            Some((total / fc, total % fc))
        }
        _ => None,
    };
    for (idx_f, file_path) in ctx.files.iter().enumerate() {
        let piece_tokens =
            fixed_split.map_or(0, |(base, rem)| base + u64::from((idx_f as u64) < rem));
        let piece_mm = if idx_f == 0 {
            req.modality_weights
        } else {
            ModalityWeights::default()
        };
        let piece_media = if idx_f == 0 {
            first_media.take().unwrap_or_default()
        } else {
            Vec::new()
        };
        let (piece_content, piece_span_id, hash_override) = if idx_f == 0 {
            (
                first_content.take().unwrap_or_default(),
                req.precomputed_span_id,
                first_hash_override.take(),
            )
        } else {
            (
                ChunkBody::Text(
                    req.locale
                        .format_multifile_secondary_note(&primary_title, ctx.locator),
                ),
                None,
                Some(format!(
                    "multifile_secondary:{primary_title}:{}",
                    ctx.locator
                )),
            )
        };
        let norm_path = file_path.trim().replace('\\', "/");
        let canonical_path = canonicalize_file_path(file_path);
        let (category, title, subtitle, badge, merge_key) = if is_skill_file_path(file_path) {
            let (title, subtitle) = skill_title_from_path(file_path, req.locale);
            (
                ContextCategory::Skill,
                title,
                subtitle,
                badge::SKILLS.to_string(),
                format!("skill_read:{norm_path}"),
            )
        } else {
            let (title, subtitle) = split_file_path(file_path);
            (
                ContextCategory::File,
                title,
                subtitle,
                read_badge.to_string(),
                format!("file_{read_badge}:{norm_path}"),
            )
        };
        let flags = if idx_f == 0 {
            ChunkFlags::TOOL_RESULT_ORIGIN
        } else {
            ChunkFlags::EMPTY
        };
        out_chunks.push(ExtractedChunk {
            category,
            title,
            subtitle,
            badge: Some(badge),
            content: piece_content,
            precomputed_span_id: piece_span_id,
            raw_tokens: piece_tokens,
            order_index: order,
            merge_key: Some(merge_key),
            source_ref: Some(ctx.locator.to_string()),
            unit_count: 1,
            modality_weights: piece_mm,
            media: piece_media,
            tool_call_ids: ctx.result_call_ids.to_vec(),
            is_leading_prefix: false,
            origin_role: Some(ctx.prov.origin_role),
            tool_name: Some(ctx.tool_name.to_string()),
            wire_error_hint: ctx.prov.wire_error_hint,
            flags,
            cold: ExtractedChunkCold {
                canonical_path,
                hash_override,
                ..ExtractedChunkCold::default()
            }
            .into_boxed_opt(),
        });
        order += 1;
    }
    match token_source {
        ToolResultTokenSource::Fixed(_) => {}
        ToolResultTokenSource::VerbatimText { offset } => {
            if file_count == 1 {
                batch.push_content(first_chunk_idx, 0, offset, 0);
            } else {
                batch.push_multifile_primary(first_chunk_idx, file_count, 0, offset);
            }
        }
        ToolResultTokenSource::SideText {
            text,
            min_text,
            offset,
        } => {
            if file_count == 1 {
                batch.push_side_text(first_chunk_idx, text, min_text, offset, 0);
            } else {
                batch.push_multifile_side_text(first_chunk_idx, file_count, text, min_text, offset);
            }
        }
    }
    order
}

/// Emits categorized `file`, `skill`, or `tool_result` chunks directly into `out_chunks`, deferring
/// tokenization into `batch` without cloning verbatim tool output text.
pub(crate) fn emit_tool_result_chunks_batched(
    mut req: EmitToolResultRequest<'_>,
    token_source: ToolResultTokenSource,
    prov: ToolResultProvenance,
    registry: &mut ToolCallRegistry,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let locator = req
        .source_locator
        .take()
        .unwrap_or_else(|| format!("messages[{}]", req.causal_step.0));
    let call_ref = registry.lookup(
        req.call_id,
        req.legacy_name,
        req.causal_step,
        req.allow_positional_xml,
    );
    let result_call_ids: Vec<String> = call_ref
        .as_ref()
        .and_then(|r| r.link_id.clone())
        .into_iter()
        .collect();
    let fallback_name = req
        .legacy_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown_tool");
    let tool_name = call_ref
        .as_ref()
        .map(|r| r.name.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_name)
        .to_string();

    if req.allow_file_promotion
        && let Some(ref matched) = call_ref
        && !matched.files.is_empty()
    {
        return emit_promoted_file_chunks(
            req,
            token_source,
            PromotedFileEmitCtx {
                files: &matched.files,
                tool_name: &tool_name,
                result_call_ids: &result_call_ids,
                locator: &locator,
                prov,
            },
            out_chunks,
            batch,
        );
    }

    let order = req.order;

    let chunk_idx = out_chunks.len();
    let (content, span_id, raw_tokens, hash_override) = match token_source {
        ToolResultTokenSource::Fixed(fixed) => (
            ChunkBody::Text(format_tool_result_content_owned(req.content.into_text())),
            None,
            fixed,
            req.hash_override.map(format_tool_result_content_owned),
        ),
        ToolResultTokenSource::VerbatimText { offset } => match req.content {
            elided @ ChunkBody::ElidedSummary { .. } => {
                batch.push_content(chunk_idx, 0, offset, 0);
                (elided, req.precomputed_span_id, 0, req.hash_override)
            }
            ChunkBody::Text(raw_text) => {
                if let Some(pretty) = try_pretty_print_tool_result(&raw_text) {
                    batch.push_side_text_with_span(
                        chunk_idx,
                        raw_text,
                        req.precomputed_span_id,
                        0,
                        offset,
                        0,
                    );
                    (ChunkBody::Text(pretty), None, 0, req.hash_override)
                } else {
                    batch.push_content(chunk_idx, 0, offset, 0);
                    (
                        ChunkBody::Text(raw_text),
                        req.precomputed_span_id,
                        0,
                        req.hash_override,
                    )
                }
            }
        },
        ToolResultTokenSource::SideText {
            text,
            min_text,
            offset,
        } => {
            batch.push_side_text(chunk_idx, text, min_text, offset, 0);
            (
                ChunkBody::Text(format_tool_result_content_owned(req.content.into_text())),
                None,
                0,
                req.hash_override.map(format_tool_result_content_owned),
            )
        }
    };
    out_chunks.push(ExtractedChunk {
        category: ContextCategory::ToolResult,
        title: tool_name.clone(),
        subtitle: None,
        badge: Some(badge::RESULT.to_string()),
        content,
        precomputed_span_id: span_id,
        raw_tokens,
        order_index: order,
        merge_key: Some(tool_name.clone()),
        source_ref: Some(locator),
        unit_count: 1,
        modality_weights: req.modality_weights,
        media: req.media,
        tool_call_ids: result_call_ids,
        is_leading_prefix: false,
        origin_role: Some(prov.origin_role),
        tool_name: Some(tool_name),
        wire_error_hint: prov.wire_error_hint,
        flags: ChunkFlags::TOOL_RESULT_ORIGIN,
        cold: hash_override.and_then(ExtractedChunkCold::from_hash_override),
    });
    order + 1
}
