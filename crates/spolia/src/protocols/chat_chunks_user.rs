//! User-turn chunk extraction, XML tool-response splitting, and synthetic media gap classification.
//!
//! Pairs with [`crate::protocols::chat_chunks`] to keep every protocol chunk builder strictly below 600 lines.

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::Regex;
use rustc_hash::FxHashSet;

use crate::harness::SplitTextRequest;
use crate::harness::splitter::split_annotated_text_batched;
use crate::protocols::turn_sink::TurnCursor;
use crate::registry::protocol::ExtractContext;
use crate::tokenizer::ChunkTokenBatch;
use crate::tools::json_repair::format_tool_result_content;
use crate::tools::linkage::{CausalStep, ToolCallRegistry};
use crate::tools::linkage_emit::{
    EmitToolResultRequest, ToolResultProvenance, ToolResultTokenSource,
    emit_tool_result_chunks_batched,
};
use crate::tools::preextract::PreExtractedMessage;
use crate::tools::xml_responses::{
    ParsedXmlToolResponse, UserContentSegment, try_split_xml_tool_responses_from_user_text,
};
use crate::types::json_util::compile_static_regex;
use crate::types::{
    ChunkBody, ContextCategory, ExtractedChunk, ExtractedMedia, MESSAGE_OVERHEAD_TOKENS,
    ModalityWeights, OriginRole, badge,
};

pub(crate) static SYNTHETIC_MEDIA_PLACEHOLDER_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"\A\[(?:图片 #\d+|Image #\d+|音频 #\d+|Audio #\d+|视频 #\d+(?: \(\d+ 帧\))?|Video #\d+(?: \(\d+ frames\))?|文件附件 #\d+: [^\r\n]+|File Attachment #\d+: [^\r\n]+)\]\z",
    )
});

fn is_synthetic_media_gap(gap_text: &str, has_multimodal: bool) -> bool {
    if !has_multimodal {
        return false;
    }
    let mut saw_line = false;
    for raw_line in gap_text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        saw_line = true;
        if !SYNTHETIC_MEDIA_PLACEHOLDER_RE.is_match(trimmed) {
            return false;
        }
    }
    saw_line
}

/// Request arguments for [`extract_user_message_chunks_owned_batched`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct UserMessageExtractArgs<'a> {
    pub(crate) cursor: TurnCursor,
    pub(crate) causal_step: CausalStep,
    pub(crate) known_call_ids: &'a FxHashSet<String>,
    pub(crate) known_tool_names: &'a FxHashSet<String>,
    pub(crate) source_locator: Option<&'a str>,
}

struct UserProseSpan<'a> {
    body: String,
    span_id: Option<u32>,
    hash_override: Option<String>,
    user_title: &'a str,
    locator: &'a str,
    modality_weights: ModalityWeights,
    media: Vec<ExtractedMedia>,
    start_order: usize,
    mark_turn: bool,
}

fn emit_user_prose_span(
    span: UserProseSpan<'_>,
    ctx: &ExtractContext<'_>,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> (usize, usize, bool) {
    let start_idx = out_chunks.len();
    let (emitted_count, next_order) = split_annotated_text_batched(
        SplitTextRequest {
            text: Cow::Owned(span.body),
            precomputed_span_id: span.span_id,
            is_system: false,
            fallback_category: ContextCategory::Message,
            fallback_title: span.user_title,
            fallback_subtitle: Some(span.locator),
            fallback_badge: Some(badge::USER),
            locale: ctx.locale,
            modality_weights: span.modality_weights,
            media: span.media,
            start_order: span.start_order,
            registry: ctx.harness_registry,
            is_leading_prefix: false,
        },
        None,
        Some(OriginRole::User),
        false,
        span.hash_override,
        out_chunks,
        batch,
    );
    let saw_user = out_chunks[start_idx..]
        .iter()
        .any(|c| c.category == ContextCategory::Message && c.badge.as_deref() == Some(badge::USER));
    if span.mark_turn && saw_user && emitted_count > 0 {
        out_chunks[start_idx].set_starts_user_turn(true);
    }
    (emitted_count, next_order, saw_user)
}

fn collect_synthetic_media_placeholders(
    segments: &[UserContentSegment],
) -> (Vec<String>, Vec<String>) {
    let mut synthetic_placeholders = Vec::new();
    let mut doc_placeholders = Vec::new();
    for seg in segments {
        if let UserContentSegment::TextGap(gap) = seg {
            for raw_ln in gap.lines() {
                let ln = raw_ln.trim();
                if !ln.is_empty() {
                    synthetic_placeholders.push(ln.to_string());
                    if ln.starts_with("[文件附件 #") || ln.starts_with("[File Attachment #") {
                        doc_placeholders.push(ln.to_string());
                    }
                }
            }
        }
    }
    (synthetic_placeholders, doc_placeholders)
}

struct XmlUserSegmentState<'a> {
    causal_step: CausalStep,
    locator: &'a str,
    modality_weights: ModalityWeights,
    has_real_text_gap: bool,
    synthetic_placeholders: Vec<String>,
    doc_placeholders: Vec<String>,
    en_synthetic_placeholders: Vec<String>,
    en_doc_placeholders: Vec<String>,
    media_pending: bool,
    overhead_pending: bool,
    pending_media: Option<Vec<ExtractedMedia>>,
}

fn emit_xml_tool_response_segment(
    resp: ParsedXmlToolResponse,
    state: &mut XmlUserSegmentState<'_>,
    order: usize,
    locale: crate::locale::Locale,
    registry: &mut ToolCallRegistry,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let attach_media = !state.has_real_text_gap && state.media_pending;
    let seg_mm = if attach_media {
        state.modality_weights
    } else {
        ModalityWeights::default()
    };
    let seg_media = if attach_media {
        state.pending_media.take().unwrap_or_default()
    } else {
        Vec::new()
    };
    if attach_media {
        state.media_pending = false;
    }
    let seg_overhead = if !state.has_real_text_gap && state.overhead_pending {
        MESSAGE_OVERHEAD_TOKENS
    } else {
        0
    };
    if seg_overhead > 0 {
        state.overhead_pending = false;
    }
    let mut seg_text = resp.content;
    let mut seg_hash_override = None;
    if attach_media {
        if seg_text.is_empty() && !state.synthetic_placeholders.is_empty() {
            seg_text = state.synthetic_placeholders.join("\n");
            if !state.en_synthetic_placeholders.is_empty() {
                let en = state.en_synthetic_placeholders.join("\n");
                seg_hash_override = (en != seg_text).then_some(en);
            }
        } else if !seg_text.is_empty() && !state.doc_placeholders.is_empty() {
            let formatted = format_tool_result_content(&seg_text);
            seg_text = format!("{formatted}\n\n{}", state.doc_placeholders.join("\n"));
            if !state.en_doc_placeholders.is_empty() {
                let en = format!("{formatted}\n\n{}", state.en_doc_placeholders.join("\n"));
                seg_hash_override = (en != seg_text).then_some(en);
            }
        }
    }
    emit_tool_result_chunks_batched(
        EmitToolResultRequest {
            causal_step: state.causal_step,
            content: ChunkBody::Text(seg_text),
            precomputed_span_id: None,
            call_id: resp.call_id.as_deref(),
            legacy_name: resp.name.as_deref(),
            order,
            modality_weights: seg_mm,
            media: seg_media,
            hash_override: seg_hash_override,
            allow_positional_xml: true,
            allow_file_promotion: true,
            source_locator: Some(state.locator.to_string()),
            locale,
        },
        ToolResultTokenSource::SideText {
            text: resp.raw_xml,
            min_text: 1,
            offset: seg_mm.total() + seg_overhead,
        },
        ToolResultProvenance {
            origin_role: OriginRole::User,
            wire_error_hint: None,
        },
        registry,
        out_chunks,
        batch,
    )
}

/// Owned zero-copy batched user-message extractor moving `prepared_msg.text` directly.
pub(crate) fn extract_user_message_chunks_owned_batched(
    prepared_msg: PreExtractedMessage,
    args: UserMessageExtractArgs<'_>,
    registry: &mut ToolCallRegistry,
    ctx: &ExtractContext<'_>,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> TurnCursor {
    let PreExtractedMessage {
        msg_idx,
        content,
        precomputed_span_id,
        modality_weights,
        media,
        hash_override,
        ..
    } = prepared_msg;
    let text = content.into_text();
    let default_locator = format!("messages[{msg_idx}]");
    let locator = args.source_locator.unwrap_or(&default_locator);
    let mut cursor = args.cursor;
    let candidate_seq = cursor.dialog_seq + 1;
    let user_title = ctx.locale.format_message_title(candidate_seq, "user");

    let xml_segments = try_split_xml_tool_responses_from_user_text(
        &text,
        Some(args.known_call_ids),
        Some(args.known_tool_names),
        None,
    );
    let Some(segments) = xml_segments else {
        let (_, next_order, saw_user) = emit_user_prose_span(
            UserProseSpan {
                body: text,
                span_id: precomputed_span_id,
                hash_override,
                user_title: &user_title,
                locator,
                modality_weights,
                media,
                start_order: cursor.order,
                mark_turn: true,
            },
            ctx,
            out_chunks,
            batch,
        );
        if saw_user {
            cursor.dialog_seq = candidate_seq;
        }
        cursor.order = next_order;
        return cursor;
    };

    let has_multimodal = modality_weights.total() > 0 || !media.is_empty();
    let has_real_text_gap = segments.iter().any(|seg| match seg {
        UserContentSegment::TextGap(gap) => !is_synthetic_media_gap(gap, has_multimodal),
        UserContentSegment::ToolResponse(_) => false,
    });
    let en_segments = hash_override.as_deref().and_then(|en_text| {
        try_split_xml_tool_responses_from_user_text(
            en_text,
            Some(args.known_call_ids),
            Some(args.known_tool_names),
            None,
        )
    });
    let (synthetic_placeholders, doc_placeholders) = if has_real_text_gap {
        (Vec::new(), Vec::new())
    } else {
        collect_synthetic_media_placeholders(&segments)
    };
    let (en_synthetic_placeholders, en_doc_placeholders) = if has_real_text_gap {
        (Vec::new(), Vec::new())
    } else {
        en_segments.as_deref().map_or(
            (Vec::new(), Vec::new()),
            collect_synthetic_media_placeholders,
        )
    };
    let zh_gap_count = segments
        .iter()
        .filter(|s| matches!(s, UserContentSegment::TextGap(_)))
        .count();
    let en_gaps: Vec<String> = if has_real_text_gap {
        let collected: Vec<String> = en_segments
            .unwrap_or_default()
            .into_iter()
            .filter_map(|s| match s {
                UserContentSegment::TextGap(g) => Some(g),
                UserContentSegment::ToolResponse(_) => None,
            })
            .collect();
        if collected.len() == zh_gap_count {
            collected
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let mut en_gap_iter = en_gaps.into_iter();

    let mut state = XmlUserSegmentState {
        causal_step: args.causal_step,
        locator,
        modality_weights,
        has_real_text_gap,
        synthetic_placeholders,
        doc_placeholders,
        en_synthetic_placeholders,
        en_doc_placeholders,
        media_pending: true,
        overhead_pending: true,
        pending_media: Some(media),
    };
    let mut user_dialog_emitted = false;

    for seg in segments {
        match seg {
            UserContentSegment::TextGap(gap_text) => {
                let gap_hash_override = en_gap_iter.next().filter(|en| en != &gap_text);
                if !state.has_real_text_gap {
                    continue;
                }
                let seg_mm = if state.media_pending {
                    state.modality_weights
                } else {
                    ModalityWeights::default()
                };
                let seg_media = if state.media_pending {
                    state.pending_media.take().unwrap_or_default()
                } else {
                    Vec::new()
                };
                state.media_pending = false;
                let (emitted_count, next_order, saw_user) = emit_user_prose_span(
                    UserProseSpan {
                        body: gap_text,
                        span_id: None,
                        hash_override: gap_hash_override,
                        user_title: &user_title,
                        locator,
                        modality_weights: seg_mm,
                        media: seg_media,
                        start_order: cursor.order,
                        mark_turn: !user_dialog_emitted,
                    },
                    ctx,
                    out_chunks,
                    batch,
                );
                cursor.order = next_order;
                if emitted_count > 0 {
                    state.overhead_pending = false;
                }
                if saw_user {
                    user_dialog_emitted = true;
                }
            }
            UserContentSegment::ToolResponse(resp) => {
                cursor.order = emit_xml_tool_response_segment(
                    resp,
                    &mut state,
                    cursor.order,
                    ctx.locale,
                    registry,
                    out_chunks,
                    batch,
                );
            }
        }
    }

    if user_dialog_emitted {
        cursor.dialog_seq = candidate_seq;
    }
    cursor
}

/// Collects known called and declared tool names (excluding `json_schema`) for XML response disambiguation.
#[must_use]
pub(crate) fn collect_known_tool_names(
    registry: &ToolCallRegistry,
    tool_chunks: &[ExtractedChunk],
) -> FxHashSet<String> {
    let mut known = registry.clone_known_tool_names();
    for tool_chunk in tool_chunks {
        if tool_chunk.badge.as_deref() == Some(badge::SCHEMA) {
            continue;
        }
        if let Some(ref source_ref) = tool_chunk.source_ref
            && !source_ref.is_empty()
        {
            known.insert(source_ref.clone());
        }
        if !tool_chunk.title.is_empty() {
            known.insert(tool_chunk.title.clone());
        }
    }
    known
}
