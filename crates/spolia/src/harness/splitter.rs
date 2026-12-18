//! Template-driven generic section splitting engine executing any [`HarnessRegistry`].
//!
//! Orchestrates template-driven section splitting and dynamic runtime boundary separation with zero hardcoded vendor literals.

use std::borrow::Cow;

use crate::harness::rule_exec::execute_registry_rules;
use crate::harness::span_tracker::{SpanClaimTracker, TextSpan};
use crate::locale::Locale;
use crate::registry::harness::{CompiledDynamicBoundary, HarnessRegistry};
use crate::registry::harness_templates::RuleScope;
use crate::tokenizer::ChunkTokenBatch;
#[cfg(test)]
use crate::tokenizer::TokenCounter;
use crate::types::{
    ChunkBody, ChunkFlags, ContextCategory, ExtractedChunk, ExtractedChunkCold, ExtractedMedia,
    MESSAGE_OVERHEAD_TOKENS, ModalityWeights, OriginRole,
};

/// Input arguments for [`split_annotated_text`].
pub struct SplitTextRequest<'a> {
    /// Raw message text to split (owned strings are moved zero-copy when unsplit).
    pub text: Cow<'a, str>,
    /// Optional Stage-0 precomputed span index preserved when `text` emits unsplit and untrimmed.
    pub precomputed_span_id: Option<u32>,
    /// True for `system` / `developer` scope; false for `user` scope.
    pub is_system: bool,
    /// Category assigned to remaining static/dynamic text.
    pub fallback_category: ContextCategory,
    /// Title assigned to remaining static text.
    pub fallback_title: &'a str,
    /// Optional subtitle inherited by fallback and `use_fallback_subtitle` rules.
    pub fallback_subtitle: Option<&'a str>,
    /// Optional badge assigned to remaining static text.
    pub fallback_badge: Option<&'a str>,
    /// Active locale for fallback path titles.
    pub locale: Locale,
    /// Attached multimodal token weights kept on the static chunk.
    pub modality_weights: ModalityWeights,
    /// Attached media entries kept on the static chunk.
    pub media: Vec<ExtractedMedia>,
    /// Starting chronological `order_index`.
    pub start_order: usize,
    /// Active compiled rule registry.
    pub registry: &'a HarnessRegistry,
    /// Marks emitted chunks as part of the leading prefix.
    pub is_leading_prefix: bool,
}

impl std::fmt::Debug for SplitTextRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplitTextRequest")
            .field("text_len", &self.text.len())
            .field("is_system", &self.is_system)
            .field("fallback_category", &self.fallback_category)
            .field("fallback_title", &self.fallback_title)
            .field("fallback_subtitle", &self.fallback_subtitle)
            .field("fallback_badge", &self.fallback_badge)
            .field("locale", &self.locale)
            .field("modality_weights", &self.modality_weights)
            .field("media_count", &self.media.len())
            .field("start_order", &self.start_order)
            .field("is_leading_prefix", &self.is_leading_prefix)
            .finish()
    }
}

fn resolve_dynamic_boundary<'a>(
    tracker: &SpanClaimTracker<'_>,
    registry: &'a HarnessRegistry,
    scope: RuleScope,
) -> Option<(usize, &'a CompiledDynamicBoundary)> {
    let boundaries = registry.dynamic_boundaries();
    if !boundaries.iter().any(|b| b.scopes.contains(scope)) {
        return None;
    }
    let text = tracker.text();
    for &(h_start, h_end, level, _) in &tracker.headings {
        let line = text[h_start..h_end].trim_end_matches('\r');
        for rule in boundaries {
            if rule.scopes.contains(scope) && level == rule.level && rule.heading_re.is_match(line)
            {
                return Some((h_start, rule));
            }
        }
    }
    None
}

struct GapCollector<'a> {
    text: &'a str,
    dynamic_boundary: Option<usize>,
    static_parts: Vec<&'a str>,
    first_static_pos: Option<usize>,
    dynamic_parts: Vec<&'a str>,
    first_dynamic_pos: Option<usize>,
}

impl<'a> GapCollector<'a> {
    fn new(text: &'a str, dynamic_boundary: Option<usize>) -> Self {
        Self {
            text,
            dynamic_boundary,
            static_parts: Vec::new(),
            first_static_pos: None,
            dynamic_parts: Vec::new(),
            first_dynamic_pos: None,
        }
    }

    fn push_gap(&mut self, gap_start: usize, gap_end: usize) {
        if gap_end <= gap_start {
            return;
        }
        if let Some(boundary) = self.dynamic_boundary
            && gap_start < boundary
            && boundary < gap_end
        {
            self.push_gap(gap_start, boundary);
            self.push_gap(boundary, gap_end);
            return;
        }
        let segment = self.text[gap_start..gap_end].trim();
        if segment.is_empty() {
            return;
        }
        if let Some(boundary) = self.dynamic_boundary
            && gap_start >= boundary
        {
            if self.first_dynamic_pos.is_none() {
                self.first_dynamic_pos = Some(gap_start);
            }
            self.dynamic_parts.push(segment);
        } else {
            if self.first_static_pos.is_none() {
                self.first_static_pos = Some(gap_start);
            }
            self.static_parts.push(segment);
        }
    }
}

struct SplitAnalysis<'r> {
    static_opt: Option<String>,
    dynamic_text: String,
    dynamic_rule: Option<&'r CompiledDynamicBoundary>,
    first_static_pos: Option<usize>,
    first_dynamic_pos: Option<usize>,
    spans: Vec<TextSpan>,
}

fn analyze_tracker_gaps<'r>(
    active_tracker: &mut SpanClaimTracker<'_>,
    is_owned: bool,
    registry: &'r HarnessRegistry,
    active_scope: RuleScope,
    fallback_subtitle: Option<&str>,
    locale: Locale,
) -> SplitAnalysis<'r> {
    execute_registry_rules(
        active_tracker,
        registry,
        active_scope,
        fallback_subtitle,
        locale,
    );

    let boundary_hit = resolve_dynamic_boundary(active_tracker, registry, active_scope);
    let dynamic_boundary_pos = boundary_hit.map(|(pos, _)| pos);
    let dynamic_rule = boundary_hit.map(|(_, rule)| rule);

    let raw_text = active_tracker.text();
    let mut collector = GapCollector::new(raw_text, dynamic_boundary_pos);
    let mut cursor = 0usize;
    for span in active_tracker.spans() {
        collector.push_gap(cursor, span.start);
        cursor = cursor.max(span.end);
    }
    collector.push_gap(cursor, raw_text.len());

    let can_move_whole = active_tracker.spans().is_empty()
        && dynamic_boundary_pos.is_none()
        && collector.static_parts.len() == 1
        && collector.static_parts[0].len() == raw_text.len();
    let static_opt = (!can_move_whole).then(|| collector.static_parts.join("\n\n"));
    let dynamic_text = collector.dynamic_parts.join("\n\n");
    let spans = if is_owned {
        active_tracker.take_spans()
    } else {
        active_tracker.spans().to_vec()
    };

    SplitAnalysis {
        static_opt,
        dynamic_text,
        dynamic_rule,
        first_static_pos: collector.first_static_pos,
        first_dynamic_pos: collector.first_dynamic_pos,
        spans,
    }
}

fn fast_unsplit_analysis<'r>(raw_text: &str) -> SplitAnalysis<'r> {
    let trimmed = raw_text.trim();
    let (static_opt, first_static_pos) = if trimmed.is_empty() {
        (Some(String::new()), None)
    } else if trimmed.len() == raw_text.len() {
        (None, Some(0))
    } else {
        (Some(trimmed.to_string()), Some(0))
    };
    SplitAnalysis {
        static_opt,
        dynamic_text: String::new(),
        dynamic_rule: None,
        first_static_pos,
        first_dynamic_pos: None,
        spans: Vec::new(),
    }
}

struct SplitHashOverrides {
    static_ov: Option<String>,
    dynamic_ov: Option<String>,
    span_ovs: Vec<Option<String>>,
}

struct SplitOverrideCtx<'a> {
    static_text: &'a str,
    static_moved_whole: bool,
    dynamic_text: &'a str,
    emit_dynamic: bool,
    spans_to_emit: &'a [TextSpan],
    registry: &'a HarnessRegistry,
    active_scope: RuleScope,
    fallback_subtitle: Option<&'a str>,
}

fn resolve_split_hash_overrides(
    hash_override: Option<String>,
    ctx: &SplitOverrideCtx<'_>,
) -> SplitHashOverrides {
    match hash_override {
        None => SplitHashOverrides {
            static_ov: None,
            dynamic_ov: None,
            span_ovs: Vec::new(),
        },
        Some(en_raw) if ctx.spans_to_emit.is_empty() && !ctx.emit_dynamic => {
            let candidate = if ctx.static_moved_whole {
                en_raw
            } else {
                en_raw.trim().to_string()
            };
            SplitHashOverrides {
                static_ov: (candidate != ctx.static_text).then_some(candidate),
                dynamic_ov: None,
                span_ovs: Vec::new(),
            }
        }
        Some(en_raw) => {
            let mut en_tracker = SpanClaimTracker::new(&en_raw);
            let en_analysis = analyze_tracker_gaps(
                &mut en_tracker,
                true,
                ctx.registry,
                ctx.active_scope,
                ctx.fallback_subtitle,
                Locale::En,
            );
            let en_static = en_analysis.static_opt.unwrap_or(en_raw);
            let emitted_zh = ctx
                .spans_to_emit
                .iter()
                .filter(|s| s.category.is_some())
                .count();
            let en_emitted: Vec<String> = en_analysis
                .spans
                .into_iter()
                .filter(|s| s.category.is_some())
                .map(|s| s.content)
                .collect();
            let span_ovs = if en_emitted.len() == emitted_zh {
                en_emitted.into_iter().map(Some).collect()
            } else {
                Vec::new()
            };
            SplitHashOverrides {
                static_ov: (en_static != ctx.static_text).then_some(en_static),
                dynamic_ov: (en_analysis.dynamic_text != ctx.dynamic_text)
                    .then_some(en_analysis.dynamic_text),
                span_ovs,
            }
        }
    }
}

fn build_emitted_span_entry(
    span: TextSpan,
    span_hash_ov: Option<String>,
    is_leading_prefix: bool,
    origin_role: Option<OriginRole>,
) -> Option<(usize, ExtractedChunk, u64, u64)> {
    let category = span.category?;
    let flags = if span.is_compaction {
        ChunkFlags::COMPACTION
    } else {
        ChunkFlags::EMPTY
    };
    let hash_override = span_hash_ov.filter(|en| en != &span.content);
    Some((
        span.start,
        ExtractedChunk {
            category,
            title: span.title,
            subtitle: span.subtitle,
            badge: span.badge,
            content: ChunkBody::Text(span.content),
            is_leading_prefix,
            origin_role,
            flags,
            cold: ExtractedChunkCold {
                rule_id: span.rule_id,
                harness: span.harness,
                outer_harnesses: span.outer_harnesses,
                canonical_path: span.canonical_path,
                hash_override,
                ..ExtractedChunkCold::default()
            }
            .into_boxed_opt(),
            ..ExtractedChunk::default()
        },
        0,
        1,
    ))
}

/// Splits `req.text` into ordered [`ExtractedChunk`] items, appending them into `out_chunks`
/// and deferring their token counts into `batch` for single-scope cross-message reduction.
pub(crate) fn split_annotated_text_batched<'a>(
    req: SplitTextRequest<'a>,
    external_tracker: Option<&mut SpanClaimTracker<'a>>,
    origin_role: Option<OriginRole>,
    starts_user_turn: bool,
    hash_override: Option<String>,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) -> (usize, usize) {
    let active_scope = if req.is_system {
        RuleScope::System
    } else {
        RuleScope::User
    };
    let raw_len = req.text.len();

    let analysis = match external_tracker {
        Some(tracker) => analyze_tracker_gaps(
            tracker,
            false,
            req.registry,
            active_scope,
            req.fallback_subtitle,
            req.locale,
        ),
        None if !req.registry.has_rules_for_scope(active_scope) => {
            fast_unsplit_analysis(req.text.as_ref())
        }
        None => {
            let mut owned = SpanClaimTracker::new(req.text.as_ref());
            analyze_tracker_gaps(
                &mut owned,
                true,
                req.registry,
                active_scope,
                req.fallback_subtitle,
                req.locale,
            )
        }
    };

    let static_moved_whole = analysis.static_opt.is_none();
    let static_span_id = static_moved_whole
        .then_some(req.precomputed_span_id)
        .flatten();
    let static_text = analysis.static_opt.unwrap_or_else(|| req.text.into_owned());
    let dynamic_text = analysis.dynamic_text;
    let dynamic_rule = analysis.dynamic_rule;
    let first_static_pos = analysis.first_static_pos;
    let first_dynamic_pos = analysis.first_dynamic_pos;
    let spans_to_emit = analysis.spans;
    let emit_static =
        !static_text.is_empty() || req.modality_weights.total() > 0 || !req.media.is_empty();
    let emit_dynamic = !dynamic_text.is_empty() && dynamic_rule.is_some();

    let SplitHashOverrides {
        static_ov: static_hash_ov,
        dynamic_ov: dynamic_hash_ov,
        span_ovs: span_hash_ovs,
    } = resolve_split_hash_overrides(
        hash_override,
        &SplitOverrideCtx {
            static_text: &static_text,
            static_moved_whole,
            dynamic_text: &dynamic_text,
            emit_dynamic,
            spans_to_emit: &spans_to_emit,
            registry: req.registry,
            active_scope,
            fallback_subtitle: req.fallback_subtitle,
        },
    );

    let cap = usize::from(emit_static) + usize::from(emit_dynamic) + spans_to_emit.len();
    let mut ordered_entries: Vec<(usize, ExtractedChunk, u64, u64)> = Vec::with_capacity(cap);

    if emit_static {
        let pos = first_static_pos.unwrap_or(0);
        let offset = req.modality_weights.total() + MESSAGE_OVERHEAD_TOKENS;
        ordered_entries.push((
            pos,
            ExtractedChunk {
                category: req.fallback_category,
                title: req.fallback_title.to_string(),
                subtitle: req.fallback_subtitle.map(ToString::to_string),
                badge: req.fallback_badge.map(ToString::to_string),
                content: ChunkBody::Text(static_text),
                precomputed_span_id: static_span_id,
                modality_weights: req.modality_weights,
                media: req.media,
                is_leading_prefix: req.is_leading_prefix,
                origin_role,
                cold: static_hash_ov.and_then(ExtractedChunkCold::from_hash_override),
                ..ExtractedChunk::default()
            },
            offset,
            0,
        ));
    }

    if emit_dynamic && let Some(dyn_rule) = dynamic_rule {
        let pos = first_dynamic_pos.unwrap_or(raw_len);
        ordered_entries.push((
            pos,
            ExtractedChunk {
                category: req.fallback_category,
                title: dyn_rule.title.clone(),
                subtitle: dyn_rule.subtitle.clone(),
                badge: Some(dyn_rule.badge.clone()),
                content: ChunkBody::Text(dynamic_text),
                is_leading_prefix: req.is_leading_prefix,
                origin_role,
                flags: ChunkFlags::DYNAMIC_BOUNDARY,
                cold: ExtractedChunkCold {
                    rule_id: Some(dyn_rule.name.clone()),
                    harness: dyn_rule.harness.clone(),
                    hash_override: dynamic_hash_ov,
                    ..ExtractedChunkCold::default()
                }
                .into_boxed_opt(),
                ..ExtractedChunk::default()
            },
            0,
            1,
        ));
    }

    let mut span_ov_iter = span_hash_ovs.into_iter();
    for span in spans_to_emit {
        if span.category.is_none() {
            continue;
        }
        if let Some(entry) = build_emitted_span_entry(
            span,
            span_ov_iter.next().flatten(),
            req.is_leading_prefix,
            origin_role,
        ) {
            ordered_entries.push(entry);
        }
    }

    ordered_entries.sort_by_key(|(pos, _, _, _)| *pos);
    let emitted = ordered_entries.len();
    out_chunks.reserve(emitted);
    for (idx, (_, mut chunk, offset, min_total)) in ordered_entries.into_iter().enumerate() {
        chunk.order_index = req.start_order + idx;
        if idx == 0 && starts_user_turn {
            chunk.set_starts_user_turn(true);
        }
        let chunk_idx = out_chunks.len();
        out_chunks.push(chunk);
        batch.push_content(chunk_idx, 0, offset, min_total);
    }
    (emitted, req.start_order + emitted)
}

/// Splits `req.text` into ordered [`ExtractedChunk`] items according to `req.registry`.
#[cfg(test)]
pub(crate) fn split_annotated_text<'a>(
    req: SplitTextRequest<'a>,
    tokenizer: &dyn TokenCounter,
    external_tracker: Option<&mut SpanClaimTracker<'a>>,
) -> (Vec<ExtractedChunk>, usize) {
    let mut chunks = Vec::new();
    let mut batch = ChunkTokenBatch::new();
    let (_, next_order) = split_annotated_text_batched(
        req,
        external_tracker,
        None,
        false,
        None,
        &mut chunks,
        &mut batch,
    );
    batch.resolve(&mut chunks, tokenizer);
    (chunks, next_order)
}
