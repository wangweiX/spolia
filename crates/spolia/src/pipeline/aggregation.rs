//! Prefix-cache coordinate attribution and insertion-ordered item aggregation.
//!
//! Computes exact per-chunk token offsets, cached token splits, locale-neutral folded content hashes,
//! tool error classifications, and constituent [`AnalysisItemSpan`] slices.

use std::cmp::Reverse;

use indexmap::{IndexMap, IndexSet};
use rustc_hash::FxHashMap;

use crate::json_ingress::precomputed::PrecomputedTextStats;
use crate::json_ingress::text_fingerprint::{
    compute_chunk_fingerprint, compute_chunk_fingerprint_parallel, fold_chunk_hashes,
};
use crate::locale::Locale;
use crate::pipeline::stream_plan::{
    BoundedContent, BoundedStreamContent, ItemStreamPlan, extract_media_stream_plans,
    maybe_shrink_excess, sanitize_output_media_urls, write_merged_entry_header,
};
use crate::pipeline::telemetry::{ChunkCacheSlice, ChunkTelemetry, combine_cache_statuses};
use crate::tokenizer::ParallelExecutor;
use crate::tools::tool_error::detect_structured_json_error;
use crate::types::{
    AnalysisItem, AnalysisItemSpan, CATEGORY_ORDER, CalibratedChunkTokens, ChunkBody,
    ContextCategory, ExtractedChunk, ExtractedMedia, MediaUrlPolicy, TextFingerprint,
    count_utf8_chars,
};

/// Options controlling item aggregation, precomputed stat reuse, URL redaction, and `SummaryOnly` omission.
#[derive(Clone, Copy)]
pub(crate) struct AggregateOptions<'a> {
    pub(crate) has_cache_hit: bool,
    pub(crate) locale: Locale,
    pub(crate) precomputed: Option<&'a PrecomputedTextStats>,
    pub(crate) include_content: bool,
    pub(crate) stream_full_spans: bool,
    pub(crate) collect_telemetry: bool,
    pub(crate) max_content_chars: Option<usize>,
    pub(crate) media_url_policy: MediaUrlPolicy,
    pub(crate) max_media_url_chars: Option<usize>,
    pub(crate) bpe_max_threads: usize,
    pub(crate) parallel_executor: &'a dyn ParallelExecutor,
}

/// Aggregated [`AnalysisItem`] list paired with unified per-chunk and per-item telemetry
/// consumed by Stage-6 diagnostic insight passes.
pub(crate) struct AggregatedItemsOutput {
    pub(crate) items: Vec<AnalysisItem>,
    pub(crate) stream_plans: Vec<ItemStreamPlan>,
    pub(crate) telemetry: Vec<ChunkTelemetry>,
    pub(crate) item_body_ascii: FxHashMap<String, (usize, usize)>,
}

#[inline]
fn resolve_chars_and_fingerprint(
    chunk: &ExtractedChunk,
    opts: AggregateOptions<'_>,
) -> (usize, usize, TextFingerprint) {
    let hash_ov = chunk.hash_override();
    match &chunk.content {
        ChunkBody::ElidedSummary { chars, fp, .. } => match hash_ov {
            Some(ov) => {
                let (out_fp, norm_chars) = compute_chunk_fingerprint("", Some(ov), Some(*fp));
                (*chars, norm_chars.unwrap_or(*chars), out_fp)
            }
            None => (*chars, *chars, *fp),
        },
        ChunkBody::Text(text) => {
            let pre = chunk.precomputed_span_id.and_then(|id| {
                opts.precomputed
                    .and_then(|s| s.get_span_chars_and_fingerprint(id))
            });
            let (fp, norm_chars) = compute_chunk_fingerprint_parallel(
                text,
                hash_ov,
                pre.and_then(|(_, p)| p),
                opts.bpe_max_threads,
                opts.parallel_executor,
            );
            let chars = pre.map_or_else(
                || {
                    if norm_chars.is_none() && hash_ov.is_none() && fp.ascii_chars == text.len() {
                        text.len()
                    } else {
                        count_utf8_chars(text)
                    }
                },
                |(c, _)| c,
            );
            (chars, norm_chars.unwrap_or(chars), fp)
        }
    }
}

#[inline]
fn resolve_chunk_is_error(chunk: &ExtractedChunk, fp: TextFingerprint) -> bool {
    if chunk.category != ContextCategory::ToolResult {
        return chunk.is_tool_result_origin() && chunk.wire_error_hint == Some(true);
    }
    if let Some(wire) = chunk.wire_error_hint {
        return wire;
    }
    if let ChunkBody::Text(ref text) = chunk.content
        && let Some(json_err) = detect_structured_json_error(text)
    {
        return json_err;
    }
    fp.error_hint
}

struct PreparedChunkEntry {
    orig_idx: usize,
    chunk: ExtractedChunk,
    cal: CalibratedChunkTokens,
    cache: ChunkCacheSlice,
    char_count: usize,
    norm_char_count: usize,
    ascii_chars: usize,
    hash16: String,
    is_error: bool,
}

impl PreparedChunkEntry {
    fn to_span(&self, is_error: Option<bool>, tool_call_ids: Vec<String>) -> AnalysisItemSpan {
        AnalysisItemSpan {
            order_index: self.chunk.order_index,
            token_offset: self.cache.token_offset,
            tokens: self.cal.total,
            cached_tokens: self.cache.cached_tokens,
            cache_status: self.cache.status,
            content_hash: self.hash16.clone(),
            char_count: self.char_count,
            is_error,
            tool_call_ids,
        }
    }
}

fn build_single_item(
    id: String,
    mut entry: PreparedChunkEntry,
    dedup_call_ids: bool,
    opts: AggregateOptions<'_>,
) -> (AnalysisItem, ItemStreamPlan, (usize, usize)) {
    let _ = entry.orig_idx;
    sanitize_output_media_urls(
        &mut entry.chunk.media,
        opts.include_content,
        opts.media_url_policy,
        opts.max_media_url_chars,
    );
    let media_urls = if opts.stream_full_spans && opts.include_content {
        extract_media_stream_plans(&mut entry.chunk.media, opts.precomputed)
    } else {
        Vec::new()
    };
    let is_error = (entry.chunk.category == ContextCategory::ToolResult).then_some(entry.is_error);
    let span = entry.to_span(is_error, entry.chunk.tool_call_ids.clone());
    let tool_call_ids = if dedup_call_ids {
        entry
            .chunk
            .tool_call_ids
            .into_iter()
            .collect::<IndexSet<_>>()
            .into_iter()
            .collect()
    } else {
        entry.chunk.tool_call_ids
    };
    let (mut content, mut content_truncated, mut content_segments) =
        (String::new(), false, Vec::new());
    if opts.include_content {
        if opts.stream_full_spans
            && entry.chunk.content.is_elided()
            && let Some((start, end)) = entry
                .chunk
                .precomputed_span_id
                .and_then(|sid| opts.precomputed.and_then(|p| p.span_raw_range(sid)))
        {
            let mut acc = BoundedStreamContent::new(opts.max_content_chars);
            acc.push_raw_span(start, end, entry.char_count);
            (content_segments, content_truncated) = acc.finish();
        } else {
            content = entry.chunk.content.into_text();
            if let Some(limit) = opts.max_content_chars
                && entry.char_count > limit
                && let Some((byte_idx, _)) = content.char_indices().nth(limit)
            {
                content.truncate(byte_idx);
                maybe_shrink_excess(&mut content);
                content_truncated = true;
            }
        }
    }
    let (rule_id, harness) = entry
        .chunk
        .cold
        .map_or((None, None), |c| (c.rule_id, c.harness));
    let item = AnalysisItem {
        id,
        category: entry.chunk.category,
        title: entry.chunk.title,
        subtitle: entry.chunk.subtitle,
        badge: entry.chunk.badge,
        rule_id,
        harness,
        origin_role: entry.chunk.origin_role,
        group_count: entry.chunk.unit_count,
        order_index: entry.chunk.order_index,
        token_offset: entry.cache.token_offset,
        tokens: entry.cal.total,
        text_tokens: entry.cal.text(),
        media_tokens: entry.cal.media,
        cached_tokens: entry.cache.cached_tokens,
        cache_status: entry.cache.status,
        char_count: entry.char_count,
        content_hash: entry.hash16,
        content_truncated,
        is_error,
        content,
        media: entry.chunk.media,
        tool_call_ids,
        spans: vec![span],
    };
    let plan = ItemStreamPlan {
        content_segments,
        media_urls,
    };
    (item, plan, (entry.ascii_chars, entry.norm_char_count))
}

fn merge_chunk_group(
    id: String,
    category: ContextCategory,
    group: Vec<PreparedChunkEntry>,
    telemetry: &mut [ChunkTelemetry],
    opts: AggregateOptions<'_>,
) -> Option<(AnalysisItem, ItemStreamPlan, (usize, usize))> {
    let first = group.first()?;
    let title = first.chunk.title.clone();
    let badge = first.chunk.badge.clone();
    let rule_id = group
        .iter()
        .find_map(|e| e.chunk.rule_id().map(str::to_string));
    let harness = group
        .iter()
        .find_map(|e| e.chunk.harness().map(str::to_string));
    let origin_role = group.iter().find_map(|e| e.chunk.origin_role);
    let total_tokens: u64 = group
        .iter()
        .fold(0u64, |a, e| a.saturating_add(e.cal.total));
    let total_media: u64 = group
        .iter()
        .fold(0u64, |a, e| a.saturating_add(e.cal.media));
    let total_text = total_tokens.saturating_sub(total_media);
    let total_cached: u64 = group
        .iter()
        .fold(0u64, |a, e| a.saturating_add(e.cache.cached_tokens));
    let total_count: usize = group.iter().map(|e| e.chunk.unit_count).sum();
    let earliest = group.iter().min_by_key(|e| e.chunk.order_index);
    let (earliest_order, token_offset) =
        earliest.map_or((0, 0), |e| (e.chunk.order_index, e.cache.token_offset));
    let combined_status = combine_cache_statuses(group.iter().map(|e| e.cache.status));
    let is_error =
        (category == ContextCategory::ToolResult).then(|| group.iter().any(|e| e.is_error));
    let hash_refs: Vec<&str> = group.iter().map(|e| e.hash16.as_str()).collect();
    let content_hash = fold_chunk_hashes(&hash_refs);

    let mut distinct_subs: IndexSet<&str> = IndexSet::new();
    for e in &group {
        if let Some(ref sub) = e.chunk.subtitle
            && !sub.is_empty()
        {
            distinct_subs.insert(sub.as_str());
        }
    }
    let merged_subtitle = match distinct_subs.len() {
        0 => None,
        1 => distinct_subs.first().map(|s| (*s).to_string()),
        count => Some(opts.locale.format_merged_subtitle(
            distinct_subs.first().copied().unwrap_or(""),
            distinct_subs.last().copied().unwrap_or(""),
            count,
        )),
    };

    let mut spans = Vec::with_capacity(group.len());
    let mut combined_media: Vec<ExtractedMedia> = Vec::new();
    let mut call_id_set: IndexSet<String> = IndexSet::new();
    let (mut char_count, mut body_ascii_chars, mut body_char_count) = (0usize, 0usize, 0usize);
    let stream_mode = opts.stream_full_spans && opts.include_content;
    let estimated_len: usize = if opts.include_content && !stream_mode {
        group
            .iter()
            .map(|e| e.chunk.content.len().saturating_add(48))
            .sum()
    } else {
        0
    };
    let mut content_acc = BoundedContent::new(
        opts.include_content && !stream_mode,
        estimated_len,
        opts.max_content_chars,
    );
    let mut stream_acc = stream_mode.then(|| BoundedStreamContent::new(opts.max_content_chars));
    let mut header_buf = String::with_capacity(128);
    for (idx, mut e) in group.into_iter().enumerate() {
        if let Some(slot) = telemetry.get_mut(e.orig_idx) {
            slot.item_id = id.clone();
        }
        body_ascii_chars += e.ascii_chars;
        body_char_count += e.norm_char_count;
        let span_is_error = (category == ContextCategory::ToolResult).then_some(e.is_error);
        spans.push(e.to_span(span_is_error, e.chunk.tool_call_ids.clone()));
        sanitize_output_media_urls(
            &mut e.chunk.media,
            opts.include_content,
            opts.media_url_policy,
            opts.max_media_url_chars,
        );
        combined_media.extend(e.chunk.media);
        call_id_set.extend(e.chunk.tool_call_ids);
        let src_ref = e.chunk.source_ref.as_deref().filter(|s| !s.is_empty());
        header_buf.clear();
        write_merged_entry_header(
            &mut header_buf,
            idx,
            src_ref,
            opts.has_cache_hit,
            e.cache.status,
            opts.locale,
        );
        let h_chars = count_utf8_chars(&header_buf);
        char_count += h_chars + e.char_count;
        if let Some(ref mut sacc) = stream_acc {
            sacc.push_literal(header_buf.clone(), h_chars);
            sacc.push_chunk_body(
                e.chunk.content,
                e.chunk.precomputed_span_id,
                e.char_count,
                opts.precomputed,
            );
        } else if opts.include_content {
            content_acc.push(&header_buf, h_chars);
            content_acc.push(e.chunk.content.as_str(), e.char_count);
        }
    }
    let media_urls = if stream_mode {
        extract_media_stream_plans(&mut combined_media, opts.precomputed)
    } else {
        Vec::new()
    };
    let (combined_content, content_segments, content_truncated) = if let Some(sacc) = stream_acc {
        let (segs, trunc) = sacc.finish();
        (String::new(), segs, trunc)
    } else {
        let (buf, trunc) = content_acc.finish();
        (buf, Vec::new(), trunc)
    };
    let item = AnalysisItem {
        id,
        category,
        title,
        subtitle: merged_subtitle,
        badge,
        rule_id,
        harness,
        origin_role,
        group_count: total_count,
        order_index: earliest_order,
        token_offset,
        tokens: total_tokens,
        text_tokens: total_text,
        media_tokens: total_media,
        cached_tokens: total_cached,
        cache_status: combined_status,
        char_count,
        content_hash,
        content_truncated,
        is_error,
        content: combined_content,
        media: combined_media,
        tool_call_ids: call_id_set.into_iter().collect(),
        spans,
    };
    let plan = ItemStreamPlan {
        content_segments,
        media_urls,
    };
    Some((item, plan, (body_ascii_chars, body_char_count)))
}

/// Aggregates chunks by `(category, merge_key)` into [`AnalysisItem`] entries with exact
/// spans, modality split, cached tokens, and locale-neutral content hashes.
pub(crate) fn aggregate_items_with_stats(
    chunks: Vec<ExtractedChunk>,
    calibrated: &[CalibratedChunkTokens],
    cache_slices: &[ChunkCacheSlice],
    opts: AggregateOptions<'_>,
) -> AggregatedItemsOutput {
    let mut telemetry: Vec<ChunkTelemetry> = Vec::with_capacity(if opts.collect_telemetry {
        chunks.len()
    } else {
        0
    });
    let mut item_body_ascii: FxHashMap<String, (usize, usize)> = FxHashMap::default();
    let mut merged_groups: IndexMap<(ContextCategory, String), Vec<PreparedChunkEntry>> =
        IndexMap::new();
    let mut passthrough: Vec<PreparedChunkEntry> = Vec::new();

    for (orig_idx, ((mut chunk, &cal), &cache)) in chunks
        .into_iter()
        .zip(calibrated.iter())
        .zip(cache_slices.iter())
        .enumerate()
    {
        let (char_count, norm_char_count, fp) = resolve_chars_and_fingerprint(&chunk, opts);
        let hash16 = fp.hash16_string();
        let is_error = resolve_chunk_is_error(&chunk, fp);
        if opts.collect_telemetry {
            let (canonical_path, cache_breakpoint) =
                chunk.cold.as_deref_mut().map_or((None, None), |c| {
                    (c.canonical_path.take(), c.cache_breakpoint.take())
                });
            telemetry.push(ChunkTelemetry {
                category: chunk.category,
                order_index: chunk.order_index,
                unit_count: chunk.unit_count,
                origin_role: chunk.origin_role,
                tool_name: chunk.tool_name.take(),
                canonical_path,
                is_leading_prefix: chunk.is_leading_prefix,
                is_synthetic: chunk.is_synthetic(),
                is_reasoning: chunk.is_reasoning(),
                is_compaction: chunk.is_compaction(),
                is_tool_result_origin: chunk.is_tool_result_origin(),
                starts_user_turn: chunk.starts_user_turn(),
                cache_breakpoint,
                calibrated: cal,
                cache,
                item_id: String::new(),
                content_hash: hash16.clone(),
                char_count: norm_char_count,
                is_error,
            });
        }
        let merge_key = chunk.merge_key.take().filter(|k| !k.is_empty());
        let entry = PreparedChunkEntry {
            orig_idx,
            chunk,
            cal,
            cache,
            char_count,
            norm_char_count,
            ascii_chars: fp.ascii_chars,
            hash16,
            is_error,
        };
        if let Some(mk) = merge_key {
            merged_groups
                .entry((entry.chunk.category, mk))
                .or_default()
                .push(entry);
        } else {
            passthrough.push(entry);
        }
    }

    let track_plans = opts.stream_full_spans && opts.include_content;
    let total_items = passthrough.len() + merged_groups.len();
    let mut pairs: Vec<(AnalysisItem, ItemStreamPlan)> = Vec::with_capacity(total_items);
    let mut category_seq = [0usize; CATEGORY_ORDER.len()];
    let mut alloc_id = |category: ContextCategory| -> String {
        let slot = &mut category_seq[category.index()];
        let id = format!("{}_{}", category.as_str(), *slot);
        *slot += 1;
        id
    };

    for entry in passthrough {
        let id = alloc_id(entry.chunk.category);
        if let Some(slot) = telemetry.get_mut(entry.orig_idx) {
            slot.item_id = id.clone();
        }
        let (item, plan, body_ascii) = build_single_item(id.clone(), entry, false, opts);
        if opts.collect_telemetry {
            item_body_ascii.insert(id, body_ascii);
        }
        pairs.push((item, plan));
    }

    for ((category, _merge_key), group) in merged_groups {
        if group.is_empty() {
            continue;
        }
        let id = alloc_id(category);
        if group.len() == 1 {
            let Some(entry) = group.into_iter().next() else {
                continue;
            };
            if let Some(slot) = telemetry.get_mut(entry.orig_idx) {
                slot.item_id = id.clone();
            }
            let (item, plan, body_ascii) = build_single_item(id.clone(), entry, true, opts);
            if opts.collect_telemetry {
                item_body_ascii.insert(id, body_ascii);
            }
            pairs.push((item, plan));
            continue;
        }
        if let Some((item, plan, body_ascii)) =
            merge_chunk_group(id.clone(), category, group, &mut telemetry, opts)
        {
            if opts.collect_telemetry {
                item_body_ascii.insert(id, body_ascii);
            }
            pairs.push((item, plan));
        }
    }

    pairs.sort_by_key(|(item, _)| (Reverse(item.tokens), item.order_index));
    let mut items = Vec::with_capacity(pairs.len());
    let mut stream_plans = Vec::with_capacity(if track_plans { pairs.len() } else { 0 });
    for (item, plan) in pairs {
        items.push(item);
        if track_plans {
            stream_plans.push(plan);
        }
    }
    AggregatedItemsOutput {
        items,
        stream_plans,
        telemetry,
        item_body_ascii,
    }
}
