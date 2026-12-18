//! Duplicate file reads, exact duplicate blocks, stale reasoning, and tokenization efficiency audits.
//!
//! Enforces strict chunk-level deduplication conservation so `total_wasted_tokens <= prompt_tokens`
//! and guards against CJK false positives in `low_efficiency_items`.

use std::cmp::Reverse;

use indexmap::{IndexMap, IndexSet};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::pipeline::report_helpers::round_2dp;
use crate::pipeline::telemetry::ChunkTelemetry;
use crate::types::{
    AnalysisItem, ContextCategory, DuplicateGroup, DuplicateKind, LowEfficiencyItem,
    RedundancyInsights,
};

const MIN_EXACT_DUP_CHARS: usize = 64;
const MIN_LOW_EFF_TEXT_TOKENS: u64 = 200;
const MAX_LOW_EFF_CHARS_PER_TOKEN: f64 = 2.2;

fn build_dup_group(
    kind: DuplicateKind,
    label: String,
    indices: &[usize],
    telemetry: &[ChunkTelemetry],
    wasted_chunks: &mut FxHashSet<usize>,
) -> DuplicateGroup {
    let keep_idx = match kind {
        DuplicateKind::RepeatedFileRead => indices
            .iter()
            .copied()
            .max_by_key(|&idx| (telemetry[idx].order_index, telemetry[idx].calibrated.total)),
        DuplicateKind::ExactContent => indices
            .iter()
            .copied()
            .max_by_key(|&idx| (telemetry[idx].calibrated.total, telemetry[idx].order_index)),
    }
    .unwrap_or(indices[0]);

    let mut wasted_tokens = 0u64;
    let mut item_ids: IndexSet<String> = IndexSet::new();
    for &idx in indices {
        if !telemetry[idx].item_id.is_empty() {
            item_ids.insert(telemetry[idx].item_id.clone());
        }
        if idx != keep_idx {
            wasted_tokens = wasted_tokens.saturating_add(telemetry[idx].calibrated.total);
            wasted_chunks.insert(idx);
        }
    }

    let order_indices: Vec<usize> = indices
        .iter()
        .map(|&idx| telemetry[idx].order_index)
        .collect();
    DuplicateGroup {
        kind,
        label,
        count: indices.len(),
        wasted_tokens,
        item_ids: item_ids.into_iter().collect(),
        order_indices,
    }
}

/// Builds the [`RedundancyInsights`] diagnostic panel.
pub(crate) fn build_redundancy_insights(
    telemetry: &[ChunkTelemetry],
    items: &[AnalysisItem],
    item_body_ascii: &FxHashMap<String, (usize, usize)>,
) -> RedundancyInsights {
    let mut wasted_chunks: FxHashSet<usize> = FxHashSet::default();
    let mut duplicate_groups: Vec<DuplicateGroup> = Vec::new();
    let mut file_dup_members: FxHashSet<usize> = FxHashSet::default();

    // Pass 1: Repeated file / skill reads with identical canonical path and content hash.
    let mut by_path_hash: IndexMap<(&str, &str), Vec<usize>> = IndexMap::new();
    for (idx, chunk) in telemetry.iter().enumerate() {
        if matches!(
            chunk.category,
            ContextCategory::File | ContextCategory::Skill
        ) && let Some(ref path) = chunk.canonical_path
            && !path.is_empty()
            && !chunk.content_hash.is_empty()
        {
            by_path_hash
                .entry((path.as_str(), chunk.content_hash.as_str()))
                .or_default()
                .push(idx);
        }
    }
    for ((path, _hash), indices) in by_path_hash {
        if indices.len() < 2 {
            continue;
        }
        for &idx in &indices {
            file_dup_members.insert(idx);
        }
        duplicate_groups.push(build_dup_group(
            DuplicateKind::RepeatedFileRead,
            path.to_string(),
            &indices,
            telemetry,
            &mut wasted_chunks,
        ));
    }

    // Pass 2: Exact duplicate content chunks (>= 64 chars) not already covered by repeated file reads.
    let mut by_hash: IndexMap<&str, Vec<usize>> = IndexMap::new();
    for (idx, chunk) in telemetry.iter().enumerate() {
        if chunk.is_synthetic || file_dup_members.contains(&idx) {
            continue;
        }
        if chunk.char_count < MIN_EXACT_DUP_CHARS || chunk.content_hash.is_empty() {
            continue;
        }
        by_hash
            .entry(chunk.content_hash.as_str())
            .or_default()
            .push(idx);
    }
    for (hash, indices) in by_hash {
        if indices.len() < 2 {
            continue;
        }
        duplicate_groups.push(build_dup_group(
            DuplicateKind::ExactContent,
            format!("sha256:{hash}"),
            &indices,
            telemetry,
            &mut wasted_chunks,
        ));
    }

    duplicate_groups.sort_by(|a, b| {
        Reverse(a.wasted_tokens)
            .cmp(&Reverse(b.wasted_tokens))
            .then_with(|| a.label.cmp(&b.label))
    });

    // Pass 3: Stale historical reasoning chunks appearing before the final user turn.
    let last_user_turn_order = telemetry
        .iter()
        .filter(|chunk| chunk.starts_user_turn)
        .map(|chunk| chunk.order_index)
        .max();
    let mut stale_reasoning_count = 0usize;
    let mut stale_reasoning_tokens = 0u64;
    if let Some(last_turn_start) = last_user_turn_order {
        for (idx, chunk) in telemetry.iter().enumerate() {
            if chunk.is_reasoning && chunk.order_index < last_turn_start {
                stale_reasoning_count += 1;
                stale_reasoning_tokens =
                    stale_reasoning_tokens.saturating_add(chunk.calibrated.total);
                wasted_chunks.insert(idx);
            }
        }
    }

    let total_wasted_tokens: u64 = wasted_chunks
        .iter()
        .filter_map(|&idx| telemetry.get(idx))
        .fold(0u64, |acc, chunk| {
            acc.saturating_add(chunk.calibrated.total)
        });

    // Pass 4: High-ASCII low-efficiency items (guards against CJK prose and synthetic note chunks).
    let synthetic_item_ids: FxHashSet<&str> = telemetry
        .iter()
        .filter(|chunk| chunk.is_synthetic && !chunk.item_id.is_empty())
        .map(|chunk| chunk.item_id.as_str())
        .collect();
    let mut low_efficiency_items = Vec::new();
    for item in items {
        if synthetic_item_ids.contains(item.id.as_str())
            || item.text_tokens < MIN_LOW_EFF_TEXT_TOKENS
        {
            continue;
        }
        let Some(&(body_ascii, body_chars)) = item_body_ascii.get(&item.id) else {
            continue;
        };
        if body_chars == 0 {
            continue;
        }
        if u128::from(body_ascii as u64) * 10 < u128::from(body_chars as u64) * 7 {
            continue;
        }
        let ratio = (body_chars as f64) / (item.text_tokens as f64);
        if ratio < MAX_LOW_EFF_CHARS_PER_TOKEN {
            low_efficiency_items.push(LowEfficiencyItem {
                item_id: item.id.clone(),
                title: item.title.clone(),
                text_tokens: item.text_tokens,
                char_count: body_chars,
                chars_per_token: round_2dp(ratio),
            });
        }
    }
    low_efficiency_items.sort_by(|a, b| {
        a.chars_per_token
            .total_cmp(&b.chars_per_token)
            .then_with(|| Reverse(a.text_tokens).cmp(&Reverse(b.text_tokens)))
            .then_with(|| a.item_id.cmp(&b.item_id))
    });

    RedundancyInsights {
        total_wasted_tokens,
        duplicate_groups,
        stale_reasoning_count,
        stale_reasoning_tokens,
        low_efficiency_items,
    }
}
