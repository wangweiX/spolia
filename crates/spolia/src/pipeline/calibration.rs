//! Hamilton largest-remainder token conservation, multimodal budget anchoring, and upstream/held-history isolation.
//!
//! Preserves exact `u128` Hamilton sum conservation while anchoring multimodal budgets and isolating server-held history.

use indexmap::IndexMap;
use rustc_hash::FxHashSet;

use crate::locale::Locale;
use crate::types::{
    CalibratedChunkTokens, ChunkBody, ChunkFlags, ContextCategory, ExtractedChunk,
    ExtractedChunkCold, MULTIMODAL_KEYS, ModalityWeights, badge,
};

const UPSTREAM_INJECTION_MIN_RATIO: u64 = 2;
const UPSTREAM_INJECTION_MIN_DIFF: u64 = 1024;
const REWRITE_EXTRA_BYTES_THRESHOLD: i64 = 64;
const HELD_HISTORY_MIN_DIFF: u64 = 64;

struct MultimodalBudgetPartition {
    remaining_budget: u64,
    per_chunk_mm: Vec<u64>,
    unanchored_weights: Vec<u64>,
    unanchored_mm_raw: Vec<u64>,
    has_anchored_modality: bool,
    has_unanchored_unmeasured_media: bool,
}

/// Allocates `target_total` across `raw_counts` using Hamilton largest-remainder (`u128` overflow-safe).
///
/// Guarantees `sum(output) == target_total` whenever `raw_counts` is non-empty,
/// breaking remainder ties by `(remainder DESC, weight DESC, index ASC)`.
#[must_use]
pub fn calibrate_tokens(raw_counts: &[u64], target_total: u64) -> Vec<u64> {
    let count = raw_counts.len();
    if count == 0 {
        return Vec::new();
    }
    if target_total == 0 {
        return vec![0; count];
    }

    let raw_sum_u128: u128 = raw_counts.iter().map(|&v| u128::from(v)).sum();
    let (weights, denom): (Vec<u64>, u128) = if raw_sum_u128 == 0 {
        (vec![1; count], count as u128)
    } else {
        (raw_counts.to_vec(), raw_sum_u128)
    };

    let target_u128 = u128::from(target_total);
    let mut floors = Vec::with_capacity(count);
    let mut remainders = Vec::with_capacity(count);
    let mut floor_sum: u64 = 0;

    for &weight in &weights {
        let num = u128::from(weight) * target_u128;
        let quotient = (num / denom) as u64;
        let rem = num % denom;
        floors.push(quotient);
        remainders.push(rem);
        floor_sum = floor_sum.saturating_add(quotient);
    }

    let remainder = target_total.saturating_sub(floor_sum) as usize;
    if remainder == 0 {
        return floors;
    }

    let mut candidates: Vec<usize> = (0..count).filter(|&idx| weights[idx] > 0).collect();
    candidates.sort_by(|&a, &b| {
        remainders[b]
            .cmp(&remainders[a])
            .then_with(|| weights[b].cmp(&weights[a]))
            .then_with(|| a.cmp(&b))
    });
    for idx in candidates.into_iter().take(remainder) {
        floors[idx] = floors[idx].saturating_add(1);
    }
    floors
}

fn partition_multimodal_budget(
    chunks: &[ExtractedChunk],
    upstream_prompt_tokens: u64,
    multimodal_tokens: Option<&IndexMap<String, u64>>,
) -> MultimodalBudgetPartition {
    let mut remaining_budget = upstream_prompt_tokens;
    let mut per_chunk_mm = vec![0u64; chunks.len()];
    let mut anchored_modalities: FxHashSet<&'static str> = FxHashSet::default();

    if let Some(mm_map) = multimodal_tokens {
        for modality in MULTIMODAL_KEYS {
            let reported = mm_map.get(modality).copied().unwrap_or(0);
            if reported == 0 || remaining_budget == 0 {
                continue;
            }
            let weights: Vec<u64> = chunks
                .iter()
                .map(|c| c.modality_weights.weight_of(modality))
                .collect();
            if weights.iter().all(|&w| w == 0) {
                continue;
            }
            let allocated = reported.min(remaining_budget);
            let distributed = calibrate_tokens(&weights, allocated);
            for (idx, value) in distributed.into_iter().enumerate() {
                per_chunk_mm[idx] = per_chunk_mm[idx].saturating_add(value);
            }
            remaining_budget = remaining_budget.saturating_sub(allocated);
            anchored_modalities.insert(modality);
        }
    }

    let unanchored_mm_raw: Vec<u64> = chunks
        .iter()
        .map(|chunk| {
            let mut mm = 0u64;
            for modality in MULTIMODAL_KEYS {
                if !anchored_modalities.contains(modality) {
                    mm = mm.saturating_add(chunk.modality_weights.weight_of(modality));
                }
            }
            mm
        })
        .collect();

    let unanchored_weights: Vec<u64> = if !anchored_modalities.is_empty() {
        chunks
            .iter()
            .zip(&unanchored_mm_raw)
            .map(|(chunk, &mm)| chunk.text_raw_tokens().saturating_add(mm))
            .collect()
    } else {
        chunks.iter().map(|chunk| chunk.raw_tokens).collect()
    };

    let has_unanchored_unmeasured_media = chunks.iter().any(|chunk| {
        (chunk.modality_weights.document > 0 && !anchored_modalities.contains("document"))
            || (chunk.modality_weights.audio > 0 && !anchored_modalities.contains("audio"))
            || (chunk.modality_weights.unmeasured_video && !anchored_modalities.contains("video"))
            || (chunk.modality_weights.unmeasured_image && !anchored_modalities.contains("image"))
    });

    MultimodalBudgetPartition {
        remaining_budget,
        per_chunk_mm,
        unanchored_weights,
        unanchored_mm_raw,
        has_anchored_modality: !anchored_modalities.is_empty(),
        has_unanchored_unmeasured_media,
    }
}

fn build_upstream_injection_chunk(
    extra_tokens: u64,
    order_index: usize,
    locale: Locale,
) -> ExtractedChunk {
    let labels = locale.labels();
    ExtractedChunk {
        category: ContextCategory::System,
        title: labels.upstream_injection_title.to_string(),
        subtitle: Some(labels.upstream_injection_subtitle.to_string()),
        badge: Some(badge::UPSTREAM.to_string()),
        content: ChunkBody::Text(locale.format_upstream_injection_note(extra_tokens)),
        raw_tokens: extra_tokens,
        order_index,
        merge_key: None,
        source_ref: None,
        unit_count: 1,
        modality_weights: ModalityWeights::default(),
        media: Vec::new(),
        tool_call_ids: Vec::new(),
        is_leading_prefix: true,
        flags: ChunkFlags::SYNTHETIC,
        cold: ExtractedChunkCold::from_hash_override(format!("upstream_injection:{extra_tokens}")),
        ..ExtractedChunk::default()
    }
}

fn build_held_history_chunk(
    extra_tokens: u64,
    held_history_ref: &str,
    order_index: usize,
    locale: Locale,
) -> ExtractedChunk {
    ExtractedChunk {
        category: ContextCategory::Message,
        title: locale.labels().held_history_title.to_string(),
        subtitle: Some(held_history_ref.to_string()),
        badge: Some(badge::HELD.to_string()),
        content: ChunkBody::Text(locale.format_held_history_note(held_history_ref, extra_tokens)),
        raw_tokens: extra_tokens,
        order_index,
        merge_key: None,
        source_ref: None,
        unit_count: 1,
        modality_weights: ModalityWeights::default(),
        media: Vec::new(),
        tool_call_ids: Vec::new(),
        is_leading_prefix: false,
        flags: ChunkFlags::SYNTHETIC,
        cold: ExtractedChunkCold::from_hash_override(format!(
            "held_history:{held_history_ref}:{extra_tokens}"
        )),
        ..ExtractedChunk::default()
    }
}

#[inline]
fn scale_unanchored_media(raw_mm: u64, raw_weight: u64, calibrated_weight: u64) -> u64 {
    if raw_mm == 0 || raw_weight == 0 || calibrated_weight == 0 {
        return 0;
    }
    if raw_mm >= raw_weight {
        return calibrated_weight;
    }
    let num = u128::from(raw_mm) * u128::from(calibrated_weight) + (u128::from(raw_weight) / 2);
    ((num / u128::from(raw_weight)) as u64).min(calibrated_weight)
}

/// Outcome of [`calibrate_context_chunks`], carrying calibrated chunks, per-chunk token splits,
/// and the exact index of any inserted synthetic chunk (upstream injection or server-held history).
pub(crate) struct CalibrationOutcome {
    pub(crate) chunks: Vec<ExtractedChunk>,
    pub(crate) tokens: Vec<CalibratedChunkTokens>,
    pub(crate) inserted_synthetic_idx: Option<usize>,
}

fn insert_after_leading_prefix(
    result_chunks: &mut Vec<ExtractedChunk>,
    unanchored_weights: &mut Vec<u64>,
    unanchored_mm_raw: &mut Vec<u64>,
    per_chunk_mm: &mut Vec<u64>,
    extra_tokens: u64,
    chunk_builder: impl FnOnce(usize) -> ExtractedChunk,
) -> usize {
    let mut insert_idx = 0usize;
    while insert_idx < result_chunks.len() && result_chunks[insert_idx].is_leading_prefix {
        insert_idx += 1;
    }
    let insert_order = if insert_idx < result_chunks.len() {
        result_chunks[insert_idx].order_index
    } else {
        result_chunks
            .iter()
            .map(|c| c.order_index)
            .max()
            .map_or(0, |m| m + 1)
    };
    let injected = chunk_builder(insert_order);
    for chunk in &mut result_chunks[insert_idx..] {
        chunk.order_index += 1;
    }
    result_chunks.insert(insert_idx, injected);
    unanchored_weights.insert(insert_idx, extra_tokens);
    unanchored_mm_raw.insert(insert_idx, 0);
    per_chunk_mm.insert(insert_idx, 0);
    insert_idx
}

/// Calibrates extracted chunks against `upstream_prompt_tokens`, isolating held history or upstream
/// injections and preserving strict `text + media == total` conservation under down-calibration.
#[must_use]
pub(crate) fn calibrate_context_chunks(
    chunks: Vec<ExtractedChunk>,
    upstream_prompt_tokens: u64,
    multimodal_tokens: Option<&IndexMap<String, u64>>,
    rewritten_extra_bytes: Option<i64>,
    held_history_ref: Option<&str>,
    locale: Locale,
) -> CalibrationOutcome {
    let held_history_ref = held_history_ref.map(str::trim).filter(|s| !s.is_empty());
    if chunks.is_empty() {
        if upstream_prompt_tokens > 0 {
            let cal = CalibratedChunkTokens {
                total: upstream_prompt_tokens,
                media: 0,
            };
            let chunk = match held_history_ref {
                Some(held_ref) => {
                    build_held_history_chunk(upstream_prompt_tokens, held_ref, 0, locale)
                }
                None => build_upstream_injection_chunk(upstream_prompt_tokens, 0, locale),
            };
            return CalibrationOutcome {
                chunks: vec![chunk],
                tokens: vec![cal],
                inserted_synthetic_idx: Some(0),
            };
        }
        return CalibrationOutcome {
            chunks: Vec::new(),
            tokens: Vec::new(),
            inserted_synthetic_idx: None,
        };
    }

    let partition = partition_multimodal_budget(&chunks, upstream_prompt_tokens, multimodal_tokens);
    let mut result_chunks = chunks;
    let mut unanchored_weights = partition.unanchored_weights;
    let mut unanchored_mm_raw = partition.unanchored_mm_raw;
    let mut per_chunk_mm = partition.per_chunk_mm;
    let unanchored_raw: u64 = unanchored_weights
        .iter()
        .fold(0u64, |acc, &v| acc.saturating_add(v));
    let quarter_above_raw = unanchored_raw.saturating_mul(5) / 4;
    let mut inserted_synthetic_idx = None;

    if let Some(held_ref) = held_history_ref {
        let held_threshold =
            quarter_above_raw.max(unanchored_raw.saturating_add(HELD_HISTORY_MIN_DIFF));
        if upstream_prompt_tokens > 0 && partition.remaining_budget > held_threshold {
            let extra_tokens = partition.remaining_budget - unanchored_raw;
            inserted_synthetic_idx = Some(insert_after_leading_prefix(
                &mut result_chunks,
                &mut unanchored_weights,
                &mut unanchored_mm_raw,
                &mut per_chunk_mm,
                extra_tokens,
                |order_idx| build_held_history_chunk(extra_tokens, held_ref, order_idx, locale),
            ));
        }
    } else if upstream_prompt_tokens > 0
        && unanchored_raw > 0
        && unanchored_raw < partition.remaining_budget
    {
        let is_rewrite_expanded = rewritten_extra_bytes
            .is_some_and(|extra| extra > REWRITE_EXTRA_BYTES_THRESHOLD)
            && partition.remaining_budget > quarter_above_raw;
        let is_extreme_upstream = !partition.has_unanchored_unmeasured_media
            && partition.remaining_budget
                >= unanchored_raw.saturating_mul(UPSTREAM_INJECTION_MIN_RATIO)
            && (partition.remaining_budget - unanchored_raw) >= UPSTREAM_INJECTION_MIN_DIFF;
        if is_rewrite_expanded || is_extreme_upstream {
            let extra_tokens = partition.remaining_budget - unanchored_raw;
            inserted_synthetic_idx = Some(insert_after_leading_prefix(
                &mut result_chunks,
                &mut unanchored_weights,
                &mut unanchored_mm_raw,
                &mut per_chunk_mm,
                extra_tokens,
                |order_idx| build_upstream_injection_chunk(extra_tokens, order_idx, locale),
            ));
        }
    }

    if !partition.has_anchored_modality {
        let totals = calibrate_tokens(&unanchored_weights, upstream_prompt_tokens);
        let tokens = totals
            .into_iter()
            .zip(unanchored_weights)
            .zip(unanchored_mm_raw)
            .map(|((total, raw_w), raw_mm)| CalibratedChunkTokens {
                total,
                media: scale_unanchored_media(raw_mm, raw_w, total),
            })
            .collect();
        return CalibrationOutcome {
            chunks: result_chunks,
            tokens,
            inserted_synthetic_idx,
        };
    }

    let text_calibrated = calibrate_tokens(&unanchored_weights, partition.remaining_budget);
    let tokens = text_calibrated
        .into_iter()
        .zip(per_chunk_mm)
        .zip(unanchored_weights)
        .zip(unanchored_mm_raw)
        .map(|(((rem_tok, anchored_mm), raw_w), raw_mm)| {
            let total = rem_tok.saturating_add(anchored_mm);
            let scaled_unanchored = scale_unanchored_media(raw_mm, raw_w, rem_tok);
            let media = anchored_mm.saturating_add(scaled_unanchored).min(total);
            CalibratedChunkTokens { total, media }
        })
        .collect();
    CalibrationOutcome {
        chunks: result_chunks,
        tokens,
        inserted_synthetic_idx,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_held_history_ref_does_not_inject_held_chunk() {
        let chunk = ExtractedChunk {
            category: ContextCategory::Message,
            title: "msg".into(),
            content: "hello".into(),
            raw_tokens: 10,
            ..ExtractedChunk::default()
        };
        let outcome =
            calibrate_context_chunks(vec![chunk], 500, None, None, Some("   "), Locale::En);
        assert_eq!(outcome.inserted_synthetic_idx, None);
        assert_eq!(outcome.chunks.len(), 1);
        assert_eq!(
            outcome.tokens,
            vec![CalibratedChunkTokens {
                total: 500,
                media: 0
            }]
        );
        assert!(
            outcome
                .chunks
                .iter()
                .all(|c| c.badge.as_deref() != Some(badge::HELD))
        );
    }
}
