//! Report summary, category table, rounding, and degraded/unsupported report builders.
//!
//! Decouples summary/category arithmetic and degraded report assembly from item aggregation so
//! every pipeline module stays compact and focused.

use rustc_hash::FxHashMap;

use crate::locale::Locale;
use crate::registry::usage::NormalizedUsage;
use crate::types::{
    AnalysisCategory, AnalysisInput, AnalysisItem, AnalysisMeta, AnalysisReport, AnalysisSummary,
    CATEGORY_ORDER, ContextCategory, CountingMode, HealthStatus, SCHEMA_VERSION,
};

const MAX_SAFE_CONTEXT_WINDOW: i64 = 1_000_000_000_000;

/// Rounds `value` to 2 decimal places using IEEE-754 ties-to-even rounding.
#[must_use]
pub(crate) fn round_2dp(value: f64) -> f64 {
    let rounded = (value * 100.0).round_ties_even() / 100.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Rounds `value` to 4 decimal places using IEEE-754 ties-to-even rounding.
#[must_use]
pub(crate) fn round_4dp(value: f64) -> f64 {
    let rounded = (value * 10_000.0).round_ties_even() / 10_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Validates and clamps an optional context window (`1..=10^12`).
#[must_use]
pub(crate) fn sanitize_context_window(value: Option<i64>) -> Option<u64> {
    let v = value?;
    (1..=MAX_SAFE_CONTEXT_WINDOW)
        .contains(&v)
        .then_some(v as u64)
}

fn sanitize_cache_rate(value: Option<f64>) -> Option<f64> {
    value.filter(|rate| rate.is_finite())
}

/// Computes the context-window health tier from a percentage usage rate.
#[must_use]
pub(crate) fn compute_health_status(usage_rate: Option<f64>) -> Option<HealthStatus> {
    let rate = usage_rate?;
    if rate < 60.0 {
        Some(HealthStatus::Healthy)
    } else if rate < 85.0 {
        Some(HealthStatus::Warning)
    } else {
        Some(HealthStatus::Critical)
    }
}

/// Builds an [`AnalysisSummary`] from effective prompt tokens and normalized usage metrics.
#[must_use]
pub(crate) fn build_summary(
    data: &AnalysisInput,
    effective_prompt_tokens: u64,
    usage_metrics: &NormalizedUsage,
) -> AnalysisSummary {
    let context_window = sanitize_context_window(data.context_window);
    let remaining_tokens = context_window.map(|cw| cw.saturating_sub(effective_prompt_tokens));
    let window_usage_rate =
        context_window.map(|cw| round_2dp((effective_prompt_tokens as f64) / (cw as f64) * 100.0));
    let health_status = compute_health_status(window_usage_rate);

    let clamped_cache = usage_metrics.cache_read_tokens.min(effective_prompt_tokens);
    let clamped_cache_write = usage_metrics
        .cache_write_tokens
        .min(effective_prompt_tokens.saturating_sub(clamped_cache));
    let new_input_tokens = effective_prompt_tokens
        .saturating_sub(clamped_cache)
        .saturating_sub(clamped_cache_write);

    let safe_cache_rate = sanitize_cache_rate(data.cache_rate);
    let use_precomputed_rate = safe_cache_rate
        .is_some_and(|rate| !usage_metrics.prompt_adjusted && (rate > 0.0 || clamped_cache == 0));
    let cache_hit_rate = if let Some(rate) = safe_cache_rate
        && use_precomputed_rate
    {
        Some(round_2dp(rate.clamp(0.0, 100.0)))
    } else if effective_prompt_tokens > 0 {
        Some(round_2dp(
            (clamped_cache as f64) / (effective_prompt_tokens as f64) * 100.0,
        ))
    } else {
        None
    };

    AnalysisSummary {
        prompt_tokens: effective_prompt_tokens,
        completion_tokens: usage_metrics.completion_tokens,
        remaining_tokens,
        window_usage_rate,
        health_status,
        cache_read_tokens: clamped_cache,
        new_input_tokens,
        cache_hit_rate,
        multimodal_tokens: usage_metrics.multimodal_tokens.clone(),
        cache_write_tokens: clamped_cache_write,
        reasoning_tokens: usage_metrics.reasoning_tokens,
    }
}

/// Builds zeroed category rows in canonical [`CATEGORY_ORDER`].
#[must_use]
pub(crate) fn empty_categories(locale: Locale) -> Vec<AnalysisCategory> {
    CATEGORY_ORDER
        .into_iter()
        .map(|category| AnalysisCategory {
            category,
            label: locale.category_label(category).to_string(),
            tokens: 0,
            ratio: 0.0,
            item_count: 0,
        })
        .collect()
}

/// Builds an O(1) degraded or unsupported [`AnalysisReport`] (`schema_version = 1`, `insights = None`).
#[must_use]
pub(crate) fn build_degraded_analysis(
    data: &AnalysisInput,
    usage_metrics: &NormalizedUsage,
    supported: bool,
    counting_mode: CountingMode,
    unsupported_reason: Option<String>,
    tokenizer_name: &str,
    locale: Locale,
) -> AnalysisReport {
    let upstream_prompt = usage_metrics.upstream_prompt_tokens.unwrap_or(0);
    let context_window = sanitize_context_window(data.context_window);
    AnalysisReport {
        schema_version: SCHEMA_VERSION,
        supported,
        unsupported_reason,
        meta: AnalysisMeta {
            request_id: data.request_id.clone(),
            scope: data.scope.clone(),
            tags: data.tags.clone(),
            model_name: data.model_name.clone(),
            context_window,
            counting_mode,
            protocol: None,
            detected_harnesses: Vec::new(),
            tokenizer: tokenizer_name.to_string(),
            calibration_factor: None,
        },
        request_config: None,
        summary: build_summary(data, upstream_prompt, usage_metrics),
        categories: empty_categories(locale),
        items: Vec::new(),
        insights: None,
    }
}

/// Computes the 7-row category summary table in canonical [`CATEGORY_ORDER`].
#[must_use]
pub(crate) fn build_categories(
    items: &[AnalysisItem],
    effective_prompt_tokens: u64,
    locale: Locale,
) -> Vec<AnalysisCategory> {
    let mut category_tokens: FxHashMap<ContextCategory, u64> = FxHashMap::default();
    let mut category_counts: FxHashMap<ContextCategory, usize> = FxHashMap::default();
    for item in items {
        let entry = category_tokens.entry(item.category).or_insert(0);
        *entry = entry.saturating_add(item.tokens);
        *category_counts.entry(item.category).or_insert(0) += 1;
    }
    CATEGORY_ORDER
        .into_iter()
        .map(|category| {
            let tokens = *category_tokens.get(&category).unwrap_or(&0);
            let item_count = *category_counts.get(&category).unwrap_or(&0);
            let ratio = if effective_prompt_tokens > 0 {
                round_2dp((tokens as f64) / (effective_prompt_tokens as f64) * 100.0)
            } else {
                0.0
            };
            AnalysisCategory {
                category,
                label: locale.category_label(category).to_string(),
                tokens,
                ratio,
                item_count,
            }
        })
        .collect()
}
