//! Compact hot-path telemetry summary projected from [`super::AnalysisReport`].
//!
//! Enables gateways and multi-language bindings to inspect billing, prefix-cache, health, and
//! per-category token counters directly without parsing serialized report JSON.

use serde::{Deserialize, Serialize};

use super::report::AnalysisReport;
use super::{CATEGORY_ORDER, CountingMode, HealthStatus};

/// Compact, zero-parse telemetry summary extracted from an [`AnalysisReport`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportHotSummary {
    /// Report JSON contract schema version (`SCHEMA_VERSION`, `1`).
    pub schema_version: u32,
    /// True when the request capability and wire format are supported.
    pub supported: bool,
    /// Human-readable explanation when `supported` is false.
    pub unsupported_reason: Option<String>,
    /// Accounting mode used for this analysis.
    pub counting_mode: CountingMode,
    /// Detected wire protocol identifier, or `None` when degraded/unsupported.
    pub protocol: Option<String>,
    /// Active tokenizer identifier (e.g. `"o200k_base"`, `"fallback_heuristic"`).
    pub tokenizer: String,
    /// Distinct high-confidence agent harness identifiers detected in prompt order.
    pub detected_harnesses: Vec<String>,
    /// Calibration ratio `calibrated_sum / raw_sum` rounded to 4 decimals when calibrated.
    pub calibration_factor: Option<f64>,
    /// Sanitized model context window (`1..=10^12`), if provided and valid.
    pub context_window: Option<u64>,
    /// Total effective prompt tokens (upstream calibrated or locally estimated).
    pub prompt_tokens: u64,
    /// Reported or inferred total completion/output tokens.
    pub completion_tokens: Option<u64>,
    /// Remaining context window capacity (`context_window - prompt_tokens`, clamped at `0`).
    pub remaining_tokens: Option<u64>,
    /// Context window utilization percentage rounded to 2 decimal places.
    pub window_usage_rate: Option<f64>,
    /// Health tier derived from [`Self::window_usage_rate`].
    pub health_status: Option<HealthStatus>,
    /// Prefix-cache read tokens (clamped to `<= prompt_tokens`).
    pub cache_read_tokens: u64,
    /// Prompt cache creation/write tokens (clamped to `<= prompt_tokens - cache_read_tokens`).
    pub cache_write_tokens: u64,
    /// Exclusive uncached new input tokens.
    pub new_input_tokens: u64,
    /// Prefix-cache hit rate percentage rounded to 2 decimal places.
    pub cache_hit_rate: Option<f64>,
    /// Output reasoning/thinking tokens, if reported.
    pub reasoning_tokens: Option<u64>,
    /// Per-category token totals ordered by [`CATEGORY_ORDER`]
    /// (`[system, tool, skill, file, tool_call, tool_result, message]`).
    pub category_tokens: [u64; CATEGORY_ORDER.len()],
    /// Total number of aggregated context items in the report.
    pub item_count: usize,
    /// Total number of extracted media descriptors across all items.
    pub media_count: usize,
}

impl ReportHotSummary {
    /// Projects an [`AnalysisReport`] into a flat [`ReportHotSummary`].
    #[must_use]
    pub fn from_report(report: &AnalysisReport) -> Self {
        let mut category_tokens = [0u64; CATEGORY_ORDER.len()];
        for cat in &report.categories {
            category_tokens[cat.category.index()] = cat.tokens;
        }
        let media_count = report.items.iter().map(|item| item.media.len()).sum();
        Self {
            schema_version: report.schema_version,
            supported: report.supported,
            unsupported_reason: report.unsupported_reason.clone(),
            counting_mode: report.meta.counting_mode,
            protocol: report.meta.protocol.clone(),
            tokenizer: report.meta.tokenizer.clone(),
            detected_harnesses: report.meta.detected_harnesses.clone(),
            calibration_factor: report.meta.calibration_factor,
            context_window: report.meta.context_window,
            prompt_tokens: report.summary.prompt_tokens,
            completion_tokens: report.summary.completion_tokens,
            remaining_tokens: report.summary.remaining_tokens,
            window_usage_rate: report.summary.window_usage_rate,
            health_status: report.summary.health_status,
            cache_read_tokens: report.summary.cache_read_tokens,
            cache_write_tokens: report.summary.cache_write_tokens,
            new_input_tokens: report.summary.new_input_tokens,
            cache_hit_rate: report.summary.cache_hit_rate,
            reasoning_tokens: report.summary.reasoning_tokens,
            category_tokens,
            item_count: report.items.len(),
            media_count,
        }
    }
}
