//! Input/output report envelopes and media binary extraction contracts for `spolia`.
//!
//! Defines [`AnalysisInput`], [`AnalysisMeta`], [`AnalysisSummary`], [`AnalysisCategory`],
//! [`AnalysisItemSpan`], [`AnalysisItem`], [`AnalysisReport`], and inline media binary structs.

use std::collections::BTreeMap;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::types::{
    AnalysisInsights, CacheStatus, ContextCategory, CountingMode, ExtractedMedia, HealthStatus,
    MediaBinaryStatus, MediaType, OriginRole, RequestConfig,
};

/// Input envelope describing a single LLM request to analyze.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnalysisInput {
    /// Caller-supplied request identifier echoed in [`AnalysisMeta`].
    pub request_id: String,
    /// Logical model name requested by the client.
    pub model_name: String,
    /// Optional neutral caller scope tag (e.g. project or environment).
    #[serde(default)]
    pub scope: Option<String>,
    /// Optional caller-supplied key-value metadata tags echoed in [`AnalysisMeta::tags`].
    #[serde(default)]
    pub tags: BTreeMap<String, String>,
    /// Optional request capability (`chat`, `responses`, `response`, or custom protocol capability).
    #[serde(default)]
    pub capability: Option<String>,
    /// Optional HTTP request endpoint path or URL (e.g. `/v1/chat/completions`, `/v1/responses`).
    #[serde(default)]
    pub request_endpoint: Option<String>,
    /// Optional model context window size in tokens.
    #[serde(default)]
    pub context_window: Option<i64>,
    /// Optional upstream reported prompt/input token count.
    #[serde(default)]
    pub prompt_tokens: Option<i64>,
    /// Optional upstream reported completion/output token count.
    #[serde(default)]
    pub completion_tokens: Option<i64>,
    /// Optional upstream reported cached prompt token count.
    #[serde(default)]
    pub cache_read_tokens: Option<i64>,
    /// Optional precomputed cache hit rate percentage (`0.0..=100.0`).
    #[serde(default)]
    pub cache_rate: Option<f64>,
    /// Optional raw vendor usage JSON object.
    #[serde(default)]
    pub usage: Option<serde_json::Value>,
    /// Optional raw JSON request body string.
    #[serde(default)]
    pub request_body: Option<String>,
    /// Optional forced degraded counting mode (`payload_missing`, `truncated`, `oversized`).
    #[serde(default)]
    pub forced_counting_mode: Option<CountingMode>,
    /// Optional extra byte delta added by gateway request rewriting.
    #[serde(default)]
    pub rewritten_extra_bytes: Option<i64>,
    /// Optional resolved upstream model name overriding gateway model aliases for vision pricing.
    #[serde(default)]
    pub upstream_model_name: Option<String>,
}

impl std::fmt::Debug for AnalysisInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let body_summary = self
            .request_body
            .as_ref()
            .map(|b| format!("<redacted: {} bytes>", b.len()));
        f.debug_struct("AnalysisInput")
            .field("request_id", &self.request_id)
            .field("model_name", &self.model_name)
            .field("scope", &self.scope)
            .field("tags", &self.tags)
            .field("capability", &self.capability)
            .field("request_endpoint", &self.request_endpoint)
            .field("context_window", &self.context_window)
            .field("prompt_tokens", &self.prompt_tokens)
            .field("completion_tokens", &self.completion_tokens)
            .field("cache_read_tokens", &self.cache_read_tokens)
            .field("cache_rate", &self.cache_rate)
            .field("has_usage", &self.usage.is_some())
            .field("request_body", &body_summary)
            .field("forced_counting_mode", &self.forced_counting_mode)
            .field("rewritten_extra_bytes", &self.rewritten_extra_bytes)
            .field("upstream_model_name", &self.upstream_model_name)
            .finish()
    }
}

/// Metadata section of an [`AnalysisReport`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisMeta {
    /// Request identifier copied from [`AnalysisInput::request_id`].
    pub request_id: String,
    /// Neutral caller scope copied from [`AnalysisInput::scope`].
    pub scope: Option<String>,
    /// Caller-supplied metadata tags copied from [`AnalysisInput::tags`] (gateways may attach
    /// response-side fields such as `finish_reason` or `stream_incomplete` here under schema v1).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tags: BTreeMap<String, String>,
    /// Model name copied from [`AnalysisInput::model_name`].
    pub model_name: String,
    /// Sanitized model context window (`1..=10^12`), if provided and valid.
    pub context_window: Option<u64>,
    /// Accounting mode used for this analysis.
    pub counting_mode: CountingMode,
    /// Detected wire protocol identifier (e.g. `"anthropic_messages"`, `"gemini_generate_content"`, `"openai_chat_completions"`, `"openai_responses"`), or `None` when degraded.
    pub protocol: Option<String>,
    /// Distinct high-confidence agent harness identifiers detected in first-seen prompt order.
    pub detected_harnesses: Vec<String>,
    /// Active tokenizer identifier (e.g. `"o200k_base"`, `"fallback_heuristic"`, `"custom"`).
    pub tokenizer: String,
    /// Ratio `calibrated_sum / raw_sum` rounded to 4 decimals over non-synthetic chunks when calibrated.
    pub calibration_factor: Option<f64>,
}

/// High-level token, window utilization, and cache summary for an [`AnalysisReport`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisSummary {
    /// Total effective prompt tokens (upstream calibrated or locally estimated).
    pub prompt_tokens: u64,
    /// Reported or inferred total completion/output tokens (including separate Gemini thoughts tokens).
    pub completion_tokens: Option<u64>,
    /// Remaining context window capacity (`context_window - prompt_tokens`, clamped at `0`).
    pub remaining_tokens: Option<u64>,
    /// Context window utilization percentage rounded to 2 decimal places.
    pub window_usage_rate: Option<f64>,
    /// Health tier derived from [`Self::window_usage_rate`].
    pub health_status: Option<HealthStatus>,
    /// Prefix-cache read tokens (clamped to `<= prompt_tokens`).
    pub cache_read_tokens: u64,
    /// Exclusive uncached new input tokens (`prompt_tokens - cache_read_tokens - cache_write_tokens`).
    pub new_input_tokens: u64,
    /// Prefix-cache hit rate percentage rounded to 2 decimal places.
    pub cache_hit_rate: Option<f64>,
    /// Reported multimodal token breakdown keyed by modality (`image`, `audio`, `video`, `document`).
    pub multimodal_tokens: Option<IndexMap<String, u64>>,
    /// Prompt cache creation/write tokens (clamped to `<= prompt_tokens - cache_read_tokens`).
    pub cache_write_tokens: u64,
    /// Output reasoning/thinking tokens, if reported.
    pub reasoning_tokens: Option<u64>,
}

/// Aggregated token share for one [`ContextCategory`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisCategory {
    /// Category identifier.
    pub category: ContextCategory,
    /// Localized category label.
    pub label: String,
    /// Total tokens across all items in this category.
    pub tokens: u64,
    /// Percentage of total prompt tokens rounded to 2 decimal places.
    pub ratio: f64,
    /// Number of aggregated items belonging to this category.
    pub item_count: usize,
}

/// Individual chunk-level prompt coordinate and prefix-cache slice within an [`AnalysisItem`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalysisItemSpan {
    /// Chronological prompt-prefix order index of this constituent chunk.
    pub order_index: usize,
    /// Cumulative calibrated token offset at which this chunk starts in the prompt.
    pub token_offset: u64,
    /// Calibrated or estimated token count of this constituent chunk.
    pub tokens: u64,
    /// Prefix-cache hit tokens attributed to this constituent chunk (`<= tokens`).
    pub cached_tokens: u64,
    /// Prefix-cache attribution status for this constituent chunk.
    pub cache_status: CacheStatus,
    /// Locale- and cache-neutral 16-hex SHA-256 prefix hash of this chunk's content.
    pub content_hash: String,
    /// Full Unicode scalar count of this constituent chunk (excluding merged separator headers).
    pub char_count: usize,
    /// Per-span error classification (`Some(bool)` for `ToolResult` spans; `None` for other categories).
    pub is_error: Option<bool>,
    /// Linked tool call identifiers originating on this constituent chunk.
    pub tool_call_ids: Vec<String>,
}

/// Single aggregated context item in an [`AnalysisReport`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalysisItem {
    /// Stable deterministic per-category item identifier (`<category>_<seq>`).
    pub id: String,
    /// Semantic category.
    pub category: ContextCategory,
    /// Display title.
    pub title: String,
    /// Optional locator, path directory, or merged range subtitle.
    pub subtitle: Option<String>,
    /// Optional badge label.
    pub badge: Option<String>,
    /// Declarative harness rule identifier that produced this item, if any.
    pub rule_id: Option<String>,
    /// High-confidence agent harness attribution, if any.
    pub harness: Option<String>,
    /// Originating wire message role, if applicable.
    pub origin_role: Option<OriginRole>,
    /// Number of merged chunks or tool units represented by this item.
    pub group_count: usize,
    /// Earliest prompt-prefix order index among merged chunks.
    pub order_index: usize,
    /// Cumulative calibrated token offset of the earliest constituent chunk.
    pub token_offset: u64,
    /// Calibrated or estimated total token count (`text_tokens + media_tokens`).
    pub tokens: u64,
    /// Calibrated or estimated text-only token count.
    pub text_tokens: u64,
    /// Calibrated or estimated multimodal token count.
    pub media_tokens: u64,
    /// Prefix-cache hit tokens attributed to this item (`sum(spans[].cached_tokens)`).
    pub cached_tokens: u64,
    /// Prefix-cache attribution status.
    pub cache_status: CacheStatus,
    /// Full Unicode scalar count (`content.chars().count()` before any display truncation).
    pub char_count: usize,
    /// Locale- and cache-neutral 16-hex SHA-256 prefix hash folded from constituent chunk hashes.
    pub content_hash: String,
    /// True when [`Self::content`] was truncated to honor `max_content_chars` in `Full` mode.
    pub content_truncated: bool,
    /// Error classification (`Some(bool)` for `ToolResult` items; `None` for other categories).
    pub is_error: Option<bool>,
    /// Human-readable item text content (empty in `SummaryOnly` mode).
    pub content: String,
    /// Attached media descriptors.
    pub media: Vec<ExtractedMedia>,
    /// Linked tool call IDs in first-seen order.
    pub tool_call_ids: Vec<String>,
    /// Constituent chunk-level spans preserving prompt coordinates and cache split.
    pub spans: Vec<AnalysisItemSpan>,
}

/// Complete context analysis report returned by `Engine::analyze`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisReport {
    /// Report JSON contract schema version ([`crate::types::SCHEMA_VERSION`], `1`).
    pub schema_version: u32,
    /// True when the request capability and wire format are supported.
    pub supported: bool,
    /// Human-readable explanation when `supported` is false.
    pub unsupported_reason: Option<String>,
    /// Request metadata, protocol/harness attribution, tokenizer, and counting mode.
    pub meta: AnalysisMeta,
    /// Normalized request-level configuration (`None` when degraded or unsupported).
    pub request_config: Option<RequestConfig>,
    /// Aggregated token and cache summary.
    pub summary: AnalysisSummary,
    /// Per-category distribution ordered by [`crate::types::CATEGORY_ORDER`].
    pub categories: Vec<AnalysisCategory>,
    /// Aggregated items sorted by descending `tokens`, then ascending `order_index`.
    pub items: Vec<AnalysisItem>,
    /// Agent profiler diagnostic insight panels (`None` when degraded, unsupported, or disabled).
    pub insights: Option<AnalysisInsights>,
}

/// Request parameters for extracting a single inline media attachment binary by slot index.
#[derive(Debug, Clone, Copy)]
pub struct MediaBinaryRequest<'a> {
    /// Raw JSON request body string.
    pub request_body: Option<&'a str>,
    /// Zero-based inline media slot index (negative indices yield [`MediaBinaryStatus::NotFound`]).
    pub slot: i64,
    /// Optional HTTP request endpoint path for protocol disambiguation.
    pub request_endpoint: Option<&'a str>,
}

/// Decoded binary payload for a resolved inline media slot.
#[non_exhaustive]
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedMediaBinary {
    /// Zero-based slot index.
    pub slot: usize,
    /// Media kind (`image`, `audio`, `video`, or `document`).
    #[serde(rename = "type")]
    pub media_type: MediaType,
    /// Validated whitelisted MIME type.
    pub mime_type: String,
    /// Raw decoded attachment bytes.
    pub data: Vec<u8>,
}

impl std::fmt::Debug for ResolvedMediaBinary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedMediaBinary")
            .field("slot", &self.slot)
            .field("media_type", &self.media_type)
            .field("mime_type", &self.mime_type)
            .field("data", &format!("<{} bytes>", self.data.len()))
            .finish()
    }
}

/// Outcome of `Engine::extract_media_binary`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaBinaryOutcome {
    /// Resolution status.
    pub status: MediaBinaryStatus,
    /// Decoded media payload when `status == MediaBinaryStatus::Ok`.
    pub media: Option<ResolvedMediaBinary>,
}

impl MediaBinaryOutcome {
    /// Constructs a status-only [`MediaBinaryOutcome`] with `media: None`.
    #[must_use]
    pub const fn degraded(status: MediaBinaryStatus) -> Self {
        Self {
            status,
            media: None,
        }
    }
}
