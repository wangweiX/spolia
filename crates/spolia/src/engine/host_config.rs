//! Declarative [`EngineConfig`], [`DualTrackOutput`], and envelope JSON parsing helpers.
//!
//! Centralizes language-neutral engine assembly and dual-track output types reused identically
//! by Rust callers and the C-ABI, Python, and Node.js bindings.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{Engine, EngineBuilder};
use crate::error::SpoliaError;
use crate::locale::Locale;
use crate::registry::harness_templates::HarnessPack;
use crate::tokenizer::{ParallelExecutor, TokenCache};
use crate::types::{AnalysisDetail, AnalysisInput, MediaUrlPolicy, ReportHotSummary};

const fn default_true() -> bool {
    true
}

/// Combined dual-track analysis output carrying both serialized Schema v1 JSON bytes and a
/// zero-parse [`ReportHotSummary`] extracted in the same analysis pass.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DualTrackOutput {
    /// Canonical `schema_version=1` UTF-8 JSON report bytes.
    pub json: Vec<u8>,
    /// Flat native telemetry summary projected directly from the report without JSON re-parsing.
    pub summary: ReportHotSummary,
}

impl DualTrackOutput {
    /// Constructs a [`DualTrackOutput`] from serialized JSON bytes and its projected summary.
    #[must_use]
    pub const fn new(json: Vec<u8>, summary: ReportHotSummary) -> Self {
        Self { json, summary }
    }
}

/// Declarative, JSON-serializable configuration for constructing an [`Engine`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// Report output locale (`"en"` default, `"zh-CN"` for Simplified Chinese).
    pub locale: Locale,
    /// Default report detail mode (`"full"` or `"summary_only"`).
    pub detail: AnalysisDetail,
    /// Enables Stage-6 Agent Profiler diagnostic `insights` panels (default `true`).
    #[serde(default = "default_true")]
    pub include_insights: bool,
    /// Optional Unicode scalar cap on `AnalysisItem::content` in `Full` mode.
    pub max_content_chars: Option<usize>,
    /// External HTTP(S) media URL handling policy (`"preserve"`, `"strip_query"`, `"redact"`).
    pub media_url_policy: MediaUrlPolicy,
    /// Optional override for `max_media_url_chars` (`None` keeps the 2048-char default;
    /// `Some(None)` disables truncation; `Some(Some(n))` caps preserved URLs at `n` scalars).
    pub max_media_url_chars: Option<Option<usize>>,
    /// Optional override for maximum inbound request body UTF-8 bytes.
    pub max_body_bytes: Option<usize>,
    /// Optional override for maximum parsed JSON DOM value nodes.
    pub max_dom_nodes: Option<usize>,
    /// Optional maximum BPE worker thread cap per large-text pass.
    pub bpe_max_threads: Option<usize>,
    /// Optional dedicated `BoundedParallelExecutor` concurrency budget.
    pub bpe_global_budget: Option<usize>,
    /// Optional dedicated cross-request `TokenCache` entry capacity.
    pub token_cache_capacity: Option<usize>,
    /// Enables direct-byte SIMD fast JSON ingress (default `true`).
    #[serde(default = "default_true")]
    pub fast_json_ingress: bool,
    /// Disables the 18 built-in harness rules when `true`.
    pub without_builtin_harness: bool,
    /// Names of built-in or previously registered harness rules to disable.
    pub disabled_harness_rules: Vec<String>,
    /// Declarative harness packs prepended ahead of built-in rules.
    pub prepend_harness_packs: Vec<HarnessPack>,
    /// Declarative harness packs appended after built-in rules.
    pub harness_packs: Vec<HarnessPack>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineConfig {
    /// Returns the default [`EngineConfig`] matching [`EngineBuilder::new`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            locale: Locale::En,
            detail: AnalysisDetail::Full,
            include_insights: true,
            max_content_chars: None,
            media_url_policy: MediaUrlPolicy::Preserve,
            max_media_url_chars: None,
            max_body_bytes: None,
            max_dom_nodes: None,
            bpe_max_threads: None,
            bpe_global_budget: None,
            token_cache_capacity: None,
            fast_json_ingress: true,
            without_builtin_harness: false,
            disabled_harness_rules: Vec::new(),
            prepend_harness_packs: Vec::new(),
            harness_packs: Vec::new(),
        }
    }

    /// Parses an [`EngineConfig`] from UTF-8 JSON bytes (empty/whitespace returns defaults).
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] when `raw` is not valid UTF-8 or valid config JSON.
    pub fn from_json_bytes(raw: &[u8]) -> Result<Self, SpoliaError> {
        if raw.iter().all(u8::is_ascii_whitespace) {
            return Ok(Self::new());
        }
        serde_json::from_slice(raw)
            .map_err(|err| SpoliaError::InvalidConfig(format!("invalid engine config JSON: {err}")))
    }

    /// Parses an [`EngineConfig`] from a JSON string (empty/whitespace returns defaults).
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] when `raw` is not valid config JSON.
    pub fn from_json_str(raw: &str) -> Result<Self, SpoliaError> {
        Self::from_json_bytes(raw.as_bytes())
    }

    /// Converts this declarative configuration into an [`EngineBuilder`].
    #[must_use]
    pub fn into_builder(self) -> EngineBuilder {
        let mut builder = EngineBuilder::new()
            .locale(self.locale)
            .detail(self.detail)
            .include_insights(self.include_insights)
            .max_content_chars(self.max_content_chars)
            .media_url_policy(self.media_url_policy)
            .fast_json_ingress(self.fast_json_ingress);

        if let Some(limit) = self.max_media_url_chars {
            builder = builder.max_media_url_chars(limit);
        }
        if let Some(limit) = self.max_body_bytes {
            builder = builder.max_body_bytes(limit);
        }
        if let Some(limit) = self.max_dom_nodes {
            builder = builder.max_dom_nodes(limit);
        }
        if let Some(threads) = self.bpe_max_threads {
            builder = builder.bpe_max_threads(threads);
        }
        if let Some(budget) = self.bpe_global_budget {
            builder = builder.bpe_global_budget(budget);
        }
        if let Some(cap) = self.token_cache_capacity {
            builder = builder.with_token_cache_capacity(cap);
        }
        if self.without_builtin_harness {
            builder = builder.without_builtin_harness();
        }
        for rule_name in self.disabled_harness_rules {
            builder = builder.disable_harness_rule(rule_name);
        }
        for pack in self.prepend_harness_packs {
            builder = builder.prepend_harness_pack(pack);
        }
        for pack in self.harness_packs {
            builder = builder.with_harness_pack(pack);
        }
        builder
    }

    /// Builds an [`Engine`] from this config, attaching optional shared `TokenCache` and
    /// `ParallelExecutor` handles (overriding `token_cache_capacity` / `bpe_global_budget`).
    ///
    /// # Errors
    /// Returns [`SpoliaError`] if harness compilation or embedded tokenizer setup fails.
    pub fn build_with_resources(
        self,
        shared_cache: Option<Arc<TokenCache>>,
        shared_executor: Option<Arc<dyn ParallelExecutor>>,
    ) -> Result<Engine, SpoliaError> {
        let mut builder = self.into_builder();
        if let Some(cache) = shared_cache {
            builder = builder.token_cache(cache);
        }
        if let Some(exec) = shared_executor {
            builder = builder.parallel_executor(exec);
        }
        builder.build()
    }
}

impl AnalysisInput {
    /// Parses an optional JSON metadata envelope byte slice into an [`AnalysisInput`].
    ///
    /// Returns [`AnalysisInput::default`] when `envelope_json` is `None` or ASCII whitespace only.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] when the envelope JSON cannot be deserialized.
    pub fn from_envelope_json_bytes(envelope_json: Option<&[u8]>) -> Result<Self, SpoliaError> {
        let Some(raw) = envelope_json else {
            return Ok(Self::default());
        };
        if raw.iter().all(u8::is_ascii_whitespace) {
            return Ok(Self::default());
        }
        serde_json::from_slice(raw).map_err(|err| {
            SpoliaError::InvalidConfig(format!("invalid analysis input envelope JSON: {err}"))
        })
    }

    /// Parses an optional JSON metadata envelope string into an [`AnalysisInput`].
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] when the envelope JSON cannot be deserialized.
    pub fn from_envelope_json_str(envelope_json: Option<&str>) -> Result<Self, SpoliaError> {
        Self::from_envelope_json_bytes(envelope_json.map(str::as_bytes))
    }
}
