//! Deep-module orchestration facade [`Engine`] and pluggable [`EngineBuilder`].
//!
//! Assembles the protocol, harness, usage, and vision registries alongside optional cross-request
//! [`TokenCache`] and process-wide [`ParallelExecutor`] seams, exposing zero-I/O `analyze` and
//! `extract_media_binary` entry points.

mod builder;
mod compression;
mod host_config;
mod html;

use std::io::{self, Write};
use std::sync::Arc;

pub use builder::EngineBuilder;
pub use host_config::{DualTrackOutput, EngineConfig};

use crate::error::SpoliaError;
use crate::locale::Locale;
use crate::pipeline::analyze::{
    AnalyzeEnv, StreamableAnalysis, run_analysis, run_analysis_for_json_stream,
};
use crate::pipeline::ingress::{RawBody, extract_media_binary_from_raw};
use crate::pipeline::json_stream::write_report_json_owned;
use crate::pipeline::stream_plan::estimate_report_json_capacity;
use crate::registry::harness::HarnessRegistry;
use crate::registry::protocol::ProtocolRegistry;
use crate::registry::usage::UsageRegistry;
use crate::registry::vision::VisionRegistry;
use crate::tokenizer::token_cache::TokenizerCacheId;
use crate::tokenizer::{DEFAULT_BPE_MAX_THREADS, ParallelExecutor, TokenCache, TokenCounter};
use crate::types::{
    AnalysisDetail, AnalysisInput, AnalysisReport, CompressionOptions, DEFAULT_MAX_MEDIA_URL_CHARS,
    MAX_ANALYZE_BODY_BYTES, MAX_DOM_NODES, MediaBinaryOutcome, MediaBinaryRequest, MediaUrlPolicy,
    ReportHotSummary,
};

#[derive(Clone, Copy)]
pub(super) struct EngineOptions {
    pub(super) locale: Locale,
    pub(super) detail: AnalysisDetail,
    pub(super) include_insights: bool,
    pub(super) max_content_chars: Option<usize>,
    pub(super) media_url_policy: MediaUrlPolicy,
    pub(super) max_media_url_chars: Option<usize>,
    pub(super) max_body_bytes: usize,
    pub(super) max_dom_nodes: usize,
    pub(super) bpe_max_threads: usize,
    pub(super) fast_json_ingress: bool,
}

impl EngineOptions {
    pub(super) const fn new() -> Self {
        Self {
            locale: Locale::En,
            detail: AnalysisDetail::Full,
            include_insights: true,
            max_content_chars: None,
            media_url_policy: MediaUrlPolicy::Preserve,
            max_media_url_chars: Some(DEFAULT_MAX_MEDIA_URL_CHARS),
            max_body_bytes: MAX_ANALYZE_BODY_BYTES,
            max_dom_nodes: MAX_DOM_NODES,
            bpe_max_threads: DEFAULT_BPE_MAX_THREADS,
            fast_json_ingress: true,
        }
    }

    pub(super) fn fmt_into(&self, ds: &mut std::fmt::DebugStruct<'_, '_>) {
        ds.field("locale", &self.locale)
            .field("detail", &self.detail)
            .field("include_insights", &self.include_insights)
            .field("max_content_chars", &self.max_content_chars)
            .field("media_url_policy", &self.media_url_policy)
            .field("max_media_url_chars", &self.max_media_url_chars)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("max_dom_nodes", &self.max_dom_nodes)
            .field("bpe_max_threads", &self.bpe_max_threads)
            .field("fast_json_ingress", &self.fast_json_ingress);
    }
}

/// Zero-I/O, thread-safe context analysis and inline media extraction engine.
///
/// Methods are synchronous and CPU-bound; in async runtimes (such as Tokio), offload `>= 64 KiB`
/// payloads via `spawn_blocking` alongside a shared [`crate::BoundedParallelExecutor`] and optional
/// [`TokenCache`].
pub struct Engine {
    pub(super) opts: EngineOptions,
    pub(super) uses_builtin_o200k: bool,
    pub(super) parallel_executor: Arc<dyn ParallelExecutor>,
    pub(super) tokenizer: Arc<dyn TokenCounter>,
    pub(super) token_cache: Option<Arc<TokenCache>>,
    pub(super) tokenizer_cache_id: TokenizerCacheId,
    pub(super) protocols: ProtocolRegistry,
    pub(super) harness_registry: HarnessRegistry,
    pub(super) usage_registry: UsageRegistry,
    pub(super) vision_registry: VisionRegistry,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("Engine");
        self.opts.fmt_into(&mut ds);
        ds.field("uses_builtin_o200k", &self.uses_builtin_o200k)
            .field("parallel_executor", &self.parallel_executor)
            .field("token_cache", &self.token_cache)
            .field("protocols", &self.protocols)
            .field("harness_rules", &self.harness_registry.rules().len())
            .field("usage_registry", &self.usage_registry)
            .field("vision_registry", &self.vision_registry)
            .finish_non_exhaustive()
    }
}

impl Engine {
    /// Returns a fresh [`EngineBuilder`] for customizing registries, tokenizer, cache, and locale.
    #[must_use]
    pub fn builder() -> EngineBuilder {
        EngineBuilder::new()
    }

    /// Builds a default [`Engine`] (`Locale::En`, built-in Anthropic/Gemini/OpenAI Chat/Responses protocols, 18 harness rules).
    ///
    /// # Errors
    /// Returns [`SpoliaError`] if rule compilation or embedded `o200k_base` setup fails.
    pub fn new() -> Result<Self, SpoliaError> {
        Self::builder().build()
    }

    /// Builds a default [`Engine`] configured for `locale`.
    ///
    /// # Errors
    /// Returns [`SpoliaError`] if rule compilation or embedded `o200k_base` setup fails.
    pub fn with_locale(locale: Locale) -> Result<Self, SpoliaError> {
        Self::builder().locale(locale).build()
    }

    /// Builds an [`Engine`] from a declarative [`EngineConfig`].
    ///
    /// # Errors
    /// Returns [`SpoliaError`] if harness compilation or embedded `o200k_base` setup fails.
    pub fn from_config(config: EngineConfig) -> Result<Self, SpoliaError> {
        config.into_builder().build()
    }

    /// Returns the active output [`Locale`].
    #[must_use]
    pub const fn locale(&self) -> Locale {
        self.opts.locale
    }

    /// Returns the default [`AnalysisDetail`] used by [`Self::analyze`], [`Self::analyze_with_body`], and [`Self::analyze_bytes`].
    #[must_use]
    pub const fn detail(&self) -> AnalysisDetail {
        self.opts.detail
    }

    /// Returns whether Stage-6 Agent Profiler diagnostic `insights` are enabled.
    #[must_use]
    pub const fn include_insights(&self) -> bool {
        self.opts.include_insights
    }

    /// Returns the configured Unicode scalar limit for `AnalysisItem::content` in `Full` mode.
    #[must_use]
    pub const fn max_content_chars(&self) -> Option<usize> {
        self.opts.max_content_chars
    }

    /// Returns the configured HTTP(S) [`MediaUrlPolicy`].
    #[must_use]
    pub const fn media_url_policy(&self) -> MediaUrlPolicy {
        self.opts.media_url_policy
    }

    /// Returns the configured Unicode scalar limit for preserved HTTP(S) media URLs.
    #[must_use]
    pub const fn max_media_url_chars(&self) -> Option<usize> {
        self.opts.max_media_url_chars
    }

    /// Returns the configured maximum request body UTF-8 byte limit.
    #[must_use]
    pub const fn max_body_bytes(&self) -> usize {
        self.opts.max_body_bytes
    }

    /// Returns the configured maximum parsed JSON DOM value node limit.
    #[must_use]
    pub const fn max_dom_nodes(&self) -> usize {
        self.opts.max_dom_nodes
    }

    /// Returns the configured maximum BPE worker thread cap (`1` = single-threaded).
    #[must_use]
    pub const fn bpe_max_threads(&self) -> usize {
        self.opts.bpe_max_threads
    }

    /// Returns whether direct-byte SIMD fast JSON ingress is enabled.
    #[must_use]
    pub const fn fast_json_ingress(&self) -> bool {
        self.opts.fast_json_ingress
    }

    /// Returns the configured process-wide [`ParallelExecutor`] seam.
    #[must_use]
    pub fn parallel_executor(&self) -> &dyn ParallelExecutor {
        self.parallel_executor.as_ref()
    }

    /// Returns the opt-in cross-request [`TokenCache`], or `None` when caching is disabled.
    #[must_use]
    pub fn token_cache(&self) -> Option<&TokenCache> {
        self.token_cache.as_deref()
    }

    /// Returns the registered protocol identifiers in priority evaluation order.
    #[must_use]
    pub fn protocol_ids(&self) -> Vec<&'static str> {
        self.protocols.protocol_ids()
    }

    /// Returns the active compiled [`HarnessRegistry`].
    #[must_use]
    pub const fn harness_registry(&self) -> &HarnessRegistry {
        &self.harness_registry
    }

    /// Analyzes a single inbound LLM API request envelope into a structured [`AnalysisReport`].
    #[must_use]
    pub fn analyze(&self, input: &AnalysisInput) -> AnalysisReport {
        self.analyze_with_body(input, input.request_body.as_deref())
    }

    /// Analyzes an inbound request using a borrowed UTF-8 request body slice without cloning into `input.request_body`.
    #[must_use]
    pub fn analyze_with_body(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&str>,
    ) -> AnalysisReport {
        self.analyze_raw(input, RawBody::Str(raw_body), self.opts.detail)
    }

    /// Analyzes an inbound request using a borrowed raw byte slice, degrading invalid UTF-8 cleanly to [`crate::CountingMode::Truncated`].
    #[must_use]
    pub fn analyze_bytes(&self, input: &AnalysisInput, raw_body: Option<&[u8]>) -> AnalysisReport {
        self.analyze_raw(input, RawBody::Bytes(raw_body), self.opts.detail)
    }

    /// Analyzes an inbound request in zero-content-allocation [`AnalysisDetail::SummaryOnly`] mode.
    #[must_use]
    pub fn analyze_summary(&self, input: &AnalysisInput) -> AnalysisReport {
        self.analyze_summary_with_body(input, input.request_body.as_deref())
    }

    /// Analyzes a borrowed UTF-8 request body in zero-content-allocation [`AnalysisDetail::SummaryOnly`] mode.
    #[must_use]
    pub fn analyze_summary_with_body(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&str>,
    ) -> AnalysisReport {
        self.analyze_raw(input, RawBody::Str(raw_body), AnalysisDetail::SummaryOnly)
    }

    /// Analyzes borrowed raw UTF-8 request bytes in zero-content-allocation [`AnalysisDetail::SummaryOnly`] mode.
    #[must_use]
    pub fn analyze_summary_bytes(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
    ) -> AnalysisReport {
        self.analyze_raw(input, RawBody::Bytes(raw_body), AnalysisDetail::SummaryOnly)
    }

    /// Analyzes borrowed raw bytes directly into a flat [`ReportHotSummary`], skipping item body
    /// allocation, Stage-6 insights, and JSON report serialization.
    #[must_use]
    pub fn analyze_hot_summary_bytes(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
    ) -> ReportHotSummary {
        let report = self.analyze_raw_with_options(
            input,
            RawBody::Bytes(raw_body),
            AnalysisDetail::SummaryOnly,
            false,
        );
        ReportHotSummary::from_report(&report)
    }

    /// Analyzes borrowed raw bytes and serializes the [`AnalysisReport`] directly to UTF-8 JSON bytes
    /// in a single pre-sized allocation without intermediate multi-megabyte body copies.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if report serialization fails.
    pub fn analyze_json_bytes(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compact: bool,
    ) -> Result<Vec<u8>, SpoliaError> {
        let detail = detail_override.unwrap_or(self.opts.detail);
        let env = self.analyze_env(self.opts.include_insights);
        let out = run_analysis_for_json_stream(&env, input, RawBody::Bytes(raw_body), detail);
        stream_analysis_to_vec(out, compact)
    }

    /// Analyzes borrowed raw bytes in a single pass, returning both canonical Schema v1 UTF-8 JSON
    /// bytes and a zero-parse [`ReportHotSummary`].
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if report serialization fails.
    pub fn analyze_dual_bytes(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compact: bool,
    ) -> Result<DualTrackOutput, SpoliaError> {
        let detail = detail_override.unwrap_or(self.opts.detail);
        let env = self.analyze_env(self.opts.include_insights);
        let out = run_analysis_for_json_stream(&env, input, RawBody::Bytes(raw_body), detail);
        let summary = ReportHotSummary::from_report(&out.report);
        let json = stream_analysis_to_vec(out, compact)?;
        Ok(DualTrackOutput::new(json, summary))
    }

    /// Analyzes borrowed raw bytes and streams canonical Schema v1 UTF-8 JSON directly into
    /// `writer` without materializing multi-megabyte item bodies or intermediate JSON buffers.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing to or flushing `writer` fails.
    pub fn analyze_to_writer<W: Write>(
        &self,
        writer: W,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compact: bool,
    ) -> io::Result<()> {
        self.analyze_to_compressed_writer(
            writer,
            input,
            raw_body,
            detail_override,
            compact,
            CompressionOptions::none(),
        )
    }

    /// Analyzes borrowed raw bytes in a single pass, streaming canonical Schema v1 UTF-8 JSON
    /// directly into `writer` and returning a zero-parse [`ReportHotSummary`].
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing to or flushing `writer` fails.
    pub fn analyze_dual_to_writer<W: Write>(
        &self,
        writer: W,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compact: bool,
    ) -> io::Result<ReportHotSummary> {
        self.analyze_dual_to_compressed_writer(
            writer,
            input,
            raw_body,
            detail_override,
            compact,
            CompressionOptions::none(),
        )
    }

    fn analyze_env(&self, include_insights: bool) -> AnalyzeEnv<'_> {
        AnalyzeEnv {
            locale: self.opts.locale,
            max_body_bytes: self.opts.max_body_bytes,
            max_dom_nodes: self.opts.max_dom_nodes,
            bpe_max_threads: self.opts.bpe_max_threads,
            fast_json_ingress: self.opts.fast_json_ingress,
            uses_builtin_o200k: self.uses_builtin_o200k,
            include_insights,
            max_content_chars: self.opts.max_content_chars,
            media_url_policy: self.opts.media_url_policy,
            max_media_url_chars: self.opts.max_media_url_chars,
            parallel_executor: self.parallel_executor.as_ref(),
            tokenizer: self.tokenizer.as_ref(),
            token_cache: self.token_cache.as_deref(),
            tokenizer_cache_id: self.tokenizer_cache_id,
            protocols: &self.protocols,
            harness_registry: &self.harness_registry,
            usage_registry: &self.usage_registry,
            vision_registry: &self.vision_registry,
        }
    }

    fn analyze_raw(
        &self,
        input: &AnalysisInput,
        raw_body: RawBody<'_>,
        detail: AnalysisDetail,
    ) -> AnalysisReport {
        self.analyze_raw_with_options(input, raw_body, detail, self.opts.include_insights)
    }

    fn analyze_raw_with_options(
        &self,
        input: &AnalysisInput,
        raw_body: RawBody<'_>,
        detail: AnalysisDetail,
        include_insights: bool,
    ) -> AnalysisReport {
        let env = self.analyze_env(include_insights);
        run_analysis(&env, input, raw_body, detail)
    }

    /// Extracts and Base64-decodes the single inline media attachment at 0-based `req.slot`.
    #[must_use]
    pub fn extract_media_binary(&self, req: MediaBinaryRequest<'_>) -> MediaBinaryOutcome {
        extract_media_binary_from_raw(
            RawBody::Str(req.request_body),
            req.slot,
            req.request_endpoint,
            self.opts.max_body_bytes,
            self.opts.max_dom_nodes,
            &self.protocols,
        )
    }

    /// Extracts and Base64-decodes the single inline media attachment at 0-based `slot` from raw UTF-8 bytes.
    #[must_use]
    pub fn extract_media_binary_bytes(
        &self,
        request_body: Option<&[u8]>,
        slot: i64,
        request_endpoint: Option<&str>,
    ) -> MediaBinaryOutcome {
        extract_media_binary_from_raw(
            RawBody::Bytes(request_body),
            slot,
            request_endpoint,
            self.opts.max_body_bytes,
            self.opts.max_dom_nodes,
            &self.protocols,
        )
    }
}

fn stream_analysis_to_vec(
    out: StreamableAnalysis<'_>,
    compact: bool,
) -> Result<Vec<u8>, SpoliaError> {
    let mut buf = Vec::with_capacity(estimate_report_json_capacity(
        &out.report,
        &out.stream_plans,
        compact,
    ));
    write_report_json_owned(
        out.report,
        out.stream_plans,
        out.raw_body_bytes,
        &mut buf,
        compact,
    )
    .map_err(|err| SpoliaError::InvalidConfig(format!("failed to serialize report: {err}")))?;
    Ok(buf)
}
