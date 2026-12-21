//! `spolia` — LLM Context Anatomy, Token Calibration & Prefix-Cache Attribution Engine.
//!
//! Zero-I/O, deterministic token attribution, prefix-cache auditing, multimodal pricing,
//! and declarative agent-harness decomposition over a two-layer pluggable registry architecture.
//!
//! # Examples
//!
//! ## Zero-Copy Request Analysis
//!
//! ```rust
//! use spolia::{AnalysisInput, CountingMode, Engine};
//!
//! # fn main() -> Result<(), spolia::SpoliaError> {
//! let engine = Engine::new()?;
//! let meta = AnalysisInput {
//!     request_id: "req-1".into(),
//!     model_name: "gpt-4o".into(),
//!     ..AnalysisInput::default()
//! };
//! let body = r#"{"messages":[{"role":"user","content":"hello world"}]}"#;
//!
//! let report = engine.analyze_with_body(&meta, Some(body));
//! assert!(report.supported);
//! assert!(report.summary.prompt_tokens > 0);
//!
//! let bytes_report = engine.analyze_bytes(&meta, Some(body.as_bytes()));
//! assert_eq!(bytes_report.summary.prompt_tokens, report.summary.prompt_tokens);
//!
//! let summary = engine.analyze_summary_bytes(&meta, Some(body.as_bytes()));
//! assert_eq!(summary.summary.prompt_tokens, report.summary.prompt_tokens);
//! assert!(summary.items.iter().all(|item| item.content.is_empty()));
//!
//! let bad_utf8 = engine.analyze_bytes(&meta, Some(&[0xFF, 0xFE]));
//! assert_eq!(bad_utf8.meta.counting_mode, CountingMode::Truncated);
//! # Ok(())
//! # }
//! ```
//!
//! ## Extending With a Custom JSON Harness Pack
//!
//! ```rust
//! use spolia::{AnalysisInput, Engine};
//!
//! # fn main() -> Result<(), spolia::SpoliaError> {
//! let pack_json = r#"{
//!   "name": "acme-pack",
//!   "rules": [{
//!     "kind": "xml_section_block",
//!     "name": "acme_policy",
//!     "scopes": ["system"],
//!     "tags": ["acme_policy"],
//!     "category": "system",
//!     "badge": "policy",
//!     "default_title": "Acme Policy"
//!   }]
//! }"#;
//!
//! let engine = Engine::builder()
//!     .with_harness_pack_json(pack_json)?
//!     .build()?;
//! let report = engine.analyze(&AnalysisInput {
//!     request_id: "req-2".into(),
//!     model_name: "gpt-4o".into(),
//!     request_body: Some(
//!         r#"{"messages":[{"role":"system","content":"Base.\n<acme_policy>Keep secrets safe.</acme_policy>"}]}"#
//!             .into(),
//!     ),
//!     ..AnalysisInput::default()
//! });
//! assert!(report.items.iter().any(|item| item.title == "Acme Policy"));
//! # Ok(())
//! # }
//! ```
//!
//! ## Async & Tokio Gateway Integration
//!
//! [`Engine`] is strictly zero-I/O, synchronous, and `Send + Sync`. Small payloads (`< 64 KiB`)
//! complete in microseconds, whereas large payloads (`>= 64 KiB` up to `256 MiB`) execute CPU-bound
//! SIMD JSON decoding, SHA-256 hashing, and parallel BPE tokenization. Inside async runtimes such
//! as Tokio, offload large payloads via `tokio::task::spawn_blocking` and attach a shared
//! [`BoundedParallelExecutor`] so concurrent requests cannot starve async I/O reactor threads:
//!
//! ```rust,ignore
//! use std::sync::Arc;
//! use spolia::{AnalysisInput, BoundedParallelExecutor, Engine, TokenCache};
//!
//! let engine = Arc::new(
//!     Engine::builder()
//!         .bpe_max_threads(4)
//!         .parallel_executor(BoundedParallelExecutor::shared(8))
//!         .token_cache(TokenCache::shared(16_384))
//!         .build()?,
//! );
//! let report = tokio::task::spawn_blocking(move || {
//!     engine.analyze_bytes(&meta, Some(&raw_body_bytes))
//! })
//! .await?;
//! ```

#![forbid(unsafe_code)]

mod engine;
mod error;
pub(crate) mod harness;
pub(crate) mod json_ingress;
mod locale;
pub(crate) mod media;
pub(crate) mod pipeline;
pub mod protocols;
pub mod registry;
pub mod tokenizer;
pub(crate) mod tools;
pub mod types;

pub use engine::{DualTrackOutput, Engine, EngineBuilder, EngineConfig};
pub use error::SpoliaError;
pub use locale::{Labels, Locale};
pub use media::{ValidatedMediaSource, sanitize_media_source};
pub use pipeline::calibrate_tokens;
pub use protocols::{
    AnthropicMessagesProtocol, GeminiGenerateContentProtocol, OpenAiChatProtocol,
    OpenAiResponsesProtocol,
};
pub use registry::{
    DetectContext, ExtractContext, ExtractedProtocolPayload, HarnessPack, HarnessRegistry,
    HarnessRuleTemplate, JsonObject, NormalizedUsage, ProtocolDetection, ProtocolRegistry,
    ProtocolResolution, UsageDialect, UsageRegistry, VisionEstimate, VisionEstimateRequest,
    VisionPricingPolicy, VisionRegistry, WireProtocol,
};
pub use tokenizer::{
    BoundedParallelExecutor, CachedTokenizer, DEFAULT_BPE_MAX_THREADS,
    DEFAULT_TOKEN_CACHE_CAPACITY, DEFAULT_TOKEN_CACHE_MIN_BYTES, FallbackTokenizer, O200kTokenizer,
    ParallelExecutor, ScopedParallelExecutor, TokenCache, TokenCacheStats, TokenCounter,
};
pub use types::{
    AnalysisCategory, AnalysisDetail, AnalysisInput, AnalysisInsights, AnalysisItem,
    AnalysisItemSpan, AnalysisMeta, AnalysisReport, AnalysisSummary, CacheBreakpoint,
    CacheInsights, CacheStatus, CalibratedChunkTokens, ChunkBody, ChunkCacheBreakpoint, ChunkFlags,
    CompressionOptions, ContextCategory, ConversationInsights, CountingMode,
    DEFAULT_COMPRESSION_LEVEL, DEFAULT_MAX_MEDIA_URL_CHARS, DeclaredToolGroup, DuplicateGroup,
    DuplicateKind, ExtractedChunk, ExtractedChunkCold, ExtractedMedia, HealthStatus,
    LowEfficiencyItem, MAX_ANALYZE_BODY_BYTES, MAX_COMPRESSION_LEVEL, MAX_DOM_NODES, MAX_IMAGE_DIM,
    MAX_PRETTY_PRINT_JSON_CHARS, McpServerStat, MediaBinaryOutcome, MediaBinaryRequest,
    MediaBinaryStatus, MediaSlotCounter, MediaType, MediaUrlPolicy, ModalityWeights, OriginRole,
    OutputFormat, RedundancyInsights, ReportHotSummary, RequestConfig, ResolvedMediaBinary,
    RoleStat, SCHEMA_VERSION, StreamCompression, TextFingerprint, ToolErrorStreak, ToolsInsights,
    TurnSummary, VolatilePrefixSignal, VolatileSignalKind, WireRole, badge,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync_debug<T: Send + Sync + std::fmt::Debug>() {}

    #[test]
    fn public_surface_implements_send_sync_and_debug() {
        assert_send_sync_debug::<Engine>();
        assert_send_sync_debug::<EngineBuilder>();
        assert_send_sync_debug::<EngineConfig>();
        assert_send_sync_debug::<DualTrackOutput>();
        assert_send_sync_debug::<ReportHotSummary>();
        assert_send_sync_debug::<SpoliaError>();
        assert_send_sync_debug::<AnalysisDetail>();
        assert_send_sync_debug::<OutputFormat>();
        assert_send_sync_debug::<StreamCompression>();
        assert_send_sync_debug::<CompressionOptions>();
        assert_send_sync_debug::<MediaUrlPolicy>();
        assert_send_sync_debug::<AnalysisInput>();
        assert_send_sync_debug::<AnalysisReport>();
        assert_send_sync_debug::<AnalysisInsights>();
        assert_send_sync_debug::<CacheBreakpoint>();
        assert_send_sync_debug::<ChunkCacheBreakpoint>();
        assert_send_sync_debug::<RequestConfig>();
        assert_send_sync_debug::<ProtocolRegistry>();
        assert_send_sync_debug::<ProtocolResolution<'_>>();
        assert_send_sync_debug::<ChunkBody>();
        assert_send_sync_debug::<ChunkFlags>();
        assert_send_sync_debug::<ExtractedChunkCold>();
        assert_send_sync_debug::<TextFingerprint>();
        assert_send_sync_debug::<WireRole>();
        assert_send_sync_debug::<HarnessRegistry>();
        assert_send_sync_debug::<UsageRegistry>();
        assert_send_sync_debug::<VisionRegistry>();
        assert_send_sync_debug::<O200kTokenizer>();
        assert_send_sync_debug::<ScopedParallelExecutor>();
        assert_send_sync_debug::<BoundedParallelExecutor>();
        assert_send_sync_debug::<TokenCache>();
        assert_send_sync_debug::<TokenCacheStats>();
        assert_send_sync_debug::<CachedTokenizer>();
        assert_send_sync_debug::<FallbackTokenizer>();
        assert_send_sync_debug::<AnthropicMessagesProtocol>();
        assert_send_sync_debug::<GeminiGenerateContentProtocol>();
        assert_send_sync_debug::<OpenAiChatProtocol>();
        assert_send_sync_debug::<OpenAiResponsesProtocol>();
        assert_send_sync_debug::<ExtractContext<'_>>();
        assert_send_sync_debug::<ValidatedMediaSource<'_>>();
        assert_send_sync_debug::<VisionEstimateRequest<'_>>();
    }

    #[test]
    fn all_56_static_lazylock_regexes_compile_without_silent_none() {
        let all_regexes: [(&str, &regex::Regex); 56] = [
            // harness/span_tracker.rs (2)
            ("HEADING_RE", &*crate::harness::span_tracker::HEADING_RE),
            (
                "BLANK_LINE_RE",
                &*crate::harness::span_tracker::BLANK_LINE_RE,
            ),
            // media/source.rs (1)
            (
                "DATA_URI_HEADER_RE",
                &*crate::media::source::DATA_URI_HEADER_RE,
            ),
            // tools/tool_error.rs (1)
            (
                "TOOL_ERROR_HINT_RE",
                &*crate::tools::tool_error::TOOL_ERROR_HINT_RE,
            ),
            // pipeline/insights/cache.rs (3)
            (
                "ISO_TIMESTAMP_RE",
                &*crate::pipeline::insights::ISO_TIMESTAMP_RE,
            ),
            (
                "CURRENT_DATE_LINE_RE",
                &*crate::pipeline::insights::CURRENT_DATE_LINE_RE,
            ),
            ("UUID_V4_RE", &*crate::pipeline::insights::UUID_V4_RE),
            // protocols/chat_chunks_user.rs (1)
            (
                "SYNTHETIC_MEDIA_PLACEHOLDER_RE",
                &*crate::protocols::chat_chunks_user::SYNTHETIC_MEDIA_PLACEHOLDER_RE,
            ),
            // registry/vision_builtin.rs (1)
            (
                "CLAUDE_FAMILY_VERSION_RE",
                &*crate::registry::vision_builtin::CLAUDE_FAMILY_VERSION_RE,
            ),
            // harness/paths.rs (4)
            (
                "WINDOWS_DRIVE_RE",
                &*crate::harness::paths::WINDOWS_DRIVE_RE,
            ),
            (
                "EXPLICIT_BASENAME_EXT_RE",
                &*crate::harness::paths::EXPLICIT_BASENAME_EXT_RE,
            ),
            (
                "DOTFILE_BASENAME_RE",
                &*crate::harness::paths::DOTFILE_BASENAME_RE,
            ),
            (
                "RELATIVE_BASENAME_EXT_RE",
                &*crate::harness::paths::RELATIVE_BASENAME_EXT_RE,
            ),
            // tools/shell.rs (6)
            (
                "STDERR_DEVNULL_RE",
                &*crate::tools::shell::STDERR_DEVNULL_RE,
            ),
            (
                "SED_PRINT_SCRIPT_RE",
                &*crate::tools::shell::SED_PRINT_SCRIPT_RE,
            ),
            ("INT_LITERAL_RE", &*crate::tools::shell::INT_LITERAL_RE),
            (
                "SHORT_NUM_FLAG_RE",
                &*crate::tools::shell::SHORT_NUM_FLAG_RE,
            ),
            ("CODEX_TOOL_JS_RE", &*crate::tools::shell::CODEX_TOOL_JS_RE),
            ("CODEX_CMD_JS_RE", &*crate::tools::shell::CODEX_CMD_JS_RE),
            // tools/xml_cache.rs (2)
            (
                "NS_CONTAINER_OPEN_RE",
                &*crate::tools::xml_cache::NS_CONTAINER_OPEN_RE,
            ),
            (
                "NS_CONTAINER_CLOSE_RE",
                &*crate::tools::xml_cache::NS_CONTAINER_CLOSE_RE,
            ),
            // tools/xml_calls.rs (12)
            (
                "TOOL_CALL_OPEN_RE",
                &*crate::tools::xml_calls::TOOL_CALL_OPEN_RE,
            ),
            (
                "TOOL_CALL_CLOSE_RE",
                &*crate::tools::xml_calls::TOOL_CALL_CLOSE_RE,
            ),
            (
                "QWEN_FUNC_OPEN_RE",
                &*crate::tools::xml_calls::QWEN_FUNC_OPEN_RE,
            ),
            (
                "QWEN_FUNC_CLOSE_RE",
                &*crate::tools::xml_calls::QWEN_FUNC_CLOSE_RE,
            ),
            ("PARAM_OPEN_RE", &*crate::tools::xml_calls::PARAM_OPEN_RE),
            ("PARAM_CLOSE_RE", &*crate::tools::xml_calls::PARAM_CLOSE_RE),
            (
                "HYBRID_NAME_HEAD_RE",
                &*crate::tools::xml_calls::HYBRID_NAME_HEAD_RE,
            ),
            (
                "GLM_NAME_HEAD_RE",
                &*crate::tools::xml_calls::GLM_NAME_HEAD_RE,
            ),
            (
                "GLM_ARG_KEY_CLOSE_RE",
                &*crate::tools::xml_calls::GLM_ARG_KEY_CLOSE_RE,
            ),
            (
                "GLM_ARG_VAL_CLOSE_RE",
                &*crate::tools::xml_calls::GLM_ARG_VAL_CLOSE_RE,
            ),
            (
                "STRING_TRUE_ATTR_RE",
                &*crate::tools::xml_calls::STRING_TRUE_ATTR_RE,
            ),
            (
                "NUMBER_LITERAL_RE",
                &*crate::tools::xml_calls::NUMBER_LITERAL_RE,
            ),
            // tools/xml_invoke.rs (11)
            (
                "DSML_CONTAINER_OPEN_RE",
                &*crate::tools::xml_invoke::DSML_CONTAINER_OPEN_RE,
            ),
            (
                "DSML_CONTAINER_CLOSE_RE",
                &*crate::tools::xml_invoke::DSML_CONTAINER_CLOSE_RE,
            ),
            (
                "PLAIN_CONTAINER_OPEN_RE",
                &*crate::tools::xml_invoke::PLAIN_CONTAINER_OPEN_RE,
            ),
            (
                "PLAIN_CONTAINER_CLOSE_RE",
                &*crate::tools::xml_invoke::PLAIN_CONTAINER_CLOSE_RE,
            ),
            ("INVOKE_OPEN_RE", &*crate::tools::xml_invoke::INVOKE_OPEN_RE),
            (
                "INVOKE_CLOSE_RE",
                &*crate::tools::xml_invoke::INVOKE_CLOSE_RE,
            ),
            (
                "INVOKE_PARAM_OPEN_RE",
                &*crate::tools::xml_invoke::INVOKE_PARAM_OPEN_RE,
            ),
            (
                "INVOKE_PARAM_CLOSE_RE",
                &*crate::tools::xml_invoke::INVOKE_PARAM_CLOSE_RE,
            ),
            (
                "DEEPSEEK_CALLS_OPEN_RE",
                &*crate::tools::xml_invoke::DEEPSEEK_CALLS_OPEN_RE,
            ),
            (
                "DEEPSEEK_CALLS_CLOSE_RE",
                &*crate::tools::xml_invoke::DEEPSEEK_CALLS_CLOSE_RE,
            ),
            (
                "DEEPSEEK_SINGLE_CALL_RE",
                &*crate::tools::xml_invoke::DEEPSEEK_SINGLE_CALL_RE,
            ),
            // tools/xml_defs.rs (3)
            ("TOOLS_PROBE_RE", &*crate::tools::xml_defs::TOOLS_PROBE_RE),
            ("TOOLS_OPEN_RE", &*crate::tools::xml_defs::TOOLS_OPEN_RE),
            ("TOOLS_CLOSE_RE", &*crate::tools::xml_defs::TOOLS_CLOSE_RE),
            // tools/xml_responses.rs (9)
            (
                "TOOL_RESPONSE_PROBE_RE",
                &*crate::tools::xml_responses::TOOL_RESPONSE_PROBE_RE,
            ),
            (
                "TOOL_RESPONSE_OPEN_RE",
                &*crate::tools::xml_responses::TOOL_RESPONSE_OPEN_RE,
            ),
            (
                "TOOL_RESPONSE_CLOSE_RE",
                &*crate::tools::xml_responses::TOOL_RESPONSE_CLOSE_RE,
            ),
            (
                "FUNCTION_RESULTS_CLOSE_RE",
                &*crate::tools::xml_responses::FUNCTION_RESULTS_CLOSE_RE,
            ),
            (
                "XML_RESP_ID_ATTR_RE",
                &*crate::tools::xml_responses::XML_RESP_ID_ATTR_RE,
            ),
            (
                "XML_RESP_NAME_ATTR_RE",
                &*crate::tools::xml_responses::XML_RESP_NAME_ATTR_RE,
            ),
            (
                "RESULT_OPEN_RE",
                &*crate::tools::xml_responses::RESULT_OPEN_RE,
            ),
            (
                "RESULT_CLOSE_RE",
                &*crate::tools::xml_responses::RESULT_CLOSE_RE,
            ),
            (
                "FUNC_RESULT_TOOL_NAME_RE",
                &*crate::tools::xml_responses::FUNC_RESULT_TOOL_NAME_RE,
            ),
        ];
        for (name, compiled) in all_regexes {
            assert!(
                !compiled.as_str().is_empty(),
                "static LazyLock<Regex> {name} must be non-empty"
            );
        }
    }
}
