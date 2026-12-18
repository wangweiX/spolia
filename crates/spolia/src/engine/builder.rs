//! Fluent [`EngineBuilder`] assembling pluggable registries, executors, tokenizers, and caches.
//!
//! Validates declarative harness packs and embedded `o200k_base` assets fail-fast during
//! [`EngineBuilder::build`] before constructing an immutable [`super::Engine`].

use std::sync::Arc;

use super::{Engine, EngineOptions};
use crate::error::SpoliaError;
use crate::harness::builtin_harness_registry;
use crate::locale::Locale;
use crate::registry::harness::{HarnessRegistration, HarnessRegistry};
use crate::registry::harness_templates::HarnessPack;
use crate::registry::protocol::{ProtocolRegistry, WireProtocol};
use crate::registry::usage::{UsageDialect, UsageRegistry};
use crate::registry::vision::{VisionPricingPolicy, VisionRegistry};
#[cfg(not(feature = "embedded-o200k"))]
use crate::tokenizer::FallbackTokenizer;
#[cfg(feature = "embedded-o200k")]
use crate::tokenizer::O200kTokenizer;
use crate::tokenizer::token_cache::TokenizerCacheId;
use crate::tokenizer::{
    BoundedParallelExecutor, CachedTokenizer, ParallelExecutor, ScopedParallelExecutor, TokenCache,
    TokenCounter,
};
use crate::types::{AnalysisDetail, MediaUrlPolicy};

/// Builder for configuring a custom [`Engine`] with pluggable protocols, harness packs, usage dialects, vision pricing, and opt-in token caching.
pub struct EngineBuilder {
    opts: EngineOptions,
    parallel_executor: Option<Arc<dyn ParallelExecutor>>,
    tokenizer: Option<Arc<dyn TokenCounter>>,
    token_cache: Option<Arc<TokenCache>>,
    custom_protocols: Option<ProtocolRegistry>,
    extra_protocols: Vec<Arc<dyn WireProtocol>>,
    include_builtin_harness: bool,
    harness_ops: Vec<HarnessRegistration>,
    usage_registry: UsageRegistry,
    vision_registry: VisionRegistry,
}

impl std::fmt::Debug for EngineBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("EngineBuilder");
        self.opts.fmt_into(&mut ds);
        ds.field("parallel_executor", &self.parallel_executor)
            .field("has_custom_tokenizer", &self.tokenizer.is_some())
            .field("token_cache", &self.token_cache)
            .field("custom_protocols", &self.custom_protocols)
            .field("extra_protocols_count", &self.extra_protocols.len())
            .field("include_builtin_harness", &self.include_builtin_harness)
            .field("harness_ops_count", &self.harness_ops.len())
            .field("usage_registry", &self.usage_registry)
            .field("vision_registry", &self.vision_registry)
            .finish_non_exhaustive()
    }
}

impl Default for EngineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineBuilder {
    /// Creates a new builder initialized with `Locale::En`, built-in registries, no token cache, and
    /// offline `o200k_base` tokenization (when `embedded-o200k` is enabled, else `FallbackTokenizer`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            opts: EngineOptions::new(),
            parallel_executor: None,
            tokenizer: None,
            token_cache: None,
            custom_protocols: None,
            extra_protocols: Vec::new(),
            include_builtin_harness: true,
            harness_ops: Vec::new(),
            usage_registry: UsageRegistry::new(),
            vision_registry: VisionRegistry::default_builtin(),
        }
    }

    /// Sets the report output locale (`Locale::En` default, `Locale::ZhCn` for Simplified Chinese).
    #[must_use]
    pub const fn locale(mut self, locale: Locale) -> Self {
        self.opts.locale = locale;
        self
    }

    /// Sets the default [`AnalysisDetail`] (`Full` or zero-content-allocation `SummaryOnly`).
    #[must_use]
    pub const fn detail(mut self, detail: AnalysisDetail) -> Self {
        self.opts.detail = detail;
        self
    }

    /// Enables or disables Stage-6 Agent Profiler `insights` panels (default `true`; `false` sets `report.insights = None`).
    #[must_use]
    pub const fn include_insights(mut self, include_insights: bool) -> Self {
        self.opts.include_insights = include_insights;
        self
    }

    /// Caps `AnalysisItem::content` to at most `max_chars` Unicode scalars in `Full` mode, preserving `char_count` and setting `content_truncated`.
    #[must_use]
    pub const fn max_content_chars(mut self, max_chars: Option<usize>) -> Self {
        self.opts.max_content_chars = max_chars;
        self
    }

    /// Configures how external HTTP(S) media URLs are emitted in [`crate::ExtractedMedia::url`].
    #[must_use]
    pub const fn media_url_policy(mut self, policy: MediaUrlPolicy) -> Self {
        self.opts.media_url_policy = policy;
        self
    }

    /// Caps preserved HTTP(S) media URLs to at most `max_chars` Unicode scalars (`None` disables the cap; default [`crate::DEFAULT_MAX_MEDIA_URL_CHARS`]).
    #[must_use]
    pub const fn max_media_url_chars(mut self, max_chars: Option<usize>) -> Self {
        self.opts.max_media_url_chars = max_chars;
        self
    }

    /// Overrides the inbound request body UTF-8 byte cap before degrading to `oversized`.
    #[must_use]
    pub const fn max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.opts.max_body_bytes = max_body_bytes;
        self
    }

    /// Overrides the inbound JSON DOM value node cap before degrading to `oversized`.
    #[must_use]
    pub const fn max_dom_nodes(mut self, max_dom_nodes: usize) -> Self {
        self.opts.max_dom_nodes = max_dom_nodes;
        self
    }

    /// Sets the maximum worker threads per large-text BPE pass (`0` or `1` = single-threaded; default [`crate::DEFAULT_BPE_MAX_THREADS`]).
    #[must_use]
    pub const fn bpe_max_threads(mut self, max_threads: usize) -> Self {
        self.opts.bpe_max_threads = if max_threads == 0 { 1 } else { max_threads };
        self
    }

    /// Enables or disables direct-byte SIMD fast JSON ingress (`true` default; `false` forces `serde_json` DOM).
    #[must_use]
    pub const fn fast_json_ingress(mut self, enabled: bool) -> Self {
        self.opts.fast_json_ingress = enabled;
        self
    }

    /// Attaches a pluggable process-wide [`ParallelExecutor`] (such as a shared [`BoundedParallelExecutor`]) for multi-core BPE/JSON passes.
    #[must_use]
    pub fn parallel_executor(mut self, executor: Arc<dyn ParallelExecutor>) -> Self {
        self.parallel_executor = Some(executor);
        self
    }

    /// Convenience helper attaching a dedicated [`BoundedParallelExecutor`] capped at `max_concurrent_workers`.
    #[must_use]
    pub fn bpe_global_budget(self, max_concurrent_workers: usize) -> Self {
        self.parallel_executor(BoundedParallelExecutor::shared(max_concurrent_workers))
    }

    /// Attaches an opt-in cross-request content-fingerprint [`TokenCache`] (e.g. [`TokenCache::shared`]).
    #[must_use]
    pub fn token_cache(mut self, cache: Arc<TokenCache>) -> Self {
        self.token_cache = Some(cache);
        self
    }

    /// Convenience helper attaching a dedicated [`TokenCache`] bounded to `max_entries` entries.
    #[must_use]
    pub fn with_token_cache_capacity(self, max_entries: usize) -> Self {
        self.token_cache(TokenCache::shared(max_entries))
    }

    /// Replaces the text token counter (defaults to embedded `o200k_base` under `embedded-o200k`, or [`crate::FallbackTokenizer`]).
    #[must_use]
    pub fn tokenizer(mut self, tokenizer: Arc<dyn TokenCounter>) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    /// Registers an additional [`WireProtocol`] adapter without modifying core engine code.
    #[must_use]
    pub fn with_protocol(mut self, protocol: Arc<dyn WireProtocol>) -> Self {
        self.extra_protocols.push(protocol);
        self
    }

    /// Replaces the built-in protocol registry with a caller-supplied [`ProtocolRegistry`].
    #[must_use]
    pub fn with_protocol_registry(mut self, registry: ProtocolRegistry) -> Self {
        self.custom_protocols = Some(registry);
        self
    }

    /// Appends a declarative [`HarnessPack`] to the active harness registry.
    #[must_use]
    pub fn with_harness_pack(mut self, pack: HarnessPack) -> Self {
        self.harness_ops.push(HarnessRegistration::Append(pack));
        self
    }

    /// Parses and appends a JSON-encoded [`HarnessPack`].
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidHarnessJson`] or [`SpoliaError::InvalidConfig`] when `json` is invalid.
    pub fn with_harness_pack_json(self, json: &str) -> Result<Self, SpoliaError> {
        Ok(self.with_harness_pack(HarnessPack::from_json_str(json)?))
    }

    /// Prepends a declarative [`HarnessPack`] ahead of built-in rules (preserving registration order among prepended packs).
    #[must_use]
    pub fn prepend_harness_pack(mut self, pack: HarnessPack) -> Self {
        self.harness_ops.push(HarnessRegistration::Prepend(pack));
        self
    }

    /// Parses and prepends a JSON-encoded [`HarnessPack`] ahead of built-in rules.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidHarnessJson`] or [`SpoliaError::InvalidConfig`] when `json` is invalid.
    pub fn prepend_harness_pack_json(self, json: &str) -> Result<Self, SpoliaError> {
        Ok(self.prepend_harness_pack(HarnessPack::from_json_str(json)?))
    }

    /// Disables a single built-in or previously registered harness rule, dynamic boundary, or prefix anchor by name.
    #[must_use]
    pub fn disable_harness_rule(mut self, rule_name: impl Into<String>) -> Self {
        self.harness_ops
            .push(HarnessRegistration::DisableRule(rule_name.into()));
        self
    }

    /// Disables the 18 built-in harness rules so only explicitly added packs execute.
    #[must_use]
    pub const fn without_builtin_harness(mut self) -> Self {
        self.include_builtin_harness = false;
        self
    }

    /// Registers a custom [`UsageDialect`] evaluated before the built-in multi-provider normalizer.
    #[must_use]
    pub fn with_usage_dialect(mut self, dialect: Arc<dyn UsageDialect>) -> Self {
        self.usage_registry.register(dialect);
        self
    }

    /// Registers a custom [`VisionPricingPolicy`] evaluated by priority alongside built-in policies.
    #[must_use]
    pub fn with_vision_policy(mut self, policy: Arc<dyn VisionPricingPolicy>) -> Self {
        self.vision_registry.register(policy);
        self
    }

    /// Replaces the built-in vision pricing registry with a caller-supplied [`VisionRegistry`].
    #[must_use]
    pub fn with_vision_registry(mut self, registry: VisionRegistry) -> Self {
        self.vision_registry = registry;
        self
    }

    /// Compiles all declarative harness packs and constructs the immutable [`Engine`].
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidHarnessRegex`], [`SpoliaError::InvalidConfig`], or
    /// [`SpoliaError::TokenizerAsset`] when pack compilation or embedded `o200k_base` setup fails.
    pub fn build(self) -> Result<Engine, SpoliaError> {
        let mut protocols = self
            .custom_protocols
            .unwrap_or_else(ProtocolRegistry::default_builtin);
        for proto in self.extra_protocols {
            protocols.register(proto);
        }

        let base_harness = if self.include_builtin_harness {
            builtin_harness_registry(self.opts.locale)
        } else {
            HarnessRegistry::empty()
        };
        let harness_registry =
            HarnessRegistry::apply_registrations(base_harness, self.harness_ops)?;

        let custom_executor = self.parallel_executor;
        let (base_tokenizer, uses_builtin_o200k): (Arc<dyn TokenCounter>, bool) =
            match self.tokenizer {
                Some(tok) => (tok, false),
                None => {
                    #[cfg(feature = "embedded-o200k")]
                    {
                        O200kTokenizer::ensure_global_ready()?;
                        let mut tok =
                            O200kTokenizer::global().with_max_threads(self.opts.bpe_max_threads);
                        if let Some(ref exec) = custom_executor {
                            tok = tok.with_parallel_executor(Arc::clone(exec));
                        }
                        (Arc::new(tok), true)
                    }
                    #[cfg(not(feature = "embedded-o200k"))]
                    {
                        (Arc::new(FallbackTokenizer), false)
                    }
                }
            };
        let tokenizer_cache_id = TokenizerCacheId::for_counter(base_tokenizer.as_ref());
        let tokenizer: Arc<dyn TokenCounter> = match self.token_cache {
            Some(ref cache) => Arc::new(CachedTokenizer::with_resolved_id(
                base_tokenizer,
                Arc::clone(cache),
                tokenizer_cache_id,
            )),
            None => base_tokenizer,
        };
        let parallel_executor: Arc<dyn ParallelExecutor> =
            custom_executor.unwrap_or_else(|| Arc::new(ScopedParallelExecutor));

        Ok(Engine {
            opts: self.opts,
            uses_builtin_o200k,
            parallel_executor,
            tokenizer,
            token_cache: self.token_cache,
            tokenizer_cache_id,
            protocols,
            harness_registry,
            usage_registry: self.usage_registry,
            vision_registry: self.vision_registry,
        })
    }
}
