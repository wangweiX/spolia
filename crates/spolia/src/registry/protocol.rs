//! Pluggable wire-protocol trait and priority-ordered [`ProtocolRegistry`].
//!
//! Decouples provider wire formats from the core analysis pipeline via priority-ordered `WireProtocol` adapters.

use std::sync::Arc;

use crate::locale::Locale;
use crate::registry::harness::HarnessRegistry;
use crate::registry::vision::VisionRegistry;
use crate::tokenizer::TokenCounter;
use crate::types::media_scope::MediaElideScope;
use crate::types::request_config::extract_common_request_config;
use crate::types::{
    AnalysisDetail, DeclaredToolGroup, ExtractedChunk, RequestConfig, ValidatedMediaSource,
};

/// Insertion-order-preserving JSON object map (`serde_json::Map` with `preserve_order`).
pub type JsonObject = crate::types::JsonObject;

/// Read-only context passed to [`WireProtocol::detect`].
#[derive(Debug, Clone, Copy)]
pub struct DetectContext<'a> {
    /// Parsed root JSON object of the inbound request body.
    pub payload: &'a JsonObject,
    /// Optional HTTP request endpoint path or URL.
    pub request_endpoint: Option<&'a str>,
    /// Optional caller-supplied capability label.
    pub capability: Option<&'a str>,
}

/// Outcome of resolving a [`DetectContext`] against a [`ProtocolRegistry`].
#[non_exhaustive]
pub enum ProtocolResolution<'a> {
    /// Highest-priority matching [`WireProtocol`] adapter.
    Matched(&'a dyn WireProtocol),
    /// Explicitly rejected as a non-dialog endpoint or model payload by an adapter.
    RejectedNonDialog {
        /// Optional custom rejection reason provided by the rejecting adapter.
        reason: Option<String>,
    },
    /// No registered [`WireProtocol`] adapter matched the payload.
    Unmatched,
}

impl<'a> ProtocolResolution<'a> {
    /// Returns the matched [`WireProtocol`] adapter when [`Self::Matched`].
    #[must_use]
    pub fn matched(self) -> Option<&'a dyn WireProtocol> {
        match self {
            Self::Matched(proto) => Some(proto),
            Self::RejectedNonDialog { .. } | Self::Unmatched => None,
        }
    }
}

impl std::fmt::Debug for ProtocolResolution<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Matched(proto) => f.debug_tuple("Matched").field(&proto.id()).finish(),
            Self::RejectedNonDialog { reason } => f
                .debug_struct("RejectedNonDialog")
                .field("reason", reason)
                .finish(),
            Self::Unmatched => f.write_str("Unmatched"),
        }
    }
}

/// Detection outcome returned by a [`WireProtocol`] adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolDetection {
    /// This protocol claims ownership of the payload.
    Matched,
    /// Payload is explicitly recognized as a non-dialog endpoint/model and rejected immediately.
    RejectNonDialog {
        /// Optional custom rejection explanation; falls back to localized non-dialog notice when `None`.
        reason: Option<String>,
    },
    /// This protocol does not recognize the payload; continue evaluating lower-priority protocols.
    NoMatch,
}

/// Read-only services passed to [`WireProtocol::extract`].
pub struct ExtractContext<'a> {
    /// Fallback model name from [`crate::types::AnalysisInput::model_name`].
    pub fallback_model_name: &'a str,
    /// Optional resolved upstream model name overriding gateway model aliases.
    pub upstream_model_name: Option<&'a str>,
    /// Active output locale for generated titles, subtitles, and placeholders.
    pub locale: Locale,
    /// Active text token counter.
    pub tokenizer: &'a dyn TokenCounter,
    /// Active compiled harness rule registry.
    pub harness_registry: &'a HarnessRegistry,
    /// Active vision pricing registry.
    pub vision_registry: &'a VisionRegistry,
    /// Active output detail level (`Full` or zero-content `SummaryOnly`).
    pub detail: AnalysisDetail,
    elide_scope: MediaElideScope<'a>,
}

impl<'a> ExtractContext<'a> {
    /// Constructs an [`ExtractContext`] with [`AnalysisDetail::Full`] and no internal DOM elision tag.
    #[must_use]
    pub const fn new(
        fallback_model_name: &'a str,
        upstream_model_name: Option<&'a str>,
        locale: Locale,
        tokenizer: &'a dyn TokenCounter,
        harness_registry: &'a HarnessRegistry,
        vision_registry: &'a VisionRegistry,
    ) -> Self {
        Self {
            fallback_model_name,
            upstream_model_name,
            locale,
            tokenizer,
            harness_registry,
            vision_registry,
            detail: AnalysisDetail::Full,
            elide_scope: MediaElideScope::NONE,
        }
    }

    /// Overrides the requested [`AnalysisDetail`] level.
    #[must_use]
    pub const fn with_detail(mut self, detail: AnalysisDetail) -> Self {
        self.detail = detail;
        self
    }

    pub(crate) const fn with_elide_scope(mut self, elide_scope: MediaElideScope<'a>) -> Self {
        self.elide_scope = elide_scope;
        self
    }

    pub(crate) const fn elide_scope(&self) -> MediaElideScope<'a> {
        self.elide_scope
    }
}

impl std::fmt::Debug for ExtractContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtractContext")
            .field("fallback_model_name", &self.fallback_model_name)
            .field("upstream_model_name", &self.upstream_model_name)
            .field("locale", &self.locale)
            .field("detail", &self.detail)
            .field("harness_rules", &self.harness_registry.rules().len())
            .field("vision_registry", &self.vision_registry)
            .finish_non_exhaustive()
    }
}

/// Result produced by [`WireProtocol::extract`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtractedProtocolPayload {
    /// Prompt-prefix-ordered semantic chunks before calibration and aggregation.
    pub chunks: Vec<ExtractedChunk>,
    /// Optional reference describing server-held history (e.g. `previous_response_id`).
    pub held_history_ref: Option<String>,
    /// Structured metadata for declared tool groups mapped to their emitted `chunks` index.
    pub declared_tools: Vec<DeclaredToolGroup>,
    /// Tool call identifiers registered in the prompt but never matched by a tool result.
    pub orphan_call_ids: Vec<String>,
    /// Explicit tool result call identifiers that matched no prior registered tool call.
    pub orphan_result_call_ids: Vec<String>,
    /// Observed tool names invoked in chronological order across tool calls.
    pub called_tool_names: Vec<String>,
}

/// Sealed internal fast-ingress capability descriptor for built-in [`WireProtocol`] adapters.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinFastIngress(pub(crate) Option<&'static str>);

impl BuiltinFastIngress {
    /// Default marker returned by all external [`WireProtocol`] implementations.
    pub const EXTERNAL: Self = Self(None);

    #[inline]
    pub(crate) const fn as_builtin_id(self) -> Option<&'static str> {
        self.0
    }
}

/// Wire-format adapter seam enabling zero-core-edit support for any LLM request protocol.
pub trait WireProtocol: Send + Sync {
    /// Stable protocol identifier (e.g. `"openai_chat_completions"`, `"openai_responses"`).
    fn id(&self) -> &'static str;

    /// Sealed internal hook distinguishing built-in zero-copy fast-ingress adapters from external protocols.
    #[doc(hidden)]
    fn __spolia_builtin_fast_ingress(&self) -> BuiltinFastIngress {
        BuiltinFastIngress::EXTERNAL
    }

    /// Dispatch priority; higher values are evaluated before lower values.
    fn priority(&self) -> i32 {
        0
    }

    /// Returns true if this protocol supports the normalized lowercase capability token.
    fn supports_capability(&self, normalized_capability: &str) -> bool;

    /// Classifies whether `ctx` matches this protocol or should be rejected as non-dialog.
    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection;

    /// Extracts normalized request-level configuration from `root` prior to payload consumption.
    ///
    /// Default implementation delegates to common OpenAI/Responses field normalization.
    fn extract_request_config(&self, root: &JsonObject) -> Option<RequestConfig> {
        Some(extract_common_request_config(root))
    }

    /// Extracts ordered semantic chunks and optional held-history metadata from `root`.
    fn extract(&self, root: &JsonObject, ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload;

    /// Extracts ordered semantic chunks by consuming an owned root JSON object, enabling
    /// zero-copy string moves on built-in adapters while defaulting to [`Self::extract`].
    fn extract_owned(
        &self,
        root: JsonObject,
        ctx: &ExtractContext<'_>,
    ) -> ExtractedProtocolPayload {
        self.extract(&root, ctx)
    }

    /// Visits inline binary media sources in the exact slot order (`0..N`) used by [`Self::extract`].
    ///
    /// Built-in and external protocol adapters should implement this single traversal seam; both
    /// [`Self::iter_inline_media`] and [`Self::find_inline_media_at_slot`] derive from it by default.
    fn visit_inline_media<'a>(
        &self,
        _root: &'a JsonObject,
        _include_preview: bool,
        _visitor: &mut dyn FnMut(ValidatedMediaSource<'a>) -> std::ops::ControlFlow<()>,
    ) -> std::ops::ControlFlow<()> {
        std::ops::ControlFlow::Continue(())
    }

    /// Enumerates inline binary media sources in the exact slot order (`0..N`) used by [`Self::extract`].
    fn iter_inline_media<'a>(&self, root: &'a JsonObject) -> Vec<ValidatedMediaSource<'a>> {
        let mut out = Vec::new();
        let _ = self.visit_inline_media(root, true, &mut |src| {
            if src.is_inline_binary() {
                out.push(src);
            }
            std::ops::ControlFlow::Continue(())
        });
        out
    }

    /// Locates the `target_slot`-th inline binary media source (`0`-indexed) without materializing later slots.
    ///
    /// Defaults to short-circuiting [`Self::visit_inline_media`] with preview generation disabled.
    fn find_inline_media_at_slot<'a>(
        &self,
        root: &'a JsonObject,
        target_slot: usize,
    ) -> Option<ValidatedMediaSource<'a>> {
        let mut current_slot = 0usize;
        let mut found = None;
        let _ = self.visit_inline_media(root, false, &mut |src| {
            if !src.is_inline_binary() {
                return std::ops::ControlFlow::Continue(());
            }
            if current_slot == target_slot {
                found = Some(src);
                std::ops::ControlFlow::Break(())
            } else {
                current_slot += 1;
                std::ops::ControlFlow::Continue(())
            }
        });
        found
    }
}

/// Priority-ordered registry of [`WireProtocol`] adapters.
#[derive(Clone, Default)]
pub struct ProtocolRegistry {
    protocols: Vec<Arc<dyn WireProtocol>>,
    builtin_only: bool,
}

impl std::fmt::Debug for ProtocolRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ids: Vec<&'static str> = self.protocols.iter().map(|p| p.id()).collect();
        f.debug_struct("ProtocolRegistry")
            .field("protocols", &ids)
            .finish()
    }
}

impl ProtocolRegistry {
    /// Creates an empty protocol registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            protocols: Vec::new(),
            builtin_only: false,
        }
    }

    pub(crate) fn mark_builtin_only(&mut self) {
        self.builtin_only = true;
    }

    pub(crate) const fn is_builtin_only(&self) -> bool {
        self.builtin_only
    }

    pub(crate) fn has_external_protocols(&self) -> bool {
        !self.builtin_only
            && self
                .protocols
                .iter()
                .any(|p| p.__spolia_builtin_fast_ingress().as_builtin_id().is_none())
    }

    pub(crate) fn entries(&self) -> &[Arc<dyn WireProtocol>] {
        &self.protocols
    }

    /// Registers a [`WireProtocol`] adapter, preserving descending priority order.
    pub fn register(&mut self, protocol: Arc<dyn WireProtocol>) -> &mut Self {
        self.builtin_only = false;
        self.protocols.push(protocol);
        self.protocols
            .sort_by_key(|p| std::cmp::Reverse(p.priority()));
        self
    }

    /// Consuming builder helper that registers a [`WireProtocol`] adapter.
    #[must_use]
    pub fn with_protocol(mut self, protocol: Arc<dyn WireProtocol>) -> Self {
        self.register(protocol);
        self
    }

    /// Returns true when `capability` is blank or supported by at least one registered protocol.
    #[must_use]
    pub fn supports_capability(&self, capability: Option<&str>) -> bool {
        let normalized = capability.unwrap_or("").trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return true;
        }
        self.protocols
            .iter()
            .any(|protocol| protocol.supports_capability(&normalized))
    }

    /// Resolves the highest-priority protocol matching `ctx`, distinguishing active non-dialog
    /// rejection from an unmatched payload.
    #[must_use]
    pub fn resolve(&self, ctx: &DetectContext<'_>) -> ProtocolResolution<'_> {
        for protocol in &self.protocols {
            match protocol.detect(ctx) {
                ProtocolDetection::Matched => {
                    return ProtocolResolution::Matched(protocol.as_ref());
                }
                ProtocolDetection::RejectNonDialog { reason } => {
                    return ProtocolResolution::RejectedNonDialog { reason };
                }
                ProtocolDetection::NoMatch => {}
            }
        }
        ProtocolResolution::Unmatched
    }

    /// Returns the registered protocol IDs in evaluation order.
    #[must_use]
    pub fn protocol_ids(&self) -> Vec<&'static str> {
        self.protocols.iter().map(|p| p.id()).collect()
    }
}
