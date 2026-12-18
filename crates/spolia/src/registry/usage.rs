//! Pluggable vendor usage normalization dialect trait and [`UsageRegistry`].
//!
//! Allows external callers to plug in provider-specific usage normalizers without modifying core code.

use std::sync::Arc;

use indexmap::IndexMap;

use crate::types::AnalysisInput;

/// Single-pass normalized usage metrics shared by full analysis and degraded summaries.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NormalizedUsage {
    /// Effective upstream prompt/input tokens when reported or mathematically inferred.
    pub upstream_prompt_tokens: Option<u64>,
    /// Reported or inferred completion/output tokens.
    pub completion_tokens: Option<u64>,
    /// Prompt cache read tokens.
    pub cache_read_tokens: u64,
    /// Prompt cache creation/write tokens.
    pub cache_write_tokens: u64,
    /// Output reasoning/thinking tokens, if reported.
    pub reasoning_tokens: Option<u64>,
    /// Reported per-modality input token breakdown (`image`, `audio`, `video`).
    pub multimodal_tokens: Option<IndexMap<String, u64>>,
    /// True when `upstream_prompt_tokens` was adjusted from `AnalysisInput::prompt_tokens`.
    pub prompt_adjusted: bool,
}

/// Pluggable vendor usage dialect seam evaluated by [`UsageRegistry`].
pub trait UsageDialect: Send + Sync {
    /// Stable dialect identifier.
    fn id(&self) -> &'static str;

    /// Dispatch priority; higher priorities run before lower ones.
    fn priority(&self) -> i32 {
        0
    }

    /// Attempts to normalize usage metrics from `input`; returns `None` to defer to the next dialect.
    fn try_normalize(&self, input: &AnalysisInput) -> Option<NormalizedUsage>;
}

/// Priority-ordered registry of [`UsageDialect`] adapters.
#[derive(Clone, Default)]
pub struct UsageRegistry {
    dialects: Vec<Arc<dyn UsageDialect>>,
}

impl std::fmt::Debug for UsageRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ids: Vec<&'static str> = self.dialects.iter().map(|d| d.id()).collect();
        f.debug_struct("UsageRegistry")
            .field("dialects", &ids)
            .finish()
    }
}

impl UsageRegistry {
    /// Creates an empty usage registry (built-in multi-provider normalizer still runs as fallback).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dialects: Vec::new(),
        }
    }

    /// Registers a custom [`UsageDialect`] in descending priority order.
    pub fn register(&mut self, dialect: Arc<dyn UsageDialect>) -> &mut Self {
        self.dialects.push(dialect);
        self.dialects
            .sort_by_key(|d| std::cmp::Reverse(d.priority()));
        self
    }

    /// Consuming builder helper that registers a [`UsageDialect`].
    #[must_use]
    pub fn with_dialect(mut self, dialect: Arc<dyn UsageDialect>) -> Self {
        self.register(dialect);
        self
    }

    /// Evaluates registered custom dialects in priority order before running `fallback`.
    #[must_use]
    pub fn normalize_with_fallback(
        &self,
        input: &AnalysisInput,
        fallback: impl FnOnce(&AnalysisInput) -> NormalizedUsage,
    ) -> NormalizedUsage {
        for dialect in &self.dialects {
            if let Some(normalized) = dialect.try_normalize(input) {
                return normalized;
            }
        }
        fallback(input)
    }
}
