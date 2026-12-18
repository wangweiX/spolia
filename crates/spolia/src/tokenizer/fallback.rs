//! Zero-dependency UTF-8 heuristic token estimator.
//!
//! Used as a zero-dependency fallback counter (`ceil(utf8_bytes / 4)`) and in lightweight unit tests.

use crate::tokenizer::TokenCounter;
use crate::tokenizer::token_cache::{BUILTIN_FALLBACK_CACHE_ID, BuiltinTokenizerCacheId};

/// Estimates token count purely from UTF-8 byte length (`ceil(utf8_bytes / 4)`).
///
/// Returns `0` for an empty string and at least `1` for any non-empty string.
#[must_use]
pub const fn estimate_text_tokens_fallback(text: &str) -> u64 {
    if text.is_empty() {
        0
    } else {
        (text.len() as u64).saturating_add(3) / 4
    }
}

/// Zero-dependency [`TokenCounter`] adapter backed by [`estimate_text_tokens_fallback`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FallbackTokenizer;

impl TokenCounter for FallbackTokenizer {
    fn name(&self) -> &'static str {
        "fallback_heuristic"
    }

    fn __spolia_builtin_cache_id(&self) -> BuiltinTokenizerCacheId {
        BuiltinTokenizerCacheId(Some(BUILTIN_FALLBACK_CACHE_ID.0))
    }

    fn count_tokens(&self, text: &str) -> u64 {
        estimate_text_tokens_fallback(text)
    }
}
