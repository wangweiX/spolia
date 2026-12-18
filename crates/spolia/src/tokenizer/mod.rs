//! Offline tokenization interfaces, embedded `o200k_base` BPE counter, and UTF-8 heuristic fallback.
//!
//! Defines the thread-safe `TokenCounter` abstraction and offline BPE/heuristic implementations.

pub(crate) mod bpe;
pub(crate) mod bpe_chunks;
mod bpe_handles;
mod bpe_pretok;
pub(crate) mod bpe_table;
pub(crate) mod executor;
mod fallback;
pub(crate) mod token_batch;
pub(crate) mod token_cache;

pub use bpe::{
    BPE_ENCODE_CHUNK_CHARS, DEFAULT_BPE_MAX_THREADS, O200K_BASE_EXPECTED_SHA256, O200kTokenizer,
};
#[cfg(feature = "embedded-o200k")]
pub use bpe_handles::{
    MAX_BPE_VOCAB_DECOMPRESSED_BYTES, verify_and_parse_bpe_gz, verify_and_parse_bpe_gz_with_limit,
};
pub use executor::{BoundedParallelExecutor, ParallelExecutor, ScopedParallelExecutor};
pub use fallback::{FallbackTokenizer, estimate_text_tokens_fallback};
pub(crate) use token_batch::ChunkTokenBatch;
pub use token_cache::{
    BuiltinTokenizerCacheId, CachedTokenizer, DEFAULT_TOKEN_CACHE_CAPACITY,
    DEFAULT_TOKEN_CACHE_MIN_BYTES, TokenCache, TokenCacheStats,
};

/// Thread-safe text token counter seam consumed by `Engine` and protocol extractors.
pub trait TokenCounter: Send + Sync {
    /// Stable identifier describing this tokenizer (e.g. `"o200k_base"`, `"fallback_heuristic"`, `"custom"`).
    fn name(&self) -> &'static str {
        "custom"
    }

    /// Optional stable namespace enabling cross-instance [`TokenCache`] sharing for custom tokenizers.
    ///
    /// Built-in [`O200kTokenizer`] (keyed by its exact BPE rank-table SHA-256) and
    /// [`FallbackTokenizer`] use dedicated built-in cache identities automatically.
    /// Custom implementations return `None` by default, isolating cache entries per
    /// [`CachedTokenizer`] / [`crate::Engine`] instance so distinct or parameterized counters can
    /// never poison each other even when sharing [`Self::name`]. Override this method to return
    /// `Some("my-tokenizer-v1")` when independent instances share identical semantics.
    fn cache_namespace(&self) -> Option<&str> {
        None
    }

    /// Sealed internal hook providing vocabulary-addressed cache identities for built-in tokenizers.
    #[doc(hidden)]
    fn __spolia_builtin_cache_id(&self) -> BuiltinTokenizerCacheId {
        BuiltinTokenizerCacheId::EXTERNAL
    }

    /// Counts the number of tokens representing `text`.
    fn count_tokens(&self, text: &str) -> u64;

    /// Counts tokens for a batch of text slices, returning a 1:1 vector of token counts.
    ///
    /// Default implementation evaluates each slice sequentially via [`Self::count_tokens`].
    /// Built-in multi-threaded BPE implementations coalesce all sub-chunks across the batch
    /// into a single dynamic work-stealing thread scope to eliminate repeated thread spawns.
    fn count_tokens_batch(&self, texts: &[&str]) -> Vec<u64> {
        texts.iter().map(|s| self.count_tokens(s)).collect()
    }
}
