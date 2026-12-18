//! Offline `o200k_base` BPE tokenizer with deterministic linear-time pre-tokenization.
//!
//! Supports both process-wide shared global handles (`O200kTokenizer::global()`, gated by the
//! default `embedded-o200k` feature) and owned rank tables with fluent thread-cap and executor
//! configuration (`with_max_threads`, `with_parallel_executor`).

use std::sync::Arc;

use regex::Regex;
use rustc_hash::FxHashMap;

use crate::error::SpoliaError;
use crate::tokenizer::TokenCounter;
use crate::tokenizer::bpe_chunks::{
    collect_ascii_chunks, collect_unicode_chunks, count_batch_with_executor, count_chunked_ascii,
    count_chunked_unicode, count_chunks_parallel_dynamic,
};
use crate::tokenizer::bpe_handles::global_o200k_handle;
#[cfg(feature = "embedded-o200k")]
use crate::tokenizer::bpe_handles::{
    ensure_global_o200k_core, global_o200k_core, load_embedded_o200k_core,
};
use crate::tokenizer::bpe_table::{
    BpeRankTable, FULL_MEMO_MIN_TEXT_BYTES, MEMO_MIN_TEXT_BYTES, MemoStore, PieceMemoCache,
    SmallPieceMemoCache,
};
use crate::tokenizer::executor::{ParallelExecutor, ScopedParallelExecutor};
use crate::tokenizer::fallback::estimate_text_tokens_fallback;
use crate::tokenizer::token_cache::{
    BUILTIN_FALLBACK_CACHE_ID, BuiltinTokenizerCacheId, TokenizerCacheId, compute_ranks_cache_id,
};

/// Expected lowercase hex SHA-256 of the uncompressed `o200k_base.tiktoken` vocabulary.
pub const O200K_BASE_EXPECTED_SHA256: &str =
    "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d";

/// Maximum Unicode scalar characters encoded per BPE chunk to bound peak buffer allocation.
pub const BPE_ENCODE_CHUNK_CHARS: usize = 131_072;

/// Default maximum worker threads spawned per large-text (`>= 384 KiB`) BPE tokenization pass.
pub const DEFAULT_BPE_MAX_THREADS: usize = 8;

const PARALLEL_BPE_MIN_BYTES: usize = 384 * 1024;

#[inline]
pub(crate) const fn sanitize_max_threads(max_threads: usize) -> usize {
    if max_threads == 0 { 1 } else { max_threads }
}

// First 4 branches of OpenAI's o200k_base regex, anchored at the slice start (`\A`).
// The final 3 whitespace branches (`\s*[\r\n]+|\s+(?!\S)|\s+`) are handled directly in
// `match_whitespace_token` in strictly linear O(N) time with zero backtracking.
const O200K_NON_WS_PAT: &str = concat!(
    r"\A(?:",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|",
    r"\p{N}{1,3}",
    r"|",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r")",
);

#[derive(Debug)]
pub(crate) struct O200kCore {
    pub(super) ranks: BpeRankTable,
    pub(super) non_ws_re: Regex,
    pub(super) vocab_cache_id: TokenizerCacheId,
}

impl O200kCore {
    pub(crate) fn from_table(
        ranks: BpeRankTable,
        vocab_cache_id: TokenizerCacheId,
    ) -> Result<Self, SpoliaError> {
        let non_ws_re = Regex::new(O200K_NON_WS_PAT).map_err(|err| {
            SpoliaError::TokenizerAsset(format!("failed to compile o200k_base regex: {err}"))
        })?;
        Ok(Self {
            ranks,
            non_ws_re,
            vocab_cache_id,
        })
    }

    pub(crate) fn from_ranks(raw_ranks: FxHashMap<Vec<u8>, u32>) -> Result<Self, SpoliaError> {
        let vocab_cache_id = compute_ranks_cache_id(&raw_ranks);
        Self::from_table(BpeRankTable::from_map(raw_ranks), vocab_cache_id)
    }

    pub(crate) fn count_tokens_with_executor(
        &self,
        text: &str,
        max_threads: usize,
        executor: &dyn ParallelExecutor,
    ) -> u64 {
        let cap = sanitize_max_threads(max_threads);
        if text.is_empty() {
            return 0;
        }
        if text.len() < MEMO_MIN_TEXT_BYTES {
            return self.count_piece_tokens(text);
        }
        if text.len() < FULL_MEMO_MIN_TEXT_BYTES {
            let mut memo = SmallPieceMemoCache::new();
            return self.count_piece_tokens_memo(text, &mut memo);
        }
        if text.len() <= BPE_ENCODE_CHUNK_CHARS {
            let mut memo = PieceMemoCache::new();
            return self.count_piece_tokens_memo(text, &mut memo);
        }
        if cap > 1 && text.len() >= PARALLEL_BPE_MIN_BYTES {
            let chunks = if text.is_ascii() {
                collect_ascii_chunks(text)
            } else {
                collect_unicode_chunks(text)
            };
            return count_chunks_parallel_dynamic(self, &chunks, cap, executor);
        }
        let mut memo = PieceMemoCache::new();
        if text.is_ascii() {
            return count_chunked_ascii(text, |chunk| {
                self.count_piece_tokens_memo(chunk, &mut memo)
            });
        }
        count_chunked_unicode(text, |chunk| self.count_piece_tokens_memo(chunk, &mut memo))
    }
}

#[derive(Debug, Clone)]
enum O200kVocab {
    #[cfg(feature = "embedded-o200k")]
    Global,
    Owned(Arc<O200kCore>),
}

/// Offline `o200k_base` BPE tokenizer supporting shared process-wide singleton handles
/// (`O200kTokenizer::global()`) and owned rank maps with fluent concurrency controls.
#[derive(Debug, Clone)]
pub struct O200kTokenizer {
    vocab: O200kVocab,
    max_threads: usize,
    executor: Option<Arc<dyn ParallelExecutor>>,
}

impl O200kTokenizer {
    /// Returns a zero-allocation handle backed by the process-wide `OnceLock`-cached `o200k_base` singleton.
    ///
    /// Chain [`.with_max_threads(...)`](Self::with_max_threads) and
    /// [`.with_parallel_executor(...)`](Self::with_parallel_executor) to configure per-handle concurrency.
    #[cfg(feature = "embedded-o200k")]
    #[must_use]
    pub const fn global() -> Self {
        Self {
            vocab: O200kVocab::Global,
            max_threads: DEFAULT_BPE_MAX_THREADS,
            executor: None,
        }
    }

    /// Initializes the process-wide `o200k_base` singleton once and reports whether loading succeeded.
    #[cfg(feature = "embedded-o200k")]
    #[must_use]
    pub fn warmup() -> bool {
        global_o200k_core().is_some()
    }

    #[cfg(feature = "embedded-o200k")]
    pub(crate) fn ensure_global_ready() -> Result<(), SpoliaError> {
        ensure_global_o200k_core().map(|_| ())
    }

    /// Loads and verifies the embedded `o200k_base` vocabulary into a fresh owned tokenizer instance.
    ///
    /// # Errors
    /// Returns [`SpoliaError::TokenizerAsset`] if verification or regex compilation fails.
    #[cfg(feature = "embedded-o200k")]
    pub fn from_embedded() -> Result<Self, SpoliaError> {
        let core = load_embedded_o200k_core()?;
        Ok(Self {
            vocab: O200kVocab::Owned(Arc::new(core)),
            max_threads: DEFAULT_BPE_MAX_THREADS,
            executor: None,
        })
    }

    /// Constructs an owned `o200k_base`-compatible tokenizer from a caller-supplied BPE rank map.
    ///
    /// # Errors
    /// Returns [`SpoliaError::TokenizerAsset`] if `raw_ranks` is empty or regex compilation fails.
    pub fn from_ranks(raw_ranks: FxHashMap<Vec<u8>, u32>) -> Result<Self, SpoliaError> {
        if raw_ranks.is_empty() {
            return Err(SpoliaError::TokenizerAsset(
                "vocabulary contained zero BPE rank entries".to_string(),
            ));
        }
        let core = O200kCore::from_ranks(raw_ranks)?;
        Ok(Self {
            vocab: O200kVocab::Owned(Arc::new(core)),
            max_threads: DEFAULT_BPE_MAX_THREADS,
            executor: None,
        })
    }

    /// Sets the maximum worker thread count used for large-text (`>= 384 KiB`) BPE chunking (`0` or `1` = single-threaded).
    #[must_use]
    pub const fn with_max_threads(mut self, max_threads: usize) -> Self {
        self.max_threads = sanitize_max_threads(max_threads);
        self
    }

    /// Replaces the scoped [`ParallelExecutor`] used for multi-core BPE passes.
    #[must_use]
    pub fn with_parallel_executor(mut self, executor: Arc<dyn ParallelExecutor>) -> Self {
        self.executor = Some(executor);
        self
    }

    /// Returns the configured maximum worker thread cap (`>= 1`).
    #[must_use]
    pub const fn max_threads(&self) -> usize {
        self.max_threads
    }

    /// Returns the configured [`ParallelExecutor`] used by this tokenizer.
    #[must_use]
    pub fn parallel_executor(&self) -> &dyn ParallelExecutor {
        match self.executor {
            Some(ref exec) => exec.as_ref(),
            None => &ScopedParallelExecutor,
        }
    }

    pub(crate) fn builtin_instance() -> Option<&'static Self> {
        global_o200k_handle()
    }

    #[inline]
    pub(crate) fn try_core(&self) -> Option<&O200kCore> {
        match &self.vocab {
            #[cfg(feature = "embedded-o200k")]
            O200kVocab::Global => global_o200k_core(),
            O200kVocab::Owned(core) => Some(core.as_ref()),
        }
    }

    /// Splits `text` into pre-tokenized `o200k_base` pieces in linear time.
    #[must_use]
    pub fn split_pieces<'a>(&self, text: &'a str) -> Vec<&'a str> {
        match self.try_core() {
            Some(core) => core.split_pieces(text),
            None if text.is_empty() => Vec::new(),
            None => vec![text],
        }
    }

    #[inline]
    pub(crate) fn count_piece_tokens_memo<M: MemoStore>(&self, piece: &str, memo: &mut M) -> u64 {
        match self.try_core() {
            Some(core) => core.count_piece_tokens_memo(piece, memo),
            None => estimate_text_tokens_fallback(piece),
        }
    }

    /// Counts `o200k_base` tokens for `text` using at most `max_threads` worker threads on `executor`.
    #[must_use]
    pub fn count_tokens_with_executor(
        &self,
        text: &str,
        max_threads: usize,
        executor: &dyn ParallelExecutor,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        match self.try_core() {
            Some(core) => core.count_tokens_with_executor(text, max_threads, executor),
            None => estimate_text_tokens_fallback(text),
        }
    }

    /// Counts `o200k_base` tokens for `text` using at most `max_threads` worker threads (`0` or `1` = single-threaded streaming).
    #[must_use]
    pub fn count_tokens_with_max_threads(&self, text: &str, max_threads: usize) -> u64 {
        self.count_tokens_with_executor(text, max_threads, self.parallel_executor())
    }

    /// Counts `o200k_base` tokens across a batch of slices on `executor` (`0` or `1` = single-threaded).
    #[must_use]
    pub fn count_tokens_batch_with_executor(
        &self,
        texts: &[&str],
        max_threads: usize,
        executor: &dyn ParallelExecutor,
    ) -> Vec<u64> {
        if texts.is_empty() {
            return Vec::new();
        }
        match self.try_core() {
            Some(core) => count_batch_with_executor(
                core,
                texts,
                sanitize_max_threads(max_threads),
                PARALLEL_BPE_MIN_BYTES,
                executor,
            ),
            None => texts
                .iter()
                .map(|s| estimate_text_tokens_fallback(s))
                .collect(),
        }
    }

    /// Counts `o200k_base` tokens across a batch of slices in a single dynamic work-stealing scope (`0` or `1` = single-threaded).
    #[must_use]
    pub fn count_tokens_batch_with_max_threads(
        &self,
        texts: &[&str],
        max_threads: usize,
    ) -> Vec<u64> {
        self.count_tokens_batch_with_executor(texts, max_threads, self.parallel_executor())
    }
}

impl TokenCounter for O200kTokenizer {
    fn name(&self) -> &'static str {
        if self.try_core().is_some() {
            "o200k_base"
        } else {
            "fallback_heuristic"
        }
    }

    fn __spolia_builtin_cache_id(&self) -> BuiltinTokenizerCacheId {
        match self.try_core() {
            Some(core) => BuiltinTokenizerCacheId(Some(core.vocab_cache_id.0)),
            None => BuiltinTokenizerCacheId(Some(BUILTIN_FALLBACK_CACHE_ID.0)),
        }
    }

    fn count_tokens(&self, text: &str) -> u64 {
        self.count_tokens_with_max_threads(text, self.max_threads)
    }

    fn count_tokens_batch(&self, texts: &[&str]) -> Vec<u64> {
        self.count_tokens_batch_with_max_threads(texts, self.max_threads)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "embedded-o200k")]
    mod embedded {
        use super::super::*;
        use crate::tokenizer::bpe_table::{
            STACK_BPE_MAX_BYTES, byte_pair_count_heap, byte_pair_count_stack,
        };

        #[test]
        fn embedded_o200k_tokenizer_matches_reference_samples() {
            let tok = O200kTokenizer::from_embedded().unwrap();
            assert_eq!(tok.count_tokens(""), 0);
            assert_eq!(tok.count_tokens("hello world"), 2);
            assert_eq!(
                tok.count_tokens("Hello, world! This is a deterministic BPE test."),
                12
            );
            assert_eq!(
                tok.count_tokens("hello   world\n\n  indented   \t  end   "),
                11
            );
            assert_eq!(tok.count_tokens("     "), 1);
            assert_eq!(
                tok.count_tokens("你好世界！🚀 Rust 上下文解剖引擎 — token 校准与缓存归因。"),
                24
            );
            assert_eq!(
                tok.count_tokens("Literal <|endoftext|> and <|endofprompt|> must not error."),
                20
            );
            assert_eq!(
                tok.count_tokens(
                    "pub fn calibrate(weights: &[u64], target: u64) -> Vec<u64> { vec![] }"
                ),
                25
            );
            let chunked =
                "fn process_chunk(index: usize, label: &str) -> usize { index + label.len() }\n"
                    .repeat(2000);
            assert_eq!(chunked.chars().count(), 154_000);
            assert_eq!(tok.count_tokens(&chunked), 42_000);
            assert_eq!(estimate_text_tokens_fallback(&chunked), 38_500);
        }

        #[test]
        fn stack_and_heap_bpe_agree_across_boundary_and_long_pieces() {
            let tok = O200kTokenizer::from_embedded().unwrap();
            let core = tok.try_core().unwrap();
            let samples = [
                "a".repeat(64),
                "ab".repeat(32),
                "supercalifragilisticexpialidocious_identifier_name_1234567890".to_string(),
                "你好世界🚀Rust上下文引擎".repeat(2),
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/=".to_string(),
            ];
            for s in &samples {
                let bytes = s.as_bytes();
                let capped = &bytes[..bytes.len().min(STACK_BPE_MAX_BYTES)];
                assert_eq!(
                    byte_pair_count_stack(capped, &core.ranks),
                    byte_pair_count_heap(capped, &core.ranks),
                    "stack vs heap BPE mismatch for {s}"
                );
            }

            // 32 KiB unbroken Base64-like piece exercises the O(M log M) heap path.
            let unbroken_32k = "QmFzZTY0UGF5bG9hZFRva2VuMTIzNDU2Nzg5MA".repeat(865);
            assert!(unbroken_32k.len() > 32 * 1024);
            let count = tok.count_tokens(&unbroken_32k);
            assert!(count > 1000 && count < unbroken_32k.len() as u64);
        }
    }
}
