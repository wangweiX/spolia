//! Opt-in sharded cross-request content-fingerprint tokenization cache and [`TokenCounter`] decorator.
//!
//! Provides a strictly bounded, `#![forbid(unsafe_code)]`, 32-shard Second-Chance Clock cache keyed by
//! `(tokenizer_identity, byte_len, canonical_sha256_128)` across Stage-0 `json_ingress` and Stage-1 `TokenCounter`.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};

use crate::tokenizer::TokenCounter;

/// Default maximum entry capacity for [`TokenCache`] (`16,384` entries, `~1.2 MiB` bounded RAM).
pub const DEFAULT_TOKEN_CACHE_CAPACITY: usize = 16_384;

/// Default minimum UTF-8 byte length eligible for [`TokenCache`] lookup and insertion.
pub const DEFAULT_TOKEN_CACHE_MIN_BYTES: usize = 64;

/// Fixed decoded-byte leaf block size (`1 MiB`) for canonical tree SHA-256 content digests.
pub(crate) const HASH_TREE_BLOCK_BYTES: usize = 1024 * 1024;
pub(crate) const HASH_TREE_DOMAIN_TAG: &[u8] = b"spolia:sha256-tree:1m\0";

const SHARD_COUNT: usize = 32;
const DOMAIN_CUSTOM_RANKS: u8 = 0x03;
const DOMAIN_CUSTOM_NAMESPACE: u8 = 0x04;
const DOMAIN_CUSTOM_INSTANCE: u8 = 0x05;

static NEXT_CUSTOM_TOKENIZER_ID: AtomicU64 = AtomicU64::new(1);

/// Computes the canonical 32-byte SHA-256 digest of `bytes` (flat for `<= 1 MiB`, `1 MiB` tree above).
pub(crate) fn content_sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    if bytes.len() <= HASH_TREE_BLOCK_BYTES {
        return Sha256::digest(bytes).into();
    }
    let mut root = Sha256::new();
    root.update(HASH_TREE_DOMAIN_TAG);
    for leaf in bytes.chunks(HASH_TREE_BLOCK_BYTES) {
        root.update(Sha256::digest(leaf));
    }
    root.finalize().into()
}

/// Extracts the leading 128-bit (`16`-byte) prefix from a 32-byte SHA-256 digest.
pub(crate) fn digest_prefix_16(digest: &[u8; 32]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

pub(crate) fn content_sha256_prefix16(bytes: &[u8]) -> [u8; 16] {
    digest_prefix_16(&content_sha256_bytes(bytes))
}

/// Sealed internal cache-identity descriptor for built-in [`TokenCounter`] implementations.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinTokenizerCacheId(pub(crate) Option<[u8; 16]>);

impl BuiltinTokenizerCacheId {
    /// Default marker returned by external [`TokenCounter`] implementations.
    pub const EXTERNAL: Self = Self(None);
}

/// Domain-partitioned 128-bit tokenizer identity preventing cross-tokenizer cache poisoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TokenizerCacheId(pub(crate) [u8; 16]);

#[cfg(feature = "embedded-o200k")]
pub(crate) const EMBEDDED_O200K_CACHE_ID: TokenizerCacheId =
    TokenizerCacheId(*b"\x01\x44\x6a\x95\x38\xcb\x6c\x34\x8e\x35\x16\x12\x0d\x7c\x08\xb0");

pub(crate) const BUILTIN_FALLBACK_CACHE_ID: TokenizerCacheId =
    TokenizerCacheId(*b"\x02fallback:v1\0\0\0\0");

fn tagged_sha256_id(domain: u8, digest: &[u8; 32]) -> TokenizerCacheId {
    let mut id = [0u8; 16];
    id[0] = domain;
    id[1..16].copy_from_slice(&digest[..15]);
    TokenizerCacheId(id)
}

/// Computes a deterministic 128-bit identity over a caller-supplied BPE rank vocabulary.
pub(crate) fn compute_ranks_cache_id(raw_ranks: &FxHashMap<Vec<u8>, u32>) -> TokenizerCacheId {
    let mut entries: Vec<(&[u8], u32)> =
        raw_ranks.iter().map(|(k, &v)| (k.as_slice(), v)).collect();
    entries.sort_unstable();
    let mut hasher = Sha256::new();
    hasher.update(b"spolia:o200k-ranks:v1\0");
    for (tok, rank) in entries {
        hasher.update((tok.len() as u32).to_le_bytes());
        hasher.update(tok);
        hasher.update(rank.to_le_bytes());
    }
    tagged_sha256_id(DOMAIN_CUSTOM_RANKS, &hasher.finalize().into())
}

impl TokenizerCacheId {
    /// Resolves the canonical 128-bit cache identity for `counter`.
    pub(crate) fn for_counter(counter: &dyn TokenCounter) -> Self {
        if let Some(builtin) = counter.__spolia_builtin_cache_id().0 {
            return Self(builtin);
        }
        if let Some(ns) = counter.cache_namespace() {
            let name = counter.name();
            let mut hasher = Sha256::new();
            hasher.update(b"spolia:custom-ns:v1\0");
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update(ns.as_bytes());
            return tagged_sha256_id(DOMAIN_CUSTOM_NAMESPACE, &hasher.finalize().into());
        }
        let seq = NEXT_CUSTOM_TOKENIZER_ID.fetch_add(1, Ordering::Relaxed);
        let mut id = [0u8; 16];
        id[0] = DOMAIN_CUSTOM_INSTANCE;
        id[8..16].copy_from_slice(&seq.to_le_bytes());
        Self(id)
    }
}

/// Snapshot of [`TokenCache`] lookup, eviction, and occupancy telemetry counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct TokenCacheStats {
    /// Total cache hits served without executing tokenization.
    pub hits: u64,
    /// Total eligible lookups that missed the cache and required tokenization.
    pub misses: u64,
    /// Total non-empty texts bypassed because capacity is `0` or byte length `< min_text_bytes`.
    pub bypassed: u64,
    /// Total cached entries evicted by the Second-Chance Clock policy.
    pub evictions: u64,
    /// Current number of populated entries across all shards.
    pub entries: usize,
    /// Configured maximum entry capacity across all shards.
    pub capacity: usize,
}

impl TokenCacheStats {
    /// Returns the fraction of eligible lookups served from cache (`0.0..=1.0`, `0.0` when idle).
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TokenCacheKey {
    digest16: [u8; 16],
    tokenizer_id: [u8; 16],
    byte_len: u64,
}

impl TokenCacheKey {
    const fn new(id: TokenizerCacheId, len: usize, digest16: [u8; 16]) -> Self {
        Self {
            digest16,
            tokenizer_id: id.0,
            byte_len: len as u64,
        }
    }
}

struct ClockSlot {
    key: TokenCacheKey,
    tokens: u64,
    referenced: bool,
}

#[derive(Default)]
struct ShardInner {
    cap: usize,
    hand: usize,
    slots: Vec<ClockSlot>,
    index: FxHashMap<TokenCacheKey, usize>,
    evictions: u64,
}

impl ShardInner {
    fn get(&mut self, key: &TokenCacheKey) -> Option<u64> {
        let &idx = self.index.get(key)?;
        self.slots[idx].referenced = true;
        Some(self.slots[idx].tokens)
    }

    fn insert(&mut self, key: TokenCacheKey, tokens: u64) {
        if self.cap == 0 {
            return;
        }
        if let Some(&idx) = self.index.get(&key) {
            self.slots[idx].tokens = tokens;
            self.slots[idx].referenced = true;
            return;
        }
        let slot = ClockSlot {
            key,
            tokens,
            referenced: false,
        };
        let idx = if self.slots.len() < self.cap {
            self.slots.push(slot);
            self.slots.len() - 1
        } else {
            loop {
                let cur = self.hand;
                self.hand = (cur + 1) % self.cap;
                if self.slots[cur].referenced {
                    self.slots[cur].referenced = false;
                } else {
                    let evicted = self.slots[cur].key;
                    self.index.remove(&evicted);
                    self.slots[cur] = slot;
                    self.evictions = self.evictions.saturating_add(1);
                    break cur;
                }
            }
        };
        self.index.insert(key, idx);
    }
}

fn lock_shard(m: &Mutex<ShardInner>) -> MutexGuard<'_, ShardInner> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Thread-safe, bounded, lock-sharded cross-request content-fingerprint tokenization cache.
pub struct TokenCache {
    shards: Vec<Mutex<ShardInner>>,
    capacity: usize,
    min_text_bytes: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    bypassed: AtomicU64,
}

impl fmt::Debug for TokenCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenCache")
            .field("min_text_bytes", &self.min_text_bytes)
            .field("shards", &self.shards.len())
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for TokenCache {
    fn default() -> Self {
        Self::new(DEFAULT_TOKEN_CACHE_CAPACITY)
    }
}

impl TokenCache {
    /// Creates a bounded [`TokenCache`] holding at most `max_entries` entries (`0` disables caching).
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        let mk = |cap| {
            Mutex::new(ShardInner {
                cap,
                ..ShardInner::default()
            })
        };
        let shards = if max_entries == 0 {
            Vec::new()
        } else if max_entries < SHARD_COUNT {
            vec![mk(max_entries)]
        } else {
            let (base, rem) = (max_entries / SHARD_COUNT, max_entries % SHARD_COUNT);
            (0..SHARD_COUNT)
                .map(|i| mk(base + usize::from(i < rem)))
                .collect()
        };
        Self {
            shards,
            capacity: max_entries,
            min_text_bytes: DEFAULT_TOKEN_CACHE_MIN_BYTES,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bypassed: AtomicU64::new(0),
        }
    }

    /// Creates a shared `Arc<Self>` suitable for passing to multiple [`crate::EngineBuilder`]s.
    #[must_use]
    pub fn shared(max_entries: usize) -> Arc<Self> {
        Arc::new(Self::new(max_entries))
    }

    /// Sets the minimum UTF-8 byte length eligible for caching (`0` caches all non-empty strings).
    #[must_use]
    pub const fn with_min_text_bytes(mut self, min_text_bytes: usize) -> Self {
        self.min_text_bytes = min_text_bytes;
        self
    }

    /// Returns the configured maximum entry capacity across all shards.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the minimum UTF-8 byte length eligible for caching.
    #[must_use]
    pub const fn min_text_bytes(&self) -> usize {
        self.min_text_bytes
    }

    /// Returns the current number of cached entries across all shards.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| lock_shard(s).slots.len()).sum()
    }

    /// Returns true when the cache currently holds zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns a point-in-time telemetry snapshot across all shards.
    #[must_use]
    pub fn stats(&self) -> TokenCacheStats {
        let (mut entries, mut evictions) = (0usize, 0u64);
        for shard in &self.shards {
            let g = lock_shard(shard);
            entries = entries.saturating_add(g.slots.len());
            evictions = evictions.saturating_add(g.evictions);
        }
        TokenCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            bypassed: self.bypassed.load(Ordering::Relaxed),
            evictions,
            entries,
            capacity: self.capacity,
        }
    }

    /// Resets `hits`, `misses`, `bypassed`, and `evictions` counters while retaining cached entries.
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.bypassed.store(0, Ordering::Relaxed);
        for shard in &self.shards {
            lock_shard(shard).evictions = 0;
        }
    }

    /// Removes all cached entries across every shard and resets telemetry counters.
    pub fn clear(&self) {
        for shard in &self.shards {
            let mut g = lock_shard(shard);
            g.slots.clear();
            g.index.clear();
            g.hand = 0;
        }
        self.reset_stats();
    }

    /// Wraps `inner` in a [`CachedTokenizer`] backed by this shared cache.
    #[must_use]
    pub fn wrap(self: &Arc<Self>, inner: Arc<dyn TokenCounter>) -> CachedTokenizer {
        CachedTokenizer::new(inner, Arc::clone(self))
    }

    fn flush_counters(&self, hits: u64, misses: u64, bypassed: u64) {
        if hits > 0 {
            self.hits.fetch_add(hits, Ordering::Relaxed);
        }
        if misses > 0 {
            self.misses.fetch_add(misses, Ordering::Relaxed);
        }
        if bypassed > 0 {
            self.bypassed.fetch_add(bypassed, Ordering::Relaxed);
        }
    }

    pub(crate) const fn is_eligible_len(&self, byte_len: usize) -> bool {
        self.capacity > 0 && byte_len > 0 && byte_len >= self.min_text_bytes
    }

    pub(crate) fn record_bypass(&self, byte_len: usize) {
        if byte_len > 0 {
            self.bypassed.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn shard_for(&self, d16: [u8; 16]) -> Option<&Mutex<ShardInner>> {
        let len = self.shards.len();
        (len > 0).then(|| &self.shards[usize::from(d16[0]) & (len - 1)])
    }

    fn probe_key(&self, key: TokenCacheKey) -> Option<u64> {
        lock_shard(self.shard_for(key.digest16)?).get(&key)
    }

    fn insert_key(&self, key: TokenCacheKey, tokens: u64) {
        if let Some(shard) = self.shard_for(key.digest16) {
            lock_shard(shard).insert(key, tokens);
        }
    }

    /// Probes the cache for a precomputed canonical 128-bit digest, updating telemetry counters.
    pub(crate) fn get_by_digest(
        &self,
        id: TokenizerCacheId,
        len: usize,
        d16: [u8; 16],
    ) -> Option<u64> {
        if !self.is_eligible_len(len) {
            self.record_bypass(len);
            return None;
        }
        let hit = self.probe_key(TokenCacheKey::new(id, len, d16));
        self.flush_counters(u64::from(hit.is_some()), u64::from(hit.is_none()), 0);
        hit
    }

    /// Inserts a token count keyed by canonical 128-bit digest when `len` is cache-eligible.
    pub(crate) fn insert_by_digest(
        &self,
        id: TokenizerCacheId,
        len: usize,
        d16: [u8; 16],
        tok: u64,
    ) {
        if self.is_eligible_len(len) {
            self.insert_key(TokenCacheKey::new(id, len, d16), tok);
        }
    }

    fn count_single_with_id(
        &self,
        id: TokenizerCacheId,
        text: &str,
        compute: impl FnOnce(&str) -> u64,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        if !self.is_eligible_len(text.len()) {
            self.record_bypass(text.len());
            return compute(text);
        }
        let d16 = content_sha256_prefix16(text.as_bytes());
        if let Some(hit) = self.get_by_digest(id, text.len(), d16) {
            return hit;
        }
        let tokens = compute(text);
        self.insert_key(TokenCacheKey::new(id, text.len(), d16), tokens);
        tokens
    }

    fn count_batch_with_id<'a>(
        &self,
        id: TokenizerCacheId,
        texts: &[&'a str],
        compute_misses: impl FnOnce(&[&'a str]) -> Vec<u64>,
    ) -> Vec<u64> {
        if texts.is_empty() {
            return Vec::new();
        }
        if self.capacity == 0 {
            self.flush_counters(0, 0, texts.iter().filter(|s| !s.is_empty()).count() as u64);
            return compute_misses(texts);
        }

        let mut results = vec![0u64; texts.len()];
        let (mut miss_slices, mut pending, mut to_insert) = (Vec::new(), Vec::new(), Vec::new());
        let mut dedup: FxHashMap<(usize, [u8; 16]), usize> = FxHashMap::default();
        let (mut hits, mut misses, mut bypassed) = (0u64, 0u64, 0u64);

        for (text_idx, &s) in texts.iter().enumerate() {
            if s.is_empty() {
                continue;
            }
            if s.len() < self.min_text_bytes {
                bypassed += 1;
                pending.push((text_idx, miss_slices.len()));
                miss_slices.push(s);
                continue;
            }
            let d16 = content_sha256_prefix16(s.as_bytes());
            if let Some(hit) = self.probe_key(TokenCacheKey::new(id, s.len(), d16)) {
                results[text_idx] = hit;
                hits += 1;
            } else {
                misses += 1;
                let miss_idx = *dedup.entry((s.len(), d16)).or_insert_with(|| {
                    let idx = miss_slices.len();
                    miss_slices.push(s);
                    to_insert.push((idx, s.len(), d16));
                    idx
                });
                pending.push((text_idx, miss_idx));
            }
        }

        if !miss_slices.is_empty() {
            let miss_counts = compute_misses(&miss_slices);
            for &(miss_idx, len, d16) in &to_insert {
                if let Some(&tok) = miss_counts.get(miss_idx) {
                    self.insert_key(TokenCacheKey::new(id, len, d16), tok);
                }
            }
            for &(text_idx, miss_idx) in &pending {
                results[text_idx] = miss_counts.get(miss_idx).copied().unwrap_or(0);
            }
        }
        self.flush_counters(hits, misses, bypassed);
        results
    }
}

/// [`TokenCounter`] decorator accelerating single and batch counts through a shared [`TokenCache`].
#[derive(Clone)]
pub struct CachedTokenizer {
    inner: Arc<dyn TokenCounter>,
    cache: Arc<TokenCache>,
    tokenizer_id: TokenizerCacheId,
}

impl fmt::Debug for CachedTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachedTokenizer")
            .field("inner_name", &self.inner.name())
            .field("cache", &self.cache)
            .finish_non_exhaustive()
    }
}

impl CachedTokenizer {
    /// Wraps `inner` with `cache`, resolving its isolated 128-bit cache identity once.
    #[must_use]
    pub fn new(inner: Arc<dyn TokenCounter>, cache: Arc<TokenCache>) -> Self {
        let id = TokenizerCacheId::for_counter(inner.as_ref());
        Self::with_resolved_id(inner, cache, id)
    }

    pub(crate) const fn with_resolved_id(
        inner: Arc<dyn TokenCounter>,
        cache: Arc<TokenCache>,
        tokenizer_id: TokenizerCacheId,
    ) -> Self {
        Self {
            inner,
            cache,
            tokenizer_id,
        }
    }

    /// Returns the underlying shared [`TokenCache`].
    #[must_use]
    pub fn cache(&self) -> &TokenCache {
        self.cache.as_ref()
    }

    /// Returns the wrapped [`TokenCounter`].
    #[must_use]
    pub fn inner(&self) -> &dyn TokenCounter {
        self.inner.as_ref()
    }
}

impl TokenCounter for CachedTokenizer {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn cache_namespace(&self) -> Option<&str> {
        self.inner.cache_namespace()
    }

    fn __spolia_builtin_cache_id(&self) -> BuiltinTokenizerCacheId {
        BuiltinTokenizerCacheId(Some(self.tokenizer_id.0))
    }

    fn count_tokens(&self, text: &str) -> u64 {
        self.cache
            .count_single_with_id(self.tokenizer_id, text, |s| self.inner.count_tokens(s))
    }

    fn count_tokens_batch(&self, texts: &[&str]) -> Vec<u64> {
        self.cache
            .count_batch_with_id(self.tokenizer_id, texts, |misses| {
                self.inner.count_tokens_batch(misses)
            })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::tokenizer::FallbackTokenizer;

    struct MultiplierCounter {
        factor: u64,
        custom_name: &'static str,
        namespace: Option<&'static str>,
        calls: AtomicUsize,
        batch_items: AtomicUsize,
    }

    impl MultiplierCounter {
        fn new(factor: u64, custom_name: &'static str, namespace: Option<&'static str>) -> Self {
            Self {
                factor,
                custom_name,
                namespace,
                calls: AtomicUsize::new(0),
                batch_items: AtomicUsize::new(0),
            }
        }
    }

    impl TokenCounter for MultiplierCounter {
        fn name(&self) -> &'static str {
            self.custom_name
        }

        fn cache_namespace(&self) -> Option<&str> {
            self.namespace
        }

        fn count_tokens(&self, text: &str) -> u64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            (text.len() as u64) * self.factor
        }

        fn count_tokens_batch(&self, texts: &[&str]) -> Vec<u64> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.batch_items.fetch_add(texts.len(), Ordering::Relaxed);
            texts
                .iter()
                .map(|s| (s.len() as u64) * self.factor)
                .collect()
        }
    }

    #[test]
    fn sharded_clock_cache_enforces_exact_capacity_and_second_chance_retention() {
        let zero = TokenCache::new(0);
        assert_eq!((zero.capacity(), zero.is_empty()), (0, true));
        assert_eq!(
            zero.get_by_digest(BUILTIN_FALLBACK_CACHE_ID, 128, [1; 16]),
            None
        );
        assert_eq!(zero.stats().bypassed, 1);

        let small = TokenCache::new(4).with_min_text_bytes(1);
        let id = BUILTIN_FALLBACK_CACHE_ID;
        for i in 0..4u8 {
            small.insert_by_digest(id, 64, [i; 16], u64::from(i) + 10);
        }
        assert_eq!(small.get_by_digest(id, 64, [0; 16]), Some(10));
        small.insert_by_digest(id, 64, [99; 16], 999);
        assert_eq!((small.len(), small.stats().evictions), (4, 1));
        assert_eq!(small.get_by_digest(id, 64, [0; 16]), Some(10));
        assert_eq!(small.get_by_digest(id, 64, [1; 16]), None);

        let multi = TokenCache::new(64).with_min_text_bytes(1);
        for i in 0..200u16 {
            let mut d = [0u8; 16];
            d[0] = (i % 32) as u8;
            d[1..3].copy_from_slice(&i.to_le_bytes());
            multi.insert_by_digest(id, 128, d, u64::from(i));
        }
        assert_eq!(multi.stats().entries, 64);
        assert!(multi.stats().evictions >= 136);
        multi.clear();
        assert!(multi.is_empty());
    }

    #[test]
    fn cached_tokenizer_isolates_custom_instances_shares_namespaces_and_dedups_batch() {
        let cache = TokenCache::shared(256);
        let a = Arc::new(MultiplierCounter::new(1, "custom", None));
        let b = Arc::new(MultiplierCounter::new(10, "custom", None));
        let ca = cache.wrap(Arc::clone(&a) as Arc<dyn TokenCounter>);
        let cb = cache.wrap(Arc::clone(&b) as Arc<dyn TokenCounter>);
        let (pa, pb) = ("A".repeat(128), "B".repeat(128));
        assert_eq!(
            (
                ca.count_tokens(&pa),
                cb.count_tokens(&pa),
                ca.count_tokens(&pa)
            ),
            (128, 1280, 128)
        );
        assert_eq!(
            (
                a.calls.load(Ordering::Relaxed),
                b.calls.load(Ordering::Relaxed)
            ),
            (1, 1)
        );

        let ns1 = Arc::new(MultiplierCounter::new(
            2,
            "fallback_heuristic",
            Some("fallback_heuristic"),
        ));
        let ns2 = Arc::new(MultiplierCounter::new(
            2,
            "fallback_heuristic",
            Some("fallback_heuristic"),
        ));
        let c_ns1 = cache.wrap(Arc::clone(&ns1) as Arc<dyn TokenCounter>);
        let c_ns2 = cache.wrap(Arc::clone(&ns2) as Arc<dyn TokenCounter>);
        let c_fb = cache.wrap(Arc::new(FallbackTokenizer));
        assert_eq!(
            (
                c_ns1.count_tokens(&pa),
                c_ns2.count_tokens(&pa),
                c_fb.count_tokens(&pa)
            ),
            (256, 256, 32)
        );
        assert_eq!(ns2.calls.load(Ordering::Relaxed), 0);

        let dup = Arc::new(MultiplierCounter::new(3, "dup", None));
        let c_dup = cache.wrap(Arc::clone(&dup) as Arc<dyn TokenCounter>);
        assert_eq!(
            c_dup.count_tokens_batch(&["", "tiny", &pa, &pb, &pa]),
            vec![0, 12, 384, 384, 384]
        );
        assert_eq!(
            (
                dup.calls.load(Ordering::Relaxed),
                dup.batch_items.load(Ordering::Relaxed)
            ),
            (1, 3)
        );
        assert_eq!(
            c_dup.count_tokens_batch(&[pa.as_str(), pb.as_str()]),
            vec![384, 384]
        );
        assert_eq!(dup.calls.load(Ordering::Relaxed), 1);
        assert!(cache.stats().hit_rate() > 0.0);
    }

    #[test]
    fn content_sha256_matches_flat_below_1mib_and_tree_above_1mib() {
        assert_eq!(
            content_sha256_bytes(b""),
            <[u8; 32]>::from(Sha256::digest(b""))
        );
        let exact_1m = vec![b'x'; HASH_TREE_BLOCK_BYTES];
        assert_eq!(
            content_sha256_bytes(&exact_1m),
            <[u8; 32]>::from(Sha256::digest(&exact_1m))
        );
        let over_1m = vec![b'y'; HASH_TREE_BLOCK_BYTES + 17];
        let mut expected = Sha256::new();
        expected.update(HASH_TREE_DOMAIN_TAG);
        expected.update(Sha256::digest(&over_1m[..HASH_TREE_BLOCK_BYTES]));
        expected.update(Sha256::digest(&over_1m[HASH_TREE_BLOCK_BYTES..]));
        assert_eq!(
            content_sha256_bytes(&over_1m),
            <[u8; 32]>::from(expected.finalize())
        );
    }
}
