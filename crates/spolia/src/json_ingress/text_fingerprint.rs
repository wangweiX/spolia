//! Streaming and parallel 1 MiB tree/flat SHA-256 content fingerprinting (`sha256_hex16`),
//! SWAR ASCII scalar counting, and construction-time `hash_override` fingerprint resolution.
//!
//! Ensures 100% bit-for-bit parity between `AnalysisDetail::Full` and `AnalysisDetail::SummaryOnly`
//! across single- and multi-threaded execution without retaining large decoded bodies on the heap.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};

use crate::tokenizer::ParallelExecutor;
use crate::tokenizer::token_cache::{
    HASH_TREE_BLOCK_BYTES, HASH_TREE_DOMAIN_TAG, content_sha256_bytes, digest_prefix_16,
};
use crate::tools::tool_error::{
    ERROR_HEAD_SCAN_BYTES, ERROR_TAIL_SCAN_BYTES, detect_error_in_byte_windows,
};
use crate::types::{TextFingerprint, swar_sum_non_ascii_bytes};

/// Encodes the first 8 digest bytes into 16 lowercase ASCII hex bytes.
#[inline]
pub(crate) fn digest_prefix_hex16(digest: &[u8]) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 16];
    for i in 0..8 {
        let b = digest[i];
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    out
}

/// Computes the 16-hex SHA-256 fingerprint of `bytes` (flat RFC 6234 for `<= 1 MiB`, 1 MiB tree above).
#[inline]
pub(crate) fn sha256_hex16_bytes(bytes: &[u8]) -> [u8; 16] {
    digest_prefix_hex16(&content_sha256_bytes(bytes))
}

/// Computes the 16-character lowercase SHA-256 hex prefix of `bytes` as an owned [`String`].
#[inline]
pub(crate) fn sha256_hex16_string(bytes: &[u8]) -> String {
    sha256_hex16_bytes(bytes)
        .into_iter()
        .map(char::from)
        .collect()
}

/// Deterministically folds one or more constituent chunk `content_hash`es into an item hash.
pub(crate) fn fold_chunk_hashes(hashes: &[&str]) -> String {
    match hashes {
        [] => sha256_hex16_string(b""),
        [single] => (*single).to_string(),
        many => {
            let mut hasher = Sha256::new();
            for (idx, h) in many.iter().enumerate() {
                if idx > 0 {
                    hasher.update(b":");
                }
                hasher.update(h.as_bytes());
            }
            digest_prefix_hex16(&hasher.finalize())
                .into_iter()
                .map(char::from)
                .collect()
        }
    }
}

/// Counts ASCII scalar bytes (`< 0x80`) via 32-byte SWAR with a zero-popcount pure-ASCII fast path.
#[inline]
pub(crate) fn count_ascii_bytes(bytes: &[u8]) -> usize {
    const HI80: u64 = 0x8080_8080_8080_8080;
    let non_ascii =
        swar_sum_non_ascii_bytes(bytes, |w| (w & HI80).count_ones() as usize, |b| b >= 0x80);
    bytes.len() - non_ascii
}

#[inline]
fn build_fp_from_windows(
    hash16: [u8; 16],
    ascii_chars: usize,
    head_bytes: &[u8],
    tail_bytes: &[u8],
    total_bytes: usize,
) -> TextFingerprint {
    TextFingerprint {
        hash16,
        ascii_chars,
        error_hint: detect_error_in_byte_windows(head_bytes, tail_bytes, total_bytes),
    }
}

/// Streaming single-pass fingerprinter producing bit-for-bit identical output to [`fingerprint_text_str`].
pub(crate) struct StreamingTextFingerprinter {
    leaf_hasher: Sha256,
    leaf_len: usize,
    root_hasher: Option<Sha256>,
    ascii_chars: usize,
    head: Vec<u8>,
    tail: Vec<u8>,
    total_bytes: usize,
}

impl StreamingTextFingerprinter {
    pub(crate) fn new() -> Self {
        Self {
            leaf_hasher: Sha256::new(),
            leaf_len: 0,
            root_hasher: None,
            ascii_chars: 0,
            head: Vec::with_capacity(ERROR_HEAD_SCAN_BYTES),
            tail: Vec::with_capacity(ERROR_TAIL_SCAN_BYTES * 2),
            total_bytes: 0,
        }
    }

    #[inline]
    pub(crate) fn update(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut rem = bytes;
        while !rem.is_empty() {
            if self.leaf_len == HASH_TREE_BLOCK_BYTES {
                let leaf_digest =
                    std::mem::replace(&mut self.leaf_hasher, Sha256::new()).finalize();
                let root = self.root_hasher.get_or_insert_with(|| {
                    let mut h = Sha256::new();
                    h.update(HASH_TREE_DOMAIN_TAG);
                    h
                });
                root.update(leaf_digest);
                self.leaf_len = 0;
            }
            let take = (HASH_TREE_BLOCK_BYTES - self.leaf_len).min(rem.len());
            self.leaf_hasher.update(&rem[..take]);
            self.leaf_len += take;
            rem = &rem[take..];
        }
        self.ascii_chars += count_ascii_bytes(bytes);
        self.total_bytes += bytes.len();
        if self.head.len() < ERROR_HEAD_SCAN_BYTES {
            let take = (ERROR_HEAD_SCAN_BYTES - self.head.len()).min(bytes.len());
            self.head.extend_from_slice(&bytes[..take]);
        }
        if bytes.len() >= ERROR_TAIL_SCAN_BYTES {
            self.tail.clear();
            self.tail
                .extend_from_slice(&bytes[bytes.len() - ERROR_TAIL_SCAN_BYTES..]);
        } else {
            self.tail.extend_from_slice(bytes);
            if self.tail.len() > ERROR_TAIL_SCAN_BYTES {
                let excess = self.tail.len() - ERROR_TAIL_SCAN_BYTES;
                self.tail.drain(..excess);
            }
        }
    }

    pub(crate) fn finish_with_digest(self) -> (TextFingerprint, [u8; 16]) {
        let digest: [u8; 32] = if let Some(mut root) = self.root_hasher {
            root.update(self.leaf_hasher.finalize());
            root.finalize().into()
        } else {
            self.leaf_hasher.finalize().into()
        };
        let fp = build_fp_from_windows(
            digest_prefix_hex16(&digest),
            self.ascii_chars,
            &self.head,
            &self.tail,
            self.total_bytes,
        );
        (fp, digest_prefix_16(&digest))
    }

    pub(crate) fn finish(self) -> TextFingerprint {
        self.finish_with_digest().0
    }
}

/// Completed per-leaf SHA-256 digest, ASCII count, and bounded head/tail error-probe slices.
pub(crate) struct LeafFpPart {
    pub(crate) digest: [u8; 32],
    pub(crate) ascii_chars: usize,
    pub(crate) head: Vec<u8>,
    pub(crate) tail: Vec<u8>,
}

/// Accumulates one `<= 1 MiB` decoded-byte tree leaf across arbitrary chunk slices in order.
pub(crate) struct LeafFpBuilder {
    hasher: Sha256,
    ascii_chars: usize,
    head_limit: usize,
    head: Vec<u8>,
    tail_global_start: usize,
    tail: Vec<u8>,
    cur_global_off: usize,
}

impl LeafFpBuilder {
    pub(crate) fn new(
        is_first: bool,
        leaf_start: usize,
        leaf_end: usize,
        total_bytes: usize,
    ) -> Self {
        let head_limit = if is_first {
            ERROR_HEAD_SCAN_BYTES.min(total_bytes)
        } else {
            0
        };
        let tail_cut = total_bytes.saturating_sub(ERROR_TAIL_SCAN_BYTES);
        let capture_tail = total_bytes > ERROR_HEAD_SCAN_BYTES && leaf_end > tail_cut;
        let tail_cap = if capture_tail {
            leaf_end - leaf_start.max(tail_cut)
        } else {
            0
        };
        Self {
            hasher: Sha256::new(),
            ascii_chars: 0,
            head_limit,
            head: Vec::with_capacity(head_limit),
            tail_global_start: if capture_tail { tail_cut } else { usize::MAX },
            tail: Vec::with_capacity(tail_cap),
            cur_global_off: leaf_start,
        }
    }

    #[inline]
    pub(crate) fn update(&mut self, sub: &[u8]) {
        if sub.is_empty() {
            return;
        }
        self.hasher.update(sub);
        self.ascii_chars += count_ascii_bytes(sub);
        if self.head.len() < self.head_limit {
            let take = (self.head_limit - self.head.len()).min(sub.len());
            self.head.extend_from_slice(&sub[..take]);
        }
        let seg_end = self.cur_global_off + sub.len();
        if seg_end > self.tail_global_start {
            let rel = self.tail_global_start.saturating_sub(self.cur_global_off);
            self.tail.extend_from_slice(&sub[rel..]);
        }
        self.cur_global_off = seg_end;
    }

    pub(crate) fn finish(self) -> LeafFpPart {
        LeafFpPart {
            digest: self.hasher.finalize().into(),
            ascii_chars: self.ascii_chars,
            head: self.head,
            tail: self.tail,
        }
    }
}

/// Folds ordered `1 MiB` [`LeafFpPart`] slots into `(TextFingerprint, digest16)` without consuming the slots.
pub(crate) fn finalize_tree_fingerprint_slots(
    total_bytes: usize,
    slots: &[OnceLock<LeafFpPart>],
) -> Option<(TextFingerprint, [u8; 16])> {
    if total_bytes == 0 || slots.is_empty() {
        return Some(StreamingTextFingerprinter::new().finish_with_digest());
    }
    let first = slots.first()?.get()?;
    let digest: [u8; 32] = if total_bytes <= HASH_TREE_BLOCK_BYTES && slots.len() == 1 {
        first.digest
    } else {
        let mut root = Sha256::new();
        root.update(HASH_TREE_DOMAIN_TAG);
        for slot in slots {
            root.update(slot.get()?.digest);
        }
        root.finalize().into()
    };
    let mut ascii_chars = 0usize;
    for slot in slots {
        ascii_chars += slot.get()?.ascii_chars;
    }
    let mut tail_buf = Vec::new();
    if total_bytes > ERROR_HEAD_SCAN_BYTES {
        for slot in &slots[slots.len().saturating_sub(2)..] {
            tail_buf.extend_from_slice(&slot.get()?.tail);
        }
    }
    let fp = build_fp_from_windows(
        digest_prefix_hex16(&digest),
        ascii_chars,
        &first.head,
        &tail_buf,
        total_bytes,
    );
    Some((fp, digest_prefix_16(&digest)))
}

/// Computes both [`TextFingerprint`] and the canonical 128-bit content digest in a single SHA-256 pass.
pub(crate) fn fingerprint_text_str_with_digest(text: &str) -> (TextFingerprint, [u8; 16]) {
    let bytes = text.as_bytes();
    let tail_slice = if bytes.len() > ERROR_HEAD_SCAN_BYTES {
        &bytes[bytes.len() - ERROR_TAIL_SCAN_BYTES..]
    } else {
        &[]
    };
    let digest = content_sha256_bytes(bytes);
    let fp = build_fp_from_windows(
        digest_prefix_hex16(&digest),
        count_ascii_bytes(bytes),
        &bytes[..bytes.len().min(ERROR_HEAD_SCAN_BYTES)],
        tail_slice,
        bytes.len(),
    );
    (fp, digest_prefix_16(&digest))
}

/// Computes a [`TextFingerprint`] directly from an in-memory UTF-8 string slice.
pub(crate) fn fingerprint_text_str(text: &str) -> TextFingerprint {
    fingerprint_text_str_with_digest(text).0
}

/// Computes a [`TextFingerprint`] from an in-memory UTF-8 slice, parallelizing `1 MiB` tree leaves
/// across `executor` when `text.len() > HASH_TREE_BLOCK_BYTES` and `max_threads > 1`.
pub(crate) fn fingerprint_text_parallel(
    text: &str,
    max_threads: usize,
    executor: &dyn ParallelExecutor,
) -> TextFingerprint {
    let bytes = text.as_bytes();
    if bytes.len() <= HASH_TREE_BLOCK_BYTES || max_threads <= 1 {
        return fingerprint_text_str(text);
    }
    let num_leaves = bytes.len().div_ceil(HASH_TREE_BLOCK_BYTES);
    let workers = max_threads.min(num_leaves);
    let slots: Vec<OnceLock<([u8; 32], usize)>> =
        (0..num_leaves).map(|_| OnceLock::new()).collect();
    let cursor = AtomicUsize::new(0);
    let hash_leaf = |idx: usize| -> ([u8; 32], usize) {
        let start = idx * HASH_TREE_BLOCK_BYTES;
        let end = (start + HASH_TREE_BLOCK_BYTES).min(bytes.len());
        let leaf = &bytes[start..end];
        (Sha256::digest(leaf).into(), count_ascii_bytes(leaf))
    };
    let stage = || loop {
        let idx = cursor.fetch_add(1, Ordering::Relaxed);
        if idx >= num_leaves {
            break;
        }
        let _ = slots[idx].set(hash_leaf(idx));
    };
    executor.execute(workers, &stage);

    let mut root = Sha256::new();
    root.update(HASH_TREE_DOMAIN_TAG);
    let mut ascii_chars = 0usize;
    for (idx, slot) in slots.iter().enumerate() {
        let (digest, ascii) = slot.get().copied().unwrap_or_else(|| hash_leaf(idx));
        root.update(digest);
        ascii_chars += ascii;
    }
    let tail_slice = if bytes.len() > ERROR_HEAD_SCAN_BYTES {
        &bytes[bytes.len() - ERROR_TAIL_SCAN_BYTES..]
    } else {
        &[]
    };
    build_fp_from_windows(
        digest_prefix_hex16(&root.finalize()),
        ascii_chars,
        &bytes[..bytes.len().min(ERROR_HEAD_SCAN_BYTES)],
        tail_slice,
        bytes.len(),
    )
}

/// Computes the locale-neutral [`TextFingerprint`] and normalized body char count for a chunk,
/// preferring explicit construction-time `hash_override` text and Stage-0 precomputed fingerprints.
pub(crate) fn compute_chunk_fingerprint(
    content: &str,
    hash_override: Option<&str>,
    precomputed: Option<TextFingerprint>,
) -> (TextFingerprint, Option<usize>) {
    if let Some(key) = hash_override {
        return (
            fingerprint_text_str(key),
            Some(crate::types::count_utf8_chars(key)),
        );
    }
    if let Some(fp) = precomputed {
        return (fp, None);
    }
    (fingerprint_text_str(content), None)
}

/// Computes a chunk [`TextFingerprint`] using [`fingerprint_text_parallel`] for uncached `> 1 MiB`
/// text bodies while delegating cached, small, or single-threaded cases to [`compute_chunk_fingerprint`].
pub(crate) fn compute_chunk_fingerprint_parallel(
    content: &str,
    hash_override: Option<&str>,
    precomputed: Option<TextFingerprint>,
    max_threads: usize,
    executor: &dyn ParallelExecutor,
) -> (TextFingerprint, Option<usize>) {
    if let Some(key) = hash_override {
        let fp = if max_threads > 1 && key.len() > HASH_TREE_BLOCK_BYTES {
            fingerprint_text_parallel(key, max_threads, executor)
        } else {
            fingerprint_text_str(key)
        };
        return (fp, Some(crate::types::count_utf8_chars(key)));
    }
    if precomputed.is_some() || max_threads <= 1 || content.len() <= HASH_TREE_BLOCK_BYTES {
        return compute_chunk_fingerprint(content, None, precomputed);
    }
    (
        fingerprint_text_parallel(content, max_threads, executor),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_and_tree_fingerprinters_match_across_1mib_and_tail_boundaries() {
        let mut small = "中文🚀".repeat(400);
        small.push_str(&"a".repeat(2500));
        small.push_str("\nExit code: 2\n");
        let direct_small = fingerprint_text_str(&small);
        assert!(direct_small.error_hint);
        for chunk_len in [1usize, 7, 64, 513, 2048] {
            let mut stream = StreamingTextFingerprinter::new();
            for chunk in small.as_bytes().chunks(chunk_len) {
                stream.update(chunk);
            }
            assert_eq!(stream.finish(), direct_small, "chunk_len={chunk_len}");
        }

        let tail_err = "中文🚀\nExit code: 2\n";
        for target_len in [
            HASH_TREE_BLOCK_BYTES - 1,
            HASH_TREE_BLOCK_BYTES,
            HASH_TREE_BLOCK_BYTES + 100,
            2_300_000,
        ] {
            let mut sample = "a".repeat(target_len - tail_err.len());
            sample.push_str(tail_err);
            let direct = fingerprint_text_str(&sample);
            assert!(direct.error_hint);
            if target_len <= HASH_TREE_BLOCK_BYTES {
                assert_eq!(
                    direct.hash16,
                    digest_prefix_hex16(&Sha256::digest(sample.as_bytes()))
                );
            }
            for step in [513usize, 65_537] {
                let mut stream = StreamingTextFingerprinter::new();
                for chunk in sample.as_bytes().chunks(step) {
                    stream.update(chunk);
                }
                assert_eq!(stream.finish(), direct, "len={target_len} step={step}");
            }
        }
    }

    #[test]
    fn hash_override_hash_folding_and_parse_hash16_work_cleanly() {
        let (ov_fp, ov_chars) = compute_chunk_fingerprint(
            "[图片 #1]\nExit code: 2",
            Some("[Image #1]\nExit code: 2"),
            None,
        );
        assert_eq!(ov_fp, fingerprint_text_str("[Image #1]\nExit code: 2"));
        assert!(ov_fp.error_hint);
        assert_eq!(ov_chars, Some("[Image #1]\nExit code: 2".chars().count()));
        let h1 = sha256_hex16_string(b"alpha");
        let h2 = sha256_hex16_string(b"beta");
        assert!(TextFingerprint::parse_hash16(&h1).is_some());
        assert!(TextFingerprint::parse_hash16("INVALID").is_none());
        assert_eq!(fold_chunk_hashes(&[&h1]), h1);
        assert_eq!(
            fold_chunk_hashes(&[&h1, &h2]),
            sha256_hex16_string(format!("{h1}:{h2}").as_bytes())
        );
    }

    #[test]
    fn parallel_tree_fingerprinter_matches_serial_across_1mib_boundaries() {
        let scoped = crate::tokenizer::ScopedParallelExecutor;
        let bounded = crate::tokenizer::BoundedParallelExecutor::new(2);
        let tail_err = "中文🚀\nExit code: 2\n";
        for target_len in [
            HASH_TREE_BLOCK_BYTES - 1,
            HASH_TREE_BLOCK_BYTES,
            HASH_TREE_BLOCK_BYTES + 17,
            2_400_000,
        ] {
            let mut sample = "a".repeat(target_len - tail_err.len());
            sample.push_str(tail_err);
            let serial = fingerprint_text_str(&sample);
            for threads in [1usize, 2, 4] {
                assert_eq!(
                    fingerprint_text_parallel(&sample, threads, &scoped),
                    serial,
                    "scoped len={target_len} threads={threads}"
                );
                assert_eq!(
                    fingerprint_text_parallel(&sample, threads, &bounded),
                    serial,
                    "bounded len={target_len} threads={threads}"
                );
            }
            let (par_fp, norm) =
                compute_chunk_fingerprint_parallel(&sample, None, None, 4, &scoped);
            assert_eq!(par_fp, serial);
            assert_eq!(norm, None);
        }
    }
}
