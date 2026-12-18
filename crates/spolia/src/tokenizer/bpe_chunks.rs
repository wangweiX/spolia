//! Streaming ASCII/UTF-8 BPE chunking and single-scope dynamic work-stealing batch execution.
//!
//! Splits large texts along deterministic `BPE_ENCODE_CHUNK_CHARS` boundaries and executes
//! single-string or multi-string BPE batches in one work-stealing `std::thread::scope`.

use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::tokenizer::bpe::{BPE_ENCODE_CHUNK_CHARS, O200kCore};
use crate::tokenizer::bpe_table::{
    FULL_MEMO_MIN_TEXT_BYTES, MEMO_MIN_TEXT_BYTES, MemoStore, PieceMemoCache, SmallPieceMemoCache,
};
use crate::tokenizer::executor::ParallelExecutor;
use crate::types::count_utf8_chars_bytes;

const MIN_BYTES_PER_WORKER: usize = 256 * 1024;

pub(crate) fn ascii_chunks(text: &str) -> impl Iterator<Item = &str> {
    let bytes = text.as_bytes();
    let total_len = bytes.len();
    let half_chunk = BPE_ENCODE_CHUNK_CHARS / 2;
    let mut pos = 0usize;

    std::iter::from_fn(move || {
        if pos >= total_len {
            return None;
        }
        let limit = total_len.min(pos + BPE_ENCODE_CHUNK_CHARS);
        let mut cut = limit;
        if limit < total_len
            && let Some(rel_nl) = text[pos..limit].rfind('\n')
        {
            let nl = pos + rel_nl;
            if nl >= pos + half_chunk
                && nl + 1 < total_len
                && !matches!(bytes[nl + 1], b' ' | b'\t' | b'\r' | b'\n')
            {
                cut = nl + 1;
            }
        }
        let chunk = &text[pos..cut];
        pos = cut;
        Some(chunk)
    })
}

pub(crate) fn advance_n_utf8_chars_bytes(bytes: &[u8], target_chars: usize) -> Option<usize> {
    const BLOCK: usize = 4096;
    if target_chars == 0 {
        return Some(0);
    }
    if bytes.len() <= target_chars {
        return None;
    }
    let mut byte_pos = 0usize;
    let mut chars_seen = 0usize;
    while byte_pos + BLOCK <= bytes.len() {
        let block = &bytes[byte_pos..byte_pos + BLOCK];
        let block_chars = count_utf8_chars_bytes(block);
        if chars_seen + block_chars > target_chars {
            break;
        }
        chars_seen += block_chars;
        byte_pos += BLOCK;
    }
    for (rel, &b) in bytes[byte_pos..].iter().enumerate() {
        if (b & 0xC0) != 0x80 {
            if chars_seen == target_chars {
                return Some(byte_pos + rel);
            }
            chars_seen += 1;
        }
    }
    None
}

fn advance_n_utf8_chars(s: &str, target_chars: usize) -> Option<usize> {
    advance_n_utf8_chars_bytes(s.as_bytes(), target_chars)
}

/// Minimum unread bytes guaranteed to contain strictly more than `BPE_ENCODE_CHUNK_CHARS` UTF-8 scalars.
pub(crate) const STREAM_BPE_WINDOW_BYTES: usize = BPE_ENCODE_CHUNK_CHARS * 4 + 16;

/// Returns the relative byte cut offset of the next deterministic BPE chunk when `rest` exceeds
/// `BPE_ENCODE_CHUNK_CHARS` Unicode scalars, or `None` when `rest` fits in one chunk.
pub(crate) fn next_unicode_chunk_cut(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    let total_bytes = bytes.len();
    if total_bytes <= BPE_ENCODE_CHUNK_CHARS {
        return None;
    }
    let half_chunk = BPE_ENCODE_CHUNK_CHARS / 2;
    let half_rel = advance_n_utf8_chars(rest, half_chunk)?;
    let limit_rel = advance_n_utf8_chars(&rest[half_rel..], BPE_ENCODE_CHUNK_CHARS - half_chunk)?;
    let limit_byte = half_rel + limit_rel;
    let cut_byte = if let Some(rel_nl) = rest[half_rel..limit_byte].rfind('\n') {
        let nl_byte = half_rel + rel_nl;
        if nl_byte + 1 < total_bytes && !matches!(bytes[nl_byte + 1], b' ' | b'\t' | b'\r' | b'\n')
        {
            nl_byte + 1
        } else {
            limit_byte
        }
    } else {
        limit_byte
    };
    Some(cut_byte)
}

pub(crate) fn unicode_chunks(text: &str) -> impl Iterator<Item = &str> {
    let mut start_byte = 0usize;
    std::iter::from_fn(move || {
        if start_byte >= text.len() {
            return None;
        }
        let rest = &text[start_byte..];
        let Some(cut_rel) = next_unicode_chunk_cut(rest) else {
            start_byte = text.len();
            return Some(rest);
        };
        start_byte += cut_rel;
        Some(&rest[..cut_rel])
    })
}

pub(crate) fn collect_ascii_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::with_capacity(text.len().div_ceil(BPE_ENCODE_CHUNK_CHARS));
    chunks.extend(ascii_chunks(text));
    chunks
}

pub(crate) fn collect_unicode_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::with_capacity(text.len().div_ceil(BPE_ENCODE_CHUNK_CHARS));
    chunks.extend(unicode_chunks(text));
    chunks
}

pub(crate) fn count_chunked_ascii(text: &str, count_fn: impl FnMut(&str) -> u64) -> u64 {
    ascii_chunks(text).map(count_fn).sum()
}

pub(crate) fn count_chunked_unicode(text: &str, count_fn: impl FnMut(&str) -> u64) -> u64 {
    unicode_chunks(text).map(count_fn).sum()
}

/// Counts a pre-split slice of chunks using lock-free dynamic `AtomicUsize` work-stealing via `executor`.
pub(crate) fn count_chunks_parallel_dynamic(
    tok: &O200kCore,
    chunks: &[&str],
    max_workers: usize,
    executor: &dyn ParallelExecutor,
) -> u64 {
    if chunks.is_empty() {
        return 0;
    }
    let total_bytes: usize = chunks.iter().map(|c| c.len()).sum();
    let max_by_bytes = total_bytes.div_ceil(MIN_BYTES_PER_WORKER).max(1);
    let workers = max_workers.min(chunks.len()).min(max_by_bytes);
    if workers <= 1 || chunks.len() == 1 {
        let mut memo = PieceMemoCache::new();
        let mut total = 0u64;
        for &chunk in chunks {
            total += tok.count_piece_tokens_memo(chunk, &mut memo);
        }
        return total;
    }

    let next_idx = AtomicUsize::new(0);
    let total = AtomicU64::new(0);
    let run_worker = || {
        let mut memo = PieceMemoCache::new();
        let mut local_total = 0u64;
        loop {
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= chunks.len() {
                break;
            }
            local_total += tok.count_piece_tokens_memo(chunks[idx], &mut memo);
        }
        if local_total > 0 {
            total.fetch_add(local_total, Ordering::Relaxed);
        }
    };
    executor.execute(workers, &run_worker);
    total.into_inner()
}

fn push_text_jobs<'a>(text_idx: usize, text: &'a str, out: &mut Vec<(usize, &'a str)>) {
    if text.is_empty() {
        return;
    }
    if text.len() <= BPE_ENCODE_CHUNK_CHARS {
        out.push((text_idx, text));
    } else if text.is_ascii() {
        out.extend(ascii_chunks(text).map(|chunk| (text_idx, chunk)));
    } else {
        out.extend(unicode_chunks(text).map(|chunk| (text_idx, chunk)));
    }
}

fn consume_batch_jobs(
    tok: &O200kCore,
    jobs: &[(usize, &str)],
    job_cursor: &AtomicUsize,
    totals: &[AtomicU64],
) {
    let mut memo = PieceMemoCache::new();
    let mut cur_idx = usize::MAX;
    let mut cur_sum = 0u64;
    loop {
        let j = job_cursor.fetch_add(1, Ordering::Relaxed);
        if j >= jobs.len() {
            break;
        }
        let (ti, chunk) = jobs[j];
        let count = tok.count_piece_tokens_memo(chunk, &mut memo);
        if ti == cur_idx {
            cur_sum += count;
        } else {
            if cur_idx != usize::MAX && cur_sum > 0 {
                totals[cur_idx].fetch_add(cur_sum, Ordering::Relaxed);
            }
            cur_idx = ti;
            cur_sum = count;
        }
    }
    if cur_idx != usize::MAX && cur_sum > 0 {
        totals[cur_idx].fetch_add(cur_sum, Ordering::Relaxed);
    }
}

fn count_batch_sequential_with_memo<M: MemoStore>(
    tok: &O200kCore,
    texts: &[&str],
    memo: &mut M,
) -> Vec<u64> {
    let mut out = Vec::with_capacity(texts.len());
    for &s in texts {
        let count = if s.is_empty() {
            0
        } else if s.len() <= BPE_ENCODE_CHUNK_CHARS {
            tok.count_piece_tokens_memo(s, memo)
        } else if s.is_ascii() {
            count_chunked_ascii(s, |chunk| tok.count_piece_tokens_memo(chunk, memo))
        } else {
            count_chunked_unicode(s, |chunk| tok.count_piece_tokens_memo(chunk, memo))
        };
        out.push(count);
    }
    out
}

fn count_batch_sequential(tok: &O200kCore, texts: &[&str], total_bytes: usize) -> Vec<u64> {
    if total_bytes < MEMO_MIN_TEXT_BYTES {
        return texts
            .iter()
            .map(|&s| {
                if s.is_empty() {
                    0
                } else {
                    tok.count_piece_tokens(s)
                }
            })
            .collect();
    }
    if total_bytes < FULL_MEMO_MIN_TEXT_BYTES {
        let mut memo = SmallPieceMemoCache::new();
        return count_batch_sequential_with_memo(tok, texts, &mut memo);
    }
    let mut memo = PieceMemoCache::new();
    count_batch_sequential_with_memo(tok, texts, &mut memo)
}

/// Counts tokens for a batch of slices using at most one [`ParallelExecutor::execute_stages`] session.
pub(crate) fn count_batch_with_executor(
    tok: &O200kCore,
    texts: &[&str],
    max_threads: usize,
    parallel_min_bytes: usize,
    executor: &dyn ParallelExecutor,
) -> Vec<u64> {
    if texts.is_empty() {
        return Vec::new();
    }
    if texts.len() == 1 {
        return vec![tok.count_tokens_with_executor(texts[0], max_threads, executor)];
    }

    let cap = max_threads.max(1);
    let total_bytes: usize = texts.iter().map(|s| s.len()).sum();
    let max_by_bytes = total_bytes.div_ceil(MIN_BYTES_PER_WORKER).max(1);
    let effective_cap = cap.min(max_by_bytes);
    if effective_cap <= 1 || total_bytes < parallel_min_bytes {
        return count_batch_sequential(tok, texts, total_bytes);
    }

    let large_texts = texts
        .iter()
        .filter(|s| s.len() > BPE_ENCODE_CHUNK_CHARS)
        .count();
    let totals: Vec<AtomicU64> = (0..texts.len()).map(|_| AtomicU64::new(0)).collect();
    let job_cursor = AtomicUsize::new(0);

    if large_texts <= 1 {
        let mut jobs =
            Vec::with_capacity(total_bytes.div_ceil(BPE_ENCODE_CHUNK_CHARS) + texts.len());
        for (ti, &s) in texts.iter().enumerate() {
            push_text_jobs(ti, s, &mut jobs);
        }
        let workers = effective_cap.min(jobs.len());
        if workers <= 1 {
            consume_batch_jobs(tok, &jobs, &job_cursor, &totals);
        } else {
            let stage = || consume_batch_jobs(tok, &jobs, &job_cursor, &totals);
            executor.execute(workers, &stage);
        }
        return totals.into_iter().map(AtomicU64::into_inner).collect();
    }

    let text_cursor = AtomicUsize::new(0);
    let shared_jobs: RwLock<Vec<(usize, &str)>> = RwLock::new(Vec::with_capacity(
        total_bytes.div_ceil(BPE_ENCODE_CHUNK_CHARS) + texts.len(),
    ));

    let stage_split = || {
        let mut my_jobs: Vec<(usize, &str)> = Vec::new();
        loop {
            let ti = text_cursor.fetch_add(1, Ordering::Relaxed);
            if ti >= texts.len() {
                break;
            }
            push_text_jobs(ti, texts[ti], &mut my_jobs);
        }
        if !my_jobs.is_empty()
            && let Ok(mut guard) = shared_jobs.write()
        {
            guard.extend(my_jobs);
        }
    };
    let stage_consume = || {
        if let Ok(guard) = shared_jobs.read() {
            consume_batch_jobs(tok, guard.as_slice(), &job_cursor, &totals);
        }
    };

    executor.execute_stages(effective_cap, &[&stage_split, &stage_consume]);

    totals.into_iter().map(AtomicU64::into_inner).collect()
}
