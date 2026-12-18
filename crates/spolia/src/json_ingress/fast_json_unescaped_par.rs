//! Single-scope L2-fused `1 MiB` leaf-shard decoder for giant unescaped JSON string spans.
//!
//! Eliminates multi-scope thread spawns and redundant DRAM sweeps on unescaped `>= 384 KiB`
//! spans by fusing control-byte rejection, UTF-8 validation, `131,072`-scalar BPE tokenization,
//! `1 MiB` tree SHA-256 fingerprinting, and parallel `Full`-mode output copying into one
//! `ParallelExecutor::execute_stages` session.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::fast_json_swar::{
    FastJsonError, FastResult, L2_RAW_TILE_BYTES, has_ctrl_byte, is_pure_ascii_no_ctrl,
    snap_utf8_char_boundary,
};
use super::precomputed::{
    DecodedSpanPayload, InlineTokenCache, RawSpanSlice, SpanResolveEnv, SpanTargetKind,
    has_raw_data_uri_prefix,
};
use super::text_fingerprint::{LeafFpBuilder, LeafFpPart, finalize_tree_fingerprint_slots};
use crate::tokenizer::bpe::{BPE_ENCODE_CHUNK_CHARS, O200kTokenizer};
use crate::tokenizer::bpe_chunks::advance_n_utf8_chars_bytes;
use crate::tokenizer::bpe_table::PieceMemoCache;
use crate::tokenizer::token_cache::HASH_TREE_BLOCK_BYTES;
use crate::types::{TextFingerprint, count_utf8_chars_bytes};

const PARALLEL_UNESCAPED_MIN_BYTES: usize = 384 * 1024;
const _: () = assert!(HASH_TREE_BLOCK_BYTES.is_multiple_of(BPE_ENCODE_CHUNK_CHARS));

struct UnescapedMode {
    tracked: bool,
    compute_fp: bool,
    elide_candidate: bool,
    reject_lt: bool,
    retain_in_scope: bool,
}

struct UnescapedShared<'a> {
    raw: &'a [u8],
    tok: Option<&'a O200kTokenizer>,
    compute_fp: bool,
    defer_bpe_for_cache: bool,
    cache_opt: InlineTokenCache<'a>,
    reject_lt: bool,
    retain_in_scope: bool,
    num_leaves: usize,
    num_tiles: usize,
    leaf_cursor: AtomicUsize,
    saw_backslash: AtomicBool,
    had_ctrl_error: AtomicBool,
    had_utf8_error: AtomicBool,
    all_ascii: AtomicBool,
    saw_lt: AtomicBool,
    saw_non_ws: AtomicBool,
    ascii_chunk_cursor: AtomicUsize,
    ascii_bpe_tokens: AtomicU64,
    leaf_fps: Vec<OnceLock<LeafFpPart>>,
    resolved_fp: OnceLock<(TextFingerprint, [u8; 16])>,
    cached_bpe_tokens: OnceLock<u64>,
    tile_cursor: AtomicUsize,
    tile_chars: Vec<OnceLock<usize>>,
    plan_leader: AtomicBool,
    utf8_plan: OnceLock<Utf8ShardPlan>,
    utf8_chunk_cursor: AtomicUsize,
    utf8_bpe_tokens: AtomicU64,
}

struct Utf8ShardPlan {
    total_chars: usize,
    chunks: Vec<(usize, usize)>,
}

impl UnescapedShared<'_> {
    #[inline]
    fn aborted(&self) -> bool {
        self.saw_backslash.load(Ordering::Relaxed)
            || self.had_ctrl_error.load(Ordering::Relaxed)
            || self.had_utf8_error.load(Ordering::Relaxed)
    }

    #[inline]
    fn tile_bounds(&self, idx: usize) -> (usize, usize) {
        let start = if idx == 0 {
            0
        } else {
            snap_utf8_char_boundary(self.raw, idx * BPE_ENCODE_CHUNK_CHARS)
        };
        let end = if idx + 1 >= self.num_tiles {
            self.raw.len()
        } else {
            snap_utf8_char_boundary(self.raw, (idx + 1) * BPE_ENCODE_CHUNK_CHARS)
        };
        (start, end.max(start))
    }
}

fn run_unescaped_leaf_worker(shared: &UnescapedShared<'_>, leaf_dsts: &[Mutex<Option<&mut [u8]>>]) {
    let mut memo = PieceMemoCache::new();
    let mut local_ascii_tokens = 0u64;
    while !shared.aborted() {
        let leaf_idx = shared.leaf_cursor.fetch_add(1, Ordering::Relaxed);
        if leaf_idx >= shared.num_leaves {
            break;
        }
        let start = leaf_idx * HASH_TREE_BLOCK_BYTES;
        let end = (start + HASH_TREE_BLOCK_BYTES).min(shared.raw.len());
        let leaf = &shared.raw[start..end];
        if memchr::memchr(b'\\', leaf).is_some() {
            shared.saw_backslash.store(true, Ordering::Relaxed);
            break;
        }
        let leaf_ascii = is_pure_ascii_no_ctrl(leaf);
        if !leaf_ascii {
            shared.all_ascii.store(false, Ordering::Release);
            if has_ctrl_byte(leaf) {
                shared.had_ctrl_error.store(true, Ordering::Relaxed);
                break;
            }
        }
        if shared.reject_lt
            && !shared.saw_lt.load(Ordering::Relaxed)
            && memchr::memchr(b'<', leaf).is_some()
        {
            shared.saw_lt.store(true, Ordering::Relaxed);
        }
        if leaf_ascii
            && !shared.saw_non_ws.load(Ordering::Relaxed)
            && leaf.iter().any(|&b| b != b' ')
        {
            shared.saw_non_ws.store(true, Ordering::Relaxed);
        }
        if shared.compute_fp {
            let mut builder = LeafFpBuilder::new(leaf_idx == 0, start, end, shared.raw.len());
            builder.update(leaf);
            let _ = shared.leaf_fps[leaf_idx].set(builder.finish());
        }
        if shared.retain_in_scope && !leaf.is_empty() {
            if let Some(dst) = leaf_dsts
                .get(leaf_idx)
                .and_then(|m| m.lock().ok().and_then(|mut g| g.take()))
                && dst.len() >= leaf.len()
            {
                dst[..leaf.len()].copy_from_slice(leaf);
            } else {
                shared.had_utf8_error.store(true, Ordering::Relaxed);
                break;
            }
        }
        if !shared.defer_bpe_for_cache
            && leaf_ascii
            && shared.all_ascii.load(Ordering::Relaxed)
            && let Some(tok) = shared.tok
        {
            let Ok(leaf_str) = std::str::from_utf8(leaf) else {
                shared.had_utf8_error.store(true, Ordering::Relaxed);
                break;
            };
            let mut off = 0usize;
            while off < leaf_str.len() {
                let piece_end = (off + BPE_ENCODE_CHUNK_CHARS).min(leaf_str.len());
                local_ascii_tokens +=
                    tok.count_piece_tokens_memo(&leaf_str[off..piece_end], &mut memo);
                off = piece_end;
            }
        }
    }
    if local_ascii_tokens > 0 {
        shared
            .ascii_bpe_tokens
            .fetch_add(local_ascii_tokens, Ordering::Relaxed);
    }
}

fn run_utf8_tile_worker(shared: &UnescapedShared<'_>) {
    if shared.aborted() || shared.all_ascii.load(Ordering::Acquire) {
        return;
    }
    while !shared.aborted() {
        let tile_idx = shared.tile_cursor.fetch_add(1, Ordering::Relaxed);
        if tile_idx >= shared.num_tiles {
            break;
        }
        let (start, end) = shared.tile_bounds(tile_idx);
        let slice = &shared.raw[start..end];
        let Ok(tile_str) = std::str::from_utf8(slice) else {
            shared.had_utf8_error.store(true, Ordering::Relaxed);
            break;
        };
        if !shared.saw_non_ws.load(Ordering::Relaxed) && !tile_str.trim().is_empty() {
            shared.saw_non_ws.store(true, Ordering::Relaxed);
        }
        let chars = count_utf8_chars_bytes(slice);
        let _ = shared.tile_chars[tile_idx].set(chars);
    }
}

fn run_utf8_plan_leader(shared: &UnescapedShared<'_>) {
    if shared.aborted() || shared.plan_leader.swap(true, Ordering::Relaxed) {
        return;
    }
    if let Some((cache, tok_id)) = shared.cache_opt {
        let Some((fp, d16)) = finalize_tree_fingerprint_slots(shared.raw.len(), &shared.leaf_fps)
        else {
            shared.had_utf8_error.store(true, Ordering::Relaxed);
            return;
        };
        let _ = shared.resolved_fp.set((fp, d16));
        if let Some(hit) = cache.get_by_digest(tok_id, shared.raw.len(), d16) {
            let _ = shared.cached_bpe_tokens.set(hit);
        }
    }
    if shared.all_ascii.load(Ordering::Acquire) {
        return;
    }
    let mut tile_ends = Vec::with_capacity(shared.num_tiles);
    let mut char_ends = Vec::with_capacity(shared.num_tiles);
    let mut total_chars = 0usize;
    for idx in 0..shared.num_tiles {
        let Some(&c) = shared.tile_chars[idx].get() else {
            shared.had_utf8_error.store(true, Ordering::Relaxed);
            return;
        };
        total_chars += c;
        let (_, end) = shared.tile_bounds(idx);
        tile_ends.push(end);
        char_ends.push(total_chars);
    }
    let mut chunks = Vec::new();
    if shared.tok.is_some() && shared.cached_bpe_tokens.get().is_none() {
        chunks.reserve(total_chars.div_ceil(BPE_ENCODE_CHUNK_CHARS).max(1));
        let mut cur_char = 0usize;
        let mut cur_byte = 0usize;
        let mut tile_hint = 0usize;
        while total_chars - cur_char > BPE_ENCODE_CHUNK_CHARS {
            let target_char = cur_char + BPE_ENCODE_CHUNK_CHARS;
            let t = tile_hint + char_ends[tile_hint..].partition_point(|&ce| ce < target_char);
            let t_char_start = if t == 0 { 0 } else { char_ends[t - 1] };
            let t_byte_start = if t == 0 { 0 } else { tile_ends[t - 1] };
            let t_byte_end = tile_ends[t];
            let cut_byte = if target_char == char_ends[t] {
                t_byte_end
            } else {
                let need = target_char - t_char_start;
                let Some(rel) =
                    advance_n_utf8_chars_bytes(&shared.raw[t_byte_start..t_byte_end], need)
                else {
                    shared.had_utf8_error.store(true, Ordering::Relaxed);
                    return;
                };
                t_byte_start + rel
            };
            chunks.push((cur_byte, cut_byte));
            cur_byte = cut_byte;
            cur_char = target_char;
            tile_hint = t;
        }
        if cur_byte < shared.raw.len() {
            chunks.push((cur_byte, shared.raw.len()));
        }
    }
    let _ = shared.utf8_plan.set(Utf8ShardPlan {
        total_chars,
        chunks,
    });
}

fn run_utf8_bpe_worker(shared: &UnescapedShared<'_>) {
    if shared.aborted() || shared.cached_bpe_tokens.get().is_some() {
        return;
    }
    if shared.all_ascii.load(Ordering::Acquire) {
        if !shared.defer_bpe_for_cache {
            return;
        }
        let Some(tok) = shared.tok else {
            return;
        };
        let num_chunks = shared.raw.len().div_ceil(BPE_ENCODE_CHUNK_CHARS);
        let mut memo = PieceMemoCache::new();
        let mut local_tokens = 0u64;
        while !shared.aborted() {
            let idx = shared.ascii_chunk_cursor.fetch_add(1, Ordering::Relaxed);
            if idx >= num_chunks {
                break;
            }
            let start = idx * BPE_ENCODE_CHUNK_CHARS;
            let end = (start + BPE_ENCODE_CHUNK_CHARS).min(shared.raw.len());
            let Ok(piece) = std::str::from_utf8(&shared.raw[start..end]) else {
                shared.had_utf8_error.store(true, Ordering::Relaxed);
                break;
            };
            local_tokens += tok.count_piece_tokens_memo(piece, &mut memo);
        }
        if local_tokens > 0 {
            shared
                .ascii_bpe_tokens
                .fetch_add(local_tokens, Ordering::Relaxed);
        }
        return;
    }
    let (Some(tok), Some(plan)) = (shared.tok, shared.utf8_plan.get()) else {
        return;
    };
    if plan.chunks.is_empty() {
        return;
    }
    let mut memo = PieceMemoCache::new();
    let mut local_tokens = 0u64;
    while !shared.aborted() {
        let idx = shared.utf8_chunk_cursor.fetch_add(1, Ordering::Relaxed);
        if idx >= plan.chunks.len() {
            break;
        }
        let (s, e) = plan.chunks[idx];
        let Ok(piece) = std::str::from_utf8(&shared.raw[s..e]) else {
            shared.had_utf8_error.store(true, Ordering::Relaxed);
            break;
        };
        local_tokens += tok.count_piece_tokens_memo(piece, &mut memo);
    }
    if local_tokens > 0 {
        shared
            .utf8_bpe_tokens
            .fetch_add(local_tokens, Ordering::Relaxed);
    }
}

fn finalize_unescaped_output(
    raw: &[u8],
    mode: &UnescapedMode,
    tok: Option<&O200kTokenizer>,
    orig_cache: InlineTokenCache<'_>,
    shared: UnescapedShared<'_>,
    out_bytes: Vec<u8>,
) -> FastResult<Option<DecodedSpanPayload>> {
    if shared.saw_backslash.load(Ordering::Relaxed) {
        return Ok(None);
    }
    if shared.had_ctrl_error.load(Ordering::Relaxed) {
        return Err(FastJsonError::ControlChar);
    }
    if shared.had_utf8_error.load(Ordering::Relaxed) {
        return Err(FastJsonError::InvalidUtf8);
    }

    let resolved_fp = shared.resolved_fp.into_inner();
    let fp = if mode.compute_fp {
        if let Some((fp_val, _)) = resolved_fp {
            Some(fp_val)
        } else {
            Some(
                finalize_tree_fingerprint_slots(raw.len(), &shared.leaf_fps)
                    .ok_or(FastJsonError::Syntax)?
                    .0,
            )
        }
    } else {
        None
    };

    let (total_chars, computed_tokens) = if shared.all_ascii.load(Ordering::Acquire) {
        (raw.len(), tok.map(|_| shared.ascii_bpe_tokens.into_inner()))
    } else {
        let plan = shared.utf8_plan.into_inner().ok_or(FastJsonError::Syntax)?;
        (
            plan.total_chars,
            tok.map(|_| shared.utf8_bpe_tokens.into_inner()),
        )
    };
    let tokens = match (tok, shared.cached_bpe_tokens.into_inner()) {
        (Some(_), Some(hit)) => Some(hit),
        (Some(_), None) => {
            if let (Some((cache, tok_id)), Some((_, d16)), Some(val)) =
                (shared.cache_opt, resolved_fp, computed_tokens)
            {
                cache.insert_by_digest(tok_id, raw.len(), d16, val);
            } else if let Some((cache, _)) = orig_cache {
                cache.record_bypass(raw.len());
            }
            computed_tokens
        }
        (None, _) => None,
    };

    let can_elide = mode.elide_candidate
        && shared.saw_non_ws.load(Ordering::Relaxed)
        && (!mode.reject_lt || !shared.saw_lt.load(Ordering::Relaxed));
    if can_elide
        && let Some(tok_count) = tokens
        && let Some(fp_val) = fp
    {
        return Ok(Some(DecodedSpanPayload::ElidedSummary {
            tokens: tok_count,
            chars: total_chars,
            fp: fp_val,
        }));
    }

    let text = if mode.retain_in_scope {
        String::from_utf8(out_bytes).map_err(|_| FastJsonError::InvalidUtf8)?
    } else {
        std::str::from_utf8(raw)
            .map_err(|_| FastJsonError::InvalidUtf8)?
            .to_owned()
    };
    if !mode.tracked {
        return Ok(Some(DecodedSpanPayload::UntrackedText(text)));
    }
    Ok(Some(DecodedSpanPayload::TrackedText {
        text,
        tokens,
        chars: total_chars,
        fp,
    }))
}

/// Decodes or zero-alloc-elides a giant unescaped JSON string span in one fused `execute_stages`
/// session, returning `Ok(None)` when backslashes are present so the escaped pipeline runs instead.
pub(super) fn try_decode_unescaped_span_parallel(
    span: RawSpanSlice,
    env: SpanResolveEnv<'_>,
    target: SpanTargetKind,
) -> FastResult<Option<DecodedSpanPayload>> {
    let raw = &env.bytes[span.start..span.end];
    if env.max_threads <= 1 || raw.len() < PARALLEL_UNESCAPED_MIN_BYTES {
        return Ok(None);
    }
    if memchr::memchr(b'\\', &raw[..raw.len().min(L2_RAW_TILE_BYTES)]).is_some() {
        return Ok(None);
    }

    let tracked = target != SpanTargetKind::Untracked;
    let compute_fp = tracked && !span.in_media_key;
    let skip_bpe = !tracked || (span.in_media_key && has_raw_data_uri_prefix(raw));
    let tok = env.inline_bpe.filter(|_| !skip_bpe);
    let elide_candidate = (env.summary_only || env.stream_full_spans)
        && tok.is_some()
        && matches!(target, SpanTargetKind::VerbatimSummaryElidable { .. });
    let reject_lt = matches!(
        target,
        SpanTargetKind::VerbatimSummaryElidable {
            require_no_lt: true
        }
    );
    let mode = UnescapedMode {
        tracked,
        compute_fp,
        elide_candidate,
        reject_lt,
        retain_in_scope: !elide_candidate,
    };

    let num_leaves = raw.len().div_ceil(HASH_TREE_BLOCK_BYTES).max(1);
    let num_tiles = raw.len().div_ceil(BPE_ENCODE_CHUNK_CHARS).max(1);
    let workers = env.max_threads.min(num_leaves.max(num_tiles)).max(1);
    let orig_cache = env.inline_token_cache.filter(|_| tok.is_some());
    let cache_opt = orig_cache.filter(|(c, _)| c.is_eligible_len(raw.len()));
    let need_leaf_fp = mode.compute_fp || cache_opt.is_some();

    let shared = UnescapedShared {
        raw,
        tok,
        compute_fp: need_leaf_fp,
        defer_bpe_for_cache: cache_opt.is_some(),
        cache_opt,
        reject_lt: mode.reject_lt,
        retain_in_scope: mode.retain_in_scope,
        num_leaves,
        num_tiles,
        leaf_cursor: AtomicUsize::new(0),
        saw_backslash: AtomicBool::new(false),
        had_ctrl_error: AtomicBool::new(false),
        had_utf8_error: AtomicBool::new(false),
        all_ascii: AtomicBool::new(true),
        saw_lt: AtomicBool::new(false),
        saw_non_ws: AtomicBool::new(false),
        ascii_chunk_cursor: AtomicUsize::new(0),
        ascii_bpe_tokens: AtomicU64::new(0),
        leaf_fps: if need_leaf_fp {
            (0..num_leaves).map(|_| OnceLock::new()).collect()
        } else {
            Vec::new()
        },
        resolved_fp: OnceLock::new(),
        cached_bpe_tokens: OnceLock::new(),
        tile_cursor: AtomicUsize::new(0),
        tile_chars: (0..num_tiles).map(|_| OnceLock::new()).collect(),
        plan_leader: AtomicBool::new(false),
        utf8_plan: OnceLock::new(),
        utf8_chunk_cursor: AtomicUsize::new(0),
        utf8_bpe_tokens: AtomicU64::new(0),
    };

    let mut out_bytes = if mode.retain_in_scope {
        vec![0u8; raw.len()]
    } else {
        Vec::new()
    };
    {
        let leaf_dsts: Vec<Mutex<Option<&mut [u8]>>> = if mode.retain_in_scope {
            out_bytes
                .chunks_mut(HASH_TREE_BLOCK_BYTES)
                .map(|slice| Mutex::new(Some(slice)))
                .collect()
        } else {
            Vec::new()
        };
        let s1 = || run_unescaped_leaf_worker(&shared, &leaf_dsts);
        let s2 = || run_utf8_tile_worker(&shared);
        let s3 = || run_utf8_plan_leader(&shared);
        let s4 = || run_utf8_bpe_worker(&shared);
        env.executor.execute_stages(workers, &[&s1, &s2, &s3, &s4]);
    }

    finalize_unescaped_output(raw, &mode, tok, orig_cache, shared, out_bytes)
}
