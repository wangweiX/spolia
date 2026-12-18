//! Parallel escaped raw-byte JSON chunk execution for `SummaryOnly` streaming BPE and `Full`
//! single-scope lock-free `1 MiB` leaf-band decoding + fused BPE + tree SHA-256 fingerprinting.
//!
//! Coordinates [`crate::json_ingress::fast_json_bpe_stitch`] tile scanning and stitching across worker
//! threads, writing directly into disjoint `1 MiB` output slices in `Full` mode and executing
//! lock-free per-leaf BPE and SHA-256 hashing in `O(1)` memory in `SummaryOnly` mode.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::fast_json_bpe_stitch::{
    StitchedPlan, TILE_MINI_BLOCKS, TileScanCtx, TileSummary, build_block_offsets, scan_tile,
    stitch_chunks_from_tiles,
};
use super::fast_json_decode::unescape_raw_chunk_into;
use super::fast_json_swar::{FastJsonError as E, FastResult, has_ctrl_byte};
use super::precomputed::InlineTokenCache;
use super::text_fingerprint::{
    LeafFpBuilder, LeafFpPart, StreamingTextFingerprinter, finalize_tree_fingerprint_slots,
};
use crate::tokenizer::bpe::{BPE_ENCODE_CHUNK_CHARS, O200kTokenizer};
use crate::tokenizer::bpe_table::PieceMemoCache;
use crate::tokenizer::executor::ParallelExecutor;
use crate::tokenizer::token_cache::HASH_TREE_BLOCK_BYTES;
use crate::types::TextFingerprint;

/// Minimum raw byte length for engaging the parallel escaped chunk indexer.
pub(crate) const PARALLEL_ESCAPED_MIN_BYTES: usize = 384 * 1024;

const DEFAULT_MINI_BLOCK_BYTES: usize = 8 * 1024;

fn run_tile_scan_worker(
    scan_ctx: &TileScanCtx<'_>,
    tiles: &[OnceLock<TileSummary>],
    num_blocks: usize,
    tile_cursor: &AtomicUsize,
    had_error: &AtomicBool,
    stop_on_lt: bool,
) {
    let num_tiles = tiles.len();
    let mut local_non_ws = false;
    while !had_error.load(Ordering::Relaxed)
        && (!stop_on_lt || !scan_ctx.saw_lt.load(Ordering::Relaxed))
    {
        let tile_idx = tile_cursor.fetch_add(1, Ordering::Relaxed);
        if tile_idx >= num_tiles {
            break;
        }
        let first = tile_idx * TILE_MINI_BLOCKS;
        let end = (first + TILE_MINI_BLOCKS).min(num_blocks);
        match scan_tile(scan_ctx, first, end, &mut local_non_ws) {
            Ok(Some(tile)) => drop(tiles[tile_idx].set(tile)),
            Ok(None) if stop_on_lt => break,
            Ok(None) | Err(_) => {
                had_error.store(true, Ordering::Relaxed);
                break;
            }
        }
    }
}

struct PreparedEscapedPlan {
    plan: StitchedPlan,
    dec_offsets: Vec<usize>,
    num_leaves: usize,
    leaf_cursor: AtomicUsize,
    leaf_fps: Vec<OnceLock<LeafFpPart>>,
}

impl PreparedEscapedPlan {
    fn new(plan: StitchedPlan, compute_fp: bool) -> FastResult<Self> {
        let mut dec_offsets = Vec::with_capacity(plan.chunks.len() + 1);
        let mut cur_dec = 0usize;
        dec_offsets.push(0);
        for chunk in &plan.chunks {
            cur_dec = cur_dec.checked_add(chunk.decoded_len).ok_or(E::Syntax)?;
            dec_offsets.push(cur_dec);
        }
        if cur_dec != plan.total_decoded_bytes {
            return Err(E::Syntax);
        }
        let num_leaves = plan
            .total_decoded_bytes
            .div_ceil(HASH_TREE_BLOCK_BYTES)
            .max(1);
        let leaf_fps = (0..if compute_fp { num_leaves } else { 0 })
            .map(|_| OnceLock::new())
            .collect();
        Ok(Self {
            plan,
            dec_offsets,
            num_leaves,
            leaf_cursor: AtomicUsize::new(0),
            leaf_fps,
        })
    }
}

struct LeafExecCtx<'a> {
    raw: &'a [u8],
    prep: &'a PreparedEscapedPlan,
    tok: Option<&'a O200kTokenizer>,
    compute_fp: bool,
}

fn decode_chunk_slice<'a>(
    raw_slice: &'a [u8],
    decoded_len: usize,
    worker_buf: &'a mut String,
) -> FastResult<&'a str> {
    if decoded_len == raw_slice.len() {
        if has_ctrl_byte(raw_slice) {
            return Err(E::ControlChar);
        }
        return std::str::from_utf8(raw_slice).map_err(|_| E::InvalidUtf8);
    }
    unescape_raw_chunk_into(raw_slice, worker_buf)?;
    (worker_buf.len() == decoded_len)
        .then_some(worker_buf.as_str())
        .ok_or(E::Syntax)
}

fn process_escaped_leaf(
    ctx: &LeafExecCtx<'_>,
    leaf_idx: usize,
    mut dst_slice: Option<&mut [u8]>,
    worker_buf: &mut String,
    memo: &mut PieceMemoCache,
) -> FastResult<u64> {
    let total_dec = ctx.prep.plan.total_decoded_bytes;
    let leaf_start = (leaf_idx * HASH_TREE_BLOCK_BYTES).min(total_dec);
    let leaf_end = ((leaf_idx + 1) * HASH_TREE_BLOCK_BYTES).min(total_dec);
    let leaf_len = leaf_end - leaf_start;
    let mut fp_builder = ctx
        .compute_fp
        .then(|| LeafFpBuilder::new(leaf_idx == 0, leaf_start, leaf_end, total_dec));
    let mut local_tokens = 0u64;
    let mut written = 0usize;

    let num_chunks = ctx.prep.plan.chunks.len();
    let (c_first, c_end) = if leaf_len == 0 || num_chunks == 0 {
        (0, 0)
    } else {
        let first = ctx.prep.dec_offsets[1..].partition_point(|&end| end <= leaf_start);
        let end = ctx.prep.dec_offsets[..num_chunks].partition_point(|&start| start < leaf_end);
        (first, end)
    };

    for c_idx in c_first..c_end {
        let chunk = ctx.prep.plan.chunks[c_idx];
        let c_start = ctx.prep.dec_offsets[c_idx];
        let piece = decode_chunk_slice(
            &ctx.raw[chunk.raw_start..chunk.raw_end],
            chunk.decoded_len,
            worker_buf,
        )?;
        if c_start >= leaf_start
            && let Some(t) = ctx.tok
        {
            local_tokens += t.count_piece_tokens_memo(piece, memo);
        }
        let rel_lo = leaf_start.saturating_sub(c_start);
        let rel_hi = (leaf_end - c_start).min(piece.len());
        let sub = &piece.as_bytes()[rel_lo..rel_hi];
        if let Some(ref mut dst) = dst_slice {
            let dst_off = (c_start + rel_lo) - leaf_start;
            dst.get_mut(dst_off..dst_off + sub.len())
                .ok_or(E::Syntax)?
                .copy_from_slice(sub);
        }
        if let Some(ref mut fp_b) = fp_builder {
            fp_b.update(sub);
        }
        written += sub.len();
    }
    if written != leaf_len {
        return Err(E::Syntax);
    }
    if let Some(fp_b) = fp_builder {
        let _ = ctx.prep.leaf_fps[leaf_idx].set(fp_b.finish());
    }
    Ok(local_tokens)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EscapedPipelineMode {
    MaterializeFull { compute_fp: bool },
    ElideVerbatim { reject_lt: bool },
}

impl EscapedPipelineMode {
    const fn retains_output(self) -> bool {
        matches!(self, Self::MaterializeFull { .. })
    }
    const fn computes_fp(self) -> bool {
        matches!(
            self,
            Self::MaterializeFull { compute_fp: true } | Self::ElideVerbatim { .. }
        )
    }
    const fn rejects_lt(self) -> bool {
        matches!(self, Self::ElideVerbatim { reject_lt: true })
    }
    const fn requires_non_ws(self) -> bool {
        matches!(self, Self::ElideVerbatim { .. })
    }
}

struct StagedPipelineOutput {
    decoded: String,
    tokens: Option<u64>,
    total_chars: usize,
    fingerprint: Option<TextFingerprint>,
}

fn run_stitch_stage(
    raw: &[u8],
    block_offsets: &[usize],
    tiles: &[OnceLock<TileSummary>],
    mode: EscapedPipelineMode,
    compute_fp: bool,
    flags: (&AtomicBool, &AtomicBool, &AtomicBool),
    stitched_plan: &OnceLock<Option<PreparedEscapedPlan>>,
) {
    let (had_error, saw_lt, saw_non_ws) = flags;
    if (mode.rejects_lt() && saw_lt.load(Ordering::Relaxed))
        || (mode.requires_non_ws() && !saw_non_ws.load(Ordering::Relaxed))
    {
        drop(stitched_plan.set(None));
        return;
    }
    let res = stitch_chunks_from_tiles(raw, block_offsets, tiles).and_then(|opt| {
        opt.map(|plan| {
            if mode.retains_output() && plan.total_decoded_bytes > raw.len() {
                return Err(E::Syntax);
            }
            PreparedEscapedPlan::new(plan, compute_fp)
        })
        .transpose()
    });
    match res {
        Ok(prep) => drop(stitched_plan.set(prep)),
        Err(_) => had_error.store(true, Ordering::Relaxed),
    }
}

fn run_escaped_miss_bpe_worker(
    raw: &[u8],
    prep: &PreparedEscapedPlan,
    tok: &O200kTokenizer,
    bpe_cursor: &AtomicUsize,
    had_error: &AtomicBool,
    total_tokens: &AtomicU64,
) {
    let (mut worker_buf, mut memo, mut local_tokens) = (
        String::with_capacity(BPE_ENCODE_CHUNK_CHARS + 4096),
        PieceMemoCache::new(),
        0u64,
    );
    while !had_error.load(Ordering::Relaxed) {
        let c_idx = bpe_cursor.fetch_add(1, Ordering::Relaxed);
        let Some(&chunk) = prep.plan.chunks.get(c_idx) else {
            break;
        };
        let Ok(piece) = decode_chunk_slice(
            &raw[chunk.raw_start..chunk.raw_end],
            chunk.decoded_len,
            &mut worker_buf,
        ) else {
            had_error.store(true, Ordering::Relaxed);
            break;
        };
        local_tokens += tok.count_piece_tokens_memo(piece, &mut memo);
    }
    if local_tokens > 0 {
        total_tokens.fetch_add(local_tokens, Ordering::Relaxed);
    }
}

fn run_escaped_leaf_worker(
    ctx: &LeafExecCtx<'_>,
    retain_output: bool,
    leaf_dsts: &[Mutex<Option<&mut [u8]>>],
    had_error: &AtomicBool,
    total_tokens: &AtomicU64,
) {
    let prep = ctx.prep;
    let mut worker_buf = String::with_capacity(BPE_ENCODE_CHUNK_CHARS + 4096);
    let mut memo = PieceMemoCache::new();
    let mut local_tokens = 0u64;
    while !had_error.load(Ordering::Relaxed) {
        let leaf_idx = prep.leaf_cursor.fetch_add(1, Ordering::Relaxed);
        if leaf_idx >= prep.num_leaves {
            break;
        }
        let total_dec = prep.plan.total_decoded_bytes;
        let leaf_len = ((leaf_idx + 1) * HASH_TREE_BLOCK_BYTES).min(total_dec)
            - (leaf_idx * HASH_TREE_BLOCK_BYTES).min(total_dec);
        let dst_slice = if retain_output && leaf_len > 0 {
            let Some(slice) = leaf_dsts
                .get(leaf_idx)
                .and_then(|m| m.lock().ok().and_then(|mut g| g.take()))
                .filter(|s| s.len() >= leaf_len)
            else {
                had_error.store(true, Ordering::Relaxed);
                break;
            };
            Some(&mut slice[..leaf_len])
        } else {
            None
        };
        let Ok(toks) = process_escaped_leaf(ctx, leaf_idx, dst_slice, &mut worker_buf, &mut memo)
        else {
            had_error.store(true, Ordering::Relaxed);
            break;
        };
        local_tokens += toks;
    }
    if local_tokens > 0 {
        total_tokens.fetch_add(local_tokens, Ordering::Relaxed);
    }
}

struct EscapedRunCfg<'a> {
    tok: Option<&'a O200kTokenizer>,
    max_threads: usize,
    executor: &'a dyn ParallelExecutor,
    mode: EscapedPipelineMode,
    mini_block_bytes: usize,
    token_cache: InlineTokenCache<'a>,
}

fn finalize_staged_escaped_output(
    prep: PreparedEscapedPlan,
    cfg: &EscapedRunCfg<'_>,
    cache_opt: InlineTokenCache<'_>,
    mut out_bytes: Vec<u8>,
    resolved_fp: OnceLock<(TextFingerprint, [u8; 16])>,
    cached_tokens: OnceLock<u64>,
    total_tokens: AtomicU64,
) -> FastResult<StagedPipelineOutput> {
    let total_dec = prep.plan.total_decoded_bytes;
    let decoded = if cfg.mode.retains_output() {
        out_bytes.truncate(total_dec);
        String::from_utf8(out_bytes).map_err(|_| E::InvalidUtf8)?
    } else {
        String::new()
    };
    let tokens = match (cfg.tok, cached_tokens.into_inner()) {
        (Some(_), Some(hit)) => Some(hit),
        (Some(_), None) => {
            let computed = total_tokens.into_inner();
            if let (Some((cache, tok_id)), Some(&(_, d16))) = (cache_opt, resolved_fp.get()) {
                cache.insert_by_digest(tok_id, total_dec, d16, computed);
            } else if let Some((cache, _)) = cfg.token_cache {
                cache.record_bypass(total_dec);
            }
            Some(computed)
        }
        (None, _) => None,
    };
    let fingerprint = if cfg.mode.computes_fp() {
        Some(
            resolved_fp
                .into_inner()
                .or_else(|| finalize_tree_fingerprint_slots(total_dec, &prep.leaf_fps))
                .ok_or(E::Syntax)?
                .0,
        )
    } else {
        None
    };
    Ok(StagedPipelineOutput {
        decoded,
        tokens,
        total_chars: prep.plan.total_chars,
        fingerprint,
    })
}

fn run_staged_escaped_pipeline(
    raw: &[u8],
    cfg: &EscapedRunCfg<'_>,
) -> FastResult<Option<StagedPipelineOutput>> {
    let block_offsets = build_block_offsets(raw, cfg.mini_block_bytes);
    let num_blocks = block_offsets.len().saturating_sub(1);
    if num_blocks == 0 {
        return Ok((!cfg.mode.requires_non_ws()).then(|| StagedPipelineOutput {
            decoded: String::new(),
            tokens: cfg.tok.map(|_| 0),
            total_chars: 0,
            fingerprint: cfg
                .mode
                .computes_fp()
                .then(|| StreamingTextFingerprinter::new().finish()),
        }));
    }
    let cache_opt = cfg
        .token_cache
        .filter(|(c, _)| cfg.tok.is_some() && c.is_eligible_len(raw.len()));
    let compute_fp = cfg.mode.computes_fp() || cache_opt.is_some();
    let num_tiles = num_blocks.div_ceil(TILE_MINI_BLOCKS);
    let workers = cfg.max_threads.min(num_tiles.max(1)).max(1);
    let (had_error, total_tokens) = (AtomicBool::new(false), AtomicU64::new(0));
    let stitched_plan: OnceLock<Option<PreparedEscapedPlan>> = OnceLock::new();
    let resolved_fp: OnceLock<(TextFingerprint, [u8; 16])> = OnceLock::new();
    let cached_tokens: OnceLock<u64> = OnceLock::new();
    let mut out_bytes = if cfg.mode.retains_output() {
        vec![0u8; raw.len()]
    } else {
        Vec::new()
    };

    {
        let tiles: Vec<OnceLock<TileSummary>> = (0..num_tiles).map(|_| OnceLock::new()).collect();
        let (tile_cursor, bpe_cursor) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let (saw_lt, saw_non_ws) = (AtomicBool::new(false), AtomicBool::new(false));
        let (stitch_leader, cache_leader) = (AtomicBool::new(false), AtomicBool::new(false));
        let scan_ctx = TileScanCtx {
            raw,
            offsets: &block_offsets,
            require_no_lt: cfg.mode.rejects_lt(),
            track_non_ws: cfg.mode.requires_non_ws(),
            saw_lt: &saw_lt,
            saw_non_ws: &saw_non_ws,
        };
        let leaf_dsts: Vec<Mutex<Option<&mut [u8]>>> = if cfg.mode.retains_output() {
            out_bytes
                .chunks_mut(HASH_TREE_BLOCK_BYTES)
                .map(|s| Mutex::new(Some(s)))
                .collect()
        } else {
            Vec::new()
        };

        let s_scan = || {
            run_tile_scan_worker(
                &scan_ctx,
                &tiles,
                num_blocks,
                &tile_cursor,
                &had_error,
                cfg.mode.rejects_lt(),
            );
        };
        let s_stitch = || {
            if !stitch_leader.swap(true, Ordering::Relaxed) && !had_error.load(Ordering::Relaxed) {
                run_stitch_stage(
                    raw,
                    &block_offsets,
                    &tiles,
                    cfg.mode,
                    compute_fp,
                    (&had_error, &saw_lt, &saw_non_ws),
                    &stitched_plan,
                );
            }
        };
        let s_decode = || {
            if !had_error.load(Ordering::Relaxed)
                && let Some(Some(prep)) = stitched_plan.get()
            {
                let ctx = LeafExecCtx {
                    raw,
                    prep,
                    tok: if cache_opt.is_some() { None } else { cfg.tok },
                    compute_fp,
                };
                run_escaped_leaf_worker(
                    &ctx,
                    cfg.mode.retains_output(),
                    &leaf_dsts,
                    &had_error,
                    &total_tokens,
                );
            }
        };
        let s_probe = || {
            if let Some((cache, tok_id)) = cache_opt
                && !cache_leader.swap(true, Ordering::Relaxed)
                && !had_error.load(Ordering::Relaxed)
                && let Some(Some(prep)) = stitched_plan.get()
            {
                let dec_len = prep.plan.total_decoded_bytes;
                if let Some((fp, d16)) = finalize_tree_fingerprint_slots(dec_len, &prep.leaf_fps) {
                    let _ = resolved_fp.set((fp, d16));
                    if let Some(hit) = cache.get_by_digest(tok_id, dec_len, d16) {
                        let _ = cached_tokens.set(hit);
                    }
                } else {
                    had_error.store(true, Ordering::Relaxed);
                }
            }
        };
        let s_miss = || {
            if !had_error.load(Ordering::Relaxed)
                && cached_tokens.get().is_none()
                && let (Some(Some(prep)), Some(bpe_tok)) = (stitched_plan.get(), cfg.tok)
            {
                run_escaped_miss_bpe_worker(
                    raw,
                    prep,
                    bpe_tok,
                    &bpe_cursor,
                    &had_error,
                    &total_tokens,
                );
            }
        };
        if cache_opt.is_some() {
            cfg.executor
                .execute_stages(workers, &[&s_scan, &s_stitch, &s_decode, &s_probe, &s_miss]);
        } else {
            cfg.executor
                .execute_stages(workers, &[&s_scan, &s_stitch, &s_decode]);
        }
    }

    if had_error.load(Ordering::Relaxed) {
        return Err(E::Syntax);
    }
    match stitched_plan.into_inner() {
        Some(Some(prep)) => finalize_staged_escaped_output(
            prep,
            cfg,
            cache_opt,
            out_bytes,
            resolved_fp,
            cached_tokens,
            total_tokens,
        )
        .map(Some),
        Some(None) => Ok(None),
        None => Err(E::Syntax),
    }
}

/// Runs single-scope parallel escaped indexing, BPE tokenization, and lock-free `1 MiB`
/// tree SHA-256 fingerprinting without retaining the full decoded body (`SummaryOnly`).
pub(crate) fn count_escaped_verbatim_parallel_staged(
    raw: &[u8],
    tok: &O200kTokenizer,
    max_threads: usize,
    executor: &dyn ParallelExecutor,
    require_no_lt: bool,
    token_cache: InlineTokenCache<'_>,
) -> FastResult<Option<(u64, usize, TextFingerprint)>> {
    let cfg = EscapedRunCfg {
        tok: Some(tok),
        max_threads,
        executor,
        mode: EscapedPipelineMode::ElideVerbatim {
            reject_lt: require_no_lt,
        },
        mini_block_bytes: DEFAULT_MINI_BLOCK_BYTES,
        token_cache,
    };
    let Some(out) = run_staged_escaped_pipeline(raw, &cfg)? else {
        return Ok(None);
    };
    Ok(Some((
        out.tokens.ok_or(E::Syntax)?,
        out.total_chars,
        out.fingerprint.ok_or(E::Syntax)?,
    )))
}

/// Decodes a giant escaped JSON string span in a single parallel pipeline writing directly
/// into disjoint `1 MiB` output slices with fused BPE and parallel tree SHA-256 (`Full` mode).
pub(crate) fn decode_and_count_escaped_parallel_staged(
    raw: &[u8],
    tok: Option<&O200kTokenizer>,
    max_threads: usize,
    executor: &dyn ParallelExecutor,
    compute_fp: bool,
    token_cache: InlineTokenCache<'_>,
) -> FastResult<(String, Option<u64>, usize, Option<TextFingerprint>)> {
    let cfg = EscapedRunCfg {
        tok,
        max_threads,
        executor,
        mode: EscapedPipelineMode::MaterializeFull { compute_fp },
        mini_block_bytes: DEFAULT_MINI_BLOCK_BYTES,
        token_cache,
    };
    match run_staged_escaped_pipeline(raw, &cfg)? {
        Some(out) => Ok((out.decoded, out.tokens, out.total_chars, out.fingerprint)),
        None => Ok((
            String::new(),
            tok.map(|_| 0),
            0,
            compute_fp.then(|| StreamingTextFingerprinter::new().finish()),
        )),
    }
}

#[cfg(all(test, feature = "embedded-o200k"))]
pub(crate) fn test_stitch_and_count_with_block_size(
    raw: &[u8],
    tok: &O200kTokenizer,
    executor: &dyn ParallelExecutor,
    require_no_lt: bool,
    mini_block_bytes: usize,
) -> FastResult<Option<(StitchedPlan, u64, TextFingerprint)>> {
    let offsets = build_block_offsets(raw, mini_block_bytes);
    let nblk = offsets.len().saturating_sub(1);
    let (lt, ws) = (AtomicBool::new(false), AtomicBool::new(false));
    let ctx = TileScanCtx {
        raw,
        offsets: &offsets,
        require_no_lt,
        track_non_ws: true,
        saw_lt: &lt,
        saw_non_ws: &ws,
    };
    let mut local_ws = false;
    let mut tiles = Vec::with_capacity(nblk.div_ceil(TILE_MINI_BLOCKS));
    for t in 0..nblk.div_ceil(TILE_MINI_BLOCKS) {
        let first = t * TILE_MINI_BLOCKS;
        let end = (first + TILE_MINI_BLOCKS).min(nblk);
        let Some(tile) = scan_tile(&ctx, first, end, &mut local_ws)? else {
            return Ok(None);
        };
        let lock = OnceLock::new();
        let _ = lock.set(tile);
        tiles.push(lock);
    }
    if !ws.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let Some(stitched) = stitch_chunks_from_tiles(raw, &offsets, &tiles)? else {
        return Ok(None);
    };
    let cfg = EscapedRunCfg {
        tok: Some(tok),
        max_threads: 4,
        executor,
        mode: EscapedPipelineMode::ElideVerbatim {
            reject_lt: require_no_lt,
        },
        mini_block_bytes,
        token_cache: None,
    };
    let Some(out) = run_staged_escaped_pipeline(raw, &cfg)? else {
        return Ok(None);
    };
    let tokens = out.tokens.ok_or(E::Syntax)?;
    let fp = out.fingerprint.ok_or(E::Syntax)?;
    (out.total_chars == stitched.total_chars)
        .then_some(Some((stitched, tokens, fp)))
        .ok_or(E::Syntax)
}
