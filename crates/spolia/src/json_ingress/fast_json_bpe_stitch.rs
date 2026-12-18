//! Character-aligned mini-block scanning and O(M) chunk boundary stitching for parallel escaped JSON BPE.
//!
//! Computes exact `(raw_start, raw_end, decoded_len)` chunk slices matching `unicode_chunks`
//! bit-for-bit without allocating intermediate decoded text buffers.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use super::fast_json_swar::{
    FastJsonError as E, FastResult, decode_escape_at, find_next_escaped_char_boundary,
};
use crate::tokenizer::bpe::BPE_ENCODE_CHUNK_CHARS;
use crate::tokenizer::bpe_chunks::advance_n_utf8_chars_bytes;
use crate::types::count_utf8_chars_bytes;

pub(super) const HALF_CHUNK_CHARS: usize = BPE_ENCODE_CHUNK_CHARS / 2;
pub(super) const TILE_MINI_BLOCKS: usize = 8;

const NL_NONE: u8 = 0;
const NL_VALID: u8 = 1;
const NL_INVALID: u8 = 2;
const NL_PENDING_NEXT: u8 = 3;

/// Exact raw-byte and decoded-UTF-8-byte bounds of one stitched `BPE_ENCODE_CHUNK_CHARS` chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StitchedChunk {
    pub(crate) raw_start: usize,
    pub(crate) raw_end: usize,
    pub(crate) decoded_len: usize,
}

/// Complete stitched chunk schedule with exact total Unicode scalar and decoded UTF-8 byte lengths.
#[derive(Debug)]
pub(crate) struct StitchedPlan {
    pub(crate) chunks: Vec<StitchedChunk>,
    pub(crate) total_chars: usize,
    pub(crate) total_decoded_bytes: usize,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct MiniBlockSummary {
    pub(crate) char_count: u32,
    pub(crate) decoded_bytes: u32,
    pub(crate) last_nl_after_rel: u32,
    pub(crate) last_nl_decoded_rel: u32,
    pub(crate) last_nl_char_rel: u32,
    pub(crate) last_nl_status: u8,
    pub(crate) first_char_is_nl_ws: bool,
}

pub(crate) struct TileSummary {
    pub(crate) len: u8,
    pub(crate) blocks: [MiniBlockSummary; TILE_MINI_BLOCKS],
}

pub(crate) struct TileScanCtx<'a> {
    pub(crate) raw: &'a [u8],
    pub(crate) offsets: &'a [usize],
    pub(crate) require_no_lt: bool,
    pub(crate) track_non_ws: bool,
    pub(crate) saw_lt: &'a AtomicBool,
    pub(crate) saw_non_ws: &'a AtomicBool,
}

pub(crate) fn build_block_offsets(raw: &[u8], mini_block_bytes: usize) -> Vec<usize> {
    let step = mini_block_bytes.max(1);
    let mut offsets = Vec::with_capacity(raw.len().div_ceil(step) + 1);
    offsets.push(0);
    let mut pos = 0usize;
    while pos < raw.len() {
        let next = find_next_escaped_char_boundary(raw, pos, pos.saturating_add(step));
        offsets.push(next);
        pos = next;
    }
    offsets
}

#[inline]
fn settle_nl(pending: &mut bool, status: &mut u8, blocks: bool) {
    if *pending {
        *status = if blocks { NL_INVALID } else { NL_VALID };
        *pending = false;
    }
}

fn is_unescaped_seg_non_ws(seg: &[u8]) -> FastResult<bool> {
    if seg.iter().any(|&b| b > b' ' && b < 0x80) {
        return Ok(true);
    }
    if seg.iter().any(|&b| b >= 0x80) {
        let s = std::str::from_utf8(seg).map_err(|_| E::InvalidUtf8)?;
        return Ok(!s.trim().is_empty());
    }
    Ok(false)
}

fn scan_mini_block(
    block: &[u8],
    require_no_lt: bool,
    check_non_ws: bool,
) -> FastResult<(MiniBlockSummary, bool, bool)> {
    if block.is_empty() {
        return Ok((MiniBlockSummary::default(), false, false));
    }
    let first_char_is_nl_ws = if block[0] == b'\\' {
        matches!(decode_escape_at(block, 1)?.0, ' ' | '\t' | '\r' | '\n')
    } else {
        block[0] == b' '
    };

    let (mut saw_non_ws, mut pending_nl) = (false, false);
    let (mut pos, mut char_excess, mut byte_excess) = (0usize, 0usize, 0usize);
    let (mut last_nl_after, mut char_excess_before_nl, mut byte_excess_before_nl) =
        (0usize, 0usize, 0usize);
    let (mut last_nl_bs, mut last_nl_status) = (None, NL_NONE);

    for bs in memchr::memchr_iter(b'\\', block) {
        if bs < pos {
            continue;
        }
        if bs > pos {
            settle_nl(&mut pending_nl, &mut last_nl_status, block[pos] == b' ');
            if check_non_ws && !saw_non_ws && is_unescaped_seg_non_ws(&block[pos..bs])? {
                saw_non_ws = true;
            }
        }
        let (ch, next_pos) = decode_escape_at(block, bs + 1)?;
        if require_no_lt && ch == '<' {
            return Ok((MiniBlockSummary::default(), saw_non_ws, true));
        }
        settle_nl(
            &mut pending_nl,
            &mut last_nl_status,
            matches!(ch, ' ' | '\t' | '\r' | '\n'),
        );
        if check_non_ws && !saw_non_ws && !ch.is_whitespace() {
            saw_non_ws = true;
        }
        if ch == '\n' {
            last_nl_bs = Some(bs);
            last_nl_after = next_pos;
            char_excess_before_nl = char_excess;
            byte_excess_before_nl = byte_excess;
            pending_nl = true;
        }
        let raw_esc_len = next_pos - bs;
        char_excess += raw_esc_len - 1;
        byte_excess += raw_esc_len - ch.len_utf8();
        pos = next_pos;
    }

    if pos < block.len() {
        settle_nl(&mut pending_nl, &mut last_nl_status, block[pos] == b' ');
        if check_non_ws && !saw_non_ws && is_unescaped_seg_non_ws(&block[pos..])? {
            saw_non_ws = true;
        }
    }
    if pending_nl {
        last_nl_status = NL_PENDING_NEXT;
    }

    let decoded_bytes = u32::try_from(block.len() - byte_excess).map_err(|_| E::Syntax)?;
    let (char_count, last_nl_char_rel, last_nl_after_rel, last_nl_decoded_rel) =
        if let Some(nl_bs) = last_nl_bs {
            let before = count_utf8_chars_bytes(&block[..nl_bs]) - char_excess_before_nl;
            let tail =
                count_utf8_chars_bytes(&block[nl_bs..]) - (char_excess - char_excess_before_nl);
            let nl_dec = nl_bs - byte_excess_before_nl + 1;
            let e = |_| E::Syntax;
            (
                u32::try_from(before + tail).map_err(e)?,
                u32::try_from(before).map_err(e)?,
                u32::try_from(last_nl_after).map_err(e)?,
                u32::try_from(nl_dec).map_err(e)?,
            )
        } else {
            (
                u32::try_from(count_utf8_chars_bytes(block) - char_excess)
                    .map_err(|_| E::Syntax)?,
                0,
                0,
                0,
            )
        };

    Ok((
        MiniBlockSummary {
            char_count,
            decoded_bytes,
            last_nl_after_rel,
            last_nl_decoded_rel,
            last_nl_char_rel,
            last_nl_status,
            first_char_is_nl_ws,
        },
        saw_non_ws,
        false,
    ))
}

pub(crate) fn scan_tile(
    ctx: &TileScanCtx<'_>,
    first_blk: usize,
    end_blk: usize,
    local_non_ws: &mut bool,
) -> FastResult<Option<TileSummary>> {
    if ctx.require_no_lt
        && memchr::memchr(b'<', &ctx.raw[ctx.offsets[first_blk]..ctx.offsets[end_blk]]).is_some()
    {
        ctx.saw_lt.store(true, Ordering::Relaxed);
        return Ok(None);
    }
    let mut tile = TileSummary {
        len: (end_blk - first_blk) as u8,
        blocks: [MiniBlockSummary::default(); TILE_MINI_BLOCKS],
    };
    for (slot_idx, blk_idx) in (first_blk..end_blk).enumerate() {
        let blk = &ctx.raw[ctx.offsets[blk_idx]..ctx.offsets[blk_idx + 1]];
        let check_ws =
            ctx.track_non_ws && !*local_non_ws && !ctx.saw_non_ws.load(Ordering::Relaxed);
        let (summary, blk_non_ws, blk_lt) = scan_mini_block(blk, ctx.require_no_lt, check_ws)?;
        if blk_lt {
            ctx.saw_lt.store(true, Ordering::Relaxed);
            return Ok(None);
        }
        if blk_non_ws {
            *local_non_ws = true;
            ctx.saw_non_ws.store(true, Ordering::Relaxed);
        }
        tile.blocks[slot_idx] = summary;
    }
    Ok(Some(tile))
}

enum PrefixNl {
    Valid(usize, usize, usize),
    Invalid,
}

#[inline]
fn resolve_prefix_nl(
    pend: &mut Option<(usize, usize, usize)>,
    last: &mut Option<PrefixNl>,
    block: bool,
) {
    if let Some((after_raw, after_dec, nl_c)) = pend.take() {
        *last = Some(if block {
            PrefixNl::Invalid
        } else {
            PrefixNl::Valid(after_raw, after_dec, nl_c)
        });
    }
}

struct PrefixScanState {
    chars: usize,
    decoded: usize,
    pending_nl: Option<(usize, usize, usize)>,
    last_nl: Option<PrefixNl>,
}

#[inline]
fn step_prefix_seg(
    seg: &[u8],
    pos: usize,
    hi_rel: usize,
    st: &mut PrefixScanState,
) -> FastResult<Option<(usize, usize)>> {
    resolve_prefix_nl(&mut st.pending_nl, &mut st.last_nl, seg[0] == b' ');
    let seg_chars = count_utf8_chars_bytes(seg);
    if st.chars + seg_chars >= hi_rel {
        let need = hi_rel - st.chars;
        let rel = if need == seg_chars {
            seg.len()
        } else {
            advance_n_utf8_chars_bytes(seg, need).ok_or(E::Syntax)?
        };
        return Ok(Some((pos + rel, st.decoded + rel)));
    }
    st.chars += seg_chars;
    st.decoded += seg.len();
    Ok(None)
}

fn scan_block_prefix(
    block: &[u8],
    lo_rel: usize,
    hi_rel: usize,
) -> FastResult<(usize, usize, Option<PrefixNl>)> {
    let mut pos = 0usize;
    let mut st = PrefixScanState {
        chars: 0,
        decoded: 0,
        pending_nl: None,
        last_nl: None,
    };

    for bs in memchr::memchr_iter(b'\\', block) {
        if bs < pos {
            continue;
        }
        if bs > pos
            && let Some((end_raw, end_dec)) =
                step_prefix_seg(&block[pos..bs], pos, hi_rel, &mut st)?
        {
            return Ok((end_raw, end_dec, st.last_nl));
        }
        let (ch, next_pos) = decode_escape_at(block, bs + 1)?;
        resolve_prefix_nl(
            &mut st.pending_nl,
            &mut st.last_nl,
            matches!(ch, ' ' | '\t' | '\r' | '\n'),
        );
        let ch_utf8 = ch.len_utf8();
        if ch == '\n' && st.chars >= lo_rel {
            st.last_nl = None;
            st.pending_nl = Some((next_pos, st.decoded + ch_utf8, st.chars));
        }
        st.chars += 1;
        st.decoded += ch_utf8;
        pos = next_pos;
        if st.chars == hi_rel {
            if st.pending_nl.is_some() {
                let &nb = block.get(pos).ok_or(E::Syntax)?;
                let blk = if nb == b'\\' {
                    matches!(
                        decode_escape_at(block, pos + 1)?.0,
                        ' ' | '\t' | '\r' | '\n'
                    )
                } else {
                    nb == b' '
                };
                resolve_prefix_nl(&mut st.pending_nl, &mut st.last_nl, blk);
            }
            return Ok((pos, st.decoded, st.last_nl));
        }
    }
    if pos < block.len()
        && let Some((end_raw, end_dec)) = step_prefix_seg(&block[pos..], pos, hi_rel, &mut st)?
    {
        return Ok((end_raw, end_dec, st.last_nl));
    }
    Err(E::Syntax)
}

/// Stitches parallel-scanned mini-block tiles into exact `(raw_start, raw_end, decoded_len)` chunks.
pub(crate) fn stitch_chunks_from_tiles(
    raw: &[u8],
    block_offsets: &[usize],
    tiles: &[OnceLock<TileSummary>],
) -> FastResult<Option<StitchedPlan>> {
    let num_blocks = block_offsets.len().saturating_sub(1);
    let mut summaries = Vec::with_capacity(num_blocks);
    let mut char_end = Vec::with_capacity(num_blocks);
    let mut decoded_end = Vec::with_capacity(num_blocks);
    let mut total_chars = 0usize;
    let mut total_decoded_bytes = 0usize;
    for tile_lock in tiles {
        let tile = tile_lock.get().ok_or(E::Syntax)?;
        for &summary in &tile.blocks[..usize::from(tile.len)] {
            total_chars = total_chars
                .checked_add(summary.char_count as usize)
                .ok_or(E::Syntax)?;
            total_decoded_bytes = total_decoded_bytes
                .checked_add(summary.decoded_bytes as usize)
                .ok_or(E::Syntax)?;
            summaries.push(summary);
            char_end.push(total_chars);
            decoded_end.push(total_decoded_bytes);
        }
    }
    if summaries.len() != num_blocks {
        return Err(E::Syntax);
    }
    if total_chars == 0 {
        return Ok(None);
    }

    let is_valid_nl = |m: usize| -> bool {
        let st = summaries[m].last_nl_status;
        st == NL_VALID
            || (st == NL_PENDING_NEXT
                && summaries.get(m + 1).is_some_and(|n| !n.first_char_is_nl_ws))
    };

    let mut chunks = Vec::with_capacity(total_chars.div_ceil(BPE_ENCODE_CHUNK_CHARS).max(1));
    let (mut cur_char, mut cur_raw, mut cur_decoded, mut search_from) =
        (0usize, 0usize, 0usize, 0usize);

    while total_chars - cur_char > BPE_ENCODE_CHUNK_CHARS {
        let win_start = cur_char + HALF_CHUNK_CHARS;
        let limit = cur_char + BPE_ENCODE_CHUNK_CHARS;
        let m_lo = search_from + char_end[search_from..].partition_point(|&ce| ce <= win_start);
        let m_hi = m_lo + char_end[m_lo..].partition_point(|&ce| ce < limit);

        let hi_c0 = if m_hi == 0 { 0 } else { char_end[m_hi - 1] };
        let hi_d0 = if m_hi == 0 { 0 } else { decoded_end[m_hi - 1] };
        let (lo_rel, hi_rel) = (win_start.saturating_sub(hi_c0), limit - hi_c0);
        let (hi_r0, hi_r1) = (block_offsets[m_hi], block_offsets[m_hi + 1]);
        let hi_sum = &summaries[m_hi];

        let mut limit_pos =
            (hi_rel == hi_sum.char_count as usize).then_some((hi_r1, decoded_end[m_hi]));
        let get_limit_pos = |cached: &mut Option<(usize, usize)>| -> FastResult<(usize, usize)> {
            if let Some(pair) = *cached {
                return Ok(pair);
            }
            let (rel_r, rel_d, _) = scan_block_prefix(&raw[hi_r0..hi_r1], hi_rel, hi_rel)?;
            let pair = (hi_r0 + rel_r, hi_d0 + rel_d);
            *cached = Some(pair);
            Ok(pair)
        };
        let cut_from_block = |m: usize,
                              c0: usize,
                              d0: usize,
                              cached: &mut Option<(usize, usize)>|
         -> FastResult<(usize, usize, usize)> {
            if is_valid_nl(m) {
                let s = &summaries[m];
                Ok((
                    block_offsets[m] + s.last_nl_after_rel as usize,
                    d0 + s.last_nl_decoded_rel as usize,
                    c0 + s.last_nl_char_rel as usize + 1,
                ))
            } else {
                let (lr, ld) = get_limit_pos(cached)?;
                Ok((lr, ld, limit))
            }
        };

        let mut decided: Option<(usize, usize, usize)> = None;
        if hi_sum.last_nl_status != NL_NONE && (hi_sum.last_nl_char_rel as usize) >= lo_rel {
            if (hi_sum.last_nl_char_rel as usize) < hi_rel {
                decided = Some(cut_from_block(m_hi, hi_c0, hi_d0, &mut limit_pos)?);
            } else {
                let (rel_lim, rel_dec, nl_opt) =
                    scan_block_prefix(&raw[hi_r0..hi_r1], lo_rel, hi_rel)?;
                let lim_pair = (hi_r0 + rel_lim, hi_d0 + rel_dec);
                limit_pos = Some(lim_pair);
                decided = match nl_opt {
                    Some(PrefixNl::Valid(a_r, a_d, c)) => {
                        Some((hi_r0 + a_r, hi_d0 + a_d, hi_c0 + c + 1))
                    }
                    Some(PrefixNl::Invalid) => Some((lim_pair.0, lim_pair.1, limit)),
                    None => None,
                };
            }
        }
        if decided.is_none() {
            for m in (m_lo..m_hi).rev() {
                let m_c0 = if m == 0 { 0 } else { char_end[m - 1] };
                let m_d0 = if m == 0 { 0 } else { decoded_end[m - 1] };
                let min_rel = if m == m_lo { win_start - m_c0 } else { 0 };
                let s = &summaries[m];
                if s.last_nl_status != NL_NONE && (s.last_nl_char_rel as usize) >= min_rel {
                    decided = Some(cut_from_block(m, m_c0, m_d0, &mut limit_pos)?);
                    break;
                }
            }
        }

        let (cut_raw, cut_dec, next_char) = match decided {
            Some(triple) => triple,
            None => {
                let (lr, ld) = get_limit_pos(&mut limit_pos)?;
                (lr, ld, limit)
            }
        };
        chunks.push(StitchedChunk {
            raw_start: cur_raw,
            raw_end: cut_raw,
            decoded_len: cut_dec - cur_decoded,
        });
        cur_raw = cut_raw;
        cur_decoded = cut_dec;
        cur_char = next_char;
        search_from = m_lo;
    }

    if cur_raw < raw.len() {
        chunks.push(StitchedChunk {
            raw_start: cur_raw,
            raw_end: raw.len(),
            decoded_len: total_decoded_bytes - cur_decoded,
        });
    }
    Ok(Some(StitchedPlan {
        chunks,
        total_chars,
        total_decoded_bytes,
    }))
}
