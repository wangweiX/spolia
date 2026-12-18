//! L2-tiled RFC 8259 JSON string decoding, inline streaming BPE fusion, and `SummaryOnly` elision.
//!
//! Pairs with [`crate::json_ingress::fast_json_swar`] so byte-level SWAR validation stays isolated
//! from L2-hot tiled escape decoding, streaming fingerprinting, and inline BPE fusion.

use super::fast_json_swar::{
    BackslashPolicy, FastJsonError, FastResult, L2_RAW_TILE_BYTES,
    check_no_ctrl_and_count_utf8_chars, decode_escape_at, find_next_escaped_char_boundary,
    raw_has_no_escapes, validate_unescaped_l2_tiles,
};
use super::precomputed::InlineTokenCache;
use super::text_fingerprint::{
    StreamingTextFingerprinter, fingerprint_text_str, fingerprint_text_str_with_digest,
};
use crate::tokenizer::bpe::{BPE_ENCODE_CHUNK_CHARS, O200kTokenizer};
use crate::tokenizer::bpe_chunks::{
    STREAM_BPE_WINDOW_BYTES, count_chunked_ascii, count_chunked_unicode, next_unicode_chunk_cut,
};
use crate::tokenizer::bpe_table::PieceMemoCache;
use crate::tokenizer::token_cache::content_sha256_prefix16;
use crate::types::TextFingerprint;

/// Inline BPE tokenizer state and optional cross-request [`crate::TokenCache`] handle.
pub(crate) struct InlineBpe<'a> {
    pub(crate) tok: &'a O200kTokenizer,
    pub(crate) memo: &'a mut PieceMemoCache,
    pub(crate) cache: InlineTokenCache<'a>,
}

const L2_BPE_INITIAL_PROBE_BYTES: usize = BPE_ENCODE_CHUNK_CHARS + 1;
const L2_BPE_PROBE_STEP_BYTES: usize = 32 * 1024;
const L2_SCRATCH_BASE_CAP: usize = BPE_ENCODE_CHUNK_CHARS + L2_RAW_TILE_BYTES + 4096;

/// Policy controlling whether [`decode_and_validate_bytes`] computes a streaming content fingerprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FingerprintMode {
    Skip,
    Compute,
}

impl FingerprintMode {
    #[inline]
    pub(crate) const fn when(cond: bool) -> Self {
        if cond { Self::Compute } else { Self::Skip }
    }
}

enum TileUnescapeMode<'a> {
    Full,
    VerbatimProbe {
        saw_non_ws: &'a mut bool,
        reject_lt: bool,
    },
}

impl TileUnescapeMode<'_> {
    #[inline]
    const fn rejects_lt(&self) -> bool {
        match self {
            Self::VerbatimProbe { reject_lt, .. } => *reject_lt,
            Self::Full => false,
        }
    }

    #[inline]
    fn mark_non_ws(&mut self, check: impl FnOnce() -> bool) {
        if let Self::VerbatimProbe { saw_non_ws, .. } = self
            && !**saw_non_ws
            && check()
        {
            **saw_non_ws = true;
        }
    }
}

#[inline]
fn count_unescaped_str_bpe(s: &str, tok: &O200kTokenizer, memo: &mut PieceMemoCache) -> u64 {
    if s.is_ascii() {
        count_chunked_ascii(s, |c| tok.count_piece_tokens_memo(c, memo))
    } else {
        count_chunked_unicode(s, |c| tok.count_piece_tokens_memo(c, memo))
    }
}

#[inline]
fn resolve_cached_bpe_str(s: &str, digest16: [u8; 16], bpe: InlineBpe<'_>) -> u64 {
    if let Some((cache, id)) = bpe.cache {
        if let Some(hit) = cache.get_by_digest(id, s.len(), digest16) {
            return hit;
        }
        let tokens = count_unescaped_str_bpe(s, bpe.tok, bpe.memo);
        cache.insert_by_digest(id, s.len(), digest16, tokens);
        tokens
    } else {
        count_unescaped_str_bpe(s, bpe.tok, bpe.memo)
    }
}

/// Validates and unescapes one `64 KiB` L2-hot tile directly into `dst`, returning `Ok(None)` when
/// [`TileUnescapeMode::VerbatimProbe`] aborts on `'<'`, else `Ok(Some(decoded_char_count))`.
#[inline]
fn unescape_tile_into(
    tile: &[u8],
    dst: &mut String,
    has_escapes: &mut bool,
    mut mode: TileUnescapeMode<'_>,
) -> FastResult<Option<usize>> {
    let mut tile_chars = check_no_ctrl_and_count_utf8_chars(tile)?;
    let tile_str = std::str::from_utf8(tile).map_err(|_| FastJsonError::InvalidUtf8)?;
    let reject_lt = mode.rejects_lt();
    if reject_lt && memchr::memchr(b'<', tile).is_some() {
        return Ok(None);
    }
    let mut pos = 0usize;
    while let Some(rel) = memchr::memchr(b'\\', &tile[pos..]) {
        let bs = pos + rel;
        if bs > pos {
            let seg = &tile_str[pos..bs];
            mode.mark_non_ws(|| !seg.trim().is_empty());
            dst.push_str(seg);
        }
        *has_escapes = true;
        let (ch, next_pos) = decode_escape_at(tile, bs + 1)?;
        if reject_lt && ch == '<' {
            return Ok(None);
        }
        mode.mark_non_ws(|| !ch.is_whitespace());
        dst.push(ch);
        tile_chars -= (next_pos - bs) - 1;
        pos = next_pos;
    }
    if pos < tile.len() {
        let tail = &tile_str[pos..];
        mode.mark_non_ws(|| !tail.trim().is_empty());
        dst.push_str(tail);
    }
    Ok(Some(tile_chars))
}

struct StreamingBpe<'a> {
    tok: &'a O200kTokenizer,
    memo: &'a mut PieceMemoCache,
    tokens: u64,
    next_probe: usize,
}

impl StreamingBpe<'_> {
    #[inline]
    fn drain(&mut self, text: &str, cursor: &mut usize) {
        while text.len() - *cursor >= self.next_probe {
            let Some(cut) = next_unicode_chunk_cut(&text[*cursor..]) else {
                self.next_probe =
                    ((text.len() - *cursor) + L2_BPE_PROBE_STEP_BYTES).min(STREAM_BPE_WINDOW_BYTES);
                break;
            };
            self.tokens += self
                .tok
                .count_piece_tokens_memo(&text[*cursor..*cursor + cut], self.memo);
            *cursor += cut;
            self.next_probe = L2_BPE_INITIAL_PROBE_BYTES;
        }
    }

    #[inline]
    fn finish(mut self, text: &str, mut cursor: usize) -> u64 {
        while let Some(cut) = next_unicode_chunk_cut(&text[cursor..]) {
            self.tokens += self
                .tok
                .count_piece_tokens_memo(&text[cursor..cursor + cut], self.memo);
            cursor += cut;
        }
        if cursor < text.len() {
            self.tokens += self.tok.count_piece_tokens_memo(&text[cursor..], self.memo);
        }
        self.tokens
    }
}

fn fallback_verbatim_decode(raw: &[u8], bpe: InlineBpe<'_>) -> FastResult<VerbatimDecodeOutcome> {
    decode_and_validate_bytes(raw, Some(bpe), FingerprintMode::Compute)
        .map(VerbatimDecodeOutcome::Decoded)
}

struct VerbatimFpScan {
    total_chars: usize,
    total_dec_bytes: usize,
    fp: TextFingerprint,
    digest16: [u8; 16],
}

fn scan_escaped_verbatim_fp(
    raw: &[u8],
    scratch: &mut String,
    require_no_lt: bool,
) -> FastResult<Option<VerbatimFpScan>> {
    let (mut tile_pos, mut total_chars, mut total_dec_bytes) = (0usize, 0usize, 0usize);
    let (mut has_escapes, mut saw_non_ws) = (false, false);
    let mut fp = StreamingTextFingerprinter::new();
    while tile_pos < raw.len() {
        let tile_end = find_next_escaped_char_boundary(raw, tile_pos, tile_pos + L2_RAW_TILE_BYTES);
        scratch.clear();
        let mode = TileUnescapeMode::VerbatimProbe {
            saw_non_ws: &mut saw_non_ws,
            reject_lt: require_no_lt,
        };
        let Some(tile_chars) =
            unescape_tile_into(&raw[tile_pos..tile_end], scratch, &mut has_escapes, mode)?
        else {
            scratch.clear();
            return Ok(None);
        };
        fp.update(scratch.as_bytes());
        total_dec_bytes += scratch.len();
        total_chars += tile_chars;
        tile_pos = tile_end;
    }
    scratch.clear();
    if !saw_non_ws {
        return Ok(None);
    }
    let (fp_val, digest16) = fp.finish_with_digest();
    Ok(Some(VerbatimFpScan {
        total_chars,
        total_dec_bytes,
        fp: fp_val,
        digest16,
    }))
}

fn count_escaped_verbatim_streaming_bpe(
    raw: &[u8],
    tok: &O200kTokenizer,
    memo: &mut PieceMemoCache,
    scratch: &mut String,
) -> FastResult<u64> {
    scratch.clear();
    if scratch.capacity() < L2_SCRATCH_BASE_CAP {
        scratch.reserve(L2_SCRATCH_BASE_CAP - scratch.capacity());
    }
    let (mut tile_pos, mut has_escapes) = (0usize, false);
    let mut bpe = StreamingBpe {
        tok,
        memo,
        tokens: 0,
        next_probe: L2_BPE_INITIAL_PROBE_BYTES,
    };
    while tile_pos < raw.len() {
        let tile_end = find_next_escaped_char_boundary(raw, tile_pos, tile_pos + L2_RAW_TILE_BYTES);
        let _ = unescape_tile_into(
            &raw[tile_pos..tile_end],
            scratch,
            &mut has_escapes,
            TileUnescapeMode::Full,
        )?;
        tile_pos = tile_end;
        let mut cursor = 0usize;
        bpe.drain(scratch, &mut cursor);
        if cursor > 0 {
            scratch.drain(..cursor);
        }
    }
    let tokens = bpe.finish(scratch, 0);
    scratch.clear();
    if scratch.capacity() > 1024 * 1024 {
        scratch.shrink_to(STREAM_BPE_WINDOW_BYTES * 2);
    }
    Ok(tokens)
}

/// Output of single-pass JSON string decoding with optional inline BPE and streaming fingerprint.
pub(crate) struct DecodedBytes {
    pub(crate) text: String,
    pub(crate) has_escapes: bool,
    pub(crate) tokens: Option<u64>,
    pub(crate) chars: usize,
    pub(crate) fingerprint: Option<TextFingerprint>,
}

/// Single-pass UTF-8 validation, RFC 8259 escape decoding, scalar counting, and optional L2-hot
/// incremental BPE, content fingerprinting, and opt-in [`crate::TokenCache`] probing.
pub(crate) fn decode_and_validate_bytes(
    raw: &[u8],
    bpe_state: Option<InlineBpe<'_>>,
    fp_mode: FingerprintMode,
) -> FastResult<DecodedBytes> {
    if raw_has_no_escapes(raw) {
        let chars = if raw.len() > L2_RAW_TILE_BYTES {
            validate_unescaped_l2_tiles(raw, BackslashPolicy::Allow)?
                .ok_or(FastJsonError::Syntax)?
        } else {
            check_no_ctrl_and_count_utf8_chars(raw)?
        };
        let raw_str = std::str::from_utf8(raw).map_err(|_| FastJsonError::InvalidUtf8)?;
        let need_cache_digest = bpe_state.as_ref().is_some_and(|b| b.cache.is_some());
        let fp_pair = (fp_mode == FingerprintMode::Compute || need_cache_digest).then(|| {
            if need_cache_digest {
                fingerprint_text_str_with_digest(raw_str)
            } else {
                (fingerprint_text_str(raw_str), [0u8; 16])
            }
        });
        let tokens = bpe_state.map(|bpe| match fp_pair {
            Some((_, d16)) if bpe.cache.is_some() => resolve_cached_bpe_str(raw_str, d16, bpe),
            _ => count_unescaped_str_bpe(raw_str, bpe.tok, bpe.memo),
        });
        let fingerprint = (fp_mode == FingerprintMode::Compute)
            .then(|| fp_pair.map(|(fp, _)| fp))
            .flatten();
        return Ok(DecodedBytes {
            text: raw_str.to_owned(),
            has_escapes: false,
            tokens,
            chars,
            fingerprint,
        });
    }
    let mut out = String::with_capacity(raw.len());
    let (mut tile_pos, mut total_chars, mut has_escapes, mut bpe_cursor) = (0, 0, false, 0);
    let use_cache = bpe_state
        .as_ref()
        .is_some_and(|b| b.cache.is_some_and(|(c, _)| c.is_eligible_len(raw.len())));
    let (deferred_bpe, inline_bpe) = if use_cache {
        (bpe_state, None)
    } else {
        (None, bpe_state)
    };
    let bypass_cache = inline_bpe.as_ref().and_then(|b| b.cache.map(|(c, _)| c));
    let mut bpe = inline_bpe.map(|b| StreamingBpe {
        tok: b.tok,
        memo: b.memo,
        tokens: 0,
        next_probe: L2_BPE_INITIAL_PROBE_BYTES,
    });
    let mut fp =
        (fp_mode == FingerprintMode::Compute || use_cache).then(StreamingTextFingerprinter::new);
    while tile_pos < raw.len() {
        let tile_end = find_next_escaped_char_boundary(raw, tile_pos, tile_pos + L2_RAW_TILE_BYTES);
        let prev_len = out.len();
        let tile_chars = unescape_tile_into(
            &raw[tile_pos..tile_end],
            &mut out,
            &mut has_escapes,
            TileUnescapeMode::Full,
        )?
        .ok_or(FastJsonError::Syntax)?;
        if let Some(ref mut fp_acc) = fp {
            fp_acc.update(&out.as_bytes()[prev_len..]);
        }
        total_chars += tile_chars;
        tile_pos = tile_end;
        if let Some(ref mut b) = bpe {
            b.drain(&out, &mut bpe_cursor);
        }
    }
    let fp_pair = fp.map(StreamingTextFingerprinter::finish_with_digest);
    let tokens = if let Some(bpe_cfg) = deferred_bpe {
        let d16 = fp_pair.map_or_else(|| content_sha256_prefix16(out.as_bytes()), |(_, d)| d);
        Some(resolve_cached_bpe_str(&out, d16, bpe_cfg))
    } else {
        if let Some(cache) = bypass_cache {
            cache.record_bypass(out.len());
        }
        bpe.map(|b| b.finish(&out, bpe_cursor))
    };
    let fingerprint = (fp_mode == FingerprintMode::Compute)
        .then(|| fp_pair.map(|(f, _)| f))
        .flatten();
    Ok(DecodedBytes {
        tokens,
        text: out,
        has_escapes,
        chars: total_chars,
        fingerprint,
    })
}

/// Typed outcome of `SummaryOnly` verbatim decoding (elided summary vs fallback materialized text).
pub(crate) enum VerbatimDecodeOutcome {
    Elided {
        tokens: u64,
        chars: usize,
        fp: TextFingerprint,
    },
    Decoded(DecodedBytes),
}

/// Validates, fingerprints, and tokenizes a `SummaryOnly` verbatim JSON string span without
/// retaining its full decoded body on the heap, returning [`VerbatimDecodeOutcome::Elided`].
pub(crate) fn decode_or_elide_verbatim_bytes(
    raw: &[u8],
    bpe: InlineBpe<'_>,
    scratch: &mut String,
    require_no_lt: bool,
) -> FastResult<VerbatimDecodeOutcome> {
    if require_no_lt && memchr::memchr(b'<', raw).is_some() {
        return fallback_verbatim_decode(raw, bpe);
    }
    if raw_has_no_escapes(raw) {
        let chars = validate_unescaped_l2_tiles(raw, BackslashPolicy::Allow)?
            .ok_or(FastJsonError::Syntax)?;
        let raw_str = std::str::from_utf8(raw).map_err(|_| FastJsonError::InvalidUtf8)?;
        let (fp, d16) = fingerprint_text_str_with_digest(raw_str);
        let tokens = resolve_cached_bpe_str(raw_str, d16, bpe);
        if raw_str.trim().is_empty() {
            return Ok(VerbatimDecodeOutcome::Decoded(DecodedBytes {
                text: raw_str.to_owned(),
                has_escapes: false,
                tokens: Some(tokens),
                chars,
                fingerprint: Some(fp),
            }));
        }
        return Ok(VerbatimDecodeOutcome::Elided { tokens, chars, fp });
    }

    if let Some((cache, tok_id)) = bpe.cache.filter(|(c, _)| c.is_eligible_len(raw.len())) {
        let Some(scan) = scan_escaped_verbatim_fp(raw, scratch, require_no_lt)? else {
            return fallback_verbatim_decode(raw, bpe);
        };
        if let Some(hit) = cache.get_by_digest(tok_id, scan.total_dec_bytes, scan.digest16) {
            return Ok(VerbatimDecodeOutcome::Elided {
                tokens: hit,
                chars: scan.total_chars,
                fp: scan.fp,
            });
        }
        let tokens = count_escaped_verbatim_streaming_bpe(raw, bpe.tok, bpe.memo, scratch)?;
        cache.insert_by_digest(tok_id, scan.total_dec_bytes, scan.digest16, tokens);
        return Ok(VerbatimDecodeOutcome::Elided {
            tokens,
            chars: scan.total_chars,
            fp: scan.fp,
        });
    }

    scratch.clear();
    if scratch.capacity() < L2_SCRATCH_BASE_CAP {
        scratch.reserve(L2_SCRATCH_BASE_CAP - scratch.capacity());
    }
    let (mut tile_pos, mut total_chars, mut total_dec_bytes) = (0usize, 0usize, 0usize);
    let (mut has_escapes, mut saw_non_ws) = (false, false);
    let InlineBpe { tok, memo, cache } = bpe;
    let mut stream_bpe = StreamingBpe {
        tok,
        memo,
        tokens: 0,
        next_probe: L2_BPE_INITIAL_PROBE_BYTES,
    };
    let mut fp = StreamingTextFingerprinter::new();
    while tile_pos < raw.len() {
        let tile_end = find_next_escaped_char_boundary(raw, tile_pos, tile_pos + L2_RAW_TILE_BYTES);
        let prev_len = scratch.len();
        let mode = TileUnescapeMode::VerbatimProbe {
            saw_non_ws: &mut saw_non_ws,
            reject_lt: require_no_lt,
        };
        let Some(tile_chars) =
            unescape_tile_into(&raw[tile_pos..tile_end], scratch, &mut has_escapes, mode)?
        else {
            scratch.clear();
            return fallback_verbatim_decode(
                raw,
                InlineBpe {
                    tok,
                    memo: stream_bpe.memo,
                    cache,
                },
            );
        };
        let added = &scratch.as_bytes()[prev_len..];
        fp.update(added);
        total_dec_bytes += added.len();
        total_chars += tile_chars;
        tile_pos = tile_end;
        let mut cursor = 0usize;
        stream_bpe.drain(scratch, &mut cursor);
        if cursor > 0 {
            scratch.drain(..cursor);
        }
    }
    let tokens = stream_bpe.finish(scratch, 0);
    scratch.clear();
    if scratch.capacity() > 1024 * 1024 {
        scratch.shrink_to(STREAM_BPE_WINDOW_BYTES * 2);
    }
    if !saw_non_ws {
        return fallback_verbatim_decode(raw, InlineBpe { tok, memo, cache });
    }
    if let Some((c, _)) = cache {
        c.record_bypass(total_dec_bytes);
    }
    Ok(VerbatimDecodeOutcome::Elided {
        tokens,
        chars: total_chars,
        fp: fp.finish(),
    })
}

/// Unescapes a pre-sliced escaped JSON chunk into `out` using single-pass chunk-level control-byte
/// and UTF-8 validation (eliminating per-segment checks on escape-dense strings).
pub(crate) fn unescape_raw_chunk_into(raw_slice: &[u8], out: &mut String) -> FastResult<()> {
    out.clear();
    let mut has_esc = false;
    unescape_tile_into(raw_slice, out, &mut has_esc, TileUnescapeMode::Full)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_next_escaped_char_boundary_exact_for_every_byte_offset() {
        let sample = concat!(
            r#"a\\b\\\nc\\u0041\u000a\uD83D\uDE80"#,
            "中文🚀",
            r#"\n\n\n\n\\\\\\\\\\\\tail"#
        );
        let raw = sample.as_bytes();
        let full = decode_and_validate_bytes(raw, None, FingerprintMode::Skip)
            .expect("valid json")
            .text;
        for target in 1..raw.len() {
            let cut = find_next_escaped_char_boundary(raw, 0, target);
            assert!(cut >= target && cut <= raw.len());
            let l = decode_and_validate_bytes(&raw[..cut], None, FingerprintMode::Skip)
                .expect("left")
                .text;
            let r = decode_and_validate_bytes(&raw[cut..], None, FingerprintMode::Skip)
                .expect("right")
                .text;
            assert_eq!(format!("{l}{r}"), full, "mismatch at {target}->{cut}");
        }
    }
}
