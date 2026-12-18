//! Exact raw-byte `BPE_ENCODE_CHUNK_CHARS` chunk indexing and parallel L2-scratch escaped BPE.
//!
//! Eliminates 256–512 MiB full-string heap allocations for single-span and few-span escaped JSON
//! strings in `SummaryOnly` mode while preserving 100% bit-for-bit token parity with `O200kTokenizer`.

use super::fast_json_bpe_par::{
    PARALLEL_ESCAPED_MIN_BYTES, count_escaped_verbatim_parallel_staged,
    decode_and_count_escaped_parallel_staged,
};
use super::fast_json_bpe_stitch::HALF_CHUNK_CHARS;
use super::fast_json_decode::{
    FingerprintMode, decode_and_validate_bytes, unescape_raw_chunk_into,
};
use super::fast_json_media::try_resolve_raw_media;
use super::fast_json_swar::{
    FastJsonError, FastResult, check_no_ctrl_and_count_utf8_chars, count_chars_and_validate_only,
    decode_escape_at,
};
use super::fast_json_unescaped_par::try_decode_unescaped_span_parallel;
use super::precomputed::{
    DecodedSpanPayload, InlineTokenCache, RawSpanSlice, SpanResolveEnv, SpanTargetKind,
    has_raw_data_uri_prefix,
};
use super::text_fingerprint::StreamingTextFingerprinter;
use crate::tokenizer::bpe::{BPE_ENCODE_CHUNK_CHARS, O200kTokenizer};
use crate::tokenizer::bpe_chunks::advance_n_utf8_chars_bytes;
use crate::tokenizer::bpe_table::PieceMemoCache;
use crate::tokenizer::executor::ParallelExecutor;
use crate::types::TextFingerprint;

pub(crate) struct IndexedRawChunks {
    pub(crate) chunks: Vec<(usize, usize)>,
    pub(crate) total_chars: usize,
}

/// Indexes raw escaped JSON bytes into `(raw_start, raw_end)` slices whose decoded forms match
/// `bpe_chunks::unicode_chunks` bit-for-bit in one forward pass without allocating text.
///
/// Returns `Ok(None)` when the span is all-whitespace or contains `'<'` under `require_no_lt`.
pub(crate) fn index_escaped_bpe_raw_chunks(
    raw: &[u8],
    require_no_lt: bool,
) -> FastResult<Option<IndexedRawChunks>> {
    if require_no_lt && memchr::memchr(b'<', raw).is_some() {
        return Ok(None);
    }

    let mut chunks = Vec::with_capacity(raw.len().div_ceil(BPE_ENCODE_CHUNK_CHARS).max(1));
    let mut chunk_start = 0usize;
    let mut chunk_chars = 0usize;
    let mut pending_nl: Option<(usize, usize)> = None;
    let mut valid_nl_cut: Option<(usize, usize)> = None;
    let mut total_chars = 0usize;
    let mut saw_non_ws = false;

    let emit_cut = |chunks: &mut Vec<(usize, usize)>,
                    chunk_start: &mut usize,
                    chunk_chars: &mut usize,
                    valid_nl_cut: &mut Option<(usize, usize)>,
                    limit_raw: usize| {
        if let Some((cut_raw, nl_idx)) = valid_nl_cut.take() {
            chunks.push((*chunk_start, cut_raw));
            *chunk_start = cut_raw;
            *chunk_chars = BPE_ENCODE_CHUNK_CHARS - (nl_idx + 1);
        } else {
            chunks.push((*chunk_start, limit_raw));
            *chunk_start = limit_raw;
            *chunk_chars = 0;
        }
    };

    let mut pos = 0usize;
    loop {
        let bs_opt = memchr::memchr(b'\\', &raw[pos..]).map(|rel| pos + rel);
        let seg_end = bs_opt.unwrap_or(raw.len());

        if seg_end > pos {
            let seg = &raw[pos..seg_end];
            let seg_chars = check_no_ctrl_and_count_utf8_chars(seg)?;
            total_chars += seg_chars;
            if !saw_non_ws {
                if seg.iter().any(|&b| b > b' ' && b < 0x80) {
                    saw_non_ws = true;
                } else if seg.iter().any(|&b| b >= 0x80) {
                    let s = std::str::from_utf8(seg).map_err(|_| FastJsonError::InvalidUtf8)?;
                    if !s.trim().is_empty() {
                        saw_non_ws = true;
                    }
                }
            }
            if let Some((after_nl_raw, nl_idx)) = pending_nl.take() {
                valid_nl_cut = (seg[0] != b' ').then_some((after_nl_raw, nl_idx));
            }
            let mut seg_pos = pos;
            let mut rem_chars = seg_chars;
            while chunk_chars + rem_chars > BPE_ENCODE_CHUNK_CHARS {
                let need = BPE_ENCODE_CHUNK_CHARS - chunk_chars;
                let rel_byte = advance_n_utf8_chars_bytes(&raw[seg_pos..seg_end], need)
                    .ok_or(FastJsonError::Syntax)?;
                let limit_raw = seg_pos + rel_byte;
                emit_cut(
                    &mut chunks,
                    &mut chunk_start,
                    &mut chunk_chars,
                    &mut valid_nl_cut,
                    limit_raw,
                );
                seg_pos = limit_raw;
                rem_chars -= need;
            }
            chunk_chars += rem_chars;
        }

        let Some(bs) = bs_opt else {
            break;
        };

        let (ch, next_pos) = decode_escape_at(raw, bs + 1)?;
        if require_no_lt && ch == '<' {
            return Ok(None);
        }
        if !saw_non_ws && !ch.is_whitespace() {
            saw_non_ws = true;
        }
        if let Some((after_nl_raw, nl_idx)) = pending_nl.take() {
            valid_nl_cut =
                (!matches!(ch, ' ' | '\t' | '\r' | '\n')).then_some((after_nl_raw, nl_idx));
        }
        if chunk_chars == BPE_ENCODE_CHUNK_CHARS {
            emit_cut(
                &mut chunks,
                &mut chunk_start,
                &mut chunk_chars,
                &mut valid_nl_cut,
                bs,
            );
        }
        if ch == '\n' && chunk_chars >= HALF_CHUNK_CHARS {
            valid_nl_cut = None;
            pending_nl = Some((next_pos, chunk_chars));
        }
        chunk_chars += 1;
        total_chars += 1;
        pos = next_pos;
    }

    if !saw_non_ws {
        return Ok(None);
    }
    if chunk_start < raw.len() {
        chunks.push((chunk_start, raw.len()));
    }
    Ok(Some(IndexedRawChunks {
        chunks,
        total_chars,
    }))
}

fn count_escaped_verbatim_parallel(
    raw: &[u8],
    tok: &O200kTokenizer,
    max_threads: usize,
    executor: &dyn ParallelExecutor,
    require_no_lt: bool,
    token_cache: InlineTokenCache<'_>,
) -> FastResult<Option<(u64, usize, TextFingerprint)>> {
    if max_threads > 1 {
        return count_escaped_verbatim_parallel_staged(
            raw,
            tok,
            max_threads,
            executor,
            require_no_lt,
            token_cache,
        );
    }
    let Some(IndexedRawChunks {
        chunks: raw_chunks,
        total_chars,
    }) = index_escaped_bpe_raw_chunks(raw, require_no_lt)?
    else {
        return Ok(None);
    };
    let mut scratch = String::with_capacity(BPE_ENCODE_CHUNK_CHARS + 4096);
    let mut fp = StreamingTextFingerprinter::new();
    if let Some((cache, tok_id)) = token_cache.filter(|(c, _)| c.is_eligible_len(raw.len())) {
        let mut total_dec_bytes = 0usize;
        for &(s, e) in &raw_chunks {
            unescape_raw_chunk_into(&raw[s..e], &mut scratch)?;
            total_dec_bytes += scratch.len();
            fp.update(scratch.as_bytes());
        }
        let (fp_val, d16) = fp.finish_with_digest();
        if let Some(hit) = cache.get_by_digest(tok_id, total_dec_bytes, d16) {
            return Ok(Some((hit, total_chars, fp_val)));
        }
        let mut memo = PieceMemoCache::new();
        let mut total_tokens = 0u64;
        for &(s, e) in &raw_chunks {
            unescape_raw_chunk_into(&raw[s..e], &mut scratch)?;
            total_tokens += tok.count_piece_tokens_memo(&scratch, &mut memo);
        }
        cache.insert_by_digest(tok_id, total_dec_bytes, d16, total_tokens);
        return Ok(Some((total_tokens, total_chars, fp_val)));
    }
    let mut memo = PieceMemoCache::new();
    let mut total_tokens = 0u64;
    let mut total_dec_bytes = 0usize;
    for &(s, e) in &raw_chunks {
        unescape_raw_chunk_into(&raw[s..e], &mut scratch)?;
        total_dec_bytes += scratch.len();
        fp.update(scratch.as_bytes());
        total_tokens += tok.count_piece_tokens_memo(&scratch, &mut memo);
    }
    if let Some((c, _)) = token_cache {
        c.record_bypass(total_dec_bytes);
    }
    Ok(Some((total_tokens, total_chars, fp.finish())))
}

/// Decodes or zero-alloc-elides a single large deferred JSON string span across `env.max_threads`.
pub(crate) fn decode_single_span_parallel(
    span: RawSpanSlice,
    env: SpanResolveEnv<'_>,
    target: SpanTargetKind,
) -> FastResult<DecodedSpanPayload> {
    let raw = &env.bytes[span.start..span.end];
    if let Some(res) = try_resolve_raw_media(span, raw, env) {
        return res;
    }
    if target == SpanTargetKind::OpaqueCharCount {
        let chars = count_chars_and_validate_only(raw)?;
        return Ok(DecodedSpanPayload::CharCountOnly { chars });
    }
    if let Some(payload) = try_decode_unescaped_span_parallel(span, env, target)? {
        return Ok(payload);
    }

    let tracked = target != SpanTargetKind::Untracked;
    if (env.summary_only || env.stream_full_spans)
        && let SpanTargetKind::VerbatimSummaryElidable { require_no_lt } = target
        && let Some(tok) = env.inline_bpe
        && let Some((tokens, total_chars, fp)) = count_escaped_verbatim_parallel(
            raw,
            tok,
            env.max_threads,
            env.executor,
            require_no_lt,
            env.inline_token_cache,
        )?
    {
        return Ok(DecodedSpanPayload::ElidedSummary {
            tokens,
            chars: total_chars,
            fp,
        });
    }

    if env.max_threads > 1 && raw.len() >= PARALLEL_ESCAPED_MIN_BYTES {
        let skip_bpe = !tracked || (span.in_media_key && has_raw_data_uri_prefix(raw));
        let (decoded, tok, total_chars, fp) = decode_and_count_escaped_parallel_staged(
            raw,
            env.inline_bpe.filter(|_| !skip_bpe),
            env.max_threads,
            env.executor,
            tracked && !span.in_media_key,
            env.inline_token_cache.filter(|_| !skip_bpe),
        )?;
        return Ok(span.finish_decoded_text(decoded, true, tok, total_chars, fp, tracked));
    }

    let dec = decode_and_validate_bytes(
        raw,
        None,
        FingerprintMode::when(tracked && !span.in_media_key),
    )?;
    Ok(span.finish_decoded_text(
        dec.text,
        dec.has_escapes,
        dec.tokens,
        dec.chars,
        dec.fingerprint,
        tracked,
    ))
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "embedded-o200k")]
    mod embedded {
        use super::super::super::fast_json_bpe_par::test_stitch_and_count_with_block_size;
        use super::super::super::text_fingerprint::fingerprint_text_str;
        use super::super::*;
        use crate::tokenizer::bpe_chunks::collect_unicode_chunks;
        use crate::tokenizer::executor::ScopedParallelExecutor;

        fn assert_raw_chunks_match_unicode_chunks(raw: &[u8]) {
            let dec = decode_and_validate_bytes(raw, None, FingerprintMode::Compute)
                .expect("valid json string");
            let (decoded, expected_chars) = (dec.text, dec.chars);
            let expected_fp = dec.fingerprint.expect("fp");
            assert_eq!(expected_fp, fingerprint_text_str(&decoded));
            let expected_chunks: Vec<&str> = collect_unicode_chunks(&decoded);
            let IndexedRawChunks {
                chunks: raw_chunks,
                total_chars,
            } = index_escaped_bpe_raw_chunks(raw, false)
                .expect("indexer succeeds")
                .expect("non-whitespace");
            assert_eq!(total_chars, expected_chars);
            assert_eq!(raw_chunks.len(), expected_chunks.len());
            let mut scratch = String::new();
            for ((s, e), exp) in raw_chunks.iter().zip(expected_chunks.iter()) {
                unescape_raw_chunk_into(&raw[*s..*e], &mut scratch).expect("unescape chunk");
                assert_eq!(scratch.as_str(), *exp);
            }
            let tok = O200kTokenizer::from_embedded().expect("o200k");
            let expected_tokens =
                tok.count_tokens_with_executor(&decoded, 4, &ScopedParallelExecutor);
            let (par_tokens, par_chars, par_fp) =
                count_escaped_verbatim_parallel(raw, &tok, 4, &ScopedParallelExecutor, false, None)
                    .expect("parallel count")
                    .expect("elidable");
            assert_eq!(
                (par_chars, par_tokens, par_fp),
                (expected_chars, expected_tokens, expected_fp)
            );
            for mini in [17usize, 64, 8 * 1024] {
                let (stitched, st_tokens, st_fp) = test_stitch_and_count_with_block_size(
                    raw,
                    &tok,
                    &ScopedParallelExecutor,
                    false,
                    mini,
                )
                .expect("staged stitch")
                .expect("non-ws");
                let stitched_ranges: Vec<(usize, usize)> = stitched
                    .chunks
                    .iter()
                    .map(|c| (c.raw_start, c.raw_end))
                    .collect();
                assert_eq!(
                    (
                        stitched.total_chars,
                        stitched.total_decoded_bytes,
                        stitched_ranges,
                    ),
                    (expected_chars, decoded.len(), raw_chunks.clone())
                );
                assert_eq!((st_tokens, st_fp), (expected_tokens, expected_fp));
            }
            let (par_decoded, par_full_tok, par_full_chars, par_full_fp) =
                decode_and_count_escaped_parallel_staged(
                    raw,
                    Some(&tok),
                    4,
                    &ScopedParallelExecutor,
                    true,
                    None,
                )
                .expect("single-buffer parallel full decode + BPE");
            assert_eq!(par_decoded, decoded);
            assert_eq!(par_full_tok, Some(expected_tokens));
            assert_eq!(par_full_chars, expected_chars);
            assert_eq!(par_full_fp, Some(expected_fp));
        }

        #[test]
        fn raw_escaped_chunk_indexer_matches_for_each_unicode_chunk_across_all_boundaries() {
            // 1. Exact boundary lengths around BPE_ENCODE_CHUNK_CHARS (131,071..=131,073) with `\n` at 100k.
            for total in [131_071usize, 131_072, 131_073, 262_144, 262_145] {
                let mut s = "a".repeat(100_000);
                s.push_str(r"\n");
                s.push_str(&"b".repeat(total - 100_001));
                assert_raw_chunks_match_unicode_chunks(s.as_bytes());
            }

            // 2. Last `\n` followed by space supersedes earlier valid `\n` (must force-cut at 131,072).
            let mut superseded = "a".repeat(80_000);
            superseded.push_str(r"\nvalid");
            superseded.push_str(&"c".repeat(10_000));
            superseded.push_str(r"\n invalid");
            superseded.push_str(&"d".repeat(50_000));
            assert_raw_chunks_match_unicode_chunks(superseded.as_bytes());

            // 3. Consecutive `\n\n` followed by non-ws, multi-byte `\u00e9`/`\u4e2d`/`\u000a`, and surrogate pair.
            let mut tricky = "中".repeat(65_536);
            tricky.push_str(r"\u00e9\u4e2d\u000a\n\uD83D\uDE80tail");
            tricky.push_str(&"e".repeat(65_530));
            tricky.push_str(r"\n\n");
            tricky.push_str(&"f".repeat(10));
            assert_raw_chunks_match_unicode_chunks(tricky.as_bytes());

            // 4. Multi-leaf (> 2.2 MiB) escaped span verifies parallel 1 MiB tree SHA-256 + tail error hint.
            let mut multi_leaf = "line \\\"q\\\" 中文\\n".repeat(120_000);
            multi_leaf.push_str(r"\nExit code: 3\n");
            assert_raw_chunks_match_unicode_chunks(multi_leaf.as_bytes());

            let tok = O200kTokenizer::from_embedded().expect("o200k");
            for (raw_s, req_lt) in [
                (r" \t\n\r ".repeat(400), false),
                (
                    format!(r"{}\u003c{}", "abc\\n".repeat(200), "def\\n".repeat(200)),
                    true,
                ),
            ] {
                assert!(
                    test_stitch_and_count_with_block_size(
                        raw_s.as_bytes(),
                        &tok,
                        &ScopedParallelExecutor,
                        req_lt,
                        64,
                    )
                    .expect("staged fallback")
                    .is_none()
                );
            }
        }
    }
}
