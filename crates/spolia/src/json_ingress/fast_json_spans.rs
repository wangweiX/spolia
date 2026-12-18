//! Deferred span classification, parallel single/multi-span decoding, and `span_id`-indexed elision.
//!
//! Resolves `>= 64 KiB` string spans deferred by [`crate::json_ingress::fast_json`] in parallel with
//! zero-double-buffer unescaped fast paths, all-size inline media elision, and L2-resident streaming BPE.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use serde_json::Value;

use super::fast_json_bpe::decode_single_span_parallel;
use super::fast_json_decode::{
    FingerprintMode, InlineBpe, VerbatimDecodeOutcome, decode_and_validate_bytes,
    decode_or_elide_verbatim_bytes,
};
use super::fast_json_media::try_resolve_raw_media;
use super::fast_json_media_targets::classify_safe_media_spans;
use super::fast_json_swar::{
    FastJsonError, FastResult, count_chars_and_validate_only, validate_only_bytes,
};
use super::fast_json_targets::classify_deferred_text_targets;
use super::precomputed::{
    CHR_PREFIX, DEFERRED_ROOT_KEYS, DecodedSpanPayload, DeferredSpan, MED_PREFIX, MURL_PREFIX,
    PrecomputedSpan, PrecomputedTextStats, RawSpanSlice, SafeMediaPolicy, SpanResolveEnv,
    SpanTargetKind, TXT_PREFIX, count_surviving_spans, encode_span_ref, has_raw_data_uri_prefix,
    substitute_resolved_spans,
};
use crate::registry::protocol::{DetectContext, ProtocolDetection};
use crate::tokenizer::bpe::O200kTokenizer;
use crate::tokenizer::bpe_table::PieceMemoCache;

const PARALLEL_UNESCAPE_MIN_BYTES: usize = 384 * 1024;

fn decode_span_item(
    span: RawSpanSlice,
    env: SpanResolveEnv<'_>,
    target: SpanTargetKind,
    bpe: Option<(&O200kTokenizer, &mut PieceMemoCache)>,
    scratch: &mut String,
) -> FastResult<DecodedSpanPayload> {
    let raw = &env.bytes[span.start..span.end];
    if let Some(res) = try_resolve_raw_media(span, raw, env) {
        return res;
    }
    if target == SpanTargetKind::OpaqueCharCount {
        let chars = count_chars_and_validate_only(raw)?;
        return Ok(DecodedSpanPayload::CharCountOnly { chars });
    }
    if (env.summary_only || env.stream_full_spans)
        && let SpanTargetKind::VerbatimSummaryElidable { require_no_lt } = target
        && let Some((tok, memo)) = bpe
    {
        return match decode_or_elide_verbatim_bytes(
            raw,
            InlineBpe {
                tok,
                memo,
                cache: env.inline_token_cache,
            },
            scratch,
            require_no_lt,
        )? {
            VerbatimDecodeOutcome::Elided { tokens, chars, fp } => {
                Ok(DecodedSpanPayload::ElidedSummary { tokens, chars, fp })
            }
            VerbatimDecodeOutcome::Decoded(dec) => Ok(span.finish_decoded_text(
                dec.text,
                dec.has_escapes,
                dec.tokens,
                dec.chars,
                dec.fingerprint,
                true,
            )),
        };
    }
    let tracked = target != SpanTargetKind::Untracked;
    let effective_bpe = if !tracked || (span.in_media_key && has_raw_data_uri_prefix(raw)) {
        None
    } else {
        bpe.map(|(tok, memo)| InlineBpe {
            tok,
            memo,
            cache: env.inline_token_cache,
        })
    };
    let dec = decode_and_validate_bytes(
        raw,
        effective_bpe,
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

fn record_decoded_span(
    stats: &mut PrecomputedTextStats,
    resolved: &mut [String],
    id: usize,
    tag: u64,
    raw_range_opt: Option<(usize, usize)>,
    payload: DecodedSpanPayload,
) {
    let span_id_opt = (tag != 0).then(|| u32::try_from(id).ok()).flatten();
    match payload {
        DecodedSpanPayload::UntrackedText(text) | DecodedSpanPayload::ElidedMedia(text) => {
            resolved[id] = text;
        }
        DecodedSpanPayload::TrackedText {
            text,
            tokens,
            chars,
            fp,
        } => {
            if let Some(span_id) = span_id_opt {
                stats.insert_span(
                    span_id,
                    PrecomputedSpan::FullText {
                        text: Mutex::new(Some(text)),
                        tokens,
                        chars,
                        fp,
                    },
                );
                resolved[id] = encode_span_ref(TXT_PREFIX, tag, span_id);
            } else {
                resolved[id] = text;
            }
        }
        DecodedSpanPayload::ElidedSummary { tokens, chars, fp } => {
            if let Some(span_id) = span_id_opt {
                stats.insert_span(
                    span_id,
                    PrecomputedSpan::ElidedSummary {
                        tokens,
                        chars,
                        fp,
                        raw_range: raw_range_opt,
                    },
                );
                resolved[id] = encode_span_ref(TXT_PREFIX, tag, span_id);
            }
        }
        DecodedSpanPayload::CharCountOnly { chars } => {
            if let Some(span_id) = span_id_opt {
                stats.insert_span(span_id, PrecomputedSpan::CharCount { chars });
                resolved[id] = encode_span_ref(CHR_PREFIX, tag, span_id);
            }
        }
        DecodedSpanPayload::PrevalidatedMedia {
            original_chars,
            header_b64,
            meta,
            carrier,
        } => {
            if let Some(span_id) = span_id_opt {
                stats.insert_span(
                    span_id,
                    PrecomputedSpan::Media {
                        original_chars,
                        header_b64,
                        meta,
                        carrier: Mutex::new(Some(carrier)),
                        raw_range: None,
                        stream_tag: 0,
                    },
                );
                resolved[id] = encode_span_ref(MED_PREFIX, tag, span_id);
            } else {
                resolved[id] = carrier;
            }
        }
        DecodedSpanPayload::StreamedMedia {
            original_chars,
            header_b64,
            meta,
            trimmed_range,
        } => {
            if let Some(span_id) = span_id_opt {
                let carrier_ref = encode_span_ref(MURL_PREFIX, tag, span_id);
                stats.insert_span(
                    span_id,
                    PrecomputedSpan::Media {
                        original_chars,
                        header_b64,
                        meta,
                        carrier: Mutex::new(Some(carrier_ref)),
                        raw_range: Some(trimmed_range),
                        stream_tag: tag,
                    },
                );
                resolved[id] = encode_span_ref(MED_PREFIX, tag, span_id);
            }
        }
    }
}

#[inline]
fn span_raw_range_for(batch: &SpanJobBatch<'_>, id: usize) -> Option<(usize, usize)> {
    if !batch.env.stream_full_spans {
        return None;
    }
    match batch.spans.get(id)? {
        DeferredSpan::Raw { start, end, .. } => Some((*start, *end)),
        DeferredSpan::EscapedLiteral(_) => None,
    }
}

struct SpanJobBatch<'a> {
    spans: &'a [DeferredSpan],
    safe_media: &'a [SafeMediaPolicy],
    targets: &'a [SpanTargetKind],
    env: SpanResolveEnv<'a>,
}

fn decode_worker_job(
    id: usize,
    is_alive: bool,
    batch: &SpanJobBatch<'_>,
    memo: &mut PieceMemoCache,
    scratch: &mut String,
) -> FastResult<Option<DecodedSpanPayload>> {
    let Some(slice) = batch.spans[id].as_raw_slice(batch.safe_media[id]) else {
        return Ok(None);
    };
    if !is_alive {
        validate_only_bytes(&batch.env.bytes[slice.start..slice.end])?;
        return Ok(None);
    }
    let bpe_arg = batch.env.inline_bpe.map(|tok| (tok, memo));
    let entry = decode_span_item(slice, batch.env, batch.targets[id], bpe_arg, scratch)?;
    Ok(Some(entry))
}

fn execute_parallel_span_jobs(
    jobs: &[(usize, bool)],
    batch: &SpanJobBatch<'_>,
    stats: &mut PrecomputedTextStats,
    resolved: &mut [String],
) -> FastResult<()> {
    let slots: Vec<OnceLock<DecodedSpanPayload>> =
        (0..jobs.len()).map(|_| OnceLock::new()).collect();
    let cursor = AtomicUsize::new(0);
    let had_error = AtomicBool::new(false);
    let stage = || {
        let mut memo = PieceMemoCache::new();
        let mut scratch = String::new();
        while !had_error.load(Ordering::Relaxed) {
            let job = cursor.fetch_add(1, Ordering::Relaxed);
            if job >= jobs.len() {
                break;
            }
            let (id, is_alive) = jobs[job];
            match decode_worker_job(id, is_alive, batch, &mut memo, &mut scratch) {
                Ok(Some(entry)) => {
                    let _ = slots[job].set(entry);
                }
                Ok(None) => {}
                Err(_) => {
                    had_error.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }
    };
    batch
        .env
        .executor
        .execute(batch.env.max_threads.min(jobs.len()), &stage);
    if had_error.load(Ordering::Relaxed) {
        return Err(FastJsonError::Syntax);
    }
    for (job, slot) in slots.into_iter().enumerate() {
        let (id, is_alive) = jobs[job];
        if is_alive {
            let entry = slot.into_inner().ok_or(FastJsonError::Syntax)?;
            let range = span_raw_range_for(batch, id);
            record_decoded_span(stats, resolved, id, batch.env.tag, range, entry);
        }
    }
    Ok(())
}

fn execute_serial_span_jobs(
    jobs: &[(usize, bool)],
    batch: &SpanJobBatch<'_>,
    stats: &mut PrecomputedTextStats,
    resolved: &mut [String],
) -> FastResult<()> {
    let mut memo = PieceMemoCache::new();
    let mut scratch = String::new();
    for &(id, is_alive) in jobs {
        if let Some(entry) = decode_worker_job(id, is_alive, batch, &mut memo, &mut scratch)? {
            let range = span_raw_range_for(batch, id);
            record_decoded_span(stats, resolved, id, batch.env.tag, range, entry);
        }
    }
    Ok(())
}

/// Resolves a built-in protocol directly on the skeleton DOM iff a built-in matches strictly
/// before any external [`crate::registry::protocol::WireProtocol`] is evaluated in priority order.
pub(super) fn resolve_builtin_before_external(
    root: &Value,
    env: SpanResolveEnv<'_>,
) -> Option<&'static str> {
    let map = root.as_object()?;
    let ctx = DetectContext {
        payload: map,
        request_endpoint: env.request_endpoint,
        capability: env.capability,
    };
    for protocol in env.protocols.entries() {
        let builtin_id = protocol.__spolia_builtin_fast_ingress().as_builtin_id()?;
        match protocol.detect(&ctx) {
            ProtocolDetection::Matched => return Some(builtin_id),
            ProtocolDetection::RejectNonDialog { .. } => return None,
            ProtocolDetection::NoMatch => {}
        }
    }
    None
}

fn dispatch_span_jobs(
    raw_jobs: Vec<(usize, bool)>,
    total_raw_bytes: usize,
    total_alive_raw_bytes: usize,
    fuse_bpe: bool,
    batch: &SpanJobBatch<'_>,
    stats: &mut PrecomputedTextStats,
    resolved: &mut [String],
) -> FastResult<()> {
    if batch.env.max_threads <= 1 || total_raw_bytes < PARALLEL_UNESCAPE_MIN_BYTES {
        return execute_serial_span_jobs(&raw_jobs, batch, stats, resolved);
    }
    if raw_jobs.len() == 1 && raw_jobs[0].1 {
        let id = raw_jobs[0].0;
        if let Some(slice) = batch.spans[id].as_raw_slice(batch.safe_media[id]) {
            let entry = decode_single_span_parallel(slice, batch.env, batch.targets[id])?;
            let range = span_raw_range_for(batch, id);
            record_decoded_span(stats, resolved, id, batch.env.tag, range, entry);
        }
        return Ok(());
    }
    let fair_share =
        (total_alive_raw_bytes / batch.env.max_threads.max(1)).max(PARALLEL_UNESCAPE_MIN_BYTES);
    let skew_threshold = fair_share.saturating_mul(2);
    let mut remaining_jobs = Vec::with_capacity(raw_jobs.len());
    for (id, is_alive) in raw_jobs {
        if is_alive && let Some(slice) = batch.spans[id].as_raw_slice(batch.safe_media[id]) {
            let span_len = slice.end - slice.start;
            let should_shard =
                span_len >= PARALLEL_UNESCAPE_MIN_BYTES && (!fuse_bpe || span_len > skew_threshold);
            if should_shard {
                let entry = decode_single_span_parallel(slice, batch.env, batch.targets[id])?;
                let range = span_raw_range_for(batch, id);
                record_decoded_span(stats, resolved, id, batch.env.tag, range, entry);
                continue;
            }
        }
        remaining_jobs.push((id, is_alive));
    }
    if !remaining_jobs.is_empty() {
        execute_parallel_span_jobs(&remaining_jobs, batch, stats, resolved)?;
    }
    Ok(())
}

pub(crate) fn resolve_deferred_spans(
    root: &mut Value,
    spans: Vec<DeferredSpan>,
    env: SpanResolveEnv<'_>,
) -> FastResult<(PrecomputedTextStats, bool)> {
    let scan_all_root_keys = env.protocols.has_external_protocols();
    let mut alive_counts = vec![0u32; spans.len()];
    if let Value::Object(map) = root {
        if scan_all_root_keys {
            for sub in map.values() {
                count_surviving_spans(sub, &mut alive_counts);
            }
        } else {
            for key in DEFERRED_ROOT_KEYS {
                if let Some(sub) = map.get(key) {
                    count_surviving_spans(sub, &mut alive_counts);
                }
            }
        }
    }

    let mut raw_jobs: Vec<(usize, bool)> = Vec::new();
    let mut alive_raw_count = 0usize;
    let mut total_raw_bytes = 0usize;
    let mut total_alive_raw_bytes = 0usize;
    for (id, span) in spans.iter().enumerate() {
        if let DeferredSpan::Raw { start, end, .. } = span {
            let is_alive = alive_counts[id] > 0;
            let len = end - start;
            raw_jobs.push((id, is_alive));
            total_raw_bytes += len;
            if is_alive {
                alive_raw_count += 1;
                total_alive_raw_bytes += len;
            }
        }
    }

    let builtin_protocol_id = resolve_builtin_before_external(root, env);
    let used_elide_scope = builtin_protocol_id.is_some();
    let eff_env = if used_elide_scope {
        env
    } else {
        SpanResolveEnv {
            tag: 0,
            inline_bpe: None,
            inline_token_cache: None,
            summary_only: false,
            stream_full_spans: false,
            ..env
        }
    };

    let mut resolved = vec![String::new(); spans.len()];
    let mut stats = if used_elide_scope {
        PrecomputedTextStats::with_slot_count(spans.len())
    } else {
        PrecomputedTextStats::default()
    };
    let fuse_bpe = eff_env.inline_bpe.is_some()
        && (eff_env.max_threads <= 1 || alive_raw_count >= eff_env.max_threads.max(2));
    let safe_media = if used_elide_scope {
        classify_safe_media_spans(root, &spans, &alive_counts, builtin_protocol_id)
    } else {
        vec![SafeMediaPolicy::Untrusted; spans.len()]
    };
    let targets = if used_elide_scope {
        classify_deferred_text_targets(
            root,
            builtin_protocol_id,
            eff_env,
            &spans,
            &alive_counts,
            &safe_media,
        )
    } else {
        vec![SpanTargetKind::Untracked; spans.len()]
    };

    let batch = SpanJobBatch {
        spans: &spans,
        safe_media: &safe_media,
        targets: &targets,
        env: eff_env,
    };
    dispatch_span_jobs(
        raw_jobs,
        total_raw_bytes,
        total_alive_raw_bytes,
        fuse_bpe,
        &batch,
        &mut stats,
        &mut resolved,
    )?;

    for (id, span) in spans.into_iter().enumerate() {
        if alive_counts[id] > 0
            && let DeferredSpan::EscapedLiteral(lit) = span
        {
            resolved[id] = lit;
        }
    }

    if let Value::Object(map) = root {
        if scan_all_root_keys {
            for sub in map.values_mut() {
                substitute_resolved_spans(sub, &mut resolved);
            }
        } else {
            for key in DEFERRED_ROOT_KEYS {
                if let Some(sub) = map.get_mut(key) {
                    substitute_resolved_spans(sub, &mut resolved);
                }
            }
        }
    }

    Ok((stats, used_elide_scope))
}
