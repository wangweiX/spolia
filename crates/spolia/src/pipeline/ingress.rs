//! Stage-0 raw request body ingress, dual-path DOM parsing, and media binary slot decoding.
//!
//! Isolates byte/UTF-8 size validation, fast-path SIMD DOM parsing with `span_id` precomputed stats,
//! and zero-DOM/fallback media binary extraction behind internal seams consumed by [`crate::Engine`].

use serde_json::Value;

use crate::json_ingress::fast_json::parse_body_dom_fast_bytes;
use crate::json_ingress::fast_json_swar::FastJsonError;
use crate::json_ingress::precomputed::{PrecomputedTextStats, SpanResolveEnv};
use crate::media::binary::decode_inline_base64_slice;
use crate::protocols::stream_media::extract_builtin_media_at_slot_streaming;
use crate::registry::protocol::{DetectContext, JsonObject, ProtocolRegistry, WireProtocol};
use crate::tokenizer::token_cache::TokenizerCacheId;
use crate::tokenizer::{O200kTokenizer, ParallelExecutor, TokenCache};
use crate::tools::json_dom_cap::{BoundedDomError, deserialize_json_str_bounded};
use crate::types::media_scope::MediaElideScope;
use crate::types::{
    AnalysisDetail, CountingMode, MediaBinaryOutcome, MediaBinaryStatus, ResolvedMediaBinary,
    exceeds_utf8_byte_limit,
};

#[derive(Clone, Copy)]
pub(crate) enum RawBody<'a> {
    Str(Option<&'a str>),
    Bytes(Option<&'a [u8]>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BodyDegraded {
    PayloadMissing,
    Oversized,
    Truncated,
}

impl BodyDegraded {
    pub(crate) const fn into_counting_mode(self) -> CountingMode {
        match self {
            Self::PayloadMissing => CountingMode::PayloadMissing,
            Self::Oversized => CountingMode::Oversized,
            Self::Truncated => CountingMode::Truncated,
        }
    }

    pub(crate) const fn into_media_status(self) -> MediaBinaryStatus {
        match self {
            Self::PayloadMissing => MediaBinaryStatus::PayloadMissing,
            Self::Oversized => MediaBinaryStatus::Oversized,
            Self::Truncated => MediaBinaryStatus::Truncated,
        }
    }
}

pub(crate) struct BodyParseOptions<'a> {
    pub(crate) max_body_bytes: usize,
    pub(crate) max_dom_nodes: usize,
    pub(crate) fast_json_ingress: bool,
    pub(crate) uses_builtin_o200k: bool,
    pub(crate) bpe_max_threads: usize,
    pub(crate) parallel_executor: &'a dyn ParallelExecutor,
    pub(crate) token_cache: Option<&'a TokenCache>,
    pub(crate) tokenizer_cache_id: TokenizerCacheId,
    pub(crate) protocols: &'a ProtocolRegistry,
    pub(crate) request_endpoint: Option<&'a str>,
    pub(crate) capability: Option<&'a str>,
    pub(crate) detail: AnalysisDetail,
    pub(crate) stream_full_spans: bool,
}

pub(crate) struct ParsedBody<'a> {
    pub(crate) val: Value,
    pub(crate) elide_scope: MediaElideScope<'static>,
    pub(crate) stats: PrecomputedTextStats,
    pub(crate) validated_bytes: Option<&'a [u8]>,
}

pub(crate) fn validate_raw_body_bytes(
    raw: RawBody<'_>,
    max_body_bytes: usize,
) -> Result<&[u8], BodyDegraded> {
    match raw {
        RawBody::Str(None) | RawBody::Bytes(None) => Err(BodyDegraded::PayloadMissing),
        RawBody::Str(Some(s)) => {
            if s.trim().is_empty() {
                return Err(BodyDegraded::PayloadMissing);
            }
            if exceeds_utf8_byte_limit(s, max_body_bytes) {
                return Err(BodyDegraded::Oversized);
            }
            Ok(s.as_bytes())
        }
        RawBody::Bytes(Some(bytes)) => {
            if bytes.is_empty() {
                return Err(BodyDegraded::PayloadMissing);
            }
            if bytes.len() > max_body_bytes {
                if bytes.iter().all(u8::is_ascii_whitespace) {
                    return Err(BodyDegraded::PayloadMissing);
                }
                return Err(BodyDegraded::Oversized);
            }
            let Some(first_non_ws) = bytes.iter().find(|&&b| !b.is_ascii_whitespace()) else {
                return Err(BodyDegraded::PayloadMissing);
            };
            if *first_non_ws >= 0x80 {
                let s = std::str::from_utf8(bytes).map_err(|_| BodyDegraded::Truncated)?;
                if s.trim().is_empty() {
                    return Err(BodyDegraded::PayloadMissing);
                }
            }
            Ok(bytes)
        }
    }
}

pub(crate) fn validate_raw_body_str(
    raw: RawBody<'_>,
    max_body_bytes: usize,
) -> Result<&str, BodyDegraded> {
    let body_str = match raw {
        RawBody::Str(None) | RawBody::Bytes(None) => return Err(BodyDegraded::PayloadMissing),
        RawBody::Str(Some(s)) => s,
        RawBody::Bytes(Some(bytes)) => {
            if bytes.is_empty() {
                return Err(BodyDegraded::PayloadMissing);
            }
            if bytes.len() > max_body_bytes {
                if bytes.iter().all(u8::is_ascii_whitespace) {
                    return Err(BodyDegraded::PayloadMissing);
                }
                return Err(BodyDegraded::Oversized);
            }
            std::str::from_utf8(bytes).map_err(|_| BodyDegraded::Truncated)?
        }
    };

    if body_str.trim().is_empty() {
        return Err(BodyDegraded::PayloadMissing);
    }
    if exceeds_utf8_byte_limit(body_str, max_body_bytes) {
        return Err(BodyDegraded::Oversized);
    }
    Ok(body_str)
}

pub(crate) fn parse_and_validate_body<'a>(
    raw: RawBody<'a>,
    opts: &BodyParseOptions<'_>,
) -> Result<ParsedBody<'a>, BodyDegraded> {
    let summary_only = opts.detail == AnalysisDetail::SummaryOnly;
    if opts.fast_json_ingress {
        let body_bytes = validate_raw_body_bytes(raw, opts.max_body_bytes)?;
        let scope = MediaElideScope::new(summary_only);
        let inline_bpe = opts
            .uses_builtin_o200k
            .then(O200kTokenizer::builtin_instance)
            .flatten();
        let inline_token_cache = inline_bpe
            .and(opts.token_cache)
            .map(|cache| (cache, opts.tokenizer_cache_id));
        let (val, stats, used_elide_scope) = parse_body_dom_fast_bytes(
            SpanResolveEnv {
                bytes: body_bytes,
                tag: scope.tag,
                max_threads: opts.bpe_max_threads,
                executor: opts.parallel_executor,
                inline_bpe,
                inline_token_cache,
                summary_only,
                stream_full_spans: opts.stream_full_spans && !summary_only,
                protocols: opts.protocols,
                request_endpoint: opts.request_endpoint,
                capability: opts.capability,
            },
            opts.max_dom_nodes,
        )
        .map_err(|err| match err {
            FastJsonError::NodeLimitExceeded => BodyDegraded::Oversized,
            FastJsonError::Syntax
            | FastJsonError::InvalidUtf8
            | FastJsonError::ControlChar
            | FastJsonError::InvalidEscape
            | FastJsonError::DepthExceeded => BodyDegraded::Truncated,
        })?;
        let eff_scope = if used_elide_scope {
            scope
        } else {
            MediaElideScope::NONE
        };
        Ok(ParsedBody {
            val,
            elide_scope: eff_scope,
            stats,
            validated_bytes: used_elide_scope.then_some(body_bytes),
        })
    } else {
        let body_str = validate_raw_body_str(raw, opts.max_body_bytes)?;
        let val =
            deserialize_json_str_bounded(body_str, opts.max_dom_nodes).map_err(
                |err| match err {
                    BoundedDomError::NodeLimitExceeded => BodyDegraded::Oversized,
                    BoundedDomError::Syntax => BodyDegraded::Truncated,
                },
            )?;
        Ok(ParsedBody {
            val,
            elide_scope: MediaElideScope::NONE,
            stats: PrecomputedTextStats::default(),
            validated_bytes: None,
        })
    }
}

fn resolve_dialog_protocol<'a>(
    protocols: &'a ProtocolRegistry,
    parsed_val: &'a Value,
    request_endpoint: Option<&str>,
    capability: Option<&str>,
) -> Option<(&'a JsonObject, &'a dyn WireProtocol)> {
    let root = parsed_val.as_object()?;
    let detect_ctx = DetectContext {
        payload: root,
        request_endpoint,
        capability,
    };
    let protocol = protocols.resolve(&detect_ctx).matched()?;
    Some((root, protocol))
}

pub(crate) fn extract_media_binary_from_raw(
    raw_body: RawBody<'_>,
    slot: i64,
    request_endpoint: Option<&str>,
    max_body_bytes: usize,
    max_dom_nodes: usize,
    protocols: &ProtocolRegistry,
) -> MediaBinaryOutcome {
    let status_only = |status| MediaBinaryOutcome {
        status,
        media: None,
    };
    let Ok(target_slot) = usize::try_from(slot) else {
        return status_only(MediaBinaryStatus::NotFound);
    };

    if protocols.is_builtin_only() {
        let body_bytes = match validate_raw_body_bytes(raw_body, max_body_bytes) {
            Ok(b) => b,
            Err(degraded) => return status_only(degraded.into_media_status()),
        };
        let hit = match extract_builtin_media_at_slot_streaming(
            body_bytes,
            target_slot,
            request_endpoint,
        ) {
            Ok(Some(hit)) => hit,
            Ok(None) => return status_only(MediaBinaryStatus::NotFound),
            Err(status) => return status_only(status),
        };
        let Some(decoded) = decode_inline_base64_slice(hit.b64_carrier.as_ref(), hit.b64_offset)
        else {
            return status_only(MediaBinaryStatus::Corrupted);
        };
        return MediaBinaryOutcome {
            status: MediaBinaryStatus::Ok,
            media: Some(ResolvedMediaBinary {
                slot: target_slot,
                media_type: hit.media_type,
                mime_type: hit.mime_type,
                data: decoded,
            }),
        };
    }

    let body_str = match validate_raw_body_str(raw_body, max_body_bytes) {
        Ok(s) => s,
        Err(degraded) => return status_only(degraded.into_media_status()),
    };

    let parsed_val = match deserialize_json_str_bounded(body_str, max_dom_nodes) {
        Ok(val) => val,
        Err(BoundedDomError::NodeLimitExceeded) => {
            return status_only(MediaBinaryStatus::Oversized);
        }
        Err(BoundedDomError::Syntax) => return status_only(MediaBinaryStatus::Truncated),
    };

    let Some((root, protocol)) =
        resolve_dialog_protocol(protocols, &parsed_val, request_endpoint, None)
    else {
        return status_only(MediaBinaryStatus::Unsupported);
    };

    let Some(source) = protocol.find_inline_media_at_slot(root, target_slot) else {
        return status_only(MediaBinaryStatus::NotFound);
    };
    let (Some(carrier), Some(mime_type)) = (source.b64_carrier.as_deref(), source.mime_type) else {
        return status_only(MediaBinaryStatus::Corrupted);
    };
    let Some(decoded) = decode_inline_base64_slice(carrier, source.b64_offset) else {
        return status_only(MediaBinaryStatus::Corrupted);
    };
    MediaBinaryOutcome {
        status: MediaBinaryStatus::Ok,
        media: Some(ResolvedMediaBinary {
            slot: target_slot,
            media_type: source.media_type,
            mime_type,
            data: decoded,
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::json_ingress::precomputed::PrecomputedSpan;
    use crate::tokenizer::{ChunkTokenBatch, TokenCounter};
    use crate::types::{ChunkBody, ExtractedChunk, TextFingerprint};

    #[test]
    fn validate_raw_body_enforces_missing_oversized_and_utf8_boundaries() {
        assert_eq!(
            validate_raw_body_bytes(RawBody::Bytes(None), 16),
            Err(BodyDegraded::PayloadMissing)
        );
        assert_eq!(
            validate_raw_body_bytes(RawBody::Bytes(Some(b"     ")), 3),
            Err(BodyDegraded::PayloadMissing)
        );
        assert_eq!(
            validate_raw_body_bytes(RawBody::Bytes(Some("\u{3000}".as_bytes())), 16),
            Err(BodyDegraded::PayloadMissing)
        );
        assert_eq!(
            validate_raw_body_bytes(RawBody::Bytes(Some(&[0xFF, 0xFE])), 16),
            Err(BodyDegraded::Truncated)
        );
        assert_eq!(
            validate_raw_body_bytes(RawBody::Bytes(Some(b"{\"a\":1}")), 4),
            Err(BodyDegraded::Oversized)
        );
        assert_eq!(
            validate_raw_body_str(RawBody::Bytes(Some(b"   ")), 2),
            Err(BodyDegraded::PayloadMissing)
        );
        assert_eq!(validate_raw_body_str(RawBody::Str(Some("{}")), 2), Ok("{}"));
    }

    struct RecordingCounter {
        seen: Mutex<Vec<String>>,
    }

    impl TokenCounter for RecordingCounter {
        fn count_tokens(&self, text: &str) -> u64 {
            if let Ok(mut guard) = self.seen.lock() {
                guard.push(text.to_string());
            }
            text.len() as u64
        }

        fn count_tokens_batch(&self, texts: &[&str]) -> Vec<u64> {
            texts.iter().map(|t| self.count_tokens(t)).collect()
        }
    }

    #[test]
    fn chunk_token_batch_resolve_scoped_serves_elided_and_span_id_hits_and_batches_misses() {
        let mut stats = PrecomputedTextStats::with_slot_count(1);
        stats.insert_span(
            0,
            PrecomputedSpan::FullText {
                text: Mutex::new(None),
                tokens: Some(4242),
                chars: 70_000,
                fp: None,
            },
        );
        let scope = MediaElideScope::new(false);
        let scoped = scope.with_precomputed(&stats);

        let mut chunks = vec![
            ExtractedChunk {
                content: ChunkBody::Text("alpha".into()),
                ..ExtractedChunk::default()
            },
            ExtractedChunk {
                content: ChunkBody::Text("hit".into()),
                precomputed_span_id: Some(0),
                ..ExtractedChunk::default()
            },
            ExtractedChunk {
                content: ChunkBody::ElidedSummary {
                    tokens: 9001,
                    chars: 70_000,
                    fp: TextFingerprint::default(),
                },
                ..ExtractedChunk::default()
            },
            ExtractedChunk {
                content: ChunkBody::Text("omega!".into()),
                ..ExtractedChunk::default()
            },
        ];
        let mut batch = ChunkTokenBatch::new();
        for idx in 0..chunks.len() {
            batch.push_content(idx, 0, 0, 0);
        }

        let inner = RecordingCounter {
            seen: Mutex::new(Vec::new()),
        };
        batch.resolve_scoped(&mut chunks, &inner, scoped);
        let raw_tokens: Vec<u64> = chunks.iter().map(|c| c.raw_tokens).collect();
        assert_eq!(raw_tokens, vec![5, 4242, 9001, 6]);
        let seen = inner.seen.lock().expect("lock succeeds");
        assert_eq!(*seen, vec!["alpha".to_string(), "omega!".to_string()]);
    }
}
