//! Single-pass raw Base64/Data-URI inspection, media elision, and parallel Data-URI pre-wrapping.
//!
//! Pairs with [`crate::json_ingress::fast_json_media_targets`] to validate, elide, or pre-wrap
//! `>= 64 KiB` inline media payloads on worker threads without main-thread secondary copies.

use super::fast_json_swar::{
    BackslashPolicy, FastJsonError, FastResult, validate_unescaped_l2_tiles,
};
use super::precomputed::{
    DEFERRED_TEXT_MIN_BYTES, DecodedSpanPayload, RawSpanSlice, SafeMediaPolicy, SpanResolveEnv,
    trim_raw_ascii_bounds,
};
use crate::media::elide_dom::{BAD_PREFIX, DU_PREFIX, ELIDE_MIN_RAW_BYTES, RAW_PREFIX};
use crate::media::part_resolvers::sniff_raw_image_magic_mime;
use crate::media::source::{
    Base64Measure, DATA_URI_HEADER_RE, build_b64_lut, is_allowed_media_mime,
    validate_and_measure_b64_with_lut,
};
use crate::types::json_util::prefix_window;
use crate::types::media_scope::PrevalidatedMedia;
use crate::types::{MAX_INLINE_MEDIA_PREVIEW_BYTES, MediaType};

const MAX_DATA_URI_HEADER_BYTES: usize = 128;
const HEADER_SNIPPET_JPEG_B64_CHARS: usize = 65_536;
const HEADER_SNIPPET_FAST_IMAGE_B64_CHARS: usize = 128;
const HEADER_SNIPPET_RAW_NON_IMAGE_CHARS: usize = 16;

const RAW_JSON_B64_LUT: [u8; 256] = build_b64_lut(false);

/// Outcome of single-pass parallel media-span inspection on raw JSON string bytes.
pub(super) enum RawMediaInspection {
    /// Elided compact token replacing the DOM string (`SummaryOnly` or `Full` `> 2 MiB` decoded).
    Elided(String),
    /// Pre-wrapped `Full`-mode `<= 2 MiB` Data-URI materialized once in parallel from raw Base64.
    PrewrappedDataUri {
        uri: String,
        meta: PrevalidatedMedia,
    },
    /// Valid pure-ASCII unescaped `<= 2 MiB` (or sub-`ELIDE_MIN_RAW_BYTES`) Base64/Data-URI whose
    /// original DOM string is preserved verbatim while skipping redundant BPE and serial re-scans.
    Prevalidated(PrevalidatedMedia),
}

pub(super) fn try_resolve_raw_media(
    span: RawSpanSlice,
    raw: &[u8],
    env: SpanResolveEnv<'_>,
) -> Option<FastResult<DecodedSpanPayload>> {
    if env.tag == 0
        || !span.in_media_key
        || span.media_policy == SafeMediaPolicy::PlainText
        || raw.len() < DEFERRED_TEXT_MIN_BYTES
    {
        return None;
    }
    let track_media = span.media_policy != SafeMediaPolicy::Untrusted;
    let stream_raw = track_media && env.stream_full_spans && !env.summary_only;
    let inspected = match inspect_raw_media_bytes(
        raw,
        env.tag,
        env.summary_only,
        stream_raw,
        span.media_policy,
    )? {
        Ok(ins) => ins,
        Err(e) => return Some(Err(e)),
    };
    Some(match inspected {
        RawMediaInspection::Elided(token) => Ok(DecodedSpanPayload::ElidedMedia(token)),
        RawMediaInspection::PrewrappedDataUri { uri, meta } => {
            if track_media {
                let body_start = match &meta {
                    PrevalidatedMedia::DataUri { body_start, .. }
                    | PrevalidatedMedia::PrewrappedRawBase64 { body_start, .. } => *body_start,
                    PrevalidatedMedia::RawBase64 { .. } => 0,
                };
                let header_b64: Box<str> =
                    prefix_window(&uri, body_start, HEADER_SNIPPET_JPEG_B64_CHARS).into();
                Ok(DecodedSpanPayload::PrevalidatedMedia {
                    original_chars: raw.len(),
                    header_b64,
                    meta,
                    carrier: uri,
                })
            } else {
                Ok(DecodedSpanPayload::UntrackedText(uri))
            }
        }
        RawMediaInspection::Prevalidated(meta) => {
            if stream_raw {
                let (lead, end) = trim_raw_ascii_bounds(raw);
                let Ok(trimmed) = std::str::from_utf8(&raw[lead..end]) else {
                    return Some(Err(FastJsonError::InvalidUtf8));
                };
                let body_start = match &meta {
                    PrevalidatedMedia::DataUri { body_start, .. }
                    | PrevalidatedMedia::PrewrappedRawBase64 { body_start, .. } => *body_start,
                    PrevalidatedMedia::RawBase64 { .. } => 0,
                };
                let header_b64: Box<str> =
                    prefix_window(trimmed, body_start, HEADER_SNIPPET_JPEG_B64_CHARS).into();
                Ok(DecodedSpanPayload::StreamedMedia {
                    original_chars: raw.len(),
                    header_b64,
                    meta,
                    trimmed_range: (span.start + lead, span.start + end),
                })
            } else {
                match std::str::from_utf8(raw) {
                    Ok(s) if track_media => {
                        let trimmed = s.trim();
                        let body_start = match &meta {
                            PrevalidatedMedia::DataUri { body_start, .. }
                            | PrevalidatedMedia::PrewrappedRawBase64 { body_start, .. } => {
                                *body_start
                            }
                            PrevalidatedMedia::RawBase64 { .. } => 0,
                        };
                        let header_b64: Box<str> =
                            prefix_window(trimmed, body_start, HEADER_SNIPPET_JPEG_B64_CHARS)
                                .into();
                        Ok(DecodedSpanPayload::PrevalidatedMedia {
                            original_chars: raw.len(),
                            header_b64,
                            meta,
                            carrier: s.to_owned(),
                        })
                    }
                    Ok(s) => Ok(DecodedSpanPayload::UntrackedText(s.to_owned())),
                    Err(_) => Err(FastJsonError::InvalidUtf8),
                }
            }
        }
    })
}

#[inline]
fn validate_and_measure_raw_json_b64(slice: &[u8]) -> Base64Measure {
    validate_and_measure_b64_with_lut(slice, &RAW_JSON_B64_LUT)
}

#[inline]
const fn should_elide_media(trimmed_len: usize, size_bytes: usize, summary_only: bool) -> bool {
    summary_only
        || (trimmed_len >= ELIDE_MIN_RAW_BYTES && size_bytes > MAX_INLINE_MEDIA_PREVIEW_BYTES)
}

fn inspect_data_uri_bytes(
    raw_bytes: &[u8],
    lead: usize,
    end: usize,
    tag: u64,
    summary_only: bool,
    policy: SafeMediaPolicy,
) -> Option<FastResult<RawMediaInspection>> {
    let trail = raw_bytes.len() - end;
    let trimmed = &raw_bytes[lead..end];
    let search_end = trimmed.len().min(MAX_DATA_URI_HEADER_BYTES);
    let parsed_header = memchr::memchr(b',', &trimmed[5..search_end]).and_then(|rel| {
        let comma = 5 + rel;
        let header_raw = &trimmed[..comma];
        if header_raw
            .iter()
            .any(|&b| !(0x20..0x80).contains(&b) || b == b'\\')
        {
            return None;
        }
        let header_str = std::str::from_utf8(header_raw).ok()?;
        let caps = DATA_URI_HEADER_RE.captures(header_str)?;
        Some((caps.get(1)?.as_str().to_ascii_lowercase(), comma + 1))
    });

    let mut verified_trimmed_prefix = 0usize;
    if let Some((ref mime, body_start)) = parsed_header {
        let body = &trimmed[body_start..];
        match validate_and_measure_raw_json_b64(body) {
            Base64Measure::Valid {
                decoded_bytes: size_bytes,
            } => {
                if !should_elide_media(trimmed.len(), size_bytes, summary_only) {
                    return Some(Ok(RawMediaInspection::Prevalidated(
                        PrevalidatedMedia::DataUri {
                            mime: mime.clone(),
                            body_start,
                            size_bytes,
                        },
                    )));
                }
                let keep_chars = if matches!(mime.as_str(), "image/jpeg" | "image/jpg") {
                    HEADER_SNIPPET_JPEG_B64_CHARS
                } else if is_allowed_media_mime(mime, MediaType::Image) {
                    HEADER_SNIPPET_FAST_IMAGE_B64_CHARS
                } else {
                    0
                };
                let header = std::str::from_utf8(&body[..body.len().min(keep_chars)]).ok()?;
                let char_count = raw_bytes.len();
                return Some(Ok(RawMediaInspection::Elided(format!(
                    "{DU_PREFIX}{tag:016x}\0{mime}\0{size_bytes}\0{char_count}\0{header}"
                ))));
            }
            Base64Measure::Invalid {
                verified_prefix_bytes,
            } => verified_trimmed_prefix = body_start + verified_prefix_bytes,
        }
    }

    if policy.allow_corrupt_elide() && tag != 0 {
        let unverified = &raw_bytes[lead + verified_trimmed_prefix..end];
        let rem_chars = match validate_unescaped_l2_tiles(unverified, BackslashPolicy::Reject) {
            Ok(Some(c)) => c,
            Ok(None) => return None,
            Err(e) => return Some(Err(e)),
        };
        let char_count = lead + verified_trimmed_prefix + rem_chars + trail;
        let mime_str = parsed_header.as_ref().map_or("", |(m, _)| m.as_str());
        return Some(Ok(RawMediaInspection::Elided(format!(
            "{BAD_PREFIX}{tag:016x}\0{mime_str}\0{char_count}"
        ))));
    }
    None
}

/// Validates and elides, pre-wraps, or pre-validates an unescaped inline Base64/Data-URI slice in one pass.
pub(crate) fn inspect_raw_media_bytes(
    raw_bytes: &[u8],
    tag: u64,
    summary_only: bool,
    stream_raw: bool,
    policy: SafeMediaPolicy,
) -> Option<FastResult<RawMediaInspection>> {
    let (lead, end) = trim_raw_ascii_bounds(raw_bytes);
    let trimmed = &raw_bytes[lead..end];
    if trimmed.len() < DEFERRED_TEXT_MIN_BYTES {
        return None;
    }

    if trimmed
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"data:"))
    {
        return inspect_data_uri_bytes(raw_bytes, lead, end, tag, summary_only, policy);
    }

    if trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"))
        || trimmed
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"https://"))
    {
        return None;
    }

    let size_bytes = validate_and_measure_raw_json_b64(trimmed).decoded_bytes()?;
    if !should_elide_media(trimmed.len(), size_bytes, summary_only) {
        if !summary_only
            && size_bytes <= MAX_INLINE_MEDIA_PREVIEW_BYTES
            && let SafeMediaPolicy::PrewrapRawBase64 {
                explicit_mime,
                sniff_image_magic,
            } = policy
            && let Some(mime) = explicit_mime.or_else(|| {
                sniff_image_magic
                    .then(|| sniff_raw_image_magic_mime(trimmed))
                    .flatten()
            })
        {
            if stream_raw {
                return Some(Ok(RawMediaInspection::Prevalidated(
                    PrevalidatedMedia::PrewrappedRawBase64 {
                        mime: mime.to_string(),
                        body_start: 0,
                        size_bytes,
                    },
                )));
            }
            let trimmed_str = std::str::from_utf8(trimmed).ok()?;
            let body_start = "data:;base64,".len() + mime.len();
            let mut uri = String::with_capacity(body_start + trimmed_str.len());
            uri.push_str("data:");
            uri.push_str(mime);
            uri.push_str(";base64,");
            uri.push_str(trimmed_str);
            return Some(Ok(RawMediaInspection::PrewrappedDataUri {
                uri,
                meta: PrevalidatedMedia::PrewrappedRawBase64 {
                    mime: mime.to_string(),
                    body_start,
                    size_bytes,
                },
            }));
        }
        return Some(Ok(RawMediaInspection::Prevalidated(
            PrevalidatedMedia::RawBase64 { size_bytes },
        )));
    }
    let keep_chars = if trimmed.starts_with(b"/9j/") {
        HEADER_SNIPPET_JPEG_B64_CHARS
    } else if trimmed.starts_with(b"iVBORw0KGgo")
        || trimmed.starts_with(b"R0lGOD")
        || trimmed.starts_with(b"UklGR")
        || trimmed.starts_with(b"Qk")
    {
        HEADER_SNIPPET_FAST_IMAGE_B64_CHARS
    } else {
        HEADER_SNIPPET_RAW_NON_IMAGE_CHARS
    };
    let header = std::str::from_utf8(&trimmed[..trimmed.len().min(keep_chars)]).ok()?;
    let char_count = raw_bytes.len();
    Some(Ok(RawMediaInspection::Elided(format!(
        "{RAW_PREFIX}{tag:016x}\0{size_bytes}\0{char_count}\0{header}"
    ))))
}
