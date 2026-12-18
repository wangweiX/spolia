//! Zero-copy Data-URI/HTTP media source validation, MIME whitelisting, and pixel bound extraction.
//!
//! Enforces strict MIME whitelists, zero-copy Base64/Data-URI validation, and safe pixel-bound extraction.

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::Regex;

use crate::media::elide_dom::{
    DeferPreview, ElidedMediaToken, PreviewMode, decide_inline_preview, parse_elided_media_token,
};
use crate::types::json_util::{compile_static_regex, prefix_window};
use crate::types::media_scope::{MediaElideScope, PrevalidatedMedia, ValidatedMediaSource};
use crate::types::{MAX_INLINE_MEDIA_PREVIEW_BYTES, MediaSlotCounter, MediaType};

const HEADER_SNIPPET_B64_CHARS: usize = 65_536;
const MAX_DATA_URI_HEADER_CHARS: usize = 128;

pub(crate) static DATA_URI_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\A(?i)data:([a-zA-Z0-9]+/[a-zA-Z0-9.+-]+);base64\z"));

pub(crate) const ALLOWED_IMAGE_MIMES: [&str; 10] = [
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/gif",
    "image/webp",
    "image/bmp",
    "image/avif",
    "image/x-icon",
    "image/vnd.microsoft.icon",
    "image/tiff",
];

pub(crate) const ALLOWED_AUDIO_MIMES: [&str; 15] = [
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/aac",
    "audio/ogg",
    "audio/opus",
    "audio/flac",
    "audio/webm",
    "audio/pcm",
    "audio/amr",
    "audio/3gpp",
];

pub(crate) const ALLOWED_VIDEO_MIMES: [&str; 8] = [
    "video/mp4",
    "video/webm",
    "video/ogg",
    "video/quicktime",
    "video/x-msvideo",
    "video/x-matroska",
    "video/mpeg",
    "video/3gpp",
];

pub(crate) const ALLOWED_DOCUMENT_MIMES: [&str; 1] = ["application/pdf"];

/// Content part `type` values recognized as image blocks.
pub const IMAGE_CONTENT_PART_TYPES: [&str; 4] =
    ["image_url", "input_image", "image", "computer_screenshot"];

/// Content part `type` values recognized across Chat Completions and Responses APIs.
pub const CONTENT_PART_TYPES: [&str; 17] = [
    "text",
    "input_text",
    "output_text",
    "refusal",
    "logs",
    "image_url",
    "input_image",
    "image",
    "computer_screenshot",
    "input_audio",
    "audio_url",
    "audio",
    "video_url",
    "input_video",
    "video",
    "file",
    "input_file",
];

const ALL_INLINE_MEDIA_TYPES: [MediaType; 4] = [
    MediaType::Image,
    MediaType::Audio,
    MediaType::Video,
    MediaType::Document,
];

const fn allowed_mimes_for(media_type: MediaType) -> &'static [&'static str] {
    match media_type {
        MediaType::Image => &ALLOWED_IMAGE_MIMES,
        MediaType::Audio => &ALLOWED_AUDIO_MIMES,
        MediaType::Video => &ALLOWED_VIDEO_MIMES,
        MediaType::Document => &ALLOWED_DOCUMENT_MIMES,
    }
}

/// Returns the canonical static MIME string if `raw` matches an allowed inline media whitelist.
#[must_use]
pub(crate) fn canonical_allowed_mime(
    raw: &str,
    expected: Option<MediaType>,
) -> Option<&'static str> {
    let trimmed = raw.trim();
    let find_in = |mt| {
        allowed_mimes_for(mt)
            .iter()
            .copied()
            .find(|m| m.eq_ignore_ascii_case(trimmed))
    };
    match expected {
        Some(mt) => find_in(mt),
        None => ALL_INLINE_MEDIA_TYPES.into_iter().find_map(find_in),
    }
}

/// Returns true if `mime` is allowed for `media_type`.
#[must_use]
pub fn is_allowed_media_mime(mime: &str, media_type: MediaType) -> bool {
    allowed_mimes_for(media_type).contains(&mime)
}

/// Returns true if `mime` appears in any inline media whitelist (image, audio, video, or document).
#[must_use]
pub fn is_allowed_inline_mime(mime: &str) -> bool {
    classify_inline_media_type(mime).is_some()
}

/// Maps a lowercased whitelisted inline MIME type to its [`MediaType`].
#[must_use]
pub(crate) fn classify_inline_media_type(mime: &str) -> Option<MediaType> {
    ALL_INLINE_MEDIA_TYPES
        .into_iter()
        .find(|&mt| is_allowed_media_mime(mime, mt))
}

/// Returns true if `text` starts with ASCII `data:` (case-insensitive).
#[must_use]
pub fn has_data_uri_prefix(text: &str) -> bool {
    text.as_bytes()
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"data:"))
}

/// Returns true if `text` starts with ASCII `http://` or `https://` (case-insensitive).
#[must_use]
pub fn has_http_prefix(text: &str) -> bool {
    text.as_bytes()
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"))
        || text
            .as_bytes()
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"https://"))
}

/// Parses `data:<mime>;base64,` without allocating the body, returning `(mime_lower, body_offset)`.
#[must_use]
pub fn split_data_uri_header(text: &str) -> Option<(String, usize)> {
    if !has_data_uri_prefix(text) {
        return None;
    }
    let bytes = text.as_bytes();
    let search_end = bytes.len().min(MAX_DATA_URI_HEADER_CHARS);
    let comma = bytes[5..search_end]
        .iter()
        .position(|&b| b == b',')
        .map(|rel| 5 + rel)?;
    let header_slice = text.get(..comma)?;
    let caps = DATA_URI_HEADER_RE.captures(header_slice)?;
    let mime = caps.get(1)?.as_str().to_ascii_lowercase();
    Some((mime, comma + 1))
}

/// Builds the 256-byte ASCII Base64 classification LUT (`0` = digit/pad, `1` = ignorable ws, `0x80` = invalid).
pub(crate) const fn build_b64_lut(allow_ascii_ctl_ws: bool) -> [u8; 256] {
    let mut table = [0x80u8; 256];
    let mut b = b'A';
    while b <= b'Z' {
        table[b as usize] = 0;
        b += 1;
    }
    let mut b = b'a';
    while b <= b'z' {
        table[b as usize] = 0;
        b += 1;
    }
    let mut b = b'0';
    while b <= b'9' {
        table[b as usize] = 0;
        b += 1;
    }
    table[b'+' as usize] = 0;
    table[b'/' as usize] = 0;
    table[b'=' as usize] = 0;
    table[b' ' as usize] = 1;
    if allow_ascii_ctl_ws {
        table[b'\t' as usize] = 1;
        table[b'\r' as usize] = 1;
        table[b'\n' as usize] = 1;
    }
    table
}

const B64_LUT: [u8; 256] = build_b64_lut(true);

/// Outcome of single-pass LUT-accelerated Base64 validation and decoded-size measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Base64Measure {
    /// Entire slice is valid Base64 with the estimated decoded byte length.
    Valid { decoded_bytes: usize },
    /// Slice encountered a rejected byte after `verified_prefix_bytes` valid leading raw bytes.
    Invalid { verified_prefix_bytes: usize },
}

impl Base64Measure {
    #[inline]
    pub(crate) const fn decoded_bytes(self) -> Option<usize> {
        match self {
            Self::Valid { decoded_bytes } => Some(decoded_bytes),
            Self::Invalid { .. } => None,
        }
    }
}

/// Single-pass 16-byte unrolled Base64 validator parameterized by an ASCII classification LUT
/// (`0` = Base64 digit/pad, `1` = ignorable whitespace, `0x80` = rejected byte).
pub(crate) fn validate_and_measure_b64_with_lut(slice: &[u8], lut: &[u8; 256]) -> Base64Measure {
    if slice.is_empty() {
        return Base64Measure::Invalid {
            verified_prefix_bytes: 0,
        };
    }
    let mut whitespace = 0usize;
    let mut offset = 0usize;
    let (chunks, rem) = slice.as_chunks::<16>();
    for chunk in chunks {
        let c0 = lut[chunk[0] as usize];
        let c1 = lut[chunk[1] as usize];
        let c2 = lut[chunk[2] as usize];
        let c3 = lut[chunk[3] as usize];
        let c4 = lut[chunk[4] as usize];
        let c5 = lut[chunk[5] as usize];
        let c6 = lut[chunk[6] as usize];
        let c7 = lut[chunk[7] as usize];
        let c8 = lut[chunk[8] as usize];
        let c9 = lut[chunk[9] as usize];
        let c10 = lut[chunk[10] as usize];
        let c11 = lut[chunk[11] as usize];
        let c12 = lut[chunk[12] as usize];
        let c13 = lut[chunk[13] as usize];
        let c14 = lut[chunk[14] as usize];
        let c15 = lut[chunk[15] as usize];
        let or_all =
            c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | c10 | c11 | c12 | c13 | c14 | c15;
        if or_all == 0 {
            offset += 16;
            continue;
        }
        if (or_all & 0x80) != 0 {
            return Base64Measure::Invalid {
                verified_prefix_bytes: offset,
            };
        }
        whitespace += usize::from(
            c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 + c10 + c11 + c12 + c13 + c14 + c15,
        );
        offset += 16;
    }
    for &byte in rem {
        let c = lut[byte as usize];
        if c == 0x80 {
            return Base64Measure::Invalid {
                verified_prefix_bytes: offset,
            };
        }
        whitespace += usize::from(c);
        offset += 1;
    }
    let effective_len = slice.len() - whitespace;
    if effective_len == 0 {
        return Base64Measure::Valid { decoded_bytes: 0 };
    }
    let mut padding = 0usize;
    for &byte in slice.iter().rev() {
        if lut[byte as usize] == 1 {
            continue;
        }
        if byte == b'=' {
            padding += 1;
            if padding == 2 {
                break;
            }
        } else {
            break;
        }
    }
    let raw_decoded = (effective_len / 4) * 3 + ((effective_len % 4) * 3) / 4;
    Base64Measure::Valid {
        decoded_bytes: raw_decoded.saturating_sub(padding),
    }
}

/// Validates ASCII Base64 characters from `start` onward and estimates decoded byte length.
#[must_use]
pub fn validate_and_measure_base64(payload: &str, start: usize) -> Option<usize> {
    let slice = payload.as_bytes().get(start..)?;
    validate_and_measure_b64_with_lut(slice, &B64_LUT).decoded_bytes()
}

/// Validates an HTTP(S) URL, Data-URI, or raw Base64 media string without copying large bodies.
#[must_use]
pub fn sanitize_media_source<'a>(
    raw_url: &'a str,
    media_type: MediaType,
    fallback_mime: Option<&str>,
) -> ValidatedMediaSource<'a> {
    sanitize_media_source_with_options(
        raw_url,
        media_type,
        fallback_mime,
        true,
        MediaElideScope::NONE,
    )
}

/// Validates a media source while optionally skipping multi-MB `preview_url` string allocation.
#[must_use]
pub(crate) fn sanitize_media_source_with_options<'a>(
    raw_url: &'a str,
    media_type: MediaType,
    fallback_mime: Option<&str>,
    include_preview: bool,
    scope: MediaElideScope<'a>,
) -> ValidatedMediaSource<'a> {
    let mode = if include_preview {
        PreviewMode::Allocate
    } else {
        PreviewMode::Skip
    };
    sanitize_media_source_deferred(raw_url, media_type, fallback_mime, mode, scope).0
}

fn build_inline_validated_source<'a>(
    media_type: MediaType,
    mime: String,
    size_bytes: usize,
    preview_url: Option<String>,
    header_b64: &'a str,
    b64_carrier: &'a str,
    b64_offset: usize,
) -> ValidatedMediaSource<'a> {
    ValidatedMediaSource {
        media_type,
        preview_url,
        mime_type: Some(mime),
        size_bytes: Some(size_bytes),
        header_b64: Some(Cow::Borrowed(header_b64)),
        b64_carrier: Some(Cow::Borrowed(b64_carrier)),
        b64_offset,
    }
}

fn allowed_fallback_mime(fallback_mime: Option<&str>, media_type: MediaType) -> Option<String> {
    let mime = fallback_mime
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)?;
    is_allowed_media_mime(&mime, media_type).then_some(mime)
}

fn resolve_elided_media_token_source<'a>(
    elided: ElidedMediaToken<'a>,
    media_type: MediaType,
    fallback_mime: Option<&str>,
) -> ValidatedMediaSource<'a> {
    match elided {
        ElidedMediaToken::DataUri {
            mime,
            size_bytes,
            header_b64,
            ..
        } if is_allowed_media_mime(mime, media_type) => build_inline_validated_source(
            media_type,
            mime.to_string(),
            size_bytes,
            None,
            header_b64,
            header_b64,
            0,
        ),
        ElidedMediaToken::RawBase64 {
            size_bytes,
            header_b64,
            ..
        } => match allowed_fallback_mime(fallback_mime, media_type) {
            Some(mime) => build_inline_validated_source(
                media_type, mime, size_bytes, None, header_b64, header_b64, 0,
            ),
            None => ValidatedMediaSource::empty(media_type),
        },
        _ => ValidatedMediaSource::empty(media_type),
    }
}

fn resolve_prevalidated_media_span<'a>(
    span_id: u32,
    pre: &'a PrevalidatedMedia,
    header_b64: &'a str,
    media_type: MediaType,
    fallback_mime: Option<&str>,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> ValidatedMediaSource<'a> {
    let want_preview = mode != PreviewMode::Skip && !scope.summary_only;
    let fetch_carrier = || match mode {
        PreviewMode::DeferTake => scope.take_media_carrier(span_id),
        PreviewMode::Allocate => scope.clone_media_carrier(span_id),
        PreviewMode::Skip => None,
    };
    let (mime, size_bytes, wrap_raw) = match pre {
        PrevalidatedMedia::DataUri {
            mime, size_bytes, ..
        }
        | PrevalidatedMedia::PrewrappedRawBase64 {
            mime, size_bytes, ..
        } => {
            if !is_allowed_media_mime(mime, media_type) {
                return ValidatedMediaSource::empty(media_type);
            }
            (mime.clone(), *size_bytes, false)
        }
        PrevalidatedMedia::RawBase64 { size_bytes } => {
            let Some(mime) = allowed_fallback_mime(fallback_mime, media_type) else {
                return ValidatedMediaSource::empty(media_type);
            };
            (mime, *size_bytes, true)
        }
    };
    let preview_url = (want_preview && size_bytes <= MAX_INLINE_MEDIA_PREVIEW_BYTES)
        .then(fetch_carrier)
        .flatten()
        .map(|s| {
            if wrap_raw {
                format!("data:{mime};base64,{}", s.trim())
            } else {
                let trimmed = s.trim();
                if trimmed.len() == s.len() {
                    s
                } else {
                    trimmed.to_string()
                }
            }
        });
    if preview_url.is_none() && mode == PreviewMode::DeferTake {
        let _ = scope.take_media_carrier(span_id);
    }
    build_inline_validated_source(
        media_type,
        mime,
        size_bytes,
        preview_url,
        header_b64,
        header_b64,
        0,
    )
}

/// Validates a media source reusing parallel pre-validated Base64 metadata when available and
/// optionally deferring `preview_url` materialization for O(1) owned `String` moves.
#[must_use]
pub(crate) fn sanitize_media_source_deferred<'a>(
    raw_url: &'a str,
    media_type: MediaType,
    fallback_mime: Option<&str>,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> (ValidatedMediaSource<'a>, Option<DeferPreview>) {
    if let Some(elided) = parse_elided_media_token(raw_url, scope.tag) {
        return (
            resolve_elided_media_token_source(elided, media_type, fallback_mime),
            None,
        );
    }
    if let Some((span_id, pre, header_b64)) = scope.media_span_meta(raw_url) {
        return (
            resolve_prevalidated_media_span(
                span_id,
                pre,
                header_b64,
                media_type,
                fallback_mime,
                mode,
                scope,
            ),
            None,
        );
    }

    let url = raw_url.trim();
    if url.is_empty() {
        return (ValidatedMediaSource::empty(media_type), None);
    }
    if has_http_prefix(url) {
        return match mode {
            PreviewMode::Skip => (ValidatedMediaSource::empty(media_type), None),
            PreviewMode::Allocate => (
                ValidatedMediaSource {
                    media_type,
                    preview_url: Some(url.to_string()),
                    ..ValidatedMediaSource::empty(media_type)
                },
                None,
            ),
            PreviewMode::DeferTake => (
                ValidatedMediaSource::empty(media_type),
                Some(DeferPreview::MoveOrTrim),
            ),
        };
    }

    if let Some((mime, body_start)) = split_data_uri_header(url) {
        if !is_allowed_media_mime(&mime, media_type) {
            return (ValidatedMediaSource::empty(media_type), None);
        }
        let Some(size_bytes) = validate_and_measure_base64(url, body_start) else {
            return (ValidatedMediaSource::empty(media_type), None);
        };
        let (preview_url, defer) =
            decide_inline_preview(mode, scope.summary_only, size_bytes, None, url);
        let header_snippet = prefix_window(url, body_start, HEADER_SNIPPET_B64_CHARS);
        return (
            build_inline_validated_source(
                media_type,
                mime,
                size_bytes,
                preview_url,
                header_snippet,
                url,
                body_start,
            ),
            defer,
        );
    }

    if has_data_uri_prefix(url) {
        return (ValidatedMediaSource::empty(media_type), None);
    }

    if let Some(mime) = allowed_fallback_mime(fallback_mime, media_type) {
        let Some(size_bytes) = validate_and_measure_base64(url, 0) else {
            return (ValidatedMediaSource::empty(media_type), None);
        };
        let (preview_url, defer) =
            decide_inline_preview(mode, scope.summary_only, size_bytes, Some(&mime), url);
        let header_snippet = prefix_window(url, 0, HEADER_SNIPPET_B64_CHARS);
        return (
            build_inline_validated_source(
                media_type,
                mime,
                size_bytes,
                preview_url,
                header_snippet,
                url,
                0,
            ),
            defer,
        );
    }

    (ValidatedMediaSource::empty(media_type), None)
}

/// Allocates a monotonic inline slot if `source.is_inline_binary()` and `slot_counter` is provided.
pub fn allocate_inline_slot(
    source: &ValidatedMediaSource<'_>,
    slot_counter: Option<&mut MediaSlotCounter>,
) -> Option<usize> {
    if source.is_inline_binary() {
        slot_counter.map(MediaSlotCounter::allocate)
    } else {
        None
    }
}
