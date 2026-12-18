//! Image, generated-image, and file/document content-part resolvers plus audio/video re-exports.
//!
//! Coordinates modality resolvers under 450 lines by pairing image/file resolution here with audio,
//! video, and inline binary slot visitors in [`crate::media::part_resolvers_av`].

use serde_json::Value;

use crate::media::elide_dom::{
    DeferPreview, ElidedMediaToken, MediaFieldLoc, PreviewMode, parse_elided_media_token,
};
use crate::media::source::{
    ALLOWED_IMAGE_MIMES, has_data_uri_prefix, has_http_prefix, sanitize_media_source_deferred,
    split_data_uri_header,
};
use crate::types::MediaType;
use crate::types::json_util::{JsonObject, first_non_empty_str};
use crate::types::media_scope::{MediaElideScope, PrevalidatedMedia, ValidatedMediaSource};

const MAX_SAFE_PIXEL_BOUND: u64 = 1_000_000_000_000;

fn positive_pixel_bound(value: Option<&Value>) -> Option<u64> {
    let val = value?;
    match val {
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                (u > 0).then(|| u.min(MAX_SAFE_PIXEL_BOUND))
            } else if let Some(i) = n.as_i64() {
                (i > 0).then(|| (i as u64).min(MAX_SAFE_PIXEL_BOUND))
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() || f < 1.0 {
                    None
                } else if f >= MAX_SAFE_PIXEL_BOUND as f64 {
                    Some(MAX_SAFE_PIXEL_BOUND)
                } else {
                    Some((f as u64).min(MAX_SAFE_PIXEL_BOUND))
                }
            } else {
                None
            }
        }
        Value::String(s) => s
            .trim()
            .parse::<i128>()
            .ok()
            .filter(|&v| v > 0)
            .map(|v| (v as u64).min(MAX_SAFE_PIXEL_BOUND)),
        _ => None,
    }
}

/// Extracts `(min_pixels, max_pixels)` overrides from a part or its nested object.
#[must_use]
pub fn extract_pixel_bounds(
    item: &JsonObject,
    nested: Option<&Value>,
) -> (Option<u64>, Option<u64>) {
    let nested_obj = nested.and_then(Value::as_object);
    let min_px = positive_pixel_bound(nested_obj.and_then(|o| o.get("min_pixels")))
        .or_else(|| positive_pixel_bound(item.get("min_pixels")));
    let max_px = positive_pixel_bound(nested_obj.and_then(|o| o.get("max_pixels")))
        .or_else(|| positive_pixel_bound(item.get("max_pixels")));
    (min_px, max_px)
}

fn map_image_format_to_mime_ignore_case(fmt: &str) -> Option<&'static str> {
    if fmt.eq_ignore_ascii_case("png") {
        Some("image/png")
    } else if fmt.eq_ignore_ascii_case("jpeg") || fmt.eq_ignore_ascii_case("jpg") {
        Some("image/jpeg")
    } else if fmt.eq_ignore_ascii_case("webp") {
        Some("image/webp")
    } else if fmt.eq_ignore_ascii_case("gif") {
        Some("image/gif")
    } else if fmt.eq_ignore_ascii_case("bmp") {
        Some("image/bmp")
    } else if fmt.eq_ignore_ascii_case("avif") {
        Some("image/avif")
    } else {
        None
    }
}

pub(crate) fn resolve_explicit_image_format_mime(output_format: &str) -> Option<&'static str> {
    let fmt = output_format.trim();
    if let Some(&allowed) = ALLOWED_IMAGE_MIMES
        .iter()
        .find(|m| m.eq_ignore_ascii_case(fmt))
    {
        return Some(allowed);
    }
    map_image_format_to_mime_ignore_case(fmt)
}

pub(crate) fn sniff_raw_image_magic_mime(trimmed_b64: &[u8]) -> Option<&'static str> {
    if trimmed_b64.starts_with(b"iVBORw0KGgo") {
        Some("image/png")
    } else if trimmed_b64.starts_with(b"/9j/") {
        Some("image/jpeg")
    } else if trimmed_b64.starts_with(b"R0lGODdh") || trimmed_b64.starts_with(b"R0lGODlh") {
        Some("image/gif")
    } else if trimmed_b64.starts_with(b"UklGR") {
        Some("image/webp")
    } else if trimmed_b64.starts_with(b"Qk") {
        Some("image/bmp")
    } else {
        None
    }
}

pub(crate) fn extract_inline_data_and_mime(item: &JsonObject) -> (&str, Option<String>) {
    let Some(raw_data) = item.get("data").and_then(Value::as_str) else {
        return ("", None);
    };
    let mime = first_non_empty_str(item, &["mediaType", "media_type"]).map(str::to_ascii_lowercase);
    (raw_data, mime)
}

/// Shared URL/inline-data field selector across image, audio, and video content parts.
pub(crate) fn extract_url_or_inline_data<'a>(
    item: &'a JsonObject,
    nested_key: &'static str,
    flat_key: &'static str,
    alt_url_key: Option<&'static str>,
    stop_on_nested_object: bool,
) -> (&'a str, Option<String>, Option<MediaFieldLoc>) {
    if let Some(nested) = item.get(nested_key) {
        if let Some(obj) = nested.as_object() {
            if let Some(u) = obj.get("url").and_then(Value::as_str) {
                return (u, None, Some(MediaFieldLoc::Nested(nested_key, "url")));
            }
            if stop_on_nested_object {
                return ("", None, None);
            }
        } else if let Some(u) = nested.as_str() {
            return (u, None, Some(MediaFieldLoc::Top(nested_key)));
        }
    }
    if let Some(u) = item.get(flat_key).and_then(Value::as_str) {
        return (u, None, Some(MediaFieldLoc::Top(flat_key)));
    }
    if let Some(extra) = alt_url_key
        && let Some(u) = item.get(extra).and_then(Value::as_str)
    {
        return (u, None, Some(MediaFieldLoc::Top(extra)));
    }
    if item.get("data").and_then(Value::as_str).is_some() {
        let (data, mime) = extract_inline_data_and_mime(item);
        return (data, mime, Some(MediaFieldLoc::Top("data")));
    }
    ("", None, None)
}

pub(crate) fn resolve_image_media_source_deferred<'a>(
    item: &'a JsonObject,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> (
    ValidatedMediaSource<'a>,
    Option<String>,
    Option<(MediaFieldLoc, DeferPreview)>,
) {
    let parse_detail = mode != PreviewMode::Skip;
    let (raw_url, fallback_mime, loc) =
        extract_url_or_inline_data(item, "image_url", "image", Some("url"), true);
    let detail = if parse_detail {
        item.get("image_url")
            .and_then(Value::as_object)
            .and_then(|o| o.get("detail"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                item.get("detail")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .map(str::to_ascii_lowercase)
    } else {
        None
    };

    let (source, defer) = sanitize_media_source_deferred(
        raw_url,
        MediaType::Image,
        fallback_mime.as_deref(),
        mode,
        scope,
    );
    (source, detail, loc.zip(defer))
}

/// Sniffs an image MIME type from an explicit `output_format` or leading Base64 magic prefix.
#[must_use]
pub fn sniff_raw_image_base64_mime(
    raw_data: &str,
    output_format: Option<&Value>,
) -> Option<String> {
    sniff_raw_image_base64_mime_str(raw_data, output_format.and_then(Value::as_str))
}

pub(crate) fn sniff_raw_image_base64_mime_str(
    raw_data: &str,
    output_format: Option<&str>,
) -> Option<String> {
    let trimmed = raw_data.trim_start_matches([' ', '\t', '\r', '\n']);
    output_format
        .and_then(resolve_explicit_image_format_mime)
        .or_else(|| sniff_raw_image_magic_mime(trimmed.as_bytes()))
        .map(str::to_string)
}

pub(crate) fn resolve_generated_image_source_deferred<'a>(
    raw_result: Option<&'a Value>,
    output_format: Option<&Value>,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> (ValidatedMediaSource<'a>, Option<DeferPreview>) {
    let Some(raw) = raw_result.and_then(Value::as_str) else {
        return (ValidatedMediaSource::empty(MediaType::Image), None);
    };
    if let Some(elided) = parse_elided_media_token(raw, scope.tag) {
        return match elided {
            ElidedMediaToken::DataUri { .. } => {
                sanitize_media_source_deferred(raw, MediaType::Image, None, mode, scope)
            }
            ElidedMediaToken::RawBase64 { header_b64, .. } => {
                let fallback_mime = sniff_raw_image_base64_mime(header_b64, output_format);
                sanitize_media_source_deferred(
                    raw,
                    MediaType::Image,
                    fallback_mime.as_deref(),
                    mode,
                    scope,
                )
            }
            ElidedMediaToken::Corrupted { .. } => {
                (ValidatedMediaSource::empty(MediaType::Image), None)
            }
        };
    }
    if let Some((_, pre, header_b64)) = scope.media_span_meta(raw) {
        let fallback_mime = match pre {
            PrevalidatedMedia::DataUri { .. } | PrevalidatedMedia::PrewrappedRawBase64 { .. } => {
                None
            }
            PrevalidatedMedia::RawBase64 { .. } => {
                sniff_raw_image_base64_mime(header_b64, output_format)
            }
        };
        return sanitize_media_source_deferred(
            raw,
            MediaType::Image,
            fallback_mime.as_deref(),
            mode,
            scope,
        );
    }
    if raw.trim().is_empty() {
        return (ValidatedMediaSource::empty(MediaType::Image), None);
    }
    let head = raw.trim_start();
    if has_http_prefix(head) || has_data_uri_prefix(head) {
        return sanitize_media_source_deferred(raw, MediaType::Image, None, mode, scope);
    }
    let fallback_mime = sniff_raw_image_base64_mime(raw, output_format);
    sanitize_media_source_deferred(raw, MediaType::Image, fallback_mime.as_deref(), mode, scope)
}

/// File attachment descriptor extracted without decoding Base64 bodies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilePartDescriptor<'a> {
    /// Trimmed filename if supplied.
    pub filename: &'a str,
    /// Trimmed `file_id` if supplied.
    pub file_id: &'a str,
    /// Lowercased MIME detected from Data-URI header or `mediaType` / `media_type` field.
    pub detected_mime: Option<String>,
    /// Trimmed raw file payload (`file_data`, `data`, or `file_url`).
    pub raw_data: &'a str,
}

/// Detects a lowercased MIME header from a Data-URI, elided token, or prevalidated media span.
pub(crate) fn detect_header_mime_from_raw(
    raw_data: &str,
    scope: MediaElideScope<'_>,
) -> Option<String> {
    let trimmed = raw_data.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(elided) = parse_elided_media_token(trimmed, scope.tag) {
        match elided {
            ElidedMediaToken::DataUri { mime, .. } => Some(mime.to_string()),
            ElidedMediaToken::Corrupted { header_mime, .. } => header_mime.map(str::to_string),
            ElidedMediaToken::RawBase64 { .. } => None,
        }
    } else if let Some((
        _,
        PrevalidatedMedia::DataUri { mime, .. }
        | PrevalidatedMedia::PrewrappedRawBase64 { mime, .. },
        _,
    )) = scope.media_span_meta(raw_data)
    {
        Some(mime.clone())
    } else {
        split_data_uri_header(trimmed).map(|(m, _)| m)
    }
}

pub(crate) fn inspect_file_part_descriptor_deferred<'a>(
    item: &'a JsonObject,
    scope: MediaElideScope<'_>,
) -> (FilePartDescriptor<'a>, Option<MediaFieldLoc>) {
    let nested_file = item.get("file").and_then(Value::as_object);
    let src = nested_file.unwrap_or(item);
    let filename = src
        .get("filename")
        .and_then(Value::as_str)
        .or_else(|| item.get("filename").and_then(Value::as_str))
        .map_or("", str::trim);
    let file_id = src
        .get("file_id")
        .and_then(Value::as_str)
        .or_else(|| item.get("file_id").and_then(Value::as_str))
        .map_or("", str::trim);

    let candidates = [
        (
            MediaFieldLoc::Nested("file", "file_data"),
            nested_file.and_then(|f| f.get("file_data")),
        ),
        (MediaFieldLoc::Top("file_data"), item.get("file_data")),
        (
            MediaFieldLoc::Nested("file", "data"),
            nested_file.and_then(|f| f.get("data")),
        ),
        (MediaFieldLoc::Top("data"), item.get("data")),
        (
            MediaFieldLoc::Nested("file", "file_url"),
            nested_file.and_then(|f| f.get("file_url")),
        ),
        (MediaFieldLoc::Top("file_url"), item.get("file_url")),
    ];
    let (raw_loc, raw_untrimmed, raw_data) = candidates
        .into_iter()
        .find_map(|(loc, val)| {
            let s = val?.as_str()?;
            let t = s.trim();
            (!t.is_empty()).then_some((Some(loc), s, t))
        })
        .unwrap_or((None, "", ""));

    let mime_hint = first_non_empty_str(src, &["mediaType", "media_type"])
        .or_else(|| first_non_empty_str(item, &["mediaType", "media_type"]))
        .map(str::to_ascii_lowercase);
    let header_mime = detect_header_mime_from_raw(raw_untrimmed, scope);
    let detected_mime = header_mime.or(mime_hint);
    (
        FilePartDescriptor {
            filename,
            file_id,
            detected_mime,
            raw_data,
        },
        raw_loc,
    )
}
