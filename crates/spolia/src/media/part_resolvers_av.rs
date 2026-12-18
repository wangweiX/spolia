//! Audio/video content-part resolvers, pixel-bound/frame-list helpers, and slot-aligned inline binary visitors.
//!
//! Pairs with [`crate::media::part_resolvers`] to keep every modality resolver module strictly below
//! 450 lines while preserving 1:1 slot order between analysis extraction and binary retrieval.

use std::borrow::Cow;
use std::ops::ControlFlow;

use serde_json::Value;

use crate::media::elide_dom::{
    DeferPreview, ElidedMediaToken, MediaFieldLoc, PreviewMode, decide_inline_preview,
    parse_elided_media_token,
};
use crate::media::part_resolvers::{
    extract_url_or_inline_data, inspect_file_part_descriptor_deferred,
    resolve_image_media_source_deferred,
};
use crate::media::source::{
    ALLOWED_AUDIO_MIMES, CONTENT_PART_TYPES, IMAGE_CONTENT_PART_TYPES, classify_inline_media_type,
    has_data_uri_prefix, has_http_prefix, sanitize_media_source_deferred,
    sanitize_media_source_with_options, validate_and_measure_base64,
};
use crate::types::media_scope::{MediaElideScope, PrevalidatedMedia, ValidatedMediaSource};
use crate::types::{JsonObject, MAX_INLINE_MEDIA_PREVIEW_BYTES, MediaType};

pub(crate) fn map_audio_format_to_mime(fmt: &str) -> Option<&'static str> {
    match fmt {
        "wav" | "wave" => Some("audio/wav"),
        "x-wav" => Some("audio/x-wav"),
        "mp3" | "mpeg" => Some("audio/mpeg"),
        "mp4" | "m4a" => Some("audio/mp4"),
        "x-m4a" => Some("audio/x-m4a"),
        "aac" => Some("audio/aac"),
        "ogg" => Some("audio/ogg"),
        "opus" => Some("audio/opus"),
        "flac" => Some("audio/flac"),
        "webm" => Some("audio/webm"),
        "pcm" | "pcm16" => Some("audio/pcm"),
        "amr" => Some("audio/amr"),
        "3gp" | "3gpp" => Some("audio/3gpp"),
        _ => None,
    }
}

pub(crate) fn resolve_raw_base64_audio_deferred<'a>(
    raw_data: &'a str,
    fmt_raw: Option<&Value>,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> (ValidatedMediaSource<'a>, Option<DeferPreview>) {
    let stripped = raw_data.trim();
    let fmt = fmt_raw
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let mime_opt = if fmt.starts_with("audio/") {
        ALLOWED_AUDIO_MIMES
            .contains(&fmt.as_str())
            .then_some(fmt.as_str())
    } else {
        map_audio_format_to_mime(&fmt)
    };
    if let Some(elided) = parse_elided_media_token(raw_data, scope.tag) {
        if let ElidedMediaToken::RawBase64 {
            size_bytes,
            header_b64,
            ..
        } = elided
            && let Some(mime_str) = mime_opt
        {
            return (
                ValidatedMediaSource {
                    media_type: MediaType::Audio,
                    preview_url: None,
                    mime_type: Some(mime_str.to_string()),
                    size_bytes: Some(size_bytes),
                    header_b64: None,
                    b64_carrier: Some(Cow::Borrowed(header_b64)),
                    b64_offset: 0,
                },
                None,
            );
        }
        return (ValidatedMediaSource::empty(MediaType::Audio), None);
    }

    if let Some((span_id, pre, header_b64)) = scope.media_span_meta(raw_data) {
        let matched = match pre {
            PrevalidatedMedia::RawBase64 { size_bytes } => mime_opt.map(|m| (m, *size_bytes, true)),
            PrevalidatedMedia::PrewrappedRawBase64 {
                mime, size_bytes, ..
            } => mime_opt
                .filter(|&m| m == mime)
                .map(|m| (m, *size_bytes, false)),
            PrevalidatedMedia::DataUri { .. } => None,
        };
        if let Some((mime_str, size_bytes, wrap_raw)) = matched {
            let want_preview = mode != PreviewMode::Skip
                && !scope.summary_only
                && size_bytes <= MAX_INLINE_MEDIA_PREVIEW_BYTES;
            let preview_url = want_preview
                .then(|| match mode {
                    PreviewMode::DeferTake => scope.take_media_carrier(span_id),
                    PreviewMode::Allocate => scope.clone_media_carrier(span_id),
                    PreviewMode::Skip => None,
                })
                .flatten()
                .map(|s| {
                    if wrap_raw {
                        format!("data:{mime_str};base64,{}", s.trim())
                    } else {
                        s
                    }
                });
            if preview_url.is_none() && mode == PreviewMode::DeferTake {
                let _ = scope.take_media_carrier(span_id);
            }
            return (
                ValidatedMediaSource {
                    media_type: MediaType::Audio,
                    preview_url,
                    mime_type: Some(mime_str.to_string()),
                    size_bytes: Some(size_bytes),
                    header_b64: None,
                    b64_carrier: Some(Cow::Borrowed(header_b64)),
                    b64_offset: 0,
                },
                None,
            );
        }
        return (ValidatedMediaSource::empty(MediaType::Audio), None);
    }

    if !stripped.is_empty()
        && let Some(mime_str) = mime_opt
        && let Some(measured) = validate_and_measure_base64(stripped, 0)
    {
        let (preview_url, defer) =
            decide_inline_preview(mode, scope.summary_only, measured, Some(mime_str), stripped);
        return (
            ValidatedMediaSource {
                media_type: MediaType::Audio,
                preview_url,
                mime_type: Some(mime_str.to_string()),
                size_bytes: Some(measured),
                header_b64: None,
                b64_carrier: Some(Cow::Borrowed(stripped)),
                b64_offset: 0,
            },
            defer,
        );
    }
    (ValidatedMediaSource::empty(MediaType::Audio), None)
}

pub(crate) fn resolve_audio_media_source_deferred<'a>(
    item: &'a JsonObject,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> (
    ValidatedMediaSource<'a>,
    Option<(MediaFieldLoc, DeferPreview)>,
) {
    if let Some(audio_obj) = item.get("input_audio").and_then(Value::as_object)
        && let Some(data) = audio_obj.get("data").and_then(Value::as_str)
    {
        let (src, defer) =
            resolve_raw_base64_audio_deferred(data, audio_obj.get("format"), mode, scope);
        return (
            src,
            defer.map(|d| (MediaFieldLoc::Nested("input_audio", "data"), d)),
        );
    }

    let (raw_audio_url, fallback_mime, loc) =
        extract_url_or_inline_data(item, "audio_url", "audio", None, false);
    if loc == Some(MediaFieldLoc::Top("data")) && fallback_mime.is_none() {
        let head = raw_audio_url.trim_start();
        if item.get("format").is_some_and(|v| !v.is_null())
            && !has_http_prefix(head)
            && !has_data_uri_prefix(head)
        {
            let (src, defer) =
                resolve_raw_base64_audio_deferred(raw_audio_url, item.get("format"), mode, scope);
            return (src, defer.map(|d| (MediaFieldLoc::Top("data"), d)));
        }
    }
    let (src, defer) = sanitize_media_source_deferred(
        raw_audio_url,
        MediaType::Audio,
        fallback_mime.as_deref(),
        mode,
        scope,
    );
    (src, loc.zip(defer))
}

pub(crate) fn resolve_video_frame_source_deferred<'a>(
    raw_frame: &'a str,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> (ValidatedMediaSource<'a>, Option<DeferPreview>) {
    let (source, defer) =
        sanitize_media_source_deferred(raw_frame, MediaType::Image, None, mode, scope);
    if !has_http_prefix(raw_frame.trim_start())
        && source.preview_url.is_none()
        && source.size_bytes.is_none()
        && defer.is_none()
    {
        return sanitize_media_source_deferred(raw_frame, MediaType::Video, None, mode, scope);
    }
    (source, defer)
}

pub(crate) fn resolve_single_video_source_deferred<'a>(
    item: &'a JsonObject,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> (
    ValidatedMediaSource<'a>,
    Option<(MediaFieldLoc, DeferPreview)>,
) {
    let (raw_video_url, fallback_mime, loc) =
        extract_url_or_inline_data(item, "video_url", "video", None, false);
    let (src, defer) = sanitize_media_source_deferred(
        raw_video_url,
        MediaType::Video,
        fallback_mime.as_deref(),
        mode,
        scope,
    );
    (src, loc.zip(defer))
}

/// Extracts a Qwen-VL video frame list from `video` or `video_url` array fields.
#[must_use]
pub fn extract_video_frame_list(item: &JsonObject) -> Option<&[Value]> {
    if let Some(arr) = item.get("video").and_then(Value::as_array) {
        return Some(arr);
    }
    if let Some(arr) = item.get("video_url").and_then(Value::as_array) {
        return Some(arr);
    }
    None
}

/// Mutable variant of [`extract_video_frame_list`] enabling O(1) owned frame string moves.
pub(crate) fn extract_video_frame_list_mut(item: &mut JsonObject) -> Option<&mut [Value]> {
    if item.get("video").is_some_and(Value::is_array) {
        return item
            .get_mut("video")
            .and_then(Value::as_array_mut)
            .map(Vec::as_mut_slice);
    }
    if item.get("video_url").is_some_and(Value::is_array) {
        return item
            .get_mut("video_url")
            .and_then(Value::as_array_mut)
            .map(Vec::as_mut_slice);
    }
    None
}

/// Visits inline binary media sources from a message `content` field with short-circuit support.
pub(crate) fn visit_content_inline_media_sources<'a, B>(
    content: Option<&'a Value>,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    let Some(content_val) = content else {
        return ControlFlow::Continue(());
    };
    match content_val {
        Value::Object(obj) => {
            let part_type = obj
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if CONTENT_PART_TYPES.contains(&part_type.as_str()) {
                visit_part_inline_media(content_val, include_preview, visitor)?;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                visit_part_inline_media(item, include_preview, visitor)?;
            }
        }
        _ => {}
    }
    ControlFlow::Continue(())
}

fn visit_part_inline_media<'a, B>(
    item: &'a Value,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    let Some(obj) = item.as_object() else {
        return ControlFlow::Continue(());
    };
    let part_type = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let mode = PreviewMode::from_include_preview(include_preview);
    if IMAGE_CONTENT_PART_TYPES.contains(&part_type.as_str()) {
        let (source, _, _) = resolve_image_media_source_deferred(obj, mode, MediaElideScope::NONE);
        if source.is_inline_binary() {
            visitor(source)?;
        }
    } else if matches!(part_type.as_str(), "input_audio" | "audio_url" | "audio") {
        let (source, _) = resolve_audio_media_source_deferred(obj, mode, MediaElideScope::NONE);
        if source.is_inline_binary() {
            visitor(source)?;
        }
    } else if matches!(part_type.as_str(), "video_url" | "input_video" | "video") {
        if let Some(frame_list) = extract_video_frame_list(obj) {
            for raw_frame in frame_list {
                let Some(frame_str) = raw_frame.as_str() else {
                    continue;
                };
                if frame_str.trim().is_empty() {
                    continue;
                }
                let (src, _) =
                    resolve_video_frame_source_deferred(frame_str, mode, MediaElideScope::NONE);
                if src.is_inline_binary() {
                    visitor(src)?;
                }
            }
        } else {
            let (src, _) = resolve_single_video_source_deferred(obj, mode, MediaElideScope::NONE);
            if src.is_inline_binary() {
                visitor(src)?;
            }
        }
    } else if matches!(part_type.as_str(), "file" | "input_file") {
        let (desc, _) = inspect_file_part_descriptor_deferred(obj, MediaElideScope::NONE);
        let (Some(mime), raw_data) = (desc.detected_mime.as_deref(), desc.raw_data) else {
            return ControlFlow::Continue(());
        };
        if raw_data.is_empty() {
            return ControlFlow::Continue(());
        }
        if let Some(media_type) = classify_inline_media_type(mime) {
            let src = sanitize_media_source_with_options(
                raw_data,
                media_type,
                Some(mime),
                include_preview,
                MediaElideScope::NONE,
            );
            if src.is_inline_binary() {
                visitor(src)?;
            }
        }
    }
    ControlFlow::Continue(())
}

/// Visits inline Base64 audio from an assistant message's top-level `audio.data` field.
pub(crate) fn visit_assistant_audio_inline_media_source<'a, B>(
    msg: &'a JsonObject,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    if let Some(audio_obj) = msg.get("audio").and_then(Value::as_object)
        && let Some(raw_data) = audio_obj.get("data").and_then(Value::as_str)
        && !raw_data.trim().is_empty()
    {
        let (src, _) = resolve_raw_base64_audio_deferred(
            raw_data,
            audio_obj.get("format"),
            PreviewMode::from_include_preview(include_preview),
            MediaElideScope::NONE,
        );
        if src.is_inline_binary() {
            visitor(src)?;
        }
    }
    ControlFlow::Continue(())
}

/// Visits inline binary media sources from a Chat Completions message in exact extraction order.
pub(crate) fn visit_message_inline_media_sources<'a, B>(
    msg: &'a JsonObject,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    visit_content_inline_media_sources(msg.get("content"), include_preview, visitor)?;
    if msg
        .get("role")
        .and_then(Value::as_str)
        .is_some_and(|r| r.trim().eq_ignore_ascii_case("assistant"))
    {
        visit_assistant_audio_inline_media_source(msg, include_preview, visitor)?;
    }
    ControlFlow::Continue(())
}
