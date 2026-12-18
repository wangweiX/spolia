//! Google Gemini `generateContent` inline/external media resolution and 1:1 slot-aligned media visitor.
//!
//! Resolves Gemini `inlineData` / `inline_data` and `fileData` / `file_data` parts and visits inline
//! binary slots in exact `systemInstruction` -> `contents` extraction order with short-circuit support.

use std::ops::ControlFlow;

use serde_json::Value;

use crate::media::elide_dom::{DeferPreview, MediaFieldLoc, PreviewMode};
use crate::media::part_resolvers::detect_header_mime_from_raw;
use crate::media::slot::ObjectSlot;
use crate::media::source::{
    classify_inline_media_type, has_http_prefix, sanitize_media_source_deferred,
};
use crate::media::weights_parts::{
    DEFAULT_DOCUMENT_TOKENS, DEFAULT_MULTIMODAL_TOKENS, format_document_placeholder,
};
use crate::protocols::anthropic_media::{ExtractedBlockBody, MediaExtractEnv};
use crate::protocols::detect::unwrap_gemini_root;
use crate::registry::protocol::JsonObject;
use crate::types::json_util::first_non_empty_str;
use crate::types::media_scope::{MediaElideScope, ValidatedMediaSource};
use crate::types::{ExtractedMedia, MediaSlotCounter, MediaType};

pub(crate) const MAX_GEMINI_MEDIA_DEPTH: usize = 4;

/// Resolves a `camelCase` key first, falling back to `snake_case` only when `camel` is absent.
#[inline]
pub(crate) fn get_camel_or_snake<'a>(
    obj: &'a JsonObject,
    camel: &str,
    snake: &str,
) -> Option<&'a Value> {
    obj.get(camel).or_else(|| obj.get(snake))
}

/// Normalizes Gemini `mediaResolution` / `media_resolution` to standard vision detail tokens.
pub(crate) fn normalize_gemini_media_resolution(val: Option<&Value>) -> Option<String> {
    let raw = match val? {
        Value::String(s) => s.trim(),
        Value::Object(o) => o.get("level")?.as_str()?.trim(),
        _ => return None,
    };
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    let stripped = lower.strip_prefix("media_resolution_").unwrap_or(&lower);
    match stripped {
        "low" => Some("low".to_string()),
        "medium" => Some("medium".to_string()),
        "high" | "ultra_high" => Some("high".to_string()),
        _ => None,
    }
}

fn detect_inline_data_mime(
    inline_obj: &JsonObject,
    raw_data: &str,
    scope: MediaElideScope<'_>,
) -> Option<String> {
    detect_header_mime_from_raw(raw_data, scope).or_else(|| {
        first_non_empty_str(inline_obj, &["mimeType", "mime_type", "media_type"])
            .map(str::to_ascii_lowercase)
    })
}

fn inline_data_entry(obj: &JsonObject) -> Option<(&'static str, &JsonObject)> {
    if let Some(val) = obj.get("inlineData") {
        val.as_object().map(|o| ("inlineData", o))
    } else {
        obj.get("inline_data")
            .and_then(Value::as_object)
            .map(|o| ("inline_data", o))
    }
}

pub(crate) fn resolve_gemini_inline_data_deferred<'a>(
    part_obj: &'a JsonObject,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> Option<(
    ValidatedMediaSource<'a>,
    Option<(MediaFieldLoc, DeferPreview)>,
)> {
    let (parent_key, inline_obj) = inline_data_entry(part_obj)?;
    let raw_data = inline_obj.get("data").and_then(Value::as_str)?;
    if raw_data.trim().is_empty() {
        return None;
    }
    let mime = detect_inline_data_mime(inline_obj, raw_data, scope)?;
    let media_type = classify_inline_media_type(&mime)?;
    let (validated, defer) =
        sanitize_media_source_deferred(raw_data, media_type, Some(&mime), mode, scope);
    Some((
        validated,
        defer.map(|d| (MediaFieldLoc::Nested(parent_key, "data"), d)),
    ))
}

/// Extracts a Gemini `inlineData` / `inline_data` part into `acc`, allocating inline binary slots
/// for Image/Audio/Video and rendering document placeholders for PDF/text payloads.
pub(crate) fn push_gemini_inline_data_part(
    slot: ObjectSlot<'_>,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    let mode = slot.preview_mode();
    let detail = normalize_gemini_media_resolution(get_camel_or_snake(
        slot.as_ref(),
        "mediaResolution",
        "media_resolution",
    ));
    let inline = {
        let obj = slot.as_ref();
        resolve_gemini_inline_data_deferred(obj, mode, env.scope).and_then(|(source, defer)| {
            if source.media_type == MediaType::Document
                && !source.is_inline_binary()
                && source.preview_url.is_none()
                && defer.is_none()
            {
                return None;
            }
            let display_name = inline_data_entry(obj).and_then(|(_, inline_obj)| {
                first_non_empty_str(inline_obj, &["displayName", "display_name"])
            });
            let (inline_slot, placeholder, en_placeholder) = acc.allocate_and_price_inline_media(
                &source,
                detail.as_deref(),
                None,
                display_name,
                env,
                slot_counter,
            );
            Some((
                source.media_type,
                source.preview_url,
                source.mime_type,
                source.size_bytes,
                inline_slot,
                placeholder,
                en_placeholder,
                defer,
            ))
        })
    };
    if let Some((
        media_type,
        preview_url,
        mime_type,
        size_bytes,
        inline_slot,
        placeholder,
        en_placeholder,
        defer,
    )) = inline
    {
        let url = slot.materialize_preview(preview_url, defer, mime_type.as_deref());
        let media_detail = (media_type == MediaType::Image).then_some(detail).flatten();
        acc.media.push(ExtractedMedia {
            media_type,
            url,
            mime_type,
            detail: media_detail,
            size_bytes,
            slot: inline_slot,
        });
        acc.text.push_placeholder(placeholder, en_placeholder);
        return;
    }

    let obj = slot.as_ref();
    let Some((_, inline_obj)) = inline_data_entry(obj) else {
        return;
    };
    let raw_data = inline_obj.get("data").and_then(Value::as_str).unwrap_or("");
    let detected_mime = detect_inline_data_mime(inline_obj, raw_data, env.scope);
    let display_name =
        first_non_empty_str(inline_obj, &["displayName", "display_name"]).unwrap_or("");
    acc.file_seq += 1;
    let (placeholder, en_placeholder, doc_tokens) = format_document_placeholder(
        display_name,
        "",
        detected_mime.as_deref(),
        raw_data,
        acc.file_seq,
        env.locale,
        env.scope,
    );
    acc.weights.document += doc_tokens;
    acc.text.push_placeholder(placeholder, en_placeholder);
}

/// Extracts an external Gemini `fileData` / `file_data` URI reference without allocating an inline slot.
pub(crate) fn push_gemini_file_data_part(
    part_obj: &JsonObject,
    env: &MediaExtractEnv<'_>,
    acc: &mut ExtractedBlockBody,
) {
    let Some(file_obj) =
        get_camel_or_snake(part_obj, "fileData", "file_data").and_then(Value::as_object)
    else {
        return;
    };
    let uri = first_non_empty_str(file_obj, &["fileUri", "file_uri", "uri"]).unwrap_or("");
    let mime =
        first_non_empty_str(file_obj, &["mimeType", "mime_type"]).map(str::to_ascii_lowercase);
    let display_name =
        first_non_empty_str(file_obj, &["displayName", "display_name"]).unwrap_or("");
    let detail = normalize_gemini_media_resolution(get_camel_or_snake(
        part_obj,
        "mediaResolution",
        "media_resolution",
    ));
    let preview_url = (!env.scope.summary_only && has_http_prefix(uri)).then(|| uri.to_string());

    match mime.as_deref().and_then(classify_inline_media_type) {
        Some(MediaType::Image) => {
            acc.image_seq += 1;
            let est =
                env.vision_registry
                    .estimate(env.model_name, detail.as_deref(), None, None, None);
            acc.weights.image += est.tokens;
            if !est.is_measured {
                acc.weights.unmeasured_image = true;
            }
            acc.media.push(ExtractedMedia {
                media_type: MediaType::Image,
                url: preview_url,
                mime_type: mime,
                detail,
                size_bytes: None,
                slot: None,
            });
            acc.text.push_image_placeholder(env.locale, acc.image_seq);
        }
        Some(MediaType::Audio) => {
            acc.audio_seq += 1;
            acc.weights.audio += DEFAULT_MULTIMODAL_TOKENS;
            acc.media.push(ExtractedMedia {
                media_type: MediaType::Audio,
                url: preview_url,
                mime_type: mime,
                detail: None,
                size_bytes: None,
                slot: None,
            });
            acc.text.push_audio_placeholder(env.locale, acc.audio_seq);
        }
        Some(MediaType::Video) => {
            acc.video_seq += 1;
            acc.weights.video += DEFAULT_MULTIMODAL_TOKENS;
            acc.weights.unmeasured_video = true;
            acc.media.push(ExtractedMedia {
                media_type: MediaType::Video,
                url: preview_url,
                mime_type: mime,
                detail: None,
                size_bytes: None,
                slot: None,
            });
            acc.text
                .push_video_placeholder(env.locale, acc.video_seq, 0);
        }
        Some(MediaType::Document) => {
            acc.file_seq += 1;
            let (placeholder, en_placeholder, doc_tokens) = format_document_placeholder(
                display_name,
                uri,
                mime.as_deref(),
                "",
                acc.file_seq,
                env.locale,
                env.scope,
            );
            acc.weights.document += doc_tokens.max(DEFAULT_DOCUMENT_TOKENS);
            acc.media.push(ExtractedMedia {
                media_type: MediaType::Document,
                url: preview_url,
                mime_type: mime,
                detail: None,
                size_bytes: None,
                slot: None,
            });
            acc.text.push_placeholder(placeholder, en_placeholder);
        }
        None => {
            acc.file_seq += 1;
            let (placeholder, en_placeholder, doc_tokens) = format_document_placeholder(
                display_name,
                uri,
                mime.as_deref(),
                "",
                acc.file_seq,
                env.locale,
                env.scope,
            );
            acc.weights.document += doc_tokens;
            acc.text.push_placeholder(placeholder, en_placeholder);
        }
    }
}

fn visit_gemini_part_media<'a, B>(
    part: &'a Value,
    depth: usize,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    let Some(obj) = part.as_object() else {
        return ControlFlow::Continue(());
    };
    if let Some(fr) =
        get_camel_or_snake(obj, "functionResponse", "function_response").and_then(Value::as_object)
    {
        if depth < MAX_GEMINI_MEDIA_DEPTH
            && let Some(nested_parts) = fr.get("parts").and_then(Value::as_array)
        {
            for np in nested_parts {
                visit_gemini_part_media(np, depth + 1, include_preview, visitor)?;
            }
        }
        return ControlFlow::Continue(());
    }
    let mode = PreviewMode::from_include_preview(include_preview);
    if let Some((src, _)) = resolve_gemini_inline_data_deferred(obj, mode, MediaElideScope::NONE)
        && src.is_inline_binary()
    {
        visitor(src)?;
    }
    ControlFlow::Continue(())
}

fn visit_gemini_content_value_media<'a, B>(
    val: Option<&'a Value>,
    depth: usize,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    match val {
        Some(Value::Object(obj)) => {
            if let Some(parts) = obj.get("parts").and_then(Value::as_array) {
                for part in parts {
                    visit_gemini_part_media(part, depth, include_preview, visitor)?;
                }
            } else {
                visit_gemini_part_media(
                    val.unwrap_or(&Value::Null),
                    depth,
                    include_preview,
                    visitor,
                )?;
            }
        }
        Some(Value::Array(arr)) => {
            for elem in arr {
                if let Some(obj) = elem.as_object() {
                    if let Some(parts) = obj.get("parts").and_then(Value::as_array) {
                        for part in parts {
                            visit_gemini_part_media(part, depth, include_preview, visitor)?;
                        }
                    } else {
                        visit_gemini_part_media(elem, depth, include_preview, visitor)?;
                    }
                }
            }
        }
        _ => {}
    }
    ControlFlow::Continue(())
}

/// Visits inline binary media in exact Gemini `generateContent` slot order (`systemInstruction` -> `contents`).
pub(crate) fn visit_gemini_root_inline_media<'a, B>(
    root: &'a JsonObject,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    let (eff, _) = unwrap_gemini_root(root);
    visit_gemini_content_value_media(
        get_camel_or_snake(eff, "systemInstruction", "system_instruction"),
        0,
        include_preview,
        visitor,
    )?;
    if let Some(contents) = eff.get("contents").and_then(Value::as_array) {
        for content_val in contents {
            visit_gemini_content_value_media(Some(content_val), 0, include_preview, visitor)?;
        }
    }
    ControlFlow::Continue(())
}
