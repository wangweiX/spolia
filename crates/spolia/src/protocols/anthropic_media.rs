//! Anthropic Messages inline media source resolution and 1:1 slot-aligned media visitor.
//!
//! Resolves Anthropic `image` and `document` sources (`base64`, `url`, `file`) and visits inline
//! binary slots in exact `system` -> `messages` extraction order with short-circuit support.

use std::ops::ControlFlow;

use serde_json::Value;

use crate::locale::Locale;
use crate::media::elide_dom::{DeferPreview, MediaFieldLoc, PreviewMode};
use crate::media::part_resolvers::{
    detect_header_mime_from_raw, extract_pixel_bounds, resolve_image_media_source_deferred,
};
use crate::media::part_resolvers_av::visit_content_inline_media_sources;
use crate::media::slot::{ObjectSlot, ValueSlot};
use crate::media::source::{
    CONTENT_PART_TYPES, allocate_inline_slot, classify_inline_media_type,
    sanitize_media_source_deferred,
};
use crate::media::weights_parts::{
    DEFAULT_DOCUMENT_TOKENS, DEFAULT_MULTIMODAL_TOKENS, ExtractedContentBody, LocalizedTextAcc,
    estimate_audio_tokens, estimate_source_image_tokens,
};
use crate::protocols::detect::is_anthropic_server_tool_result_type;
use crate::registry::protocol::JsonObject;
use crate::registry::vision::VisionRegistry;
use crate::tools::json_repair::value_to_trimmed_string;
use crate::types::json_util::{first_non_empty_str, format_bounded_json};
use crate::types::media_scope::{MediaElideScope, ValidatedMediaSource};
use crate::types::{ChunkBody, ExtractedMedia, MediaSlotCounter, MediaType, ModalityWeights};

pub(crate) const MAX_ANTHROPIC_MEDIA_DEPTH: usize = 4;

#[derive(Default)]
pub(crate) struct ExtractedBlockBody {
    pub(crate) text: LocalizedTextAcc,
    pub(crate) weights: ModalityWeights,
    pub(crate) media: Vec<ExtractedMedia>,
    pub(crate) image_seq: usize,
    pub(crate) audio_seq: usize,
    pub(crate) video_seq: usize,
    pub(crate) file_seq: usize,
}

impl ExtractedBlockBody {
    pub(crate) fn is_empty(&self) -> bool {
        self.text.is_empty() && self.weights.total() == 0 && self.media.is_empty()
    }

    pub(crate) fn into_body_parts(mut self, scope: MediaElideScope<'_>) -> ExtractedContentBody {
        if let Some(raw) = self.text.try_take_single_plain() {
            let (content, precomputed_span_id) = scope.resolve_chunk_body_owned(raw);
            ExtractedContentBody {
                content,
                precomputed_span_id,
                modality_weights: self.weights,
                media: self.media,
                hash_override: None,
            }
        } else {
            let (joined, hash_override) = self.text.into_joined("\n");
            ExtractedContentBody {
                content: ChunkBody::Text(joined),
                precomputed_span_id: None,
                modality_weights: self.weights,
                media: self.media,
                hash_override,
            }
        }
    }

    pub(crate) fn allocate_and_price_inline_media(
        &mut self,
        source: &ValidatedMediaSource<'_>,
        detail: Option<&str>,
        pixel_bounds_obj: Option<&JsonObject>,
        doc_label: Option<&str>,
        env: &MediaExtractEnv<'_>,
        slot_counter: &mut MediaSlotCounter,
    ) -> (Option<usize>, String, Option<String>) {
        let inline_slot = allocate_inline_slot(source, Some(slot_counter));
        let is_non_en = env.locale != Locale::En;
        let (placeholder, en_placeholder) = match source.media_type {
            MediaType::Image => {
                self.image_seq += 1;
                let (min_px, max_px) =
                    pixel_bounds_obj.map_or((None, None), |o| extract_pixel_bounds(o, None));
                let (tokens, is_measured) = estimate_source_image_tokens(
                    source.header_b64.as_deref(),
                    detail,
                    env.model_name,
                    min_px,
                    max_px,
                    env.vision_registry,
                );
                self.weights.image += tokens;
                if !is_measured {
                    self.weights.unmeasured_image = true;
                }
                (
                    env.locale.format_image_placeholder(self.image_seq),
                    is_non_en.then(|| Locale::En.format_image_placeholder(self.image_seq)),
                )
            }
            MediaType::Audio => {
                self.audio_seq += 1;
                self.weights.audio +=
                    estimate_audio_tokens(source.size_bytes, source.mime_type.as_deref());
                (
                    env.locale.format_audio_placeholder(self.audio_seq),
                    is_non_en.then(|| Locale::En.format_audio_placeholder(self.audio_seq)),
                )
            }
            MediaType::Video => {
                self.video_seq += 1;
                self.weights.video += DEFAULT_MULTIMODAL_TOKENS;
                self.weights.unmeasured_video = true;
                (
                    env.locale.format_video_placeholder(self.video_seq, 0),
                    is_non_en.then(|| Locale::En.format_video_placeholder(self.video_seq, 0)),
                )
            }
            MediaType::Document => {
                self.file_seq += 1;
                self.weights.document += DEFAULT_DOCUMENT_TOKENS;
                let label = doc_label
                    .filter(|s| !s.is_empty())
                    .or(source.mime_type.as_deref())
                    .unwrap_or("document");
                (
                    env.locale
                        .format_document_placeholder(self.file_seq, label, source.size_bytes),
                    is_non_en.then(|| {
                        Locale::En.format_document_placeholder(
                            self.file_seq,
                            label,
                            source.size_bytes,
                        )
                    }),
                )
            }
        };
        (inline_slot, placeholder, en_placeholder)
    }
}

/// Walks a borrowed or owned [`ValueSlot`], appending strings/scalars into `acc` and
/// invoking `on_object` for each visited JSON object.
pub(crate) fn walk_content_item_slot(
    slot: ValueSlot<'_>,
    acc: &mut ExtractedBlockBody,
    on_object: &mut impl FnMut(ObjectSlot<'_>, &mut ExtractedBlockBody),
) {
    match slot {
        ValueSlot::Borrowed(Value::Null) | ValueSlot::Owned(Value::Null) => {}
        ValueSlot::Borrowed(Value::String(s)) => {
            if !s.is_empty() {
                acc.text.push_text(s.clone());
            }
        }
        ValueSlot::Owned(Value::String(s)) => {
            if !s.is_empty() {
                acc.text.push_text(std::mem::take(s));
            }
        }
        ValueSlot::Borrowed(Value::Object(obj)) => on_object(ObjectSlot::Borrowed(obj), acc),
        ValueSlot::Owned(Value::Object(obj)) => on_object(ObjectSlot::Owned(obj), acc),
        ValueSlot::Borrowed(Value::Array(arr)) => {
            for item in arr {
                walk_content_item_slot(ValueSlot::Borrowed(item), acc, on_object);
            }
        }
        ValueSlot::Owned(Value::Array(arr)) => {
            for item in arr.iter_mut() {
                walk_content_item_slot(ValueSlot::Owned(item), acc, on_object);
            }
        }
        other => acc.text.push_text(format_bounded_json(other.as_value())),
    }
}

pub(crate) struct MediaExtractEnv<'a> {
    pub(crate) model_name: &'a str,
    pub(crate) vision_registry: &'a VisionRegistry,
    pub(crate) locale: Locale,
    pub(crate) scope: MediaElideScope<'a>,
}

pub(crate) fn resolve_anthropic_image_source_deferred<'a>(
    obj: &'a JsonObject,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> (
    ValidatedMediaSource<'a>,
    Option<String>,
    Option<(MediaFieldLoc, DeferPreview)>,
) {
    let Some(src) = obj.get("source").and_then(Value::as_object) else {
        return resolve_image_media_source_deferred(obj, mode, scope);
    };
    let stype = value_to_trimmed_string(src.get("type")).to_ascii_lowercase();
    if stype == "url" || (stype.is_empty() && src.get("url").and_then(Value::as_str).is_some()) {
        let raw_url = src.get("url").and_then(Value::as_str).unwrap_or("");
        let (validated, defer) =
            sanitize_media_source_deferred(raw_url, MediaType::Image, None, mode, scope);
        return (
            validated,
            None,
            defer.map(|d| (MediaFieldLoc::Nested("source", "url"), d)),
        );
    }
    if stype == "file" {
        return (ValidatedMediaSource::empty(MediaType::Image), None, None);
    }
    if let Some(raw_data) = src.get("data").and_then(Value::as_str) {
        let mime = first_non_empty_str(src, &["media_type", "mediaType"])
            .or_else(|| first_non_empty_str(obj, &["media_type", "mediaType"]))
            .map(str::to_ascii_lowercase);
        let (validated, defer) = sanitize_media_source_deferred(
            raw_data,
            MediaType::Image,
            mime.as_deref(),
            mode,
            scope,
        );
        return (
            validated,
            None,
            defer.map(|d| (MediaFieldLoc::Nested("source", "data"), d)),
        );
    }
    (ValidatedMediaSource::empty(MediaType::Image), None, None)
}

pub(crate) fn detect_document_source_mime(
    obj: &JsonObject,
    src: &JsonObject,
    raw_data: &str,
    scope: MediaElideScope<'_>,
) -> Option<String> {
    detect_header_mime_from_raw(raw_data, scope).or_else(|| {
        first_non_empty_str(src, &["media_type", "mediaType"])
            .or_else(|| first_non_empty_str(obj, &["media_type", "mediaType"]))
            .map(str::to_ascii_lowercase)
    })
}

pub(crate) fn resolve_anthropic_document_inline_deferred<'a>(
    obj: &'a JsonObject,
    mode: PreviewMode,
    scope: MediaElideScope<'a>,
) -> Option<(
    ValidatedMediaSource<'a>,
    Option<(MediaFieldLoc, DeferPreview)>,
)> {
    let src = obj.get("source").and_then(Value::as_object)?;
    let stype = value_to_trimmed_string(src.get("type")).to_ascii_lowercase();
    if !(stype == "base64"
        || (stype.is_empty() && src.get("data").and_then(Value::as_str).is_some()))
    {
        return None;
    }
    let raw_data = src.get("data").and_then(Value::as_str)?;
    if raw_data.trim().is_empty() {
        return None;
    }
    let mime = detect_document_source_mime(obj, src, raw_data, scope)?;
    let media_type = classify_inline_media_type(&mime)?;
    let (validated, defer) =
        sanitize_media_source_deferred(raw_data, media_type, Some(&mime), mode, scope);
    Some((
        validated,
        defer.map(|d| (MediaFieldLoc::Nested("source", "data"), d)),
    ))
}

fn visit_anthropic_content_media<'a, B>(
    val: Option<&'a Value>,
    depth: usize,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    match val {
        Some(Value::Array(arr)) => {
            for item in arr {
                visit_anthropic_block_media(item, depth, include_preview, visitor)?;
            }
        }
        Some(obj_val @ Value::Object(_)) => {
            visit_anthropic_block_media(obj_val, depth, include_preview, visitor)?;
        }
        _ => {}
    }
    ControlFlow::Continue(())
}

fn visit_anthropic_block_media<'a, B>(
    block: &'a Value,
    depth: usize,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    let Some(obj) = block.as_object() else {
        return ControlFlow::Continue(());
    };
    let btype = obj
        .get("type")
        .and_then(Value::as_str)
        .map_or("", str::trim)
        .to_ascii_lowercase();
    let mode = PreviewMode::from_include_preview(include_preview);
    if btype == "image" {
        let (src, _, _) = resolve_anthropic_image_source_deferred(obj, mode, MediaElideScope::NONE);
        if src.is_inline_binary() {
            visitor(src)?;
        }
    } else if btype == "document" {
        if let Some(src_obj) = obj.get("source").and_then(Value::as_object)
            && value_to_trimmed_string(src_obj.get("type")).eq_ignore_ascii_case("content")
        {
            if depth < MAX_ANTHROPIC_MEDIA_DEPTH {
                visit_anthropic_content_media(
                    src_obj.get("content"),
                    depth + 1,
                    include_preview,
                    visitor,
                )?;
            }
        } else if let Some((src, _)) =
            resolve_anthropic_document_inline_deferred(obj, mode, MediaElideScope::NONE)
            && src.is_inline_binary()
        {
            visitor(src)?;
        }
    } else if matches!(
        btype.as_str(),
        "tool_result" | "mcp_tool_result" | "web_fetch_result" | "search_result"
    ) || (depth == 0 && is_anthropic_server_tool_result_type(&btype))
    {
        if depth < MAX_ANTHROPIC_MEDIA_DEPTH {
            visit_anthropic_content_media(obj.get("content"), depth + 1, include_preview, visitor)?;
        }
    } else if CONTENT_PART_TYPES.contains(&btype.as_str()) {
        visit_content_inline_media_sources(Some(block), include_preview, visitor)?;
    }
    ControlFlow::Continue(())
}

/// Visits inline binary media in exact Anthropic Messages slot order (`system` array, then `messages`).
pub(crate) fn visit_anthropic_root_inline_media<'a, B>(
    root: &'a JsonObject,
    include_preview: bool,
    visitor: &mut (impl FnMut(ValidatedMediaSource<'a>) -> ControlFlow<B> + ?Sized),
) -> ControlFlow<B> {
    if let Some(sys @ Value::Array(_)) = root.get("system") {
        visit_anthropic_content_media(Some(sys), 0, include_preview, visitor)?;
    }
    if let Some(messages) = root.get("messages").and_then(Value::as_array) {
        for msg_val in messages {
            if let Some(msg) = msg_val.as_object() {
                visit_anthropic_content_media(msg.get("content"), 0, include_preview, visitor)?;
            }
        }
    }
    ControlFlow::Continue(())
}
