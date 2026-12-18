//! Per-modality part extractors, zero-copy owned slot helpers, and token weight estimators.
//!
//! Backs [`crate::media::weights`] with image, audio, video, document, assistant-audio, and
//! generated-image extraction supporting both borrowed references and O(1) owned `String` moves.

use serde_json::Value;

use crate::locale::Locale;
use crate::media::dimensions::parse_inline_image_dimensions;
use crate::media::elide_dom::{MediaFieldLoc, parse_elided_media_token};
use crate::media::part_resolvers::{extract_pixel_bounds, resolve_image_media_source_deferred};
use crate::media::part_resolvers_av::{
    extract_video_frame_list, extract_video_frame_list_mut, resolve_audio_media_source_deferred,
    resolve_raw_base64_audio_deferred, resolve_single_video_source_deferred,
    resolve_video_frame_source_deferred,
};
use crate::media::slot::{ObjectSlot, ValueSlot};
use crate::media::source::{
    allocate_inline_slot, has_data_uri_prefix, has_http_prefix, split_data_uri_header,
    validate_and_measure_base64,
};
use crate::registry::vision::VisionRegistry;
use crate::types::media_scope::MediaElideScope;
use crate::types::{ChunkBody, ExtractedMedia, MediaSlotCounter, MediaType, ModalityWeights};

/// Accumulates display text parts while lazily tracking a parallel canonical English copy
/// whenever a non-English locale emits at least one synthetic media placeholder.
#[derive(Default)]
pub(crate) struct LocalizedTextAcc {
    display: Vec<String>,
    canonical_en: Option<Vec<String>>,
}

impl LocalizedTextAcc {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.display.is_empty()
    }

    /// Appends genuine user/model prose unchanged across locales.
    #[inline]
    pub(crate) fn push_text(&mut self, text: String) {
        if let Some(en) = &mut self.canonical_en {
            en.push(text.clone());
        }
        self.display.push(text);
    }

    /// Appends a synthetic placeholder paired with its optional canonical English counterpart.
    pub(crate) fn push_placeholder(&mut self, display: String, en_override: Option<String>) {
        match en_override {
            Some(en) if en != display => {
                let en_parts = self
                    .canonical_en
                    .get_or_insert_with(|| self.display.clone());
                en_parts.push(en);
                self.display.push(display);
            }
            _ => self.push_text(display),
        }
    }

    pub(crate) fn push_image_placeholder(&mut self, locale: Locale, seq: usize) {
        let display = locale.format_image_placeholder(seq);
        let en = (locale != Locale::En).then(|| Locale::En.format_image_placeholder(seq));
        self.push_placeholder(display, en);
    }

    pub(crate) fn push_audio_placeholder(&mut self, locale: Locale, seq: usize) {
        let display = locale.format_audio_placeholder(seq);
        let en = (locale != Locale::En).then(|| Locale::En.format_audio_placeholder(seq));
        self.push_placeholder(display, en);
    }

    pub(crate) fn push_video_placeholder(
        &mut self,
        locale: Locale,
        seq: usize,
        frame_count: usize,
    ) {
        let display = locale.format_video_placeholder(seq, frame_count);
        let en =
            (locale != Locale::En).then(|| Locale::En.format_video_placeholder(seq, frame_count));
        self.push_placeholder(display, en);
    }

    /// Takes the sole display part when only one plain-text part was accumulated.
    pub(crate) fn try_take_single_plain(&mut self) -> Option<String> {
        if self.display.len() == 1 && self.canonical_en.is_none() {
            self.display.pop()
        } else {
            None
        }
    }

    /// Joins accumulated parts with `sep`, returning `(display, optional_canonical_en)`.
    pub(crate) fn into_joined(self, sep: &str) -> (String, Option<String>) {
        let display = self.display.join(sep);
        let en = self.canonical_en.map(|parts| parts.join(sep));
        (display, en)
    }
}

/// Extracted message/part body paired with Stage-0 span id, modality weights, media, and
/// optional canonical English hash source for localized synthetic media placeholders.
#[derive(Debug, Clone, Default)]
pub(crate) struct ExtractedContentBody {
    pub(crate) content: ChunkBody,
    pub(crate) precomputed_span_id: Option<u32>,
    pub(crate) modality_weights: ModalityWeights,
    pub(crate) media: Vec<ExtractedMedia>,
    pub(crate) hash_override: Option<String>,
}

/// Extracted assistant `audio` payload with optional canonical English hash override.
#[derive(Debug, Clone, Default)]
pub(crate) struct AssistantAudioExtract {
    pub(crate) text: String,
    pub(crate) hash_override: Option<String>,
    pub(crate) tokens: u64,
    pub(crate) media: Option<ExtractedMedia>,
}

pub(crate) const DEFAULT_MULTIMODAL_TOKENS: u64 = 256;
pub(crate) const DEFAULT_DOCUMENT_TOKENS: u64 = 1600;
const UNCOMPRESSED_AUDIO_BYTES_PER_TOKEN: u64 = 1280;
const COMPRESSED_AUDIO_BYTES_PER_TOKEN: u64 = 640;

pub(crate) fn estimate_audio_tokens(size_bytes: Option<usize>, mime_type: Option<&str>) -> u64 {
    let Some(bytes) = size_bytes.filter(|&b| b > 0) else {
        return DEFAULT_MULTIMODAL_TOKENS;
    };
    let bytes_per_token = match mime_type {
        Some("audio/wav" | "audio/x-wav" | "audio/wave" | "audio/pcm") => {
            UNCOMPRESSED_AUDIO_BYTES_PER_TOKEN
        }
        _ => COMPRESSED_AUDIO_BYTES_PER_TOKEN,
    };
    ((bytes as u64) / bytes_per_token).max(DEFAULT_MULTIMODAL_TOKENS)
}

pub(crate) fn estimate_source_image_tokens(
    header_b64: Option<&str>,
    detail: Option<&str>,
    model_name: &str,
    min_pixels: Option<u64>,
    max_pixels: Option<u64>,
    vision_registry: &VisionRegistry,
) -> (u64, bool) {
    let dims = header_b64.and_then(parse_inline_image_dimensions);
    let est = vision_registry.estimate(model_name, detail, dims, min_pixels, max_pixels);
    (est.tokens, est.is_measured)
}

pub(crate) fn extract_image_part_slot(
    slot: ObjectSlot<'_>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: Option<&mut MediaSlotCounter>,
    scope: MediaElideScope<'_>,
) -> (ExtractedMedia, u64, bool) {
    let mode = slot.preview_mode();
    let (preview_url, mime_type, detail, size_bytes, inline_slot, tokens, is_measured, deferred) = {
        let item = slot.as_ref();
        let (source, detail, deferred) = resolve_image_media_source_deferred(item, mode, scope);
        let (min_px, max_px) = extract_pixel_bounds(item, item.get("image_url"));
        let (tokens, is_measured) = estimate_source_image_tokens(
            source.header_b64.as_deref(),
            detail.as_deref(),
            model_name,
            min_px,
            max_px,
            vision_registry,
        );
        let inline_slot = allocate_inline_slot(&source, slot_counter);
        (
            source.preview_url,
            source.mime_type,
            detail,
            source.size_bytes,
            inline_slot,
            tokens,
            is_measured,
            deferred,
        )
    };
    let url = slot.materialize_preview(preview_url, deferred, mime_type.as_deref());
    let media = ExtractedMedia {
        media_type: MediaType::Image,
        url,
        mime_type,
        detail,
        size_bytes,
        slot: inline_slot,
    };
    (media, tokens, is_measured)
}

pub(crate) fn extract_audio_part_slot(
    slot: ObjectSlot<'_>,
    slot_counter: Option<&mut MediaSlotCounter>,
    scope: MediaElideScope<'_>,
) -> (ExtractedMedia, u64) {
    let mode = slot.preview_mode();
    let (preview_url, mime_type, size_bytes, inline_slot, tokens, deferred) = {
        let (source, deferred) = resolve_audio_media_source_deferred(slot.as_ref(), mode, scope);
        let tokens = estimate_audio_tokens(source.size_bytes, source.mime_type.as_deref());
        let inline_slot = allocate_inline_slot(&source, slot_counter);
        (
            source.preview_url,
            source.mime_type,
            source.size_bytes,
            inline_slot,
            tokens,
            deferred,
        )
    };
    let url = slot.materialize_preview(preview_url, deferred, mime_type.as_deref());
    let media = ExtractedMedia {
        media_type: MediaType::Audio,
        url,
        mime_type,
        detail: None,
        size_bytes,
        slot: inline_slot,
    };
    (media, tokens)
}

fn extract_video_frames_iter<'a>(
    frames: impl IntoIterator<Item = ValueSlot<'a>>,
    pixel_bounds: (Option<u64>, Option<u64>),
    model_name: &str,
    vision_registry: &VisionRegistry,
    mut slot_counter: Option<&mut MediaSlotCounter>,
    scope: MediaElideScope<'_>,
) -> (Vec<ExtractedMedia>, u64, bool, usize) {
    let (min_px, max_px) = pixel_bounds;
    let mut media_list = Vec::new();
    let mut frame_tokens_list = Vec::new();
    let mut all_measured = true;

    for frame_slot in frames {
        let mode = frame_slot.preview_mode();
        let Some(frame_str) = frame_slot.as_value().as_str() else {
            continue;
        };
        if frame_str.trim().is_empty() {
            continue;
        }
        let (
            media_type,
            preview_url,
            mime_type,
            size_bytes,
            inline_slot,
            frame_tokens,
            measured,
            defer,
        ) = {
            let (source, defer) = resolve_video_frame_source_deferred(frame_str, mode, scope);
            let header = (source.media_type == MediaType::Image)
                .then_some(source.header_b64.as_deref())
                .flatten();
            let (frame_tokens, measured) = estimate_source_image_tokens(
                header,
                None,
                model_name,
                min_px,
                max_px,
                vision_registry,
            );
            let inline_slot = allocate_inline_slot(&source, slot_counter.as_deref_mut());
            (
                source.media_type,
                source.preview_url,
                source.mime_type,
                source.size_bytes,
                inline_slot,
                frame_tokens,
                measured,
                defer,
            )
        };
        let url = frame_slot.materialize_string_preview(preview_url, defer, mime_type.as_deref());
        frame_tokens_list.push(frame_tokens);
        if !measured {
            all_measured = false;
        }
        media_list.push(ExtractedMedia {
            media_type,
            url,
            mime_type,
            detail: None,
            size_bytes,
            slot: inline_slot,
        });
    }

    let frame_count = frame_tokens_list.len();
    if frame_count == 0 {
        return (
            vec![ExtractedMedia {
                media_type: MediaType::Video,
                url: None,
                mime_type: None,
                detail: None,
                size_bytes: None,
                slot: None,
            }],
            DEFAULT_MULTIMODAL_TOKENS,
            false,
            0,
        );
    }
    let video_tokens = if frame_count == 1 {
        frame_tokens_list[0]
    } else {
        let mut paired = 0u64;
        let mut idx = 0usize;
        while idx + 1 < frame_count {
            paired += (frame_tokens_list[idx] + frame_tokens_list[idx + 1]).div_ceil(2);
            idx += 2;
        }
        if frame_count % 2 == 1 {
            paired += frame_tokens_list[frame_count - 1];
        }
        paired.max(4)
    };
    (media_list, video_tokens, all_measured, frame_count)
}

pub(crate) fn extract_video_part_slot(
    slot: ObjectSlot<'_>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: Option<&mut MediaSlotCounter>,
    scope: MediaElideScope<'_>,
) -> (Vec<ExtractedMedia>, u64, bool, usize) {
    if extract_video_frame_list(slot.as_ref()).is_some() {
        let pixel_bounds = extract_pixel_bounds(slot.as_ref(), None);
        return match slot {
            ObjectSlot::Borrowed(item) => {
                let frames = extract_video_frame_list(item).unwrap_or(&[]);
                extract_video_frames_iter(
                    frames.iter().map(ValueSlot::Borrowed),
                    pixel_bounds,
                    model_name,
                    vision_registry,
                    slot_counter,
                    scope,
                )
            }
            ObjectSlot::Owned(item) => {
                let frames = extract_video_frame_list_mut(item).unwrap_or(&mut []);
                extract_video_frames_iter(
                    frames.iter_mut().map(ValueSlot::Owned),
                    pixel_bounds,
                    model_name,
                    vision_registry,
                    slot_counter,
                    scope,
                )
            }
        };
    }

    let mode = slot.preview_mode();
    let (preview_url, mime_type, size_bytes, inline_slot, deferred) = {
        let (source, deferred) = resolve_single_video_source_deferred(slot.as_ref(), mode, scope);
        let inline_slot = allocate_inline_slot(&source, slot_counter);
        (
            source.preview_url,
            source.mime_type,
            source.size_bytes,
            inline_slot,
            deferred,
        )
    };
    let url = slot.materialize_preview(preview_url, deferred, mime_type.as_deref());
    (
        vec![ExtractedMedia {
            media_type: MediaType::Video,
            url,
            mime_type,
            detail: None,
            size_bytes,
            slot: inline_slot,
        }],
        DEFAULT_MULTIMODAL_TOKENS,
        false,
        0,
    )
}

pub(crate) fn format_document_placeholder(
    filename: &str,
    file_id: &str,
    detected_mime: Option<&str>,
    raw_data: &str,
    file_seq: usize,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> (String, Option<String>, u64) {
    let mut size_bytes: Option<usize> = None;
    if !raw_data.is_empty() {
        if let Some(elided) = parse_elided_media_token(raw_data, scope.tag) {
            size_bytes = elided.valid_size_bytes();
        } else if let Some((_, pre, _)) = scope.media_span_meta(raw_data) {
            size_bytes = Some(pre.size_bytes());
        } else if let Some((_, body_start)) = split_data_uri_header(raw_data) {
            size_bytes = validate_and_measure_base64(raw_data, body_start);
        } else if !has_http_prefix(raw_data) && !has_data_uri_prefix(raw_data) {
            size_bytes = validate_and_measure_base64(raw_data, 0);
        }
    }
    let label = if !filename.is_empty() {
        filename
    } else if !file_id.is_empty() {
        file_id
    } else {
        detected_mime
            .filter(|m| !m.is_empty())
            .unwrap_or("document")
    };
    let placeholder = locale.format_document_placeholder(file_seq, label, size_bytes);
    let en_override = (locale != Locale::En)
        .then(|| Locale::En.format_document_placeholder(file_seq, label, size_bytes));
    (placeholder, en_override, DEFAULT_DOCUMENT_TOKENS)
}

pub(crate) fn extract_assistant_audio_scoped(
    audio_field: Option<&Value>,
    slot_counter: Option<&mut MediaSlotCounter>,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> AssistantAudioExtract {
    let Some(audio_obj) = audio_field.and_then(Value::as_object) else {
        return AssistantAudioExtract::default();
    };
    extract_assistant_audio_slot(ObjectSlot::Borrowed(audio_obj), slot_counter, locale, scope)
}

pub(crate) fn extract_assistant_audio_owned_scoped(
    audio_field: Option<&mut Value>,
    slot_counter: Option<&mut MediaSlotCounter>,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> AssistantAudioExtract {
    let Some(audio_obj) = audio_field.and_then(Value::as_object_mut) else {
        return AssistantAudioExtract::default();
    };
    extract_assistant_audio_slot(ObjectSlot::Owned(audio_obj), slot_counter, locale, scope)
}

fn extract_assistant_audio_slot(
    slot: ObjectSlot<'_>,
    slot_counter: Option<&mut MediaSlotCounter>,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> AssistantAudioExtract {
    let mode = slot.preview_mode();
    let transcript = slot
        .as_ref()
        .get("transcript")
        .and_then(Value::as_str)
        .map_or("", str::trim)
        .to_string();

    let inline_result = {
        let audio_obj = slot.as_ref();
        if let Some(raw_data) = audio_obj.get("data").and_then(Value::as_str)
            && !raw_data.trim().is_empty()
        {
            let (source, defer) =
                resolve_raw_base64_audio_deferred(raw_data, audio_obj.get("format"), mode, scope);
            if source.is_inline_binary() {
                let tokens = estimate_audio_tokens(source.size_bytes, source.mime_type.as_deref());
                let inline_slot = allocate_inline_slot(&source, slot_counter);
                Some((
                    source.preview_url,
                    source.mime_type,
                    source.size_bytes,
                    inline_slot,
                    tokens,
                    defer,
                ))
            } else {
                None
            }
        } else {
            None
        }
    };

    if let Some((preview_url, mime_type, size_bytes, inline_slot, tokens, defer)) = inline_result {
        let url = slot.materialize_preview(
            preview_url,
            defer.map(|d| (MediaFieldLoc::Top("data"), d)),
            mime_type.as_deref(),
        );
        let media = ExtractedMedia {
            media_type: MediaType::Audio,
            url,
            mime_type,
            detail: None,
            size_bytes,
            slot: inline_slot,
        };
        return AssistantAudioExtract {
            text: transcript,
            hash_override: None,
            tokens,
            media: Some(media),
        };
    }

    let audio_id = slot
        .as_ref()
        .get("id")
        .and_then(Value::as_str)
        .map_or("", str::trim);
    if !transcript.is_empty() {
        return AssistantAudioExtract {
            text: transcript,
            ..AssistantAudioExtract::default()
        };
    }
    if !audio_id.is_empty() {
        return AssistantAudioExtract {
            text: locale.format_audio_reply_placeholder(audio_id),
            hash_override: (locale != Locale::En)
                .then(|| Locale::En.format_audio_reply_placeholder(audio_id)),
            tokens: DEFAULT_MULTIMODAL_TOKENS,
            media: None,
        };
    }
    AssistantAudioExtract::default()
}
