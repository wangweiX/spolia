//! Multimodal content part extraction, Base64 stripping, placeholders, and modality weights.
//!
//! Orchestrates borrowed and zero-copy owned content extraction while delegating per-modality part
//! handling to [`crate::media::weights_parts`].

use serde_json::Value;

use crate::locale::Locale;
use crate::media::elide_dom::{DeferPreview, MediaFieldLoc};
use crate::media::part_resolvers::{
    extract_pixel_bounds, inspect_file_part_descriptor_deferred,
    resolve_generated_image_source_deferred,
};
use crate::media::slot::{ObjectSlot, ValueSlot};
use crate::media::source::{
    CONTENT_PART_TYPES, IMAGE_CONTENT_PART_TYPES, allocate_inline_slot, classify_inline_media_type,
    sanitize_media_source_deferred,
};
use crate::media::weights_parts::{
    DEFAULT_DOCUMENT_TOKENS, DEFAULT_MULTIMODAL_TOKENS, ExtractedContentBody, LocalizedTextAcc,
    estimate_audio_tokens, estimate_source_image_tokens, extract_audio_part_slot,
    extract_image_part_slot, extract_video_part_slot, format_document_placeholder,
};
use crate::registry::vision::VisionRegistry;
use crate::types::json_util::{JsonObject, format_bounded_json};
use crate::types::media_scope::MediaElideScope;
use crate::types::{ChunkBody, ExtractedMedia, MediaSlotCounter, MediaType, ModalityWeights};

fn finish_generated_image_media(
    url: Option<String>,
    mime_type: Option<String>,
    size_bytes: Option<usize>,
    slot: Option<usize>,
    tokens: u64,
    is_measured: bool,
    locale: Locale,
) -> (String, Option<String>, ModalityWeights, Vec<ExtractedMedia>) {
    let media = ExtractedMedia {
        media_type: MediaType::Image,
        url,
        mime_type,
        detail: None,
        size_bytes,
        slot,
    };
    (
        locale.format_image_placeholder(1),
        (locale != Locale::En).then(|| Locale::En.format_image_placeholder(1)),
        ModalityWeights {
            image: tokens,
            unmeasured_image: !is_measured,
            ..ModalityWeights::default()
        },
        vec![media],
    )
}

/// Extracts `image_generation_call.result` via a unified borrowed/owned [`ObjectSlot`], moving
/// valid payloads in O(1) when owned while leaving invalid results intact for fallback formatting.
pub(crate) fn extract_generated_image_media_slot(
    slot: ObjectSlot<'_>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: Option<&mut MediaSlotCounter>,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> (String, Option<String>, ModalityWeights, Vec<ExtractedMedia>) {
    let mode = slot.preview_mode();
    let resolved = {
        let obj = slot.as_ref();
        let (source, defer) = resolve_generated_image_source_deferred(
            obj.get("result"),
            obj.get("output_format"),
            mode,
            scope,
        );
        if source.preview_url.is_none() && source.size_bytes.is_none() && defer.is_none() {
            None
        } else {
            let (tokens, is_measured) = estimate_source_image_tokens(
                source.header_b64.as_deref(),
                None,
                model_name,
                None,
                None,
                vision_registry,
            );
            let inline_slot = allocate_inline_slot(&source, slot_counter);
            Some((
                source.preview_url,
                source.mime_type,
                source.size_bytes,
                inline_slot,
                tokens,
                is_measured,
                defer,
            ))
        }
    };
    let Some((preview_url, mime_type, size_bytes, inline_slot, tokens, is_measured, defer)) =
        resolved
    else {
        return (String::new(), None, ModalityWeights::default(), Vec::new());
    };
    let url = slot.materialize_preview(
        preview_url,
        defer.map(|d| (MediaFieldLoc::Top("result"), d)),
        mime_type.as_deref(),
    );
    finish_generated_image_media(
        url,
        mime_type,
        size_bytes,
        inline_slot,
        tokens,
        is_measured,
        locale,
    )
}

fn is_known_content_part_object(obj: &JsonObject) -> bool {
    let part_type = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    CONTENT_PART_TYPES.contains(&part_type.as_str())
}

fn is_plain_text_part_obj(obj: &JsonObject) -> bool {
    obj.get("type").and_then(Value::as_str).is_some_and(|t| {
        t.eq_ignore_ascii_case("text")
            || t.eq_ignore_ascii_case("input_text")
            || t.eq_ignore_ascii_case("output_text")
    })
}

fn try_resolve_plain_text_part_slot(
    slot: &mut ValueSlot<'_>,
    scope: MediaElideScope<'_>,
) -> Option<(ChunkBody, Option<u32>)> {
    match slot {
        ValueSlot::Owned(Value::String(s)) => {
            Some(scope.resolve_chunk_body_owned(std::mem::take(s)))
        }
        ValueSlot::Borrowed(Value::String(s)) => Some(scope.resolve_chunk_body_borrowed(s)),
        ValueSlot::Owned(Value::Object(obj)) if is_plain_text_part_obj(obj) => {
            let Value::String(s) = obj.get_mut("text")? else {
                return None;
            };
            Some(scope.resolve_chunk_body_owned(std::mem::take(s)))
        }
        ValueSlot::Borrowed(Value::Object(obj)) if is_plain_text_part_obj(obj) => {
            Some(scope.resolve_chunk_body_borrowed(obj.get("text")?.as_str()?))
        }
        _ => None,
    }
}

pub(crate) fn extract_content_body_slot(
    content: Option<ValueSlot<'_>>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: Option<&mut MediaSlotCounter>,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> ExtractedContentBody {
    let Some(content_slot) = content else {
        return ExtractedContentBody::default();
    };
    match content_slot {
        ValueSlot::Borrowed(Value::Null) | ValueSlot::Owned(Value::Null) => {
            ExtractedContentBody::default()
        }
        ValueSlot::Borrowed(Value::String(s)) => {
            let (body, span_id) = scope.resolve_chunk_body_borrowed(s);
            ExtractedContentBody {
                content: body,
                precomputed_span_id: span_id,
                ..ExtractedContentBody::default()
            }
        }
        ValueSlot::Owned(val @ Value::String(_)) => {
            let owned = match val {
                Value::String(s) => std::mem::take(s),
                _ => String::new(),
            };
            let (body, span_id) = scope.resolve_chunk_body_owned(owned);
            if !body.is_blank() {
                *val = Value::Bool(true);
            }
            ExtractedContentBody {
                content: body,
                precomputed_span_id: span_id,
                ..ExtractedContentBody::default()
            }
        }
        arr_slot if arr_slot.as_value().is_array() => {
            let mut items = arr_slot.into_array_items().unwrap_or_default();
            if items.len() == 1
                && let Some((body, span_id)) =
                    try_resolve_plain_text_part_slot(&mut items[0], scope)
            {
                return ExtractedContentBody {
                    content: body,
                    precomputed_span_id: span_id,
                    ..ExtractedContentBody::default()
                };
            }
            let (text, hash_override, modality_weights, media) = extract_content_items(
                items,
                model_name,
                vision_registry,
                slot_counter,
                locale,
                scope,
            );
            ExtractedContentBody {
                content: ChunkBody::Text(text),
                precomputed_span_id: None,
                modality_weights,
                media,
                hash_override,
            }
        }
        mut obj_slot if obj_slot.as_value().is_object() => {
            if let Some((body, span_id)) = try_resolve_plain_text_part_slot(&mut obj_slot, scope) {
                return ExtractedContentBody {
                    content: body,
                    precomputed_span_id: span_id,
                    ..ExtractedContentBody::default()
                };
            }
            if !obj_slot
                .as_object()
                .is_some_and(is_known_content_part_object)
            {
                return ExtractedContentBody {
                    content: ChunkBody::Text(format_bounded_json(obj_slot.as_value())),
                    ..ExtractedContentBody::default()
                };
            }
            let (text, hash_override, modality_weights, media) = extract_content_items(
                std::iter::once(obj_slot),
                model_name,
                vision_registry,
                slot_counter,
                locale,
                scope,
            );
            ExtractedContentBody {
                content: ChunkBody::Text(text),
                precomputed_span_id: None,
                modality_weights,
                media,
                hash_override,
            }
        }
        other => ExtractedContentBody {
            content: ChunkBody::Text(format_bounded_json(other.as_value())),
            ..ExtractedContentBody::default()
        },
    }
}

/// Extracts typed [`ExtractedContentBody`] from a mutable `content` JSON value, moving plain text
/// and inline media payloads in O(1).
pub(crate) fn extract_content_body_owned_scoped(
    content: Option<&mut Value>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: Option<&mut MediaSlotCounter>,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> ExtractedContentBody {
    extract_content_body_slot(
        content.map(ValueSlot::Owned),
        model_name,
        vision_registry,
        slot_counter,
        locale,
        scope,
    )
}

pub(crate) fn extract_content_body_scoped(
    content: Option<&Value>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: Option<&mut MediaSlotCounter>,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> ExtractedContentBody {
    extract_content_body_slot(
        content.map(ValueSlot::Borrowed),
        model_name,
        vision_registry,
        slot_counter,
        locale,
        scope,
    )
}

#[derive(Default)]
struct ModalitySeqs {
    image: usize,
    audio: usize,
    video: usize,
    file: usize,
}

#[derive(Clone, Copy)]
struct ContentPartEnv<'a> {
    model_name: &'a str,
    vision_registry: &'a VisionRegistry,
    locale: Locale,
    scope: MediaElideScope<'a>,
}

#[inline]
fn localized_pair(locale: Locale, fmt: impl Fn(Locale) -> String) -> (String, Option<String>) {
    (fmt(locale), (locale != Locale::En).then(|| fmt(Locale::En)))
}

enum FilePartOutcome {
    Inline {
        media_type: MediaType,
        preview_url: Option<String>,
        mime_type: Option<String>,
        size_bytes: Option<usize>,
        inline_slot: Option<usize>,
        placeholder: (String, Option<String>),
        deferred: Option<(MediaFieldLoc, DeferPreview)>,
    },
    Document {
        placeholder: (String, Option<String>),
        doc_tokens: u64,
    },
}

fn extract_file_part_slot(
    obj_slot: ObjectSlot<'_>,
    env: ContentPartEnv<'_>,
    slot_counter: Option<&mut MediaSlotCounter>,
    seqs: &mut ModalitySeqs,
    weights: &mut ModalityWeights,
) -> (String, Option<String>, Option<ExtractedMedia>) {
    let mode = obj_slot.preview_mode();
    let outcome = {
        let obj = obj_slot.as_ref();
        let (desc, raw_loc) = inspect_file_part_descriptor_deferred(obj, env.scope);
        let inline_kind = desc
            .detected_mime
            .as_deref()
            .filter(|_| !desc.raw_data.is_empty())
            .and_then(|mime| classify_inline_media_type(mime).map(|mt| (mt, mime)));
        let valid_inline = inline_kind.and_then(|(media_type, mime)| {
            let (source, defer) = sanitize_media_source_deferred(
                desc.raw_data,
                media_type,
                Some(mime),
                mode,
                env.scope,
            );
            if media_type == MediaType::Document
                && !source.is_inline_binary()
                && source.preview_url.is_none()
                && defer.is_none()
            {
                None
            } else {
                Some((media_type, mime, source, defer))
            }
        });
        if let Some((media_type, mime, source, defer)) = valid_inline {
            let inline_slot = allocate_inline_slot(&source, slot_counter);
            let placeholder = match media_type {
                MediaType::Image => {
                    seqs.image += 1;
                    let (min_px, max_px) = extract_pixel_bounds(obj, None);
                    let (tokens, is_measured) = estimate_source_image_tokens(
                        source.header_b64.as_deref(),
                        None,
                        env.model_name,
                        min_px,
                        max_px,
                        env.vision_registry,
                    );
                    weights.image += tokens;
                    weights.unmeasured_image |= !is_measured;
                    localized_pair(env.locale, |l| l.format_image_placeholder(seqs.image))
                }
                MediaType::Audio => {
                    seqs.audio += 1;
                    weights.audio +=
                        estimate_audio_tokens(source.size_bytes, source.mime_type.as_deref());
                    localized_pair(env.locale, |l| l.format_audio_placeholder(seqs.audio))
                }
                MediaType::Video => {
                    seqs.video += 1;
                    weights.video += DEFAULT_MULTIMODAL_TOKENS;
                    weights.unmeasured_video = true;
                    localized_pair(env.locale, |l| l.format_video_placeholder(seqs.video, 0))
                }
                MediaType::Document => {
                    seqs.file += 1;
                    weights.document += DEFAULT_DOCUMENT_TOKENS;
                    let label = if !desc.filename.is_empty() {
                        desc.filename
                    } else if !desc.file_id.is_empty() {
                        desc.file_id
                    } else {
                        mime
                    };
                    localized_pair(env.locale, |l| {
                        l.format_document_placeholder(seqs.file, label, source.size_bytes)
                    })
                }
            };
            FilePartOutcome::Inline {
                media_type,
                preview_url: source.preview_url,
                mime_type: source.mime_type,
                size_bytes: source.size_bytes,
                inline_slot,
                placeholder,
                deferred: raw_loc.zip(defer),
            }
        } else {
            seqs.file += 1;
            let (disp, en, doc_tokens) = format_document_placeholder(
                desc.filename,
                desc.file_id,
                desc.detected_mime.as_deref(),
                desc.raw_data,
                seqs.file,
                env.locale,
                env.scope,
            );
            FilePartOutcome::Document {
                placeholder: (disp, en),
                doc_tokens,
            }
        }
    };
    match outcome {
        FilePartOutcome::Inline {
            media_type,
            preview_url,
            mime_type,
            size_bytes,
            inline_slot,
            placeholder: (disp, en),
            deferred,
        } => {
            let url = obj_slot.materialize_preview(preview_url, deferred, mime_type.as_deref());
            (
                disp,
                en,
                Some(ExtractedMedia {
                    media_type,
                    url,
                    mime_type,
                    detail: None,
                    size_bytes,
                    slot: inline_slot,
                }),
            )
        }
        FilePartOutcome::Document {
            placeholder: (disp, en),
            doc_tokens,
        } => {
            weights.document += doc_tokens;
            (disp, en, None)
        }
    }
}

fn extract_content_items<'a>(
    items: impl IntoIterator<Item = ValueSlot<'a>>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    mut slot_counter: Option<&mut MediaSlotCounter>,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> (String, Option<String>, ModalityWeights, Vec<ExtractedMedia>) {
    let mut parts = LocalizedTextAcc::default();
    let mut media_items: Vec<ExtractedMedia> = Vec::new();
    let mut weights = ModalityWeights::default();
    let mut seqs = ModalitySeqs::default();
    let env = ContentPartEnv {
        model_name,
        vision_registry,
        locale,
        scope,
    };

    for item in items {
        let mut obj_slot = match item.into_object() {
            Ok(obj) => obj,
            Err(ValueSlot::Borrowed(Value::String(s))) => {
                parts.push_text(s.clone());
                continue;
            }
            Err(ValueSlot::Owned(Value::String(s))) => {
                parts.push_text(std::mem::take(s));
                continue;
            }
            Err(other) => {
                parts.push_text(other.as_value().to_string());
                continue;
            }
        };

        let part_type = obj_slot
            .as_ref()
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(part_type.as_str(), "text" | "input_text" | "output_text") {
            if let Some(val) = obj_slot.take_non_empty_str(&["text"]) {
                parts.push_text(val);
            }
        } else if part_type == "logs" {
            if let Some(val) = obj_slot.take_non_empty_str(&["logs", "text"]) {
                parts.push_text(val);
            }
        } else if part_type == "refusal" {
            if let Some(val) = obj_slot.take_non_empty_str(&["refusal", "text"]) {
                parts.push_text(val);
            }
        } else if IMAGE_CONTENT_PART_TYPES.contains(&part_type.as_str()) {
            seqs.image += 1;
            let (media, tokens, is_measured) = extract_image_part_slot(
                obj_slot,
                model_name,
                vision_registry,
                slot_counter.as_deref_mut(),
                scope,
            );
            weights.image += tokens;
            if !is_measured {
                weights.unmeasured_image = true;
            }
            media_items.push(media);
            parts.push_image_placeholder(locale, seqs.image);
        } else if matches!(part_type.as_str(), "input_audio" | "audio_url" | "audio") {
            seqs.audio += 1;
            let (media, a_tokens) =
                extract_audio_part_slot(obj_slot, slot_counter.as_deref_mut(), scope);
            weights.audio += a_tokens;
            media_items.push(media);
            parts.push_audio_placeholder(locale, seqs.audio);
        } else if matches!(part_type.as_str(), "video_url" | "input_video" | "video") {
            seqs.video += 1;
            let (v_media, v_tokens, v_measured, frame_count) = extract_video_part_slot(
                obj_slot,
                model_name,
                vision_registry,
                slot_counter.as_deref_mut(),
                scope,
            );
            weights.video += v_tokens;
            if !v_measured {
                weights.unmeasured_video = true;
            }
            media_items.extend(v_media);
            parts.push_video_placeholder(locale, seqs.video, frame_count);
        } else if matches!(part_type.as_str(), "file" | "input_file") {
            let (placeholder, en_override, media_opt) = extract_file_part_slot(
                obj_slot,
                env,
                slot_counter.as_deref_mut(),
                &mut seqs,
                &mut weights,
            );
            parts.push_placeholder(placeholder, en_override);
            if let Some(media) = media_opt {
                media_items.push(media);
            }
        } else {
            let serialized = serde_json::to_string(obj_slot.as_ref())
                .unwrap_or_else(|_| "\"[deeply nested content]\"".to_string());
            parts.push_text(serialized);
        }
    }

    let (text, hash_override) = parts.into_joined("\n");
    (text, hash_override, weights, media_items)
}
