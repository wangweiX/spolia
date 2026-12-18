//! Zero-copy content block extraction for Anthropic `image`, `document`, `search_result`, and `container_upload`.
//!
//! Pairs with [`crate::protocols::anthropic_media`] to keep every protocol helper strictly below 600 lines.

use serde_json::Value;

use crate::media::part_resolvers::extract_pixel_bounds;
use crate::media::slot::{ObjectSlot, ValueSlot};
use crate::media::source::{CONTENT_PART_TYPES, allocate_inline_slot, has_http_prefix};
use crate::media::weights::{extract_content_body_owned_scoped, extract_content_body_scoped};
use crate::media::weights_parts::{estimate_source_image_tokens, format_document_placeholder};
use crate::protocols::anthropic_media::{
    ExtractedBlockBody, MAX_ANTHROPIC_MEDIA_DEPTH, MediaExtractEnv, detect_document_source_mime,
    resolve_anthropic_document_inline_deferred, resolve_anthropic_image_source_deferred,
    walk_content_item_slot,
};
use crate::tools::json_repair::value_to_trimmed_string;
use crate::types::json_util::{first_non_empty_str, format_bounded_json};
use crate::types::{ExtractedMedia, MediaSlotCounter, MediaType};

fn push_image_block(
    slot: ObjectSlot<'_>,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    let mode = slot.preview_mode();
    let (preview_url, mime_type, detail, size_bytes, inline_slot, tokens, is_measured, deferred) = {
        let obj = slot.as_ref();
        let (source, detail, deferred) =
            resolve_anthropic_image_source_deferred(obj, mode, env.scope);
        let (min_px, max_px) = extract_pixel_bounds(obj, obj.get("image_url"));
        let (tokens, is_measured) = estimate_source_image_tokens(
            source.header_b64.as_deref(),
            detail.as_deref(),
            env.model_name,
            min_px,
            max_px,
            env.vision_registry,
        );
        let inline_slot = allocate_inline_slot(&source, Some(slot_counter));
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
    acc.image_seq += 1;
    acc.weights.image += tokens;
    if !is_measured {
        acc.weights.unmeasured_image = true;
    }
    acc.media.push(ExtractedMedia {
        media_type: MediaType::Image,
        url,
        mime_type,
        detail,
        size_bytes,
        slot: inline_slot,
    });
    acc.text.push_image_placeholder(env.locale, acc.image_seq);
}

fn push_document_block(
    mut slot: ObjectSlot<'_>,
    depth: usize,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    let title = first_non_empty_str(slot.as_ref(), &["title", "filename"]).map(str::to_string);
    let context = first_non_empty_str(slot.as_ref(), &["context"]).map(str::to_string);
    let stype = slot
        .as_ref()
        .get("source")
        .and_then(Value::as_object)
        .map(|s| value_to_trimmed_string(s.get("type")).to_ascii_lowercase())
        .unwrap_or_default();

    if stype == "text" {
        if let Some(t) = title {
            acc.text.push_text(t);
        }
        if let Some(c) = context {
            acc.text.push_text(c);
        }
        if let Some(data) = slot
            .take_nested_str("source", "data")
            .filter(|s| !s.is_empty())
        {
            acc.text.push_text(data);
        }
        return;
    }

    if stype == "content" {
        if let Some(t) = title {
            acc.text.push_text(t);
        }
        if let Some(c) = context {
            acc.text.push_text(c);
        }
        if depth < MAX_ANTHROPIC_MEDIA_DEPTH
            && let Some(nested) = slot.get_nested_slot("source", "content")
        {
            extract_content_slot_into(nested, depth + 1, env, slot_counter, acc);
        }
        return;
    }

    let mode = slot.preview_mode();
    let inline = {
        let obj = slot.as_ref();
        resolve_anthropic_document_inline_deferred(obj, mode, env.scope).and_then(
            |(source, defer)| {
                if source.media_type == MediaType::Document
                    && !source.is_inline_binary()
                    && source.preview_url.is_none()
                    && defer.is_none()
                {
                    return None;
                }
                let doc_label = title.as_deref().or_else(|| {
                    obj.get("source")
                        .and_then(Value::as_object)
                        .and_then(|s| first_non_empty_str(s, &["file_id"]))
                        .or_else(|| first_non_empty_str(obj, &["file_id"]))
                });
                let (inline_slot, placeholder, en_placeholder) = acc
                    .allocate_and_price_inline_media(
                        &source,
                        None,
                        Some(obj),
                        doc_label,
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
            },
        )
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
        acc.media.push(ExtractedMedia {
            media_type,
            url,
            mime_type,
            detail: None,
            size_bytes,
            slot: inline_slot,
        });
        acc.text.push_placeholder(placeholder, en_placeholder);
        if let Some(c) = context {
            acc.text.push_text(c);
        }
        return;
    }

    acc.file_seq += 1;
    let obj = slot.as_ref();
    let src = obj.get("source").and_then(Value::as_object);
    let raw_data = src
        .and_then(|s| first_non_empty_str(s, &["data", "url"]))
        .unwrap_or("");
    let file_id = src
        .and_then(|s| first_non_empty_str(s, &["file_id"]))
        .or_else(|| first_non_empty_str(obj, &["file_id"]))
        .unwrap_or("");
    let detected_mime = src.and_then(|s| detect_document_source_mime(obj, s, raw_data, env.scope));
    if stype == "url" && has_http_prefix(raw_data) {
        acc.media.push(ExtractedMedia {
            media_type: MediaType::Document,
            url: (!env.scope.summary_only).then(|| raw_data.to_string()),
            mime_type: detected_mime.clone(),
            detail: None,
            size_bytes: None,
            slot: None,
        });
    }
    let (placeholder, en_placeholder, doc_tokens) = format_document_placeholder(
        title.as_deref().unwrap_or(""),
        file_id,
        detected_mime.as_deref(),
        raw_data,
        acc.file_seq,
        env.locale,
        env.scope,
    );
    acc.weights.document += doc_tokens;
    acc.text.push_placeholder(placeholder, en_placeholder);
    if let Some(c) = context {
        acc.text.push_text(c);
    }
}

fn extract_nested_content_field(
    block: ObjectSlot<'_>,
    key: &str,
    depth: usize,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    if depth >= MAX_ANTHROPIC_MEDIA_DEPTH {
        return;
    }
    if let Some(slot) = block.get_slot(key) {
        extract_content_slot_into(slot, depth + 1, env, slot_counter, acc);
    }
}

pub(crate) fn extract_content_block_into(
    mut block: ObjectSlot<'_>,
    depth: usize,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    let btype = block
        .as_ref()
        .get("type")
        .and_then(Value::as_str)
        .map_or("", str::trim)
        .to_ascii_lowercase();
    match btype.as_str() {
        "text" | "input_text" | "output_text" => {
            if let Some(t) = block.take_non_empty_str(&["text"]) {
                acc.text.push_text(t);
            }
        }
        "image" => push_image_block(block, env, slot_counter, acc),
        "document" => push_document_block(block, depth, env, slot_counter, acc),
        "search_result" => {
            if let Some(title) = first_non_empty_str(block.as_ref(), &["title"]) {
                acc.text.push_text(title.to_string());
            }
            if let Some(src) = first_non_empty_str(block.as_ref(), &["source"]) {
                acc.text.push_text(src.to_string());
            }
            extract_nested_content_field(block, "content", depth, env, slot_counter, acc);
        }
        "web_fetch_result" => {
            if let Some(url) = first_non_empty_str(block.as_ref(), &["url"]) {
                acc.text.push_text(url.to_string());
            }
            extract_nested_content_field(block, "content", depth, env, slot_counter, acc);
        }
        "container_upload" => {
            acc.file_seq += 1;
            let obj = block.as_ref();
            let filename = first_non_empty_str(obj, &["filename", "title"]).unwrap_or("");
            let file_id = first_non_empty_str(obj, &["file_id"]).unwrap_or("");
            let (placeholder, en_placeholder, doc_tokens) = format_document_placeholder(
                filename,
                file_id,
                None,
                "",
                acc.file_seq,
                env.locale,
                env.scope,
            );
            acc.weights.document += doc_tokens;
            acc.text.push_placeholder(placeholder, en_placeholder);
        }
        other if CONTENT_PART_TYPES.contains(&other) => {
            let extracted = match block {
                ObjectSlot::Owned(obj) => {
                    let mut single = Value::Object(std::mem::take(obj));
                    let res = extract_content_body_owned_scoped(
                        Some(&mut single),
                        env.model_name,
                        env.vision_registry,
                        Some(slot_counter),
                        env.locale,
                        env.scope,
                    );
                    if let Value::Object(restored) = single {
                        *obj = restored;
                    }
                    res
                }
                ObjectSlot::Borrowed(obj) => {
                    let single = Value::Object(obj.clone());
                    extract_content_body_scoped(
                        Some(&single),
                        env.model_name,
                        env.vision_registry,
                        Some(slot_counter),
                        env.locale,
                        env.scope,
                    )
                }
            };
            let text = extracted.content.into_text();
            if !text.is_empty() {
                acc.text.push_placeholder(text, extracted.hash_override);
            }
            let mm = extracted.modality_weights;
            acc.weights.image += mm.image;
            acc.weights.audio += mm.audio;
            acc.weights.video += mm.video;
            acc.weights.document += mm.document;
            acc.weights.unmeasured_image |= mm.unmeasured_image;
            acc.weights.unmeasured_video |= mm.unmeasured_video;
            acc.media.extend(extracted.media);
        }
        _ => {
            let serialized = format_bounded_json(&Value::Object(block.as_ref().clone()));
            if !serialized.is_empty() {
                acc.text.push_text(serialized);
            }
        }
    }
}

pub(crate) fn extract_content_slot_into(
    slot: ValueSlot<'_>,
    depth: usize,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    walk_content_item_slot(slot, acc, &mut |obj_slot, body| {
        extract_content_block_into(obj_slot, depth, env, slot_counter, body);
    });
}
