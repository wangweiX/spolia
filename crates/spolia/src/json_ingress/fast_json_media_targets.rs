//! Protocol-aware DOM span policy classifier for recognized inline media payload fields.
//!
//! Assigns each single-reference deferred media span its [`SafeMediaPolicy`] (`PlainText`,
//! `CorruptElidable`, or `PrewrapRawBase64`) using sibling MIME/format hints across all four
//! built-in protocols so workers can pre-wrap `<= 2 MiB` raw Base64 in parallel.

use serde_json::{Map, Value};

use super::precomputed::{DeferredSpan, SafeMediaPolicy, is_media_payload_key, parse_span_marker};
use crate::media::part_resolvers::resolve_explicit_image_format_mime;
use crate::media::part_resolvers_av::map_audio_format_to_mime;
use crate::media::source::canonical_allowed_mime;
use crate::protocols::detect::{is_anthropic_server_tool_result_type, unwrap_gemini_root};
use crate::protocols::responses_items::{
    RESPONSES_TOOL_OUTPUT_TYPES, classify_item_type, resolve_message_role,
};
use crate::tools::json_repair::value_to_trimmed_string;
use crate::types::{MediaType, WireRole};

const MAX_MEDIA_SPAN_DEPTH: usize = 4;
const MAX_JSON_MARK_DEPTH: usize = 16;

fn is_media_part_type(lower: &str) -> bool {
    matches!(
        lower,
        "image_url"
            | "input_image"
            | "image"
            | "computer_screenshot"
            | "input_audio"
            | "audio_url"
            | "audio"
            | "video_url"
            | "input_video"
            | "video"
            | "file"
            | "input_file"
    )
}

fn mark_span_val(
    val: Option<&Value>,
    policy: SafeMediaPolicy,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    if let Some(id) = val.and_then(Value::as_str).and_then(parse_span_marker) {
        mark(id, policy);
    }
}

fn resolve_sibling_str<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| {
        obj.get(*k)
            .and_then(Value::as_str)
            .filter(|s| parse_span_marker(s).is_none() && !s.trim().is_empty())
    })
}

fn policy_from_allowed_mime(
    raw_mime: Option<&str>,
    expected: Option<MediaType>,
) -> SafeMediaPolicy {
    match raw_mime.and_then(|m| canonical_allowed_mime(m, expected)) {
        Some(mime) => SafeMediaPolicy::PrewrapRawBase64 {
            explicit_mime: Some(mime),
            sniff_image_magic: false,
        },
        None => SafeMediaPolicy::CorruptElidable,
    }
}

fn resolve_audio_format_policy(audio_obj: &Map<String, Value>) -> SafeMediaPolicy {
    let raw_fmt = audio_obj.get("format").and_then(Value::as_str);
    if raw_fmt.is_some_and(|s| parse_span_marker(s).is_some()) {
        return SafeMediaPolicy::CorruptElidable;
    }
    let fmt = raw_fmt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let mime_opt = if fmt.starts_with("audio/") {
        canonical_allowed_mime(&fmt, Some(MediaType::Audio))
    } else {
        map_audio_format_to_mime(&fmt)
    };
    match mime_opt {
        Some(mime) => SafeMediaPolicy::PrewrapRawBase64 {
            explicit_mime: Some(mime),
            sniff_image_magic: false,
        },
        None => SafeMediaPolicy::CorruptElidable,
    }
}

fn mark_anthropic_source_block(
    obj: &Map<String, Value>,
    src: &Map<String, Value>,
    expected: Option<MediaType>,
    depth: usize,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    let stype = value_to_trimmed_string(src.get("type")).to_ascii_lowercase();
    if stype == "text" {
        mark_span_val(src.get("data"), SafeMediaPolicy::PlainText, mark);
        return;
    }
    if stype == "content" && depth < MAX_MEDIA_SPAN_DEPTH {
        mark_content_media_depth(src.get("content"), depth + 1, mark);
        return;
    }
    let data_policy = if stype == "base64" || stype.is_empty() {
        let raw_mime = resolve_sibling_str(src, &["media_type", "mediaType"])
            .or_else(|| resolve_sibling_str(obj, &["media_type", "mediaType"]));
        policy_from_allowed_mime(raw_mime, expected)
    } else {
        SafeMediaPolicy::CorruptElidable
    };
    mark_span_val(src.get("data"), data_policy, mark);
    mark_span_val(src.get("url"), SafeMediaPolicy::CorruptElidable, mark);
}

fn mark_media_part_obj(
    obj: &Map<String, Value>,
    depth: usize,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    let lower = obj
        .get("type")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_ascii_lowercase();
    if lower == "redacted_thinking" {
        mark_span_val(obj.get("data"), SafeMediaPolicy::PlainText, mark);
        return;
    }
    if lower == "document" {
        if let Some(src) = obj.get("source").and_then(Value::as_object) {
            mark_anthropic_source_block(obj, src, None, depth, mark);
        }
        return;
    }
    if lower == "image"
        && let Some(src) = obj.get("source").and_then(Value::as_object)
    {
        mark_anthropic_source_block(obj, src, Some(MediaType::Image), depth, mark);
        return;
    }
    if matches!(
        lower.as_str(),
        "tool_result" | "mcp_tool_result" | "web_fetch_result" | "search_result"
    ) || is_anthropic_server_tool_result_type(&lower)
    {
        if depth < MAX_MEDIA_SPAN_DEPTH {
            mark_content_media_depth(obj.get("content"), depth + 1, mark);
        }
        return;
    }
    if !is_media_part_type(&lower) {
        return;
    }
    for (k, v) in obj {
        match v {
            Value::String(_) if is_media_payload_key(k) => {
                mark_span_val(Some(v), SafeMediaPolicy::CorruptElidable, mark);
            }
            Value::Object(sub)
                if matches!(
                    k.as_str(),
                    "image_url" | "input_audio" | "audio_url" | "video_url" | "file" | "source"
                ) =>
            {
                let audio_policy = (k == "input_audio").then(|| resolve_audio_format_policy(sub));
                for (sk, sv) in sub {
                    if is_media_payload_key(sk) {
                        let policy = if sk == "data"
                            && let Some(p) = audio_policy
                        {
                            p
                        } else {
                            SafeMediaPolicy::CorruptElidable
                        };
                        mark_span_val(Some(sv), policy, mark);
                    }
                }
            }
            Value::Array(frames) if matches!(k.as_str(), "video" | "video_url") => {
                for frame in frames {
                    mark_span_val(Some(frame), SafeMediaPolicy::CorruptElidable, mark);
                }
            }
            _ => {}
        }
    }
}

fn mark_content_media_depth(
    val: Option<&Value>,
    depth: usize,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    match val {
        Some(Value::Object(obj)) => mark_media_part_obj(obj, depth, mark),
        Some(Value::Array(arr)) => {
            for elem in arr {
                if let Some(obj) = elem.as_object() {
                    mark_media_part_obj(obj, depth, mark);
                }
            }
        }
        _ => {}
    }
}

fn mark_content_media(val: Option<&Value>, mark: &mut impl FnMut(usize, SafeMediaPolicy)) {
    mark_content_media_depth(val, 0, mark);
}

fn mark_all_spans_recursive(
    val: Option<&Value>,
    policy: SafeMediaPolicy,
    depth: usize,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    if depth >= MAX_JSON_MARK_DEPTH {
        return;
    }
    match val {
        Some(Value::String(_)) => mark_span_val(val, policy, mark),
        Some(Value::Array(arr)) => {
            for elem in arr {
                mark_all_spans_recursive(Some(elem), policy, depth + 1, mark);
            }
        }
        Some(Value::Object(map)) => {
            for elem in map.values() {
                mark_all_spans_recursive(Some(elem), policy, depth + 1, mark);
            }
        }
        _ => {}
    }
}

fn mark_gemini_part_obj(
    obj: &Map<String, Value>,
    depth: usize,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    if let Some(fr) = obj
        .get("functionResponse")
        .or_else(|| obj.get("function_response"))
        .and_then(Value::as_object)
    {
        mark_all_spans_recursive(fr.get("response"), SafeMediaPolicy::PlainText, 0, mark);
        if depth < MAX_MEDIA_SPAN_DEPTH {
            mark_gemini_parts_val(fr.get("parts"), depth + 1, mark);
        }
        return;
    }
    if let Some(fc) = obj
        .get("functionCall")
        .or_else(|| obj.get("function_call"))
        .and_then(Value::as_object)
    {
        let args = fc
            .get("args")
            .or_else(|| fc.get("arguments"))
            .or_else(|| fc.get("input"));
        mark_all_spans_recursive(args, SafeMediaPolicy::PlainText, 0, mark);
        return;
    }
    if let Some(inline) = obj
        .get("inlineData")
        .or_else(|| obj.get("inline_data"))
        .and_then(Value::as_object)
    {
        let raw_mime = resolve_sibling_str(inline, &["mimeType", "mime_type", "media_type"]);
        let policy = policy_from_allowed_mime(raw_mime, None);
        mark_span_val(inline.get("data"), policy, mark);
    }
}

fn mark_gemini_parts_val(
    val: Option<&Value>,
    depth: usize,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    match val {
        Some(Value::Object(obj)) => mark_gemini_part_obj(obj, depth, mark),
        Some(Value::Array(arr)) => {
            for elem in arr {
                if let Some(obj) = elem.as_object() {
                    mark_gemini_part_obj(obj, depth, mark);
                }
            }
        }
        _ => {}
    }
}

fn mark_gemini_content_obj(
    obj: &Map<String, Value>,
    depth: usize,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    if let Some(parts) = obj.get("parts").filter(|v| v.is_array()) {
        mark_gemini_parts_val(Some(parts), depth, mark);
    } else {
        mark_gemini_part_obj(obj, depth, mark);
    }
}

fn mark_gemini_content_val(
    val: Option<&Value>,
    depth: usize,
    mark: &mut impl FnMut(usize, SafeMediaPolicy),
) {
    match val {
        Some(Value::Object(obj)) => mark_gemini_content_obj(obj, depth, mark),
        Some(Value::Array(arr)) => {
            for elem in arr {
                if let Some(obj) = elem.as_object() {
                    mark_gemini_content_obj(obj, depth, mark);
                }
            }
        }
        _ => {}
    }
}

fn mark_responses_input_items(items: &[Value], mark: &mut impl FnMut(usize, SafeMediaPolicy)) {
    for item_val in items {
        let Some(item) = item_val.as_object() else {
            continue;
        };
        let item_type = classify_item_type(item);
        if matches!(item_type.as_str(), "message" | "agent_message") {
            mark_content_media(item.get("content"), mark);
            if resolve_message_role(item, &item_type) == WireRole::Assistant
                && let Some(audio) = item.get("audio").and_then(Value::as_object)
            {
                mark_span_val(audio.get("data"), SafeMediaPolicy::CorruptElidable, mark);
            }
        } else if is_media_part_type(&item_type) {
            mark_media_part_obj(item, 0, mark);
        } else if RESPONSES_TOOL_OUTPUT_TYPES.contains(&item_type.as_str())
            || item_type == "mcp_call"
        {
            mark_content_media(item.get("output"), mark);
        } else if item_type == "code_interpreter_call"
            && item.get("outputs").is_some_and(Value::is_array)
        {
            mark_content_media(item.get("outputs"), mark);
        } else if item_type == "image_generation_call" {
            let policy = match item.get("output_format").and_then(Value::as_str) {
                Some(s) if parse_span_marker(s).is_some() => SafeMediaPolicy::CorruptElidable,
                Some(s) => SafeMediaPolicy::PrewrapRawBase64 {
                    explicit_mime: resolve_explicit_image_format_mime(s),
                    sniff_image_magic: true,
                },
                None => SafeMediaPolicy::PrewrapRawBase64 {
                    explicit_mime: None,
                    sniff_image_magic: true,
                },
            };
            mark_span_val(item.get("result"), policy, mark);
        }
    }
}

/// Classifies deferred raw spans located in recognized single-reference media payload positions.
pub(crate) fn classify_safe_media_spans(
    root: &Value,
    spans: &[DeferredSpan],
    alive_counts: &[u32],
    protocol_id: Option<&str>,
) -> Vec<SafeMediaPolicy> {
    let mut policies = vec![SafeMediaPolicy::Untrusted; spans.len()];
    let (Some(_), Value::Object(map)) = (protocol_id, root) else {
        return policies;
    };
    let mut mark = |id: usize, policy: SafeMediaPolicy| {
        if alive_counts.get(id).copied() == Some(1)
            && matches!(
                spans.get(id),
                Some(DeferredSpan::Raw {
                    in_media_key: true,
                    ..
                })
            )
        {
            policies[id] = policy;
        }
    };
    mark_content_media(map.get("instructions"), &mut mark);
    mark_content_media(map.get("system"), &mut mark);
    let (gem_map, _) = unwrap_gemini_root(map);
    mark_gemini_content_val(
        gem_map
            .get("systemInstruction")
            .or_else(|| gem_map.get("system_instruction")),
        0,
        &mut mark,
    );
    mark_gemini_content_val(gem_map.get("contents"), 0, &mut mark);
    if let Some(messages) = map.get("messages").and_then(Value::as_array) {
        for msg_val in messages {
            let Some(msg) = msg_val.as_object() else {
                continue;
            };
            mark_content_media(msg.get("content"), &mut mark);
            if WireRole::from_json(msg.get("role")) == WireRole::Assistant
                && let Some(audio) = msg.get("audio").and_then(Value::as_object)
            {
                mark_span_val(
                    audio.get("data"),
                    SafeMediaPolicy::CorruptElidable,
                    &mut mark,
                );
            }
        }
    }
    if let Some(items) = map.get("input").and_then(Value::as_array) {
        mark_responses_input_items(items, &mut mark);
    }
    policies
}
