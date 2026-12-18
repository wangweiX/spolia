//! Protocol-aware classification of surviving deferred JSON text spans.
//!
//! Assigns each single-reference deferred raw JSON string span its exact [`SpanTargetKind`]
//! (`TrackedFullText`, `VerbatimSummaryElidable`, `OpaqueCharCount`, or `Untracked`) so Stage-0
//! parallel decoding only tracks and elides leaves that downstream protocol extractors unwrap.

use serde_json::{Map, Value};

use super::precomputed::{
    DeferredSpan, SafeMediaPolicy, SpanResolveEnv, SpanTargetKind, parse_span_marker,
};
use crate::protocols::detect::{has_non_text_gemini_part_key, unwrap_gemini_root};
use crate::protocols::responses_items::{RESPONSES_TOOL_OUTPUT_TYPES, classify_item_type};
use crate::tools::definitions::is_tool_only_system_message;
use crate::types::{MAX_PRETTY_PRINT_JSON_CHARS, WireRole};

fn can_never_pretty_print_json(raw: &[u8]) -> bool {
    if raw.len() > MAX_PRETTY_PRINT_JSON_CHARS * 12 {
        return true;
    }
    let first = raw.iter().copied().find(|&b| b != b' ');
    !matches!(first, Some(b'{' | b'[' | b'\\'))
}

fn raw_may_have_leading_kimi_thought(raw: &[u8]) -> bool {
    let mut i = 0usize;
    while i < raw.len() {
        match raw[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'\\' => match raw.get(i + 1) {
                Some(b'n' | b'r' | b't') => i += 2,
                _ => return true,
            },
            _ => return raw[i..].starts_with("◁".as_bytes()),
        }
    }
    false
}

fn extract_plain_text_obj_span_id(obj: &Map<String, Value>) -> Option<usize> {
    let is_plain_text = obj.get("type").and_then(Value::as_str).is_some_and(|t| {
        t.eq_ignore_ascii_case("text")
            || t.eq_ignore_ascii_case("input_text")
            || t.eq_ignore_ascii_case("output_text")
    });
    is_plain_text
        .then(|| obj.get("text").and_then(Value::as_str))
        .flatten()
        .and_then(parse_span_marker)
}

fn extract_single_text_span_id(val: Option<&Value>) -> Option<usize> {
    match val? {
        Value::String(s) => parse_span_marker(s),
        Value::Array(arr) if arr.len() == 1 => match arr.first()? {
            Value::String(s) => parse_span_marker(s),
            Value::Object(obj) => extract_plain_text_obj_span_id(obj),
            _ => None,
        },
        _ => None,
    }
}

fn is_plain_gemini_text_part(part: &Map<String, Value>) -> bool {
    !has_non_text_gemini_part_key(part)
}

fn has_assistant_side_fields(msg: &Map<String, Value>) -> bool {
    const KEYS: [&str; 7] = [
        "refusal",
        "audio",
        "reasoning_content",
        "reasoning",
        "reasoning_text",
        "reasoning_details",
        "encrypted_content",
    ];
    KEYS.iter()
        .any(|k| msg.get(*k).is_some_and(|v| !v.is_null()))
}

fn classify_openai_chat_targets(
    map: &Map<String, Value>,
    try_mark: &mut impl FnMut(usize, SpanTargetKind),
) {
    let Some(messages) = map.get("messages").and_then(Value::as_array) else {
        return;
    };
    for msg_val in messages {
        let Some(msg) = msg_val.as_object() else {
            continue;
        };
        if is_tool_only_system_message(msg) {
            continue;
        }
        let role = WireRole::from_json(msg.get("role"));
        if let Some(id) = extract_single_text_span_id(msg.get("content")) {
            let kind = if role.is_tool_or_function() {
                SpanTargetKind::VerbatimSummaryElidable {
                    require_no_lt: false,
                }
            } else if role == WireRole::Assistant && !has_assistant_side_fields(msg) {
                SpanTargetKind::VerbatimSummaryElidable {
                    require_no_lt: true,
                }
            } else {
                SpanTargetKind::TrackedFullText
            };
            try_mark(id, kind);
        }
    }
}

fn classify_anthropic_targets(
    map: &Map<String, Value>,
    try_mark: &mut impl FnMut(usize, SpanTargetKind),
) {
    match map.get("system") {
        Some(Value::String(s)) => {
            if let Some(id) = parse_span_marker(s) {
                try_mark(id, SpanTargetKind::TrackedFullText);
            }
        }
        Some(Value::Array(arr)) => {
            for item in arr {
                let id = match item {
                    Value::String(s) => parse_span_marker(s),
                    Value::Object(obj) => extract_plain_text_obj_span_id(obj),
                    _ => None,
                };
                if let Some(id) = id {
                    try_mark(id, SpanTargetKind::TrackedFullText);
                }
            }
        }
        _ => {}
    }
    let Some(messages) = map.get("messages").and_then(Value::as_array) else {
        return;
    };
    for msg_val in messages {
        let Some(msg) = msg_val.as_object() else {
            continue;
        };
        let role = WireRole::from_json(msg.get("role"));
        if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
            for block in blocks {
                let Some(obj) = block.as_object() else {
                    continue;
                };
                let btype = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .map_or("", str::trim);
                if btype.eq_ignore_ascii_case("redacted_thinking") {
                    if let Some(id) = obj
                        .get("data")
                        .and_then(Value::as_str)
                        .and_then(parse_span_marker)
                    {
                        try_mark(id, SpanTargetKind::OpaqueCharCount);
                    }
                } else if (btype.eq_ignore_ascii_case("tool_result")
                    || btype.eq_ignore_ascii_case("mcp_tool_result"))
                    && let Some(id) = extract_single_text_span_id(obj.get("content"))
                {
                    try_mark(
                        id,
                        SpanTargetKind::VerbatimSummaryElidable {
                            require_no_lt: false,
                        },
                    );
                }
            }
        }
        if let Some(id) = extract_single_text_span_id(msg.get("content")) {
            let kind = if role == WireRole::Assistant && !has_assistant_side_fields(msg) {
                SpanTargetKind::VerbatimSummaryElidable {
                    require_no_lt: true,
                }
            } else {
                SpanTargetKind::TrackedFullText
            };
            try_mark(id, kind);
        }
    }
}

fn classify_responses_targets(
    map: &Map<String, Value>,
    try_mark: &mut impl FnMut(usize, SpanTargetKind),
) {
    if let Some(id) = extract_single_text_span_id(map.get("instructions")) {
        try_mark(id, SpanTargetKind::TrackedFullText);
    }
    match map.get("input") {
        Some(Value::String(s)) => {
            if let Some(id) = parse_span_marker(s) {
                try_mark(id, SpanTargetKind::TrackedFullText);
            }
        }
        Some(Value::Array(items)) => {
            for item_val in items {
                let Some(item) = item_val.as_object() else {
                    continue;
                };
                let item_type = classify_item_type(item);
                let is_mcp_clean = item_type == "mcp_call"
                    && item.get("error").is_none_or(|v| {
                        v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty())
                    });
                if (RESPONSES_TOOL_OUTPUT_TYPES.contains(&item_type.as_str()) || is_mcp_clean)
                    && let Some(id) = extract_single_text_span_id(item.get("output"))
                {
                    try_mark(
                        id,
                        SpanTargetKind::VerbatimSummaryElidable {
                            require_no_lt: false,
                        },
                    );
                } else if matches!(item_type.as_str(), "message" | "agent_message")
                    && !(item_type == "message" && is_tool_only_system_message(item))
                    && let Some(id) = extract_single_text_span_id(item.get("content"))
                {
                    try_mark(id, SpanTargetKind::TrackedFullText);
                } else if matches!(item_type.as_str(), "text" | "input_text" | "output_text")
                    && let Some(id) = item
                        .get("text")
                        .and_then(Value::as_str)
                        .and_then(parse_span_marker)
                {
                    try_mark(id, SpanTargetKind::TrackedFullText);
                }
            }
        }
        _ => {}
    }
}

fn classify_gemini_targets(
    map: &Map<String, Value>,
    try_mark: &mut impl FnMut(usize, SpanTargetKind),
) {
    let (gem_root, _) = unwrap_gemini_root(map);
    match gem_root
        .get("systemInstruction")
        .or_else(|| gem_root.get("system_instruction"))
    {
        Some(Value::String(s)) => {
            if let Some(id) = parse_span_marker(s) {
                try_mark(id, SpanTargetKind::TrackedFullText);
            }
        }
        Some(Value::Object(obj)) => {
            if let Some(parts) = obj.get("parts").and_then(Value::as_array)
                && parts.len() == 1
                && let Some(part) = parts[0].as_object()
                && is_plain_gemini_text_part(part)
                && let Some(id) = part
                    .get("text")
                    .and_then(Value::as_str)
                    .and_then(parse_span_marker)
            {
                try_mark(id, SpanTargetKind::TrackedFullText);
            }
        }
        _ => {}
    }
    let Some(contents) = gem_root.get("contents").and_then(Value::as_array) else {
        return;
    };
    for content_val in contents {
        let Some(content_obj) = content_val.as_object() else {
            continue;
        };
        let Some(parts) = content_obj.get("parts").and_then(Value::as_array) else {
            continue;
        };
        for part_val in parts {
            let Some(part) = part_val.as_object() else {
                continue;
            };
            let skips_sig = part.get("functionResponse").is_some_and(Value::is_object)
                || part.get("function_response").is_some_and(Value::is_object)
                || part.get("inlineData").is_some_and(Value::is_object)
                || part.get("inline_data").is_some_and(Value::is_object)
                || part.get("fileData").is_some_and(Value::is_object)
                || part.get("file_data").is_some_and(Value::is_object);
            if !skips_sig
                && let Some(id) = part
                    .get("thoughtSignature")
                    .or_else(|| part.get("thought_signature"))
                    .and_then(Value::as_str)
                    .and_then(parse_span_marker)
            {
                try_mark(id, SpanTargetKind::OpaqueCharCount);
            }
        }
        if parts.len() != 1 {
            continue;
        }
        let Some(part) = parts[0].as_object() else {
            continue;
        };
        if let Some(fr) = part
            .get("functionResponse")
            .or_else(|| part.get("function_response"))
            .and_then(Value::as_object)
        {
            let has_nested_parts = fr
                .get("parts")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
            if !has_nested_parts
                && let Some(resp) = fr.get("response").and_then(Value::as_object)
                && resp.len() == 1
                && let Some((k, v)) = resp.iter().next()
                && matches!(k.as_str(), "output" | "result" | "content")
                && let Some(id) = v.as_str().and_then(parse_span_marker)
            {
                try_mark(
                    id,
                    SpanTargetKind::VerbatimSummaryElidable {
                        require_no_lt: false,
                    },
                );
            }
            continue;
        }
        let is_model = WireRole::from_json(content_obj.get("role")).is_assistant_or_model();
        if is_plain_gemini_text_part(part)
            && let Some(id) = part
                .get("text")
                .and_then(Value::as_str)
                .and_then(parse_span_marker)
        {
            let kind = if is_model {
                SpanTargetKind::VerbatimSummaryElidable {
                    require_no_lt: true,
                }
            } else {
                SpanTargetKind::TrackedFullText
            };
            try_mark(id, kind);
        }
    }
}

/// Classifies each surviving deferred raw span into its protocol-verified [`SpanTargetKind`].
pub(super) fn classify_deferred_text_targets(
    root: &Value,
    protocol_id: Option<&str>,
    env: SpanResolveEnv<'_>,
    spans: &[DeferredSpan],
    alive_counts: &[u32],
    safe_media: &[SafeMediaPolicy],
) -> Vec<SpanTargetKind> {
    let mut targets = vec![SpanTargetKind::Untracked; spans.len()];
    if env.tag == 0 {
        return targets;
    }
    let (Some(proto_id), Value::Object(map)) = (protocol_id, root) else {
        return targets;
    };
    let can_elide = (env.summary_only || env.stream_full_spans) && env.inline_bpe.is_some();

    let mut try_mark = |id: usize, requested: SpanTargetKind| {
        if alive_counts.get(id).copied() != Some(1) {
            return;
        }
        let Some(DeferredSpan::Raw {
            start,
            end,
            in_media_key,
        }) = spans.get(id)
        else {
            return;
        };
        if *in_media_key && safe_media.get(id).copied() != Some(SafeMediaPolicy::PlainText) {
            return;
        }
        if requested == SpanTargetKind::OpaqueCharCount {
            targets[id] = SpanTargetKind::OpaqueCharCount;
            return;
        }
        let raw = &env.bytes[*start..*end];
        if !raw.iter().any(|&b| !b.is_ascii_whitespace()) {
            return;
        }
        let effective = match requested {
            SpanTargetKind::VerbatimSummaryElidable {
                require_no_lt: false,
            } => {
                if can_elide && can_never_pretty_print_json(raw) {
                    requested
                } else {
                    SpanTargetKind::TrackedFullText
                }
            }
            SpanTargetKind::VerbatimSummaryElidable {
                require_no_lt: true,
            } => {
                if can_elide && !raw_may_have_leading_kimi_thought(raw) {
                    requested
                } else {
                    SpanTargetKind::TrackedFullText
                }
            }
            other => other,
        };
        targets[id] = effective;
    };

    match proto_id {
        "openai_chat_completions" => classify_openai_chat_targets(map, &mut try_mark),
        "anthropic_messages" => classify_anthropic_targets(map, &mut try_mark),
        "openai_responses" => classify_responses_targets(map, &mut try_mark),
        "gemini_generate_content" => classify_gemini_targets(map, &mut try_mark),
        _ => {}
    }
    targets
}
