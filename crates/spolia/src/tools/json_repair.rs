//! Single-pass tool argument parsing, streaming JSON decode, control-char repair, bounded pretty-printing, and reasoning extraction.
//!
//! Handles single-pass argument unwrapping, streaming JSON decoding, raw control-char repair, and bounded pretty-printing.

use std::borrow::Cow;

use serde_json::{Map, Value};

use crate::harness::fence_scanner::try_iter_outer_blocks;
use crate::media::slot::ObjectSlot;
use crate::tools::json_dom_cap::{parse_embedded_json_bounded, stream_decode_one_json_bounded};
use crate::types::json_util::{JsonObject, is_non_empty_json_container, prefix_window};
use crate::types::{MAX_PRETTY_PRINT_JSON_CHARS, count_utf8_chars};

/// Display placeholder prefix for sealed encrypted reasoning blocks.
pub const ENCRYPTED_REASONING_PREFIX: &str = "[encrypted reasoning:";
/// Display header prepended to visible reasoning chunks across protocols.
pub(crate) const REASONING_HEADER: &str = "[reasoning]\n";

const SEALED_ENVELOPE_BYTES: usize = 3200;
const SEALED_BYTES_PER_TOKEN: usize = 13;

struct InlineThoughtTagSpec {
    open_tag: &'static str,
    close_anchor: &'static str,
    close_stem: &'static str,
    close_tail: &'static str,
}

const INLINE_THOUGHT_TAGS: [InlineThoughtTagSpec; 5] = [
    InlineThoughtTagSpec {
        open_tag: "<think>",
        close_anchor: "</",
        close_stem: "</think",
        close_tail: ">",
    },
    InlineThoughtTagSpec {
        open_tag: "<thinking>",
        close_anchor: "</",
        close_stem: "</thinking",
        close_tail: ">",
    },
    InlineThoughtTagSpec {
        open_tag: "<thought>",
        close_anchor: "</",
        close_stem: "</thought",
        close_tail: ">",
    },
    InlineThoughtTagSpec {
        open_tag: "◁think▷",
        close_anchor: "◁/",
        close_stem: "◁/think",
        close_tail: "▷",
    },
    InlineThoughtTagSpec {
        open_tag: "◁thinking▷",
        close_anchor: "◁/",
        close_stem: "◁/thinking",
        close_tail: "▷",
    },
];

/// Single-pass parsed view of tool call arguments shared between indexing and rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolArguments {
    /// Decoded JSON value for display formatting and zero-copy object view access via [`Self::as_dict`].
    pub unpacked: Value,
    /// Compact JSON string used for token accounting.
    pub compact: String,
}

impl ParsedToolArguments {
    /// Returns the JSON object view when [`Self::unpacked`] decodes to a JSON object.
    #[must_use]
    pub fn as_dict(&self) -> Option<&JsonObject> {
        self.unpacked.as_object()
    }
}

/// Converts an optional JSON value into a trimmed string, matching Python `str(val or "").strip()`.
#[must_use]
pub fn value_to_trimmed_string(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Bool(b)) => {
            if *b {
                "True".to_string()
            } else {
                String::new()
            }
        }
        Some(Value::Number(n)) => {
            if n.as_i64() == Some(0) || n.as_u64() == Some(0) || n.as_f64() == Some(0.0) {
                String::new()
            } else {
                n.to_string()
            }
        }
        Some(Value::Object(map)) if map.is_empty() => String::new(),
        Some(Value::Array(arr)) if arr.is_empty() => String::new(),
        Some(other) => other.to_string(),
    }
}

fn empty_parsed_tool_arguments() -> ParsedToolArguments {
    ParsedToolArguments {
        unpacked: Value::Object(Map::new()),
        compact: String::new(),
    }
}

fn parse_tool_arguments_str(raw_str: Cow<'_, str>) -> ParsedToolArguments {
    let stripped = raw_str.trim();
    if stripped.is_empty() {
        return empty_parsed_tool_arguments();
    }
    match parse_embedded_json_bounded(stripped) {
        Some(parsed) => {
            let compact = if stripped.len() == raw_str.len() {
                raw_str.into_owned()
            } else {
                stripped.to_string()
            };
            ParsedToolArguments {
                unpacked: parsed,
                compact,
            }
        }
        None => {
            let compact = stripped.to_string();
            ParsedToolArguments {
                unpacked: Value::String(raw_str.into_owned()),
                compact,
            }
        }
    }
}

/// Parses raw tool call arguments once into unpacked display value and compact billing text.
#[must_use]
pub fn parse_tool_arguments_once(raw_args: Option<&Value>) -> ParsedToolArguments {
    match raw_args {
        Some(Value::Object(map)) => ParsedToolArguments {
            compact: serde_json::to_string(map).unwrap_or_else(|_| "{}".to_string()),
            unpacked: Value::Object(map.clone()),
        },
        Some(Value::Array(arr)) => ParsedToolArguments {
            compact: serde_json::to_string(arr).unwrap_or_else(|_| "[]".to_string()),
            unpacked: Value::Array(arr.clone()),
        },
        None | Some(Value::Null) => empty_parsed_tool_arguments(),
        Some(Value::String(raw_str)) => parse_tool_arguments_str(Cow::Borrowed(raw_str)),
        Some(other) => ParsedToolArguments {
            unpacked: other.clone(),
            compact: other.to_string(),
        },
    }
}

/// Owned zero-clone variant of [`parse_tool_arguments_once`] moving `Value::Object`/`Value::Array` directly.
#[must_use]
pub fn parse_tool_arguments_owned(raw_args: Option<Value>) -> ParsedToolArguments {
    match raw_args {
        Some(Value::Object(map)) => ParsedToolArguments {
            compact: serde_json::to_string(&map).unwrap_or_else(|_| "{}".to_string()),
            unpacked: Value::Object(map),
        },
        Some(Value::Array(arr)) => ParsedToolArguments {
            compact: serde_json::to_string(&arr).unwrap_or_else(|_| "[]".to_string()),
            unpacked: Value::Array(arr),
        },
        None | Some(Value::Null) => empty_parsed_tool_arguments(),
        Some(Value::String(raw_str)) => parse_tool_arguments_str(Cow::Owned(raw_str)),
        Some(other) => {
            let compact = other.to_string();
            ParsedToolArguments {
                unpacked: other,
                compact,
            }
        }
    }
}

/// Extracts and parses tool call arguments from the first matching key in `slot`, moving owned
/// `Value::Object`/`Value::Array` payloads without cloning.
#[must_use]
pub(crate) fn parse_tool_arguments_from_slot(
    slot: &mut ObjectSlot<'_>,
    keys: &[&str],
    skip_null: bool,
) -> Option<ParsedToolArguments> {
    let matched_key = keys.iter().copied().find(|&k| match slot.as_ref().get(k) {
        Some(v) => !skip_null || !v.is_null(),
        None => false,
    })?;
    Some(match slot {
        ObjectSlot::Borrowed(obj) => parse_tool_arguments_once(obj.get(matched_key)),
        ObjectSlot::Owned(obj) => {
            parse_tool_arguments_owned(obj.get_mut(matched_key).map(std::mem::take))
        }
    })
}

/// Decodes a single JSON value starting at UTF-8 byte offset `pos`, returning `(value, next_byte_offset)`.
pub fn stream_raw_decode(text: &str, pos: usize) -> Result<(Value, usize), String> {
    stream_decode_one_json_bounded(text, pos)
}

/// Escapes all unescaped RFC 8259 control bytes (`0x00..=0x1F`) inside JSON string literals.
///
/// Returns `Cow::Borrowed(raw)` with zero heap allocation when no raw control byte appears
/// inside any JSON string literal.
#[must_use]
pub fn escape_raw_controls_in_json_strings(raw: &str) -> Cow<'_, str> {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    let bytes = raw.as_bytes();
    let mut in_string = false;
    let mut escaped = false;
    let mut first_ctrl: Option<usize> = None;

    for (idx, &byte) in bytes.iter().enumerate() {
        if !in_string {
            if byte == b'"' {
                in_string = true;
            }
            continue;
        }
        if escaped {
            escaped = false;
            continue;
        }
        match byte {
            b'\\' => escaped = true,
            b'"' => in_string = false,
            0x00..=0x1F => {
                first_ctrl = Some(idx);
                break;
            }
            _ => {}
        }
    }

    let Some(first_idx) = first_ctrl else {
        return Cow::Borrowed(raw);
    };

    let mut out = String::with_capacity(raw.len().saturating_add(16));
    out.push_str(&raw[..first_idx]);
    let mut copy_start = first_idx;
    in_string = true;
    escaped = false;

    for (idx, &byte) in bytes.iter().enumerate().skip(first_idx) {
        if !in_string {
            if byte == b'"' {
                in_string = true;
            }
            continue;
        }
        if escaped {
            escaped = false;
            continue;
        }
        match byte {
            b'\\' => escaped = true,
            b'"' => in_string = false,
            0x00..=0x1F => {
                if idx > copy_start {
                    out.push_str(&raw[copy_start..idx]);
                }
                match byte {
                    0x08 => out.push_str("\\b"),
                    b'\t' => out.push_str("\\t"),
                    b'\n' => out.push_str("\\n"),
                    0x0C => out.push_str("\\f"),
                    b'\r' => out.push_str("\\r"),
                    ctrl => {
                        out.push_str("\\u00");
                        out.push(HEX[(ctrl >> 4) as usize] as char);
                        out.push(HEX[(ctrl & 0x0F) as usize] as char);
                    }
                }
                copy_start = idx + 1;
            }
            _ => {}
        }
    }

    if copy_start < raw.len() {
        out.push_str(&raw[copy_start..]);
    }
    Cow::Owned(out)
}

/// Estimates reasoning tokens from the Base64 byte length of an encrypted reasoning envelope.
#[must_use]
pub const fn estimate_sealed_reasoning_tokens(byte_len: usize) -> u64 {
    if byte_len <= SEALED_ENVELOPE_BYTES {
        return 0;
    }
    (byte_len - SEALED_ENVELOPE_BYTES).div_ceil(SEALED_BYTES_PER_TOKEN) as u64
}

/// Formats the canonical placeholder for an encrypted reasoning block of `byte_len` bytes.
#[must_use]
pub fn format_encrypted_reasoning_placeholder(byte_len: usize) -> String {
    format!("{ENCRYPTED_REASONING_PREFIX} {byte_len} bytes]")
}

fn find_close_tag_outside_code(text: &str, spec: &InlineThoughtTagSpec) -> Option<(usize, usize)> {
    let stem_len = spec.close_stem.len();
    let tail_len = spec.close_tail.len();
    let bytes = text.as_bytes();
    let length = bytes.len();

    let mut iter = try_iter_outer_blocks(text, spec.close_anchor, |src, idx| {
        let candidate = src.get(idx..idx + stem_len)?;
        if !candidate.eq_ignore_ascii_case(spec.close_stem) {
            return None;
        }
        let mut end_idx = idx + stem_len;
        while end_idx < length && matches!(bytes[end_idx], b' ' | b'\t' | b'\r' | b'\n') {
            end_idx += 1;
        }
        if src.get(end_idx..)?.starts_with(spec.close_tail) {
            Some((end_idx + tail_len, ()))
        } else {
            None
        }
    })
    .ok()?;
    iter.next().map(|(start, end, ())| (start, end))
}

/// Attempts to strip a leading fence-aware `<think>`/`<thinking>`/`<thought>`/`◁think▷`/`◁thinking▷`
/// block, returning `None` without cloning `text` when no leading thought tag is matched.
#[must_use]
pub(crate) fn try_split_leading_inline_thought(text: &str) -> Option<(String, String)> {
    let lead = text.trim_start_matches([' ', '\t', '\r', '\n']);
    if !lead.starts_with('<') && !lead.starts_with('◁') {
        return None;
    }
    let lead_lower = prefix_window(lead, 0, 16).to_ascii_lowercase();
    for spec in &INLINE_THOUGHT_TAGS {
        if lead_lower.starts_with(spec.open_tag) {
            let rest = &lead[spec.open_tag.len()..];
            let (close_start, close_end) = find_close_tag_outside_code(rest, spec)?;
            let thought = rest[..close_start].trim().to_string();
            let after_close = &rest[close_end..];
            let remaining = if after_close.trim().is_empty() {
                String::new()
            } else {
                after_close.trim_start_matches(['\r', '\n']).to_string()
            };
            return Some((thought, remaining));
        }
    }
    None
}

/// Strips a leading fence-aware `<think>`/`<thinking>`/`<thought>` block from assistant text.
#[cfg(test)]
#[must_use]
pub(crate) fn split_leading_inline_thought(text: &str) -> (String, String) {
    try_split_leading_inline_thought(text).unwrap_or_else(|| (String::new(), text.to_string()))
}

/// Extracts assistant reasoning text and sealed encrypted token estimates in protocol priority order.
#[must_use]
pub fn extract_reasoning_text(msg: &JsonObject) -> (String, u64) {
    for field in ["reasoning_content", "reasoning", "reasoning_text"] {
        if let Some(val) = msg.get(field).and_then(Value::as_str)
            && !val.trim().is_empty()
        {
            return (val.to_string(), 0);
        }
    }

    let mut text_parts: Vec<String> = Vec::new();
    let mut sealed_tokens = 0u64;
    let mut sealed_bytes = 0usize;

    if let Some(details) = msg.get("reasoning_details").and_then(Value::as_array) {
        for item in details {
            let Some(obj) = item.as_object() else {
                continue;
            };
            if let Some(text_val) = obj.get("text").and_then(Value::as_str)
                && !text_val.trim().is_empty()
            {
                text_parts.push(text_val.to_string());
                continue;
            }
            if let Some(summary_val) = obj.get("summary").and_then(Value::as_str)
                && !summary_val.trim().is_empty()
            {
                text_parts.push(summary_val.to_string());
                continue;
            }
            if let Some(data_val) = obj.get("data").and_then(Value::as_str)
                && !data_val.is_empty()
            {
                let char_len = count_utf8_chars(data_val);
                sealed_bytes += char_len;
                sealed_tokens += estimate_sealed_reasoning_tokens(char_len);
            }
        }
    }

    if let Some(top_encrypted) = msg.get("encrypted_content").and_then(Value::as_str)
        && !top_encrypted.is_empty()
    {
        let char_len = count_utf8_chars(top_encrypted);
        sealed_bytes += char_len;
        sealed_tokens += estimate_sealed_reasoning_tokens(char_len);
    }

    if text_parts.is_empty() && sealed_bytes > 0 {
        text_parts.push(format_encrypted_reasoning_placeholder(sealed_bytes));
    }
    (text_parts.join("\n"), sealed_tokens)
}

fn try_pretty_print_single_line_json(raw_text: &str, max_chars: usize) -> Option<String> {
    let bytes = raw_text.as_bytes();
    let length = bytes.len();
    let mut start = 0usize;
    while start < length && matches!(bytes[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let mut end = length;
    while end > start && matches!(bytes[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    let span_bytes = end.saturating_sub(start);
    if span_bytes < 2 || span_bytes > max_chars.saturating_mul(4) {
        return None;
    }
    let is_json_container = (bytes[start] == b'{' && bytes[end - 1] == b'}')
        || (bytes[start] == b'[' && bytes[end - 1] == b']');
    if !is_json_container {
        return None;
    }
    let slice = &raw_text[start..end];
    if slice.contains('\n') {
        return None;
    }
    if span_bytes > max_chars && count_utf8_chars(slice) > max_chars {
        return None;
    }
    let parsed = parse_embedded_json_bounded(slice)?;
    if is_non_empty_json_container(&parsed) {
        serde_json::to_string_pretty(&parsed).ok()
    } else {
        None
    }
}

/// Pretty-prints a single-line compact JSON tool output up to 256 KiB; returns input verbatim otherwise.
#[must_use]
pub fn format_tool_result_content(raw_text: &str) -> String {
    format_tool_result_content_with_limit(raw_text, MAX_PRETTY_PRINT_JSON_CHARS)
}

/// Pretty-prints a single-line compact JSON tool output up to `max_chars`.
#[must_use]
pub fn format_tool_result_content_with_limit(raw_text: &str, max_chars: usize) -> String {
    try_pretty_print_single_line_json(raw_text, max_chars).unwrap_or_else(|| raw_text.to_string())
}

/// Attempts to pretty-print single-line compact JSON tool output up to 256 KiB, returning `None` when unchanged.
#[must_use]
pub(crate) fn try_pretty_print_tool_result(raw_text: &str) -> Option<String> {
    try_pretty_print_single_line_json(raw_text, MAX_PRETTY_PRINT_JSON_CHARS)
}

/// Pretty-prints owned single-line JSON tool output up to 256 KiB, moving large/multiline text without cloning.
#[must_use]
pub(crate) fn format_tool_result_content_owned(raw_text: String) -> String {
    try_pretty_print_tool_result(&raw_text).unwrap_or(raw_text)
}
