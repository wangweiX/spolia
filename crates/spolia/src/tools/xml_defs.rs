//! Fence-aware XML `<tools>` schema extractor for system prompt messages.
//!
//! Extracts JSON array and JSONL tool definitions wrapped in outer `<tools>...</tools>` blocks
//! while preserving surrounding system prompt prose without unnecessary copies.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::harness::fence_scanner::scan_outer_xml_blocks;
use crate::tools::json_repair::stream_raw_decode;
use crate::tools::xml_cache::{match_prefix_find, skip_ws, splice_out_spans};
use crate::types::json_util::compile_static_regex;

const TOOL_SCHEMA_HINT_KEYS: [&str; 4] = ["description", "parameters", "input_schema", "type"];

pub(crate) static TOOLS_PROBE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<tools(?:\s|>)"));
pub(crate) static TOOLS_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<tools(?:\s[^>]*)?>"));
pub(crate) static TOOLS_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</tools\s*>"));

fn is_valid_tool_schema_dict(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if let Some(raw_func) = obj.get("function").and_then(Value::as_object) {
        return raw_func
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
    }
    if obj
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        return TOOL_SCHEMA_HINT_KEYS.iter().any(|k| obj.contains_key(*k));
    }
    false
}

fn try_parse_system_tools_at(text: &str, pos: usize) -> Option<(usize, Vec<Value>)> {
    let open_m = match_prefix_find(&TOOLS_OPEN_RE, text, pos, 128)?;
    if open_m.as_str().trim_end().ends_with("/>") {
        return None;
    }
    let body_pos = skip_ws(text, pos + open_m.end());
    let bytes = text.as_bytes();
    if body_pos >= bytes.len() {
        return None;
    }

    let first = bytes[body_pos];
    let mut tools = Vec::new();
    let mut cur;

    if first == b'[' {
        let (decoded, after_pos) = stream_raw_decode(text, body_pos).ok()?;
        let arr = decoded.as_array()?;
        if arr.is_empty() || !arr.iter().all(is_valid_tool_schema_dict) {
            return None;
        }
        tools = arr.clone();
        cur = skip_ws(text, after_pos);
    } else if first == b'{' {
        cur = body_pos;
        while cur < bytes.len() {
            if match_prefix_find(&TOOLS_CLOSE_RE, text, cur, 32).is_some() {
                break;
            }
            let (decoded, next_pos) = stream_raw_decode(text, cur).ok()?;
            if !is_valid_tool_schema_dict(&decoded) {
                return None;
            }
            tools.push(decoded);
            cur = skip_ws(text, next_pos);
            if cur < bytes.len() && bytes[cur] == b',' {
                cur = skip_ws(text, cur + 1);
            }
        }
        if tools.is_empty() {
            return None;
        }
    } else {
        return None;
    }

    let close_m = match_prefix_find(&TOOLS_CLOSE_RE, text, cur, 32)?;
    Some((cur + close_m.end(), tools))
}

/// Owned zero-copy variant moving `text` untouched when no `<tools>` blocks are extracted.
#[must_use]
pub(crate) fn extract_xml_tools_from_system_text_owned(text: String) -> (String, Vec<Value>) {
    match try_extract_xml_tools_from_system_text(&text) {
        Some(res) => res,
        None => (text, Vec::new()),
    }
}

/// Strips `<tools>` blocks from `text` and mirrors the strip onto `hash_override` when tools were found.
#[must_use]
pub(crate) fn extract_xml_tools_with_override(
    text: String,
    hash_override: Option<String>,
) -> (String, Option<String>, Vec<Value>) {
    let (cleaned, found) = extract_xml_tools_from_system_text_owned(text);
    let cleaned_ov = if found.is_empty() {
        hash_override
    } else {
        hash_override.map(|en| extract_xml_tools_from_system_text_owned(en).0)
    };
    (cleaned, cleaned_ov, found)
}

fn try_extract_xml_tools_from_system_text(text: &str) -> Option<(String, Vec<Value>)> {
    if !text.contains('<') || !TOOLS_PROBE_RE.is_match(text) {
        return None;
    }
    let matches = scan_outer_xml_blocks(text, try_parse_system_tools_at);
    if matches.is_empty() {
        return None;
    }
    let mut spans = Vec::with_capacity(matches.len());
    let mut extracted = Vec::new();
    for (start, end, batch) in matches {
        spans.push((start, end));
        extracted.extend(batch);
    }
    Some((splice_out_spans(text, &spans), extracted))
}
