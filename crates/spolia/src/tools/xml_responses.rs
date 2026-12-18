//! Fence-aware XML `<tool_response>` and `<function_results>` splitter for user messages.
//!
//! Splits user message prose into ordered ordinary text gaps and structured XML tool responses
//! while preserving raw XML slices for exact BPE accounting.

use std::sync::LazyLock;

use regex::Regex;
use rustc_hash::FxHashSet;
use serde_json::Value;

use crate::harness::fence_scanner::{first_capture_group, scan_outer_xml_blocks};
use crate::tools::json_repair::{format_tool_result_content, stream_raw_decode};
use crate::tools::xml_cache::{
    MonotonicRegexCache, XmlRegexKey, match_prefix_captures, match_prefix_find, skip_ws,
};
use crate::types::json_util::{compile_static_regex, first_non_empty_str, format_bounded_json};

const RESPONSE_ID_KEYS: [&str; 3] = ["tool_call_id", "call_id", "id"];
const RESPONSE_NAME_KEYS: [&str; 3] = ["name", "tool_name", "toolName"];
const RESPONSE_PAYLOAD_KEYS: [&str; 5] = ["content", "output", "result", "response", "error"];
const RESPONSE_ENVELOPE_KEYS: [&str; 14] = [
    "id",
    "call_id",
    "tool_call_id",
    "name",
    "tool_name",
    "toolName",
    "content",
    "output",
    "result",
    "response",
    "error",
    "is_error",
    "isError",
    "status",
];
const UNAMBIGUOUS_ENVELOPE_KEYS: [&str; 6] = [
    "tool_call_id",
    "call_id",
    "tool_name",
    "toolName",
    "is_error",
    "isError",
];

pub(crate) static TOOL_RESPONSE_PROBE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<(?:tool_response|function_results)(?:\s|>)"));
pub(crate) static TOOL_RESPONSE_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<(tool_response|function_results)(\s[^>]*)?>"));
pub(crate) static TOOL_RESPONSE_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</tool_response\s*>"));
pub(crate) static FUNCTION_RESULTS_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</function_results\s*>"));
pub(crate) static XML_RESP_ID_ATTR_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r#"(?i)\b(?:tool_call_id|call_id|id)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s"'>/]+))"#,
    )
});
pub(crate) static XML_RESP_NAME_ATTR_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r#"(?i)\b(?:tool_name|toolName|name)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s"'>/]+))"#,
    )
});
pub(crate) static RESULT_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<result(\s[^>]*)?>"));
pub(crate) static RESULT_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</result\s*>"));
pub(crate) static FUNC_RESULT_TOOL_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<tool_name>\s*([^<\r\n]+?)\s*</tool_name>"));

/// Single parsed XML tool response extracted from user message prose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedXmlToolResponse {
    /// Optional matched tool call identifier.
    pub(crate) call_id: Option<String>,
    /// Optional matched tool name.
    pub(crate) name: Option<String>,
    /// Formatted response body text.
    pub(crate) content: String,
    /// Original raw XML slice for accurate raw token accounting.
    pub(crate) raw_xml: String,
}

/// Ordered user text segment yielded by [`try_split_xml_tool_responses_from_user_text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UserContentSegment {
    /// Ordinary prose outside XML tool responses.
    TextGap(String),
    /// Parsed XML tool response block.
    ToolResponse(ParsedXmlToolResponse),
}

fn format_json_value(value: &Value) -> String {
    match value {
        Value::String(s) => format_tool_result_content(s),
        Value::Null => String::new(),
        other => format_bounded_json(other),
    }
}

fn is_tool_response_envelope(
    val: &Value,
    known_call_ids: Option<&FxHashSet<String>>,
    known_tool_names: Option<&FxHashSet<String>>,
) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if obj.is_empty() {
        return false;
    }
    if !obj
        .keys()
        .all(|k| RESPONSE_ENVELOPE_KEYS.contains(&k.as_str()))
    {
        return false;
    }
    if !RESPONSE_PAYLOAD_KEYS.iter().any(|k| obj.contains_key(*k)) {
        return false;
    }
    let has_name = first_non_empty_str(obj, &RESPONSE_NAME_KEYS).is_some();
    let has_id = first_non_empty_str(obj, &RESPONSE_ID_KEYS).is_some();
    if !(has_name || has_id) {
        return false;
    }
    if UNAMBIGUOUS_ENVELOPE_KEYS
        .iter()
        .any(|k| obj.contains_key(*k))
    {
        return true;
    }
    let has_known = known_call_ids.is_some_and(|s| !s.is_empty())
        || known_tool_names.is_some_and(|s| !s.is_empty());
    if has_known {
        let id_match = first_non_empty_str(obj, &["id"])
            .is_some_and(|id| known_call_ids.is_some_and(|set| set.contains(id)));
        let name_match = first_non_empty_str(obj, &["name"])
            .is_some_and(|name| known_tool_names.is_some_and(|set| set.contains(name)));
        return id_match || name_match;
    }
    true
}

fn extract_func_result_tool_name(body: &str) -> Option<String> {
    FUNC_RESULT_TOOL_NAME_RE
        .captures(body)
        .and_then(|c| first_capture_group(&c))
        .map(ToString::to_string)
}

fn extract_open_tag_id_and_name(raw_attrs: Option<&str>) -> (Option<String>, Option<String>) {
    let Some(attrs) = raw_attrs else {
        return (None, None);
    };
    if attrs.is_empty() {
        return (None, None);
    }
    let attr_id = XML_RESP_ID_ATTR_RE
        .captures(attrs)
        .and_then(|c| first_capture_group(&c).map(ToString::to_string));
    let attr_name = XML_RESP_NAME_ATTR_RE
        .captures(attrs)
        .and_then(|c| first_capture_group(&c).map(ToString::to_string));
    (attr_id, attr_name)
}

struct FunctionResultsSpan<'a> {
    pos: usize,
    inner_start: usize,
    close_start: usize,
    end_pos: usize,
    outer_id: Option<&'a str>,
    outer_name: Option<&'a str>,
}

fn try_parse_function_results_children(
    text: &str,
    span: FunctionResultsSpan<'_>,
    cache: &mut MonotonicRegexCache<'_>,
) -> Option<Vec<ParsedXmlToolResponse>> {
    cache.search(
        XmlRegexKey::ResultOpen,
        &RESULT_OPEN_RE,
        span.inner_start,
        Some(span.close_start),
    )?;

    let mut result_blocks: Vec<(usize, Option<&str>, &str)> = Vec::new();
    let mut scan_cur = span.inner_start;
    while scan_cur < span.close_start {
        let Some(r_open) = cache.search(
            XmlRegexKey::ResultOpen,
            &RESULT_OPEN_RE,
            scan_cur,
            Some(span.close_start),
        ) else {
            break;
        };
        if !text[scan_cur..r_open.0].trim().is_empty() {
            return None;
        }
        let r_close = cache.search(
            XmlRegexKey::ResultClose,
            &RESULT_CLOSE_RE,
            r_open.1,
            Some(span.close_start),
        )?;
        if cache
            .search(
                XmlRegexKey::ResultOpen,
                &RESULT_OPEN_RE,
                r_open.1,
                Some(r_close.0),
            )
            .is_some()
        {
            return None;
        }
        let r_attrs = RESULT_OPEN_RE
            .captures(&text[r_open.0..r_open.1])
            .and_then(|c| c.get(1))
            .map(|m| m.as_str());
        result_blocks.push((r_open.0, r_attrs, &text[r_open.1..r_close.0]));
        scan_cur = r_close.1;
    }

    if result_blocks.is_empty() || !text[scan_cur..span.close_start].trim().is_empty() {
        return None;
    }

    let total = result_blocks.len();
    let mut responses = Vec::with_capacity(total);
    for (idx_r, &(r_start, r_attrs, r_body)) in result_blocks.iter().enumerate() {
        let (r_attr_id, r_attr_name) = extract_open_tag_id_and_name(r_attrs);
        let r_call_id = r_attr_id.or_else(|| {
            (total == 1)
                .then_some(span.outer_id?)
                .map(ToString::to_string)
        });
        let inner_name = extract_func_result_tool_name(r_body);
        let r_name = r_attr_name.or(inner_name).or_else(|| {
            (total == 1)
                .then_some(span.outer_name?)
                .map(ToString::to_string)
        });
        let slice_start = if idx_r == 0 { span.pos } else { r_start };
        let slice_end = if idx_r + 1 == total {
            span.end_pos
        } else {
            result_blocks[idx_r + 1].0
        };
        responses.push(ParsedXmlToolResponse {
            call_id: r_call_id,
            name: r_name,
            content: format_tool_result_content(r_body.trim()),
            raw_xml: text[slice_start..slice_end].to_string(),
        });
    }
    Some(responses)
}

fn try_parse_user_tool_response_at(
    text: &str,
    pos: usize,
    cache: &mut MonotonicRegexCache<'_>,
    known_call_ids: Option<&FxHashSet<String>>,
    known_tool_names: Option<&FxHashSet<String>>,
) -> Option<(usize, Vec<ParsedXmlToolResponse>)> {
    let open_caps = match_prefix_captures(&TOOL_RESPONSE_OPEN_RE, text, pos, 256)?;
    let full = open_caps.get(0)?;
    if full.as_str().trim_end().ends_with("/>") {
        return None;
    }
    let tag_name = open_caps.get(1)?.as_str().to_ascii_lowercase();
    let (attr_id, attr_name) = extract_open_tag_id_and_name(open_caps.get(2).map(|m| m.as_str()));
    let (close_key, close_re) = if tag_name == "tool_response" {
        (XmlRegexKey::ToolResponseClose, &*TOOL_RESPONSE_CLOSE_RE)
    } else {
        (
            XmlRegexKey::FunctionResultsClose,
            &*FUNCTION_RESULTS_CLOSE_RE,
        )
    };
    let inner_start = pos + full.end();
    let body_pos = skip_ws(text, inner_start);
    let bytes = text.as_bytes();

    if body_pos < bytes.len()
        && matches!(bytes[body_pos], b'{' | b'[')
        && let Ok((decoded, after_json)) = stream_raw_decode(text, body_pos)
    {
        let ws_end = skip_ws(text, after_json);
        if let Some(close_m) = match_prefix_find(close_re, text, ws_end, 64) {
            let end_pos = ws_end + close_m.end();
            let raw_xml = text[pos..end_pos].to_string();
            if is_tool_response_envelope(&decoded, known_call_ids, known_tool_names)
                && let Some(obj) = decoded.as_object()
            {
                let env_id = first_non_empty_str(obj, &RESPONSE_ID_KEYS).map(ToString::to_string);
                let env_name =
                    first_non_empty_str(obj, &RESPONSE_NAME_KEYS).map(ToString::to_string);
                let mut payload_val = Value::String(String::new());
                for key in RESPONSE_PAYLOAD_KEYS {
                    if let Some(candidate) = obj.get(key)
                        && !candidate.is_null()
                        && candidate.as_str() != Some("")
                    {
                        payload_val = candidate.clone();
                        break;
                    }
                }
                return Some((
                    end_pos,
                    vec![ParsedXmlToolResponse {
                        call_id: env_id.or(attr_id),
                        name: env_name.or(attr_name),
                        content: format_json_value(&payload_val),
                        raw_xml,
                    }],
                ));
            }
            return Some((
                end_pos,
                vec![ParsedXmlToolResponse {
                    call_id: attr_id,
                    name: attr_name,
                    content: format_json_value(&decoded),
                    raw_xml,
                }],
            ));
        }
    }

    let (close_start, end_pos) = cache.search(close_key, close_re, inner_start, None)?;
    if tag_name == "function_results"
        && let Some(multi) = try_parse_function_results_children(
            text,
            FunctionResultsSpan {
                pos,
                inner_start,
                close_start,
                end_pos,
                outer_id: attr_id.as_deref(),
                outer_name: attr_name.as_deref(),
            },
            cache,
        )
    {
        return Some((end_pos, multi));
    }

    let inner = text[inner_start..close_start].trim();
    let name_fallback = if tag_name == "function_results" {
        extract_func_result_tool_name(inner)
    } else {
        None
    };

    Some((
        end_pos,
        vec![ParsedXmlToolResponse {
            call_id: attr_id,
            name: attr_name.or(name_fallback),
            content: format_tool_result_content(inner),
            raw_xml: text[pos..end_pos].to_string(),
        }],
    ))
}

/// Returns `Some(segments)` only when at least one XML tool response block is extracted,
/// avoiding a full string clone on plain user turns.
pub(crate) fn try_split_xml_tool_responses_from_user_text<'a>(
    text: &'a str,
    known_call_ids: Option<&FxHashSet<String>>,
    known_tool_names: Option<&FxHashSet<String>>,
    cache: Option<&mut MonotonicRegexCache<'a>>,
) -> Option<Vec<UserContentSegment>> {
    if !text.contains('<') || !TOOL_RESPONSE_PROBE_RE.is_match(text) {
        return None;
    }
    let mut owned_cache;
    let active_cache: &mut MonotonicRegexCache<'_> = match cache {
        Some(c) => c,
        None => {
            owned_cache = MonotonicRegexCache::new(text);
            &mut owned_cache
        }
    };
    let matches = scan_outer_xml_blocks(text, |src, idx| {
        try_parse_user_tool_response_at(src, idx, active_cache, known_call_ids, known_tool_names)
    });
    if matches.is_empty() {
        return None;
    }

    let mut segments = Vec::new();
    let mut cursor = 0usize;
    for (start, end, resps) in matches {
        if start > cursor {
            let gap = text[cursor..start].trim();
            if !gap.is_empty() {
                segments.push(UserContentSegment::TextGap(gap.to_string()));
            }
        }
        for resp in resps {
            segments.push(UserContentSegment::ToolResponse(resp));
        }
        cursor = cursor.max(end);
    }
    if cursor < text.len() {
        let tail = text[cursor..].trim();
        if !tail.is_empty() {
            segments.push(UserContentSegment::TextGap(tail.to_string()));
        }
    }
    Some(segments)
}

/// Splits user message prose into ordered ordinary text gaps and XML tool response blocks.
#[cfg(test)]
pub(crate) fn split_xml_tool_responses_from_user_text<'a>(
    text: &'a str,
    known_call_ids: Option<&FxHashSet<String>>,
    known_tool_names: Option<&FxHashSet<String>>,
    cache: Option<&mut MonotonicRegexCache<'a>>,
) -> Vec<UserContentSegment> {
    try_split_xml_tool_responses_from_user_text(text, known_call_ids, known_tool_names, cache)
        .unwrap_or_else(|| vec![UserContentSegment::TextGap(text.to_string())])
}
