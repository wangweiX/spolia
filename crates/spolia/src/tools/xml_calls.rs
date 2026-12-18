//! Fence-aware multi-dialect XML tool call extractor for assistant responses.
//!
//! Parses `<tool_call>` dialects (Hermes, Qwen, Hybrid, GLM) and delegates container/invoke/DeepSeek
//! dialects to the internal `xml_invoke` parser outside CommonMark fenced code blocks.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::harness::fence_scanner::{
    find_iter_in_range, first_capture_group, scan_outer_xml_blocks,
};
use crate::tools::json_dom_cap::parse_embedded_json_bounded;
use crate::tools::json_repair::{
    ParsedToolArguments, escape_raw_controls_in_json_strings, parse_tool_arguments_owned,
    stream_raw_decode,
};
use crate::tools::xml_cache::{
    MonotonicRegexCache, XmlRegexKey, match_prefix_captures, match_prefix_find, skip_ws,
    splice_out_spans,
};
use crate::tools::xml_invoke::try_parse_invoke_or_container_at;
use crate::types::json_util::{compile_static_regex, first_non_empty_str, prefix_window};

const MAX_CONTROL_ESCAPE_FALLBACK_CHARS: usize = 65_536;
const HERMES_CALL_ARG_KEYS: [&str; 3] = ["arguments", "parameters", "input"];
const HERMES_CALL_META_KEYS: [&str; 5] = ["id", "call_id", "type", "name", "function"];

pub(crate) static TOOL_CALL_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<(?:\|tool_call\||tool_call)>"));
pub(crate) static TOOL_CALL_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<(?:/tool_calls?\s*|\|/tool_call\|)>"));

pub(crate) static QWEN_FUNC_OPEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r#"(?i)<function(?:\s*=\s*([^\s<>"']+)|\s+name\s*=\s*(?:"([^"]+)"|'([^']+)'))\s*>"#,
    )
});
pub(crate) static QWEN_FUNC_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</function\s*>"));
pub(crate) static PARAM_OPEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r#"(?i)<parameter(?:\s*=\s*([^\s<>"']+)|[^>]*?\bname\s*=\s*(?:"([^"]+)"|'([^']+)')[^>]*)>"#,
    )
});
pub(crate) static PARAM_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</parameter\s*>"));
pub(crate) static HYBRID_NAME_HEAD_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r#"\A\s*\{\s*"name"\s*:\s*"([^"]+)"\s*\}?\s*>?"#));
pub(crate) static GLM_NAME_HEAD_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\A\s*([A-Za-z_][0-9A-Za-z_.:/-]*)\s*"));
pub(crate) static GLM_ARG_KEY_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</arg_key>"));
pub(crate) static GLM_ARG_VAL_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</arg_value>"));
pub(crate) static STRING_TRUE_ATTR_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r#"(?i)\bstring\s*=\s*(?:"true"|'true')"#));
pub(crate) static NUMBER_LITERAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(r"\A-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\z")
});

/// Single XML tool call parsed from assistant prose outside fenced code and inline backticks.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedXmlToolCall {
    /// Optional explicit call identifier (`id` / `call_id`).
    pub call_id: Option<String>,
    /// Extracted tool function name.
    pub name: String,
    /// Pre-parsed argument view shared between linkage and rendering.
    pub parsed_args: ParsedToolArguments,
    /// Exact original XML slice used for accurate raw token estimation.
    pub raw_xml: String,
}

fn coerce_xml_param_value(raw_val: &str, force_string: bool) -> Value {
    let mut trimmed = raw_val;
    if let Some(rest) = trimmed.strip_prefix("\r\n") {
        trimmed = rest;
    } else if let Some(rest) = trimmed.strip_prefix('\n') {
        trimmed = rest;
    }
    if let Some(rest) = trimmed.strip_suffix("\r\n") {
        trimmed = rest;
    } else if let Some(rest) = trimmed.strip_suffix('\n') {
        trimmed = rest;
    }
    if force_string {
        return Value::String(trimmed.to_string());
    }
    let stripped = trimmed.trim();
    if stripped.is_empty() {
        return Value::String(trimmed.to_string());
    }
    let looks_json = stripped.starts_with('{')
        || stripped.starts_with('[')
        || matches!(stripped, "true" | "false" | "null")
        || NUMBER_LITERAL_RE.is_match(stripped);
    if looks_json && let Some(parsed) = parse_embedded_json_bounded(stripped) {
        return parsed;
    }
    Value::String(trimmed.to_string())
}

pub(crate) fn make_call(
    call_id: Option<String>,
    name: String,
    raw_args: Value,
    raw_xml: &str,
) -> ParsedXmlToolCall {
    let parsed_args = parse_tool_arguments_owned(Some(raw_args));
    ParsedXmlToolCall {
        call_id,
        name,
        parsed_args,
        raw_xml: raw_xml.to_string(),
    }
}

fn extract_hermes_call_fields(obj: &Value) -> Option<(Option<String>, String, Value)> {
    let root = obj.as_object()?;
    let call_id = first_non_empty_str(root, &["id", "call_id"]).map(ToString::to_string);
    let (target, target_is_root) = match root.get("function").and_then(Value::as_object) {
        Some(func_obj) => (func_obj, false),
        None => (root, true),
    };
    let fname = first_non_empty_str(target, &["name"])?.to_string();
    let has_arg_key = HERMES_CALL_ARG_KEYS.iter().any(|k| target.contains_key(*k));
    if target_is_root
        && !has_arg_key
        && !root
            .keys()
            .all(|k| HERMES_CALL_META_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    let raw_args = HERMES_CALL_ARG_KEYS
        .iter()
        .find_map(|k| target.get(*k).cloned())
        .unwrap_or_else(|| Value::Object(Map::new()));
    Some((call_id, fname, raw_args))
}

pub(crate) fn parse_parameter_blocks(
    body: &str,
    param_open_re: &Regex,
    param_close_re: &Regex,
) -> Map<String, Value> {
    let mut matches: Vec<(usize, usize, String, bool)> = Vec::new();
    for caps in param_open_re.captures_iter(body) {
        let Some(full) = caps.get(0) else {
            continue;
        };
        let key = first_capture_group(&caps).unwrap_or("").to_string();
        let force_string = STRING_TRUE_ATTR_RE.is_match(full.as_str());
        matches.push((full.start(), full.end(), key, force_string));
    }
    if matches.is_empty() {
        return Map::new();
    }
    let mut args = Map::new();
    for idx in 0..matches.len() {
        let (_, val_start, ref key, force_string) = matches[idx];
        if key.is_empty() {
            continue;
        }
        let next_open_start = if idx + 1 < matches.len() {
            matches[idx + 1].0
        } else {
            body.len()
        };
        let val_end = find_iter_in_range(param_close_re, body, val_start, next_open_start)
            .next()
            .map_or(next_open_start, |m| m.start());
        args.insert(
            key.clone(),
            coerce_xml_param_value(&body[val_start..val_end], force_string),
        );
    }
    args
}

fn try_parse_hermes_json_fast(
    text: &str,
    pos: usize,
    body_pos: usize,
) -> (Option<(usize, Vec<ParsedXmlToolCall>)>, bool) {
    let bytes = text.as_bytes();
    let length = bytes.len();
    if bytes[body_pos] != b'{' {
        return (None, false);
    }
    match stream_raw_decode(text, body_pos) {
        Ok((decoded, after_json)) => {
            if let Some((call_id, name, raw_args)) = extract_hermes_call_fields(&decoded) {
                let mut junk_end = after_json;
                while junk_end < length
                    && matches!(
                        bytes[junk_end],
                        b' ' | b'\t' | b'\r' | b'\n' | b'}' | b']' | b'"' | b'\'' | b'>'
                    )
                {
                    junk_end += 1;
                }
                if let Some(close_m) = match_prefix_find(&TOOL_CALL_CLOSE_RE, text, junk_end, 32) {
                    let end_pos = junk_end + close_m.end();
                    return (
                        Some((
                            end_pos,
                            vec![make_call(call_id, name, raw_args, &text[pos..end_pos])],
                        )),
                        false,
                    );
                }
            }
            (None, false)
        }
        Err(err_msg) => (
            None,
            err_msg.to_ascii_lowercase().contains("control character"),
        ),
    }
}

fn try_repair_control_escaped_hermes_call(
    text: &str,
    pos: usize,
    body_pos: usize,
    close_start: usize,
    end_pos: usize,
    cache: &mut MonotonicRegexCache<'_>,
) -> Option<(usize, Vec<ParsedXmlToolCall>)> {
    let span_bytes = close_start.saturating_sub(body_pos);
    let within_escape_cap = span_bytes <= MAX_CONTROL_ESCAPE_FALLBACK_CHARS
        || (span_bytes <= MAX_CONTROL_ESCAPE_FALLBACK_CHARS * 4
            && text[body_pos..close_start].chars().count() <= MAX_CONTROL_ESCAPE_FALLBACK_CHARS);
    if !within_escape_cap {
        return None;
    }
    let has_inner_open = cache
        .search(
            XmlRegexKey::ToolCallOpen,
            &TOOL_CALL_OPEN_RE,
            body_pos,
            Some(close_start),
        )
        .is_some();
    if has_inner_open && cache.failed_control_closes.contains(&close_start) {
        return None;
    }
    let body = &text[body_pos..close_start];
    cache.region_sliced_chars += body.chars().count();
    cache.control_escape_attempts += 1;
    let trimmed_body = body.trim();
    let stripped_body = body.trim_end_matches([' ', '\t', '\r', '\n', '}', ']', '"', '\'', '>']);
    let mut candidates = vec![trimmed_body];
    if stripped_body != trimmed_body {
        candidates.push(stripped_body);
    }
    for candidate in candidates {
        if !candidate.starts_with('{') {
            continue;
        }
        let repaired = escape_raw_controls_in_json_strings(candidate);
        if let Ok(escaped_obj) = serde_json::from_str::<Value>(&repaired)
            && let Some((call_id, name, raw_args)) = extract_hermes_call_fields(&escaped_obj)
        {
            return Some((
                end_pos,
                vec![make_call(call_id, name, raw_args, &text[pos..end_pos])],
            ));
        }
    }
    if has_inner_open {
        cache.failed_control_closes.insert(close_start);
    }
    None
}

fn try_parse_glm_arg_pairs_call(
    text: &str,
    pos: usize,
    after_glm: usize,
    glm_name: String,
    close_start: usize,
    end_pos: usize,
    cache: &mut MonotonicRegexCache<'_>,
) -> Option<(usize, Vec<ParsedXmlToolCall>)> {
    let mut args = Map::new();
    let mut cursor = after_glm;
    while cursor < close_start {
        if !prefix_window(text, cursor, 9).eq_ignore_ascii_case("<arg_key>") {
            cache.glm_failed_until = cache.glm_failed_until.max(cursor);
            return None;
        }
        let Some(key_close) = cache.search(
            XmlRegexKey::GlmArgKeyClose,
            &GLM_ARG_KEY_CLOSE_RE,
            cursor + 9,
            Some(close_start),
        ) else {
            cache.glm_failed_until = close_start;
            return None;
        };
        let key = text[cursor + 9..key_close.0].trim();
        let val_pos = skip_ws(text, key_close.1);
        if !prefix_window(text, val_pos, 11).eq_ignore_ascii_case("<arg_value>") {
            cache.glm_failed_until = cache.glm_failed_until.max(val_pos);
            return None;
        }
        let Some(val_close) = cache.search(
            XmlRegexKey::GlmArgValClose,
            &GLM_ARG_VAL_CLOSE_RE,
            val_pos + 11,
            Some(close_start),
        ) else {
            cache.glm_failed_until = close_start;
            return None;
        };
        if !key.is_empty() {
            args.insert(
                key.to_string(),
                coerce_xml_param_value(&text[val_pos + 11..val_close.0], false),
            );
        }
        cursor = skip_ws(text, val_close.1);
    }
    if cursor == close_start && !args.is_empty() {
        return Some((
            end_pos,
            vec![make_call(
                None,
                glm_name,
                Value::Object(args),
                &text[pos..end_pos],
            )],
        ));
    }
    cache.glm_failed_until = cache.glm_failed_until.max(cursor);
    None
}

fn try_parse_tool_call_tag_at(
    text: &str,
    pos: usize,
    cache: &mut MonotonicRegexCache<'_>,
) -> (bool, Option<(usize, Vec<ParsedXmlToolCall>)>) {
    let bytes = text.as_bytes();
    let length = bytes.len();
    if pos + 1 >= length || !matches!(bytes[pos + 1], b't' | b'T' | b'|') {
        return (false, None);
    }
    let Some(open_m) = match_prefix_find(&TOOL_CALL_OPEN_RE, text, pos, 32) else {
        return (false, None);
    };
    let body_pos = skip_ws(text, pos + open_m.end());
    if body_pos >= length {
        return (true, None);
    }

    // 1a. Hermes / Qwen JSON via direct streaming raw_decode (immune to literal </tool_call> inside args).
    let (fast_hermes, needs_control_escape) = try_parse_hermes_json_fast(text, pos, body_pos);
    if fast_hermes.is_some() {
        return (true, fast_hermes);
    }

    // O(1) dialect header precheck before searching for close tags.
    let qwen_caps = match_prefix_captures(&QWEN_FUNC_OPEN_RE, text, body_pos, 512);
    let qwen_end = qwen_caps.as_ref().and_then(|c| c.get(0)).map(|m| m.end());
    let qwen_name = qwen_caps
        .as_ref()
        .and_then(first_capture_group)
        .map(ToString::to_string);

    let (hybrid_name, after_hybrid, is_hybrid_head) = if qwen_name.is_none()
        && let Some(hcaps) = match_prefix_captures(&HYBRID_NAME_HEAD_RE, text, body_pos, 512)
        && let Some(full) = hcaps.get(0)
        && let Some(name_m) = hcaps.get(1)
    {
        let h_name = name_m.as_str().trim().to_string();
        let after = skip_ws(text, body_pos + full.end());
        let ok =
            !h_name.is_empty() && match_prefix_find(&PARAM_OPEN_RE, text, after, 512).is_some();
        (h_name, after, ok)
    } else {
        (String::new(), body_pos, false)
    };

    let mut glm_name = String::new();
    let mut after_glm = body_pos;
    let mut is_glm_head = false;
    if qwen_name.is_none()
        && !is_hybrid_head
        && let Some(gcaps) = match_prefix_captures(&GLM_NAME_HEAD_RE, text, body_pos, 512)
        && let Some(full) = gcaps.get(0)
        && let Some(name_m) = gcaps.get(1)
    {
        glm_name = name_m.as_str().trim().to_string();
        after_glm = skip_ws(text, body_pos + full.end());
        if let Some(zero_close) = match_prefix_find(&TOOL_CALL_CLOSE_RE, text, after_glm, 32) {
            let end_pos = after_glm + zero_close.end();
            return (
                true,
                Some((
                    end_pos,
                    vec![make_call(
                        None,
                        glm_name,
                        Value::Object(Map::new()),
                        &text[pos..end_pos],
                    )],
                )),
            );
        }
        is_glm_head = prefix_window(text, after_glm, 9).eq_ignore_ascii_case("<arg_key>")
            && after_glm >= cache.glm_failed_until;
    }

    if !(needs_control_escape || qwen_name.is_some() || is_hybrid_head || is_glm_head) {
        return (true, None);
    }

    let Some((close_start, end_pos)) = cache.search(
        XmlRegexKey::ToolCallClose,
        &TOOL_CALL_CLOSE_RE,
        body_pos,
        None,
    ) else {
        return (true, None);
    };

    // 1a-fallback: JSON string literals containing unescaped raw control bytes (0x00..=0x1F).
    if needs_control_escape
        && let Some(repaired_call) =
            try_repair_control_escaped_hermes_call(text, pos, body_pos, close_start, end_pos, cache)
    {
        return (true, Some(repaired_call));
    }

    // 1b. Qwen3-Coder <function=NAME><parameter=K>V</parameter></function>
    if let (Some(q_end), Some(q_name)) = (qwen_end, qwen_name) {
        let mut param_region = &text[body_pos + q_end..close_start];
        cache.region_sliced_chars += param_region.chars().count();
        if let Some(func_close) = QWEN_FUNC_CLOSE_RE.find(param_region) {
            param_region = &param_region[..func_close.start()];
        }
        let args = parse_parameter_blocks(param_region, &PARAM_OPEN_RE, &PARAM_CLOSE_RE);
        return (
            true,
            Some((
                end_pos,
                vec![make_call(
                    None,
                    q_name,
                    Value::Object(args),
                    &text[pos..end_pos],
                )],
            )),
        );
    }

    // 1c. DeepSeek-Hermes hybrid {"name": "NAME"}<parameter ...>
    if is_hybrid_head {
        let hybrid_region = &text[after_hybrid..close_start];
        cache.region_sliced_chars += hybrid_region.chars().count();
        let args = parse_parameter_blocks(hybrid_region, &PARAM_OPEN_RE, &PARAM_CLOSE_RE);
        if !args.is_empty() {
            return (
                true,
                Some((
                    end_pos,
                    vec![make_call(
                        None,
                        hybrid_name,
                        Value::Object(args),
                        &text[pos..end_pos],
                    )],
                )),
            );
        }
    }

    // 1d. GLM <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>
    if is_glm_head {
        return (
            true,
            try_parse_glm_arg_pairs_call(
                text,
                pos,
                after_glm,
                glm_name,
                close_start,
                end_pos,
                cache,
            ),
        );
    }

    (true, None)
}

fn try_parse_assistant_xml_call_at(
    text: &str,
    pos: usize,
    cache: &mut MonotonicRegexCache<'_>,
) -> Option<(usize, Vec<ParsedXmlToolCall>)> {
    let (matched_tool_open, parsed) = try_parse_tool_call_tag_at(text, pos, cache);
    if matched_tool_open {
        return parsed;
    }
    try_parse_invoke_or_container_at(text, pos, cache)
}

/// Strips fence-aware XML tool calls from assistant text, returning `(cleaned_text, calls)`.
pub fn extract_xml_tool_calls_from_assistant_text<'a>(
    text: &'a str,
    cache: Option<&mut MonotonicRegexCache<'a>>,
) -> (String, Vec<ParsedXmlToolCall>) {
    if memchr::memchr(b'<', text.as_bytes()).is_none() {
        return (text.to_string(), Vec::new());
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
        try_parse_assistant_xml_call_at(src, idx, active_cache)
    });
    if matches.is_empty() {
        return (text.to_string(), Vec::new());
    }
    let mut spans = Vec::with_capacity(matches.len());
    let mut calls = Vec::new();
    for (start, end, batch) in matches {
        spans.push((start, end));
        calls.extend(batch);
    }
    (splice_out_spans(text, &spans), calls)
}
