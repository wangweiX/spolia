//! Containerized `<invoke>`, DSML, namespaced, and DeepSeek native XML tool-call parsers.
//!
//! Handles `<function_calls>`, `<｜DSML｜function_calls>`, `<ns:function_calls>`, standalone
//! `<invoke>`, and `<｜tool▁calls▁begin｜>` assistant tool-call dialects outside code fences.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::harness::fence_scanner::{find_iter_in_range, first_capture_group};
use crate::tools::xml_cache::{
    MonotonicRegexCache, NS_CONTAINER_OPEN_RE, XmlRegexKey, match_prefix_captures,
    match_prefix_find, prefix_char_window,
};
use crate::tools::xml_calls::{ParsedXmlToolCall, make_call, parse_parameter_blocks};
use crate::types::json_util::compile_static_regex;

pub(crate) static DSML_CONTAINER_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<\s*[|｜][\s|｜]*DSML[\s|｜]*function_calls\s*>"));
pub(crate) static DSML_CONTAINER_CLOSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(r"(?i)<\s*/\s*[|｜][\s|｜]*DSML[\s|｜]*function_calls\s*>")
});
pub(crate) static PLAIN_CONTAINER_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<function_calls\s*>"));
pub(crate) static PLAIN_CONTAINER_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)</function_calls\s*>"));

pub(crate) static INVOKE_OPEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r#"(?i)<\s*(?:[|｜][\s|｜]*DSML[\s|｜]*|[A-Za-z_][0-9A-Za-z_-]{0,31}:)?invoke\b[^>]*\bname\s*=\s*(?:"([^"]+)"|'([^']+)')[^>]*>"#,
    )
});
pub(crate) static INVOKE_CLOSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"(?i)<\s*/\s*(?:[|｜][\s|｜]*DSML[\s|｜]*|[A-Za-z_][0-9A-Za-z_-]{0,31}:)?invoke\s*>",
    )
});
pub(crate) static INVOKE_PARAM_OPEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r#"(?i)<\s*(?:[|｜][\s|｜]*DSML[\s|｜]*|[A-Za-z_][0-9A-Za-z_-]{0,31}:)?parameter\b[^>]*\bname\s*=\s*(?:"([^"]+)"|'([^']+)')[^>]*>"#,
    )
});
pub(crate) static INVOKE_PARAM_CLOSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"(?i)<\s*/\s*(?:[|｜][\s|｜]*DSML[\s|｜]*|[A-Za-z_][0-9A-Za-z_-]{0,31}:)?parameter\s*>",
    )
});

pub(crate) static DEEPSEEK_CALLS_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<[|｜]tool[▁_]calls[▁_]begin[|｜]>"));
pub(crate) static DEEPSEEK_CALLS_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?i)<[|｜]tool[▁_]calls[▁_]end[|｜]>"));
pub(crate) static DEEPSEEK_SINGLE_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"(?is)<[|｜]tool[▁_]call[▁_]begin[|｜]>\s*(?:function\s*<[|｜]tool[▁_]sep[|｜]>\s*)?([^\s<>\r\n]+)\s*(?:<[|｜]tool[▁_]sep[|｜]>\s*)?(?:```(?:json)?\s*)?(.*?)(?:\s*```)?\s*<[|｜]tool[▁_]call[▁_]end[|｜]>",
    )
});

fn parse_invokes_in_region(region: &str, allow_unclosed_last: bool) -> Vec<ParsedXmlToolCall> {
    let mut opens: Vec<(usize, usize, String)> = Vec::new();
    for caps in INVOKE_OPEN_RE.captures_iter(region) {
        let Some(full) = caps.get(0) else {
            continue;
        };
        let name = first_capture_group(&caps).unwrap_or("").to_string();
        opens.push((full.start(), full.end(), name));
    }
    if opens.is_empty() {
        return Vec::new();
    }
    let mut calls = Vec::new();
    for idx in 0..opens.len() {
        let (o_start, o_end, ref name) = opens[idx];
        if name.is_empty() {
            continue;
        }
        let limit = if idx + 1 < opens.len() {
            opens[idx + 1].0
        } else {
            region.len()
        };
        let close_m = find_iter_in_range(&INVOKE_CLOSE_RE, region, o_end, limit).next();
        if close_m.is_none() && !allow_unclosed_last {
            continue;
        }
        let body_end = close_m.map_or(limit, |m| m.start());
        let raw_end = close_m.map_or(limit, |m| m.end());
        let args = parse_parameter_blocks(
            &region[o_end..body_end],
            &INVOKE_PARAM_OPEN_RE,
            &INVOKE_PARAM_CLOSE_RE,
        );
        calls.push(make_call(
            None,
            name.clone(),
            Value::Object(args),
            &region[o_start..raw_end],
        ));
    }
    calls
}

fn match_invoke_container_bounds(
    text: &str,
    pos: usize,
    cache: &mut MonotonicRegexCache<'_>,
) -> Option<(usize, usize, usize, bool)> {
    let static_containers = [
        (
            XmlRegexKey::DsmlContainerOpen,
            &*DSML_CONTAINER_OPEN_RE,
            XmlRegexKey::DsmlContainerClose,
            &*DSML_CONTAINER_CLOSE_RE,
            true,
        ),
        (
            XmlRegexKey::PlainContainerOpen,
            &*PLAIN_CONTAINER_OPEN_RE,
            XmlRegexKey::PlainContainerClose,
            &*PLAIN_CONTAINER_CLOSE_RE,
            false,
        ),
    ];
    for (open_key, open_re, close_key, close_re, allow_unclosed) in static_containers {
        if let Some(open_m) = match_prefix_find(open_re, text, pos, 256) {
            let inner_start = pos + open_m.end();
            let close_span = cache.search(close_key, close_re, inner_start, None)?;
            if cache
                .search(open_key, open_re, inner_start, Some(close_span.0))
                .is_some()
            {
                return None;
            }
            return Some((inner_start, close_span.0, close_span.1, allow_unclosed));
        }
    }

    let prefix = prefix_char_window(text, pos, 256);
    if prefix.contains(':')
        && let Some(caps) = match_prefix_captures(&NS_CONTAINER_OPEN_RE, text, pos, 256)
        && let (Some(full), Some(ns_m), Some(kind_m)) = (caps.get(0), caps.get(1), caps.get(2))
    {
        let ns_name = ns_m.as_str().to_ascii_lowercase();
        let tag_kind = kind_m.as_str().to_ascii_lowercase();
        let inner_start = pos + full.end();
        let close_span = cache.search_ns(&ns_name, &tag_kind, inner_start, None, true)?;
        if cache
            .search_ns(&ns_name, &tag_kind, inner_start, Some(close_span.0), false)
            .is_some()
        {
            return None;
        }
        return Some((inner_start, close_span.0, close_span.1, false));
    }
    None
}

fn try_parse_deepseek_tool_calls_at(
    text: &str,
    pos: usize,
    cache: &mut MonotonicRegexCache<'_>,
) -> Option<(usize, Vec<ParsedXmlToolCall>)> {
    let bytes = text.as_bytes();
    if pos + 1 >= bytes.len() || !matches!(bytes[pos + 1], b'|' | 0xEF) {
        return None;
    }
    let open_m = match_prefix_find(&DEEPSEEK_CALLS_OPEN_RE, text, pos, 64)?;
    let inner_start = pos + open_m.end();
    let close_span = cache.search(
        XmlRegexKey::DeepSeekCallsClose,
        &DEEPSEEK_CALLS_CLOSE_RE,
        inner_start,
        None,
    )?;
    if cache
        .search(
            XmlRegexKey::DeepSeekCallsOpen,
            &DEEPSEEK_CALLS_OPEN_RE,
            inner_start,
            Some(close_span.0),
        )
        .is_some()
    {
        return None;
    }
    let region = &text[inner_start..close_span.0];
    cache.region_sliced_chars += region.chars().count();
    let mut calls = Vec::new();
    for caps in DEEPSEEK_SINGLE_CALL_RE.captures_iter(region) {
        let (Some(full), Some(name_m)) = (caps.get(0), caps.get(1)) else {
            continue;
        };
        let name = name_m.as_str().trim().to_string();
        if name.is_empty() {
            continue;
        }
        let body = caps.get(2).map_or("", |m| m.as_str().trim());
        let raw_args = if body.is_empty() {
            Value::Object(Map::new())
        } else {
            serde_json::from_str::<Value>(body).unwrap_or_else(|_| Value::String(body.to_string()))
        };
        calls.push(make_call(None, name, raw_args, full.as_str()));
    }
    if calls.is_empty() {
        return None;
    }
    let end_pos = close_span.1;
    if calls.len() == 1 {
        calls[0].raw_xml = text[pos..end_pos].to_string();
    }
    Some((end_pos, calls))
}

/// Parses containerized `<function_calls>`, DSML, namespaced/standalone `<invoke>`, or DeepSeek native tool calls at `pos`.
pub(crate) fn try_parse_invoke_or_container_at(
    text: &str,
    pos: usize,
    cache: &mut MonotonicRegexCache<'_>,
) -> Option<(usize, Vec<ParsedXmlToolCall>)> {
    if let Some((inner_start, close_start, container_end, allow_unclosed)) =
        match_invoke_container_bounds(text, pos, cache)
    {
        cache.search(
            XmlRegexKey::InvokeOpen,
            &INVOKE_OPEN_RE,
            inner_start,
            Some(close_start),
        )?;
        let container_region = &text[inner_start..close_start];
        cache.region_sliced_chars += container_region.chars().count();
        let mut calls = parse_invokes_in_region(container_region, allow_unclosed);
        if !calls.is_empty() {
            if calls.len() == 1 {
                calls[0].raw_xml = text[pos..container_end].to_string();
            }
            return Some((container_end, calls));
        }
        return None;
    }

    if let Some(inv_caps) = match_prefix_captures(&INVOKE_OPEN_RE, text, pos, 512)
        && let Some(full) = inv_caps.get(0)
        && let Some(name) = first_capture_group(&inv_caps).map(ToString::to_string)
    {
        let inv_inner_start = pos + full.end();
        let close_span = cache.search(
            XmlRegexKey::InvokeClose,
            &INVOKE_CLOSE_RE,
            inv_inner_start,
            None,
        )?;
        if cache
            .search(
                XmlRegexKey::InvokeOpen,
                &INVOKE_OPEN_RE,
                inv_inner_start,
                Some(close_span.0),
            )
            .is_some()
        {
            return None;
        }
        let inv_region = &text[inv_inner_start..close_span.0];
        cache.region_sliced_chars += inv_region.chars().count();
        let args =
            parse_parameter_blocks(inv_region, &INVOKE_PARAM_OPEN_RE, &INVOKE_PARAM_CLOSE_RE);
        let end_pos = close_span.1;
        return Some((
            end_pos,
            vec![make_call(
                None,
                name,
                Value::Object(args),
                &text[pos..end_pos],
            )],
        ));
    }

    try_parse_deepseek_tool_calls_at(text, pos, cache)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::tools::xml_calls::extract_xml_tool_calls_from_assistant_text;

    #[test]
    fn parses_dsml_unclosed_last_namespaced_standalone_and_deepseek_calls() {
        let dsml = "<｜DSML｜function_calls><｜DSML｜invoke name=\"Read\"><｜DSML｜parameter name=\"limit\" string=\"true\">10</｜DSML｜parameter></｜DSML｜function_calls>";
        let (_, dsml_calls) = extract_xml_tool_calls_from_assistant_text(dsml, None);
        assert_eq!(dsml_calls.len(), 1);
        assert_eq!(dsml_calls[0].name, "Read");
        assert_eq!(dsml_calls[0].parsed_args.unpacked, json!({"limit": "10"}));

        let namespaced = "<antml:function_calls><antml:invoke name=\"Search\"><antml:parameter name=\"count\">3</antml:parameter></antml:invoke></antml:function_calls>";
        let (_, ns_calls) = extract_xml_tool_calls_from_assistant_text(namespaced, None);
        assert_eq!(ns_calls.len(), 1);
        assert_eq!(ns_calls[0].name, "Search");
        assert_eq!(ns_calls[0].parsed_args.unpacked, json!({"count": 3}));

        let standalone = "<invoke name=\"Ping\"><parameter name=\"ok\">true</parameter></invoke>";
        let (_, single_calls) = extract_xml_tool_calls_from_assistant_text(standalone, None);
        assert_eq!(single_calls.len(), 1);
        assert_eq!(single_calls[0].parsed_args.unpacked, json!({"ok": true}));

        let deepseek = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>stat\n{\"path\":\"/tmp\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let (_, ds_calls) = extract_xml_tool_calls_from_assistant_text(deepseek, None);
        assert_eq!(ds_calls.len(), 1);
        assert_eq!(ds_calls[0].name, "stat");
        assert_eq!(ds_calls[0].parsed_args.unpacked, json!({"path": "/tmp"}));
    }
}
