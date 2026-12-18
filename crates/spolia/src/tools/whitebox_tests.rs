//! Whitebox unit tests for internal tool XML parsing, monotonic regex caches, JSON repair, and shell helpers.
//!
//! Guards linear-time O(N) XML tool-call/response scanning, RFC 8259 control-char escaping,
//! DeepSeek/GLM tool dialects, strict ASCII shell parsing, and CJK attribute windows.

#![cfg(test)]

use std::borrow::Cow;

use regex::Regex;
use serde_json::{Value, json};

use crate::tools::json_repair::{
    escape_raw_controls_in_json_strings, format_tool_result_content, split_leading_inline_thought,
    value_to_trimmed_string,
};
use crate::tools::shell::files_of_command;
use crate::tools::xml_cache::{MonotonicRegexCache, XmlRegexKey};
use crate::tools::xml_calls::extract_xml_tool_calls_from_assistant_text;
use crate::tools::xml_responses::{UserContentSegment, split_xml_tool_responses_from_user_text};
use crate::types::json_util::{dump_bounded_json, format_bounded_json};

#[test]
fn monotonic_regex_cache_single_scan_for_4000_queries() {
    let close_re = Regex::new(r"(?i)</tool_call\s*>").expect("regex compiles");
    let unclosed = format!(
        "{}{}",
        "<tool_call>x ".repeat(4000),
        "a".repeat(1024 * 1024)
    );
    let mut cache_miss = MonotonicRegexCache::new(&unclosed);
    for idx in 0..4000 {
        assert!(
            cache_miss
                .search(XmlRegexKey::ToolCallClose, &close_re, idx * 13, None)
                .is_none()
        );
    }
    assert_eq!(cache_miss.pattern_scans, 1);
    assert_eq!(cache_miss.queries, 4000);

    let eof_text = format!("{unclosed}</tool_call>");
    let expected_start = eof_text.len() - "</tool_call>".len();
    let mut cache_hit = MonotonicRegexCache::new(&eof_text);
    for idx in 0..4000 {
        assert_eq!(
            cache_hit.search(XmlRegexKey::ToolCallClose, &close_re, idx * 13, None),
            Some((expected_start, eof_text.len()))
        );
    }
    assert_eq!(cache_hit.pattern_scans, 1);
    assert_eq!(cache_hit.queries, 4000);
}

#[test]
fn unclosed_xml_8mb_strictly_linear_bounds() {
    let filler = "a".repeat(8 * 1024 * 1024);
    let mut noise = String::new();
    for i in 0..800 {
        noise.push_str(&format!(
            "<tool_call>unclosed {i} <function_calls> <｜DSML｜function_calls> <ns{}:tool_call> <invoke name=\"x\"> ",
            i % 100
        ));
    }
    let tail_call = r#"<tool_call>{"name":"Read","arguments":{"path":"/a.py"}}</tool_call>"#;
    let assistant_text = format!("{noise}{filler}{tail_call}");
    let unclosed_user_pure = format!(
        "{}{}",
        "<tool_response>unclosed <function_results>unclosed ".repeat(2000),
        filler
    );
    let unclosed_user_tail = format!(
        "{}{}<tool_response>content</tool_response>",
        "<function_results>unclosed ".repeat(2000),
        filler
    );

    let mut asst_cache = MonotonicRegexCache::new(&assistant_text);
    let mut pure_cache = MonotonicRegexCache::new(&unclosed_user_pure);
    let mut tail_cache = MonotonicRegexCache::new(&unclosed_user_tail);

    let (_, calls) =
        extract_xml_tool_calls_from_assistant_text(&assistant_text, Some(&mut asst_cache));
    let pure_segs = split_xml_tool_responses_from_user_text(
        &unclosed_user_pure,
        None,
        None,
        Some(&mut pure_cache),
    );
    let tail_segs = split_xml_tool_responses_from_user_text(
        &unclosed_user_tail,
        None,
        None,
        Some(&mut tail_cache),
    );

    assert!(asst_cache.pattern_scans <= 6);
    assert!(asst_cache.ns_scans <= 2);
    assert!(asst_cache.queries <= 4000);
    assert_eq!(asst_cache.region_sliced_chars, 0);
    assert!(pure_cache.pattern_scans <= 2);
    assert!(pure_cache.queries <= 4000);
    assert!(tail_cache.pattern_scans <= 3);
    assert!(tail_cache.queries <= 4005);

    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "Read");
    assert!(
        pure_segs
            .iter()
            .all(|seg| !matches!(seg, UserContentSegment::ToolResponse(_)))
    );
    let resps: Vec<_> = tail_segs
        .iter()
        .filter_map(|seg| match seg {
            UserContentSegment::ToolResponse(r) => Some(r),
            UserContentSegment::TextGap(_) => None,
        })
        .collect();
    assert_eq!(resps.len(), 1);
    assert_eq!(resps[0].content, "content");
}

#[test]
fn fake_open_tags_6mb_strictly_linear_bounds() {
    let filler = "x".repeat(6 * 1024 * 1024);

    let text_plain = format!(
        "{}{}</tool_call>",
        "<tool_call>not json ".repeat(4000),
        filler
    );
    let mut cache_plain = MonotonicRegexCache::new(&text_plain);
    let (_, calls) =
        extract_xml_tool_calls_from_assistant_text(&text_plain, Some(&mut cache_plain));
    assert!(calls.is_empty());
    assert_eq!(cache_plain.pattern_scans, 0);
    assert_eq!(cache_plain.queries, 0);
    assert_eq!(cache_plain.region_sliced_chars, 0);

    let text_bad = format!("{}{}</tool_call>", "<tool_call>{bad ".repeat(4000), filler);
    let mut cache_bad = MonotonicRegexCache::new(&text_bad);
    let (_, calls) = extract_xml_tool_calls_from_assistant_text(&text_bad, Some(&mut cache_bad));
    assert!(calls.is_empty());
    assert_eq!(cache_bad.pattern_scans, 0);
    assert_eq!(cache_bad.queries, 0);
    assert_eq!(cache_bad.region_sliced_chars, 0);

    let text_glm = format!(
        "{}{}</tool_call>",
        "<tool_call>glm_fn <arg_key>k</arg_key><arg_value>v</arg_value> junk ".repeat(2000),
        filler
    );
    let mut cache_glm = MonotonicRegexCache::new(&text_glm);
    let (_, calls) = extract_xml_tool_calls_from_assistant_text(&text_glm, Some(&mut cache_glm));
    assert!(calls.is_empty());
    assert_eq!(cache_glm.pattern_scans, 3);
    assert!(cache_glm.queries <= 4 * 2000);
    assert_eq!(cache_glm.region_sliced_chars, 0);

    let text_fn_calls = format!(
        "{}{}<function_calls><invoke name=\"ok\"></invoke></function_calls>",
        "<function_calls>no_invoke ".repeat(4000),
        filler
    );
    let mut cache_fn = MonotonicRegexCache::new(&text_fn_calls);
    let (_, calls) =
        extract_xml_tool_calls_from_assistant_text(&text_fn_calls, Some(&mut cache_fn));
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ok");
    assert!(cache_fn.pattern_scans <= 3);
    assert!(cache_fn.queries <= 3 * 4001);
    assert!(cache_fn.region_sliced_chars > 0 && cache_fn.region_sliced_chars < 64);

    let text_ctrl_far = format!(
        "{}{}</tool_call>",
        "<tool_call>{\"cmd\":\"\n".repeat(2000),
        filler
    );
    let mut cache_ctrl_far = MonotonicRegexCache::new(&text_ctrl_far);
    let (_, calls) =
        extract_xml_tool_calls_from_assistant_text(&text_ctrl_far, Some(&mut cache_ctrl_far));
    assert!(calls.is_empty());
    assert_eq!(cache_ctrl_far.pattern_scans, 1);
    assert_eq!(cache_ctrl_far.queries, 2000);
    assert_eq!(cache_ctrl_far.control_escape_attempts, 0);
    assert_eq!(cache_ctrl_far.region_sliced_chars, 0);

    let text_ctrl_near = format!(
        "{}{}</tool_call>",
        "<tool_call>{\"cmd\":\"\n".repeat(500),
        "x".repeat(1024)
    );
    let mut cache_ctrl_near = MonotonicRegexCache::new(&text_ctrl_near);
    let (_, calls) =
        extract_xml_tool_calls_from_assistant_text(&text_ctrl_near, Some(&mut cache_ctrl_near));
    assert!(calls.is_empty());
    assert_eq!(cache_ctrl_near.control_escape_attempts, 2);
    assert_eq!(cache_ctrl_near.pattern_scans, 2);
    assert!(cache_ctrl_near.queries <= 2 * 500);
}

#[test]
fn deepseek_native_and_compact_dialects_ascii_glm_and_shell_digit_guards() {
    let text = "Checking file.\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n{\"path\":\"/repo/lib.rs\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
    let (cleaned, calls) = extract_xml_tool_calls_from_assistant_text(text, None);
    assert_eq!(cleaned, "Checking file.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "read_file");
    assert_eq!(
        calls[0].parsed_args.as_dict().and_then(|d| d.get("path")),
        Some(&Value::String("/repo/lib.rs".to_string()))
    );

    // DeepSeek V3.1 compact form without leading `function<｜tool▁sep｜>`.
    let ds_text = "Reading file.\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{\"path\":\"/repo/lib.rs\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
    let (cleaned_ds, calls_ds) = extract_xml_tool_calls_from_assistant_text(ds_text, None);
    assert_eq!(cleaned_ds, "Reading file.");
    assert_eq!(calls_ds.len(), 1);
    assert_eq!(calls_ds[0].name, "read_file");
    assert_eq!(
        calls_ds[0]
            .parsed_args
            .as_dict()
            .and_then(|d| d.get("path")),
        Some(&Value::String("/repo/lib.rs".into()))
    );

    // Strict ASCII `\w` prevents `<tool_call>Note中文说明</tool_call>` from matching as GLM zero-arg tool.
    let cjk_prose = "Example: <tool_call>Note中文说明</tool_call>";
    let (cleaned_cjk, calls_cjk) = extract_xml_tool_calls_from_assistant_text(cjk_prose, None);
    assert!(calls_cjk.is_empty());
    assert_eq!(cleaned_cjk, cjk_prose);

    // Strict ASCII `[0-9]` rejects full-width digits in pure slice pipe.
    assert!(files_of_command("cat /repo/a.py | head -n ２0", None).is_empty());
    assert_eq!(
        files_of_command("cat /repo/a.py | head -n 20", None),
        vec!["/repo/a.py"]
    );
}

#[test]
fn json_repair_rfc8259_controls_cow_borrowed_and_falsy_value_parity() {
    let deep_array = "[".repeat(5000);
    assert_eq!(format_tool_result_content(&deep_array), deep_array);

    let clean = "{\n\t\"path\": \"/repo/lib.rs\",\n\t\"ok\": true\n}";
    let res_clean = escape_raw_controls_in_json_strings(clean);
    assert!(matches!(res_clean, Cow::Borrowed(_)));
    assert!(std::ptr::eq(res_clean.as_ref(), clean));

    let dirty = "{\"out\":\"line1\n\r\t\x08\x0c\x00\x1b[31mred\x1b[0m\"}";
    let repaired = escape_raw_controls_in_json_strings(dirty);
    assert!(matches!(repaired, Cow::Owned(_)));
    let parsed: Value = serde_json::from_str(&repaired).expect("RFC 8259 valid JSON");
    assert_eq!(
        parsed["out"].as_str(),
        Some("line1\n\r\t\x08\x0c\x00\x1b[31mred\x1b[0m")
    );

    let xml = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"out\":\"\x1b[31mfail\nline2\"}}</tool_call>";
    let (_, calls) = extract_xml_tool_calls_from_assistant_text(xml, None);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "bash");
    assert_eq!(
        calls[0]
            .parsed_args
            .as_dict()
            .and_then(|d| d.get("out"))
            .and_then(Value::as_str),
        Some("\x1b[31mfail\nline2")
    );

    for val in [
        json!({"a": 1, "b": [2, 3]}),
        json!({}),
        json!([]),
        json!("scalar"),
    ] {
        assert_eq!(format_bounded_json(&val), dump_bounded_json(&val).0);
    }

    assert_eq!(value_to_trimmed_string(Some(&json!(0.0))), "");
    assert_eq!(value_to_trimmed_string(Some(&json!({}))), "");
    assert_eq!(value_to_trimmed_string(Some(&json!([]))), "");
}

#[test]
fn unicode_cjk_char_window_parses_xml_tool_response_attributes() {
    let long_cjk_attr = "汉".repeat(120); // 120 chars = 360 UTF-8 bytes (>256 bytes, <256 chars)
    let user_text = format!("<tool_response id=\"c1\" note=\"{long_cjk_attr}\">ok</tool_response>");
    let segs = split_xml_tool_responses_from_user_text(&user_text, None, None, None);
    assert_eq!(segs.len(), 1);
    match &segs[0] {
        UserContentSegment::ToolResponse(resp) => {
            assert_eq!(resp.call_id.as_deref(), Some("c1"));
            assert_eq!(resp.content, "ok");
        }
        UserContentSegment::TextGap(_) => panic!("expected parsed XML tool response"),
    }
}

#[test]
fn inline_thought_strip_handles_large_tail_without_full_scan() {
    let huge_tail = format!(
        "{}{}",
        "<tool_call>noise</tool_call>\n".repeat(4000),
        "a".repeat(8 * 1024 * 1024)
    );
    let thought_payload = format!("<think>short plan</think>\n{huge_tail}");
    let (thought, remaining) = split_leading_inline_thought(&thought_payload);
    assert_eq!(thought, "short plan");
    assert!(remaining.starts_with("<tool_call>noise</tool_call>"));
}
