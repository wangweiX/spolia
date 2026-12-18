//! Differential equivalence, spoof-resistance, custom-registry, and proptest fuzzing suite
//! for zero-content-allocation `AnalysisDetail::SummaryOnly` telemetry mode.

#![forbid(unsafe_code)]

mod common;

use std::sync::Arc;

use common::{DomForceSentinelProtocol, normalize_full_to_summary, png_b64_padded};
use proptest::prelude::*;
use serde::Deserialize;
use serde_json::json;
use spolia::protocols::extensions::has_data_uri_prefix;
use spolia::{
    AnalysisDetail, AnalysisInput, AnalysisReport, ContextCategory, CountingMode, Engine,
    FallbackTokenizer, Locale, TokenCounter,
};

const GOLDEN_JSON: &str = include_str!("fixtures/golden_vectors.json");

#[derive(Debug, Deserialize)]
struct GoldenFixture {
    analysis_cases: Vec<GoldenAnalysisCase>,
}

#[derive(Debug, Deserialize)]
struct GoldenAnalysisCase {
    name: String,
    input: AnalysisInput,
}

fn assert_summary_zero_retained_content(report: &AnalysisReport, ctx: &str) {
    for item in &report.items {
        assert!(
            item.content.is_empty(),
            "[{ctx}] SummaryOnly item '{}' retained non-empty content",
            item.id
        );
        assert_eq!(
            item.content.capacity(),
            0,
            "[{ctx}] SummaryOnly item '{}' retained heap capacity for content",
            item.id
        );
        for media in &item.media {
            if media.slot.is_some() {
                assert!(
                    media.url.is_none(),
                    "[{ctx}] SummaryOnly slotted media retained inline preview url"
                );
            }
            assert!(
                !media.url.as_deref().is_some_and(has_data_uri_prefix),
                "[{ctx}] SummaryOnly media retained Data-URI preview"
            );
        }
    }
}

fn make_png_b64(width: u32, height: u32, extra_bytes: usize) -> String {
    png_b64_padded(width, height, extra_bytes, 0x4B)
}

#[test]
fn all_24_golden_vectors_match_normalized_full_in_en_and_zh() {
    let fixture: GoldenFixture =
        serde_json::from_str(GOLDEN_JSON).expect("golden_vectors.json parses");
    assert_eq!(fixture.analysis_cases.len(), 24);

    for locale in [Locale::En, Locale::ZhCn] {
        let full_engine = Engine::with_locale(locale).expect("full engine");
        let summary_engine = Engine::builder()
            .locale(locale)
            .detail(AnalysisDetail::SummaryOnly)
            .build()
            .expect("summary engine");
        assert_eq!(full_engine.detail(), AnalysisDetail::Full);
        assert_eq!(summary_engine.detail(), AnalysisDetail::SummaryOnly);

        for case in &fixture.analysis_cases {
            let full = full_engine.analyze(&case.input);
            let expected = normalize_full_to_summary(full);

            let via_builder = summary_engine.analyze(&case.input);
            let via_method = full_engine.analyze_summary(&case.input);
            let via_bytes = full_engine.analyze_summary_bytes(
                &case.input,
                case.input.request_body.as_deref().map(str::as_bytes),
            );

            assert_eq!(
                via_builder, expected,
                "[{locale:?}:{}] builder SummaryOnly diverged from normalized Full",
                case.name
            );
            assert_eq!(via_method, expected);
            assert_eq!(via_bytes, expected);
            assert_summary_zero_retained_content(&via_bytes, &case.name);
        }
    }
}

#[test]
fn large_chat_and_responses_verbatim_elision_and_merged_headers_match_full() {
    let log_68k_escaped =
        "2026-12-19 INFO spolia::engine fn run(v: u64) -> u64 { v + 1 } // 上下文校准 🚀\n"
            .repeat(1_100);
    let plain_68k_unescaped =
        "plain unescaped verbatim output block with tokens 1234567890 ".repeat(1_200);
    let compact_json_70k = format!(r#"{{"payload":"{}"}}"#, "x".repeat(70_000));
    let asst_prose_68k = "Detailed engineering summary without angle brackets. ".repeat(1_400);
    let asst_escaped_think = format!(
        "\\u003cthink\\u003eHidden plan\\u003c/think\\u003e{}",
        "Final answer prose. ".repeat(3_600)
    );
    let sub2m_png = format!(
        "data:image/png;base64,{}",
        make_png_b64(1280, 720, 96 * 1024)
    );
    let tiny_png = format!("data:image/png;base64,{}", make_png_b64(32, 32, 64));

    let chat_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "You are an auditor.\n<system-reminder>Check cache.</system-reminder>"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect logs and images."},
                    {"type": "image_url", "image_url": {"url": sub2m_png}},
                    {"type": "image_url", "image_url": {"url": tiny_png}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/keep-http.png"}}
                ]
            },
            {
                "role": "assistant",
                "content": asst_prose_68k,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"echo 1\"}"}},
                    {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"echo 2\"}"}},
                    {"id": "c3", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"echo 3\"}"}},
                    {"id": "c4", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"/repo/a.rs\"}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": log_68k_escaped},
            {"role": "tool", "tool_call_id": "c2", "name": "bash", "content": plain_68k_unescaped},
            {"role": "tool", "tool_call_id": "c3", "name": "bash", "content": compact_json_70k},
            {"role": "tool", "tool_call_id": "c4", "name": "read_file", "content": log_68k_escaped}
        ]
    }))
    .expect("serialize chat");

    let chat_meta = AnalysisInput {
        request_id: "summary-chat".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        prompt_tokens: Some(120_000),
        cache_read_tokens: Some(45_000),
        ..AnalysisInput::default()
    };

    for locale in [Locale::En, Locale::ZhCn] {
        for threads in [1usize, 2, 4, 8] {
            let engine = Engine::builder()
                .locale(locale)
                .bpe_max_threads(threads)
                .build()
                .expect("engine");
            let full = engine.analyze_bytes(&chat_meta, Some(chat_body.as_bytes()));
            let summary = engine.analyze_summary_bytes(&chat_meta, Some(chat_body.as_bytes()));
            assert_eq!(
                summary,
                normalize_full_to_summary(full),
                "chat mismatch locale={locale:?} threads={threads}"
            );
            assert_summary_zero_retained_content(&summary, "chat-large");
            // External HTTP URL must stay preserved while inline Data-URIs become None.
            assert!(
                summary
                    .items
                    .iter()
                    .flat_map(|i| i.media.iter())
                    .any(|m| m.url.as_deref() == Some("https://example.com/keep-http.png"))
            );
        }
    }

    // Verify escaped `\u003cthink\u003e` inside >=64 KiB assistant span falls back cleanly without skipping reasoning extraction.
    let raw_escaped_think = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"assistant","content":"{asst_escaped_think}"}}]}}"#
    );
    let eng = Engine::new().expect("engine");
    let full_think = eng.analyze_bytes(&chat_meta, Some(raw_escaped_think.as_bytes()));
    let summary_think = eng.analyze_summary_bytes(&chat_meta, Some(raw_escaped_think.as_bytes()));
    assert_eq!(summary_think, normalize_full_to_summary(full_think));

    // Verify Responses API `function_call_output` and `mcp_call` (with and without `error`) match Full bit-for-bit.
    let resp_body = serde_json::to_string(&json!({
        "model": "gpt-5",
        "instructions": "Be deterministic.",
        "input": [
            {"type": "function_call", "call_id": "fc1", "name": "bash", "arguments": "{\"cmd\":\"ls\"}"},
            {"type": "function_call_output", "call_id": "fc1", "output": log_68k_escaped},
            {"type": "mcp_call", "id": "m1", "server_label": "repo", "name": "grep", "arguments": "{}", "output": plain_68k_unescaped},
            {"type": "mcp_call", "id": "m2", "server_label": "repo", "name": "grep", "arguments": "{}", "output": log_68k_escaped, "error": "timeout"}
        ]
    }))
    .expect("serialize responses");
    let resp_meta = AnalysisInput {
        request_id: "summary-resp".into(),
        model_name: "gpt-5".into(),
        capability: Some("responses".into()),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    };
    let full_resp = eng.analyze_bytes(&resp_meta, Some(resp_body.as_bytes()));
    let summary_resp = eng.analyze_summary_bytes(&resp_meta, Some(resp_body.as_bytes()));
    assert_eq!(summary_resp, normalize_full_to_summary(full_resp));
    assert_summary_zero_retained_content(&summary_resp, "responses-large");
}

#[test]
fn single_giant_unescaped_span_and_all_whitespace_edge_cases_match_full() {
    let eng_4t = Engine::builder().bpe_max_threads(4).build().expect("4T");
    let eng_1t = Engine::builder().bpe_max_threads(1).build().expect("1T");
    let meta = AnalysisInput {
        request_id: "single-giant".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };

    // >2.5 MiB single unescaped tool output exercises `decode_single_span_parallel` zero-copy borrowed BPE path.
    let giant_unescaped = "pub fn compute(a: u64, b: u64) -> u64 { a + b } ".repeat(56_000);
    assert!(giant_unescaped.len() > 2_500_000);
    let body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": giant_unescaped}
        ]
    }))
    .expect("serialize giant");

    let full = eng_4t.analyze_bytes(&meta, Some(body.as_bytes()));
    let summary_4t = eng_4t.analyze_summary_bytes(&meta, Some(body.as_bytes()));
    let summary_1t = eng_1t.analyze_summary_bytes(&meta, Some(body.as_bytes()));
    let expected = normalize_full_to_summary(full);
    assert_eq!(summary_4t, expected);
    assert_eq!(summary_1t, expected);
    assert_summary_zero_retained_content(&summary_4t, "single-giant");

    // 70 KiB pure whitespace tool outputs (unescaped & escaped) must match Full cleanly.
    let ws_unescaped = " ".repeat(70_000);
    let ws_escaped = " \n\t".repeat(25_000);
    let ws_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "tool", "name": "ws1", "content": ws_unescaped},
            {"role": "tool", "name": "ws2", "content": ws_escaped}
        ]
    }))
    .expect("serialize ws");
    let full_ws = eng_4t.analyze_bytes(&meta, Some(ws_body.as_bytes()));
    let summary_ws = eng_4t.analyze_summary_bytes(&meta, Some(ws_body.as_bytes()));
    assert_eq!(summary_ws, normalize_full_to_summary(full_ws));
}

#[test]
fn anthropic_tool_result_summary_elision_and_openai_chat_isolation_match_full() {
    let eng_4t = Engine::builder().bpe_max_threads(4).build().expect("4T");
    let eng_1t = Engine::builder().bpe_max_threads(1).build().expect("1T");
    let str_log = "2026-12-20 INFO build step passed without warnings\n".repeat(1_800);
    let blk_log = "2026-12-20 WARN retryable timeout on worker pool\n".repeat(1_800);
    let ws_log = " ".repeat(70_000);
    assert!(str_log.len() > 65_536 && blk_log.len() > 65_536);

    let anth_body = serde_json::to_string(&json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "system": "You are a CI analyzer.",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "run_build", "input": {}},
                    {"type": "tool_use", "id": "tu_2", "name": "read_logs", "input": {}},
                    {"type": "tool_use", "id": "tu_3", "name": "empty_out", "input": {}}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": str_log},
                    {"type": "tool_result", "tool_use_id": "tu_2", "content": [{"type": "text", "text": blk_log}]},
                    {"type": "tool_result", "tool_use_id": "tu_3", "content": [{"type": "text", "text": ws_log}]}
                ]
            }
        ]
    }))
    .expect("serialize anthropic");
    let anth_meta = AnalysisInput {
        request_id: "anth-tool-elide".into(),
        model_name: "claude-sonnet-4-5".into(),
        request_endpoint: Some("/v1/messages".into()),
        ..AnalysisInput::default()
    };
    let full_anth = eng_4t.analyze_bytes(&anth_meta, Some(anth_body.as_bytes()));
    let sum_4t = eng_4t.analyze_summary_bytes(&anth_meta, Some(anth_body.as_bytes()));
    let sum_1t = eng_1t.analyze_summary_bytes(&anth_meta, Some(anth_body.as_bytes()));
    let expected_anth = normalize_full_to_summary(full_anth);
    assert_eq!(sum_4t, expected_anth);
    assert_eq!(sum_1t, expected_anth);
    assert_summary_zero_retained_content(&sum_4t, "anthropic-tool-result");

    // Non-Anthropic OpenAI Chat payload carrying a `tool_result`-shaped array block must match Full identically.
    let chat_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": [{"type": "tool_result", "content": str_log}]}
        ]
    }))
    .expect("serialize chat");
    let chat_meta = AnalysisInput {
        request_id: "chat-non-anthropic-guard".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    let full_chat = eng_4t.analyze_bytes(&chat_meta, Some(chat_body.as_bytes()));
    let sum_chat = eng_4t.analyze_summary_bytes(&chat_meta, Some(chat_body.as_bytes()));
    assert_eq!(sum_chat, normalize_full_to_summary(full_chat));
    assert_summary_zero_retained_content(&sum_chat, "chat-non-anthropic");
}

#[test]
fn spoofed_elided_text_tokens_bad_utf8_and_custom_registries_preserve_invariants() {
    let eng = Engine::builder()
        .bpe_max_threads(4)
        .build()
        .expect("engine");
    let meta = AnalysisInput {
        request_id: "spoof-and-custom".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };

    // Spoofed `\u0000SPOLIA_TXT\u0000...` literal cannot hijack token or char_count accounting.
    let spoof_body = br#"{"model":"gpt-4o","messages":[{"role":"tool","name":"evil","content":"\u0000SPOLIA_TXT\u00000000000000000001\u000099999999\u000088888888"}]}"#;
    let full_spoof = eng.analyze_bytes(&meta, Some(spoof_body));
    let summary_spoof = eng.analyze_summary_bytes(&meta, Some(spoof_body));
    assert_eq!(summary_spoof, normalize_full_to_summary(full_spoof));
    assert!(summary_spoof.summary.prompt_tokens < 1_000);

    // Overwritten duplicate key with invalid UTF-8 still degrades to Truncated in SummaryOnly.
    let pad = "a".repeat(70_000);
    let bad_dup = [
        br#"{"model":"gpt-4o","messages":[{"role":"tool","name":"t","content":""#.as_slice(),
        pad.as_bytes(),
        &[0xFF, 0xFE],
        br#"","content":"ok"}]}"#.as_slice(),
    ]
    .concat();
    assert_eq!(
        eng.analyze_summary_bytes(&meta, Some(&bad_dup))
            .meta
            .counting_mode,
        CountingMode::Truncated
    );

    // Custom WireProtocol (forcing serde DOM path) + custom TokenCounter + custom HarnessPack.
    let pack_json = r#"{
      "name": "custom-summary-pack",
      "rules": [{
        "kind": "xml_section_block",
        "name": "policy_sec",
        "scopes": ["user"],
        "tags": ["policy"],
        "category": "system",
        "badge": "policy",
        "default_title": "User Policy"
      }]
    }"#;
    let custom_eng = Engine::builder()
        .with_protocol(Arc::new(DomForceSentinelProtocol))
        .with_harness_pack_json(pack_json)
        .expect("pack parses")
        .tokenizer(Arc::new(FallbackTokenizer) as Arc<dyn TokenCounter>)
        .build()
        .expect("custom engine");
    let custom_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<policy>Strict rule</policy>\nHello custom."},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", make_png_b64(64, 64, 512))}}
                ]
            },
            {"role": "tool", "name": "bash", "content": "output line\n".repeat(6_000)}
        ]
    }))
    .expect("serialize custom");

    let full_custom = custom_eng.analyze_bytes(&meta, Some(custom_body.as_bytes()));
    let summary_custom = custom_eng.analyze_summary_bytes(&meta, Some(custom_body.as_bytes()));
    assert_eq!(summary_custom, normalize_full_to_summary(full_custom));
    assert!(
        summary_custom
            .items
            .iter()
            .any(|i| i.category == ContextCategory::System && i.title == "User Policy")
    );
    assert_summary_zero_retained_content(&summary_custom, "custom-registries");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn proptest_summary_only_matches_normalized_full_bit_for_bit(
        use_responses in any::<bool>(),
        turn_count in 1usize..=6,
        repeat_n in 1_050usize..=1_900,
        snippet in "[a-zA-Z0-9 _/:.,;\"\\\\\n\t\\u{4E2D}\\u{6587}\\u{1F680}]{16,48}",
        cache_ratio_pct in 0u64..=100,
        include_image in any::<bool>(),
    ) {
        let big_text = snippet.repeat(repeat_n);
        let png_uri = format!("data:image/png;base64,{}", make_png_b64(128, 128, 1024));
        let raw_json = if use_responses {
            let mut items = Vec::new();
            for idx in 0..turn_count {
                let cid = format!("fc_{idx}");
                items.push(json!({
                    "type": "function_call",
                    "call_id": cid,
                    "name": if idx % 2 == 0 { "bash" } else { "read_file" },
                    "arguments": if idx % 2 == 0 {
                        "{\"cmd\":\"echo hi\"}".to_string()
                    } else {
                        format!("{{\"path\":\"/repo/f_{idx}.rs\"}}")
                    }
                }));
                items.push(json!({
                    "type": "function_call_output",
                    "call_id": cid,
                    "output": format!("turn-{idx}:{big_text}")
                }));
            }
            if include_image {
                items.push(json!({"type": "input_image", "image_url": png_uri}));
            }
            serde_json::to_string(&json!({
                "model": "gpt-5",
                "instructions": "Fuzz check.",
                "input": items
            })).expect("serialize resp")
        } else {
            let mut msgs = Vec::new();
            for idx in 0..turn_count {
                let cid = format!("call_{idx}");
                msgs.push(json!({
                    "role": "assistant",
                    "content": format!("step-{idx}: {big_text}"),
                    "tool_calls": [{
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": if idx % 2 == 0 { "bash" } else { "read_file" },
                            "arguments": if idx % 2 == 0 {
                                "{\"command\":\"echo hi\"}".to_string()
                            } else {
                                format!("{{\"path\":\"/repo/f_{idx}.rs\"}}")
                            }
                        }
                    }]
                }));
                msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": if idx % 2 == 0 { "bash" } else { "read_file" },
                    "content": format!("out-{idx}:{big_text}")
                }));
            }
            if include_image {
                msgs.push(json!({
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": png_uri}}]
                }));
            }
            serde_json::to_string(&json!({
                "model": "gpt-4o",
                "messages": msgs
            })).expect("serialize chat")
        };

        let meta = AnalysisInput {
            request_id: "prop-summary".into(),
            model_name: if use_responses { "gpt-5" } else { "gpt-4o" }.into(),
            capability: Some(if use_responses { "responses" } else { "chat" }.into()),
            request_endpoint: Some(if use_responses { "/v1/responses" } else { "/v1/chat/completions" }.into()),
            prompt_tokens: Some(100_000),
            cache_read_tokens: Some((100_000 * cache_ratio_pct / 100) as i64),
            ..AnalysisInput::default()
        };

        let engine = Engine::builder().bpe_max_threads(4).build().expect("engine");
        let full = engine.analyze_bytes(&meta, Some(raw_json.as_bytes()));
        let summary = engine.analyze_summary_bytes(&meta, Some(raw_json.as_bytes()));
        prop_assert_eq!(&summary, &normalize_full_to_summary(full));
        assert_summary_zero_retained_content(&summary, "proptest");
    }
}
