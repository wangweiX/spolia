//! Property-based mathematical invariant tests for `spolia` Agent Profiler (`schema_version = 1`).
//!
//! Verifies all five conservation, span, `Full`/`SummaryOnly`, `Locale::En`/`ZhCn`, and
//! anti-false-positive invariants across randomized multi-turn agent payloads.

#![forbid(unsafe_code)]

mod common;

use common::{dom_forced_engine_no_fast_ingress, normalize_full_to_summary, png_b64_dims};
use proptest::prelude::*;
use serde_json::{Value, json};
use spolia::{AnalysisInput, AnalysisReport, Engine, Locale, SCHEMA_VERSION};

fn assert_all_conservation_invariants(report: &AnalysisReport) {
    assert_eq!(SCHEMA_VERSION, 1);
    assert_eq!(report.schema_version, SCHEMA_VERSION);
    assert!(report.supported);
    let prompt = report.summary.prompt_tokens;
    let cache_read = report.summary.cache_read_tokens;

    // Invariant 1: sum(items[].tokens) == sum(categories[].tokens) == summary.prompt_tokens
    let item_tok_sum: u64 = report.items.iter().map(|i| i.tokens).sum();
    let cat_tok_sum: u64 = report.categories.iter().map(|c| c.tokens).sum();
    assert_eq!(item_tok_sum, prompt);
    assert_eq!(cat_tok_sum, prompt);

    // Invariant 2: sum(items[].cached_tokens) == min(summary.cache_read_tokens, summary.prompt_tokens)
    let item_cached_sum: u64 = report.items.iter().map(|i| i.cached_tokens).sum();
    assert_eq!(item_cached_sum, cache_read.min(prompt));

    // Invariant 3: per-item text + media == tokens, non-empty spans, span sums match item totals
    for item in &report.items {
        assert_eq!(item.text_tokens + item.media_tokens, item.tokens);
        assert!(!item.spans.is_empty());
        assert_eq!(
            item.spans.iter().map(|s| s.tokens).sum::<u64>(),
            item.tokens
        );
        assert_eq!(
            item.spans.iter().map(|s| s.cached_tokens).sum::<u64>(),
            item.cached_tokens
        );
        assert_eq!(item.content_hash.len(), 16);
    }

    if let Some(ref insights) = report.insights {
        assert!(insights.redundancy.total_wasted_tokens <= prompt);
    }
}

fn build_synthetic_agent_payload(
    sys_body: &str,
    user_turn1: &str,
    tool_out1: &str,
    user_turn2: &str,
    include_image: bool,
    repeat_read: bool,
) -> String {
    let mut messages: Vec<Value> = vec![
        json!({"role": "system", "content": sys_body}),
        json!({
            "role": "user",
            "content": if include_image {
                json!([
                    {"type": "text", "text": user_turn1},
                    {"type": "image_url", "image_url": {"url": "https://example.com/chart.png", "detail": "high"}}
                ])
            } else {
                json!(user_turn1)
            }
        }),
        json!({
            "role": "assistant",
            "reasoning_content": "Thinking about tool selection.",
            "content": null,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/app.rs\"}"}},
                {"id": "call_2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo check\"}"}}
            ]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": tool_out1}),
        json!({"role": "tool", "tool_call_id": "call_2", "content": "Error: build failed\nExit code: 1"}),
        json!({"role": "user", "content": user_turn2}),
    ];
    if repeat_read {
        messages.push(json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {"id": "call_3", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"./src/app.rs\"}"}}
            ]
        }));
        messages.push(json!({"role": "tool", "tool_call_id": "call_3", "content": tool_out1}));
    }
    json!({
        "model": "gpt-4o",
        "stream": true,
        "temperature": 0.1,
        "tools": [
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "mcp__docs__lookup", "parameters": {"type": "object"}}}
        ],
        "messages": messages
    })
    .to_string()
}

fn inject_adversarial_markup(base: &str, mode: u8) -> String {
    match mode % 6 {
        0 => format!(
            "{base}\n<system-reminder>Verify \"strict\" \\\\path\\\\lib.rs 你好 🚀</system-reminder>"
        ),
        1 => format!(
            "{base}\n```xml\n<system-reminder>fenced \"ignored\"</system-reminder>\n```\n<available_skills>\n- audit: Read \"docs\" 🎯\n</available_skills>"
        ),
        2 => format!(
            "{base}\n<file path=\"src/lib.rs\">fn demo() -> &'static str {{ \"你好 \\\"世界\\\"\" }}</file>"
        ),
        3 => format!("{base}\n<unclosed attr=\"x\">\n</stray>\n````md\n\"quote\" \\t café —\n````"),
        4 => format!(
            "<think>推理 \"step\" 1 🚀</think>\n{base}\n<tool_call>{{\"name\":\"read_file\",\"arguments\":{{\"path\":\"src/app.rs\"}}}}</tool_call>"
        ),
        _ => format!(
            "{base}\n<tool_response>{{\"output\":\"ok \\\"quoted\\\" 你好\"}}</tool_response>"
        ),
    }
}

fn assert_en_zh_neutrality(en_full: &AnalysisReport, zh_full: &AnalysisReport) {
    let en_hashes: Vec<&str> = en_full
        .items
        .iter()
        .map(|i| i.content_hash.as_str())
        .collect();
    let zh_hashes: Vec<&str> = zh_full
        .items
        .iter()
        .map(|i| i.content_hash.as_str())
        .collect();
    assert_eq!(en_hashes, zh_hashes);
    assert_eq!(
        en_full.meta.detected_harnesses,
        zh_full.meta.detected_harnesses
    );

    assert!(en_full.insights.is_some() && zh_full.insights.is_some());
    let (Some(en_ins), Some(zh_ins)) = (&en_full.insights, &zh_full.insights) else {
        return;
    };
    assert_eq!(en_ins.tools, zh_ins.tools);
    assert_eq!(
        en_ins.redundancy.total_wasted_tokens,
        zh_ins.redundancy.total_wasted_tokens
    );
    assert_eq!(
        en_ins.redundancy.duplicate_groups,
        zh_ins.redundancy.duplicate_groups
    );
    assert_eq!(
        en_ins.redundancy.stale_reasoning_count,
        zh_ins.redundancy.stale_reasoning_count
    );
    assert_eq!(
        en_ins.redundancy.stale_reasoning_tokens,
        zh_ins.redundancy.stale_reasoning_tokens
    );
    let en_low: Vec<(&str, u64, usize, f64)> = en_ins
        .redundancy
        .low_efficiency_items
        .iter()
        .map(|x| {
            (
                x.item_id.as_str(),
                x.text_tokens,
                x.char_count,
                x.chars_per_token,
            )
        })
        .collect();
    let zh_low: Vec<(&str, u64, usize, f64)> = zh_ins
        .redundancy
        .low_efficiency_items
        .iter()
        .map(|x| {
            (
                x.item_id.as_str(),
                x.text_tokens,
                x.char_count,
                x.chars_per_token,
            )
        })
        .collect();
    assert_eq!(en_low, zh_low);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_conservation_summary_only_and_locale_invariants(
        sys_raw in "[A-Za-z0-9_<>\"'`\\\\/ .,\\n\\t你好世界🚀é—]{8,96}",
        user_turn1_raw in "[A-Za-z0-9_<>\"'`\\\\/ .,你好🚀]{4,64}",
        tool_out1_raw in "[A-Za-z0-9_(){}<>\"';\\\\\\n 你好]{16,120}",
        user_turn2_raw in "[A-Za-z0-9_<>\"' .,你好🎯]{4,64}",
        sys_mode in 0u8..6,
        turn1_mode in 0u8..6,
        tool_mode in 0u8..6,
        prompt_bucket in 0u8..4,
        prompt_small in 1u64..30u64,
        prompt_large in 30u64..4500u64,
        cache_read_tokens in 0u64..4500u64,
        include_image in any::<bool>(),
        repeat_read in any::<bool>(),
    ) {
        let sys_body = inject_adversarial_markup(&sys_raw, sys_mode);
        let user_turn1 = inject_adversarial_markup(&user_turn1_raw, turn1_mode);
        let tool_out1 = inject_adversarial_markup(&tool_out1_raw, tool_mode);
        let prompt_tokens = match prompt_bucket {
            0 => None,
            1 => Some(0),
            2 => Some(prompt_small),
            _ => Some(prompt_large),
        };
        let body = build_synthetic_agent_payload(
            &sys_body,
            &user_turn1,
            &tool_out1,
            &user_turn2_raw,
            include_image,
            repeat_read,
        );
        let input = AnalysisInput {
            request_id: "prop-agent".into(),
            model_name: "gpt-4o".into(),
            prompt_tokens: prompt_tokens.map(|v| v as i64),
            cache_read_tokens: Some(cache_read_tokens as i64),
            ..AnalysisInput::default()
        };

        let en_engine = Engine::with_locale(Locale::En).expect("en engine");
        let zh_engine = Engine::with_locale(Locale::ZhCn).expect("zh engine");

        let en_full = en_engine.analyze_bytes(&input, Some(body.as_bytes()));
        let en_summary = en_engine.analyze_summary_bytes(&input, Some(body.as_bytes()));
        let zh_full = zh_engine.analyze_bytes(&input, Some(body.as_bytes()));

        // Invariants 1, 2, 3 across all modes and locales.
        assert_all_conservation_invariants(&en_full);
        assert_all_conservation_invariants(&en_summary);
        assert_all_conservation_invariants(&zh_full);

        // Invariant 4a: Full vs SummaryOnly exact bit-for-bit equality (including insights) & 0 cap.
        prop_assert!(en_summary.items.iter().all(|i| i.content.is_empty() && i.content.capacity() == 0));
        prop_assert_eq!(normalize_full_to_summary(en_full.clone()), en_summary);

        // Invariant 4b: Locale::En vs Locale::ZhCn neutrality for hashes, harnesses, tools, redundancy.
        assert_en_zh_neutrality(&en_full, &zh_full);
    }

    #[test]
    fn prop_cjk_never_triggers_low_efficiency_and_held_history_keeps_calibration_factor_clean(
        repeats in 20usize..45usize,
        held_extra in 500u64..8000u64,
    ) {
        let engine = Engine::new().expect("engine");
        let cjk = "架构演进与上下文缓存稳定性分析测试片段。".repeat(repeats);
        let body = json!({
            "model": "gpt-4o",
            "previous_response_id": "resp_prop_held",
            "instructions": "Keep concise.",
            "input": [{"type": "message", "role": "user", "content": cjk}]
        })
        .to_string();

        let est = engine.analyze_with_body(
            &AnalysisInput {
                request_id: "prop-cjk-est".into(),
                model_name: "gpt-4o".into(),
                request_endpoint: Some("/v1/responses".into()),
                ..AnalysisInput::default()
            },
            Some(&body),
        );
        let cal = engine.analyze_with_body(
            &AnalysisInput {
                request_id: "prop-cjk-cal".into(),
                model_name: "gpt-4o".into(),
                request_endpoint: Some("/v1/responses".into()),
                prompt_tokens: Some((est.summary.prompt_tokens + held_extra) as i64),
                ..AnalysisInput::default()
            },
            Some(&body),
        );
        assert_all_conservation_invariants(&cal);
        prop_assert!(
            cal.insights
                .as_ref()
                .expect("insights")
                .redundancy
                .low_efficiency_items
                .is_empty()
        );
        prop_assert_eq!(cal.meta.calibration_factor, Some(1.0));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    #[test]
    fn prop_large_64k_anthropic_and_gemini_conservation_and_ingress_parity(
        seed_chunk in "[A-Za-z0-9_<>\"'\\\\/\\n\\t 你好🚀]{24,64}",
        markup_mode in 0u8..6,
        use_gemini in any::<bool>(),
        downscale_mode in 0u8..3,
        prompt_small in 1u64..40u64,
        prompt_large in 18_000u64..45_000u64,
        cache_read in 0u64..25_000u64,
        png_tag in any::<u8>(),
    ) {
        let unit = format!("{}\n", inject_adversarial_markup(&seed_chunk, markup_mode));
        let reps = (68 * 1024 / unit.len().max(1)).max(1) + 1;
        let large_text = unit.repeat(reps);
        prop_assert!(large_text.len() >= 65_536);

        let png = png_b64_dims(64, 64, png_tag);
        let (endpoint, model, body) = if use_gemini {
            let payload = json!({
                "systemInstruction": {"parts": [{"text": inject_adversarial_markup("Gemini system.", markup_mode)}]},
                "tools": [{"functionDeclarations": [{"name": "read_file", "parameters": {"type": "OBJECT"}}]}],
                "contents": [
                    {"role": "user", "parts": [
                        {"text": "Inspect file and diagram."},
                        {"inlineData": {"mimeType": "image/png", "data": png}}
                    ]},
                    {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "src/main.rs"}}}]},
                    {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"content": large_text}}}]},
                    {"role": "user", "parts": [{"text": large_text}]}
                ]
            });
            ("/v1beta/models/gemini-2.5-pro:generateContent", "gemini-2.5-pro", payload.to_string())
        } else {
            let payload = json!({
                "model": "claude-sonnet-4-5",
                "max_tokens": 1024,
                "system": [{"type": "text", "text": inject_adversarial_markup("Claude system.", markup_mode), "cache_control": {"type": "ephemeral"}}],
                "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
                "messages": [
                    {"role": "user", "content": [
                        {"type": "text", "text": "Inspect file and screenshot."},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}
                    ]},
                    {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "toolu_64k", "name": "read_file", "input": {"path": "src/main.rs"}}
                    ]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_64k", "content": large_text}
                    ]}
                ]
            });
            ("/v1/messages", "claude-sonnet-4-5", payload.to_string())
        };

        let prompt_tokens = match downscale_mode {
            0 => None,
            1 => Some(prompt_small as i64),
            _ => Some(prompt_large as i64),
        };
        let input = AnalysisInput {
            request_id: "prop-64k".into(),
            model_name: model.into(),
            request_endpoint: Some(endpoint.into()),
            prompt_tokens,
            cache_read_tokens: Some(cache_read as i64),
            ..AnalysisInput::default()
        };

        let en_engine = Engine::with_locale(Locale::En).expect("en engine");
        let zh_engine = Engine::with_locale(Locale::ZhCn).expect("zh engine");
        let dom_engine = dom_forced_engine_no_fast_ingress().expect("dom engine");

        let en_full = en_engine.analyze_bytes(&input, Some(body.as_bytes()));
        let en_summary = en_engine.analyze_summary_bytes(&input, Some(body.as_bytes()));
        let dom_full = dom_engine.analyze_bytes(&input, Some(body.as_bytes()));
        let zh_full = zh_engine.analyze_bytes(&input, Some(body.as_bytes()));

        assert_all_conservation_invariants(&en_full);
        assert_all_conservation_invariants(&en_summary);
        assert_all_conservation_invariants(&zh_full);
        prop_assert_eq!(&en_full, &dom_full);
        prop_assert!(en_summary.items.iter().all(|i| i.content.is_empty() && i.content.capacity() == 0));
        prop_assert_eq!(normalize_full_to_summary(en_full.clone()), en_summary);
        assert_en_zh_neutrality(&en_full, &zh_full);
    }
}
