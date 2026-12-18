//! Deep-nesting JSON resilience and bounded DOM node budget integration tests.
//!
//! Enforces stack-safe degradation on deeply nested JSON payloads, bounded DOM node budgets,
//! unknown root-key skipping, and iterative `functions` tool namespace unwrapping.

#![forbid(unsafe_code)]

mod common;

use std::collections::BTreeSet;

use common::{dom_forced_engine_no_fast_ingress, dom_forced_engine_with_max_nodes};
use serde_json::json;
use spolia::protocols::OpenAiChatProtocol;
use spolia::registry::{HarnessRegistry, VisionRegistry};
use spolia::{
    AnalysisInput, ContextCategory, CountingMode, Engine, ExtractContext, FallbackTokenizer,
    Locale, MAX_DOM_NODES, MediaBinaryRequest, MediaBinaryStatus, WireProtocol,
};

#[test]
fn deeply_nested_5000_json_and_500_functions_namespace() {
    let engine = Engine::with_locale(Locale::En).expect("engine builds");
    let deep_array = "[".repeat(5000);
    let deep_obj = r#"{"a":"#.repeat(5000);

    let report = engine.analyze(&AnalysisInput {
        request_id: "deep-json".to_string(),
        model_name: "gpt-4o".to_string(),
        capability: Some("chat".to_string()),
        request_body: Some(deep_array.clone()),
        ..AnalysisInput::default()
    });
    assert!(report.supported);
    assert_eq!(report.meta.counting_mode, CountingMode::Truncated);
    assert_eq!(
        engine
            .extract_media_binary(MediaBinaryRequest {
                request_body: Some(&deep_array),
                slot: 0,
                request_endpoint: None,
            })
            .status,
        MediaBinaryStatus::Truncated
    );

    let inner_body = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": format!("Sys <tools>{deep_array}</tools>")},
            {"role": "assistant", "content": format!("<tool_call>{deep_obj}</tool_call>")},
            {"role": "user", "content": format!("<tool_response>{deep_array}</tool_response>")},
        ]
    });
    let inner_report = engine.analyze(&AnalysisInput {
        request_id: "deep-inner".to_string(),
        model_name: "gpt-4o".to_string(),
        capability: Some("chat".to_string()),
        request_body: Some(serde_json::to_string(&inner_body).expect("serialize")),
        ..AnalysisInput::default()
    });
    assert!(inner_report.supported);
    assert_eq!(
        inner_report.items.iter().map(|i| i.tokens).sum::<u64>(),
        inner_report.summary.prompt_tokens
    );

    // 500-deep nested `functions` namespace: iterative unwrapper handles depth-8 cap in-memory without stack overflow.
    let mut nested = json!({
        "type": "namespace",
        "name": "functions",
        "tools": [{"type": "function", "function": {"name": "deep_leaf", "parameters": {}}}]
    });
    for _ in 0..500 {
        nested = json!({"type": "namespace", "name": "functions", "tools": [nested]});
    }
    let shallow = json!({
        "type": "namespace",
        "name": "functions",
        "tools": [{"type": "function", "function": {"name": "reachable_tool", "parameters": {}}}]
    });
    let ns_body = json!({
        "model": "gpt-4o",
        "tools": [shallow, nested],
        "messages": [{"role": "user", "content": "hi"}]
    });
    let ns_obj = ns_body.as_object().expect("root is json object");
    let harness_registry = HarnessRegistry::default_builtin(Locale::En);
    let vision_registry = VisionRegistry::default_builtin();
    let tokenizer = FallbackTokenizer;
    let extracted = OpenAiChatProtocol.extract(
        ns_obj,
        &ExtractContext::new(
            "gpt-4o",
            None,
            Locale::En,
            &tokenizer,
            &harness_registry,
            &vision_registry,
        ),
    );
    let tool_titles: BTreeSet<&str> = extracted
        .chunks
        .iter()
        .filter(|c| c.category == ContextCategory::Tool)
        .map(|c| c.title.as_str())
        .collect();
    assert!(tool_titles.contains("reachable_tool"));
    assert!(tool_titles.contains("functions"));

    // Wire-serialized 500-deep JSON exceeds serde_json recursion guard and degrades cleanly to Truncated.
    let wire_report = engine.analyze(&AnalysisInput {
        request_id: "deep-ns-wire".to_string(),
        model_name: "gpt-4o".to_string(),
        capability: Some("chat".to_string()),
        request_body: Some(serde_json::to_string(&ns_body).expect("serialize")),
        ..AnalysisInput::default()
    });
    assert!(wire_report.supported);
    assert_eq!(wire_report.meta.counting_mode, CountingMode::Truncated);
}

#[test]
fn dom_node_budget_unknown_root_skip_and_embedded_tool_json_bounds() {
    let fast_capped = Engine::builder().max_dom_nodes(256).build().expect("fast");
    let slow_capped = dom_forced_engine_with_max_nodes(256).expect("slow");
    assert_eq!(fast_capped.max_dom_nodes(), 256);

    let bomb_arr = format!("[{}]", vec!["[]"; 300].join(","));
    let bomb_body =
        format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"ok\"}}],\"extra\":{bomb_arr}}}");
    let meta = AnalysisInput {
        request_id: "dom-node-cap".into(),
        model_name: "gpt-4o".into(),
        ..AnalysisInput::default()
    };
    assert_eq!(
        fast_capped
            .analyze_bytes(&meta, Some(bomb_body.as_bytes()))
            .meta
            .counting_mode,
        CountingMode::Oversized
    );
    assert_eq!(
        slow_capped
            .analyze_bytes(&meta, Some(bomb_body.as_bytes()))
            .meta
            .counting_mode,
        CountingMode::Oversized
    );

    let media_req = MediaBinaryRequest {
        request_body: Some(&bomb_body),
        slot: 0,
        request_endpoint: None,
    };
    assert_eq!(
        slow_capped.extract_media_binary(media_req).status,
        MediaBinaryStatus::Oversized
    );
    assert_eq!(
        fast_capped.extract_media_binary(media_req).status,
        MediaBinaryStatus::NotFound
    );

    let fast_full = Engine::new().expect("fast full");
    let slow_full = dom_forced_engine_with_max_nodes(MAX_DOM_NODES).expect("slow full");
    let with_unknown = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello unknown root"}],
        "vendor_telemetry": {"trace_ids": ["a", "b", "c"], "nested": {"ok": true, "score": 1.25, "empty": null}}
    })
    .to_string();
    assert_eq!(
        fast_full.analyze_with_body(&meta, Some(&with_unknown)),
        slow_full.analyze_with_body(&meta, Some(&with_unknown))
    );

    let malformed_unknown =
        r#"{"messages":[{"role":"user","content":"hi"}],"vendor_extra":[1,2,]}"#;
    assert_eq!(
        fast_full
            .analyze_with_body(&meta, Some(malformed_unknown))
            .meta
            .counting_mode,
        CountingMode::Truncated
    );
    assert_eq!(
        slow_full
            .analyze_with_body(&meta, Some(malformed_unknown))
            .meta
            .counting_mode,
        CountingMode::Truncated
    );

    let huge_args = format!("[{}0]", "0,".repeat(70_000));
    let tool_bomb = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_huge", "type": "function", "function": {"name": "bulk_op", "arguments": huge_args}}
            ]}
        ]
    })
    .to_string();
    let r_embedded = fast_full.analyze_with_body(&meta, Some(&tool_bomb));
    assert!(r_embedded.supported);
    assert_eq!(r_embedded.meta.counting_mode, CountingMode::Estimated);
    let item_sum: u64 = r_embedded.items.iter().map(|it| it.tokens).sum();
    assert_eq!(r_embedded.summary.prompt_tokens, item_sum);
}

#[test]
fn all_six_fast_json_error_classes_match_dom_degradation_modes() {
    let fast = Engine::new().expect("fast");
    let slow = dom_forced_engine_no_fast_ingress().expect("slow");
    let fast_capped = Engine::builder().max_dom_nodes(64).build().expect("fast");
    let slow_capped = dom_forced_engine_with_max_nodes(64).expect("slow");
    let meta = AnalysisInput {
        request_id: "ingress-errors".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };

    let deep_depth = format!("{}{}", "[".repeat(400), "]".repeat(400));
    let malformed_cases: [(&str, &[u8]); 5] = [
        ("syntax", br#"{"messages":[{"role":"user""#),
        (
            "invalid_utf8",
            b"{\"messages\":[{\"content\":\"\xFF\xFE\"}]}",
        ),
        (
            "control_char",
            b"{\"messages\":[{\"role\":\"user\",\"content\":\"a\x01b\"}]}",
        ),
        (
            "invalid_escape",
            br#"{"messages":[{"role":"user","content":"\x41"}]}"#,
        ),
        ("depth_exceeded", deep_depth.as_bytes()),
    ];
    for (label, raw) in malformed_cases {
        assert_eq!(
            fast.analyze_bytes(&meta, Some(raw)).meta.counting_mode,
            CountingMode::Truncated,
            "fast analyze failed for {label}"
        );
        assert_eq!(
            slow.analyze_bytes(&meta, Some(raw)).meta.counting_mode,
            CountingMode::Truncated,
            "slow analyze failed for {label}"
        );
        assert_eq!(
            fast.extract_media_binary_bytes(Some(raw), 0, Some("/v1/chat/completions"))
                .status,
            MediaBinaryStatus::Truncated,
            "fast media failed for {label}"
        );
        assert_eq!(
            slow.extract_media_binary_bytes(Some(raw), 0, Some("/v1/chat/completions"))
                .status,
            MediaBinaryStatus::Truncated,
            "slow media failed for {label}"
        );
    }

    let node_bomb = format!(r#"{{"messages":[{}]}}"#, vec!["0"; 100].join(","));
    assert_eq!(
        fast_capped
            .analyze_bytes(&meta, Some(node_bomb.as_bytes()))
            .meta
            .counting_mode,
        CountingMode::Oversized
    );
    assert_eq!(
        slow_capped
            .analyze_bytes(&meta, Some(node_bomb.as_bytes()))
            .meta
            .counting_mode,
        CountingMode::Oversized
    );
    assert_eq!(
        slow_capped
            .extract_media_binary_bytes(Some(node_bomb.as_bytes()), 0, Some("/v1/chat/completions"))
            .status,
        MediaBinaryStatus::Oversized
    );
}
