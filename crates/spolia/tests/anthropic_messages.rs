//! End-to-end integration tests for built-in `AnthropicMessagesProtocol` (`anthropic_messages`).
//!
//! Verifies wire detection isolation, `tools -> system -> messages` KV-cache prefix order,
//! `cache_control` breakpoint attribution, Claude 4.5/4.7 vision pricing, causal tool linkage,
//! and `Full` vs `SummaryOnly` / `extract` vs `extract_owned` / `En` vs `ZhCn` parity.

#![forbid(unsafe_code)]

mod common;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use common::png_b64_dims;
use serde_json::json;
use spolia::protocols::AnthropicMessagesProtocol;
use spolia::{
    AnalysisDetail, AnalysisInput, CacheStatus, ContextCategory, DuplicateKind, Engine,
    ExtractContext, JsonObject, Locale, MediaBinaryRequest, MediaBinaryStatus, MediaType,
    WireProtocol,
};

#[test]
fn detection_matches_native_anthropic_and_preserves_openai_proxy_isolation() {
    let engine = Engine::new().expect("default engine");
    assert_eq!(
        engine.protocol_ids(),
        vec![
            "anthropic_messages",
            "gemini_generate_content",
            "openai_chat_completions",
            "openai_responses"
        ]
    );

    let minimal = r#"{"model":"claude-sonnet-4-5","max_tokens":1024,"messages":[{"role":"user","content":"Hello"}]}"#;
    for ep in [
        "/v1/messages",
        "https://api.anthropic.com/v1/messages/count_tokens",
    ] {
        let rep = engine.analyze_with_body(
            &AnalysisInput {
                request_id: "det-ep".into(),
                model_name: "claude-sonnet-4-5".into(),
                request_endpoint: Some(ep.into()),
                ..AnalysisInput::default()
            },
            Some(minimal),
        );
        assert_eq!(rep.meta.protocol.as_deref(), Some("anthropic_messages"));
    }

    let marker_payloads = [
        json!({"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":"hi"}]}),
        json!({"system":"You are helpful.","messages":[{"role":"user","content":"hi"}]}),
        json!({"tools":[{"name":"t","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"hi"}]}),
        json!({"tools":[{"type":"bash_20250124","name":"bash"}],"messages":[{"role":"user","content":"hi"}]}),
        json!({"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"hmm"}]}]}),
        json!({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}),
    ];
    for (idx, payload) in marker_payloads.iter().enumerate() {
        let rep = engine.analyze_with_body(
            &AnalysisInput {
                request_id: format!("det-m-{idx}"),
                model_name: "claude-sonnet-4-5".into(),
                ..AnalysisInput::default()
            },
            Some(&payload.to_string()),
        );
        assert_eq!(
            rep.meta.protocol.as_deref(),
            Some("anthropic_messages"),
            "case {idx} should detect anthropic_messages"
        );
    }

    let proxy_chat = json!({
        "model": "claude-opus-4-7",
        "messages": [
            {"role": "system", "content": "Proxy system"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}
        ]
    });
    let proxy_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "det-proxy".into(),
            model_name: "claude-opus-4-7".into(),
            ..AnalysisInput::default()
        },
        Some(&proxy_chat.to_string()),
    );
    assert_eq!(
        proxy_rep.meta.protocol.as_deref(),
        Some("openai_chat_completions")
    );
}

#[test]
fn kv_prefix_order_and_multi_breakpoint_cache_control_insights() {
    let engine = Engine::new().expect("engine");
    let body = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
        "tools": [
            {
                "name": "read_file",
                "description": "Read a workspace file from disk.",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                "cache_control": {"type": "ephemeral", "ttl": "1h"}
            }
        ],
        "system": [
            {
                "type": "text",
                "text": "Static core agent instructions for repository engineering.",
                "cache_control": {"type": "ephemeral", "ttl": "1h"}
            },
            {
                "type": "text",
                "text": "Dynamic MCP instructions for active workspace session.",
                "cache_control": {"type": "ephemeral", "ttl": "5m"}
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<system-reminder>Workspace CLAUDE.md snapshot.</system-reminder>",
                        "cache_control": {"type": "ephemeral"}
                    },
                    {
                        "type": "text",
                        "text": "Explain how cache breakpoints map to token offsets."
                    }
                ]
            }
        ]
    });

    let est = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "bp-est".into(),
            model_name: "claude-sonnet-4-5".into(),
            request_endpoint: Some("/v1/messages".into()),
            ..AnalysisInput::default()
        },
        Some(&body.to_string()),
    );
    let est_bps = &est
        .insights
        .as_ref()
        .expect("insights")
        .cache
        .explicit_breakpoints;
    assert_eq!(est_bps.len(), 4);
    assert_eq!(est_bps[0].order_index, 0);
    assert!(est_bps[0].item_id.starts_with("tool_"));
    assert!(est_bps[1].order_index > est_bps[0].order_index);
    assert!(est_bps[2].order_index > est_bps[1].order_index);
    assert!(est_bps[3].order_index > est_bps[2].order_index);
    let bp2_prefix = est_bps[1].prefix_tokens;
    let total_est = est.summary.prompt_tokens;

    let rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "bp-cal".into(),
            model_name: "claude-sonnet-4-5".into(),
            request_endpoint: Some("/v1/messages".into()),
            usage: Some(json!({
                "input_tokens": total_est - bp2_prefix,
                "cache_read_input_tokens": bp2_prefix,
                "cache_creation_input_tokens": 0,
                "output_tokens": 120
            })),
            ..AnalysisInput::default()
        },
        Some(&body.to_string()),
    );

    assert_eq!(
        rep.request_config
            .as_ref()
            .and_then(|c| c.prompt_cache_retention.as_deref()),
        Some("1h")
    );
    let cache = &rep.insights.as_ref().expect("insights").cache;
    assert_eq!(cache.explicit_breakpoints.len(), 4);
    assert_eq!(cache.explicit_breakpoints[0].breakpoint_index, 1);
    assert_eq!(cache.explicit_breakpoints[0].ttl.as_deref(), Some("1h"));
    assert_eq!(cache.explicit_breakpoints[0].status, CacheStatus::Hit);
    assert_eq!(cache.explicit_breakpoints[1].breakpoint_index, 2);
    assert_eq!(cache.explicit_breakpoints[1].prefix_tokens, bp2_prefix);
    assert_eq!(cache.explicit_breakpoints[1].status, CacheStatus::Hit);
    assert_eq!(cache.explicit_breakpoints[2].ttl.as_deref(), Some("5m"));
    assert_eq!(cache.explicit_breakpoints[2].status, CacheStatus::Miss);
    assert_eq!(cache.explicit_breakpoints[3].ttl, None);
    assert_eq!(cache.explicit_breakpoints[3].status, CacheStatus::Miss);
    assert_eq!(
        rep.insights
            .as_ref()
            .expect("insights")
            .conversation
            .turn_count,
        1
    );
}

#[test]
fn anthropic_request_config_and_output_schema_normalization() {
    let engine = Engine::new().expect("engine");
    let body = json!({
        "model": "claude-opus-4-7",
        "stream": true,
        "temperature": 1.0,
        "max_tokens": 16384,
        "thinking": {"type": "enabled", "budget_tokens": 10000},
        "output_config": {
            "effort": "high",
            "format": {
                "type": "json_schema",
                "name": "AuditVerdict",
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
            }
        },
        "tool_choice": {"type": "tool", "name": "bash", "disable_parallel_tool_use": true},
        "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
        "service_tier": "standard_only",
        "messages": [{"role": "user", "content": "Audit repo"}]
    });
    let rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "anth-cfg".into(),
            model_name: "claude-opus-4-7".into(),
            request_endpoint: Some("/v1/messages".into()),
            ..AnalysisInput::default()
        },
        Some(&body.to_string()),
    );
    let cfg = rep.request_config.expect("request_config");
    assert_eq!(cfg.model_in_body.as_deref(), Some("claude-opus-4-7"));
    assert_eq!(cfg.stream, Some(true));
    assert_eq!(cfg.max_output_tokens, Some(16384));
    assert_eq!(cfg.thinking_budget, Some(10000));
    assert_eq!(cfg.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(cfg.tool_choice.as_deref(), Some("tool:bash"));
    assert_eq!(cfg.parallel_tool_calls, Some(false));
    assert_eq!(
        cfg.response_format.as_deref(),
        Some("json_schema:AuditVerdict")
    );
    assert_eq!(cfg.truncation.as_deref(), Some("clear_tool_uses_20250919"));
    assert_eq!(cfg.service_tier.as_deref(), Some("standard_only"));
    assert!(
        rep.items
            .iter()
            .any(|i| i.category == ContextCategory::Tool && i.title == "AuditVerdict")
    );

    let disabled = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "thinking": {"type": "disabled", "budget_tokens": 8000},
        "messages": [{"role": "user", "content": "hi"}]
    });
    let dis_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "anth-dis".into(),
            model_name: "claude-sonnet-4-5".into(),
            request_endpoint: Some("/v1/messages".into()),
            ..AnalysisInput::default()
        },
        Some(&disabled.to_string()),
    );
    assert_eq!(dis_rep.request_config.expect("cfg").thinking_budget, None);
}

#[test]
fn claude_code_trace_tools_thinking_server_mcp_file_promotion_and_compaction() {
    let engine = Engine::new().expect("engine");
    let body = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 8192,
        "mcp_servers": [
            {
                "type": "url",
                "name": "jira",
                "url": "https://mcp.example.com/jira",
                "tool_configuration": {"allowed_tools": ["search_issues", "close_issue"]}
            }
        ],
        "tools": [
            {"name": "Read", "input_schema": {"type": "object"}},
            {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"},
            {"type": "bash_20250124", "name": "bash"},
            {"type": "web_search_20250305", "name": "web_search"},
            {"name": "unused_helper", "input_schema": {"type": "object"}}
        ],
        "system": "You are Claude Code.",
        "messages": [
            {"role": "user", "content": [{"type": "compaction", "content": "Earlier 10 turns compacted."}]},
            {"role": "user", "content": "Inspect lib.rs, search docs, and run tests."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "First inspect lib.rs and search web.", "signature": "c2lnbmF0dXJlX2Jsb2JfMTIzNDU2Nzg5MA=="},
                    {"type": "redacted_thinking", "data": "cmVkYWN0ZWRfZW5jcnlwdGVkX2Jsb2I="},
                    {"type": "text", "text": "Running checks now."},
                    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "rust edition 2024"}},
                    {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [{"type": "search_result", "title": "Rust 2024", "source": "https://doc.rust-lang.org", "content": [{"type": "text", "text": "Edition guide"}]}]},
                    {"type": "mcp_tool_use", "id": "mcptoolu_1", "server_name": "jira", "name": "search_issues", "input": {"jql": "project=SPOLIA"}},
                    {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "is_error": false, "content": [{"type": "text", "text": "SPOLIA-1: Anthropic support"}]},
                    {"type": "tool_use", "id": "toolu_read_1", "name": "Read", "input": {"file_path": "crates/spolia/src/lib.rs"}},
                    {"type": "tool_use", "id": "toolu_view_2", "name": "str_replace_based_edit_tool", "input": {"command": "view", "path": "crates/spolia/src/lib.rs"}},
                    {"type": "tool_use", "id": "toolu_bash_1", "name": "bash", "input": {"command": "cargo test"}},
                    {"type": "tool_use", "id": "toolu_bash_2", "name": "bash", "input": {"command": "cargo test --lib"}}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_read_1", "content": "pub mod protocols;\n"},
                    {"type": "tool_result", "tool_use_id": "toolu_view_2", "content": "pub mod protocols;\n"},
                    {"type": "tool_result", "tool_use_id": "toolu_bash_1", "is_error": true, "content": "build failed 1"},
                    {"type": "tool_result", "tool_use_id": "toolu_bash_2", "is_error": true, "content": "build failed 2"},
                    {"type": "text", "text": "<system-reminder>Background hook ok.</system-reminder>"}
                ]
            },
            {"role": "user", "content": "All set, summarize findings."}
        ]
    });

    let rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "cc-trace".into(),
            model_name: "claude-sonnet-4-5".into(),
            request_endpoint: Some("/v1/messages".into()),
            ..AnalysisInput::default()
        },
        Some(&body.to_string()),
    );
    let ins = rep.insights.as_ref().expect("insights");

    assert!(ins.tools.orphan_call_ids.is_empty());
    assert!(ins.tools.orphan_result_call_ids.is_empty());
    assert_eq!(ins.tools.call_count, 6);
    assert_eq!(ins.tools.result_count, 6);
    assert_eq!(ins.tools.error_result_count, 2);
    assert_eq!(ins.tools.error_streaks.len(), 1);
    assert_eq!(ins.tools.error_streaks[0].tool_name, "bash");
    assert_eq!(ins.tools.error_streaks[0].streak_len, 2);
    assert_eq!(ins.tools.mcp_servers.len(), 1);
    assert_eq!(ins.tools.mcp_servers[0].server, "jira");
    assert_eq!(ins.tools.mcp_servers[0].call_count, 1);
    assert!(ins.redundancy.duplicate_groups.iter().any(|g| {
        g.kind == DuplicateKind::RepeatedFileRead
            && g.label == "crates/spolia/src/lib.rs"
            && g.count == 2
    }));
    assert_eq!(ins.redundancy.stale_reasoning_count, 2);
    assert_eq!(ins.conversation.turn_count, 2);
    assert_eq!(ins.conversation.compaction_count, 1);
}

#[test]
fn multimodal_vision_documents_summary_only_owned_and_locale_parity() {
    let png_sys = png_b64_dims(64, 64, 1);
    let png_2000 = png_b64_dims(2000, 2000, 2);
    let png_doc_nested = png_b64_dims(128, 128, 3);
    let png_tool_res = png_b64_dims(256, 256, 4);
    let pdf_b64 = BASE64_STANDARD.encode(b"%PDF-1.7 minimal synthetic pdf fixture");
    let plain_doc_6k = "A".repeat(6000);
    let large_asst_text = "Detailed architectural review without angle brackets. ".repeat(140);

    let make_body = |model: &str| {
        json!({
            "model": model,
            "max_tokens": 4096,
            "system": [
                {"type": "text", "text": "System instructions. ".repeat(300), "cache_control": {"type": "ephemeral"}},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_sys}}
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_2000}},
                        {"type": "image", "source": {"type": "url", "url": "https://example.com/remote.png"}},
                        {"type": "image", "source": {"type": "file", "file_id": "file_img_01"}},
                        {"type": "document", "title": "Spec.pdf", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}},
                        {"type": "document", "title": "Plain.txt", "source": {"type": "text", "media_type": "text/plain", "data": plain_doc_6k}},
                        {"type": "document", "title": "Manual", "source": {"type": "content", "content": [
                            {"type": "text", "text": "Section 1"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_doc_nested}}
                        ]}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "B".repeat(5000)},
                        {"type": "text", "text": large_asst_text},
                        {"type": "tool_use", "id": "toolu_shot", "name": "screenshot", "input": {}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_shot",
                            "content": [
                                {"type": "text", "text": "Captured viewport"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_tool_res}}
                            ]
                        }
                    ]
                }
            ]
        })
    };

    let engine_en = Engine::new().expect("en");
    let engine_zh = Engine::with_locale(Locale::ZhCn).expect("zh");
    let body_45 = make_body("claude-sonnet-4-5").to_string();
    let body_47 = make_body("claude-opus-4-7").to_string();

    let rep_45 = engine_en.analyze_with_body(
        &AnalysisInput {
            request_id: "mm-45".into(),
            model_name: "claude-sonnet-4-5".into(),
            request_endpoint: Some("/v1/messages".into()),
            ..AnalysisInput::default()
        },
        Some(&body_45),
    );
    let rep_47 = engine_en.analyze_with_body(
        &AnalysisInput {
            request_id: "mm-47".into(),
            model_name: "claude-opus-4-7".into(),
            request_endpoint: Some("/v1/messages".into()),
            ..AnalysisInput::default()
        },
        Some(&body_47),
    );
    // Sum of 4.7 (28x28 patch) vs 4.5 (1568px/750) across all 4 inline PNGs (64, 2000, 128, 256):
    // (9 - 6) + (4761 - 3279) + (25 - 22) + (100 - 88) == 1500.
    assert_eq!(
        rep_47.summary.prompt_tokens - rep_45.summary.prompt_tokens,
        (9 - 6) + (4761 - 3279) + (25 - 22) + (100 - 88)
    );

    for (expected_slot, expected_type, expected_tag) in [
        (0i64, MediaType::Image, 1u8),
        (1, MediaType::Image, 2),
        (2, MediaType::Document, b'e'),
        (3, MediaType::Image, 3),
        (4, MediaType::Image, 4),
    ] {
        let out = engine_en.extract_media_binary(MediaBinaryRequest {
            request_body: Some(&body_47),
            slot: expected_slot,
            request_endpoint: Some("/v1/messages"),
        });
        assert_eq!(out.status, MediaBinaryStatus::Ok);
        let media = out.media.expect("media");
        assert_eq!(media.media_type, expected_type);
        assert_eq!(media.data.last().copied(), Some(expected_tag));
    }
    assert_eq!(
        engine_en
            .extract_media_binary(MediaBinaryRequest {
                request_body: Some(&body_47),
                slot: 5,
                request_endpoint: Some("/v1/messages"),
            })
            .status,
        MediaBinaryStatus::NotFound
    );

    let sum_47 = engine_en.analyze_summary_with_body(
        &AnalysisInput {
            request_id: "mm-47".into(),
            model_name: "claude-opus-4-7".into(),
            request_endpoint: Some("/v1/messages".into()),
            ..AnalysisInput::default()
        },
        Some(&body_47),
    );
    assert_eq!(sum_47.summary, rep_47.summary);
    assert_eq!(sum_47.categories, rep_47.categories);
    assert_eq!(sum_47.insights, rep_47.insights);
    for (f, s) in rep_47.items.iter().zip(sum_47.items.iter()) {
        assert!(s.content.is_empty());
        assert_eq!(f.tokens, s.tokens);
        assert_eq!(f.char_count, s.char_count);
        assert_eq!(f.content_hash, s.content_hash);
        assert_eq!(f.spans, s.spans);
    }

    let root_obj: JsonObject = serde_json::from_str(&body_47).expect("parse root");
    let vision = spolia::VisionRegistry::default_builtin();
    let tok = spolia::O200kTokenizer::global();
    let ctx = ExtractContext::new(
        "claude-opus-4-7",
        None,
        Locale::En,
        &tok,
        engine_en.harness_registry(),
        &vision,
    )
    .with_detail(AnalysisDetail::Full);
    let borrowed = AnthropicMessagesProtocol.extract(&root_obj, &ctx);
    let owned = AnthropicMessagesProtocol.extract_owned(root_obj, &ctx);
    assert_eq!(borrowed, owned);

    let zh_47 = engine_zh.analyze_with_body(
        &AnalysisInput {
            request_id: "mm-47".into(),
            model_name: "claude-opus-4-7".into(),
            request_endpoint: Some("/v1/messages".into()),
            ..AnalysisInput::default()
        },
        Some(&body_47),
    );
    assert_eq!(zh_47.summary.prompt_tokens, rep_47.summary.prompt_tokens);
    assert_eq!(
        zh_47.insights.expect("zh").cache.explicit_breakpoints,
        rep_47.insights.expect("en").cache.explicit_breakpoints
    );
}
