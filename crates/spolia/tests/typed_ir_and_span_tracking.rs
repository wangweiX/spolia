//! Integration tests for typed `ProtocolResolution`, `WireRole`, `ChunkBody`, and `span_id` tracking.
//!
//! Guards protocol rejection vs miss semantics, zero-allocation role parsing, ABA-free `span_id`
//! precomputation under identical-edge mutated messages, and four-protocol `SummaryOnly` parity.

#![forbid(unsafe_code)]

mod common;

use std::sync::Arc;

use common::{DomForceSentinelProtocol, normalize_full_to_summary, png_b64};
use serde_json::{Value, json};
use spolia::{
    AnalysisInput, AnthropicMessagesProtocol, ChunkCacheBreakpoint, ContextCategory, DetectContext,
    Engine, ExtractContext, ExtractedChunk, FallbackTokenizer, GeminiGenerateContentProtocol,
    HarnessRegistry, Locale, O200kTokenizer, OpenAiChatProtocol, OpenAiResponsesProtocol,
    OriginRole, ProtocolRegistry, ProtocolResolution, TokenCounter, VisionRegistry, WireProtocol,
    WireRole,
};

#[test]
fn protocol_resolution_distinguishes_rejected_non_dialog_from_unmatched() {
    let reg = ProtocolRegistry::default_builtin();

    let emb_val = json!({"model": "text-embedding-3-small", "input": "hello"});
    let emb_obj = emb_val.as_object().expect("embedding object");
    let emb_res = reg.resolve(&DetectContext {
        payload: emb_obj,
        request_endpoint: Some("/v1/embeddings"),
        capability: None,
    });
    assert!(
        matches!(emb_res, ProtocolResolution::RejectedNonDialog { .. }),
        "expected RejectedNonDialog, got {emb_res:?}"
    );
    assert!(emb_res.matched().is_none());

    let unknown_val = json!({"opaque_key": 123});
    let unknown_obj = unknown_val.as_object().expect("unknown object");
    let unknown_res = reg.resolve(&DetectContext {
        payload: unknown_obj,
        request_endpoint: Some("/v1/custom"),
        capability: None,
    });
    assert!(
        matches!(unknown_res, ProtocolResolution::Unmatched),
        "expected Unmatched, got {unknown_res:?}"
    );

    let chat_val = json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]});
    let chat_obj = chat_val.as_object().expect("chat object");
    let chat_res = reg.resolve(&DetectContext {
        payload: chat_obj,
        request_endpoint: Some("/v1/chat/completions"),
        capability: None,
    });
    assert_eq!(
        chat_res.matched().map(WireProtocol::id),
        Some("openai_chat_completions")
    );
}

#[test]
fn wire_role_parses_standard_variants_and_preserves_custom_labels() {
    assert_eq!(WireRole::parse("  SYSTEM "), WireRole::System);
    assert_eq!(WireRole::parse("Developer"), WireRole::Developer);
    assert_eq!(WireRole::parse("user"), WireRole::User);
    assert_eq!(WireRole::parse("ASSISTANT"), WireRole::Assistant);
    assert_eq!(WireRole::parse("model"), WireRole::Model);
    assert_eq!(WireRole::parse("Tool"), WireRole::Tool);
    assert_eq!(WireRole::parse("FUNCTION"), WireRole::Function);
    assert_eq!(WireRole::parse("   "), WireRole::Empty);

    let custom = WireRole::parse("  Critic_Agent ");
    assert_eq!(custom, WireRole::Custom("critic_agent".into()));
    assert_eq!(custom.as_str(), "critic_agent");
    assert_eq!(custom.fallback_label(), "critic_agent");
    assert_eq!(custom.origin_role(), None);
    assert_eq!(WireRole::Empty.fallback_label(), "unknown");
    assert_eq!(WireRole::Model.origin_role(), Some(OriginRole::Assistant));
    assert!(WireRole::Developer.is_openai_chat_exclusive());
    assert!(WireRole::Tool.is_openai_chat_exclusive());
    assert!(!WireRole::User.is_openai_chat_exclusive());
    assert!(!WireRole::Assistant.is_openai_chat_exclusive());
}

#[test]
fn span_id_tracking_prevents_identical_edge_aba_collision_on_mutated_messages() {
    // Engineer two >= 64 KiB messages whose post-extraction texts share the exact same byte length
    // and identical 96-byte head, midpoint, and tail slices while differing in interior token density.
    let edge = "E".repeat(128);
    let mid = "M".repeat(128);
    let quarter = 20_000usize;
    let body_dense = format!(
        "{edge}{}{mid}{}{edge}",
        "a ".repeat(quarter),
        "b ".repeat(quarter)
    );
    let body_sparse = format!(
        "{edge}{}{mid}{}{edge}",
        "aa".repeat(quarter),
        "bb".repeat(quarter)
    );
    assert_eq!(body_dense.len(), body_sparse.len());
    assert!(body_dense.len() > 64 * 1024);

    let sys_with_xml_tools = format!(
        "{body_dense}\n<tools>[{{\"type\":\"function\",\"function\":{{\"name\":\"ping\",\"parameters\":{{}}}}}}]</tools>"
    );
    let payload = serde_json::to_vec(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": sys_with_xml_tools},
            {"role": "user", "content": body_sparse}
        ]
    }))
    .expect("serialize payload");

    let input = AnalysisInput {
        request_id: "span-id-aba-guard".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    let fast_engine = Engine::builder()
        .bpe_max_threads(2)
        .build()
        .expect("fast engine");
    let dom_engine = Engine::builder()
        .bpe_max_threads(2)
        .fast_json_ingress(false)
        .with_protocol(Arc::new(DomForceSentinelProtocol))
        .build()
        .expect("dom engine");

    let full_fast = fast_engine.analyze_bytes(&input, Some(&payload));
    let full_dom = dom_engine.analyze_bytes(&input, Some(&payload));
    let summary_fast = fast_engine.analyze_summary_bytes(&input, Some(&payload));

    assert_eq!(full_fast, full_dom);
    assert_eq!(summary_fast, normalize_full_to_summary(full_fast.clone()));

    let sys_item = full_fast
        .items
        .iter()
        .find(|it| it.category == ContextCategory::System)
        .expect("system item");
    let user_item = full_fast
        .items
        .iter()
        .find(|it| it.category == ContextCategory::Message)
        .expect("user item");
    assert_ne!(sys_item.content_hash, user_item.content_hash);
    assert_ne!(sys_item.tokens, user_item.tokens);
}

#[test]
fn typed_chunk_body_elided_summary_matches_normalized_full_across_all_four_protocols() {
    let big_tool_log = "2026-12-20 INFO build step passed latency_ms=14 校验通过\n".repeat(1_600);
    let big_assistant =
        "Summary paragraph without angle brackets or markup tokens.\n".repeat(1_500);
    let compact_json_tool = serde_json::to_string(&json!({
        "status": "ok",
        "entries": vec!["item_value_1234567890"; 3_000]
    }))
    .expect("compact json");
    assert!(big_tool_log.len() > 64 * 1024);
    assert!(big_assistant.len() > 64 * 1024);
    assert!(compact_json_tool.len() > 64 * 1024 && compact_json_tool.len() < 256 * 1024);

    let cases: [(&str, &str, &str, Value); 4] = [
        (
            "chat-elide",
            "gpt-4o",
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "messages": [
                    {"role": "assistant", "content": big_assistant, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "query", "arguments": "{}"}}
                    ]},
                    {"role": "tool", "tool_call_id": "c1", "content": big_tool_log},
                    {"role": "tool", "tool_call_id": "c2", "content": compact_json_tool}
                ]
            }),
        ),
        (
            "responses-elide",
            "gpt-5",
            "/v1/responses",
            json!({
                "model": "gpt-5",
                "instructions": "Be concise.",
                "input": [
                    {"type": "function_call", "call_id": "fc1", "name": "bash", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "fc1", "output": big_tool_log},
                    {"type": "mcp_call", "id": "m1", "server_label": "srv", "name": "fetch", "arguments": "{}", "output": compact_json_tool}
                ]
            }),
        ),
        (
            "anthropic-elide",
            "claude-sonnet-4-5",
            "/v1/messages",
            json!({
                "model": "claude-sonnet-4-5",
                "max_tokens": 512,
                "messages": [
                    {"role": "assistant", "content": big_assistant},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "tu1", "content": big_tool_log},
                        {"type": "tool_result", "tool_use_id": "tu2", "content": compact_json_tool}
                    ]}
                ]
            }),
        ),
        (
            "gemini-elide",
            "gemini-2.5-pro",
            "/v1beta/models/gemini-2.5-pro:generateContent",
            json!({
                "contents": [
                    {"role": "model", "parts": [{"text": big_assistant}]},
                    {"role": "user", "parts": [{"functionResponse": {"name": "bash", "response": {"output": big_tool_log}}}]},
                    {"role": "user", "parts": [{"functionResponse": {"name": "query", "response": {"result": compact_json_tool}}}]}
                ]
            }),
        ),
    ];

    let engine = Engine::builder()
        .bpe_max_threads(4)
        .build()
        .expect("engine");
    for (req_id, model, endpoint, payload) in cases {
        let bytes = serde_json::to_vec(&payload).expect("serialize");
        let meta = AnalysisInput {
            request_id: req_id.into(),
            model_name: model.into(),
            request_endpoint: Some(endpoint.into()),
            ..AnalysisInput::default()
        };
        let full = engine.analyze_bytes(&meta, Some(&bytes));
        let summary = engine.analyze_summary_bytes(&meta, Some(&bytes));
        assert!(full.supported, "{req_id} supported");
        assert_eq!(
            summary,
            normalize_full_to_summary(full),
            "{req_id} SummaryOnly must match normalized Full bit-for-bit"
        );
    }
}

#[test]
fn extracted_chunk_compact_layout_and_stack_category_id_sequences() {
    #[cfg(target_pointer_width = "64")]
    assert!(
        std::mem::size_of::<ExtractedChunk>() <= 352,
        "ExtractedChunk regressed past 352B ceiling: {} B",
        std::mem::size_of::<ExtractedChunk>()
    );

    let mut chunk = ExtractedChunk::default();
    assert!(chunk.cold.is_none());
    assert!(chunk.flags.is_empty());
    assert!(chunk.cache_breakpoint().is_none());
    assert!(chunk.hash_override().is_none());

    chunk.set_cache_breakpoint(Some(ChunkCacheBreakpoint {
        kind: "ephemeral".into(),
        ttl: Some("5m".into()),
    }));
    assert!(chunk.cold.is_some());
    chunk.set_cache_breakpoint(None);
    assert!(chunk.cold.is_none());

    chunk.set_hash_override(Some("canonical_key".into()));
    assert!(chunk.cold.is_some());
    chunk.set_hash_override(None);
    assert!(chunk.cold.is_none());

    let payload = json!({
        "model": "gpt-4o",
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
        "messages": [
            {"role": "system", "content": "Be exact."},
            {"role": "user", "content": "Read both files."},
            {"role": "assistant", "content": "Reading now.", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"/repo/src/lib.rs\"}"}},
                {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"/repo/.claude/skills/rust/SKILL.md\"}"}},
                {"id": "c3", "type": "function", "function": {"name": "search", "arguments": "{\"q\":\"spolia\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "pub fn alpha() {}"},
            {"role": "tool", "tool_call_id": "c2", "content": "# Rust Skill"},
            {"role": "tool", "tool_call_id": "c3", "content": "match 1"}
        ]
    });
    let engine = Engine::new().expect("engine");
    let report = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "compact-cat-ids".into(),
            model_name: "gpt-4o".into(),
            request_endpoint: Some("/v1/chat/completions".into()),
            ..AnalysisInput::default()
        },
        Some(&payload.to_string()),
    );
    let ids: Vec<&str> = report.items.iter().map(|i| i.id.as_str()).collect();
    for expected in [
        "system_0",
        "tool_0",
        "file_0",
        "skill_0",
        "tool_call_0",
        "tool_result_0",
        "message_0",
        "message_1",
    ] {
        assert!(
            ids.contains(&expected),
            "expected sequential id {expected} in {ids:?}"
        );
    }
}

#[test]
fn o200k_packed_9_to_15b_tokens_cow_usage_and_four_protocol_owned_tool_args_parity() {
    let tok = O200kTokenizer::from_embedded().expect("embedded o200k");
    assert_eq!(tok.name(), "o200k_base");
    assert_eq!(O200kTokenizer::global().name(), "o200k_base");
    assert_eq!(FallbackTokenizer.name(), "fallback_heuristic");
    for long_word in [
        " implementation",
        " synchronization",
        " architecture",
        " representation",
    ] {
        assert_eq!(
            tok.count_tokens(long_word),
            1,
            "expected 1 BPE token for {long_word:?}"
        );
    }

    let engine = Engine::new().expect("engine");
    let body = r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hello world"}]}"#;
    let obj_usage = json!({"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160});
    let nested_usage = json!({"usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 40, "totalTokenCount": 160}});
    let str_usage = Value::String(obj_usage.to_string());
    let run_usage = |usage: Value| {
        engine.analyze_with_body(
            &AnalysisInput {
                request_id: "usage-cow".into(),
                model_name: "gpt-4o".into(),
                usage: Some(usage),
                ..AnalysisInput::default()
            },
            Some(body),
        )
    };
    let rep_obj = run_usage(obj_usage);
    let rep_nested = run_usage(nested_usage);
    let rep_str = run_usage(str_usage);
    assert_eq!(rep_obj.summary, rep_str.summary);
    assert_eq!(rep_obj.summary, rep_nested.summary);

    let harness = HarnessRegistry::default_builtin(Locale::En);
    let vision = VisionRegistry::default_builtin();
    let ctx = ExtractContext::new("gpt-4o", None, Locale::En, &tok, &harness, &vision);
    let nested_args = json!({"filters": [{"k": "a", "v": [1, 2, 3]}], "deep": {"flag": true}});

    let chat_obj = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "query", "arguments": nested_args}}
            ]}
        ]
    });
    let resp_obj = json!({
        "model": "gpt-5",
        "input": [
            {"type": "function_call", "call_id": "fc1", "name": "query", "arguments": nested_args},
            {"type": "apply_patch_call", "call_id": "ap1", "operation": nested_args}
        ]
    });
    let anth_obj = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 256,
        "messages": [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu1", "name": "query", "input": nested_args}
            ]}
        ]
    });
    let gem_obj = json!({
        "contents": [
            {"role": "model", "parts": [
                {"functionCall": {"id": "g1", "name": "query", "args": nested_args}}
            ]}
        ]
    });

    for (proto, payload) in [
        (&OpenAiChatProtocol as &dyn WireProtocol, chat_obj),
        (&OpenAiResponsesProtocol as &dyn WireProtocol, resp_obj),
        (&AnthropicMessagesProtocol as &dyn WireProtocol, anth_obj),
        (&GeminiGenerateContentProtocol as &dyn WireProtocol, gem_obj),
    ] {
        let root = payload.as_object().expect("root obj").clone();
        assert_eq!(
            proto.extract(&root, &ctx),
            proto.extract_owned(root, &ctx),
            "borrowed vs owned mismatch for {}",
            proto.id()
        );
    }
}

#[test]
fn locale_zh_cn_preserves_literal_placeholder_prose_hashes_and_normalizes_real_media_only() {
    let en_engine = Engine::builder()
        .locale(Locale::En)
        .build()
        .expect("en engine");
    let zh_engine = Engine::builder()
        .locale(Locale::ZhCn)
        .build()
        .expect("zh engine");

    // 1. Plain-text Chinese prose containing literal placeholder tokens must NOT be rewritten.
    let literal_zh = "[图片 #1] [音频 #1] [视频 #2 (4 帧)] [文件附件 #1: a.pdf] [语音回复: id1] [生成图片结果: 12 chars]";
    let rewritten_en = "[Image #1] [Audio #1] [Video #2 (4 frames)] [File Attachment #1: a.pdf] [Audio Reply: id1] [Generated Image Result: 12 chars]";
    let make_plain = |text: &str| {
        json!({"model": "gpt-4o", "messages": [{"role": "user", "content": text}]}).to_string()
    };
    let meta_chat = AnalysisInput {
        request_id: "literal-placeholder".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    let zh_lit = zh_engine.analyze_with_body(&meta_chat, Some(&make_plain(literal_zh)));
    let en_lit = en_engine.analyze_with_body(&meta_chat, Some(&make_plain(literal_zh)));
    let en_rewritten = en_engine.analyze_with_body(&meta_chat, Some(&make_plain(rewritten_en)));
    assert_eq!(zh_lit.items[0].content_hash, en_lit.items[0].content_hash);
    assert_ne!(
        zh_lit.items[0].content_hash,
        en_rewritten.items[0].content_hash
    );

    // 2. Mixed literal prose + harness XML + real PNG attachment + assistant audio ID fallback.
    let png_uri = format!("data:image/png;base64,{}", png_b64(7));
    let mixed_chat = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "请对比原文 [图片 #99]\n<system-reminder>stay focused</system-reminder>"},
                {"type": "image_url", "image_url": {"url": png_uri}}
            ]},
            {"role": "assistant", "content": "", "audio": {"id": "aud_1"}}
        ]
    })
    .to_string();
    let en_mixed = en_engine.analyze_with_body(&meta_chat, Some(&mixed_chat));
    let zh_mixed = zh_engine.analyze_with_body(&meta_chat, Some(&mixed_chat));
    fn report_hashes(rep: &spolia::AnalysisReport) -> Vec<&str> {
        rep.items.iter().map(|i| i.content_hash.as_str()).collect()
    }
    assert_eq!(report_hashes(&en_mixed), report_hashes(&zh_mixed));
    assert_eq!(
        en_mixed.insights.as_ref().map(|i| &i.redundancy),
        zh_mixed.insights.as_ref().map(|i| &i.redundancy)
    );

    // 3. Responses image_generation_call fallback + explicit HostedToolKind rejecting unknown item.
    let resp_body = json!({
        "model": "gpt-5",
        "input": [
            {"type": "image_generation_call", "id": "ig1", "result": "not-valid-base64-payload"},
            {"type": "future_hosted_call", "id": "fh1", "name": "future_tool"}
        ]
    })
    .to_string();
    let meta_resp = AnalysisInput {
        request_id: "responses-hosted-kind".into(),
        model_name: "gpt-5".into(),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    };
    let en_resp = en_engine.analyze_with_body(&meta_resp, Some(&resp_body));
    let zh_resp = zh_engine.analyze_with_body(&meta_resp, Some(&resp_body));
    assert_eq!(report_hashes(&en_resp), report_hashes(&zh_resp));
    assert!(
        en_resp.items.iter().any(|it| {
            it.category == ContextCategory::Message
                && it.badge.as_deref() == Some("future_hosted_call")
        }),
        "unknown Responses item must emit misc Message event instead of mcp_call"
    );
    assert!(
        en_resp
            .items
            .iter()
            .all(|it| it.category != ContextCategory::ToolCall),
        "unknown Responses item must not fall through to mcp_call ToolCall"
    );
}
