//! End-to-end integration tests for built-in `GeminiGenerateContentProtocol` (`gemini_generate_content`).
//!
//! Verifies wire detection isolation, `RequestConfig`/`usageMetadata` normalization, `systemInstruction`
//! harness splitting, `functionDeclarations`/`functionCall`/`functionResponse` ID-less FIFO causal
//! linkage, `executableCode`/`codeExecutionResult`, `cachedContent` held-history caching, multimodal
//! `inlineData`/`fileData` slot bijection, and `Full`/`SummaryOnly`/`Owned`/`Locale` parity.

#![forbid(unsafe_code)]

mod common;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use common::png_b64_dims;
use serde_json::json;
use spolia::protocols::GeminiGenerateContentProtocol;
use spolia::{
    AnalysisDetail, AnalysisInput, CacheStatus, ContextCategory, CountingMode, DuplicateKind,
    Engine, ExtractContext, JsonObject, Locale, MediaBinaryRequest, MediaBinaryStatus, MediaType,
    WireProtocol,
};

#[test]
fn detection_matches_native_gemini_rejects_embed_and_isolates_openai_proxy() {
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

    let minimal = json!({"contents": [{"role": "user", "parts": [{"text": "Hello Gemini"}]}]});
    for ep in [
        "/v1beta/models/gemini-2.5-pro:generateContent",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
        "/v1/projects/p/locations/us-central1/publishers/google/models/gemini-2.5-pro:countTokens",
    ] {
        let rep = engine.analyze_with_body(
            &AnalysisInput {
                request_id: "gem-ep".into(),
                model_name: "gemini-2.5-pro".into(),
                request_endpoint: Some(ep.into()),
                ..AnalysisInput::default()
            },
            Some(&minimal.to_string()),
        );
        assert!(rep.supported);
        assert_eq!(
            rep.meta.protocol.as_deref(),
            Some("gemini_generate_content")
        );
    }

    // Endpoint-less native payloads detect via Gemini markers.
    let marker_cases = [
        minimal.clone(),
        json!({"systemInstruction": {"parts": [{"text": "Sys"}]}, "contents": [{"parts": [{"text": "Hi"}]}]}),
        json!({"system_instruction": "Sys", "contents": ["Hi"]}),
        json!({"tools": [{"functionDeclarations": [{"name": "ping"}]}], "contents": []}),
        json!({"tools": [{"googleSearch": {}}], "contents": []}),
        json!({"cachedContent": "cachedContents/abc123"}),
    ];
    for (idx, payload) in marker_cases.iter().enumerate() {
        let rep = engine.analyze_with_body(
            &AnalysisInput {
                request_id: format!("gem-m-{idx}"),
                model_name: "gemini-2.5-pro".into(),
                ..AnalysisInput::default()
            },
            Some(&payload.to_string()),
        );
        assert!(rep.supported, "case {idx} must be supported");
        assert_eq!(
            rep.meta.protocol.as_deref(),
            Some("gemini_generate_content"),
            "case {idx} must detect gemini_generate_content"
        );
    }

    // Gemini embedding endpoints must reject as unsupported non-dialog.
    for ep in [
        "/v1beta/models/text-embedding-004:embedContent",
        "/v1beta/models/text-embedding-004:batchEmbedContents",
    ] {
        let rep = engine.analyze_with_body(
            &AnalysisInput {
                request_id: "gem-embed".into(),
                model_name: "text-embedding-004".into(),
                request_endpoint: Some(ep.into()),
                ..AnalysisInput::default()
            },
            Some(&minimal.to_string()),
        );
        assert!(!rep.supported);
        assert_eq!(rep.meta.counting_mode, CountingMode::Unsupported);
    }

    // OpenAI-compatible proxy payload for gemini-2.5-pro MUST stay openai_chat_completions.
    let proxy = json!({
        "model": "gemini-2.5-pro",
        "messages": [
            {"role": "system", "content": "Proxy sys"},
            {"role": "user", "content": "Hello via OpenAI proxy"}
        ]
    });
    let proxy_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-proxy".into(),
            model_name: "gemini-2.5-pro".into(),
            ..AnalysisInput::default()
        },
        Some(&proxy.to_string()),
    );
    assert_eq!(
        proxy_rep.meta.protocol.as_deref(),
        Some("openai_chat_completions")
    );
}

#[test]
fn gemini_request_config_output_schema_and_usage_metadata_normalization() {
    let engine = Engine::new().expect("engine");
    let body = json!({
        "model": "models/gemini-2.5-pro",
        "cachedContent": "cachedContents/repo-ctx-01",
        "generationConfig": {
            "temperature": 0.3,
            "topP": 0.9,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
            "responseSchema": {
                "title": "CodeReviewVerdict",
                "type": "OBJECT",
                "properties": {"approved": {"type": "BOOLEAN"}}
            },
            "thinkingConfig": {
                "thinkingBudget": 4096,
                "thinkingLevel": "HIGH"
            }
        },
        "toolConfig": {
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": ["read_file"]
            }
        },
        "contents": [
            {"role": "user", "parts": [{"text": "Review the staged diff."}]}
        ]
    });

    // Crucial mathematical edge case: cachedContentTokenCount == thoughtsTokenCount (300)
    // while promptTokenCount (1000) is INCLUSIVE of cachedContentTokenCount, and
    // totalTokenCount = promptTokenCount (1000) + candidatesTokenCount (200) + thoughtsTokenCount (300) = 1500.
    let rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-cfg-usage".into(),
            model_name: "gemini-2.5-pro".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
            usage: Some(json!({
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "cachedContentTokenCount": 300,
                    "candidatesTokenCount": 200,
                    "thoughtsTokenCount": 300,
                    "totalTokenCount": 1500
                }
            })),
            ..AnalysisInput::default()
        },
        Some(&body.to_string()),
    );

    assert!(rep.supported);
    assert_eq!(rep.meta.counting_mode, CountingMode::Calibrated);
    assert_eq!(rep.summary.prompt_tokens, 1000);
    assert_eq!(rep.summary.cache_read_tokens, 300);
    assert_eq!(rep.summary.new_input_tokens, 700);
    assert_eq!(rep.summary.completion_tokens, Some(500));
    assert_eq!(rep.summary.reasoning_tokens, Some(300));

    let cfg = rep.request_config.as_ref().expect("request_config");
    assert_eq!(cfg.model_in_body.as_deref(), Some("models/gemini-2.5-pro"));
    assert_eq!(cfg.temperature, Some(0.3));
    assert_eq!(cfg.top_p, Some(0.9));
    assert_eq!(cfg.max_output_tokens, Some(8192));
    assert_eq!(cfg.thinking_budget, Some(4096));
    assert_eq!(cfg.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(cfg.tool_choice.as_deref(), Some("function:read_file"));
    assert_eq!(
        cfg.response_format.as_deref(),
        Some("json_schema:CodeReviewVerdict")
    );
    assert_eq!(
        cfg.prompt_cache_key.as_deref(),
        Some("cachedContents/repo-ctx-01")
    );

    assert!(
        rep.items
            .iter()
            .any(|i| i.category == ContextCategory::Tool && i.title == "CodeReviewVerdict")
    );
    // Explicit cachedContent triggered synthetic held_history chunk absorbing server-cached prefix!
    let held = rep
        .items
        .iter()
        .find(|i| i.badge.as_deref() == Some("held"))
        .expect("held history chunk from cachedContent");
    assert!(
        held.subtitle
            .as_deref()
            .is_some_and(|s| s.contains("cachedContents/repo-ctx-01"))
    );
    assert!(held.cached_tokens > 0);
    assert_eq!(
        rep.items.iter().map(|i| i.tokens).sum::<u64>(),
        rep.summary.prompt_tokens
    );

    // Check snake_case usage_metadata + responseMimeType fallback (without schema) + allowed_tools mode.
    let snake_body = json!({
        "generation_config": {
            "response_mime_type": "application/json",
            "thinking_config": {"thinking_budget": -1, "thinking_level": "MEDIUM"}
        },
        "tool_config": {
            "function_calling_config": {
                "mode": "ANY",
                "allowed_function_names": ["a", "b"]
            }
        },
        "contents": [{"role": "user", "parts": [{"text": "Ping"}]}]
    });
    let snake_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-snake".into(),
            model_name: "gemini-2.5-flash".into(),
            usage: Some(json!({
                "prompt_token_count": 400,
                "cached_content_token_count": 100,
                "candidates_token_count": 50,
                "thoughts_token_count": 80,
                "total_token_count": 530
            })),
            ..AnalysisInput::default()
        },
        Some(&snake_body.to_string()),
    );
    let scfg = snake_rep.request_config.expect("snake cfg");
    assert_eq!(scfg.thinking_budget, None);
    assert_eq!(scfg.reasoning_effort.as_deref(), Some("medium"));
    assert_eq!(scfg.tool_choice.as_deref(), Some("allowed_tools"));
    assert_eq!(scfg.response_format.as_deref(), Some("json_object"));
    assert_eq!(snake_rep.summary.prompt_tokens, 400);
    assert_eq!(snake_rep.summary.cache_read_tokens, 100);
    assert_eq!(snake_rep.summary.completion_tokens, Some(130));
    assert_eq!(snake_rep.summary.reasoning_tokens, Some(80));
}

#[test]
fn gemini_agent_trace_idless_parallel_tools_code_exec_thinking_and_errors() {
    let engine = Engine::new().expect("engine");
    let body = json!({
        "systemInstruction": {
            "role": "system",
            "parts": [{
                "text": "You are Gemini CLI.\n<system-reminder>Workspace GEMINI.md loaded.</system-reminder>"
            }]
        },
        "tools": [
            {
                "functionDeclarations": [
                    {"name": "read_file", "description": "Read a workspace file", "parameters": {"type": "OBJECT"}},
                    {"name": "bash", "description": "Run shell command", "parameters": {"type": "OBJECT"}},
                    {"name": "mcp__jira__search_issues", "description": "Query Jira"},
                    {"name": "unused_tool", "description": "Never called"}
                ],
                "googleSearch": {}
            },
            {"codeExecution": {}}
        ],
        "contents": [
            {"role": "user", "parts": [{"text": "Read lib.rs twice, run tests, and compute pi."}]} ,
            {
                "role": "model",
                "parts": [
                    {"thought": true, "text": "Let me inspect crates/spolia/src/lib.rs first.", "thoughtSignature": "c2lnX3BhcnRfMQ=="},
                    {"thought": true, "thoughtSignature": "cmVkYWN0ZWRfc2lnbmF0dXJlX2Jsb2JfMTIzNA=="},
                    {"executableCode": {"language": "PYTHON", "code": "import math\nprint(round(math.pi, 4))"}},
                    {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "3.1416\n"}},
                    {"functionCall": {"name": "read_file", "args": {"file_path": "crates/spolia/src/lib.rs"}}, "thoughtSignature": "c2lnX2Zj"},
                    {"functionCall": {"name": "read_file", "args": {"file_path": "crates/spolia/src/lib.rs"}}},
                    {"functionCall": {"name": "mcp__jira__search_issues", "args": {"jql": "project=SPOLIA"}}},
                    {"functionCall": {"name": "bash", "args": {"command": "cargo test"}}},
                    {"functionCall": {"name": "bash", "args": {"command": "cargo test --lib"}}}
                ]
            },
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "read_file", "response": {"output": "pub mod protocols;\n"}}},
                    {"functionResponse": {"name": "read_file", "response": {"output": "pub mod protocols;\n"}}},
                    {"functionResponse": {"name": "mcp__jira__search_issues", "response": {"result": "SPOLIA-3: Gemini native"}}},
                    {"functionResponse": {"name": "bash", "response": {"error": "compile failed 1"}}},
                    {"functionResponse": {"name": "bash", "response": {"exit_code": 1, "stderr": "compile failed 2"}}}
                ]
            },
            {"role": "user", "parts": [{"text": "Now summarize what happened."}]}
        ]
    });

    let rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-agent".into(),
            model_name: "gemini-2.5-pro".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
            ..AnalysisInput::default()
        },
        Some(&body.to_string()),
    );
    assert!(rep.supported);
    let ins = rep.insights.as_ref().expect("insights");

    assert!(ins.tools.orphan_call_ids.is_empty());
    assert!(ins.tools.orphan_result_call_ids.is_empty());
    assert_eq!(ins.tools.call_count, 6);
    assert_eq!(ins.tools.result_count, 6);
    assert!(ins.tools.used_tools.contains(&"code_execution".to_string()));
    assert!(ins.tools.used_tools.contains(&"read_file".to_string()));
    assert!(ins.tools.unused_tools.contains(&"unused_tool".to_string()));
    assert!(
        ins.tools
            .unused_tools
            .contains(&"google_search".to_string())
    );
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
    // Pure functionResponse user carrier must NOT inflate turn_count beyond the 2 real user turns.
    assert_eq!(ins.conversation.turn_count, 2);
}

#[test]
fn multimodal_inline_file_data_budget_anchoring_summary_only_owned_and_locale_parity() {
    let png_small = png_b64_dims(300, 300, 1); // GeminiVisionPolicy: 258 tokens
    let png_large = png_b64_dims(1500, 1000, 2); // GeminiVisionPolicy: 1032 tokens
    let png_fr = png_b64_dims(200, 200, 3); // GeminiVisionPolicy: 258 tokens
    let wav_b64 = BASE64_STANDARD.encode(vec![0x52u8; 2560]);
    let pdf_b64 = BASE64_STANDARD.encode(b"%PDF-1.7 gemini inline pdf fixture");
    let big_result_text = "A".repeat(70_000); // > 64 KiB Base64-like text inside functionResponse.response.result!

    let body = json!({
        "model": "models/gemini-2.5-pro",
        "systemInstruction": {
            "parts": [
                {"text": "Visual inspection rules."},
                {"inlineData": {"mimeType": "image/png", "data": png_small}}
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "Analyze all attachments."},
                    {"inlineData": {"mimeType": "image/png", "data": png_large}, "mediaResolution": "MEDIA_RESOLUTION_HIGH"},
                    {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
                    {"inlineData": {"mimeType": "application/pdf", "data": pdf_b64}},
                    {"fileData": {"mimeType": "video/mp4", "fileUri": "gs://bucket/clip.mp4"}},
                    {"fileData": {"mimeType": "image/png", "fileUri": "https://example.com/remote.png"}}
                ]
            },
            {
                "role": "model",
                "parts": [
                    {"functionCall": {"id": "fc-1", "name": "capture_viewport", "args": {}}}
                ]
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "fc-1",
                            "name": "capture_viewport",
                            "response": {"result": big_result_text},
                            "parts": [
                                {"inlineData": {"mimeType": "image/png", "data": png_fr}}
                            ]
                        }
                    }
                ]
            }
        ]
    });
    let body_str = body.to_string();

    let engine_en = Engine::new().expect("en");
    let engine_zh = Engine::with_locale(Locale::ZhCn).expect("zh");

    let est = engine_en.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-mm-est".into(),
            model_name: "gemini-2.5-pro".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
            ..AnalysisInput::default()
        },
        Some(&body_str),
    );
    assert!(est.supported);
    // Verify 5 inline binary slots: 0=png_small, 1=png_large, 2=wav_b64, 3=pdf_b64, 4=png_fr (fileData has slot=None).
    for (slot, expected_type, expected_last) in [
        (0i64, MediaType::Image, 1u8),
        (1, MediaType::Image, 2),
        (2, MediaType::Audio, 0x52),
        (3, MediaType::Document, b'e'),
        (4, MediaType::Image, 3),
    ] {
        let out = engine_en.extract_media_binary(MediaBinaryRequest {
            request_body: Some(&body_str),
            slot,
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent"),
        });
        assert_eq!(out.status, MediaBinaryStatus::Ok, "slot {slot}");
        let m = out.media.expect("media");
        assert_eq!(m.media_type, expected_type);
        assert_eq!(m.data.last().copied(), Some(expected_last));
    }
    assert_eq!(
        engine_en
            .extract_media_binary(MediaBinaryRequest {
                request_body: Some(&body_str),
                slot: 5,
                request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent"),
            })
            .status,
        MediaBinaryStatus::NotFound
    );

    // Ensure 70 KiB Base64-alphabet text in functionResponse.response.result was NOT elided as raw media!
    let fr_item = est
        .items
        .iter()
        .find(|i| i.category == ContextCategory::ToolResult)
        .expect("tool result item");
    assert!(fr_item.char_count >= 70_000);
    assert!(!fr_item.content.starts_with('\0'));

    // Calibrated with Gemini promptTokensDetails array anchoring IMAGE/AUDIO/VIDEO budgets.
    let cal = engine_en.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-mm-cal".into(),
            model_name: "gemini-2.5-pro".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
            usage: Some(json!({
                "promptTokenCount": 5000,
                "cachedContentTokenCount": 1200,
                "candidatesTokenCount": 100,
                "totalTokenCount": 5100,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 2500},
                    {"modality": "IMAGE", "tokenCount": 1548},
                    {"modality": "AUDIO", "tokenCount": 400},
                    {"modality": "VIDEO", "tokenCount": 552}
                ]
            })),
            ..AnalysisInput::default()
        },
        Some(&body_str),
    );
    assert_eq!(cal.summary.prompt_tokens, 5000);
    assert_eq!(cal.summary.cache_read_tokens, 1200);
    assert_eq!(cal.items.iter().map(|i| i.tokens).sum::<u64>(), 5000);
    assert_eq!(cal.items.iter().map(|i| i.cached_tokens).sum::<u64>(), 1200);
    assert!(cal.items.iter().any(|i| i.cache_status == CacheStatus::Hit));

    // Full vs SummaryOnly parity (even with 70 KiB deferred span!).
    let sum = engine_en.analyze_summary_with_body(
        &AnalysisInput {
            request_id: "gem-mm-cal".into(),
            model_name: "gemini-2.5-pro".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
            usage: Some(json!({
                "promptTokenCount": 5000,
                "cachedContentTokenCount": 1200,
                "candidatesTokenCount": 100,
                "totalTokenCount": 5100,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 2500},
                    {"modality": "IMAGE", "tokenCount": 1548},
                    {"modality": "AUDIO", "tokenCount": 400},
                    {"modality": "VIDEO", "tokenCount": 552}
                ]
            })),
            ..AnalysisInput::default()
        },
        Some(&body_str),
    );
    assert_eq!(sum.summary, cal.summary);
    assert_eq!(sum.categories, cal.categories);
    assert_eq!(sum.insights, cal.insights);
    for (f, s) in cal.items.iter().zip(sum.items.iter()) {
        assert!(s.content.is_empty());
        assert_eq!(f.tokens, s.tokens);
        assert_eq!(f.char_count, s.char_count);
        assert_eq!(f.content_hash, s.content_hash);
        assert_eq!(f.spans, s.spans);
    }

    // Borrowed extract vs zero-copy extract_owned exact equality.
    let root_obj: JsonObject = serde_json::from_str(&body_str).expect("parse root");
    let vision = spolia::VisionRegistry::default_builtin();
    let tok = spolia::O200kTokenizer::global();
    let ctx = ExtractContext::new(
        "gemini-2.5-pro",
        None,
        Locale::En,
        &tok,
        engine_en.harness_registry(),
        &vision,
    )
    .with_detail(AnalysisDetail::Full);
    let borrowed = GeminiGenerateContentProtocol.extract(&root_obj, &ctx);
    let owned = GeminiGenerateContentProtocol.extract_owned(root_obj, &ctx);
    assert_eq!(borrowed, owned);

    // En vs ZhCn calibrated token conservation & locale-neutral content_hash parity.
    let zh_cal = engine_zh.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-mm-cal".into(),
            model_name: "gemini-2.5-pro".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
            usage: Some(json!({
                "promptTokenCount": 5000,
                "cachedContentTokenCount": 1200,
                "candidatesTokenCount": 100,
                "totalTokenCount": 5100,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 2500},
                    {"modality": "IMAGE", "tokenCount": 1548},
                    {"modality": "AUDIO", "tokenCount": 400},
                    {"modality": "VIDEO", "tokenCount": 552}
                ]
            })),
            ..AnalysisInput::default()
        },
        Some(&body_str),
    );
    assert_eq!(zh_cal.summary.prompt_tokens, cal.summary.prompt_tokens);
    assert_eq!(
        zh_cal.summary.cache_read_tokens,
        cal.summary.cache_read_tokens
    );
    assert_eq!(zh_cal.items.len(), cal.items.len());
    for (en_item, zh_item) in cal.items.iter().zip(zh_cal.items.iter()) {
        assert_eq!(en_item.content_hash, zh_item.content_hash);
    }
}
