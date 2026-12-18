//! Semantic regression tests covering zero-copy Engine APIs, early-stop media slots,
//! RFC 8259 control escaping, Python edge-case parity, DeepSeek/GLM dialects, and CJK char windows.

#![forbid(unsafe_code)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use common::{normalize_full_to_summary, png_b64_padded, wav_b64_tag};
use serde_json::{Value, json};
use spolia::{
    AnalysisInput, ContextCategory, CountingMode, DetectContext, DuplicateKind, Engine,
    ExtractContext, ExtractedProtocolPayload, JsonObject, Locale, MediaBinaryRequest,
    MediaBinaryStatus, MediaType, OriginRole, ProtocolDetection, SpoliaError, ValidatedMediaSource,
    WireProtocol, sanitize_media_source,
};

#[test]
fn engine_borrowed_body_and_bytes_entrypoints_match_and_degrade_cleanly() {
    let engine = Engine::builder()
        .locale(Locale::En)
        .max_body_bytes(256)
        .build()
        .expect("engine builds");

    let body =
        r#"{"model":"gpt-4o","messages":[{"role":"user","content":"Hello zero-copy world"}]}"#;
    let meta = AnalysisInput {
        request_id: "req-borrow".into(),
        model_name: "gpt-4o".into(),
        request_body: Some(r#"{"messages":[{"role":"user","content":"ignored"}]}"#.into()),
        ..AnalysisInput::default()
    };

    let via_str = engine.analyze_with_body(&meta, Some(body));
    let via_bytes = engine.analyze_bytes(&meta, Some(body.as_bytes()));
    assert!(via_str.supported);
    assert_eq!(via_str, via_bytes);
    assert!(
        via_str
            .items
            .iter()
            .any(|i| i.content.contains("zero-copy"))
    );

    let invalid_utf8 = engine.analyze_bytes(&meta, Some(&[0xFF, 0xFE, 0xFD]));
    assert!(invalid_utf8.supported);
    assert_eq!(invalid_utf8.meta.counting_mode, CountingMode::Truncated);

    let big_bytes = vec![b'a'; 512];
    let oversized = engine.analyze_bytes(&meta, Some(&big_bytes));
    assert!(oversized.supported);
    assert_eq!(oversized.meta.counting_mode, CountingMode::Oversized);

    let blank_bytes = engine.analyze_bytes(&meta, Some(b"   \n\t  "));
    assert_eq!(blank_bytes.meta.counting_mode, CountingMode::PayloadMissing);
    let missing_bytes = engine.analyze_bytes(&meta, None);
    assert_eq!(
        missing_bytes.meta.counting_mode,
        CountingMode::PayloadMissing
    );

    let unsupported_meta = AnalysisInput {
        capability: Some("embeddings".into()),
        ..meta
    };
    let unsupported = engine.analyze_bytes(&unsupported_meta, Some(&[0xFF, 0xFE]));
    assert!(!unsupported.supported);
    assert_eq!(unsupported.meta.counting_mode, CountingMode::Unsupported);
}

struct CountingSlotProtocol {
    visited: Arc<AtomicUsize>,
}

impl WireProtocol for CountingSlotProtocol {
    fn id(&self) -> &'static str {
        "counting_slot_proto"
    }

    fn priority(&self) -> i32 {
        300
    }

    fn supports_capability(&self, normalized_capability: &str) -> bool {
        normalized_capability == "counting"
    }

    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection {
        if ctx.payload.contains_key("counting_images") {
            ProtocolDetection::Matched
        } else {
            ProtocolDetection::NoMatch
        }
    }

    fn extract(&self, _root: &JsonObject, _ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        ExtractedProtocolPayload::default()
    }

    fn visit_inline_media<'a>(
        &self,
        root: &'a JsonObject,
        _include_preview: bool,
        visitor: &mut dyn FnMut(ValidatedMediaSource<'a>) -> std::ops::ControlFlow<()>,
    ) -> std::ops::ControlFlow<()> {
        let Some(arr) = root.get("counting_images").and_then(Value::as_array) else {
            return std::ops::ControlFlow::Continue(());
        };
        for item in arr {
            let Some(u) = item.as_str() else { continue };
            self.visited.fetch_add(1, Ordering::Relaxed);
            let src = sanitize_media_source(u, MediaType::Image, None);
            if src.is_inline_binary() {
                visitor(src)?;
            }
        }
        std::ops::ControlFlow::Continue(())
    }
}

#[test]
fn wire_protocol_early_stop_media_slot_and_trimmed_assistant_role_bijection() {
    let visited = Arc::new(AtomicUsize::new(0));
    let engine = Engine::builder()
        .with_protocol(Arc::new(CountingSlotProtocol {
            visited: Arc::clone(&visited),
        }))
        .build()
        .expect("engine builds");

    let png0 = format!("data:image/png;base64,{}", png_b64_padded(32, 32, 0, 0));
    let png1 = format!("data:image/png;base64,{}", png_b64_padded(64, 64, 0, 0));
    let png2 = format!("data:image/png;base64,{}", png_b64_padded(96, 96, 0, 0));
    let custom_body = serde_json::to_string(&json!({
        "counting_images": [png0, png1, png2]
    }))
    .expect("serialize");

    let out0 = engine.extract_media_binary(MediaBinaryRequest {
        request_body: Some(&custom_body),
        slot: 0,
        request_endpoint: None,
    });
    assert_eq!(out0.status, MediaBinaryStatus::Ok);
    assert_eq!(visited.load(Ordering::Relaxed), 1);

    // Whitespace-padded assistant role with inline audio.data must keep strict 1:1 slot bijection.
    let wav_b64 = wav_b64_tag(42);
    let chat_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {
                "role": " assistant ",
                "content": "Spoken answer.",
                "audio": {"data": wav_b64, "format": "wav", "transcript": "Spoken answer."}
            },
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": png1}}]
            }
        ]
    }))
    .expect("serialize");

    let report = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "req-trim-role".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&chat_body),
    );
    let mut slots: Vec<(usize, MediaType)> = report
        .items
        .iter()
        .flat_map(|i| i.media.iter())
        .filter_map(|m| m.slot.map(|s| (s, m.media_type)))
        .collect();
    slots.sort_by_key(|&(s, _)| s);
    assert_eq!(slots, vec![(0, MediaType::Audio), (1, MediaType::Image)]);

    let bin0 = engine.extract_media_binary(MediaBinaryRequest {
        request_body: Some(&chat_body),
        slot: 0,
        request_endpoint: Some("/v1/chat/completions"),
    });
    assert_eq!(bin0.status, MediaBinaryStatus::Ok);
    assert_eq!(
        bin0.media.as_ref().map(|m| m.media_type),
        Some(MediaType::Audio)
    );

    let bin1 = engine.extract_media_binary(MediaBinaryRequest {
        request_body: Some(&chat_body),
        slot: 1,
        request_endpoint: Some("/v1/chat/completions"),
    });
    assert_eq!(bin1.status, MediaBinaryStatus::Ok);
    assert_eq!(
        bin1.media.as_ref().map(|m| m.media_type),
        Some(MediaType::Image)
    );
}

#[test]
fn falsy_tool_function_name_falls_back_to_top_level_name() {
    let engine = Engine::with_locale(Locale::En).expect("engine builds");
    let body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "tools": [{"type": "function", "function": {"name": {}}, "name": "real_tool"}],
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("serialize");
    let report = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "req-falsy".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    assert!(
        report
            .items
            .iter()
            .any(|i| i.category == ContextCategory::Tool && i.title == "real_tool")
    );
}

#[test]
fn responses_apply_patch_empty_args_and_blank_held_history_guard() {
    let engine = Engine::with_locale(Locale::En).expect("engine builds");
    let body = serde_json::to_string(&json!({
        "model": "gpt-5",
        "input": [{"type": "apply_patch_call", "call_id": "ap_1"}]
    }))
    .expect("serialize");
    let report = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "req-ap".into(),
            model_name: "gpt-5".into(),
            request_endpoint: Some("/v1/responses".into()),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    let call_item = report
        .items
        .iter()
        .find(|i| i.category == ContextCategory::ToolCall)
        .expect("apply_patch_call emitted");
    // "apply_patch" (2) + "{}" (1) + 3 + MESSAGE_OVERHEAD_TOKENS (4) = 10 raw tokens.
    assert_eq!(call_item.tokens, 10);

    let blank_held = serde_json::to_string(&json!({
        "model": "gpt-5",
        "previous_response_id": "   ",
        "input": [{"type": "message", "role": "user", "content": "hello"}]
    }))
    .expect("serialize");
    let rep_held = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "req-blank-held".into(),
            model_name: "gpt-5".into(),
            request_endpoint: Some("/v1/responses".into()),
            prompt_tokens: Some(500),
            ..AnalysisInput::default()
        },
        Some(&blank_held),
    );
    assert_eq!(rep_held.summary.prompt_tokens, 500);
    assert!(
        rep_held
            .items
            .iter()
            .all(|i| i.badge.as_deref() != Some(spolia::badge::HELD))
    );
}

struct DomFallbackSentinel;

impl WireProtocol for DomFallbackSentinel {
    fn id(&self) -> &'static str {
        "dom_fallback_sentinel"
    }
    fn priority(&self) -> i32 {
        -1000
    }
    fn supports_capability(&self, _: &str) -> bool {
        false
    }
    fn detect(&self, _: &DetectContext<'_>) -> ProtocolDetection {
        ProtocolDetection::NoMatch
    }
    fn extract(&self, _: &JsonObject, _: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        ExtractedProtocolPayload::default()
    }
    fn iter_inline_media<'a>(&self, _: &'a JsonObject) -> Vec<ValidatedMediaSource<'a>> {
        Vec::new()
    }
}

#[test]
fn corrupted_large_data_uri_short_circuits_zero_copy_and_preserves_fallbacks() {
    let corrupt_png = format!(
        "data:image/png;base64,{}!@#corrupt",
        "iVBORw0KGgo".repeat(14_000)
    );
    let corrupt_pdf = format!(
        "data:application/pdf;base64,{}!@#badpdf",
        "JVBERi0xLj".repeat(14_000)
    );
    let mut valid_png = vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0x08, 0x06, 0x00, 0x00, 0x00,
    ];
    valid_png.resize(120 * 1024, 0x42);
    let valid_b64 = BASE64_STANDARD.encode(&valid_png);
    let escaped_valid = format!(
        "data:image/png;base64,{}\r\n{}",
        &valid_b64[..1024],
        &valid_b64[1024..]
    );
    let custom_corrupt = format!(
        "data:image/png;base64,{}!@#custom_keep",
        "AAAA".repeat(36_000)
    );

    let chat_val = json!({
        "model": "gpt-4o",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": corrupt_png}},
                {"type": "file", "file_data": corrupt_pdf},
                {"type": "image_url", "image_url": {"url": escaped_valid}},
                {"type": "custom_widget", "url": custom_corrupt}
            ]
        }]
    });
    let chat_bytes = serde_json::to_vec(&chat_val).expect("chat bytes");
    let chat_in = AnalysisInput {
        request_id: "corrupt-du-chat".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    let eng = Engine::new().expect("engine");
    let dom_eng = Engine::builder()
        .with_protocol(Arc::new(DomFallbackSentinel))
        .build()
        .expect("dom engine");
    let full_fast = eng.analyze_bytes(&chat_in, Some(&chat_bytes));
    let full_dom = dom_eng.analyze_bytes(&chat_in, Some(&chat_bytes));
    assert_eq!(full_fast, full_dom);
    assert!(full_fast.items[0].content.contains("application/pdf"));
    assert!(full_fast.items[0].content.contains("!@#custom_keep"));
    assert_eq!(full_fast.items[0].media[0].slot, None);
    assert_eq!(full_fast.items[0].media[1].size_bytes, Some(120 * 1024));
    let sum_fast = eng.analyze_summary_bytes(&chat_in, Some(&chat_bytes));
    assert_eq!(sum_fast.summary, full_dom.summary);
    assert_eq!(sum_fast.categories, full_dom.categories);

    let gen_corrupt = format!("data:image/png;base64,{}中文!@#", "QUFB".repeat(36_000));
    let expected_chars = gen_corrupt.chars().count();
    let resp_val = json!({
        "model": "gpt-4o",
        "input": [{"type": "image_generation_call", "id": "ig_bad", "result": gen_corrupt}]
    });
    let resp_bytes = serde_json::to_vec(&resp_val).expect("resp bytes");
    let resp_in = AnalysisInput {
        request_id: "corrupt-du-resp".into(),
        model_name: "gpt-4o".into(),
        capability: Some("responses".into()),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    };
    let resp_fast = eng.analyze_bytes(&resp_in, Some(&resp_bytes));
    assert_eq!(
        resp_fast,
        dom_eng.analyze_bytes(&resp_in, Some(&resp_bytes))
    );
    assert!(
        resp_fast.items[0]
            .content
            .contains(&expected_chars.to_string())
    );

    for bad_byte in [0x01u8, 0xFFu8] {
        let mut raw = Vec::from(
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"#,
        );
        raw.extend(std::iter::repeat_n(b'!', 140 * 1024));
        raw.push(bad_byte);
        raw.extend_from_slice(br#""}}]}]}"#);
        let degraded = eng.analyze_bytes(&chat_in, Some(&raw));
        assert_eq!(degraded.meta.counting_mode, CountingMode::Truncated);
    }
}

#[test]
fn bedrock_usage_gemini_tool_use_prompt_latest_file_read_and_responses_compaction_role() {
    let eng = Engine::new().expect("engine");
    let chat = r#"{"model":"claude-sonnet-4","messages":[{"role":"user","content":"hi"}]}"#;
    let base_in = |id: &str, model: &str, usage_json: &str| AnalysisInput {
        request_id: id.into(),
        model_name: model.into(),
        usage: Some(serde_json::from_str(usage_json).expect("usage json")),
        ..AnalysisInput::default()
    };

    // 1. AWS Bedrock Converse camelCase usage (with and without totalTokens).
    let bedrock_no_total = eng.analyze_with_body(
        &base_in(
            "bedrock-1",
            "us.anthropic.claude-sonnet-4-5-v1:0",
            r#"{"inputTokens":5000,"outputTokens":320,"cacheReadInputTokens":2000,"cacheWriteInputTokens":500}"#,
        ),
        Some(chat),
    );
    assert_eq!(
        bedrock_no_total.meta.counting_mode,
        CountingMode::Calibrated
    );
    let s1 = &bedrock_no_total.summary;
    assert_eq!(
        (
            s1.prompt_tokens,
            s1.completion_tokens,
            s1.cache_read_tokens,
            s1.cache_write_tokens,
            s1.new_input_tokens
        ),
        (7500, Some(320), 2000, 500, 5000)
    );

    let bedrock_with_total = eng.analyze_with_body(
        &base_in(
            "bedrock-2",
            "us.anthropic.claude-sonnet-4-5-v1:0",
            r#"{"inputTokens":4000,"outputTokens":200,"cacheReadInputTokens":1000,"cacheWriteInputTokens":300,"totalTokens":5500}"#,
        ),
        Some(chat),
    );
    assert_eq!(
        (
            bedrock_with_total.summary.prompt_tokens,
            bedrock_with_total.summary.new_input_tokens
        ),
        (5300, 4000)
    );

    // 2. Gemini toolUsePromptTokenCount == cachedContentTokenCount keeps prompt inclusive.
    let gemini_tool_use = eng.analyze_with_body(
        &base_in(
            "gemini-tool-use",
            "gemini-2.5-pro",
            r#"{"promptTokenCount":1000,"cachedContentTokenCount":300,"candidatesTokenCount":200,"thoughtsTokenCount":150,"toolUsePromptTokenCount":300,"totalTokenCount":1650}"#,
        ),
        Some(chat),
    );
    let gs = &gemini_tool_use.summary;
    assert_eq!(
        (gs.prompt_tokens, gs.completion_tokens, gs.cache_read_tokens),
        (1000, Some(350), 300)
    );

    // 3. RepeatedFileRead keeps the latest chronological read even when earlier chunk had +4 overhead.
    let file_body = "pub fn compute(x: usize) -> usize { x * 2 }\n"
        .repeat(4)
        .trim_end()
        .to_string();
    let repeated_payload = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c_early", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/app.rs\"}"}}]},
            {"role": "tool", "tool_call_id": "c_early", "content": file_body},
            {"role": "user", "content": format!("<file path=\"src/app.rs\">{file_body}</file>")}
        ]
    })
    .to_string();
    let rep_dup = eng.analyze_with_body(
        &AnalysisInput {
            request_id: "latest-read".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&repeated_payload),
    );
    let mut app_items: Vec<_> = rep_dup
        .items
        .iter()
        .filter(|i| i.category == ContextCategory::File && i.title == "app.rs")
        .collect();
    app_items.sort_by_key(|i| i.order_index);
    assert_eq!(app_items.len(), 2);
    assert!(app_items[0].tokens > app_items[1].tokens);
    let dup_red = &rep_dup.insights.as_ref().expect("insights").redundancy;
    let dup_group = dup_red
        .duplicate_groups
        .iter()
        .find(|g| g.kind == DuplicateKind::RepeatedFileRead && g.label == "src/app.rs")
        .expect("repeated src/app.rs");
    assert_eq!(dup_group.wasted_tokens, app_items[0].tokens);

    // 4. OpenAI Responses compaction chunk sets origin_role = Assistant and enters role_stats.
    let resp_compact = r#"{"model":"gpt-4o","input":[{"type":"compaction","summary":"Earlier turns compacted."},{"type":"message","role":"user","content":"Continue."}]}"#;
    let resp_in = AnalysisInput {
        request_id: "resp-compact".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    };
    let rep_compact = eng.analyze_with_body(&resp_in, Some(resp_compact));
    let compact_item = rep_compact
        .items
        .iter()
        .find(|i| i.badge.as_deref() == Some("compacted"))
        .expect("compaction item");
    assert_eq!(compact_item.origin_role, Some(OriginRole::Assistant));
    let conv = &rep_compact
        .insights
        .as_ref()
        .expect("insights")
        .conversation;
    assert_eq!(conv.compaction_count, 1);
    assert_eq!(
        conv.role_stats[&OriginRole::Assistant].tokens,
        compact_item.tokens
    );
}

#[test]
fn mcp_file_read_whitelist_kimi_think_64k_parity_and_xml_compaction_archives() {
    let eng = Engine::new().expect("engine");
    let meta = AnalysisInput {
        request_id: "cfg03-check".into(),
        model_name: "gpt-4o".into(),
        ..AnalysisInput::default()
    };

    // 1. Narrowed MCP file-read suffix whitelist: promote read_text_file, keep generic view/read/cat as ToolResult.
    let mcp_payload = r#"{"model":"gpt-4o","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"m1","type":"function","function":{"name":"mcp__filesystem__read_text_file","arguments":"{\"path\":\"src/main.rs\"}"}},{"id":"m2","type":"function","function":{"name":"mcp__grafana__view","arguments":"{\"path\":\"/dashboards/prod\"}"}},{"id":"m3","type":"function","function":{"name":"mcp__db__read","arguments":"{\"path\":\"users\"}"}},{"id":"m4","type":"function","function":{"name":"mcp__petstore__cat","arguments":"{\"path\":\"tabby\"}"}}]},{"role":"tool","tool_call_id":"m1","content":"fn main() {}"},{"role":"tool","tool_call_id":"m2","content":"dashboard ok"},{"role":"tool","tool_call_id":"m3","content":"rows=10"},{"role":"tool","tool_call_id":"m4","content":"meow"}]}"#;
    let mcp_rep = eng.analyze_with_body(&meta, Some(mcp_payload));
    let has = |cat, title| {
        mcp_rep
            .items
            .iter()
            .any(|i| i.category == cat && i.title == title)
    };
    assert!(has(ContextCategory::File, "main.rs"));
    for generic in ["mcp__grafana__view", "mcp__db__read", "mcp__petstore__cat"] {
        assert!(has(ContextCategory::ToolResult, generic));
    }

    // 2. Kimi ◁think▷ (fence-aware + >=64 KiB Full/SummaryOnly parity with zero '<') & XML <compaction_archives>.
    let kimi_reply = "Final answer line with zero angle brackets.\n".repeat(1600);
    assert!(kimi_reply.len() >= 65_536 && !kimi_reply.contains('<'));
    let kimi_content =
        format!("  \n◁think▷Plan step 1:\n```\n◁/think▷\n```\nPlan step 2.◁/think▷\n{kimi_reply}");
    let kimi_payload = json!({"model": "kimi-k2", "messages": [
        {"role": "user", "content": "<compaction_archives>Archived turns 1..5</compaction_archives>\nProceed."},
        {"role": "assistant", "content": kimi_content}
    ]})
    .to_string();
    let kimi_full = eng.analyze_bytes(&meta, Some(kimi_payload.as_bytes()));
    let kimi_summary = eng.analyze_summary_bytes(&meta, Some(kimi_payload.as_bytes()));
    assert_eq!(normalize_full_to_summary(kimi_full.clone()), kimi_summary);
    assert!(
        kimi_full
            .items
            .iter()
            .any(|i| i.content.starts_with("[reasoning]\nPlan step 1:"))
    );
    let kimi_conv = &kimi_full.insights.as_ref().expect("insights").conversation;
    assert_eq!(kimi_conv.compaction_count, 1);

    // 3. Invalid compaction_tags entry not present in `tags` fails with InvalidConfig.
    let bad_pack = r#"{"name":"bad-compact","rules":[{"kind":"xml_section_block","name":"c","scopes":["user"],"tags":["a"],"category":"system","badge":"harness","compaction_tags":["missing"]}]}"#;
    let err = Engine::builder()
        .with_harness_pack_json(bad_pack)
        .and_then(|b| b.build())
        .expect_err("bad tag");
    assert!(matches!(err, SpoliaError::InvalidConfig(_)));
}
