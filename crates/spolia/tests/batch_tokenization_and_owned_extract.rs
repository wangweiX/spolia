//! Regression suite verifying single-scope batch BPE parity and zero-copy owned DOM extraction.
//!
//! Validates exact token parity across `0/1/2/4/8/16` threads for `count_tokens_batch`,
//! borrowed vs owned extraction equality for Chat and Responses, and default `extract_owned` fallback.

#![forbid(unsafe_code)]

mod common;

use std::sync::Arc;

use base64::Engine as _;
use common::normalize_full_to_summary;
use serde_json::{Value, json};
use spolia::protocols::{OpenAiChatProtocol, OpenAiResponsesProtocol};
use spolia::registry::harness::HarnessRegistry;
use spolia::registry::protocol::{
    DetectContext, ExtractContext, ExtractedProtocolPayload, JsonObject, ProtocolDetection,
    WireProtocol,
};
use spolia::registry::vision::VisionRegistry;
use spolia::{
    AnalysisInput, ContextCategory, Engine, ExtractedChunk, Locale, MediaBinaryStatus,
    O200kTokenizer, TokenCounter, ValidatedMediaSource,
};

#[test]
fn batch_bpe_matches_single_threaded_across_all_thread_caps() {
    let tok = O200kTokenizer::from_embedded().expect("embedded o200k loads");
    let big_ascii = "pub fn calibrate_chunk(tokens: u64, weight: usize) -> usize { tokens as usize + weight }\n"
        .repeat(5_500);
    let big_cjk =
        "2026-12-19 INFO 上下文解剖与前缀缓存归因检查 status=ok latency_us=412\n".repeat(6_000);
    let mixed = format!("{big_ascii}\n{big_cjk}");

    let global_tok = O200kTokenizer::global();
    let empty_batch: [&str; 0] = [];
    assert!(
        tok.count_tokens_batch_with_max_threads(&empty_batch, 8)
            .is_empty()
    );
    assert!(
        global_tok
            .count_tokens_batch_with_max_threads(&empty_batch, 8)
            .is_empty()
    );

    let single = [big_cjk.as_str()];
    let single_expected = vec![tok.count_tokens_with_max_threads(&big_cjk, 1)];
    for cap in [0, 1, 2, 4, 8, 16] {
        assert_eq!(
            tok.count_tokens_batch_with_max_threads(&single, cap),
            single_expected
        );
    }

    let slices = [
        "",
        "hello world",
        "你好世界🚀",
        big_ascii.as_str(),
        big_cjk.as_str(),
        mixed.as_str(),
        big_ascii.as_str(),
    ];
    let expected: Vec<u64> = slices
        .iter()
        .map(|s| tok.count_tokens_with_max_threads(s, 1))
        .collect();

    for cap in [0, 1, 2, 4, 8, 16] {
        assert_eq!(
            tok.count_tokens_batch_with_max_threads(&slices, cap),
            expected,
            "O200kTokenizer batch mismatch at cap={cap}"
        );
        assert_eq!(
            global_tok.count_tokens_batch_with_max_threads(&slices, cap),
            expected,
            "O200kTokenizer::global() batch mismatch at cap={cap}"
        );
        let handle = O200kTokenizer::global().with_max_threads(cap);
        assert_eq!(
            handle.count_tokens_batch(&slices),
            expected,
            "O200kTokenizer::global().with_max_threads() batch mismatch at cap={cap}"
        );
    }
}

#[test]
fn chat_extract_owned_matches_borrowed_across_tools_system_and_harness() {
    let mut messages: Vec<Value> = vec![
        // Tool-only system message (content empty + tools present)
        json!({
            "role": "system",
            "content": "",
            "tools": [{"type": "function", "function": {"name": "tool_only_fn"}}]
        }),
        // System message carrying BOTH non-empty content AND mid-flight tools
        json!({
            "role": "system",
            "content": "You are a deterministic reviewer.\n\n# Project Context\n\n## AGENTS.md\nKeep O(N) invariants.",
            "tools": [{"type": "function", "function": {"name": "extra_sys_fn"}}]
        }),
    ];

    let repeated_log = "2026-12-19 INFO module check 上下文验证\n".repeat(400);
    for turn in 0..8 {
        let cid_read = format!("call_read_{turn}");
        let cid_bash = format!("call_bash_{turn}");
        messages.push(json!({
            "role": "user",
            "content": format!("<system-reminder>Check turn {turn}</system-reminder>\nInspect turn {turn}.")
        }));
        messages.push(json!({
            "role": "assistant",
            "content": if turn % 2 == 0 {
                format!("Plain assistant turn {turn} without reasoning.")
            } else {
                format!("<think>Check tool {turn}</think>Assistant with inline thought {turn}.")
            },
            "tool_calls": [
                {
                    "id": cid_read,
                    "type": "function",
                    "function": {"name": "read_file", "arguments": format!("{{\"path\":\"/repo/src/f_{turn}.rs\"}}")}
                },
                {
                    "id": cid_bash,
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{\"cmd\":\"cargo check\"}"}
                }
            ]
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": cid_read,
            "name": "read_file",
            "content": repeated_log
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": cid_bash,
            "name": "bash",
            "content": format!("ok turn {turn}\n{repeated_log}")
        }));
    }
    messages.push(json!({"role": "custom_observer", "content": "Fallback role audit text."}));

    let root_val = json!({"model": "gpt-4o", "messages": messages});
    let root_obj = root_val.as_object().expect("root object").clone();
    let harness = HarnessRegistry::default_builtin(Locale::En);
    let vision = VisionRegistry::default_builtin();
    let tokenizer = O200kTokenizer::global().with_max_threads(4);
    let ctx = ExtractContext::new("gpt-4o", None, Locale::En, &tokenizer, &harness, &vision);

    let proto = OpenAiChatProtocol;
    let borrowed = proto.extract(&root_obj, &ctx);
    let owned = proto.extract_owned(root_obj, &ctx);
    assert_eq!(borrowed, owned);

    // Also verify merged tool_result groups (8 `bash` results merged into 1 item) across 1T vs 8T.
    let raw_json = serde_json::to_string(&root_val).expect("serialize");
    let input = AnalysisInput {
        request_id: "owned-chat-parity".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    let rep_1t = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("1T")
        .analyze_bytes(&input, Some(raw_json.as_bytes()));
    let rep_8t = Engine::builder()
        .bpe_max_threads(8)
        .build()
        .expect("8T")
        .analyze_bytes(&input, Some(raw_json.as_bytes()));
    assert_eq!(rep_1t, rep_8t);
    assert!(
        rep_8t
            .items
            .iter()
            .any(|it| it.category == ContextCategory::ToolResult && it.group_count == 8)
    );
}

#[test]
fn responses_extract_owned_matches_borrowed_across_items() {
    let long_out = "fn responses_check() -> u64 { 42 } // 响应协议检查\n".repeat(450);
    let root_val = json!({
        "model": "gpt-5",
        "instructions": "Base instructions for Responses parity.",
        "input": [
            {
                "type": "message",
                "role": "system",
                "content": "System with tools",
                "tools": [{"type": "function", "name": "sys_inline_tool"}]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": long_out}]
            },
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Standalone reasoning summary."}],
                "encrypted_content": "ABCD".repeat(32)
            },
            {
                "type": "function_call",
                "call_id": "fc_1",
                "name": "read_file",
                "arguments": "{\"path\":\"/repo/lib.rs\"}"
            },
            {
                "type": "function_call_output",
                "call_id": "fc_1",
                "output": long_out
            },
            {
                "type": "code_interpreter_call",
                "id": "ci_1",
                "code": "print(1)",
                "outputs": [{"type": "logs", "logs": "1\n"}]
            },
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "server_label": "repo",
                "name": "search",
                "arguments": "{}",
                "output": long_out
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Final assistant response."}]
            }
        ]
    });

    let root_obj = root_val.as_object().expect("root object").clone();
    let harness = HarnessRegistry::empty();
    let vision = VisionRegistry::default_builtin();
    let tokenizer = O200kTokenizer::global().with_max_threads(4);
    let ctx = ExtractContext::new("gpt-5", None, Locale::En, &tokenizer, &harness, &vision);

    let proto = OpenAiResponsesProtocol;
    let borrowed = proto.extract(&root_obj, &ctx);
    let owned = proto.extract_owned(root_obj, &ctx);
    assert_eq!(borrowed, owned);
}

struct BorrowedOnlyCustomProtocol;

impl WireProtocol for BorrowedOnlyCustomProtocol {
    fn id(&self) -> &'static str {
        "custom_borrowed_only"
    }

    fn priority(&self) -> i32 {
        300
    }

    fn supports_capability(&self, _: &str) -> bool {
        true
    }

    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection {
        if ctx.payload.contains_key("custom_prompt") {
            ProtocolDetection::Matched
        } else {
            ProtocolDetection::NoMatch
        }
    }

    fn extract(&self, root: &JsonObject, ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        let text = root
            .get("custom_prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let raw_tokens = ctx.tokenizer.count_tokens(&text).max(1);
        ExtractedProtocolPayload {
            chunks: vec![ExtractedChunk {
                category: ContextCategory::Message,
                title: "Custom Prompt".to_string(),
                badge: Some("custom".to_string()),
                content: text.into(),
                raw_tokens,
                ..ExtractedChunk::default()
            }],
            ..ExtractedProtocolPayload::default()
        }
    }

    fn iter_inline_media<'a>(&self, _: &'a JsonObject) -> Vec<ValidatedMediaSource<'a>> {
        Vec::new()
    }
}

#[test]
fn custom_protocol_without_extract_owned_override_works_via_default_delegation() {
    let engine = Engine::builder()
        .with_protocol(Arc::new(BorrowedOnlyCustomProtocol))
        .build()
        .expect("build custom engine");
    let body = br#"{"custom_prompt":"hello from external wire protocol"}"#;
    let report = engine.analyze_bytes(
        &AnalysisInput {
            request_id: "custom-default".into(),
            model_name: "custom-1".into(),
            ..AnalysisInput::default()
        },
        Some(body),
    );
    assert!(report.supported);
    assert_eq!(report.items.len(), 1);
    assert_eq!(report.items[0].title, "Custom Prompt");
    assert!(report.summary.prompt_tokens > 0);
}

#[test]
fn large_user_and_system_messages_preserve_full_vs_summary_parity() {
    // End-to-end 128 KiB+ plain system & user messages through Engine::analyze_bytes + SummaryOnly.
    let sys_text = "System prompt line without harness tags or leading spaces.\n".repeat(2_600);
    let usr_text = "User prompt line without XML tool responses or trim edges.\n".repeat(2_600);
    let payload = serde_json::to_vec(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": usr_text}
        ]
    }))
    .expect("serialize");
    let input = AnalysisInput {
        request_id: "large-sys-user-zero-copy".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    let engine = Engine::builder()
        .bpe_max_threads(2)
        .build()
        .expect("engine");
    let full = engine.analyze_bytes(&input, Some(&payload));
    let summary = engine.analyze_summary_bytes(&input, Some(&payload));
    assert_eq!(summary, normalize_full_to_summary(full));
    assert_eq!(summary.items.len(), 2);
}

#[test]
fn multimodal_extract_owned_moves_sub2m_previews_zero_copy_and_matches_borrowed() {
    let png_1x1_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    let img_data_uri = format!("data:image/png;base64,{png_1x1_b64}");
    let padded_data_uri = format!("  {img_data_uri}  ");
    let raw_audio_b64 = "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=";
    let pdf_data_uri = "data:application/pdf;base64,JVBERi0xLjQK";

    let chat_root = json!({
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect every attachment carefully."},
                    {"type": "image_url", "image_url": {"url": img_data_uri, "detail": "high"}},
                    {"type": "image_url", "image_url": {"url": padded_data_uri}},
                    {"type": "image_url", "image_url": {"url": "https://cdn.example.com/a.png"}},
                    {"type": "input_audio", "input_audio": {"data": raw_audio_b64, "format": "wav"}},
                    {"type": "video_url", "video_url": [img_data_uri, "https://cdn.example.com/frame2.jpg"]},
                    {"type": "file", "file": {"filename": "inline.png", "file_data": img_data_uri}},
                    {"type": "file", "file": {"filename": "spec.pdf", "file_data": pdf_data_uri}}
                ]
            },
            {
                "role": "assistant",
                "content": "Heard your clip.",
                "audio": {"data": raw_audio_b64, "format": "wav", "transcript": "spoken reply"}
            }
        ]
    })
    .as_object()
    .expect("chat object")
    .clone();

    // Capture the original heap pointer of the untrimmed Data-URI string inside `chat_root`.
    let orig_img_ptr = chat_root["messages"][0]["content"][1]["image_url"]["url"]
        .as_str()
        .expect("img url")
        .as_ptr();
    let orig_frame_ptr = chat_root["messages"][0]["content"][5]["video_url"][0]
        .as_str()
        .expect("frame url")
        .as_ptr();

    let tokenizer = O200kTokenizer::global().with_max_threads(2);
    let harness = HarnessRegistry::default_builtin(Locale::En);
    let vision = VisionRegistry::default_builtin();
    let ctx = ExtractContext::new("gpt-4o", None, Locale::En, &tokenizer, &harness, &vision);

    let borrowed_chat = OpenAiChatProtocol.extract(&chat_root, &ctx);
    let owned_chat = OpenAiChatProtocol.extract_owned(chat_root.clone(), &ctx);
    assert_eq!(owned_chat, borrowed_chat);

    // Move `chat_root` directly (without cloning) and verify exact pointer identity for sub-2MiB Data-URIs.
    let moved_chat = OpenAiChatProtocol.extract_owned(chat_root, &ctx);
    let user_media = &moved_chat.chunks[0].media;
    assert_eq!(
        user_media[0].url.as_deref().expect("img preview").as_ptr(),
        orig_img_ptr,
        "owned Data-URI image preview must move without cloning"
    );
    assert_eq!(
        user_media[4]
            .url
            .as_deref()
            .expect("frame preview")
            .as_ptr(),
        orig_frame_ptr,
        "owned Data-URI video frame preview must move without cloning"
    );

    // Responses API: top-level content part + valid image_generation_call + invalid result fallback.
    let resp_root = json!({
        "model": "gpt-4o",
        "input": [
            {"type": "input_image", "image_url": img_data_uri},
            {"type": "image_generation_call", "id": "ig_ok", "result": img_data_uri},
            {"type": "image_generation_call", "id": "ig_http", "result": "https://cdn.example.com/gen.png"},
            {"type": "image_generation_call", "id": "ig_bad", "result": "not-valid-base64!!!"}
        ]
    })
    .as_object()
    .expect("responses object")
    .clone();

    let borrowed_resp = OpenAiResponsesProtocol.extract(&resp_root, &ctx);
    let owned_resp = OpenAiResponsesProtocol.extract_owned(resp_root, &ctx);
    assert_eq!(owned_resp, borrowed_resp);
    assert!(
        owned_resp.chunks.iter().any(|c| c.content.contains("19")),
        "invalid image_generation_call.result must retain fallback char count"
    );
}

#[test]
fn responses_large_image_generation_call_prewraps_data_uri_and_preserves_fallbacks() {
    let make_png_b64 = |raw_bytes: usize| -> String {
        let mut buf = vec![0u8; raw_bytes];
        buf[..24].copy_from_slice(&[
            0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, b'I', b'H',
            b'D', b'R', 0x00, 0x00, 0x02, 0x80, 0x00, 0x00, 0x01, 0xe0,
        ]);
        base64::engine::general_purpose::STANDARD.encode(buf)
    };
    let (png_72k, png_420k, non_img_80k) = (
        make_png_b64(54_000),
        make_png_b64(315_000),
        "QUFB".repeat(20_000),
    );
    let multi_body = json!({"model": "gpt-5", "input": [
        {"type": "image_generation_call", "id": "ig_sp", "output_format": " PNG ", "result": format!("  {png_72k}  ")},
        {"type": "image_generation_call", "id": "ig_jpg", "output_format": "jpg", "result": png_72k},
        {"type": "image_generation_call", "id": "ig_magic", "result": png_72k},
        {"type": "image_generation_call", "id": "ig_nonimg", "result": non_img_80k}
    ]}).to_string();
    let single_body = json!({"model": "gpt-5", "input": [
        {"type": "image_generation_call", "id": "ig_single", "output_format": "image/png", "result": png_420k}
    ]}).to_string();

    let (eng1, eng4) = (
        Engine::builder().bpe_max_threads(1).build().expect("eng1"),
        Engine::builder().bpe_max_threads(4).build().expect("eng4"),
    );
    let input = AnalysisInput {
        request_id: "d1-imggen".into(),
        model_name: "gpt-5".into(),
        capability: Some("responses".into()),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    };
    let tokenizer = O200kTokenizer::global().with_max_threads(2);
    let harness = HarnessRegistry::default_builtin(Locale::En);
    let vision = VisionRegistry::default_builtin();
    let ctx = ExtractContext::new("gpt-5", None, Locale::En, &tokenizer, &harness, &vision);

    for (body, expected_slots, has_fallback) in
        [(&multi_body, 3usize, true), (&single_body, 1, false)]
    {
        let rep1 = eng1.analyze_bytes(&input, Some(body.as_bytes()));
        let rep4 = eng4.analyze_bytes(&input, Some(body.as_bytes()));
        let sum4 = eng4.analyze_summary_bytes(&input, Some(body.as_bytes()));
        assert_eq!(rep1, rep4, "1T vs 4T Full parity must hold");
        assert_eq!(sum4, normalize_full_to_summary(rep4.clone()));
        assert!(
            sum4.items
                .iter()
                .flat_map(|i| &i.media)
                .all(|m| m.url.is_none())
        );

        let val: Value = serde_json::from_str(body).expect("valid json");
        let borrowed = OpenAiResponsesProtocol.extract(val.as_object().expect("obj"), &ctx);
        let borrowed_media: Vec<_> = borrowed.chunks.into_iter().flat_map(|c| c.media).collect();
        let fast_media: Vec<_> = rep4.items.iter().flat_map(|i| i.media.clone()).collect();
        assert_eq!(fast_media.len(), expected_slots);
        assert_eq!(fast_media, borrowed_media);
        assert!(!has_fallback || rep4.items.iter().any(|i| i.content.contains("80000")));
        let bin = eng4.extract_media_binary_bytes(Some(body.as_bytes()), 0, Some("/v1/responses"));
        assert_eq!(bin.status, MediaBinaryStatus::Ok);
        assert!(bin.media.expect("slot 0").data.starts_with(b"\x89PNG"));
    }
}
