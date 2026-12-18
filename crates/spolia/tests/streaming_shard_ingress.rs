//! Integration tests for single-scope unescaped shard decoding, skew-aware multi-span dispatch,
//! two-stage custom-protocol fast JSON ingress, parallel raw-Base64 pre-wrapping, and direct-byte
//! streaming media slot extraction.

#![forbid(unsafe_code)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use common::{normalize_full_to_summary, png_b64_padded};
use serde_json::{Value, json};
use spolia::registry::protocol::{
    DetectContext, ExtractContext, ExtractedProtocolPayload, JsonObject, ProtocolDetection,
    WireProtocol,
};
use spolia::{
    AnalysisInput, ContextCategory, CountingMode, Engine, MediaBinaryRequest, MediaBinaryStatus,
    ParallelExecutor, ScopedParallelExecutor,
};

#[derive(Debug, Default)]
struct StageSpyExecutor {
    calls: AtomicUsize,
    max_stages: AtomicUsize,
    max_workers: AtomicUsize,
}

impl StageSpyExecutor {
    fn reset(&self) {
        self.calls.store(0, Ordering::SeqCst);
        self.max_stages.store(0, Ordering::SeqCst);
        self.max_workers.store(0, Ordering::SeqCst);
    }

    fn snapshot(&self) -> (usize, usize, usize) {
        (
            self.calls.load(Ordering::SeqCst),
            self.max_stages.load(Ordering::SeqCst),
            self.max_workers.load(Ordering::SeqCst),
        )
    }
}

impl ParallelExecutor for StageSpyExecutor {
    fn execute_stages(&self, max_workers: usize, stages: &[&(dyn Fn() + Sync)]) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.max_stages.fetch_max(stages.len(), Ordering::SeqCst);
        self.max_workers.fetch_max(max_workers, Ordering::SeqCst);
        ScopedParallelExecutor.execute_stages(max_workers, stages);
    }
}

fn make_png_raw_b64(width: u32, height: u32, payload_bytes: usize) -> String {
    png_b64_padded(width, height, payload_bytes + 4, 0x5A)
}

fn make_wav_raw_b64(payload_bytes: usize) -> String {
    let mut raw = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
    raw.resize(raw.len() + payload_bytes, 0x33);
    BASE64_STANDARD.encode(raw)
}

fn make_pdf_raw_b64(payload_bytes: usize) -> String {
    let mut raw = b"%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n".to_vec();
    raw.resize(raw.len() + payload_bytes, b'A');
    BASE64_STANDARD.encode(raw)
}

fn chat_input(id: &str) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    }
}

fn value_contains_internal_token(val: &Value) -> bool {
    match val {
        Value::String(s) => s.contains("\0SPOLIA_"),
        Value::Array(arr) => arr.iter().any(value_contains_internal_token),
        Value::Object(map) => map.values().any(value_contains_internal_token),
        _ => false,
    }
}

#[test]
fn single_scope_unescaped_shard_kernel_matches_serde_across_ascii_cjk_and_edge_cases() {
    let spy = Arc::new(StageSpyExecutor::default());
    let spy_eng = Engine::builder()
        .bpe_max_threads(4)
        .parallel_executor(Arc::clone(&spy) as Arc<dyn ParallelExecutor>)
        .build()
        .expect("spy engine");
    let serde_ref = Engine::builder()
        .bpe_max_threads(4)
        .fast_json_ingress(false)
        .build()
        .expect("serde ref");
    let meta = chat_input("single-scope-unescaped");

    let ascii_1_6m =
        "2026-12-20 INFO shard_kernel_ascii_entry_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ "
            .repeat(21_000);
    let cjk_1_6m = "2026-12-20 INFO 上下文流式分片解码校验 🚀 Rust 引擎 ".repeat(26_000);

    for (label, content) in [("ascii", &ascii_1_6m), ("cjk_emoji", &cjk_1_6m)] {
        let body = serde_json::to_string(&json!({
            "model": "gpt-4o",
            "messages": [{"role": "tool", "name": "bash", "content": content}]
        }))
        .expect("serialize");
        assert!(body.len() > 1_400_000 && body.len() < 3_500_000);

        let expected = serde_ref.analyze_bytes(&meta, Some(body.as_bytes()));
        assert!(expected.supported);

        spy.reset();
        let full_4t = spy_eng.analyze_bytes(&meta, Some(body.as_bytes()));
        let (full_calls, full_stages, _) = spy.snapshot();
        assert_eq!(full_4t, expected, "Full parity mismatch for {label}");
        assert_eq!(
            full_calls, 1,
            "{label} Full must use 1 execute_stages scope"
        );
        assert_eq!(full_stages, 4);

        spy.reset();
        let summary_4t = spy_eng.analyze_summary_bytes(&meta, Some(body.as_bytes()));
        let (sum_calls, _, _) = spy.snapshot();
        assert_eq!(summary_4t, normalize_full_to_summary(expected.clone()));
        assert_eq!(sum_calls, 1, "{label} SummaryOnly must use 1 scope");
        assert!(
            summary_4t
                .items
                .iter()
                .all(|it| it.content.is_empty() && it.content.capacity() == 0)
        );

        for threads in [1usize, 2, 8] {
            let eng = Engine::builder()
                .bpe_max_threads(threads)
                .build()
                .expect("tiered");
            assert_eq!(eng.analyze_bytes(&meta, Some(body.as_bytes())), expected);
            assert_eq!(
                eng.analyze_summary_bytes(&meta, Some(body.as_bytes())),
                summary_4t
            );
        }
    }

    // Late backslash past 64 KiB, `<think>` unescaped assistant span, and all-whitespace span.
    let late_body = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"tool","name":"bash","content":"{}tail\nline"}}]}}"#,
        "A".repeat(420_000)
    );
    let asst_lt_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [{"role": "assistant", "content": format!("<think>plan</think>{}", "body ".repeat(90_000))}]
    }))
    .expect("serialize asst lt");
    let ws_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [{"role": "tool", "name": "bash", "content": " ".repeat(450_000)}]
    }))
    .expect("serialize ws");

    for (name, raw) in [
        ("late_escape", late_body.as_bytes()),
        ("asst_lt", asst_lt_body.as_bytes()),
        ("all_ws", ws_body.as_bytes()),
    ] {
        let exp = serde_ref.analyze_bytes(&meta, Some(raw));
        assert_eq!(spy_eng.analyze_bytes(&meta, Some(raw)), exp, "{name} full");
        assert_eq!(
            spy_eng.analyze_summary_bytes(&meta, Some(raw)),
            normalize_full_to_summary(exp),
            "{name} summary"
        );
    }

    // Invalid UTF-8 straddling exact 128 KiB (131,072) tile boundary and raw control byte 0x07.
    let mut bad_tile_utf8 =
        br#"{"model":"gpt-4o","messages":[{"role":"tool","name":"bash","content":""#.to_vec();
    bad_tile_utf8.extend(std::iter::repeat_n(b'A', 131_071));
    bad_tile_utf8.extend_from_slice(&[0xE4, 0xB8, b'A']);
    bad_tile_utf8.extend(std::iter::repeat_n(b'B', 300_000));
    bad_tile_utf8.extend_from_slice(br#""}]}"#);

    let mut bad_ctrl =
        br#"{"model":"gpt-4o","messages":[{"role":"tool","name":"bash","content":""#.to_vec();
    bad_ctrl.extend(std::iter::repeat_n(b'X', 200_000));
    bad_ctrl.push(0x07);
    bad_ctrl.extend(std::iter::repeat_n(b'Y', 250_000));
    bad_ctrl.extend_from_slice(br#""}]}"#);

    for (name, raw) in [("bad_tile_utf8", &bad_tile_utf8), ("bad_ctrl", &bad_ctrl)] {
        assert_eq!(
            spy_eng.analyze_bytes(&meta, Some(raw)).meta.counting_mode,
            CountingMode::Truncated,
            "{name} Full must degrade to Truncated"
        );
        assert_eq!(
            spy_eng
                .analyze_summary_bytes(&meta, Some(raw))
                .meta
                .counting_mode,
            CountingMode::Truncated,
            "{name} SummaryOnly must degrade to Truncated"
        );
    }
}

#[test]
fn skewed_multi_span_batch_shards_giant_span_and_matches_serde() {
    let spy = Arc::new(StageSpyExecutor::default());
    let fast_8t = Engine::builder()
        .bpe_max_threads(8)
        .parallel_executor(Arc::clone(&spy) as Arc<dyn ParallelExecutor>)
        .build()
        .expect("8T spy");
    let serde_ref = Engine::builder()
        .bpe_max_threads(4)
        .fast_json_ingress(false)
        .build()
        .expect("serde ref");

    let small_70k = "small_tool_output_entry_0123456789 ".repeat(2_000);
    let giant_2_2m =
        "giant_skewed_span_log_line_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ ".repeat(35_000);
    let mut msgs: Vec<Value> = (0..7)
        .map(|i| json!({"role": "tool", "name": format!("s{i}"), "content": format!("s{i}:{small_70k}")}))
        .collect();
    msgs.push(json!({"role": "tool", "name": "giant_log", "content": giant_2_2m}));
    let body = serde_json::to_string(&json!({"model": "gpt-4o", "messages": msgs})).expect("json");
    let meta = chat_input("skewed-multi-span");
    let expected = serde_ref.analyze_bytes(&meta, Some(body.as_bytes()));

    spy.reset();
    let full = fast_8t.analyze_bytes(&meta, Some(body.as_bytes()));
    let (_, max_stages, max_workers) = spy.snapshot();
    assert_eq!(full, expected);
    assert!(
        max_stages >= 4 && max_workers > 1,
        "skewed giant span must engage 4-stage shard execution (stages={max_stages}, workers={max_workers})"
    );
    assert_eq!(
        fast_8t.analyze_summary_bytes(&meta, Some(body.as_bytes())),
        normalize_full_to_summary(expected)
    );
}

struct InspectingExternalProtocol {
    proto_id: &'static str,
    prio: i32,
    required_key: &'static str,
    saw_internal_token: Arc<AtomicBool>,
}

impl WireProtocol for InspectingExternalProtocol {
    fn id(&self) -> &'static str {
        self.proto_id
    }

    fn priority(&self) -> i32 {
        self.prio
    }

    fn supports_capability(&self, _: &str) -> bool {
        true
    }

    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection {
        if ctx.payload.values().any(value_contains_internal_token) {
            self.saw_internal_token.store(true, Ordering::SeqCst);
        }
        if ctx.payload.contains_key(self.required_key) {
            ProtocolDetection::Matched
        } else {
            ProtocolDetection::NoMatch
        }
    }

    fn extract(&self, root: &JsonObject, ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        if root.values().any(value_contains_internal_token) {
            self.saw_internal_token.store(true, Ordering::SeqCst);
        }
        let body = serde_json::to_string(root).unwrap_or_default();
        let raw_tokens = ctx.tokenizer.count_tokens(&body) + 4;
        ExtractedProtocolPayload {
            chunks: vec![spolia::ExtractedChunk {
                category: ContextCategory::Message,
                title: self.proto_id.into(),
                content: body.into(),
                raw_tokens,
                ..spolia::ExtractedChunk::default()
            }],
            ..ExtractedProtocolPayload::default()
        }
    }
}

#[test]
fn two_stage_custom_protocol_ingress_preserves_builtin_elision_and_isolates_external_dom() {
    let low_leaked = Arc::new(AtomicBool::new(false));
    let low_proto = Arc::new(InspectingExternalProtocol {
        proto_id: "custom_converse",
        prio: 0,
        required_key: "converse_turns",
        saw_internal_token: Arc::clone(&low_leaked),
    });
    let low_fast = Engine::builder()
        .bpe_max_threads(4)
        .with_protocol(Arc::clone(&low_proto) as Arc<dyn WireProtocol>)
        .build()
        .expect("low fast");
    let low_ref = Engine::builder()
        .bpe_max_threads(4)
        .fast_json_ingress(false)
        .with_protocol(low_proto)
        .build()
        .expect("low ref");
    assert!(low_fast.fast_json_ingress() && !low_ref.fast_json_ingress());

    // 1. Built-in Chat with >3 MiB PNG + >90 KiB tool output stays on fast zero-DOM path.
    let big_png = format!(
        "data:image/png;base64,{}",
        make_png_raw_b64(640, 480, 2_400_000)
    );
    let builtin_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "Inspect"},
                {"type": "image_url", "image_url": {"url": big_png}}
            ]},
            {"role": "tool", "name": "bash", "content": "builtin_tool_line_0123456789\n".repeat(3_000)}
        ]
    }))
    .expect("serialize builtin");
    let meta = chat_input("ext-builtin-fast");
    let builtin_full = low_fast.analyze_bytes(&meta, Some(builtin_body.as_bytes()));
    assert_eq!(
        builtin_full,
        low_ref.analyze_bytes(&meta, Some(builtin_body.as_bytes()))
    );
    let builtin_sum = low_fast.analyze_summary_bytes(&meta, Some(builtin_body.as_bytes()));
    assert_eq!(builtin_sum, normalize_full_to_summary(builtin_full));
    assert!(
        builtin_sum
            .items
            .iter()
            .all(|it| it.content.is_empty() && it.content.capacity() == 0)
    );
    assert!(!low_leaked.load(Ordering::SeqCst));

    // 2. Custom root key `"converse_turns"` with >= 90 KiB string reaches external protocol cleanly.
    let custom_body = serde_json::to_string(&json!({
        "model": "custom-1",
        "converse_turns": [{"speaker": "user", "text": "custom_converse_payload ".repeat(4_000)}]
    }))
    .expect("serialize custom");
    let custom_meta = AnalysisInput {
        request_id: "ext-custom".into(),
        model_name: "custom-1".into(),
        ..AnalysisInput::default()
    };
    let custom_fast = low_fast.analyze_bytes(&custom_meta, Some(custom_body.as_bytes()));
    assert!(
        custom_fast.supported && custom_fast.meta.protocol.as_deref() == Some("custom_converse")
    );
    assert_eq!(
        custom_fast,
        low_ref.analyze_bytes(&custom_meta, Some(custom_body.as_bytes()))
    );
    assert!(!low_leaked.load(Ordering::SeqCst));

    // 3. High-priority external override reusing `"anthropic_messages"` gets pure no_elide DOM.
    let hi_leaked = Arc::new(AtomicBool::new(false));
    let hi_proto = Arc::new(InspectingExternalProtocol {
        proto_id: "anthropic_messages",
        prio: 200,
        required_key: "anthropic_version",
        saw_internal_token: Arc::clone(&hi_leaked),
    });
    let hi_fast = Engine::builder()
        .bpe_max_threads(4)
        .with_protocol(Arc::clone(&hi_proto) as Arc<dyn WireProtocol>)
        .build()
        .expect("hi fast");
    let hi_ref = Engine::builder()
        .bpe_max_threads(4)
        .fast_json_ingress(false)
        .with_protocol(hi_proto)
        .build()
        .expect("hi ref");
    let anth_override_body = serde_json::to_string(&json!({
        "model": "claude-sonnet-4-5",
        "anthropic_version": "2023-06-01",
        "system": "System instructions ".repeat(5_000),
        "messages": [{"role": "user", "content": [{
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": make_png_raw_b64(640, 480, 2_400_000)}
        }]}]
    }))
    .expect("serialize override");
    let anth_meta = AnalysisInput {
        request_id: "ext-override".into(),
        model_name: "claude-sonnet-4-5".into(),
        ..AnalysisInput::default()
    };
    assert_eq!(
        hi_fast.analyze_bytes(&anth_meta, Some(anth_override_body.as_bytes())),
        hi_ref.analyze_bytes(&anth_meta, Some(anth_override_body.as_bytes()))
    );
    assert!(!hi_leaked.load(Ordering::SeqCst));

    // 4. >= 70 KiB whitespace-only `instructions` / `systemInstruction` matches serde_json (`supported == false`).
    let default_fast = Engine::new().expect("default fast");
    let default_ref = Engine::builder()
        .fast_json_ingress(false)
        .build()
        .expect("default ref");
    let blank_70k = " ".repeat(70_000);
    for (body, ep) in [
        (
            serde_json::to_string(&json!({"model": "gpt-5", "instructions": blank_70k}))
                .expect("r"),
            None,
        ),
        (
            serde_json::to_string(&json!({"systemInstruction": blank_70k})).expect("g"),
            Some("/v1beta/models/gemini-2.5-pro:generateContent"),
        ),
    ] {
        let input = AnalysisInput {
            request_id: "blank-70k".into(),
            model_name: "gpt-5".into(),
            request_endpoint: ep.map(str::to_string),
            ..AnalysisInput::default()
        };
        let r_ref = default_ref.analyze_bytes(&input, Some(body.as_bytes()));
        assert!(!r_ref.supported);
        assert_eq!(
            default_fast.analyze_bytes(&input, Some(body.as_bytes())),
            r_ref
        );
    }
}

#[test]
fn parallel_sub2m_raw_base64_prewrapping_and_direct_byte_media_streaming_match_dom() {
    let fast = Engine::builder().bpe_max_threads(4).build().expect("fast");
    let serde_ref = Engine::builder()
        .bpe_max_threads(4)
        .fast_json_ingress(false)
        .build()
        .expect("serde ref");

    let png_96k = make_png_raw_b64(320, 240, 72_000);
    let pdf_96k = make_pdf_raw_b64(72_000);
    let wav_96k = make_wav_raw_b64(72_000);
    let txt_96k = BASE64_STANDARD.encode("plain note ".repeat(7_000));
    assert!(png_96k.len() > 64 * 1024 && pdf_96k.len() > 64 * 1024 && wav_96k.len() > 64 * 1024);

    let cases = [
        (
            "anthropic-prewrap",
            "claude-sonnet-4-5",
            "/v1/messages",
            json!({
                "model": "claude-sonnet-4-5",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_96k}},
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_96k}}
                ]}]
            }),
        ),
        (
            "gemini-prewrap",
            "gemini-2.5-pro",
            "/v1beta/models/gemini-2.5-pro:generateContent",
            json!({
                "contents": [{"role": "user", "parts": [
                    {"inlineData": {"mimeType": "image/png", "data": png_96k}},
                    {"inline_data": {"mime_type": "application/pdf", "data": pdf_96k}},
                    {"inlineData": {"mimeType": "text/plain", "data": txt_96k}}
                ]}]
            }),
        ),
        (
            "chat-audio-prewrap",
            "gpt-4o",
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {"format": "wav", "data": wav_96k}}
                ]}]
            }),
        ),
    ];

    for (id, model, ep, payload) in cases {
        let body = serde_json::to_string(&payload).expect("serialize");
        let input = AnalysisInput {
            request_id: id.into(),
            model_name: model.into(),
            request_endpoint: Some(ep.into()),
            ..AnalysisInput::default()
        };
        let full_fast = fast.analyze_bytes(&input, Some(body.as_bytes()));
        let full_ref = serde_ref.analyze_bytes(&input, Some(body.as_bytes()));
        assert!(full_fast.supported, "{id} must be supported");
        assert_eq!(full_fast, full_ref, "{id} Full parity mismatch");
        assert_eq!(
            fast.analyze_summary_bytes(&input, Some(body.as_bytes())),
            normalize_full_to_summary(full_ref),
            "{id} SummaryOnly parity mismatch"
        );
        assert_eq!(
            fast.extract_media_binary_bytes(Some(body.as_bytes()), 0, Some(ep)),
            fast.extract_media_binary(MediaBinaryRequest {
                request_body: Some(&body),
                slot: 0,
                request_endpoint: Some(ep),
            }),
            "{id} direct-byte vs str slot-0 mismatch"
        );
    }

    // Direct-byte streaming media extraction rejects invalid UTF-8 in skipped trailing values AND keys.
    let small_png = make_png_raw_b64(16, 16, 64);
    let mut bad_val_bytes = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{small_png}"}}}},{{"type":"text","text":""#
    )
    .into_bytes();
    bad_val_bytes.extend_from_slice(&[0xFF, 0xFE]);
    bad_val_bytes.extend_from_slice(br#""}}]}}]}"#);
    assert_eq!(
        fast.extract_media_binary_bytes(Some(&bad_val_bytes), 0, Some("/v1/chat/completions"))
            .status,
        MediaBinaryStatus::Truncated
    );

    let mut bad_key_bytes = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{small_png}"}}}}]}}],"extra":{{"#
    )
    .into_bytes();
    bad_key_bytes.push(b'"');
    bad_key_bytes.extend_from_slice(&[0xFF, 0xFE]);
    bad_key_bytes.extend_from_slice(br#"":1}}"#);
    assert_eq!(
        fast.extract_media_binary_bytes(Some(&bad_key_bytes), 0, Some("/v1/chat/completions"))
            .status,
        MediaBinaryStatus::Truncated
    );
}
