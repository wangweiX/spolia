//! Domain regression suite covering frozen v1 report contracts, usage accounting,
//! document slot bijection, URL redaction, bounded content truncation, and vision slug routing.

#![forbid(unsafe_code)]

use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde_json::json;
use spolia::{
    AnalysisInput, ContextCategory, DEFAULT_MAX_MEDIA_URL_CHARS, DuplicateKind, Engine,
    HarnessPack, MediaBinaryRequest, MediaBinaryStatus, MediaType, MediaUrlPolicy, NormalizedUsage,
    SpoliaError, UsageDialect, VisionRegistry,
};

struct FixedUsageDialect(NormalizedUsage);

impl UsageDialect for FixedUsageDialect {
    fn id(&self) -> &'static str {
        "fixed_usage"
    }

    fn try_normalize(&self, _input: &AnalysisInput) -> Option<NormalizedUsage> {
        Some(self.0.clone())
    }
}

#[test]
fn exclusive_new_input_tokens_and_zero_prompt_cache_clamping() {
    let engine = Engine::new().expect("default engine");
    let body = json!({
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "Check prompt usage accounting."}]
    })
    .to_string();

    let exclusive = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "usage-exclusive".into(),
            model_name: "claude-sonnet-4-5".into(),
            request_endpoint: Some("/v1/messages".into()),
            usage: Some(json!({
                "input_tokens": 1000,
                "cache_read_input_tokens": 200,
                "cache_creation_input_tokens": 100,
                "output_tokens": 64
            })),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    assert_eq!(exclusive.summary.prompt_tokens, 1300);
    assert_eq!(exclusive.summary.cache_read_tokens, 200);
    assert_eq!(exclusive.summary.cache_write_tokens, 100);
    assert_eq!(exclusive.summary.new_input_tokens, 1000);
    assert_eq!(
        exclusive.summary.cache_read_tokens
            + exclusive.summary.cache_write_tokens
            + exclusive.summary.new_input_tokens,
        exclusive.summary.prompt_tokens
    );

    let over_cached_engine = Engine::builder()
        .with_usage_dialect(Arc::new(FixedUsageDialect(NormalizedUsage {
            upstream_prompt_tokens: Some(100),
            cache_read_tokens: 80,
            cache_write_tokens: 50,
            ..NormalizedUsage::default()
        })))
        .build()
        .expect("over-cached dialect engine");
    let over_cached = over_cached_engine.analyze_with_body(
        &AnalysisInput {
            request_id: "usage-over-cached".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    assert_eq!(over_cached.summary.prompt_tokens, 100);
    assert_eq!(over_cached.summary.cache_read_tokens, 80);
    assert_eq!(over_cached.summary.cache_write_tokens, 20);
    assert_eq!(over_cached.summary.new_input_tokens, 0);

    let zero_engine = Engine::builder()
        .with_usage_dialect(Arc::new(FixedUsageDialect(NormalizedUsage {
            upstream_prompt_tokens: Some(0),
            cache_read_tokens: 500,
            cache_write_tokens: 200,
            ..NormalizedUsage::default()
        })))
        .build()
        .expect("zero-prompt dialect engine");
    for raw in [Some(body.as_str()), None] {
        let zero_prompt = zero_engine.analyze_with_body(
            &AnalysisInput {
                request_id: "usage-zero-prompt".into(),
                model_name: "gpt-4o".into(),
                ..AnalysisInput::default()
            },
            raw,
        );
        assert_eq!(zero_prompt.summary.prompt_tokens, 0);
        assert_eq!(zero_prompt.summary.cache_read_tokens, 0);
        assert_eq!(zero_prompt.summary.cache_write_tokens, 0);
        assert_eq!(zero_prompt.summary.new_input_tokens, 0);
        assert_eq!(zero_prompt.summary.cache_hit_rate, None);
    }
}

#[test]
fn harness_pack_strict_schema_and_major_version_contract() {
    let valid_v1 = json!({
        "name": "custom-v1",
        "version": "1.2.0",
        "rules": []
    })
    .to_string();
    let parsed = HarnessPack::from_json_str(&valid_v1).expect("1.2.0 pack accepted");
    assert_eq!(parsed.version, "1.2.0");
    Engine::builder()
        .with_harness_pack(parsed)
        .build()
        .expect("1.2.0 compiles");

    for bad_ver in ["2.0.0", "0.9.0", "not-semver"] {
        let pack_json = json!({
            "name": "bad-ver",
            "version": bad_ver,
            "rules": []
        })
        .to_string();
        let err = HarnessPack::from_json_str(&pack_json).expect_err("must reject bad major");
        assert!(
            matches!(err, SpoliaError::InvalidConfig(_)),
            "{bad_ver}: {err:?}"
        );
    }

    let unknown_rule_field = json!({
        "name": "unknown-rule-key",
        "version": "1.0.0",
        "rules": [{
            "kind": "xml_section_block",
            "name": "r1",
            "scopes": ["system"],
            "tags": ["foo"],
            "category": "system",
            "badge": "test",
            "typo_field": 123
        }]
    })
    .to_string();
    let err = HarnessPack::from_json_str(&unknown_rule_field).expect_err("unknown rule field");
    assert!(
        matches!(err, SpoliaError::InvalidHarnessJson(_)),
        "got {err:?}"
    );
}

#[test]
fn gemini_completion_tokens_sums_candidates_and_thoughts_without_double_adding_fallback() {
    let engine = Engine::new().expect("default engine");
    let body = json!({
        "contents": [{"role": "user", "parts": [{"text": "Explain prefix caching."}]}]
    })
    .to_string();

    let both = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-both".into(),
            model_name: "gemini-2.5-pro".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
            usage: Some(json!({
                "promptTokenCount": 1000,
                "candidatesTokenCount": 200,
                "thoughtsTokenCount": 300,
                "totalTokenCount": 1500
            })),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    assert_eq!(both.summary.completion_tokens, Some(500));
    assert_eq!(both.summary.reasoning_tokens, Some(300));

    let thought_only = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-thought-only".into(),
            model_name: "gemini-2.5-flash".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-flash:generateContent".into()),
            usage: Some(json!({
                "promptTokenCount": 400,
                "candidatesTokenCount": 0,
                "thoughtsTokenCount": 130,
                "totalTokenCount": 530
            })),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    assert_eq!(thought_only.summary.completion_tokens, Some(130));
    assert_eq!(thought_only.summary.reasoning_tokens, Some(130));

    let total_fallback = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "gem-fallback".into(),
            model_name: "gemini-2.5-pro".into(),
            request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
            usage: Some(json!({
                "promptTokenCount": 1000,
                "thoughtsTokenCount": 300,
                "totalTokenCount": 1500
            })),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    assert_eq!(total_fallback.summary.completion_tokens, Some(500));
    assert_eq!(total_fallback.summary.reasoning_tokens, Some(300));
}

#[test]
fn inline_pdf_document_slots_roundtrip_and_anchor_budget_across_all_protocols() {
    let engine = Engine::new().expect("default engine");
    let pdf_bytes = b"%PDF-1.7 contract fixture payload";
    let pdf_b64 = BASE64_STANDARD.encode(pdf_bytes);
    let pdf_uri = format!("data:application/pdf;base64,{pdf_b64}");

    let cases = [
        (
            "openai-chat-pdf",
            "gpt-4o",
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read PDF."},
                        {"type": "file", "file": {"filename": "spec.pdf", "file_data": pdf_uri}}
                    ]
                }]
            }),
            None,
        ),
        (
            "anthropic-pdf",
            "claude-sonnet-4-5",
            "/v1/messages",
            json!({
                "model": "claude-sonnet-4-5",
                "max_tokens": 512,
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "document",
                        "title": "spec.pdf",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}
                    }]
                }]
            }),
            None,
        ),
        (
            "gemini-pdf-anchored",
            "gemini-2.5-pro",
            "/v1beta/models/gemini-2.5-pro:generateContent",
            json!({
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"text": "Summarize PDF."},
                        {"inlineData": {"mimeType": "application/pdf", "data": pdf_b64}}
                    ]
                }]
            }),
            Some(json!({
                "promptTokenCount": 2500,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 500},
                    {"modality": "DOCUMENT", "tokenCount": 2000}
                ]
            })),
        ),
    ];

    for (req_id, model, endpoint, payload, usage) in cases {
        let body = payload.to_string();
        let report = engine.analyze_with_body(
            &AnalysisInput {
                request_id: req_id.into(),
                model_name: model.into(),
                request_endpoint: Some(endpoint.into()),
                usage: usage.clone(),
                ..AnalysisInput::default()
            },
            Some(&body),
        );
        assert!(report.supported, "{req_id} must be supported");
        let doc_media: Vec<_> = report
            .items
            .iter()
            .flat_map(|it| it.media.iter())
            .filter(|m| m.media_type == MediaType::Document)
            .collect();
        assert_eq!(doc_media.len(), 1, "{req_id} must emit 1 Document media");
        assert_eq!(doc_media[0].slot, Some(0), "{req_id} document slot");
        assert_eq!(doc_media[0].mime_type.as_deref(), Some("application/pdf"));
        assert_eq!(doc_media[0].size_bytes, Some(pdf_bytes.len()));

        let bin = engine.extract_media_binary(MediaBinaryRequest {
            request_body: Some(&body),
            slot: 0,
            request_endpoint: Some(endpoint),
        });
        assert_eq!(bin.status, MediaBinaryStatus::Ok, "{req_id} binary status");
        let resolved = bin.media.expect("resolved pdf binary");
        assert_eq!(resolved.media_type, MediaType::Document);
        assert_eq!(resolved.mime_type, "application/pdf");
        assert_eq!(resolved.data, pdf_bytes);

        if usage.is_some() {
            assert_eq!(report.summary.prompt_tokens, 2500);
            let total_media: u64 = report.items.iter().map(|it| it.media_tokens).sum();
            assert_eq!(
                total_media, 2000,
                "DOCUMENT budget anchored without doubling"
            );
        }
    }
}

#[test]
fn merged_span_provenance_order_indices_and_segmented_file_read_precision() {
    let engine = Engine::new().expect("default engine");
    let body = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "Inspect lib.rs slices and run tests."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c_sed1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"sed -n '1,20p' src/lib.rs\"}"}},
                    {"id": "c_sed2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"sed -n '21,40p' src/lib.rs\"}"}},
                    {"id": "c_dup1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}},
                    {"id": "c_dup2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}},
                    {"id": "c_err1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo test\"}"}},
                    {"id": "c_err2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo test\"}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "c_sed1", "content": "pub mod alpha;\npub mod beta;\n"},
            {"role": "tool", "tool_call_id": "c_sed2", "content": "pub mod gamma;\npub mod delta;\n"},
            {"role": "tool", "tool_call_id": "c_dup1", "content": "[package]\nname = \"spolia\"\nversion = \"0.1.0\"\n"},
            {"role": "tool", "tool_call_id": "c_dup2", "content": "[package]\nname = \"spolia\"\nversion = \"0.1.0\"\n"},
            {"role": "tool", "tool_call_id": "c_err1", "content": "error[E0425]: cannot find value `x` in this scope\nExit code: 1"},
            {"role": "tool", "tool_call_id": "c_err2", "content": "error[E0425]: cannot find value `y` in this scope\nExit code: 1"}
        ]
    })
    .to_string();

    let report = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "spans-and-redundancy".into(),
            model_name: "gpt-4o".into(),
            request_endpoint: Some("/v1/chat/completions".into()),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    let bash_item = report
        .items
        .iter()
        .find(|it| it.category == ContextCategory::ToolResult && it.title == "bash")
        .expect("merged bash tool result");
    assert_eq!(bash_item.spans.len(), 2);
    assert_eq!(bash_item.spans[0].tool_call_ids, vec!["c_err1".to_string()]);
    assert_eq!(bash_item.spans[1].tool_call_ids, vec!["c_err2".to_string()]);
    assert_eq!(bash_item.spans[0].is_error, Some(true));
    assert_eq!(bash_item.spans[1].is_error, Some(true));
    assert!(bash_item.spans[0].char_count > 0 && bash_item.spans[1].char_count > 0);

    let insights = report.insights.as_ref().expect("insights");
    assert_eq!(insights.tools.error_streaks.len(), 1);
    assert_eq!(insights.tools.error_streaks[0].order_indices.len(), 2);
    assert_eq!(
        insights.tools.error_streaks[0].order_indices,
        vec![
            bash_item.spans[0].order_index,
            bash_item.spans[1].order_index
        ]
    );

    assert!(
        !insights
            .redundancy
            .duplicate_groups
            .iter()
            .any(|g| g.label.contains("lib.rs")),
        "distinct slices of src/lib.rs must not flag RepeatedFileRead"
    );
    let dup_cargo = insights
        .redundancy
        .duplicate_groups
        .iter()
        .find(|g| g.kind == DuplicateKind::RepeatedFileRead && g.label == "Cargo.toml")
        .expect("identical re-read of Cargo.toml flagged");
    assert_eq!(dup_cargo.order_indices.len(), 2);
}

#[test]
fn redacted_debug_and_media_url_policies_protect_secrets() {
    let secret = "sk-live-SUPER-SECRET-PROMPT-TOKEN";
    let input = AnalysisInput {
        request_id: "privacy-check".into(),
        model_name: "gpt-4o".into(),
        request_body: Some(secret.to_string()),
        ..AnalysisInput::default()
    };
    let input_dbg = format!("{input:?}");
    assert!(!input_dbg.contains(secret));
    assert!(input_dbg.contains("<redacted:"));

    let pdf_b64 = BASE64_STANDARD.encode(b"%PDF-1.7-SENSITIVE-BYTES");
    let media_body = json!({
        "model": "gpt-4o",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://cdn.example.com/img.png?sig=TOPSECRET#frag"}},
                {"type": "file", "file": {"filename": "secret.pdf", "file_data": format!("data:application/pdf;base64,{pdf_b64}")}}
            ]
        }]
    })
    .to_string();

    let default_engine = Engine::new().expect("default engine");
    assert_eq!(default_engine.media_url_policy(), MediaUrlPolicy::Preserve);
    assert_eq!(
        default_engine.max_media_url_chars(),
        Some(DEFAULT_MAX_MEDIA_URL_CHARS)
    );
    let bin = default_engine
        .extract_media_binary(MediaBinaryRequest {
            request_body: Some(&media_body),
            slot: 0,
            request_endpoint: Some("/v1/chat/completions"),
        })
        .media
        .expect("binary");
    let bin_dbg = format!("{bin:?}");
    assert!(!bin_dbg.contains("SENSITIVE"));
    assert!(bin_dbg.contains("bytes>"));

    let stripped = Engine::builder()
        .media_url_policy(MediaUrlPolicy::StripQuery)
        .build()
        .expect("strip query")
        .analyze_with_body(&input, Some(&media_body));
    let url_strip = stripped.items[0].media[0].url.as_deref();
    assert_eq!(url_strip, Some("https://cdn.example.com/img.png"));

    let redacted = Engine::builder()
        .media_url_policy(MediaUrlPolicy::Redact)
        .build()
        .expect("redact")
        .analyze_with_body(&input, Some(&media_body));
    assert_eq!(redacted.items[0].media[0].url, None);

    let capped = Engine::builder()
        .media_url_policy(MediaUrlPolicy::Preserve)
        .max_media_url_chars(Some(20))
        .build()
        .expect("cap")
        .analyze_with_body(&input, Some(&media_body));
    assert_eq!(capped.items[0].media[0].url, None);
}

#[test]
fn merged_content_truncation_caps_buffer_allocation_and_preserves_char_count() {
    let limit = 128usize;
    let engine = Engine::builder()
        .max_content_chars(Some(limit))
        .build()
        .expect("capped engine");
    let mut tool_calls = Vec::new();
    let mut messages = vec![json!({"role": "user", "content": "Run batch."})];
    let payload_chunk = "A".repeat(4_000);
    for i in 0..20 {
        tool_calls.push(json!({
            "id": format!("c_{i}"),
            "type": "function",
            "function": {"name": "bash", "arguments": "{\"command\":\"echo ok\"}"}
        }));
    }
    messages.push(json!({"role": "assistant", "content": "", "tool_calls": tool_calls}));
    for i in 0..20 {
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("c_{i}"),
            "content": payload_chunk
        }));
    }
    let body = json!({"model": "gpt-4o", "messages": messages}).to_string();
    let report = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "bounded-truncation".into(),
            model_name: "gpt-4o".into(),
            request_endpoint: Some("/v1/chat/completions".into()),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    let bash = report
        .items
        .iter()
        .find(|it| it.category == ContextCategory::ToolResult && it.title == "bash")
        .expect("merged bash item");
    assert!(bash.content_truncated);
    assert_eq!(bash.content.chars().count(), limit);
    assert!(bash.char_count > 80_000);
    assert!(
        bash.content.capacity() <= limit * 4 + 4096,
        "unexpectedly large backing capacity: {}",
        bash.content.capacity()
    );
}

#[test]
fn bedrock_openrouter_vertex_model_slugs_and_qwen_fallback_measurement() {
    assert_eq!(
        VisionRegistry::normalize_model_slug("us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
        "claude-sonnet-4-5-20250929"
    );
    assert_eq!(
        VisionRegistry::normalize_model_slug("us.deepseek.r1-v1:0"),
        "deepseek-r1"
    );
    assert_eq!(
        VisionRegistry::normalize_model_slug("openai/gpt-4.1:free"),
        "gpt-4.1"
    );
    assert_eq!(
        VisionRegistry::normalize_model_slug("deepseek/deepseek-v3"),
        "deepseek-v3"
    );
    assert_eq!(
        VisionRegistry::normalize_model_slug("deepseek/deepseek-v3:free"),
        "deepseek-v3"
    );

    let reg = VisionRegistry::default_builtin();
    let bedrock_claude = reg.estimate(
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        None,
        Some((2000, 2000)),
        None,
        None,
    );
    assert!(bedrock_claude.is_measured);
    assert_eq!(bedrock_claude.tokens, 3279);

    let openrouter_gpt = reg.estimate(
        "openai/gpt-4.1:free",
        Some("auto"),
        Some((800, 500)),
        None,
        None,
    );
    assert!(openrouter_gpt.is_measured);

    let unknown_fallback = reg.estimate(
        "vendor/unknown-vision-model",
        Some("auto"),
        Some((1024, 1024)),
        None,
        None,
    );
    assert!(!unknown_fallback.is_measured);

    let qwen_measured = reg.estimate(
        "qwen/qwen2.5-vl-72b-instruct:free",
        Some("auto"),
        Some((1024, 1024)),
        None,
        None,
    );
    assert!(qwen_measured.is_measured);
}
