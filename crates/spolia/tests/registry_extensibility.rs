//! Integration tests verifying zero-core-edit protocol, harness, usage, and vision extensibility.
//!
//! Proves external protocols, JSON harness packs, usage dialects, and vision policies plug in with zero core edits.

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde_json::{Value, json};
use spolia::protocols::extensions::{
    PROTOCOL_EXTENSION_DESCRIPTORS, PreExtractedMessage, ProtocolFamily,
    SystemMessageExtractOptions, WireRole, extract_system_message_chunks, normalize_endpoint_path,
};
use spolia::registry::vision::VisionEstimateRequest;
use spolia::{
    AnalysisInput, ContextCategory, CountingMode, DetectContext, Engine, ExtractContext,
    ExtractedChunk, ExtractedMedia, ExtractedProtocolPayload, JsonObject, Locale,
    MediaBinaryRequest, MediaBinaryStatus, MediaSlotCounter, MediaType, ModalityWeights,
    NormalizedUsage, ProtocolDetection, SpoliaError, UsageDialect, ValidatedMediaSource,
    VisionEstimate, VisionPricingPolicy, WireProtocol, sanitize_media_source,
};

struct AnthropicMessagesProtocol;

impl WireProtocol for AnthropicMessagesProtocol {
    fn id(&self) -> &'static str {
        "anthropic_messages"
    }

    fn priority(&self) -> i32 {
        200
    }

    fn supports_capability(&self, normalized_capability: &str) -> bool {
        matches!(
            normalized_capability,
            "chat" | "messages" | "anthropic_messages"
        )
    }

    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection {
        let path = normalize_endpoint_path(ctx.request_endpoint);
        let is_messages_endpoint = path.ends_with("/v1/messages") || path.ends_with("/messages");
        let has_anthropic_shape = ctx.payload.contains_key("anthropic_version")
            || (ctx.payload.contains_key("system")
                && ctx.payload.get("messages").is_some_and(Value::is_array));
        if is_messages_endpoint || has_anthropic_shape {
            ProtocolDetection::Matched
        } else {
            ProtocolDetection::NoMatch
        }
    }

    fn extract(&self, root: &JsonObject, ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        let mut chunks: Vec<ExtractedChunk> = Vec::new();
        let mut order = 0usize;
        let mut slot_counter = MediaSlotCounter::new();

        if let Some(sys_str) = root.get("system").and_then(Value::as_str) {
            let pre = PreExtractedMessage {
                msg_idx: 0,
                role: WireRole::System,
                content: sys_str.into(),
                ..PreExtractedMessage::default()
            };
            let (sys_chunks, next_order, _) = extract_system_message_chunks(
                &pre,
                SystemMessageExtractOptions {
                    system_seq: 1,
                    fallback_subtitle: None,
                    fallback_badge: Some("system"),
                    order,
                    is_leading_prefix: true,
                },
                ctx,
            );
            order = next_order;
            chunks.extend(sys_chunks);
        }

        if let Some(messages) = root.get("messages").and_then(Value::as_array) {
            for (idx, msg_val) in messages.iter().enumerate() {
                let Some(msg) = msg_val.as_object() else {
                    continue;
                };
                let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
                let mut text_parts = Vec::new();
                let mut media = Vec::new();
                let mut weights = ModalityWeights::default();

                match msg.get("content") {
                    Some(Value::String(s)) => text_parts.push(s.clone()),
                    Some(Value::Array(blocks)) => {
                        for block in blocks {
                            let Some(obj) = block.as_object() else {
                                continue;
                            };
                            match obj.get("type").and_then(Value::as_str) {
                                Some("text") => {
                                    if let Some(t) = obj.get("text").and_then(Value::as_str) {
                                        text_parts.push(t.to_string());
                                    }
                                }
                                Some("image") => {
                                    if let Some(src) = obj.get("source").and_then(Value::as_object)
                                        && let Some(data) = src.get("data").and_then(Value::as_str)
                                    {
                                        let mime = src.get("media_type").and_then(Value::as_str);
                                        let validated =
                                            sanitize_media_source(data, MediaType::Image, mime);
                                        if validated.is_inline_binary() {
                                            let slot = slot_counter.allocate();
                                            let est = ctx.vision_registry.estimate(
                                                ctx.fallback_model_name,
                                                None,
                                                None,
                                                None,
                                                None,
                                            );
                                            weights.image += est.tokens;
                                            let mut em = ExtractedMedia::new(MediaType::Image);
                                            em.url = validated.preview_url;
                                            em.mime_type = validated.mime_type;
                                            em.size_bytes = validated.size_bytes;
                                            em.slot = Some(slot);
                                            media.push(em);
                                            text_parts.push("[Image #1]".to_string());
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }

                let body = text_parts.join("\n");
                let raw_tokens = ctx.tokenizer.count_tokens(&body) + weights.total() + 4;
                chunks.push(ExtractedChunk {
                    category: ContextCategory::Message,
                    title: format!("Message #{} · {role}", idx + 1),
                    subtitle: Some(format!("messages[{idx}]")),
                    badge: Some(role.to_string()),
                    content: body.into(),
                    raw_tokens,
                    order_index: order,
                    merge_key: None,
                    source_ref: None,
                    unit_count: 1,
                    modality_weights: weights,
                    media,
                    tool_call_ids: Vec::new(),
                    is_leading_prefix: false,
                    ..ExtractedChunk::default()
                });
                order += 1;
            }
        }

        ExtractedProtocolPayload {
            chunks,
            held_history_ref: None,
            ..ExtractedProtocolPayload::default()
        }
    }

    fn visit_inline_media<'a>(
        &self,
        root: &'a JsonObject,
        _include_preview: bool,
        visitor: &mut dyn FnMut(ValidatedMediaSource<'a>) -> std::ops::ControlFlow<()>,
    ) -> std::ops::ControlFlow<()> {
        let Some(messages) = root.get("messages").and_then(Value::as_array) else {
            return std::ops::ControlFlow::Continue(());
        };
        for msg_val in messages {
            let Some(blocks) = msg_val
                .as_object()
                .and_then(|m| m.get("content"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            for block in blocks {
                let Some(obj) = block.as_object() else {
                    continue;
                };
                if obj.get("type").and_then(Value::as_str) == Some("image")
                    && let Some(src) = obj.get("source").and_then(Value::as_object)
                    && let Some(data) = src.get("data").and_then(Value::as_str)
                {
                    let mime = src.get("media_type").and_then(Value::as_str);
                    let validated = sanitize_media_source(data, MediaType::Image, mime);
                    if validated.is_inline_binary() {
                        visitor(validated)?;
                    }
                }
            }
        }
        std::ops::ControlFlow::Continue(())
    }
}

struct CustomVendorUsageDialect;

impl UsageDialect for CustomVendorUsageDialect {
    fn id(&self) -> &'static str {
        "custom_vendor_usage"
    }

    fn priority(&self) -> i32 {
        100
    }

    fn try_normalize(&self, input: &AnalysisInput) -> Option<NormalizedUsage> {
        let obj = input.usage.as_ref()?.as_object()?;
        let vendor_in = obj.get("vendor_input_units")?.as_u64()?;
        let vendor_cached = obj
            .get("vendor_cached_units")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Some(NormalizedUsage {
            upstream_prompt_tokens: Some(vendor_in),
            completion_tokens: obj.get("vendor_output_units").and_then(Value::as_u64),
            cache_read_tokens: vendor_cached,
            cache_write_tokens: 0,
            reasoning_tokens: None,
            multimodal_tokens: None,
            prompt_adjusted: false,
        })
    }
}

struct CustomVisionPolicy;

impl VisionPricingPolicy for CustomVisionPolicy {
    fn id(&self) -> &'static str {
        "custom_claude_vision"
    }

    fn priority(&self) -> i32 {
        500
    }

    fn matches_model(&self, normalized_slug: &str) -> bool {
        normalized_slug.contains("custom-vision-v9")
    }

    fn estimate_tokens(&self, _req: &VisionEstimateRequest<'_>) -> VisionEstimate {
        VisionEstimate {
            tokens: 777,
            is_measured: true,
        }
    }
}

#[test]
fn protocol_extension_descriptors_cover_deepseek_and_qwen() {
    let families: Vec<ProtocolFamily> = PROTOCOL_EXTENSION_DESCRIPTORS
        .iter()
        .map(|d| d.family)
        .collect();
    assert_eq!(
        families,
        vec![ProtocolFamily::DeepSeekNative, ProtocolFamily::QwenNative]
    );
}

#[test]
fn zero_core_edit_extension_supports_custom_protocol_harness_usage_and_vision() {
    let custom_pack_json = r#"{
      "name": "acme-agent-pack",
      "version": "1.0.0",
      "rules": [
        {
          "kind": "xml_section_block",
          "name": "acme_policy",
          "scopes": ["system"],
          "tags": ["acme_policy"],
          "category": "system",
          "badge": "policy",
          "default_title": "Acme Policy Block"
        }
      ]
    }"#;

    let engine = Engine::builder()
        .locale(Locale::En)
        .with_protocol(Arc::new(AnthropicMessagesProtocol))
        .with_harness_pack_json(custom_pack_json)
        .expect("custom JSON harness pack compiles")
        .with_usage_dialect(Arc::new(CustomVendorUsageDialect))
        .with_vision_policy(Arc::new(CustomVisionPolicy))
        .build()
        .expect("extended engine builds");

    assert_eq!(engine.protocol_ids()[0], "anthropic_messages");

    let png_b64 = "iVBORw0KGgoAAAANSUhEUgAABAAAAAQACAIAAAAAAAAAAAAAAElFTkQAAAAA";
    let body = json!({
        "model": "custom-vision-v9",
        "anthropic_version": "2023-06-01",
        "system": "Base instructions.\n<acme_policy>Never leak secrets.</acme_policy>",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this diagram."},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": png_b64
                        }
                    }
                ]
            }
        ]
    });
    let body_str = serde_json::to_string(&body).expect("serialize body");

    let report = engine.analyze(&AnalysisInput {
        request_id: "req-ext-1".to_string(),
        model_name: "custom-vision-v9".to_string(),
        capability: Some("anthropic_messages".to_string()),
        request_endpoint: Some("/v1/messages".to_string()),
        usage: Some(json!({
            "vendor_input_units": 1000,
            "vendor_cached_units": 250,
            "vendor_output_units": 80
        })),
        request_body: Some(body_str.clone()),
        ..AnalysisInput::default()
    });

    assert!(report.supported);
    assert_eq!(report.meta.counting_mode, CountingMode::Calibrated);
    assert_eq!(report.summary.prompt_tokens, 1000);
    assert_eq!(report.summary.cache_read_tokens, 250);
    assert_eq!(report.summary.completion_tokens, Some(80));
    assert_eq!(report.items.iter().map(|i| i.tokens).sum::<u64>(), 1000);
    assert!(
        report.items.iter().any(
            |item| item.title == "Acme Policy Block" && item.badge.as_deref() == Some("policy")
        )
    );

    let msg_item = report
        .items
        .iter()
        .find(|item| item.category == ContextCategory::Message)
        .expect("message item present");
    // Custom vision policy weighted image at 777 tokens -> majority of 1000 calibrated budget.
    assert!(msg_item.tokens > 850);
    assert_eq!(msg_item.media.len(), 1);
    assert_eq!(msg_item.media[0].slot, Some(0));

    let media_outcome = engine.extract_media_binary(MediaBinaryRequest {
        request_body: Some(&body_str),
        slot: 0,
        request_endpoint: Some("/v1/messages"),
    });
    assert_eq!(media_outcome.status, MediaBinaryStatus::Ok);
    let media = media_outcome.media.expect("decoded inline image");
    assert_eq!(media.slot, 0);
    assert_eq!(media.mime_type, "image/png");
    assert_eq!(media.data.len(), 45);
}

#[test]
fn external_harness_pack_caps_recursive_xml_depth_validates_tags_and_bounds_regex_size() {
    let rec_pack = json!({
        "name": "nested-box-pack",
        "rules": [{
            "kind": "recursive_container_xml", "name": "nested_box",
            "scopes": ["system", "user", "nested"], "tags": ["box"],
            "remainder_title": "Box Remainder"
        }]
    })
    .to_string();
    let engine = Engine::builder()
        .with_harness_pack_json(&rec_pack)
        .expect("pack")
        .build()
        .expect("compile");
    let mut nested = String::from("innermost payload text");
    for _ in 0..256 {
        nested = format!("<box>{nested}</box>");
    }
    let body =
        json!({"model": "gpt-4o", "messages": [{"role": "user", "content": nested}]}).to_string();
    let report = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "harness-recursive-depth".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&body),
    );
    assert!(report.supported);
    let item_sum: u64 = report.items.iter().map(|it| it.tokens).sum();
    assert_eq!(report.summary.prompt_tokens, item_sum);

    let long_tag = "x".repeat(129);
    for bad_tag in ["", "bad tag", "a|b", "1bad", long_tag.as_str()] {
        let pack = json!({
            "name": "bad-tag-pack",
            "rules": [{"kind": "xml_section_block", "name": "bad_tag_rule", "scopes": ["system"],
                       "tags": [bad_tag], "category": "system", "badge": "test"}]
        })
        .to_string();
        let err = Engine::builder()
            .with_harness_pack_json(&pack)
            .expect("json")
            .build()
            .expect_err("bad tag");
        assert!(matches!(err, SpoliaError::InvalidConfig(_)), "got {err:?}");
    }
    let too_many_tags: Vec<String> = (0..129).map(|i| format!("tag_{i}")).collect();
    let many_pack = json!({
        "name": "too-many-tags",
        "rules": [{"kind": "xml_section_block", "name": "many_tags_rule", "scopes": ["system"],
                   "tags": too_many_tags, "category": "system", "badge": "test"}]
    })
    .to_string();
    let err = Engine::builder()
        .with_harness_pack_json(&many_pack)
        .expect("json")
        .build()
        .expect_err(">128 tags");
    assert!(matches!(err, SpoliaError::InvalidConfig(_)), "got {err:?}");

    let huge_re_pack = json!({
        "name": "huge-regex-pack",
        "rules": [{"kind": "lead_paragraph_block", "name": "huge_re_rule", "scopes": ["system"],
                   "lead_pattern": "a{1000}{1000}", "category": "system", "title": "Huge", "badge": "test"}]
    })
    .to_string();
    let err = Engine::builder()
        .with_harness_pack_json(&huge_re_pack)
        .expect("json")
        .build()
        .expect_err("huge re");
    assert!(
        matches!(err, SpoliaError::InvalidHarnessRegex { .. }),
        "got {err:?}"
    );

    let unknown_field_pack = json!({
        "name": "unknown-field-pack",
        "unexpected_extra_key": true,
        "rules": []
    })
    .to_string();
    let unknown_err = Engine::builder()
        .with_harness_pack_json(&unknown_field_pack)
        .expect_err("unknown HarnessPack field must fail deserialization");
    assert!(
        matches!(unknown_err, SpoliaError::InvalidHarnessJson(_)),
        "got {unknown_err:?}"
    );

    let bad_major_pack = json!({
        "name": "future-major-pack",
        "version": "2.0.0",
        "rules": []
    })
    .to_string();
    let major_err = Engine::builder()
        .with_harness_pack_json(&bad_major_pack)
        .expect_err("unsupported major version 2.0.0 must be rejected");
    assert!(
        matches!(major_err, SpoliaError::InvalidConfig(_)),
        "got {major_err:?}"
    );
}

#[test]
fn harness_disabling_prepended_packs_anchor_scopes_and_semantic_validation() {
    let meta = |id: &str| AnalysisInput {
        request_id: id.into(),
        model_name: "gpt-4o".into(),
        ..AnalysisInput::default()
    };

    // 1. Disabling single built-in rule keeps siblings active.
    let disabled_eng = Engine::builder()
        .disable_harness_rule("xml_injected_files")
        .build()
        .expect("disable rule engine");
    let body = r#"{"model":"gpt-4o","messages":[{"role":"user","content":"<file path=\"a.rs\">fn a(){}</file>\n<system-reminder>keep</system-reminder>"}]}"#;
    let rep = disabled_eng.analyze_with_body(&meta("dis-1"), Some(body));
    assert!(!rep.items.iter().any(|i| i.title == "a.rs"));
    assert!(
        rep.items
            .iter()
            .any(|i| i.rule_id.as_deref() == Some("system_reminder_wrapper"))
    );

    // 2. Prepend overrides first-come built-ins, while JSON disabled_rules strips specific anchors.
    let custom_pack = r#"{"name":"override-skills","disabled_rules":["codex_agents_for"],"rules":[{"kind":"xml_section_block","name":"custom_skills_override","scopes":["system","user"],"tags":["available_skills"],"category":"system","badge":"custom_skills","default_title":"Custom Skills Override"}]}"#;
    let prepended = Engine::builder()
        .prepend_harness_pack_json(custom_pack)
        .expect("pack")
        .build()
        .expect("prepended engine");
    let override_body = r##"{"model":"gpt-4o","messages":[{"role":"system","content":"<available_skills>s1</available_skills>"},{"role":"user","content":"# AGENTS.md instructions for /repo\n<INSTRUCTIONS>ignored</INSTRUCTIONS>\n\n--- Context from: README.md ---\ndoc\n--- End of Context from: README.md ---"}]}"##;
    let rep_pre = prepended.analyze_with_body(&meta("pre-1"), Some(override_body));
    assert!(rep_pre.items.iter().any(
        |i| i.title == "Custom Skills Override" && i.badge.as_deref() == Some("custom_skills")
    ));
    assert!(!rep_pre.items.iter().any(|i| i.title == "AGENTS.md"));
    assert!(rep_pre.items.iter().any(|i| i.title == "README.md"));

    // 3. Per-anchor scope hygiene: bare user prose stays plain, while Codex/Gemini/Nested split.
    let default_eng = Engine::new().expect("default");
    let scope_body = r##"{"model":"gpt-4o","messages":[{"role":"user","content":"Contents of notes (draft):\nplain prose\n\nInstructions from: Alice\nhello\n\nBase directory for this skill: /tmp/not-a-skill\nplain text\n\n<system-reminder>\nContents of /repo/CLAUDE.md (project):\nreal rule\n</system-reminder>\n\n# AGENTS.md instructions for /repo\n<INSTRUCTIONS>codex rule</INSTRUCTIONS>\n\n--- Context from: GUIDE.md ---\ngemini doc\n--- End of Context from: GUIDE.md ---"}]}"##;
    let rep_scope = default_eng.analyze_with_body(&meta("scope-1"), Some(scope_body));
    for prose in ["notes", "Alice", "not-a-skill"] {
        assert!(!rep_scope.items.iter().any(|i| i.title == prose));
    }
    for expected in ["CLAUDE.md", "AGENTS.md", "GUIDE.md"] {
        assert!(
            rep_scope.items.iter().any(|i| i.title == expected),
            "missing {expected}"
        );
    }

    // 4. Split >1 MiB chunk re-hashing matches 1-thread vs 4-thread in Full and SummaryOnly.
    let big_body = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":"<system-reminder>hi</system-reminder>\n{}"}}]}}"#,
        "log line 1234567890\\n".repeat(65_000)
    );
    let e1 = Engine::builder().bpe_max_threads(1).build().expect("e1");
    let e4 = Engine::builder().bpe_max_threads(4).build().expect("e4");
    let big_meta = meta("big-hash");
    let (r1, r4, s4) = (
        e1.analyze_with_body(&big_meta, Some(&big_body)),
        e4.analyze_with_body(&big_meta, Some(&big_body)),
        e4.analyze_summary_with_body(&big_meta, Some(&big_body)),
    );
    assert_eq!(r1.items.len(), r4.items.len());
    for ((a, b), c) in r1.items.iter().zip(&r4.items).zip(&s4.items) {
        assert_eq!(
            (&a.content_hash, a.char_count, a.tokens),
            (&b.content_hash, b.char_count, b.tokens)
        );
        assert_eq!(
            (&a.content_hash, a.char_count, a.tokens),
            (&c.content_hash, c.char_count, c.tokens)
        );
    }

    // 5. Compile-time semantic validation rejects bad levels, empty sets, and missing captures.
    let invalid_packs = [
        r#"{"name":"p","rules":[{"kind":"heading_file_container","name":"h","scopes":["system"],"container_level":0,"heading_pattern":"^#","child_level":2}]}"#,
        r#"{"name":"p","rules":[{"kind":"heading_file_container","name":"h","scopes":["system"],"container_level":1,"heading_pattern":"^#","child_level":4}]}"#,
        r#"{"name":"p","rules":[{"kind":"heading_file_container","name":"h","scopes":["system"],"container_level":1,"heading_pattern":"^#","child_level":2,"stop_heading_patterns":[[4,"^####"]]}]}"#,
        r#"{"name":"p","rules":[{"kind":"markdown_section_block","name":"m","scopes":["system"],"section_patterns":[],"category":"system"}]}"#,
        r#"{"name":"p","rules":[{"kind":"markdown_section_block","name":"m","scopes":["system"],"section_patterns":[[1,"^#"]],"section_harnesses":["a","b"],"category":"system"}]}"#,
        r#"{"name":"p","rules":[{"kind":"markdown_section_block","name":"m","scopes":["system"],"section_patterns":[[4,"^####"]],"category":"system"}]}"#,
        r#"{"name":"p","dynamic_boundaries":[{"name":"d","scopes":["system"],"level":4,"heading_pattern":"^####","title":"Dyn"}]}"#,
        r#"{"name":"p","rules":[{"kind":"lead_paragraph_block","name":"l","scopes":[],"lead_pattern":"^Hi","category":"system","title":"T","badge":"b"}]}"#,
        r#"{"name":"p","rules":[{"kind":"prefix_header_files","name":"pf","scopes":["system"],"anchors":[]}]}"#,
        r#"{"name":"p","rules":[{"kind":"prefix_header_files","name":"pf","scopes":["system"],"anchors":[{"name":"a1","pattern":"^File: foo"}]}]}"#,
        r#"{"name":"p","rules":[{"kind":"prefix_header_files","name":"pf","scopes":["system"],"anchors":[{"name":"a1","pattern":"^File: (\\S+)","path_mode":"dir_group2_file_group1"}]}]}"#,
        r#"{"name":"p","rules":[{"kind":"xml_path_block","name":"xp","scopes":["system"],"tags":["f"],"path_attr_pattern":"path=foo"}]}"#,
        r#"{"name":"p","rules":[{"kind":"xml_section_block","name":"xs","scopes":["system"],"tags":["f"],"category":"system","badge":"b","title_attr_pattern":"name=foo"}]}"#,
        r#"{"name":"p","rules":[{"kind":"xml_section_block","name":"xs","scopes":["system"],"tags":["f"],"category":"system","badge":"b","inner_title_pattern":"<n>foo</n>"}]}"#,
        r#"{"name":"p","rules":[{"kind":"xml_section_block","name":"xs","scopes":["system"],"tags":["f"],"category":"system","badge":"b","tag_harnesses":{"other":"v"}}]}"#,
        r#"{"name":"p","disabled_rules":["  "],"rules":[]}"#,
    ];
    for (idx, bad) in invalid_packs.iter().enumerate() {
        let err = Engine::builder()
            .with_harness_pack_json(bad)
            .expect("json")
            .build()
            .expect_err("invalid");
        assert!(
            matches!(err, SpoliaError::InvalidConfig(_)),
            "case {idx}: {err:?}"
        );
    }
    assert!(matches!(
        Engine::builder().disable_harness_rule("  ").build(),
        Err(SpoliaError::InvalidConfig(_))
    ));
}
