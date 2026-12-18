//! End-to-end integration tests for `spolia` Agent Profiler (`schema_version = 1`).
//!
//! Covers report metadata, `RequestConfig`, vendor vs generic harness attribution, recursive
//! outer/inner harness provenance, all four `insights` panels, calibration edge cases, and builder options.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Value, json};
use spolia::{
    AnalysisInput, CacheStatus, ContextCategory, CountingMode, DuplicateKind, Engine,
    FallbackTokenizer, Locale, OriginRole, SCHEMA_VERSION, VolatileSignalKind,
};

#[test]
fn schema_v1_tags_degraded_reports_and_custom_tokenizer_name() {
    let engine = Engine::new().expect("default engine");
    let mut tags = BTreeMap::new();
    tags.insert("env".to_string(), "prod".to_string());
    tags.insert("trace_id".to_string(), "tr-98a1".to_string());

    let missing = engine.analyze(&AnalysisInput {
        request_id: "req-missing".into(),
        model_name: "gpt-4o".into(),
        tags: tags.clone(),
        ..AnalysisInput::default()
    });
    assert_eq!(SCHEMA_VERSION, 1);
    assert_eq!(missing.schema_version, SCHEMA_VERSION);
    assert_eq!(missing.meta.counting_mode, CountingMode::PayloadMissing);
    assert_eq!(missing.meta.tags, tags);
    assert_eq!(missing.meta.protocol, None);
    assert!(missing.meta.detected_harnesses.is_empty());
    assert_eq!(missing.meta.tokenizer, "o200k_base");
    assert_eq!(missing.meta.calibration_factor, None);
    assert!(missing.request_config.is_none());
    assert!(missing.insights.is_none());

    let empty_tags_rep = engine.analyze(&AnalysisInput {
        request_id: "req-no-tags".into(),
        model_name: "gpt-4o".into(),
        request_body: Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#.into()),
        ..AnalysisInput::default()
    });
    let serialized: Value = serde_json::to_value(&empty_tags_rep).expect("serialize");
    assert!(serialized["meta"].get("tags").is_none());
    assert_eq!(
        empty_tags_rep.meta.protocol.as_deref(),
        Some("openai_chat_completions")
    );

    let fb_engine = Engine::builder()
        .tokenizer(Arc::new(FallbackTokenizer))
        .build()
        .expect("fallback engine");
    let fb_rep = fb_engine.analyze(&AnalysisInput {
        request_id: "req-fb".into(),
        model_name: "gpt-4o".into(),
        ..AnalysisInput::default()
    });
    assert_eq!(fb_rep.meta.tokenizer, "fallback_heuristic");
}

#[test]
fn request_config_normalizes_chat_and_responses_fields() {
    let engine = Engine::new().expect("engine");
    let chat_body = json!({
        "model": "gpt-4o-2024-11-20",
        "stream": true,
        "temperature": 0.2,
        "max_completion_tokens": 8192,
        "max_tokens": 1024,
        "reasoning_effort": "medium",
        "thinking": {"budget_tokens": 4096},
        "tool_choice": {"type": "function", "function": {"name": "read_file"}},
        "parallel_tool_calls": true,
        "response_format": {"type": "json_schema", "json_schema": {"name": "Answer"}},
        "prompt_cache_key": "sess-abc",
        "prompt_cache_retention": "24h",
        "service_tier": "default",
        "messages": [{"role": "user", "content": "hello"}]
    });
    let chat_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "cfg-chat".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&chat_body.to_string()),
    );
    let cfg = chat_rep.request_config.expect("chat request_config");
    assert_eq!(cfg.model_in_body.as_deref(), Some("gpt-4o-2024-11-20"));
    assert_eq!(cfg.stream, Some(true));
    assert_eq!(cfg.temperature, Some(0.2));
    assert_eq!(cfg.top_p, None);
    assert_eq!(cfg.max_output_tokens, Some(8192));
    assert_eq!(cfg.reasoning_effort.as_deref(), Some("medium"));
    assert_eq!(cfg.thinking_budget, Some(4096));
    assert_eq!(cfg.tool_choice.as_deref(), Some("function:read_file"));
    assert_eq!(cfg.parallel_tool_calls, Some(true));
    assert_eq!(cfg.response_format.as_deref(), Some("json_schema:Answer"));
    assert_eq!(cfg.prompt_cache_key.as_deref(), Some("sess-abc"));
    assert_eq!(cfg.prompt_cache_retention.as_deref(), Some("24h"));
    assert_eq!(cfg.service_tier.as_deref(), Some("default"));

    let resp_body = json!({
        "model": "o3",
        "max_output_tokens": 16384,
        "reasoning": {"effort": "high"},
        "tool_choice": {"type": "mcp", "server_label": "jira"},
        "text": {"format": {"type": "json_schema", "name": "Summary"}},
        "previous_response_id": "resp_prev_1",
        "truncation": {"type": "auto"},
        "input": [{"type": "message", "role": "user", "content": "status?"}]
    });
    let resp_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "cfg-resp".into(),
            model_name: "o3".into(),
            request_endpoint: Some("/v1/responses".into()),
            ..AnalysisInput::default()
        },
        Some(&resp_body.to_string()),
    );
    let rcfg = resp_rep.request_config.expect("responses request_config");
    assert_eq!(rcfg.max_output_tokens, Some(16384));
    assert_eq!(rcfg.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(rcfg.tool_choice.as_deref(), Some("mcp:jira"));
    assert_eq!(rcfg.response_format.as_deref(), Some("json_schema:Summary"));
    assert_eq!(rcfg.previous_response_id.as_deref(), Some("resp_prev_1"));
    assert_eq!(rcfg.truncation.as_deref(), Some("auto"));
}

#[test]
fn harness_vendor_vs_generic_and_recursive_outer_inner_attribution() {
    let engine = Engine::new().expect("engine");
    let body = json!({
        "model": "gpt-4o",
        "messages": [
            {
                "role": "system",
                "content": concat!(
                    "Core system prompt.\n\n",
                    "## Skills System\nLangGraph skill guidance.\n\n",
                    "## Generic Tools\nGeneral notes.\n\n",
                    "<available_skills><skill><name>generic-skill</name></skill></available_skills>\n\n",
                    "<file path=\"src/generic.rs\">fn main() {}</file>"
                )
            },
            {
                "role": "user",
                "content": concat!(
                    "<system-notification>\n",
                    "Contents of crates/spolia/src/lib.rs (workspace crate):\n",
                    "pub fn hello() {}\n",
                    "</system-notification>\n\n",
                    "<system-reminder>Plain generic reminder.</system-reminder>\n",
                    "<environment_details>OS: macOS</environment_details>\n",
                    "<session-context>Generic session note</session-context>\n",
                    "Please inspect."
                )
            }
        ]
    });
    let rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "harness-attr".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&body.to_string()),
    );

    // Outer droid wrapper + inner claude_contents_of both enter detected_harnesses;
    // child item keeps innermost (rule_id = "claude_contents_of", harness = Some("claude_code")).
    assert_eq!(
        rep.meta.detected_harnesses,
        vec!["langgraph", "droid", "claude_code", "cline"]
    );
    let inner_file = rep
        .items
        .iter()
        .find(|i| i.title == "lib.rs")
        .expect("nested lib.rs");
    assert_eq!(inner_file.rule_id.as_deref(), Some("claude_contents_of"));
    assert_eq!(inner_file.harness.as_deref(), Some("claude_code"));

    // Generic rules emit exact rule_id but harness == None (no false vendor badge).
    let generic_file = rep
        .items
        .iter()
        .find(|i| i.title == "generic.rs")
        .expect("xml_injected_files");
    assert_eq!(generic_file.rule_id.as_deref(), Some("xml_injected_files"));
    assert_eq!(generic_file.harness, None);

    let generic_reminder = rep
        .items
        .iter()
        .find(|i| i.rule_id.as_deref() == Some("system_reminder_wrapper"))
        .expect("system_reminder_wrapper");
    assert_eq!(generic_reminder.harness, None);

    let generic_session = rep
        .items
        .iter()
        .find(|i| i.title == "session-context")
        .expect("generic session-context tag");
    assert_eq!(
        generic_session.rule_id.as_deref(),
        Some("user_harness_context_xml")
    );
    assert_eq!(generic_session.harness, None);

    let cline_env = rep
        .items
        .iter()
        .find(|i| i.title == "environment_details")
        .expect("cline environment_details");
    assert_eq!(cline_env.harness.as_deref(), Some("cline"));
}

#[test]
fn insights_cache_tools_redundancy_and_conversation_end_to_end() {
    let engine = Engine::new().expect("engine");
    let lock_payload = r#"{"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"g":7,"h":8}"#.repeat(40);
    let repeat_block = "Repeated diagnostic paragraph exceeding sixty-four unicode characters for exact content deduplication check.";

    let body = json!({
        "model": "gpt-4o",
        "tools": [
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "mcp__jira__create_issue", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "mcp__jira__search", "parameters": {"type": "object"}}}
        ],
        "messages": [
            {
                "role": "system",
                "content": concat!(
                    "Current date: 2026-12-19\n",
                    "Boot timestamp: 2026-12-19T21:15:00Z\n",
                    "Trace: 550e8400-e29b-41d4-a716-446655440000\n\n",
                    "# Dynamic Project Context\nActive branch: main"
                )
            },
            {"role": "user", "content": format!("Read engine.rs and run tests.\n{repeat_block}")},
            {
                "role": "assistant",
                "reasoning_content": "Historical chain of thought from turn 1 that should have been dropped.",
                "content": null,
                "tool_calls": [
                    {"id": "call_read_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"crates/spolia/src/engine.rs\"}"}},
                    {"id": "call_bash_1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo test\"}"}},
                    {"id": "call_bash_2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo test --lib\"}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "call_read_1", "content": "pub struct Engine { /* v1 */ }\n".repeat(4)},
            {"role": "tool", "tool_call_id": "call_bash_1", "content": "Traceback (most recent call last):\n  File \"a.py\", line 1\nError: test failed"},
            {"role": "tool", "tool_call_id": "call_bash_2", "content": r#"{"exit_code": 1, "stderr": "compile failure"}"#},
            {"role": "tool", "tool_call_id": "call_orphan_res", "content": "Orphan output without matching call"},
            {"role": "user", "content": format!("Read engine.rs again and inspect lockfile.\n{repeat_block}")},
            {
                "role": "assistant",
                "content": "Checking both files.",
                "tool_calls": [
                    {"id": "call_read_2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"crates/spolia/src/engine.rs\"}"}},
                    {"id": "call_lock", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"package-lock.json\"}"}},
                    {"id": "call_unanswered", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"git status\"}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "call_read_2", "content": "pub struct Engine { /* v1 */ }\n".repeat(4)},
            {"role": "tool", "tool_call_id": "call_lock", "content": lock_payload}
        ]
    });

    let rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "profiler-full".into(),
            model_name: "gpt-4o".into(),
            prompt_tokens: Some(1200),
            cache_read_tokens: Some(300),
            ..AnalysisInput::default()
        },
        Some(&body.to_string()),
    );

    let insights = rep.insights.as_ref().expect("insights enabled");

    // 1. Cache insights: all 4 volatile signals + exact prefix break offset.
    assert!(insights.cache.static_prefix_tokens > 0);
    assert_eq!(insights.cache.prefix_break_token_offset, Some(300));
    assert!(insights.cache.prefix_break_item_id.is_some());
    let kinds: Vec<VolatileSignalKind> = insights
        .cache
        .volatile_prefix_signals
        .iter()
        .map(|s| s.kind)
        .collect();
    assert!(kinds.contains(&VolatileSignalKind::IsoTimestamp));
    assert!(kinds.contains(&VolatileSignalKind::CurrentDateLine));
    assert!(kinds.contains(&VolatileSignalKind::UuidV4));
    assert!(kinds.contains(&VolatileSignalKind::DynamicContextBoundary));

    // 2. Tools insights: declaration ratio, MCP server, orphans, errors, and streak.
    let tools = &insights.tools;
    assert_eq!(tools.declared_count, 4);
    assert!(tools.declared_tokens > 0);
    assert_eq!(tools.used_tools, vec!["bash", "read_file"]);
    assert_eq!(
        tools.unused_tools,
        vec!["mcp__jira__create_issue", "mcp__jira__search"]
    );
    assert_eq!(tools.unused_tool_ratio, 50.0);
    assert_eq!(tools.mcp_servers.len(), 1);
    assert_eq!(tools.mcp_servers[0].server, "jira");
    assert_eq!(tools.mcp_servers[0].tool_count, 2);
    assert_eq!(tools.mcp_servers[0].call_count, 0);
    assert_eq!(tools.call_count, 6);
    assert_eq!(tools.result_count, 6);
    assert_eq!(tools.error_result_count, 2);
    assert!(tools.error_result_tokens > 0);
    assert_eq!(tools.orphan_call_ids, vec!["call_unanswered"]);
    assert_eq!(tools.orphan_result_call_ids, vec!["call_orphan_res"]);
    assert_eq!(tools.error_streaks.len(), 1);
    assert_eq!(tools.error_streaks[0].tool_name, "bash");
    assert_eq!(tools.error_streaks[0].streak_len, 2);

    // Merged bash tool_result has is_error = Some(true); promoted file has is_error = None.
    let file_item = rep
        .items
        .iter()
        .find(|i| i.category == ContextCategory::File && i.title == "engine.rs")
        .expect("engine.rs file item");
    assert_eq!(file_item.is_error, None);
    assert_eq!(file_item.spans.len(), 2);
    assert_eq!(
        file_item.spans.iter().map(|s| s.tokens).sum::<u64>(),
        file_item.tokens
    );

    // 3. Redundancy insights: repeated file read (not double-counted as exact_content),
    // stale reasoning before final user turn, and low-efficiency ASCII lockfile.
    let red = &insights.redundancy;
    assert!(
        red.duplicate_groups
            .iter()
            .any(|g| g.kind == DuplicateKind::RepeatedFileRead
                && g.label == "crates/spolia/src/engine.rs"
                && g.count == 2)
    );
    // Repeated file reads must NOT also emit an exact_content group for the same chunks.
    assert!(
        red.duplicate_groups
            .iter()
            .all(|g| g.kind != DuplicateKind::ExactContent)
    );
    assert_eq!(red.stale_reasoning_count, 1);
    assert!(red.stale_reasoning_tokens > 0);
    assert!(red.total_wasted_tokens <= rep.summary.prompt_tokens);
    assert_eq!(
        red.total_wasted_tokens,
        red.duplicate_groups
            .iter()
            .map(|g| g.wasted_tokens)
            .sum::<u64>()
            + red.stale_reasoning_tokens
    );
    assert!(
        red.low_efficiency_items
            .iter()
            .any(|it| it.title == "package-lock.json")
    );

    // 4. Conversation insights: 2 user turns + canonical role_stats (excluding tool defs).
    let conv = &insights.conversation;
    assert_eq!(conv.turn_count, 2);
    assert_eq!(conv.turns.len(), 2);
    assert_eq!(conv.turns[0].turn_index, 1);
    assert_eq!(conv.turns[0].error_count, 2);
    assert_eq!(conv.turns[1].turn_index, 2);
    assert_eq!(conv.turns[1].error_count, 0);
    assert!(conv.role_stats.contains_key(&OriginRole::System));
    assert!(conv.role_stats.contains_key(&OriginRole::User));
    assert!(conv.role_stats.contains_key(&OriginRole::Assistant));
    assert!(conv.role_stats.contains_key(&OriginRole::Tool));
    assert!(!conv.role_stats.contains_key(&OriginRole::Developer));
}

#[test]
fn multimodal_downscale_synthetic_calibration_cjk_immunity_and_truncation() {
    let engine = Engine::new().expect("engine");

    // Down-calibrated multimodal request preserves text_tokens + media_tokens == tokens.
    let mm_body = json!({
        "model": "gpt-4o",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this high-res chart in detail."},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "high"}}
            ]
        }]
    });
    let mm_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "mm-down".into(),
            model_name: "gpt-4o".into(),
            prompt_tokens: Some(40),
            ..AnalysisInput::default()
        },
        Some(&mm_body.to_string()),
    );
    assert_eq!(mm_rep.summary.prompt_tokens, 40);
    for item in &mm_rep.items {
        assert_eq!(item.text_tokens + item.media_tokens, item.tokens);
        assert!(item.media_tokens <= item.tokens);
    }

    // Responses previous_response_id held_history does not pollute calibration_factor
    // or static_prefix_tokens.
    let held_body = json!({
        "model": "gpt-4o",
        "previous_response_id": "resp_held_01",
        "instructions": "Be brief.",
        "input": [{"type": "message", "role": "user", "content": "Next step?"}]
    });
    let held_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "held-cf".into(),
            model_name: "gpt-4o".into(),
            request_endpoint: Some("/v1/responses".into()),
            prompt_tokens: Some(5000),
            ..AnalysisInput::default()
        },
        Some(&held_body.to_string()),
    );
    assert_eq!(held_rep.meta.calibration_factor, Some(1.0));
    let held_ins = held_rep.insights.as_ref().expect("insights");
    assert!(held_ins.cache.static_prefix_tokens < 100);

    // Pure Chinese prose (>= 200 tokens, chars/token < 2.2) MUST NOT trigger low_efficiency_items.
    let zh_prose =
        "这是一段正常的中文技术架构说明文档，用于验证分词密度诊断不会对中文语料产生误报。"
            .repeat(25);
    let zh_body = json!({"model": "gpt-4o", "messages": [{"role": "user", "content": zh_prose}]});
    let zh_rep = engine.analyze_with_body(
        &AnalysisInput {
            request_id: "zh-immune".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&zh_body.to_string()),
    );
    assert!(zh_rep.items[0].text_tokens >= 200);
    assert!(
        zh_rep
            .insights
            .as_ref()
            .expect("insights")
            .redundancy
            .low_efficiency_items
            .is_empty()
    );

    // Builder flags: include_insights(false) + max_content_chars(Some(8)) in Full vs SummaryOnly.
    let trunc_engine = Engine::builder()
        .include_insights(false)
        .max_content_chars(Some(8))
        .build()
        .expect("trunc engine");
    let full = trunc_engine.analyze_with_body(
        &AnalysisInput {
            request_id: "trunc".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&zh_body.to_string()),
    );
    assert!(full.insights.is_none());
    assert_eq!(full.items[0].content.chars().count(), 8);
    assert!(full.items[0].content_truncated);
    assert!(full.items[0].char_count > 8);

    let summary = trunc_engine.analyze_summary_with_body(
        &AnalysisInput {
            request_id: "trunc".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        },
        Some(&zh_body.to_string()),
    );
    assert!(summary.items[0].content.is_empty());
    assert!(!summary.items[0].content_truncated);
    assert_eq!(summary.items[0].char_count, full.items[0].char_count);
    assert_eq!(summary.items[0].content_hash, full.items[0].content_hash);

    // Cache-neutral folded content_hash across Locale::En vs Locale::ZhCn & hit vs miss.
    let dup_reads = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}},
                {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "fn a() {}"},
            {"role": "tool", "tool_call_id": "c2", "content": "fn a() {}"}
        ]
    });
    let en_hit = Engine::with_locale(Locale::En)
        .expect("en")
        .analyze_with_body(
            &AnalysisInput {
                request_id: "hash-neutral".into(),
                model_name: "gpt-4o".into(),
                prompt_tokens: Some(100),
                cache_read_tokens: Some(85),
                ..AnalysisInput::default()
            },
            Some(&dup_reads.to_string()),
        );
    let zh_miss = Engine::with_locale(Locale::ZhCn)
        .expect("zh")
        .analyze_with_body(
            &AnalysisInput {
                request_id: "hash-neutral".into(),
                model_name: "gpt-4o".into(),
                prompt_tokens: Some(100),
                cache_read_tokens: Some(0),
                ..AnalysisInput::default()
            },
            Some(&dup_reads.to_string()),
        );
    let en_file = en_hit
        .items
        .iter()
        .find(|i| i.category == ContextCategory::File)
        .expect("en file");
    let zh_file = zh_miss
        .items
        .iter()
        .find(|i| i.category == ContextCategory::File)
        .expect("zh file");
    assert_eq!(en_file.cache_status, CacheStatus::Partial);
    assert_eq!(zh_file.cache_status, CacheStatus::Miss);
    assert_eq!(en_file.content_hash, zh_file.content_hash);
}
