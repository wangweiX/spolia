//! Cross-protocol detection disambiguation, causal-step tool linkage, vendor usage
//! normalization, and MCP toolset utilization integration tests.

#![forbid(unsafe_code)]

mod common;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use common::{dom_forced_engine, png_b64};
use serde_json::json;
use spolia::{AnalysisInput, ContextCategory, Engine, MediaBinaryRequest, MediaBinaryStatus};

fn req_meta(id: &str, model: &str, endpoint: Option<&str>) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: model.into(),
        request_endpoint: endpoint.map(str::to_string),
        ..AnalysisInput::default()
    }
}

fn tiny_png_b64() -> String {
    png_b64(7)
}

#[test]
fn openai_chat_cache_control_vetoes_anthropic_without_endpoint_across_analyze_and_media() {
    let streaming = Engine::new().expect("default engine");
    let dom = dom_forced_engine().expect("dom engine");
    let base_meta = req_meta("chat-cache-veto", "claude-sonnet-4", None);

    let sys_chat = json!({
        "model": "claude-sonnet-4",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Strict coding assistant.", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "Explain ownership in Rust."}
        ]
    })
    .to_string();
    let r_sys = streaming.analyze_with_body(&base_meta, Some(&sys_chat));
    assert_eq!(
        r_sys.meta.protocol.as_deref(),
        Some("openai_chat_completions")
    );
    assert!(
        r_sys
            .insights
            .as_ref()
            .expect("insights")
            .cache
            .static_prefix_tokens
            > 0
    );

    let tool_chat = json!({
        "model": "claude-sonnet-4",
        "cache_control": {"type": "ephemeral"},
        "messages": [
            {"role": "user", "content": "Read Cargo.toml"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "[package]\nname = \"spolia\""}
        ]
    })
    .to_string();
    let r_tool = streaming.analyze_with_body(&base_meta, Some(&tool_chat));
    assert_eq!(
        r_tool.meta.protocol.as_deref(),
        Some("openai_chat_completions")
    );

    let fn_chat = json!({
        "model": "claude-sonnet-4",
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Tokyo?", "cache_control": {"type": "ephemeral"}}]}]
    })
    .to_string();
    let r_fn = streaming.analyze_with_body(&base_meta, Some(&fn_chat));
    assert_eq!(
        r_fn.meta.protocol.as_deref(),
        Some("openai_chat_completions")
    );

    let img_url = format!("data:image/png;base64,{}", tiny_png_b64());
    let img_chat = json!({
        "model": "claude-sonnet-4",
        "cache_control": {"type": "ephemeral"},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe", "cache_control": {"type": "ephemeral"}},
            {"type": "image_url", "image_url": {"url": img_url}}
        ]}]
    })
    .to_string();
    let r_img = streaming.analyze_with_body(&base_meta, Some(&img_chat));
    assert_eq!(
        r_img.meta.protocol.as_deref(),
        Some("openai_chat_completions")
    );
    for slot in -1..=2 {
        let req = MediaBinaryRequest {
            request_body: Some(&img_chat),
            slot,
            request_endpoint: None,
        };
        let s_out = streaming.extract_media_binary(req);
        let d_out = dom.extract_media_binary(req);
        assert_eq!(
            s_out, d_out,
            "Chat veto media parity mismatch at slot {slot}"
        );
        if slot == 0 {
            assert_eq!(s_out.status, MediaBinaryStatus::Ok);
        }
    }

    let anthropic_img = json!({
        "model": "claude-sonnet-4",
        "messages": [{"role": "user", "content": [{
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": tiny_png_b64()},
            "cache_control": {"type": "ephemeral"}
        }]}]
    })
    .to_string();
    let r_ant = streaming.analyze_with_body(&base_meta, Some(&anthropic_img));
    assert_eq!(r_ant.meta.protocol.as_deref(), Some("anthropic_messages"));
    let req0 = MediaBinaryRequest {
        request_body: Some(&anthropic_img),
        slot: 0,
        request_endpoint: None,
    };
    assert_eq!(
        streaming.extract_media_binary(req0),
        dom.extract_media_binary(req0)
    );
    assert_eq!(
        streaming.extract_media_binary(req0).status,
        MediaBinaryStatus::Ok
    );
}

#[test]
fn causal_step_links_inline_xml_and_idless_tool_turns_across_anthropic_and_gemini() {
    let engine = Engine::new().expect("default engine");

    let ant_xml = json!({
        "model": "claude-sonnet-4",
        "system": "Use tools carefully.",
        "messages": [
            {"role": "user", "content": "Inspect src/main.rs"},
            {"role": "assistant", "content": "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/main.rs\"}}</tool_call>"},
            {"role": "user", "content": "<tool_response>fn main() { println!(\"ok\"); }</tool_response>"}
        ]
    })
    .to_string();
    let r_ant_xml = engine.analyze_with_body(
        &req_meta("ant-inline-xml", "claude-sonnet-4", Some("/v1/messages")),
        Some(&ant_xml),
    );
    assert_eq!(
        r_ant_xml.meta.protocol.as_deref(),
        Some("anthropic_messages")
    );
    assert!(
        r_ant_xml
            .insights
            .as_ref()
            .expect("insights")
            .tools
            .orphan_call_ids
            .is_empty()
    );
    assert!(
        r_ant_xml
            .items
            .iter()
            .any(|it| it.category == ContextCategory::File && it.title == "main.rs")
    );

    let ant_mixed = json!({
        "model": "claude-sonnet-4",
        "messages": [
            {"role": "user", "content": "Check docs and Cargo.toml"},
            {"role": "assistant", "content": [
                {"type": "server_tool_use", "name": "web_search", "input": {"query": "rust 1.88"}},
                {"type": "web_search_tool_result", "content": [{"type": "web_search_result", "title": "Rust 1.88", "url": "https://blog.rust-lang.org"}]},
                {"type": "tool_use", "id": "tu_cargo", "name": "read_file", "input": {"path": "Cargo.toml"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_cargo", "content": "[workspace]\nmembers = [\"crates/spolia\"]"}]}
        ]
    })
    .to_string();
    let r_ant_mixed = engine.analyze_with_body(
        &req_meta("ant-intra-server", "claude-sonnet-4", Some("/v1/messages")),
        Some(&ant_mixed),
    );
    let tools_mixed = &r_ant_mixed.insights.as_ref().expect("insights").tools;
    assert!(tools_mixed.orphan_call_ids.is_empty());
    assert!(tools_mixed.orphan_result_call_ids.is_empty());
    assert!(
        r_ant_mixed
            .items
            .iter()
            .any(|it| it.category == ContextCategory::File && it.title == "Cargo.toml")
    );

    let gem_xml = json!({
        "contents": [
            {"role": "user", "parts": [{"text": "Read src/lib.rs"}]},
            {"role": "model", "parts": [{"text": "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/lib.rs\"}}</tool_call>"}]},
            {"role": "user", "parts": [{"text": "<tool_response>pub fn lib() {}</tool_response>"}]},
            {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "README.md"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"content": "# spolia"}}}]}
        ]
    })
    .to_string();
    let r_gem_xml = engine.analyze_with_body(
        &req_meta(
            "gem-inline-xml",
            "gemini-2.5-pro",
            Some("/v1beta/models/gemini-2.5-pro:generateContent"),
        ),
        Some(&gem_xml),
    );
    assert_eq!(
        r_gem_xml.meta.protocol.as_deref(),
        Some("gemini_generate_content")
    );
    assert!(
        r_gem_xml
            .insights
            .as_ref()
            .expect("insights")
            .tools
            .orphan_call_ids
            .is_empty()
    );
    assert!(
        r_gem_xml
            .items
            .iter()
            .any(|it| it.category == ContextCategory::File && it.title == "lib.rs")
    );
    assert!(
        r_gem_xml
            .items
            .iter()
            .any(|it| it.category == ContextCategory::File && it.title == "README.md")
    );
}

#[test]
fn anthropic_exclusive_usage_normalizes_without_total_and_guards_double_counting() {
    let engine = Engine::new().expect("default engine");
    let body = json!({
        "model": "claude-sonnet-4",
        "messages": [{"role": "user", "content": "Summarize this module."}]
    })
    .to_string();

    let run = |id: &str, prompt_tokens: Option<i64>, usage: serde_json::Value| {
        let mut meta = req_meta(id, "claude-sonnet-4", Some("/v1/messages"));
        meta.prompt_tokens = prompt_tokens;
        meta.usage = Some(usage);
        engine.analyze_with_body(&meta, Some(&body))
    };

    let r_native = run(
        "ant-usage-native",
        None,
        json!({
            "input_tokens": 1000, "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 100, "output_tokens": 50
        }),
    );
    assert_eq!(r_native.summary.prompt_tokens, 1300);
    assert_eq!(r_native.summary.cache_read_tokens, 200);
    assert_eq!(r_native.summary.cache_write_tokens, 100);
    assert_eq!(r_native.summary.new_input_tokens, 1000);

    let r_nested = run(
        "ant-usage-nested",
        Some(1000),
        json!({
            "input_tokens": 1000, "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 100, "cache_creation": {"ephemeral_5m_input_tokens": 100},
            "output_tokens": 50
        }),
    );
    assert_eq!(r_nested.summary.prompt_tokens, 1300);

    let r_presummed = run(
        "ant-usage-presummed",
        Some(1300),
        json!({
            "input_tokens": 1000, "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 100, "output_tokens": 50
        }),
    );
    assert_eq!(r_presummed.summary.prompt_tokens, 1300);

    let r_inclusive = run(
        "ant-usage-inclusive",
        None,
        json!({
            "input_tokens": 1000, "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 100, "output_tokens": 50, "total_tokens": 1050
        }),
    );
    assert_eq!(r_inclusive.summary.prompt_tokens, 1000);
}

#[test]
fn anthropic_mcp_toolset_populates_used_tools_without_doubling_server_call_counts() {
    let engine = Engine::new().expect("default engine");
    let body = json!({
        "model": "claude-sonnet-4",
        "mcp_servers": [
            {"type": "url", "url": "https://docs.example/mcp", "name": "docs",
             "tool_configuration": {"enabled": true, "allowed_tools": ["search_docs", "list_docs"]}},
            {"type": "url", "url": "https://kb.example/mcp", "name": "kb"}
        ],
        "messages": [
            {"role": "user", "content": "Find docs and kb entries"},
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "mcptu_1", "name": "search_docs", "server_name": "docs", "input": {"q": "cache"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptu_1", "content": [{"type": "text", "text": "Cache guide"}]},
                {"type": "mcp_tool_use", "id": "mcptu_2", "name": "lookup", "server_name": "kb", "input": {"id": "42"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptu_2", "content": [{"type": "text", "text": "KB entry 42"}]}
            ]}
        ]
    })
    .to_string();

    let report = engine.analyze_with_body(
        &req_meta("ant-mcp-tools", "claude-sonnet-4", Some("/v1/messages")),
        Some(&body),
    );
    let tools = &report.insights.as_ref().expect("insights").tools;
    assert_eq!(tools.used_tools, vec!["kb", "search_docs"]);
    assert_eq!(tools.unused_tools, vec!["list_docs"]);
    assert_eq!(tools.mcp_servers.len(), 2);
    let docs = tools
        .mcp_servers
        .iter()
        .find(|s| s.server == "docs")
        .expect("docs stat");
    let kb = tools
        .mcp_servers
        .iter()
        .find(|s| s.server == "kb")
        .expect("kb stat");
    assert_eq!(docs.call_count, 1);
    assert_eq!(kb.call_count, 1);
}

#[test]
fn gemini_count_tokens_generate_content_request_wrapper_parses_analyzes_and_extracts_media() {
    let streaming = Engine::new().expect("default engine");
    let dom = dom_forced_engine().expect("dom engine");
    let png = tiny_png_b64();
    let pdf_raw = b"%PDF-1.7\n1 0 obj <<>> endobj\n%%EOF";
    let pdf_b64 = BASE64_STANDARD.encode(pdf_raw);

    let wrapped = json!({
        "generateContentRequest": {
            "model": "models/gemini-2.5-pro",
            "systemInstruction": {"parts": [{"text": "You are a concise reviewer."}, {"inlineData": {"mimeType": "image/png", "data": png}}]},
            "tools": [{"functionDeclarations": [{"name": "lookup_doc", "parameters": {"type": "OBJECT"}}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1024},
            "contents": [{"role": "user", "parts": [{"text": "Summarize this paper."}, {"inlineData": {"mimeType": "application/pdf", "data": pdf_b64}}]}]
        }
    })
    .to_string();

    for ep in [Some("/v1beta/models/gemini-2.5-pro:countTokens"), None] {
        let meta = req_meta("gem-wrapped-ct", "gemini-2.5-pro", ep);
        let full = streaming.analyze_with_body(&meta, Some(&wrapped));
        let summary = streaming.analyze_summary_with_body(&meta, Some(&wrapped));
        assert!(full.supported, "wrapped countTokens failed for ep={ep:?}");
        assert_eq!(
            full.meta.protocol.as_deref(),
            Some("gemini_generate_content")
        );
        let cfg = full.request_config.as_ref().expect("request_config");
        assert_eq!(cfg.model_in_body.as_deref(), Some("models/gemini-2.5-pro"));
        assert_eq!(cfg.max_output_tokens, Some(1024));
        assert!(
            full.items
                .iter()
                .any(|i| i.category == ContextCategory::Tool && i.title == "lookup_doc")
        );
        assert_eq!(full.summary, summary.summary);
        assert_eq!(full.insights, summary.insights);

        for slot in -1..=2 {
            let req = MediaBinaryRequest {
                request_body: Some(&wrapped),
                slot,
                request_endpoint: ep,
            };
            let s_out = streaming.extract_media_binary(req);
            assert_eq!(s_out, dom.extract_media_binary(req), "slot {slot} parity");
            if slot == 0 {
                assert_eq!(s_out.media.expect("png").mime_type, "image/png");
            } else if slot == 1 {
                let doc = s_out.media.expect("pdf");
                assert_eq!(doc.mime_type, "application/pdf");
                assert_eq!(doc.data, pdf_raw);
            }
        }
    }

    let tools_only = json!({"generate_content_request": {"tools": [{"functionDeclarations": [{"name": "ping"}]}]}}).to_string();
    let r_tools = streaming.analyze_with_body(
        &req_meta(
            "gem-wrapped-tools-only",
            "gemini-2.5-pro",
            Some("/v1beta/models/gemini-2.5-pro:countTokens"),
        ),
        Some(&tools_only),
    );
    assert!(r_tools.supported && r_tools.items.iter().any(|i| i.title == "ping"));
}

#[test]
fn anthropic_web_fetch_tool_result_extracts_embedded_pdf_document_without_bpe_inflation() {
    let streaming = Engine::new().expect("default engine");
    let dom = dom_forced_engine().expect("dom engine");

    let mut pdf_bytes = b"%PDF-1.7\n".to_vec();
    pdf_bytes.resize(72 * 1024, b'A');
    let pdf_b64 = BASE64_STANDARD.encode(&pdf_bytes);
    assert!(pdf_b64.len() > 64 * 1024);

    let body = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "messages": [
            {"role": "user", "content": "Fetch both links."},
            {"role": "assistant", "content": [
                {"type": "server_tool_use", "id": "srv_pdf", "name": "web_fetch", "input": {"url": "https://example.com/spec.pdf"}},
                {"type": "web_fetch_tool_result", "tool_use_id": "srv_pdf", "content": {"type": "web_fetch_result", "url": "https://example.com/spec.pdf", "content": {"type": "document", "title": "Spec PDF", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}}}},
                {"type": "server_tool_use", "id": "srv_txt", "name": "web_fetch", "input": {"url": "https://example.com/note.txt"}},
                {"type": "web_fetch_tool_result", "tool_use_id": "srv_txt", "content": {"type": "web_fetch_result", "url": "https://example.com/note.txt", "content": {"type": "document", "title": "Release Note", "source": {"type": "text", "media_type": "text/plain", "data": "All systems operational."}}}}
            ]}
        ]
    })
    .to_string();

    let meta = req_meta(
        "ant-webfetch-pdf",
        "claude-sonnet-4-5",
        Some("/v1/messages"),
    );
    let full = streaming.analyze_with_body(&meta, Some(&body));
    let summary = streaming.analyze_summary_with_body(&meta, Some(&body));
    assert!(full.supported && full.summary == summary.summary && full.insights == summary.insights);
    assert!(
        full.summary.prompt_tokens < 4_000,
        "PDF Base64 leaked into BPE: {}",
        full.summary.prompt_tokens
    );

    let wf_item = full
        .items
        .iter()
        .find(|i| i.category == ContextCategory::ToolResult && i.title == "web_fetch")
        .expect("web_fetch tool result item");
    assert_eq!(wf_item.media.len(), 1);
    assert_eq!(wf_item.media[0].slot, Some(0));
    assert_eq!(
        wf_item.media[0].mime_type.as_deref(),
        Some("application/pdf")
    );
    assert!(wf_item.content.contains("All systems operational."));

    for slot in -1..=1 {
        let req = MediaBinaryRequest {
            request_body: Some(&body),
            slot,
            request_endpoint: Some("/v1/messages"),
        };
        let s_out = streaming.extract_media_binary(req);
        assert_eq!(
            s_out,
            dom.extract_media_binary(req),
            "web_fetch slot {slot} parity"
        );
        if slot == 0 {
            let doc = s_out.media.expect("pdf binary");
            assert_eq!(doc.mime_type, "application/pdf");
            assert_eq!(doc.data, pdf_bytes);
        }
    }
}

#[test]
fn short_thinking_signatures_round_up_via_div_ceil_across_anthropic_and_gemini() {
    let engine = Engine::new().expect("engine");
    let ant_meta = req_meta("sig-ant", "claude-sonnet-4-5", Some("/v1/messages"));
    let ant_base = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 256,
        "messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "plan"}]}]
    });
    let base_ant_tokens = engine
        .analyze_with_body(&ant_meta, Some(&ant_base.to_string()))
        .summary
        .prompt_tokens;

    let gem_meta = req_meta(
        "sig-gem",
        "gemini-2.5-pro",
        Some("/v1beta/models/gemini-2.5-pro:generateContent"),
    );
    let gem_base = json!({
        "contents": [{"role": "model", "parts": [{"thought": true, "text": "plan"}]}]
    });
    let base_gem_tokens = engine
        .analyze_with_body(&gem_meta, Some(&gem_base.to_string()))
        .summary
        .prompt_tokens;

    for sig in ["x", "xy", "xyz"] {
        let ant_body = json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "plan", "signature": sig}]}]
        });
        let ant_tokens = engine
            .analyze_with_body(&ant_meta, Some(&ant_body.to_string()))
            .summary
            .prompt_tokens;
        assert_eq!(ant_tokens, base_ant_tokens + 1, "anthropic sig={sig}");

        let gem_body = json!({
            "contents": [{"role": "model", "parts": [{"thought": true, "text": "plan", "thoughtSignature": sig}]}]
        });
        let gem_tokens = engine
            .analyze_with_body(&gem_meta, Some(&gem_body.to_string()))
            .summary
            .prompt_tokens;
        assert_eq!(gem_tokens, base_gem_tokens + 1, "gemini sig={sig}");
    }
}
