//! Integration and security tests for zero-copy streaming HTML block-heatmap reports.
//!
//! Verifies `OutputFormat` path inference, lossless embedded Schema v1 JSON roundtripping,
//! SIMD `<`/`>` script-breakout immunity, gzip-compressed HTML streaming, and Node `vm.Script`
//! syntax validation of the embedded interactive renderer.

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[cfg(feature = "compression")]
use std::io::Read;

use serde_json::json;
use spolia::{
    AnalysisInput, AnalysisReport, CompressionOptions, ContextCategory, Engine, Locale,
    OutputFormat,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const DATA_SCRIPT_OPEN: &str = r#"<script id="spolia-report-data" type="application/json">"#;
const RENDERER_SCRIPT_OPEN: &str = "</script>\n<script>\n";

fn extract_embedded_json(html: &str) -> Result<&str, String> {
    let start = html
        .find(DATA_SCRIPT_OPEN)
        .ok_or_else(|| "missing spolia-report-data script tag".to_string())?
        + DATA_SCRIPT_OPEN.len();
    let rest = &html[start..];
    let end = rest
        .find("</script>")
        .ok_or_else(|| "missing closing </script> after spolia-report-data".to_string())?;
    Ok(&rest[..end])
}

fn extract_renderer_js(html: &str) -> Result<&str, String> {
    let data_pos = html
        .find(DATA_SCRIPT_OPEN)
        .ok_or_else(|| "missing spolia-report-data script tag".to_string())?;
    let after_data = &html[data_pos..];
    let start = after_data
        .find(RENDERER_SCRIPT_OPEN)
        .ok_or_else(|| "missing renderer <script> tag".to_string())?
        + RENDERER_SCRIPT_OPEN.len();
    let rest = &after_data[start..];
    let end = rest
        .rfind("\n</script>")
        .ok_or_else(|| "missing closing </script> for renderer".to_string())?;
    Ok(&rest[..end])
}

fn extract_title(html: &str) -> Result<&str, String> {
    let start = html
        .find("<title>")
        .ok_or_else(|| "missing <title>".to_string())?
        + "<title>".len();
    let rest = &html[start..];
    let end = rest
        .find("</title>")
        .ok_or_else(|| "missing </title>".to_string())?;
    Ok(&rest[..end])
}

fn validate_js_with_node(js: &str) -> Result<bool, String> {
    let probe = Command::new("node")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if !probe.is_ok_and(|s| s.success()) {
        return Ok(false);
    }
    let mut child = Command::new("node")
        .args([
            "-e",
            "new (require('node:vm').Script)(require('node:fs').readFileSync(0, 'utf8'))",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn node: {e}"))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "missing stdin on node process".to_string())?;
    stdin
        .write_all(js.as_bytes())
        .map_err(|e| format!("failed writing JS to node: {e}"))?;
    drop(stdin);
    let out = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on node: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "embedded HTML renderer JS failed syntax check:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(true)
}

#[test]
fn output_format_extension_inference_handles_plain_and_compressed_html() {
    assert_eq!(
        OutputFormat::from_path_extension(Path::new("a.html")),
        OutputFormat::Html
    );
    assert_eq!(
        OutputFormat::from_path_extension(Path::new("a.HTM")),
        OutputFormat::Html
    );
    assert_eq!(
        OutputFormat::from_path_extension(Path::new("a.html.gz")),
        OutputFormat::Html
    );
    assert_eq!(
        OutputFormat::from_path_extension(Path::new("a.htm.zlib")),
        OutputFormat::Html
    );
    assert_eq!(
        OutputFormat::from_path_extension(Path::new("a.html.deflate")),
        OutputFormat::Html
    );
    assert_eq!(
        OutputFormat::from_path_extension(Path::new("a.json")),
        OutputFormat::Json
    );
    assert_eq!(
        OutputFormat::from_path_extension(Path::new("a.json.gz")),
        OutputFormat::Json
    );
    assert_eq!(
        OutputFormat::from_path_extension(Path::new("stdout")),
        OutputFormat::Json
    );
}

#[test]
fn html_stream_embeds_lossless_schema_v1_json_and_valid_js() -> TestResult {
    let engine = Engine::new()?;
    let input = AnalysisInput {
        request_id: "req-heatmap-1".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        context_window: Some(128_000),
        prompt_tokens: Some(420),
        cache_read_tokens: Some(200),
        ..AnalysisInput::default()
    };
    let payload = json!({
        "model": "gpt-4o",
        "tools": [{
            "type": "function",
            "function": {
                "name": "mcp__repo__read_file",
                "description": "Read a workspace source file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        }],
        "messages": [
            {"role": "system", "content": "Be exact and deterministic."},
            {"role": "user", "content": "Inspect workspace/src/main.rs"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "mcp__repo__read_file", "arguments": "{\"path\":\"workspace/src/main.rs\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "fn main() { println!(\"ok\"); }"}
        ]
    });
    let raw = serde_json::to_vec(&payload)?;

    let expected = engine.analyze_bytes(&input, Some(&raw));
    let html_bytes = engine.analyze_html_bytes(&input, Some(&raw), None)?;
    let html = String::from_utf8(html_bytes)?;

    assert!(html.starts_with("<!DOCTYPE html>\n<html lang=\"en\">"));
    assert!(html.ends_with("</html>\n"));
    assert!(html.contains(r#"<div id="spolia-app" class="app-shell"></div>"#));
    assert!(extract_title(&html)?.contains("spolia · gpt-4o · req-heatmap-1"));

    let embedded_json = extract_embedded_json(&html)?;
    let roundtrip: AnalysisReport = serde_json::from_str(embedded_json)?;
    assert_eq!(roundtrip, expected);

    let from_report = String::from_utf8(expected.to_html_bytes()?)?;
    assert_eq!(
        serde_json::from_str::<AnalysisReport>(extract_embedded_json(&from_report)?)?,
        expected
    );

    let js = extract_renderer_js(&html)?;
    assert!(js.contains("squarify"));
    let _checked_with_node = validate_js_with_node(js)?;

    #[cfg(feature = "compression")]
    {
        let mut gz = Vec::new();
        engine.analyze_html_to_compressed_writer(
            &mut gz,
            &input,
            Some(&raw),
            None,
            CompressionOptions::gzip(),
        )?;
        assert!(gz.starts_with(&[0x1f, 0x8b]));
        let mut decoded = String::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_string(&mut decoded)?;
        assert_eq!(decoded, html);
    }

    Ok(())
}

#[test]
fn html_stream_neutralizes_script_breakout_and_preserves_zh_locale() -> TestResult {
    let xss = "</script><script>alert(1)</script><!-- comment --> <img src=x onerror=alert(2)>";
    let engine = Engine::with_locale(Locale::ZhCn)?;
    let input = AnalysisInput {
        request_id: format!("req-{xss}"),
        model_name: format!("model-{xss}"),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    let payload = json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": format!("System rule: {xss}")},
            {"role": "user", "content": format!("User body: {xss}")}
        ]
    });
    let raw = serde_json::to_vec(&payload)?;

    let expected = engine.analyze_bytes(&input, Some(&raw));
    let mut streamed = Vec::new();
    engine.analyze_html_to_writer(&mut streamed, &input, Some(&raw), None)?;
    let html = String::from_utf8(streamed)?;

    assert!(html.starts_with("<!DOCTYPE html>\n<html lang=\"zh-CN\">"));

    let title = extract_title(&html)?;
    assert!(!title.contains("<script>"));
    assert!(!title.contains("</script>"));
    assert!(title.contains("&lt;/script&gt;"));

    let embedded_json = extract_embedded_json(&html)?;
    assert!(!embedded_json.contains('<'));
    assert!(!embedded_json.contains('>'));
    assert!(embedded_json.contains(r"\u003c/script\u003e"));

    let roundtrip: AnalysisReport = serde_json::from_str(embedded_json)?;
    assert_eq!(roundtrip, expected);
    assert!(
        roundtrip
            .items
            .iter()
            .any(|item| item.content.contains(xss))
    );
    assert_eq!(roundtrip.meta.request_id, input.request_id);

    // Degraded empty body also renders safely as valid zh-CN HTML.
    let degraded = engine.analyze_bytes(&input, None);
    let degraded_html = String::from_utf8(degraded.into_html_bytes()?)?;
    assert!(degraded_html.starts_with("<!DOCTYPE html>"));
    let parsed_degraded: AnalysisReport =
        serde_json::from_str(extract_embedded_json(&degraded_html)?)?;
    assert_eq!(parsed_degraded.summary.prompt_tokens, 0);

    Ok(())
}

#[test]
fn html_renderer_keeps_all_category_and_builtin_locale_labels_in_sync() -> TestResult {
    let engine = Engine::new()?;
    let input = AnalysisInput {
        request_id: "locale-sync".into(),
        model_name: "gpt-4o".into(),
        ..AnalysisInput::default()
    };
    let html = String::from_utf8(engine.analyze_html_bytes(&input, None, None)?)?;
    let js = extract_renderer_js(&html)?;

    let categories = [
        ContextCategory::System,
        ContextCategory::Tool,
        ContextCategory::Skill,
        ContextCategory::File,
        ContextCategory::ToolCall,
        ContextCategory::ToolResult,
        ContextCategory::Message,
    ];
    for cat in categories {
        let key = format!("cat_{}", cat.as_str());
        let en_pair = format!("{key}: '{}'", Locale::En.category_label(cat));
        let zh_pair = format!("{key}: '{}'", Locale::ZhCn.category_label(cat));
        assert!(
            js.contains(&en_pair),
            "report.js missing English category mapping `{en_pair}`"
        );
        assert!(
            js.contains(&zh_pair),
            "report.js missing Simplified Chinese category mapping `{zh_pair}`"
        );
    }
    assert!(js.contains("translateBuiltinText"));
    assert!(js.contains("['Agent Prompt', 'agent 提示词']"));
    assert!(js.contains("['MCP Toolset', 'MCP 工具集']"));
    assert!(js.contains("modalityIconSvg"));
    assert!(js.contains("firstSafeImageUrl"));

    Ok(())
}

#[test]
fn html_stream_preserves_multimodal_image_and_audio_slots_losslessly() -> TestResult {
    // Minimal valid 1x1 PNG + WAV header for inline multimodal HTML roundtrip verification.
    let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
    let wav_b64 = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";
    let engine = Engine::new()?;
    let input = AnalysisInput {
        request_id: "req-multimodal-html".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    let payload = json!({
        "model": "gpt-4o",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect the attached chart and audio trace."},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}"), "detail": "high"}},
                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
            ]
        }]
    });
    let raw = serde_json::to_vec(&payload)?;
    let expected = engine.analyze_bytes(&input, Some(&raw));
    assert!(
        expected
            .items
            .iter()
            .any(|it| it.media_tokens > 0 && it.media.len() == 2)
    );

    let html = String::from_utf8(engine.analyze_html_bytes(&input, Some(&raw), None)?)?;
    let roundtrip: AnalysisReport = serde_json::from_str(extract_embedded_json(&html)?)?;
    assert_eq!(roundtrip, expected);
    assert!(roundtrip.items.iter().any(|it| {
        it.media.iter().any(|m| {
            m.slot == Some(0)
                && m.url
                    .as_deref()
                    .is_some_and(|u| u.starts_with("data:image/png;base64,"))
        }) && it.media.iter().any(|m| m.slot == Some(1))
    }));
    let _checked_with_node = validate_js_with_node(extract_renderer_js(&html)?)?;
    Ok(())
}
