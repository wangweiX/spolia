//! Structured JSON output schema chunk extraction across OpenAI, Anthropic, and Gemini payloads.
//!
//! Decouples `response_format`, `text.format`, `output_config.format`, `output_format`, and
//! Gemini `generationConfig.responseSchema` / `responseJsonSchema` extraction from
//! [`crate::tools::definitions`].

use serde_json::Value;

use crate::tokenizer::ChunkTokenBatch;
use crate::tools::definitions::ToolDefsSink;
use crate::tools::json_repair::value_to_trimmed_string;
use crate::types::json_util::{JsonObject, dump_bounded_serializable_split};
use crate::types::request_config::parse_cache_control;
use crate::types::{
    ChunkBody, ContextCategory, DeclaredToolGroup, ExtractedChunk, ExtractedChunkCold, badge,
};

pub(crate) const GEMINI_HOSTED_TOOL_KEYS: [&str; 10] = [
    "googleSearch",
    "google_search",
    "googleSearchRetrieval",
    "google_search_retrieval",
    "codeExecution",
    "code_execution",
    "urlContext",
    "url_context",
    "enterpriseWebSearch",
    "enterprise_web_search",
];

pub(crate) fn canonical_hosted_tool_name(raw_key: &str) -> String {
    match raw_key {
        "codeExecution" | "code_execution" => "code_execution".to_string(),
        "googleSearch" | "google_search" => "google_search".to_string(),
        "googleSearchRetrieval" | "google_search_retrieval" => {
            "google_search_retrieval".to_string()
        }
        "urlContext" | "url_context" => "url_context".to_string(),
        "enterpriseWebSearch" | "enterprise_web_search" => "enterprise_web_search".to_string(),
        other => other.to_string(),
    }
}

pub(crate) fn gemini_function_declarations(tool: &JsonObject) -> Option<&[Value]> {
    if !value_to_trimmed_string(tool.get("name")).is_empty() {
        return None;
    }
    tool.get("functionDeclarations")
        .or_else(|| tool.get("function_declarations"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
}

pub(crate) fn collect_gemini_hosted_siblings(tool: &JsonObject) -> Vec<(&str, &JsonObject)> {
    tool.iter()
        .filter_map(|(k, v)| {
            GEMINI_HOSTED_TOOL_KEYS
                .contains(&k.as_str())
                .then(|| v.as_object().map(|o| (k.as_str(), o)))
                .flatten()
        })
        .collect()
}

pub(crate) fn push_hosted_sibling_batched(
    raw_key: &str,
    canonical_name: String,
    cfg: &JsonObject,
    order: usize,
    sink: &mut ToolDefsSink<'_>,
) -> usize {
    let mut wrapper = JsonObject::with_capacity(1);
    wrapper.insert(raw_key.to_string(), Value::Object(cfg.clone()));
    let (pretty, distinct_compact) = dump_bounded_serializable_split(&wrapper, true);
    let chunk_idx = sink.chunks.len();
    sink.chunks.push(ExtractedChunk {
        category: ContextCategory::Tool,
        title: canonical_name.clone(),
        badge: Some(badge::TOOL.to_string()),
        content: ChunkBody::Text(pretty),
        order_index: order,
        is_leading_prefix: true,
        ..ExtractedChunk::default()
    });
    sink.declared_tools.push(DeclaredToolGroup {
        chunk_idx,
        mcp_server: None,
        tool_names: vec![canonical_name],
    });
    register_json_chunk_tokens(sink.batch, chunk_idx, distinct_compact);
    order + 1
}

pub(crate) fn register_json_chunk_tokens(
    batch: &mut ChunkTokenBatch,
    chunk_idx: usize,
    distinct_compact: Option<String>,
) {
    match distinct_compact {
        Some(compact) => batch.push_side_text(chunk_idx, compact, 0, 0, 1),
        None => batch.push_content(chunk_idx, 0, 0, 1),
    }
}

fn push_json_schema_chunk_batched(
    fmt_obj: &JsonObject,
    title: String,
    order: usize,
    out_chunks: &mut Vec<ExtractedChunk>,
    batch: &mut ChunkTokenBatch,
) {
    let (pretty, distinct_compact) = dump_bounded_serializable_split(fmt_obj, !fmt_obj.is_empty());
    let chunk_idx = out_chunks.len();
    out_chunks.push(ExtractedChunk {
        category: ContextCategory::Tool,
        title,
        subtitle: Some("json_schema".to_string()),
        badge: Some(badge::SCHEMA.to_string()),
        content: ChunkBody::Text(pretty),
        order_index: order,
        is_leading_prefix: true,
        cold: ExtractedChunkCold::from_cache_breakpoint(parse_cache_control(
            fmt_obj.get("cache_control"),
        )),
        ..ExtractedChunk::default()
    });
    register_json_chunk_tokens(batch, chunk_idx, distinct_compact);
}

fn push_output_format_schema_if_present(
    fmt_obj: Option<&JsonObject>,
    fallback_title: &str,
    prefer_top_name: bool,
    order: &mut usize,
    sink: &mut ToolDefsSink<'_>,
) {
    let Some(obj) = fmt_obj else {
        return;
    };
    if !value_to_trimmed_string(obj.get("type")).eq_ignore_ascii_case("json_schema") {
        return;
    }
    let top_name = value_to_trimmed_string(obj.get("name"));
    let nested_name = obj
        .get("json_schema")
        .and_then(Value::as_object)
        .map(|o| value_to_trimmed_string(o.get("name")))
        .unwrap_or_default();
    let schema_name = if prefer_top_name && !top_name.is_empty() {
        top_name
    } else if !nested_name.is_empty() {
        nested_name
    } else if !top_name.is_empty() {
        top_name
    } else {
        fallback_title.to_string()
    };
    push_json_schema_chunk_batched(obj, schema_name, *order, sink.chunks, sink.batch);
    *order += 1;
}

fn push_gemini_generation_schema_if_present(
    payload: &JsonObject,
    order: &mut usize,
    sink: &mut ToolDefsSink<'_>,
) {
    let Some(gen_cfg) = payload
        .get("generationConfig")
        .or_else(|| payload.get("generation_config"))
        .and_then(Value::as_object)
    else {
        return;
    };
    let Some((fallback_title, schema_obj)) = [
        ("responseSchema", gen_cfg.get("responseSchema")),
        ("response_schema", gen_cfg.get("response_schema")),
        ("responseJsonSchema", gen_cfg.get("responseJsonSchema")),
        ("response_json_schema", gen_cfg.get("response_json_schema")),
    ]
    .into_iter()
    .find_map(|(k, v)| v.and_then(Value::as_object).map(|o| (k, o))) else {
        return;
    };
    let explicit_title =
        value_to_trimmed_string(schema_obj.get("title").or_else(|| schema_obj.get("name")));
    let title = if explicit_title.is_empty() {
        fallback_title.to_string()
    } else {
        explicit_title
    };
    push_json_schema_chunk_batched(schema_obj, title, *order, sink.chunks, sink.batch);
    *order += 1;
}

/// Extracts all OpenAI, Anthropic, and Gemini structured output JSON schemas into `sink`.
pub(crate) fn extract_all_output_schemas_batched(
    payload: &JsonObject,
    order: &mut usize,
    sink: &mut ToolDefsSink<'_>,
) {
    for (fmt_obj, fallback_title, prefer_top_name) in [
        (
            payload.get("response_format").and_then(Value::as_object),
            "response_format",
            false,
        ),
        (
            payload
                .get("text")
                .and_then(Value::as_object)
                .and_then(|o| o.get("format"))
                .and_then(Value::as_object),
            "text.format",
            true,
        ),
        (
            payload
                .get("output_config")
                .and_then(Value::as_object)
                .and_then(|o| o.get("format"))
                .and_then(Value::as_object),
            "output_config.format",
            true,
        ),
        (
            payload.get("output_format").and_then(Value::as_object),
            "output_format",
            true,
        ),
    ] {
        push_output_format_schema_if_present(fmt_obj, fallback_title, prefer_top_name, order, sink);
    }
    push_gemini_generation_schema_if_present(payload, order, sink);
}
