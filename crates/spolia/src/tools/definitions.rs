//! Tool definition extraction, iterative namespace flattening, deduplication, MCP grouping, and JSON schema output extraction.
//!
//! Iteratively flattens bounded tool namespaces, deduplicates declarations, classifies MCP tools, and extracts schemas.

use rustc_hash::FxHashSet;
use serde_json::Value;

use crate::locale::Locale;
use crate::tokenizer::ChunkTokenBatch;
use crate::tools::json_repair::value_to_trimmed_string;
use crate::tools::schemas::{
    canonical_hosted_tool_name, collect_gemini_hosted_siblings, extract_all_output_schemas_batched,
    gemini_function_declarations, push_hosted_sibling_batched, register_json_chunk_tokens,
};
use crate::types::json_util::{
    JsonObject, dump_bounded_json_split, dump_bounded_serializable_split,
};
use crate::types::request_config::parse_cache_control;
use crate::types::{
    ChunkBody, ContextCategory, DeclaredToolGroup, ExtractedChunk, WireRole, badge,
};

const MAX_NAMESPACE_UNWRAP_DEPTH: usize = 8;

fn is_functions_namespace(tool: &JsonObject) -> bool {
    tool.get("tools").is_some_and(Value::is_array)
        && value_to_trimmed_string(tool.get("name")) == "functions"
}

enum FlattenedToolItem<'a> {
    Object(&'a JsonObject),
    HostedEntry {
        raw_key: &'a str,
        canonical_name: String,
        cfg: &'a JsonObject,
    },
}

fn iter_flattened_tools(raw_list: &[Value]) -> Vec<FlattenedToolItem<'_>> {
    let mut flattened = Vec::new();
    let mut stack: Vec<(&Value, usize)> = raw_list.iter().rev().map(|item| (item, 0)).collect();
    while let Some((item, depth)) = stack.pop() {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if is_functions_namespace(obj)
            && depth < MAX_NAMESPACE_UNWRAP_DEPTH
            && let Some(nested) = obj.get("tools").and_then(Value::as_array)
        {
            for sub_tool in nested.iter().rev() {
                stack.push((sub_tool, depth + 1));
            }
            continue;
        }
        if depth < MAX_NAMESPACE_UNWRAP_DEPTH
            && let Some(decls) = gemini_function_declarations(obj)
        {
            for (raw_key, cfg) in collect_gemini_hosted_siblings(obj) {
                flattened.push(FlattenedToolItem::HostedEntry {
                    raw_key,
                    canonical_name: canonical_hosted_tool_name(raw_key),
                    cfg,
                });
            }
            for decl in decls.iter().rev() {
                stack.push((decl, depth + 1));
            }
            continue;
        }
        let hosted_siblings = collect_gemini_hosted_siblings(obj);
        if hosted_siblings.len() >= 2
            && value_to_trimmed_string(obj.get("name")).is_empty()
            && value_to_trimmed_string(obj.get("type")).is_empty()
            && obj.get("function").is_none()
        {
            for (raw_key, cfg) in hosted_siblings {
                flattened.push(FlattenedToolItem::HostedEntry {
                    raw_key,
                    canonical_name: canonical_hosted_tool_name(raw_key),
                    cfg,
                });
            }
            continue;
        }
        flattened.push(FlattenedToolItem::Object(obj));
    }
    flattened
}

pub(crate) fn extract_mcp_server_name(raw_name: &str) -> Option<String> {
    let rest = raw_name.strip_prefix("mcp__")?;
    let (server_part, tool_part) = rest.split_once("__")?;
    let server = server_part.trim_end_matches('_');
    if !server.is_empty() && !tool_part.trim_matches('_').is_empty() {
        Some(server.to_string())
    } else {
        None
    }
}

fn resolve_hosted_single_key_name(tool: &JsonObject) -> Option<String> {
    let mut non_meta: Vec<&String> = tool
        .keys()
        .filter(|k| !matches!(k.as_str(), "type" | "function"))
        .collect();
    if non_meta.len() == 1 {
        let key = non_meta.pop()?;
        if tool.get(key.as_str()).is_some_and(Value::is_object) {
            let trimmed = key.trim();
            if !trimmed.is_empty() {
                return Some(canonical_hosted_tool_name(trimmed));
            }
        }
    }
    None
}

fn tool_dedup_key(tool: &JsonObject) -> Option<String> {
    let raw_type = value_to_trimmed_string(tool.get("type")).to_ascii_lowercase();
    if let Some(raw_func) = tool.get("function").and_then(Value::as_object) {
        let fname = value_to_trimmed_string(raw_func.get("name"));
        if !fname.is_empty() {
            return Some(format!("fn:{fname}"));
        }
    }
    let top_name = value_to_trimmed_string(tool.get("name"));
    if !top_name.is_empty() {
        if raw_type == "namespace" || tool.get("tools").is_some_and(Value::is_array) {
            return Some(format!("ns:{top_name}"));
        }
        return Some(format!("fn:{top_name}"));
    }
    if raw_type == "mcp" {
        let server_label = value_to_trimmed_string(tool.get("server_label"));
        if !server_label.is_empty() {
            return Some(format!("mcp:{server_label}"));
        }
    }
    if raw_type == "mcp_list_tools" {
        let server_label = value_to_trimmed_string(tool.get("server_label"));
        if !server_label.is_empty() {
            return Some(format!("mcp_list:{server_label}"));
        }
    }
    if !raw_type.is_empty() && raw_type != "function" {
        return Some(format!("type:{raw_type}"));
    }
    if let Some(single_key) = resolve_hosted_single_key_name(tool) {
        return Some(format!("hosted:{single_key}"));
    }
    None
}

fn is_empty_message_content(content: Option<&Value>) -> bool {
    match content {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.trim().is_empty(),
        Some(Value::Array(arr)) => arr.is_empty(),
        _ => false,
    }
}

/// Returns true for empty `system` / `developer` messages carrying only mid-conversation dynamic `tools`.
#[must_use]
pub fn is_tool_only_system_message(msg: &JsonObject) -> bool {
    if !WireRole::from_json(msg.get("role")).is_system_or_developer() {
        return false;
    }
    let has_tools = msg
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    has_tools && is_empty_message_content(msg.get("content"))
}

fn make_mcp_tool_chunk(
    server: String,
    pretty: String,
    order: usize,
    source_ref: String,
    unit_count: usize,
    locale: Locale,
) -> ExtractedChunk {
    ExtractedChunk {
        category: ContextCategory::Tool,
        title: server.clone(),
        subtitle: Some(locale.labels().mcp_toolset_subtitle.to_string()),
        badge: Some(badge::MCP.to_string()),
        content: ChunkBody::Text(pretty),
        order_index: order,
        merge_key: Some(format!("mcp:{server}")),
        source_ref: Some(source_ref),
        unit_count,
        is_leading_prefix: true,
        ..ExtractedChunk::default()
    }
}

fn collect_nested_tool_names(nested: &[Value], fallback: &str) -> Vec<String> {
    let mut names = Vec::with_capacity(nested.len().max(1));
    for item in nested {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let name = {
            let f = value_to_trimmed_string(func.get("name"));
            if !f.is_empty() {
                f
            } else {
                value_to_trimmed_string(obj.get("name"))
            }
        };
        if !name.is_empty() {
            names.push(name);
        }
    }
    if names.is_empty() && !fallback.is_empty() {
        names.push(fallback.to_string());
    }
    names
}

fn push_tool_entry_batched(
    tool: &JsonObject,
    idx: usize,
    order: usize,
    locale: Locale,
    out_chunks: &mut Vec<ExtractedChunk>,
    declared_tools: &mut Vec<DeclaredToolGroup>,
    batch: &mut ChunkTokenBatch,
) -> usize {
    let raw_type = value_to_trimmed_string(tool.get("type")).to_ascii_lowercase();
    let nested_tools = tool.get("tools").and_then(Value::as_array);
    let (pretty, distinct_compact) = dump_bounded_serializable_split(tool, !tool.is_empty());

    let (mut chunk, mcp_server, tool_names) =
        if matches!(raw_type.as_str(), "mcp" | "mcp_list_tools")
            && let Some(server_label) = tool
                .get("server_label")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            let inner_count = nested_tools.map_or(1, |arr| arr.len().max(1));
            let names = nested_tools
                .map(|arr| collect_nested_tool_names(arr, server_label))
                .unwrap_or_else(|| vec![server_label.to_string()]);
            (
                make_mcp_tool_chunk(
                    server_label.to_string(),
                    pretty,
                    order,
                    server_label.to_string(),
                    inner_count,
                    locale,
                ),
                Some(server_label.to_string()),
                names,
            )
        } else if raw_type == "namespace" || nested_tools.is_some() {
            let raw_ns = value_to_trimmed_string(tool.get("name"));
            let ns_name = if raw_ns.is_empty() {
                format!("namespace_{}", idx + 1)
            } else {
                raw_ns
            };
            let inner_count = nested_tools.map_or(1, |arr| arr.len().max(1));
            let names = nested_tools
                .map(|arr| collect_nested_tool_names(arr, &ns_name))
                .unwrap_or_else(|| vec![ns_name.clone()]);
            let mcp_server = extract_mcp_server_name(&ns_name);
            if mcp_server.is_some() || ns_name.starts_with("mcp__") {
                let server = mcp_server.unwrap_or_else(|| {
                    let trimmed = ns_name
                        .strip_prefix("mcp__")
                        .unwrap_or(&ns_name)
                        .trim_end_matches('_');
                    if trimmed.is_empty() {
                        ns_name.clone()
                    } else {
                        trimmed.to_string()
                    }
                });
                (
                    make_mcp_tool_chunk(
                        server.clone(),
                        pretty,
                        order,
                        ns_name,
                        inner_count,
                        locale,
                    ),
                    Some(server),
                    names,
                )
            } else {
                (
                    ExtractedChunk {
                        category: ContextCategory::Tool,
                        title: ns_name.clone(),
                        subtitle: Some(locale.labels().tool_namespace_subtitle.to_string()),
                        badge: Some(badge::NAMESPACE.to_string()),
                        content: ChunkBody::Text(pretty),
                        order_index: order,
                        merge_key: Some(format!("ns:{ns_name}")),
                        source_ref: Some(ns_name),
                        unit_count: inner_count,
                        is_leading_prefix: true,
                        ..ExtractedChunk::default()
                    },
                    None,
                    names,
                )
            }
        } else {
            let func = tool
                .get("function")
                .and_then(Value::as_object)
                .unwrap_or(tool);
            let explicit_name = {
                let from_func = value_to_trimmed_string(func.get("name"));
                if !from_func.is_empty() {
                    from_func
                } else {
                    value_to_trimmed_string(tool.get("name"))
                }
            };
            let hosted_name = if !explicit_name.is_empty() {
                explicit_name
            } else if !raw_type.is_empty() && raw_type != "function" {
                raw_type
            } else {
                resolve_hosted_single_key_name(tool).unwrap_or_default()
            };
            let name = if hosted_name.is_empty() {
                format!("tool_{}", idx + 1)
            } else {
                hosted_name
            };

            if let Some(mcp_server) = extract_mcp_server_name(&name) {
                (
                    make_mcp_tool_chunk(mcp_server.clone(), pretty, order, name.clone(), 1, locale),
                    Some(mcp_server),
                    vec![name],
                )
            } else {
                (
                    ExtractedChunk {
                        category: ContextCategory::Tool,
                        title: name.clone(),
                        badge: Some(badge::TOOL.to_string()),
                        content: ChunkBody::Text(pretty),
                        order_index: order,
                        is_leading_prefix: true,
                        ..ExtractedChunk::default()
                    },
                    None,
                    vec![name],
                )
            }
        };

    chunk.set_cache_breakpoint(parse_cache_control(tool.get("cache_control")));
    let chunk_idx = out_chunks.len();
    out_chunks.push(chunk);
    declared_tools.push(DeclaredToolGroup {
        chunk_idx,
        mcp_server,
        tool_names,
    });
    register_json_chunk_tokens(batch, chunk_idx, distinct_compact);
    order + 1
}

/// Mutable sinks collecting extracted tool chunks, declared metadata, and deferred token jobs.
pub(crate) struct ToolDefsSink<'a> {
    pub(crate) chunks: &'a mut Vec<ExtractedChunk>,
    pub(crate) declared_tools: &'a mut Vec<DeclaredToolGroup>,
    pub(crate) batch: &'a mut ChunkTokenBatch,
}

/// Extracts all tool definitions and JSON schemas directly into `sink.chunks`, recording declared
/// tool groups and deferring tokenization into `sink.batch`.
pub(crate) fn extract_all_tools_batched(
    payload: &JsonObject,
    messages: &[Value],
    start_order: usize,
    locale: Locale,
    extra_tools: &[Value],
    sink: &mut ToolDefsSink<'_>,
) -> usize {
    let mut order = start_order;
    let mut seen_keys: FxHashSet<String> = FxHashSet::default();
    let mut tool_idx = 0usize;

    let mut consume_tool_list = |raw_list: &[Value]| {
        for item in iter_flattened_tools(raw_list) {
            match item {
                FlattenedToolItem::Object(tool) => {
                    if let Some(dedup_key) = tool_dedup_key(tool)
                        && !seen_keys.insert(dedup_key)
                    {
                        continue;
                    }
                    order = push_tool_entry_batched(
                        tool,
                        tool_idx,
                        order,
                        locale,
                        sink.chunks,
                        sink.declared_tools,
                        sink.batch,
                    );
                    tool_idx += 1;
                }
                FlattenedToolItem::HostedEntry {
                    raw_key,
                    canonical_name,
                    cfg,
                } => {
                    if !seen_keys.insert(format!("hosted:{canonical_name}")) {
                        continue;
                    }
                    order = push_hosted_sibling_batched(raw_key, canonical_name, cfg, order, sink);
                    tool_idx += 1;
                }
            }
        }
    };

    if let Some(arr) = payload.get("tools").and_then(Value::as_array) {
        consume_tool_list(arr);
    }
    if let Some(arr) = payload.get("additional_tools").and_then(Value::as_array) {
        consume_tool_list(arr);
    }
    for msg in messages {
        if let Some(arr) = msg
            .as_object()
            .and_then(|o| o.get("tools"))
            .and_then(Value::as_array)
        {
            consume_tool_list(arr);
        }
    }
    if !extra_tools.is_empty() {
        consume_tool_list(extra_tools);
    }

    if let Some(functions) = payload.get("functions").and_then(Value::as_array) {
        for (idx, func_val) in functions.iter().enumerate() {
            let Some(func) = func_val.as_object() else {
                continue;
            };
            let raw_name = value_to_trimmed_string(func.get("name"));
            if !raw_name.is_empty() {
                if !seen_keys.insert(format!("fn:{raw_name}")) {
                    continue;
                }
                order = push_tool_entry_batched(
                    func,
                    tool_idx,
                    order,
                    locale,
                    sink.chunks,
                    sink.declared_tools,
                    sink.batch,
                );
                tool_idx += 1;
                continue;
            }
            let (pretty, distinct_compact) = dump_bounded_json_split(func_val);
            let fn_name = format!("function_{}", idx + 1);
            let chunk_idx = sink.chunks.len();
            sink.chunks.push(ExtractedChunk {
                category: ContextCategory::Tool,
                title: fn_name.clone(),
                badge: Some(badge::TOOL.to_string()),
                content: ChunkBody::Text(pretty),
                order_index: order,
                is_leading_prefix: true,
                ..ExtractedChunk::default()
            });
            sink.declared_tools.push(DeclaredToolGroup {
                chunk_idx,
                mcp_server: None,
                tool_names: vec![fn_name],
            });
            register_json_chunk_tokens(sink.batch, chunk_idx, distinct_compact);
            order += 1;
        }
    }

    extract_all_output_schemas_batched(payload, &mut order, sink);

    order
}
