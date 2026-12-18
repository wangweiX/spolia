//! Per-item classification and chunk emitters for OpenAI Responses API input items.
//!
//! Classifies Responses input items and emits reasoning, compaction, tool-output, and fallback chunks.

use indexmap::IndexSet;
use serde_json::{Map, Value};

use crate::media::slot::ObjectSlot;
use crate::registry::protocol::JsonObject;
use crate::tools::json_repair::{
    ParsedToolArguments, estimate_sealed_reasoning_tokens, parse_tool_arguments_from_slot,
    parse_tool_arguments_once, value_to_trimmed_string,
};
use crate::types::json_util::first_non_empty_str;
use crate::types::{ChunkBody, ExtractedMedia, ModalityWeights, WireRole};

/// Responses item `type` values representing model tool calls.
pub(crate) const RESPONSES_TOOL_CALL_TYPES: [&str; 7] = [
    "function_call",
    "custom_tool_call",
    "local_shell_call",
    "shell_call",
    "apply_patch_call",
    "computer_call",
    "tool_search_call",
];

/// Responses item `type` values representing tool outputs.
pub(crate) const RESPONSES_TOOL_OUTPUT_TYPES: [&str; 7] = [
    "function_call_output",
    "custom_tool_call_output",
    "local_shell_call_output",
    "shell_call_output",
    "apply_patch_call_output",
    "computer_call_output",
    "tool_search_output",
];

/// Server-hosted tool replay item kinds supported by the OpenAI Responses API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostedToolKind {
    WebSearch,
    FileSearch,
    CodeInterpreter,
    ImageGeneration,
    McpCall,
}

impl HostedToolKind {
    /// Parses a normalized lowercase Responses item `type` into a hosted tool kind.
    #[must_use]
    pub(crate) fn parse(item_type: &str) -> Option<Self> {
        match item_type {
            "web_search_call" => Some(Self::WebSearch),
            "file_search_call" => Some(Self::FileSearch),
            "code_interpreter_call" => Some(Self::CodeInterpreter),
            "image_generation_call" => Some(Self::ImageGeneration),
            "mcp_call" => Some(Self::McpCall),
            _ => None,
        }
    }
}

/// Responses item `type` values representing context compaction items.
pub(crate) const COMPACTION_TYPES: [&str; 3] =
    ["compaction", "compaction_summary", "context_compaction"];

/// Pre-extracted Responses `reasoning` item with readable text and sealed encryption estimate.
#[derive(Debug, Clone)]
pub(crate) struct PreparedReasoningItem {
    pub(crate) item_idx: usize,
    pub(crate) text: String,
    pub(crate) sealed_tokens: u64,
    pub(crate) encrypted_bytes: usize,
}

/// Pre-extracted tool output / hosted tool output carrying typed body, modality weights, and media slots.
#[derive(Debug, Clone)]
pub(crate) struct PreparedMediaOutput {
    pub(crate) content: ChunkBody,
    pub(crate) precomputed_span_id: Option<u32>,
    pub(crate) modality_weights: ModalityWeights,
    pub(crate) media: Vec<ExtractedMedia>,
    pub(crate) hash_override: Option<String>,
    pub(crate) fallback_chars: Option<usize>,
}

/// Classifies the normalized item `type`, treating untyped objects with `role` as `"message"`.
#[must_use]
pub(crate) fn classify_item_type(item: &JsonObject) -> String {
    let raw_type = value_to_trimmed_string(item.get("type")).to_ascii_lowercase();
    if raw_type.is_empty() && item.get("role").is_some_and(|v| !v.is_null()) {
        return "message".to_string();
    }
    raw_type
}

/// Resolves the normalized [`WireRole`] of a Responses `message` or `agent_message` item.
#[must_use]
pub(crate) fn resolve_message_role(item: &JsonObject, item_type: &str) -> WireRole {
    let role = WireRole::from_json(item.get("role"));
    if role == WireRole::Empty && item_type == "agent_message" {
        return WireRole::User;
    }
    role
}

/// Resolves the canonical call name for a Responses tool call item.
#[must_use]
pub(crate) fn resolve_call_name(item: &JsonObject, item_type: &str) -> String {
    let raw_name = value_to_trimmed_string(item.get("name"));
    let namespace = value_to_trimmed_string(item.get("namespace"));
    if !namespace.is_empty() && !raw_name.is_empty() {
        let clean_ns = namespace.trim_end_matches('_');
        return if clean_ns.is_empty() {
            raw_name
        } else {
            format!("{clean_ns}__{raw_name}")
        };
    }
    if !raw_name.is_empty() {
        return raw_name;
    }
    match item_type {
        "local_shell_call" => "local_shell",
        "shell_call" => "shell",
        "apply_patch_call" => "apply_patch",
        "computer_call" => "computer",
        "tool_search_call" => "tool_search",
        _ => "unknown_tool",
    }
    .to_string()
}

/// Parses the raw arguments payload for a Responses tool call item, moving owned JSON objects/arrays in O(1).
#[must_use]
pub(crate) fn parse_call_args_slot(
    slot: &mut ObjectSlot<'_>,
    item_type: &str,
) -> ParsedToolArguments {
    match item_type {
        "custom_tool_call" => parse_tool_arguments_from_slot(slot, &["input", "arguments"], true)
            .unwrap_or_else(|| parse_tool_arguments_once(None)),
        "local_shell_call" | "shell_call" | "computer_call" => {
            parse_tool_arguments_from_slot(slot, &["action", "arguments"], true)
                .unwrap_or_else(|| parse_tool_arguments_once(None))
        }
        "apply_patch_call" => {
            parse_tool_arguments_from_slot(slot, &["operation", "input", "arguments"], true)
                .unwrap_or_else(|| ParsedToolArguments {
                    unpacked: Value::Object(Map::new()),
                    compact: "{}".to_string(),
                })
        }
        _ => parse_tool_arguments_from_slot(slot, &["arguments"], false)
            .unwrap_or_else(|| parse_tool_arguments_once(None)),
    }
}

/// Extracts readable reasoning text (preferring `content`, then `summary`) and encrypted byte estimates.
#[must_use]
pub(crate) fn extract_reasoning_item(item: &JsonObject, item_idx: usize) -> PreparedReasoningItem {
    let mut text_parts: Vec<String> = Vec::new();
    match item.get("content") {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                text_parts.push(trimmed.to_string());
            }
        }
        Some(Value::Array(arr)) => {
            for part in arr {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                let part_type = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .map_or("", str::trim);
                if (part_type.is_empty()
                    || part_type.eq_ignore_ascii_case("reasoning_text")
                    || part_type.eq_ignore_ascii_case("text")
                    || part_type.eq_ignore_ascii_case("summary_text"))
                    && let Some(text_val) = obj.get("text").and_then(Value::as_str)
                {
                    let trimmed = text_val.trim();
                    if !trimmed.is_empty() {
                        text_parts.push(trimmed.to_string());
                    }
                }
            }
        }
        _ => {}
    }

    if text_parts.is_empty() {
        match item.get("summary") {
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    text_parts.push(trimmed.to_string());
                }
            }
            Some(Value::Array(arr)) => {
                for entry in arr {
                    match entry {
                        Value::String(s) => {
                            let trimmed = s.trim();
                            if !trimmed.is_empty() {
                                text_parts.push(trimmed.to_string());
                            }
                        }
                        Value::Object(obj) => {
                            if let Some(text_val) = obj.get("text").and_then(Value::as_str) {
                                let trimmed = text_val.trim();
                                if !trimmed.is_empty() {
                                    text_parts.push(trimmed.to_string());
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let encrypted_bytes = item
        .get("encrypted_content")
        .and_then(Value::as_str)
        .map_or(0, |s| s.chars().count());
    let sealed_tokens = estimate_sealed_reasoning_tokens(encrypted_bytes);
    PreparedReasoningItem {
        item_idx,
        text: text_parts.join("\n\n"),
        sealed_tokens,
        encrypted_bytes,
    }
}

/// Summarizes discovered tool names from `tool_search_output.tools` without double-counting schemas.
#[must_use]
pub(crate) fn summarize_discovered_tools(raw_tools: Option<&Value>) -> String {
    let Some(arr) = raw_tools.and_then(Value::as_array) else {
        return "No tools matched the search.".to_string();
    };
    if arr.is_empty() {
        return "No tools matched the search.".to_string();
    }
    let mut names: Vec<String> = Vec::new();
    for tool_val in arr {
        let Some(tool) = tool_val.as_object() else {
            continue;
        };
        let is_namespace = tool
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("namespace"));
        let top_name = value_to_trimmed_string(tool.get("name"));
        if is_namespace && let Some(nested_arr) = tool.get("tools").and_then(Value::as_array) {
            let clean_ns = top_name.trim_end_matches('_');
            for nested in nested_arr {
                if let Some(sub_obj) = nested.as_object() {
                    let sub_name = value_to_trimmed_string(sub_obj.get("name"));
                    if !sub_name.is_empty() {
                        if clean_ns.is_empty() {
                            names.push(sub_name);
                        } else {
                            names.push(format!("{clean_ns}__{sub_name}"));
                        }
                    }
                }
            }
        } else if !top_name.is_empty() {
            names.push(top_name);
        } else if let Some(func_obj) = tool.get("function").and_then(Value::as_object) {
            let fname = value_to_trimmed_string(func_obj.get("name"));
            if !fname.is_empty() {
                names.push(fname);
            }
        }
    }
    if names.is_empty() {
        "No tools matched the search.".to_string()
    } else {
        format!(
            "These tools are now available to call: {}",
            names.join(", ")
        )
    }
}

/// Builds the canonical display name for `mcp_call` and `mcp_approval_request` items.
#[must_use]
pub(crate) fn mcp_display_name(item: &JsonObject) -> String {
    let server_label = value_to_trimmed_string(item.get("server_label"));
    let tool_name = value_to_trimmed_string(item.get("name"));
    if !server_label.is_empty() && !tool_name.is_empty() {
        format!("mcp__{server_label}__{tool_name}")
    } else if !tool_name.is_empty() {
        tool_name
    } else if !server_label.is_empty() {
        server_label
    } else {
        "mcp_call".to_string()
    }
}

pub(crate) fn extract_conversation_id(payload: &JsonObject) -> Option<String> {
    match payload.get("conversation") {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Some(Value::Object(obj)) => obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        _ => None,
    }
}

/// Extracts server-held history references (`previous_response_id`, `conversation`, `item_reference`).
#[must_use]
pub fn resolve_responses_held_history_ref(payload: &JsonObject) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(prev_id) = first_non_empty_str(payload, &["previous_response_id"]) {
        parts.push(format!("previous_response_id: {prev_id}"));
    }

    if let Some(conv_id) = extract_conversation_id(payload) {
        parts.push(format!("conversation: {conv_id}"));
    }

    if let Some(raw_input) = payload.get("input").and_then(Value::as_array) {
        let mut ref_ids: IndexSet<String> = IndexSet::new();
        for item in raw_input {
            let Some(obj) = item.as_object() else {
                continue;
            };
            if value_to_trimmed_string(obj.get("type")).eq_ignore_ascii_case("item_reference")
                && let Some(id) = first_non_empty_str(obj, &["id"])
            {
                ref_ids.insert(id.to_string());
            }
        }
        if let Some(first) = ref_ids.first() {
            if ref_ids.len() == 1 {
                parts.push(format!("item_reference: {first}"));
            } else {
                parts.push(format!("item_reference: {first} (+{})", ref_ids.len() - 1));
            }
        }
    }

    (!parts.is_empty()).then(|| parts.join(" · "))
}
