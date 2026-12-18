//! Normalized request-level generation, tool, reasoning, and cache configuration.
//!
//! Populated from the wire protocol request body before protocol extraction consumes the root map.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::types::ChunkCacheBreakpoint;
use crate::types::json_util::{JsonObject, is_internal_spolia_token};

/// Normalized request-level model, sampling, reasoning, tool, and cache configuration.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestConfig {
    /// Model identifier declared inside the JSON request body (`model`).
    pub model_in_body: Option<String>,
    /// Whether streaming response delivery was requested (`stream`).
    pub stream: Option<bool>,
    /// Finite sampling temperature (`temperature`).
    pub temperature: Option<f64>,
    /// Finite nucleus sampling threshold (`top_p`).
    pub top_p: Option<f64>,
    /// Normalized output token cap (`max_output_tokens` > `max_completion_tokens` > `max_tokens`).
    pub max_output_tokens: Option<u64>,
    /// Normalized reasoning effort (`reasoning.effort` > `reasoning_effort`).
    pub reasoning_effort: Option<String>,
    /// Explicit reasoning/thinking token budget (`thinking.budget_tokens` > `reasoning.budget_tokens`).
    pub thinking_budget: Option<u64>,
    /// Normalized tool selection policy (`"auto"`, `"none"`, `"required"`, `"function:<name>"`, `"mcp:<server>"`, `"allowed_tools"`).
    pub tool_choice: Option<String>,
    /// Whether parallel tool calls were permitted (`parallel_tool_calls`).
    pub parallel_tool_calls: Option<bool>,
    /// Normalized structured output format (`"text"`, `"json_object"`, `"json_schema"`, `"json_schema:<name>"`).
    pub response_format: Option<String>,
    /// Explicit prompt cache routing key (`prompt_cache_key`).
    pub prompt_cache_key: Option<String>,
    /// Explicit prompt cache retention policy (`prompt_cache_retention`).
    pub prompt_cache_retention: Option<String>,
    /// Chained Responses API state pointer (`previous_response_id`).
    pub previous_response_id: Option<String>,
    /// Server-side context truncation strategy (`truncation` or `truncation.type`).
    pub truncation: Option<String>,
    /// Requested upstream service tier (`service_tier`).
    pub service_tier: Option<String>,
}

/// Parses an Anthropic-style `cache_control` object (`{"type": "ephemeral", "ttl": "5m"|"1h"}`).
#[must_use]
pub(crate) fn parse_cache_control(val: Option<&Value>) -> Option<ChunkCacheBreakpoint> {
    let obj = val?.as_object()?;
    let kind = trimmed_non_empty_str(obj.get("type"))?.to_ascii_lowercase();
    let ttl = trimmed_non_empty_str(obj.get("ttl"));
    Some(ChunkCacheBreakpoint { kind, ttl })
}

pub(crate) fn trimmed_non_empty_str(val: Option<&Value>) -> Option<String> {
    let raw = val?.as_str()?.trim();
    if raw.is_empty() || is_internal_spolia_token(raw) {
        return None;
    }
    Some(raw.to_string())
}

pub(crate) fn finite_f64(val: Option<&Value>) -> Option<f64> {
    let n = val?.as_f64()?;
    n.is_finite().then_some(n)
}

pub(crate) fn non_neg_u64(val: Option<&Value>) -> Option<u64> {
    let v = val?;
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|n| u64::try_from(n).ok()))
}

pub(crate) fn normalize_tool_choice(val: Option<&Value>) -> Option<String> {
    match val? {
        Value::String(_) => trimmed_non_empty_str(val),
        Value::Object(obj) => {
            let kind = trimmed_non_empty_str(obj.get("type")).map(|s| s.to_ascii_lowercase());
            match kind.as_deref() {
                Some("function") => {
                    let name = obj
                        .get("function")
                        .and_then(Value::as_object)
                        .and_then(|f| trimmed_non_empty_str(f.get("name")))
                        .or_else(|| trimmed_non_empty_str(obj.get("name")));
                    Some(match name {
                        Some(n) => format!("function:{n}"),
                        None => "function".to_string(),
                    })
                }
                Some("mcp") => {
                    let server = trimmed_non_empty_str(obj.get("server_label"))
                        .or_else(|| trimmed_non_empty_str(obj.get("name")));
                    Some(match server {
                        Some(s) => format!("mcp:{s}"),
                        None => "mcp".to_string(),
                    })
                }
                Some("allowed_tools") => Some("allowed_tools".to_string()),
                Some(other) => {
                    if let Some(name) = trimmed_non_empty_str(obj.get("name")) {
                        Some(format!("{other}:{name}"))
                    } else {
                        Some(other.to_string())
                    }
                }
                None => obj
                    .get("function")
                    .and_then(Value::as_object)
                    .and_then(|f| trimmed_non_empty_str(f.get("name")))
                    .map(|n| format!("function:{n}")),
            }
        }
        _ => None,
    }
}

pub(crate) fn normalize_response_format(val: Option<&Value>) -> Option<String> {
    match val? {
        Value::String(_) => trimmed_non_empty_str(val),
        Value::Object(obj) => {
            let fmt_type = trimmed_non_empty_str(obj.get("type"))?.to_ascii_lowercase();
            if fmt_type == "json_schema" {
                let name = obj
                    .get("json_schema")
                    .and_then(Value::as_object)
                    .and_then(|js| trimmed_non_empty_str(js.get("name")))
                    .or_else(|| trimmed_non_empty_str(obj.get("name")));
                Some(match name {
                    Some(n) => format!("json_schema:{n}"),
                    None => "json_schema".to_string(),
                })
            } else {
                Some(fmt_type)
            }
        }
        _ => None,
    }
}

pub(crate) fn normalize_truncation(val: Option<&Value>) -> Option<String> {
    match val? {
        Value::String(_) => trimmed_non_empty_str(val),
        Value::Object(obj) => trimmed_non_empty_str(obj.get("type")),
        _ => None,
    }
}

/// Extracts baseline OpenAI/common [`RequestConfig`] fields from a parsed JSON root.
#[must_use]
pub(crate) fn extract_common_request_config(root: &JsonObject) -> RequestConfig {
    let reasoning_obj = root.get("reasoning").and_then(Value::as_object);
    let thinking_obj = root.get("thinking").and_then(Value::as_object);
    let thinking_disabled = thinking_obj
        .and_then(|o| trimmed_non_empty_str(o.get("type")))
        .is_some_and(|t| t.eq_ignore_ascii_case("disabled"));
    let active_thinking = (!thinking_disabled).then_some(thinking_obj).flatten();

    let max_output_tokens = non_neg_u64(root.get("max_output_tokens"))
        .or_else(|| non_neg_u64(root.get("max_completion_tokens")))
        .or_else(|| non_neg_u64(root.get("max_tokens")));

    let reasoning_effort = reasoning_obj
        .and_then(|o| trimmed_non_empty_str(o.get("effort")))
        .or_else(|| trimmed_non_empty_str(root.get("reasoning_effort")))
        .or_else(|| active_thinking.and_then(|o| trimmed_non_empty_str(o.get("effort"))));

    let thinking_budget = active_thinking
        .and_then(|o| non_neg_u64(o.get("budget_tokens")))
        .or_else(|| reasoning_obj.and_then(|o| non_neg_u64(o.get("budget_tokens"))));

    RequestConfig {
        model_in_body: trimmed_non_empty_str(root.get("model")),
        stream: root.get("stream").and_then(Value::as_bool),
        temperature: finite_f64(root.get("temperature")),
        top_p: finite_f64(root.get("top_p")),
        max_output_tokens,
        reasoning_effort,
        thinking_budget,
        tool_choice: normalize_tool_choice(root.get("tool_choice")),
        parallel_tool_calls: root.get("parallel_tool_calls").and_then(Value::as_bool),
        response_format: normalize_response_format(root.get("response_format")),
        prompt_cache_key: trimmed_non_empty_str(root.get("prompt_cache_key")),
        prompt_cache_retention: trimmed_non_empty_str(root.get("prompt_cache_retention")),
        previous_response_id: trimmed_non_empty_str(root.get("previous_response_id")),
        truncation: normalize_truncation(root.get("truncation")),
        service_tier: trimmed_non_empty_str(root.get("service_tier")),
    }
}
