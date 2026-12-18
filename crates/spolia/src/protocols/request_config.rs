//! Cross-protocol request-level configuration normalization for `spolia`.
//!
//! Extracts [`RequestConfig`] from the parsed root JSON object before protocol extractors consume
//! ownership of the request map.

use serde_json::Value;

use crate::protocols::detect::unwrap_gemini_root;
use crate::types::request_config::{
    extract_common_request_config, finite_f64, non_neg_u64, normalize_response_format,
    parse_cache_control, trimmed_non_empty_str,
};
use crate::types::{JsonObject, RequestConfig};

fn normalize_gemini_tool_choice(fn_call_cfg: Option<&JsonObject>) -> Option<String> {
    let cfg = fn_call_cfg?;
    let mode = trimmed_non_empty_str(cfg.get("mode")).map(|s| s.to_ascii_lowercase());
    let allowed: Vec<String> = cfg
        .get("allowedFunctionNames")
        .or_else(|| cfg.get("allowed_function_names"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| trimmed_non_empty_str(Some(v)))
                .collect()
        })
        .unwrap_or_default();
    if mode.as_deref() == Some("none") {
        return Some("none".to_string());
    }
    if allowed.len() == 1 && matches!(mode.as_deref(), Some("any" | "validated")) {
        return Some(format!("function:{}", allowed[0]));
    }
    if !allowed.is_empty() {
        return Some("allowed_tools".to_string());
    }
    match mode.as_deref() {
        Some("any") => Some("required".to_string()),
        Some("auto") => Some("auto".to_string()),
        Some(other) => Some(other.to_string()),
        None => None,
    }
}

fn normalize_gemini_response_format(gen_cfg: Option<&JsonObject>) -> Option<String> {
    let cfg = gen_cfg?;
    let schema = cfg
        .get("responseSchema")
        .or_else(|| cfg.get("response_schema"))
        .or_else(|| cfg.get("responseJsonSchema"))
        .or_else(|| cfg.get("response_json_schema"))
        .and_then(Value::as_object);
    if let Some(schema_obj) = schema {
        let name =
            trimmed_non_empty_str(schema_obj.get("title").or_else(|| schema_obj.get("name")));
        return Some(match name {
            Some(n) => format!("json_schema:{n}"),
            None => "json_schema".to_string(),
        });
    }
    let mime = trimmed_non_empty_str(
        cfg.get("responseMimeType")
            .or_else(|| cfg.get("response_mime_type")),
    )?;
    let lower = mime.to_ascii_lowercase();
    match lower.as_str() {
        "application/json" => Some("json_object".to_string()),
        "text/plain" => Some("text".to_string()),
        _ => Some(lower),
    }
}

/// Extracts [`RequestConfig`] for OpenAI Chat Completions requests.
#[must_use]
pub(crate) fn extract_chat_request_config(root: &JsonObject) -> RequestConfig {
    extract_common_request_config(root)
}

/// Extracts [`RequestConfig`] for OpenAI Responses API requests (adding `text.format`).
#[must_use]
pub(crate) fn extract_responses_request_config(root: &JsonObject) -> RequestConfig {
    let mut cfg = extract_common_request_config(root);
    if cfg.response_format.is_none() {
        cfg.response_format = root
            .get("text")
            .and_then(Value::as_object)
            .and_then(|t| normalize_response_format(t.get("format")));
    }
    cfg
}

/// Extracts [`RequestConfig`] for Anthropic Messages requests.
#[must_use]
pub(crate) fn extract_anthropic_request_config(root: &JsonObject) -> RequestConfig {
    let mut cfg = extract_common_request_config(root);
    let output_cfg = root.get("output_config").and_then(Value::as_object);
    if cfg.reasoning_effort.is_none() {
        cfg.reasoning_effort = output_cfg.and_then(|o| trimmed_non_empty_str(o.get("effort")));
    }
    if cfg.parallel_tool_calls.is_none() {
        cfg.parallel_tool_calls = root
            .get("tool_choice")
            .and_then(Value::as_object)
            .and_then(|tc| tc.get("disable_parallel_tool_use"))
            .and_then(Value::as_bool)
            .map(|disabled| !disabled);
    }
    if cfg.response_format.is_none() {
        cfg.response_format = output_cfg
            .and_then(|o| normalize_response_format(o.get("format")))
            .or_else(|| normalize_response_format(root.get("output_format")));
    }
    if cfg.prompt_cache_retention.is_none() {
        cfg.prompt_cache_retention =
            parse_cache_control(root.get("cache_control")).map(|bp| bp.ttl.unwrap_or(bp.kind));
    }
    if cfg.truncation.is_none() {
        cfg.truncation = root
            .get("context_management")
            .and_then(Value::as_object)
            .and_then(|cm| cm.get("edits"))
            .and_then(Value::as_array)
            .and_then(|edits| edits.first())
            .and_then(Value::as_object)
            .and_then(|edit| trimmed_non_empty_str(edit.get("type")));
    }
    cfg
}

/// Extracts [`RequestConfig`] for Gemini `generateContent` / `countTokens` requests.
#[must_use]
pub(crate) fn extract_gemini_request_config(root: &JsonObject) -> RequestConfig {
    let mut cfg = extract_common_request_config(root);
    let (gem_root, _) = unwrap_gemini_root(root);
    let gen_cfg = gem_root
        .get("generationConfig")
        .or_else(|| gem_root.get("generation_config"))
        .and_then(Value::as_object);
    let gemini_thinking = gen_cfg
        .and_then(|g| g.get("thinkingConfig").or_else(|| g.get("thinking_config")))
        .and_then(Value::as_object);
    let gemini_fn_call_cfg = gem_root
        .get("toolConfig")
        .or_else(|| gem_root.get("tool_config"))
        .and_then(Value::as_object)
        .and_then(|tc| {
            tc.get("functionCallingConfig")
                .or_else(|| tc.get("function_calling_config"))
        })
        .and_then(Value::as_object);

    if cfg.model_in_body.is_none() {
        cfg.model_in_body = trimmed_non_empty_str(gem_root.get("model"));
    }
    if cfg.temperature.is_none() {
        cfg.temperature = gen_cfg.and_then(|g| finite_f64(g.get("temperature")));
    }
    if cfg.top_p.is_none() {
        cfg.top_p = gen_cfg.and_then(|g| finite_f64(g.get("topP").or_else(|| g.get("top_p"))));
    }
    if cfg.max_output_tokens.is_none() {
        cfg.max_output_tokens = gen_cfg.and_then(|g| {
            non_neg_u64(
                g.get("maxOutputTokens")
                    .or_else(|| g.get("max_output_tokens")),
            )
        });
    }
    if cfg.reasoning_effort.is_none() {
        cfg.reasoning_effort = gemini_thinking
            .and_then(|t| {
                trimmed_non_empty_str(t.get("thinkingLevel").or_else(|| t.get("thinking_level")))
            })
            .map(|s| s.to_ascii_lowercase());
    }
    if cfg.thinking_budget.is_none() {
        cfg.thinking_budget = gemini_thinking.and_then(|t| {
            non_neg_u64(t.get("thinkingBudget").or_else(|| t.get("thinking_budget")))
        });
    }
    if cfg.tool_choice.is_none() {
        cfg.tool_choice = normalize_gemini_tool_choice(gemini_fn_call_cfg);
    }
    if cfg.response_format.is_none() {
        cfg.response_format = normalize_gemini_response_format(gen_cfg);
    }
    if cfg.prompt_cache_key.is_none() {
        cfg.prompt_cache_key = trimmed_non_empty_str(
            gem_root
                .get("cachedContent")
                .or_else(|| gem_root.get("cached_content")),
        );
    }
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extracts_chat_and_responses_config_variants() {
        let chat = json!({
            "model": "gpt-4o-2024-11-20",
            "stream": true,
            "temperature": 0.2,
            "max_completion_tokens": 4096,
            "max_tokens": 1024,
            "reasoning_effort": "medium",
            "thinking": {"budget_tokens": 8000},
            "tool_choice": {"type": "function", "function": {"name": "read_file"}},
            "parallel_tool_calls": false,
            "response_format": {"type": "json_schema", "json_schema": {"name": "Answer"}},
            "prompt_cache_key": "sess-1",
            "prompt_cache_retention": "24h",
            "service_tier": "default"
        });
        let cfg = extract_chat_request_config(chat.as_object().expect("obj"));
        assert_eq!(cfg.model_in_body.as_deref(), Some("gpt-4o-2024-11-20"));
        assert_eq!(cfg.stream, Some(true));
        assert_eq!(cfg.temperature, Some(0.2));
        assert_eq!(cfg.top_p, None);
        assert_eq!(cfg.max_output_tokens, Some(4096));
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(cfg.thinking_budget, Some(8000));
        assert_eq!(cfg.tool_choice.as_deref(), Some("function:read_file"));
        assert_eq!(cfg.parallel_tool_calls, Some(false));
        assert_eq!(cfg.response_format.as_deref(), Some("json_schema:Answer"));
        assert_eq!(cfg.prompt_cache_key.as_deref(), Some("sess-1"));
        assert_eq!(cfg.prompt_cache_retention.as_deref(), Some("24h"));
        assert_eq!(cfg.service_tier.as_deref(), Some("default"));

        let resp = json!({
            "max_output_tokens": 16384,
            "reasoning": {"effort": "high", "budget_tokens": 12000},
            "tool_choice": {"type": "mcp", "server_label": "jira"},
            "text": {"format": {"type": "json_schema", "name": "Plan"}},
            "truncation": {"type": "auto"},
            "previous_response_id": "resp_123"
        });
        let rcfg = extract_responses_request_config(resp.as_object().expect("obj"));
        assert_eq!(rcfg.max_output_tokens, Some(16384));
        assert_eq!(rcfg.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(rcfg.thinking_budget, Some(12000));
        assert_eq!(rcfg.tool_choice.as_deref(), Some("mcp:jira"));
        assert_eq!(rcfg.response_format.as_deref(), Some("json_schema:Plan"));
        assert_eq!(rcfg.truncation.as_deref(), Some("auto"));
        assert_eq!(rcfg.previous_response_id.as_deref(), Some("resp_123"));

        let user_prefix = json!({
            "prompt_cache_key": "__SPOLIA_SPAN_user_key",
            "service_tier": "\u{0000}SPOLIA_TXT\u{0000}internal"
        });
        let pcfg = extract_common_request_config(user_prefix.as_object().expect("obj"));
        assert_eq!(
            pcfg.prompt_cache_key.as_deref(),
            Some("__SPOLIA_SPAN_user_key")
        );
        assert_eq!(pcfg.service_tier, None);
    }
}
