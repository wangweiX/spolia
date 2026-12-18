//! Wire-protocol detection and Responses server-held history reference extraction.
//!
//! Normalizes endpoint paths, rejects non-dialog routes, and extracts Responses server-held history references.

use serde_json::Value;

use crate::protocols::responses_items::extract_conversation_id;
use crate::registry::protocol::{DetectContext, JsonObject, ProtocolDetection};
use crate::tools::schemas::GEMINI_HOSTED_TOOL_KEYS;
use crate::types::WireRole;
use crate::types::json_util::first_non_empty_str;

const NON_DIALOG_ENDPOINT_SUFFIXES: [&str; 11] = [
    "/embeddings",
    "/moderations",
    "/rerank",
    "/audio/speech",
    "/audio/transcriptions",
    "/audio/translations",
    "/images/generations",
    "/images/edits",
    "/images/variations",
    ":embedcontent",
    ":batchembedcontents",
];

pub(crate) const RESPONSES_ENDPOINT_SUFFIXES: [&str; 2] = ["/responses", "/responses/compact"];

pub(crate) const NON_DIALOG_PAYLOAD_KEYS: [&str; 3] = ["encoding_format", "dimensions", "voice"];

pub(crate) const NON_DIALOG_MODEL_MARKERS: [&str; 10] = [
    "embed",
    "bge-",
    "gte-",
    "e5-",
    "voyage-",
    "m3e-",
    "moderation",
    "rerank",
    "tts",
    "whisper",
];

pub(crate) const RESPONSES_EXCLUSIVE_KEYS: [&str; 9] = [
    "instructions",
    "previous_response_id",
    "additional_tools",
    "max_output_tokens",
    "text",
    "include",
    "truncation",
    "background",
    "conversation",
];

/// Normalizes an HTTP endpoint URL or path into a lowercase path with trailing slashes stripped.
#[must_use]
pub fn normalize_endpoint_path(request_endpoint: Option<&str>) -> String {
    let Some(raw) = request_endpoint else {
        return String::new();
    };
    let stripped = raw.trim();
    if stripped.is_empty() {
        return String::new();
    }
    let without_frag = stripped.split_once('#').map_or(stripped, |(head, _)| head);
    let without_query = without_frag
        .split_once('?')
        .map_or(without_frag, |(head, _)| head);
    let path = if let Some((_, after_scheme)) = without_query.split_once("://") {
        match after_scheme.find('/') {
            Some(slash_idx) => &after_scheme[slash_idx..],
            None => "",
        }
    } else {
        without_query
    };
    path.trim_end_matches('/').to_ascii_lowercase()
}

/// Returns true when `clean_path` matches a known non-dialog endpoint suffix.
#[must_use]
pub fn is_non_dialog_endpoint(clean_path: &str) -> bool {
    !clean_path.is_empty()
        && NON_DIALOG_ENDPOINT_SUFFIXES
            .iter()
            .any(|suffix| clean_path.ends_with(suffix))
}

/// Returns true when `clean_path` identifies an Anthropic Messages endpoint.
#[must_use]
pub(crate) fn is_anthropic_messages_endpoint(clean_path: &str) -> bool {
    clean_path.ends_with("/messages") || clean_path.ends_with("/messages/count_tokens")
}

/// Returns true when `clean_path` identifies a Google Gemini `generateContent` / `countTokens` endpoint.
#[must_use]
pub(crate) fn is_gemini_generate_content_endpoint(clean_path: &str) -> bool {
    clean_path.ends_with(":generatecontent")
        || clean_path.ends_with(":streamgeneratecontent")
        || clean_path.ends_with(":counttokens")
        || clean_path.ends_with("/generatecontent")
        || clean_path.ends_with("/streamgeneratecontent")
}

const GEMINI_PART_OBJECT_KEYS: [&str; 12] = [
    "inlineData",
    "inline_data",
    "fileData",
    "file_data",
    "functionCall",
    "function_call",
    "functionResponse",
    "function_response",
    "executableCode",
    "executable_code",
    "codeExecutionResult",
    "code_execution_result",
];

const GEMINI_THOUGHT_SIG_KEYS: [&str; 2] = ["thoughtSignature", "thought_signature"];

/// Returns true when `obj` carries at least one native Gemini `Part` oneof or thinking marker key.
#[must_use]
pub(crate) fn is_gemini_part_marker_obj(obj: &JsonObject) -> bool {
    obj.get("text").is_some_and(Value::is_string)
        || GEMINI_PART_OBJECT_KEYS
            .iter()
            .any(|k| obj.get(*k).is_some_and(Value::is_object))
        || GEMINI_THOUGHT_SIG_KEYS
            .iter()
            .any(|k| obj.get(*k).is_some_and(Value::is_string))
        || obj.get("thought").is_some_and(Value::is_boolean)
}

/// Returns true when a Gemini `Part` carries any non-text sibling key that disqualifies plain-text elision.
#[must_use]
pub(crate) fn has_non_text_gemini_part_key(obj: &JsonObject) -> bool {
    obj.get("thought").and_then(Value::as_bool) == Some(true)
        || GEMINI_THOUGHT_SIG_KEYS.iter().any(|k| obj.contains_key(*k))
        || GEMINI_PART_OBJECT_KEYS.iter().any(|k| obj.contains_key(*k))
}

/// Returns true when `raw_type` matches an Anthropic versioned built-in server tool type.
#[must_use]
pub(crate) fn is_anthropic_builtin_tool_type(raw_type: &str) -> bool {
    let lower = raw_type.trim().to_ascii_lowercase();
    const PREFIXES: [&str; 8] = [
        "bash_20",
        "text_editor_20",
        "computer_20",
        "web_search_20",
        "web_fetch_20",
        "code_execution_20",
        "memory_20",
        "tool_search_tool_",
    ];
    PREFIXES.iter().any(|p| lower.starts_with(p))
}

const ANTHROPIC_SERVER_TOOL_RESULT_TYPES: [&str; 6] = [
    "web_search_tool_result",
    "web_fetch_tool_result",
    "code_execution_tool_result",
    "bash_code_execution_tool_result",
    "text_editor_code_execution_tool_result",
    "tool_search_tool_result",
];

/// Returns true when lowercased `block_type` is an Anthropic server-executed tool result block.
#[inline]
#[must_use]
pub(crate) fn is_anthropic_server_tool_result_type(lower: &str) -> bool {
    ANTHROPIC_SERVER_TOOL_RESULT_TYPES.contains(&lower)
}

/// Returns true when lowercased `block_type` is an Anthropic Messages exclusive content block type.
#[must_use]
pub(crate) fn is_anthropic_exclusive_block_type(block_type: &str) -> bool {
    matches!(
        block_type,
        "tool_use"
            | "tool_result"
            | "thinking"
            | "redacted_thinking"
            | "server_tool_use"
            | "web_search_tool_result"
            | "web_fetch_tool_result"
            | "code_execution_tool_result"
            | "bash_code_execution_tool_result"
            | "text_editor_code_execution_tool_result"
            | "tool_search_tool_result"
            | "mcp_tool_use"
            | "mcp_tool_result"
            | "document"
            | "search_result"
            | "container_upload"
            | "compaction"
    )
}

/// Returns true when `raw_type` is exclusive to OpenAI Chat Completions content blocks.
#[inline]
#[must_use]
pub(crate) fn is_openai_chat_exclusive_part_type(raw_type: &str) -> bool {
    let t = raw_type.trim();
    t.eq_ignore_ascii_case("image_url")
        || t.eq_ignore_ascii_case("input_audio")
        || t.eq_ignore_ascii_case("file")
        || t.eq_ignore_ascii_case("video_url")
}

fn has_openai_chat_veto(payload: &JsonObject, messages: &[Value]) -> bool {
    let tool_veto = payload
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| {
            tools.iter().any(|t| {
                t.as_object().is_some_and(|o| {
                    !o.contains_key("input_schema")
                        && o.get("function").is_some_and(Value::is_object)
                        && o.get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|s| s.trim().eq_ignore_ascii_case("function"))
                })
            })
        });
    tool_veto
        || messages.iter().any(|m| {
            let Some(msg) = m.as_object() else {
                return false;
            };
            msg.get("role")
                .and_then(Value::as_str)
                .is_some_and(|r| WireRole::parse(r).is_openai_chat_exclusive())
                || msg.get("tool_calls").is_some_and(Value::is_array)
                || msg.get("function_call").is_some_and(Value::is_object)
                || msg
                    .get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|blocks| {
                        blocks.iter().any(|b| {
                            b.as_object()
                                .and_then(|o| o.get("type"))
                                .and_then(Value::as_str)
                                .is_some_and(is_openai_chat_exclusive_part_type)
                        })
                    })
        })
}

/// Classifies whether `ctx` belongs to Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`, or Bedrock/Vertex native payloads).
#[must_use]
pub fn detect_anthropic_messages(ctx: &DetectContext<'_>) -> ProtocolDetection {
    let clean_path = normalize_endpoint_path(ctx.request_endpoint);
    if is_non_dialog_endpoint(&clean_path) {
        return ProtocolDetection::RejectNonDialog { reason: None };
    }
    if clean_path.ends_with("/chat/completions")
        || is_gemini_generate_content_endpoint(&clean_path)
        || RESPONSES_ENDPOINT_SUFFIXES
            .iter()
            .any(|suffix| clean_path.ends_with(suffix))
    {
        return ProtocolDetection::NoMatch;
    }
    let Some(messages) = ctx.payload.get("messages").and_then(Value::as_array) else {
        return ProtocolDetection::NoMatch;
    };
    if is_anthropic_messages_endpoint(&clean_path) {
        return ProtocolDetection::Matched;
    }

    let p = ctx.payload;
    if p.contains_key("anthropic_version")
        || p.contains_key("anthropic_beta")
        || p.get("system")
            .is_some_and(|v| v.is_string() || v.is_array())
        || p.get("output_config").is_some_and(Value::is_object)
        || p.get("context_management").is_some_and(Value::is_object)
        || p.get("mcp_servers").is_some_and(Value::is_array)
    {
        return ProtocolDetection::Matched;
    }
    if has_openai_chat_veto(p, messages) {
        return ProtocolDetection::NoMatch;
    }
    if p.get("cache_control").is_some_and(Value::is_object) {
        return ProtocolDetection::Matched;
    }

    let has_tool_marker = ctx
        .payload
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| {
            tools.iter().any(|t| {
                t.as_object().is_some_and(|obj| {
                    obj.contains_key("input_schema")
                        || obj.get("cache_control").is_some_and(Value::is_object)
                        || obj
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(is_anthropic_builtin_tool_type)
                })
            })
        });
    if has_tool_marker {
        return ProtocolDetection::Matched;
    }

    let has_msg_marker = messages.iter().any(|m| {
        let Some(msg) = m.as_object() else {
            return false;
        };
        if msg.get("cache_control").is_some_and(Value::is_object) {
            return true;
        }
        msg.get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|b| {
                    let Some(obj) = b.as_object() else {
                        return false;
                    };
                    if obj.get("cache_control").is_some_and(Value::is_object) {
                        return true;
                    }
                    let btype = obj
                        .get("type")
                        .and_then(Value::as_str)
                        .map_or("", str::trim)
                        .to_ascii_lowercase();
                    is_anthropic_exclusive_block_type(&btype)
                        || (btype == "image" && obj.get("source").is_some_and(Value::is_object))
                })
            })
    });
    if has_msg_marker {
        return ProtocolDetection::Matched;
    }

    ProtocolDetection::NoMatch
}

fn is_non_empty_gemini_system_instruction(val: Option<&Value>) -> bool {
    match val {
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Object(obj)) => !obj.is_empty(),
        Some(Value::Array(arr)) => !arr.is_empty(),
        _ => false,
    }
}

/// Unwraps an official Gemini `:countTokens` `generateContentRequest` / `generate_content_request`
/// root wrapper when top-level `messages`, `input`, and `contents` are absent.
#[must_use]
pub(crate) fn unwrap_gemini_root(payload: &JsonObject) -> (&JsonObject, bool) {
    if !payload.contains_key("messages")
        && !payload.contains_key("input")
        && !payload.contains_key("contents")
        && let Some(inner) = payload
            .get("generateContentRequest")
            .or_else(|| payload.get("generate_content_request"))
            .and_then(Value::as_object)
    {
        return (inner, true);
    }
    (payload, false)
}

fn has_gemini_tool_marker(payload: &JsonObject) -> bool {
    payload
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| {
            tools.iter().any(|t| {
                t.as_object().is_some_and(|obj| {
                    obj.get("functionDeclarations")
                        .or_else(|| obj.get("function_declarations"))
                        .is_some_and(Value::is_array)
                        || GEMINI_HOSTED_TOOL_KEYS
                            .iter()
                            .any(|k| obj.get(*k).is_some_and(Value::is_object))
                })
            })
        })
}

/// Classifies whether `ctx` belongs to Google Gemini `generateContent` / `streamGenerateContent` / `countTokens`.
#[must_use]
pub fn detect_gemini_generate_content(ctx: &DetectContext<'_>) -> ProtocolDetection {
    let clean_path = normalize_endpoint_path(ctx.request_endpoint);
    if is_non_dialog_endpoint(&clean_path) {
        return ProtocolDetection::RejectNonDialog { reason: None };
    }
    if clean_path.ends_with("/chat/completions")
        || is_anthropic_messages_endpoint(&clean_path)
        || RESPONSES_ENDPOINT_SUFFIXES
            .iter()
            .any(|suffix| clean_path.ends_with(suffix))
    {
        return ProtocolDetection::NoMatch;
    }
    if ctx.payload.get("messages").is_some_and(Value::is_array) {
        return ProtocolDetection::NoMatch;
    }

    let is_gemini_ep = is_gemini_generate_content_endpoint(&clean_path);
    let (eff, is_wrapped) = unwrap_gemini_root(ctx.payload);
    let is_ep_or_wrapped = is_gemini_ep || is_wrapped;
    let sys_inst = eff
        .get("systemInstruction")
        .or_else(|| eff.get("system_instruction"));
    let has_cached_content = eff
        .get("cachedContent")
        .or_else(|| eff.get("cached_content"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());

    match eff.get("contents") {
        Some(Value::Array(contents)) => {
            if is_ep_or_wrapped || has_cached_content {
                return ProtocolDetection::Matched;
            }
            let has_root_marker = sys_inst
                .is_some_and(|v| v.is_object() || v.is_string() || v.is_array())
                || eff
                    .get("generationConfig")
                    .or_else(|| eff.get("generation_config"))
                    .is_some_and(Value::is_object)
                || eff
                    .get("toolConfig")
                    .or_else(|| eff.get("tool_config"))
                    .is_some_and(Value::is_object)
                || eff
                    .get("safetySettings")
                    .or_else(|| eff.get("safety_settings"))
                    .is_some_and(Value::is_array);
            if has_root_marker || has_gemini_tool_marker(eff) {
                return ProtocolDetection::Matched;
            }
            let has_content_marker = contents.iter().any(|c| {
                c.as_object().is_some_and(|obj| {
                    obj.get("parts").is_some_and(Value::is_array) || is_gemini_part_marker_obj(obj)
                })
            });
            if has_content_marker {
                return ProtocolDetection::Matched;
            }
            ProtocolDetection::NoMatch
        }
        None | Some(Value::Null) => {
            if ctx.payload.contains_key("messages")
                || ctx.payload.contains_key("input")
                || eff.contains_key("messages")
                || eff.contains_key("input")
            {
                return ProtocolDetection::NoMatch;
            }
            if has_cached_content
                || (is_ep_or_wrapped
                    && (is_non_empty_gemini_system_instruction(sys_inst)
                        || has_gemini_tool_marker(eff)))
            {
                return ProtocolDetection::Matched;
            }
            ProtocolDetection::NoMatch
        }
        _ => ProtocolDetection::NoMatch,
    }
}

/// Classifies whether `ctx` belongs to OpenAI Chat Completions (or is a known non-dialog endpoint).
#[must_use]
pub fn detect_openai_chat(ctx: &DetectContext<'_>) -> ProtocolDetection {
    let clean_path = normalize_endpoint_path(ctx.request_endpoint);
    if is_non_dialog_endpoint(&clean_path) {
        return ProtocolDetection::RejectNonDialog { reason: None };
    }
    if ctx.payload.get("messages").is_some_and(Value::is_array) {
        return ProtocolDetection::Matched;
    }
    ProtocolDetection::NoMatch
}

/// Classifies whether `ctx` belongs to OpenAI Responses API (or is a known non-dialog payload).
#[must_use]
pub fn detect_openai_responses(ctx: &DetectContext<'_>) -> ProtocolDetection {
    let clean_path = normalize_endpoint_path(ctx.request_endpoint);
    if is_non_dialog_endpoint(&clean_path) {
        return ProtocolDetection::RejectNonDialog { reason: None };
    }
    if NON_DIALOG_PAYLOAD_KEYS
        .iter()
        .any(|key| ctx.payload.contains_key(*key))
    {
        return ProtocolDetection::RejectNonDialog { reason: None };
    }

    let is_responses_endpoint = RESPONSES_ENDPOINT_SUFFIXES
        .iter()
        .any(|suffix| clean_path.ends_with(suffix));
    let is_chat_completions_endpoint = clean_path.ends_with("/chat/completions");

    let model_lower = ctx
        .payload
        .get("model")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if !model_lower.is_empty()
        && !is_responses_endpoint
        && NON_DIALOG_MODEL_MARKERS
            .iter()
            .any(|marker| model_lower.contains(marker))
    {
        return ProtocolDetection::RejectNonDialog { reason: None };
    }

    let has_exclusive_signal = RESPONSES_EXCLUSIVE_KEYS
        .iter()
        .any(|key| ctx.payload.contains_key(*key));

    match ctx.payload.get("input") {
        Some(Value::Array(arr)) => {
            if !arr.is_empty() {
                let has_typed_or_role_item = arr.iter().any(|item| {
                    item.as_object()
                        .is_some_and(|obj| obj.contains_key("type") || obj.contains_key("role"))
                });
                if (is_responses_endpoint || !is_chat_completions_endpoint)
                    && has_typed_or_role_item
                {
                    return ProtocolDetection::Matched;
                }
                return ProtocolDetection::NoMatch;
            }
            if is_responses_endpoint || (!is_chat_completions_endpoint && has_exclusive_signal) {
                return ProtocolDetection::Matched;
            }
            ProtocolDetection::NoMatch
        }
        Some(Value::String(_)) => {
            if is_responses_endpoint || (!is_chat_completions_endpoint && has_exclusive_signal) {
                return ProtocolDetection::Matched;
            }
            ProtocolDetection::NoMatch
        }
        None | Some(Value::Null) => {
            if is_chat_completions_endpoint {
                return ProtocolDetection::NoMatch;
            }
            if first_non_empty_str(ctx.payload, &["previous_response_id"]).is_some()
                || extract_conversation_id(ctx.payload).is_some()
            {
                return ProtocolDetection::Matched;
            }
            match ctx.payload.get("instructions") {
                Some(Value::String(s)) if !s.trim().is_empty() => ProtocolDetection::Matched,
                Some(Value::Array(arr)) if !arr.is_empty() => ProtocolDetection::Matched,
                _ => ProtocolDetection::NoMatch,
            }
        }
        _ => ProtocolDetection::NoMatch,
    }
}
