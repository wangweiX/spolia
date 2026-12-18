//! Google Gemini `generateContent` pre-extraction IR and top-level `systemInstruction` / `contents` coordinator.
//!
//! Pairs with [`crate::protocols::gemini_turn_preextract`] to build causal tool-call links and
//! zero-copy owned turn events strictly below 600 lines.

use serde_json::Value;

use crate::locale::Locale;
use crate::media::slot::{ObjectSlot, ValueSlot};
use crate::protocols::anthropic_media::{
    ExtractedBlockBody, MediaExtractEnv, walk_content_item_slot,
};
use crate::protocols::gemini_media::{
    MAX_GEMINI_MEDIA_DEPTH, get_camel_or_snake, push_gemini_file_data_part,
    push_gemini_inline_data_part,
};
use crate::protocols::gemini_turn_preextract::{TurnPreExtractCtx, preextract_single_content};
use crate::registry::protocol::JsonObject;
use crate::registry::vision::VisionRegistry;
use crate::tools::linkage::{AssistantCallEntry, CausalStep, ToolCallRegistry};
use crate::tools::tool_error::inspect_json_object_wire_error;
use crate::tools::xml_defs::extract_xml_tools_with_override;
use crate::types::json_util::{dump_bounded_json_split, format_bounded_json};
use crate::types::media_scope::MediaElideScope;
use crate::types::{
    ChunkBody, ExtractedMedia, MediaSlotCounter, ModalityWeights, WireRole, count_utf8_chars,
};

pub(crate) struct PreparedGeminiSystem {
    pub(crate) content: ChunkBody,
    pub(crate) precomputed_span_id: Option<u32>,
    pub(crate) weights: ModalityWeights,
    pub(crate) media: Vec<ExtractedMedia>,
    pub(crate) hash_override: Option<String>,
}

pub(crate) enum GeminiTurnEvent {
    UserSegment {
        turn_step: CausalStep,
        content: ChunkBody,
        precomputed_span_id: Option<u32>,
        weights: ModalityWeights,
        media: Vec<ExtractedMedia>,
        hash_override: Option<String>,
        locator: String,
    },
    ToolResult {
        causal_step: CausalStep,
        call_id: Option<String>,
        fallback_name: Option<String>,
        content: ChunkBody,
        precomputed_span_id: Option<u32>,
        compact_token_text: Option<String>,
        weights: ModalityWeights,
        media: Vec<ExtractedMedia>,
        hash_override: Option<String>,
        locator: String,
        wire_error_hint: Option<bool>,
        allow_file_promotion: bool,
    },
    Thinking {
        text: String,
        sig_tokens: u64,
        locator: String,
    },
    EncryptedReasoning {
        enc_chars: usize,
        locator: String,
    },
    ModelText {
        content: ChunkBody,
        precomputed_span_id: Option<u32>,
        sig_tokens: u64,
        weights: ModalityWeights,
        media: Vec<ExtractedMedia>,
        hash_override: Option<String>,
        locator: String,
    },
    FunctionCall {
        call_entry: AssistantCallEntry,
        sig_tokens: u64,
        locator: String,
    },
}

pub(crate) struct PreparedGeminiContent {
    pub(crate) content_idx: usize,
    pub(crate) role: WireRole,
    pub(crate) events: Vec<GeminiTurnEvent>,
}

pub(crate) struct PreparedGeminiPayload {
    pub(crate) system_segments: Vec<PreparedGeminiSystem>,
    pub(crate) contents: Vec<PreparedGeminiContent>,
    pub(crate) registry: ToolCallRegistry,
    pub(crate) xml_tool_defs: Vec<Value>,
}

pub(crate) fn measure_thought_sig_chars(obj: &JsonObject, scope: MediaElideScope<'_>) -> usize {
    get_camel_or_snake(obj, "thoughtSignature", "thought_signature")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map_or(0, |s| {
            scope
                .precomputed_chars(s)
                .unwrap_or_else(|| count_utf8_chars(s))
        })
}

pub(crate) fn extract_response_struct_error_hint(resp_obj: &JsonObject) -> Option<bool> {
    if let Some(hint) = inspect_json_object_wire_error(resp_obj) {
        return Some(hint);
    }
    if let Some(code_val) = resp_obj
        .get("exit_code")
        .or_else(|| resp_obj.get("returncode"))
    {
        if code_val.as_i64().is_some_and(|n| n != 0) || code_val.as_u64().is_some_and(|n| n != 0) {
            return Some(true);
        }
        if code_val.as_i64() == Some(0) {
            return Some(false);
        }
    }
    None
}

pub(crate) fn infer_gemini_role(content_obj: &JsonObject) -> WireRole {
    let explicit = WireRole::from_json(content_obj.get("role"));
    if explicit != WireRole::Empty {
        return explicit;
    }
    let Some(parts) = content_obj.get("parts").and_then(Value::as_array) else {
        return WireRole::User;
    };
    let mut saw_model = false;
    let mut saw_fr = false;
    let mut saw_other = false;
    for p in parts {
        let Some(obj) = p.as_object() else {
            saw_other = true;
            continue;
        };
        if obj.get("thought").and_then(Value::as_bool) == Some(true)
            || get_camel_or_snake(obj, "functionCall", "function_call")
                .is_some_and(Value::is_object)
            || get_camel_or_snake(obj, "executableCode", "executable_code")
                .is_some_and(Value::is_object)
            || get_camel_or_snake(obj, "codeExecutionResult", "code_execution_result")
                .is_some_and(Value::is_object)
        {
            saw_model = true;
        } else if get_camel_or_snake(obj, "functionResponse", "function_response")
            .is_some_and(Value::is_object)
        {
            saw_fr = true;
        } else {
            saw_other = true;
        }
    }
    if saw_model {
        WireRole::Model
    } else if saw_fr && !saw_other {
        WireRole::Function
    } else {
        WireRole::User
    }
}

pub(crate) fn extract_function_response_body(
    fr_slot: &mut ObjectSlot<'_>,
    scope: MediaElideScope<'_>,
) -> (ChunkBody, Option<u32>, Option<String>) {
    let single_key = fr_slot
        .as_ref()
        .get("response")
        .and_then(Value::as_object)
        .filter(|resp| resp.len() == 1)
        .and_then(|resp| {
            let (k, v) = resp.iter().next()?;
            (matches!(k.as_str(), "output" | "result" | "content") && v.is_string())
                .then(|| k.clone())
        });
    if let Some(key) = single_key {
        let (body, span_id) = match fr_slot {
            ObjectSlot::Borrowed(obj) => {
                let raw = obj
                    .get("response")
                    .and_then(Value::as_object)
                    .and_then(|r| r.get(&key))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                scope.resolve_chunk_body_borrowed(raw)
            }
            ObjectSlot::Owned(_) => {
                let text = fr_slot
                    .take_nested_str("response", &key)
                    .unwrap_or_default();
                scope.resolve_chunk_body_owned(text)
            }
        };
        return (body, span_id, None);
    }
    match fr_slot.as_ref().get("response") {
        Some(Value::String(s)) => (ChunkBody::Text(s.clone()), None, None),
        Some(val) if !val.is_null() => {
            let (pretty, compact) = dump_bounded_json_split(val);
            (ChunkBody::Text(pretty), None, compact)
        }
        _ => (ChunkBody::default(), None, None),
    }
}

pub(crate) fn extract_plain_part_into(
    mut slot: ObjectSlot<'_>,
    depth: usize,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    if get_camel_or_snake(slot.as_ref(), "inlineData", "inline_data").is_some_and(Value::is_object)
    {
        push_gemini_inline_data_part(slot, env, slot_counter, acc);
        return;
    }
    if get_camel_or_snake(slot.as_ref(), "fileData", "file_data").is_some_and(Value::is_object) {
        push_gemini_file_data_part(slot.as_ref(), env, acc);
        return;
    }
    if let Some(text) = slot.take_non_empty_str(&["text"]) {
        acc.text.push_text(text);
        return;
    }
    if depth < MAX_GEMINI_MEDIA_DEPTH
        && get_camel_or_snake(slot.as_ref(), "functionResponse", "function_response")
            .is_some_and(Value::is_object)
    {
        extract_nested_fr_parts(slot, depth + 1, env, slot_counter, acc);
        return;
    }
    if !slot.as_ref().is_empty() && slot.as_ref().get("text").is_none() {
        let serialized = format_bounded_json(&Value::Object(slot.as_ref().clone()));
        if !serialized.is_empty() {
            acc.text.push_text(serialized);
        }
    }
}

fn extract_nested_fr_parts(
    part_slot: ObjectSlot<'_>,
    next_depth: usize,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    if let Some(fr_slot) =
        part_slot.get_camel_or_snake_object_slot("functionResponse", "function_response")
    {
        for np in fr_slot.get_array_slots("parts") {
            extract_plain_slot_into(np, next_depth, env, slot_counter, acc);
        }
    }
}

pub(crate) fn extract_plain_slot_into(
    slot: ValueSlot<'_>,
    depth: usize,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    acc: &mut ExtractedBlockBody,
) {
    walk_content_item_slot(slot, acc, &mut |obj_slot, body| {
        if obj_slot.as_ref().get("parts").is_some_and(Value::is_array) {
            if let Some(parts) = obj_slot.get_slot("parts") {
                extract_plain_slot_into(parts, depth, env, slot_counter, body);
            }
        } else {
            extract_plain_part_into(obj_slot, depth, env, slot_counter, body);
        }
    });
}

fn preextract_gemini_system(
    sys_slot: Option<ValueSlot<'_>>,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    xml_tool_defs: &mut Vec<Value>,
) -> Vec<PreparedGeminiSystem> {
    let Some(slot) = sys_slot else {
        return Vec::new();
    };
    let mut acc = ExtractedBlockBody::default();
    extract_plain_slot_into(slot, 0, env, slot_counter, &mut acc);
    if acc.is_empty() {
        return Vec::new();
    }
    let extracted = acc.into_body_parts(env.scope);
    let (cleaned, cleaned_ov, found_tools) =
        extract_xml_tools_with_override(extracted.content.into_text(), extracted.hash_override);
    let kept_span_id = found_tools
        .is_empty()
        .then_some(extracted.precomputed_span_id)
        .flatten();
    if !found_tools.is_empty() {
        xml_tool_defs.extend(found_tools);
    }
    vec![PreparedGeminiSystem {
        content: ChunkBody::Text(cleaned),
        precomputed_span_id: kept_span_id,
        weights: extracted.modality_weights,
        media: extracted.media,
        hash_override: cleaned_ov,
    }]
}

fn preextract_gemini_slot(
    mut root_slot: ObjectSlot<'_>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: &mut MediaSlotCounter,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> PreparedGeminiPayload {
    let env = MediaExtractEnv {
        model_name,
        vision_registry,
        locale,
        scope,
    };
    let mut xml_tool_defs = Vec::new();
    let mut registry = ToolCallRegistry::default();
    let mut causal_step = CausalStep::default();
    let mut contents = Vec::new();

    let system_segments = preextract_gemini_system(
        root_slot.get_camel_or_snake_field_slot_mut("systemInstruction", "system_instruction"),
        &env,
        slot_counter,
        &mut xml_tool_defs,
    );
    let mut turn_ctx = TurnPreExtractCtx {
        env: &env,
        slot_counter,
        registry: &mut registry,
        causal_step: &mut causal_step,
    };
    for (idx, val_slot) in root_slot
        .get_array_slots("contents")
        .into_iter()
        .enumerate()
    {
        contents.push(preextract_single_content(idx, val_slot, &mut turn_ctx));
    }
    PreparedGeminiPayload {
        system_segments,
        contents,
        registry,
        xml_tool_defs,
    }
}

/// Pre-extracts borrowed Gemini `systemInstruction` and `contents` in strict 1:1 inline media slot order.
pub(crate) fn preextract_gemini_payload(
    root: &JsonObject,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: &mut MediaSlotCounter,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> PreparedGeminiPayload {
    preextract_gemini_slot(
        ObjectSlot::Borrowed(root),
        model_name,
        vision_registry,
        slot_counter,
        locale,
        scope,
    )
}

/// Zero-copy owned variant of [`preextract_gemini_payload`] moving large strings without cloning.
pub(crate) fn preextract_gemini_payload_owned(
    root: &mut JsonObject,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: &mut MediaSlotCounter,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> PreparedGeminiPayload {
    preextract_gemini_slot(
        ObjectSlot::Owned(root),
        model_name,
        vision_registry,
        slot_counter,
        locale,
        scope,
    )
}
