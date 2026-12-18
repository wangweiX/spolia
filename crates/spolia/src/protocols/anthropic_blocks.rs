//! Anthropic Messages pre-extraction IR and top-level `system` / `messages` coordinator.
//!
//! Pairs with [`crate::protocols::anthropic_msg_preextract`] to build causal tool-call links,
//! `cache_control` boundaries, and zero-copy owned message events strictly below 600 lines.

use serde_json::Value;

use crate::locale::Locale;
use crate::media::slot::{ObjectSlot, ValueSlot};
use crate::media::weights_parts::ExtractedContentBody;
use crate::protocols::anthropic_media::{ExtractedBlockBody, MediaExtractEnv};
use crate::protocols::anthropic_media_extract::extract_content_slot_into;
use crate::protocols::anthropic_msg_preextract::{MessagePreExtractCtx, preextract_single_message};
use crate::registry::protocol::JsonObject;
use crate::registry::vision::VisionRegistry;
use crate::tools::linkage::{AssistantCallEntry, CausalStep, ToolCallRegistry};
use crate::tools::xml_defs::extract_xml_tools_with_override;
use crate::types::media_scope::MediaElideScope;
use crate::types::request_config::parse_cache_control;
use crate::types::{
    ChunkBody, ChunkCacheBreakpoint, ExtractedMedia, MediaSlotCounter, ModalityWeights, WireRole,
};

pub(crate) struct PreparedSystemSegment {
    pub(crate) content: ChunkBody,
    pub(crate) precomputed_span_id: Option<u32>,
    pub(crate) weights: ModalityWeights,
    pub(crate) media: Vec<ExtractedMedia>,
    pub(crate) hash_override: Option<String>,
    pub(crate) subtitle: Option<String>,
    pub(crate) cache_breakpoint: Option<ChunkCacheBreakpoint>,
}

pub(crate) enum AnthropicMsgEvent {
    UserSegment {
        turn_step: CausalStep,
        content: ChunkBody,
        precomputed_span_id: Option<u32>,
        weights: ModalityWeights,
        media: Vec<ExtractedMedia>,
        hash_override: Option<String>,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    },
    ToolResult {
        causal_step: CausalStep,
        call_id: Option<String>,
        fallback_name: Option<String>,
        content: ChunkBody,
        precomputed_span_id: Option<u32>,
        weights: ModalityWeights,
        media: Vec<ExtractedMedia>,
        hash_override: Option<String>,
        locator: String,
        wire_error_hint: Option<bool>,
        allow_file_promotion: bool,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    },
    Thinking {
        text: String,
        sig_tokens: u64,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    },
    RedactedThinking {
        enc_chars: usize,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    },
    AssistantText {
        content: ChunkBody,
        precomputed_span_id: Option<u32>,
        weights: ModalityWeights,
        media: Vec<ExtractedMedia>,
        hash_override: Option<String>,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    },
    ToolUse {
        call_entry: AssistantCallEntry,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    },
    Compaction {
        text: String,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    },
}

pub(crate) struct PreparedAnthropicMessage {
    pub(crate) msg_idx: usize,
    pub(crate) role: WireRole,
    pub(crate) msg_cache_control: Option<ChunkCacheBreakpoint>,
    pub(crate) events: Vec<AnthropicMsgEvent>,
}

pub(crate) struct PreparedAnthropicPayload {
    pub(crate) system_segments: Vec<PreparedSystemSegment>,
    pub(crate) messages: Vec<PreparedAnthropicMessage>,
    pub(crate) registry: ToolCallRegistry,
    pub(crate) xml_tool_defs: Vec<Value>,
}

fn build_system_segment(
    parts: ExtractedContentBody,
    subtitle: Option<String>,
    cache_breakpoint: Option<ChunkCacheBreakpoint>,
    xml_tool_defs: &mut Vec<Value>,
) -> PreparedSystemSegment {
    let ExtractedContentBody {
        content: body,
        precomputed_span_id: span_id,
        modality_weights: weights,
        media,
        hash_override,
    } = parts;
    let (cleaned, cleaned_ov, found_tools) =
        extract_xml_tools_with_override(body.into_text(), hash_override);
    let kept_span_id = found_tools.is_empty().then_some(span_id).flatten();
    if !found_tools.is_empty() {
        xml_tool_defs.extend(found_tools);
    }
    PreparedSystemSegment {
        content: ChunkBody::Text(cleaned),
        precomputed_span_id: kept_span_id,
        weights,
        media,
        hash_override: cleaned_ov,
        subtitle,
        cache_breakpoint,
    }
}

fn preextract_system_slot(
    sys_slot: Option<ValueSlot<'_>>,
    env: &MediaExtractEnv<'_>,
    slot_counter: &mut MediaSlotCounter,
    xml_tool_defs: &mut Vec<Value>,
) -> Vec<PreparedSystemSegment> {
    let mut segments = Vec::new();
    let Some(slot) = sys_slot else {
        return segments;
    };
    let items: Vec<ValueSlot<'_>> = match slot {
        ValueSlot::Borrowed(Value::String(s)) => {
            let (content, precomputed_span_id) = env.scope.resolve_chunk_body_borrowed(s);
            segments.push(build_system_segment(
                ExtractedContentBody {
                    content,
                    precomputed_span_id,
                    ..ExtractedContentBody::default()
                },
                None,
                None,
                xml_tool_defs,
            ));
            return segments;
        }
        ValueSlot::Owned(Value::String(s)) => {
            let (content, precomputed_span_id) =
                env.scope.resolve_chunk_body_owned(std::mem::take(s));
            segments.push(build_system_segment(
                ExtractedContentBody {
                    content,
                    precomputed_span_id,
                    ..ExtractedContentBody::default()
                },
                None,
                None,
                xml_tool_defs,
            ));
            return segments;
        }
        other => match other.into_array_items() {
            Some(items) => items,
            None => return segments,
        },
    };
    let multi = items.len() > 1;
    for (idx, item_slot) in items.into_iter().enumerate() {
        let bp = item_slot
            .as_object()
            .and_then(|o| parse_cache_control(o.get("cache_control")));
        let mut acc = ExtractedBlockBody::default();
        extract_content_slot_into(item_slot, 0, env, slot_counter, &mut acc);
        let parts = acc.into_body_parts(env.scope);
        segments.push(build_system_segment(
            parts,
            multi.then(|| format!("system[{idx}]")),
            bp,
            xml_tool_defs,
        ));
    }
    segments
}

fn preextract_anthropic_slot(
    mut root_slot: ObjectSlot<'_>,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: &mut MediaSlotCounter,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> PreparedAnthropicPayload {
    let env = MediaExtractEnv {
        model_name,
        vision_registry,
        locale,
        scope,
    };
    let mut xml_tool_defs = Vec::new();
    let mut registry = ToolCallRegistry::default();
    let mut causal_step = CausalStep::default();
    let mut messages = Vec::new();

    let system_segments = preextract_system_slot(
        root_slot.get_field_slot_mut("system"),
        &env,
        slot_counter,
        &mut xml_tool_defs,
    );
    let mut msg_ctx = MessagePreExtractCtx {
        env: &env,
        slot_counter,
        registry: &mut registry,
        causal_step: &mut causal_step,
    };
    for (msg_idx, msg_val_slot) in root_slot
        .get_array_slots("messages")
        .into_iter()
        .enumerate()
    {
        if let Ok(msg_slot) = msg_val_slot.into_object() {
            messages.push(preextract_single_message(msg_idx, msg_slot, &mut msg_ctx));
        }
    }
    PreparedAnthropicPayload {
        system_segments,
        messages,
        registry,
        xml_tool_defs,
    }
}

/// Pre-extracts borrowed Anthropic `system` and `messages` in strict 1:1 inline media slot order.
pub(crate) fn preextract_anthropic_payload(
    root: &JsonObject,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: &mut MediaSlotCounter,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> PreparedAnthropicPayload {
    preextract_anthropic_slot(
        ObjectSlot::Borrowed(root),
        model_name,
        vision_registry,
        slot_counter,
        locale,
        scope,
    )
}

/// Zero-copy owned variant of [`preextract_anthropic_payload`] moving large strings without cloning.
pub(crate) fn preextract_anthropic_payload_owned(
    root: &mut JsonObject,
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: &mut MediaSlotCounter,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> PreparedAnthropicPayload {
    preextract_anthropic_slot(
        ObjectSlot::Owned(root),
        model_name,
        vision_registry,
        slot_counter,
        locale,
        scope,
    )
}
