//! OpenAI Chat Completions wire protocol adapter.
//!
//! Extracts Chat Completions payloads (including DeepSeek/Qwen extensions) using zero-copy owned DOM moves
//! and single-batch multi-message BPE pre-tokenization.

use std::ops::ControlFlow;

use rustc_hash::FxHashMap;
use serde_json::Value;

use crate::media::part_resolvers_av::visit_message_inline_media_sources;
use crate::protocols::chat_chunks::{
    emit_nonempty_fallback_role_chunk_batched, resolve_effective_model_name,
};
use crate::protocols::chat_chunks_user::collect_known_tool_names;
use crate::protocols::detect::detect_openai_chat;
use crate::protocols::request_config::extract_chat_request_config;
use crate::protocols::turn_sink::{ProtocolTurnSink, StandardRoleTurn};
use crate::registry::protocol::{
    BuiltinFastIngress, DetectContext, ExtractContext, ExtractedProtocolPayload, JsonObject,
    ProtocolDetection, WireProtocol,
};
use crate::tools::definitions::is_tool_only_system_message;
use crate::tools::json_repair::value_to_trimmed_string;
use crate::tools::linkage::{CausalStep, ToolCallRegistry};
use crate::tools::linkage_emit::{
    EmitToolResultRequest, ToolResultProvenance, ToolResultTokenSource,
    emit_tool_result_chunks_batched, extract_wire_error_hint,
};
use crate::tools::preextract::{
    PreExtractedMessage, preextract_messages_and_registry_owned_scoped,
    preextract_messages_and_registry_scoped,
};
use crate::types::json_util::first_non_empty_str;
use crate::types::{
    DeclaredToolGroup, MESSAGE_OVERHEAD_TOKENS, MediaSlotCounter, OriginRole, RequestConfig,
    ValidatedMediaSource, WireRole,
};

fn extract_chat_from_prepared(
    root: &JsonObject,
    messages: &[Value],
    mut prepared: FxHashMap<usize, PreExtractedMessage>,
    mut registry: ToolCallRegistry,
    xml_tool_defs: Vec<Value>,
    ctx: &ExtractContext<'_>,
) -> ExtractedProtocolPayload {
    let mut sink = ProtocolTurnSink::new(ctx);

    let mut first_non_system_idx = 0usize;
    while first_non_system_idx < messages.len() {
        let Some(msg) = messages[first_non_system_idx].as_object() else {
            break;
        };
        if !WireRole::from_json(msg.get("role")).is_system_or_developer() {
            break;
        }
        if is_tool_only_system_message(msg) {
            first_non_system_idx += 1;
            continue;
        }
        if let Some(prepared_msg) = prepared.remove(&first_non_system_idx) {
            sink.emit_system_turn(prepared_msg, None, true);
        }
        first_non_system_idx += 1;
    }

    let mut declared_tools: Vec<DeclaredToolGroup> = Vec::new();
    let (tool_start_idx, _) =
        sink.emit_declared_tools(root, messages, &xml_tool_defs, &mut declared_tools);
    let known_call_ids = registry.known_call_ids();
    let known_tool_names = collect_known_tool_names(&registry, &sink.chunks[tool_start_idx..]);

    for (msg_idx, msg_val) in messages.iter().enumerate().skip(first_non_system_idx) {
        let Some(prepared_msg) = prepared.remove(&msg_idx) else {
            continue;
        };
        let Some(msg) = msg_val.as_object() else {
            continue;
        };
        let locator = format!("messages[{msg_idx}]");
        let Some(prepared_msg) = sink.emit_standard_role_message(
            prepared_msg,
            StandardRoleTurn {
                msg_idx,
                locator: &locator,
                assistant_locator: None,
                known_call_ids: &known_call_ids,
                known_tool_names: &known_tool_names,
            },
            &mut registry,
        ) else {
            continue;
        };
        if prepared_msg.role.is_tool_or_function() {
            let legacy_name_owned = value_to_trimmed_string(msg.get("name"));
            let legacy_name = (!legacy_name_owned.is_empty()).then_some(legacy_name_owned.as_str());
            let offset = prepared_msg.modality_weights.total() + MESSAGE_OVERHEAD_TOKENS;
            sink.cursor.order = emit_tool_result_chunks_batched(
                EmitToolResultRequest {
                    causal_step: CausalStep::new(msg_idx),
                    content: prepared_msg.content,
                    precomputed_span_id: prepared_msg.precomputed_span_id,
                    call_id: first_non_empty_str(msg, &["tool_call_id", "call_id"]),
                    legacy_name,
                    order: sink.cursor.order,
                    modality_weights: prepared_msg.modality_weights,
                    media: prepared_msg.media,
                    hash_override: prepared_msg.hash_override,
                    allow_positional_xml: false,
                    allow_file_promotion: true,
                    source_locator: Some(locator),
                    locale: ctx.locale,
                },
                ToolResultTokenSource::VerbatimText { offset },
                ToolResultProvenance {
                    origin_role: OriginRole::Tool,
                    wire_error_hint: extract_wire_error_hint(msg),
                },
                &mut registry,
                &mut sink.chunks,
                &mut sink.batch,
            );
        } else {
            sink.cursor = emit_nonempty_fallback_role_chunk_batched(
                prepared_msg,
                sink.cursor,
                &locator,
                ctx.locale,
                &mut sink.chunks,
                &mut sink.batch,
            );
        }
    }

    sink.resolve_tokens();

    let linkage = registry.into_summary();
    ExtractedProtocolPayload {
        chunks: sink.chunks,
        held_history_ref: None,
        declared_tools,
        orphan_call_ids: linkage.orphan_call_ids,
        orphan_result_call_ids: linkage.orphan_result_call_ids,
        called_tool_names: linkage.called_tool_names,
    }
}

/// Wire protocol adapter for OpenAI Chat Completions (including DeepSeek/Qwen compatible extensions).
#[derive(Debug, Default, Clone, Copy)]
pub struct OpenAiChatProtocol;

impl WireProtocol for OpenAiChatProtocol {
    fn id(&self) -> &'static str {
        "openai_chat_completions"
    }

    fn __spolia_builtin_fast_ingress(&self) -> BuiltinFastIngress {
        BuiltinFastIngress(Some(self.id()))
    }

    fn priority(&self) -> i32 {
        100
    }

    fn supports_capability(&self, normalized_capability: &str) -> bool {
        matches!(
            normalized_capability,
            "chat" | "chat_completions" | "openai_chat_completions"
        )
    }

    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection {
        detect_openai_chat(ctx)
    }

    fn extract_request_config(&self, root: &JsonObject) -> Option<RequestConfig> {
        Some(extract_chat_request_config(root))
    }

    fn extract(&self, root: &JsonObject, ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        let Some(messages) = root.get("messages").and_then(Value::as_array) else {
            return ExtractedProtocolPayload::default();
        };
        let model_name =
            resolve_effective_model_name(root, ctx.fallback_model_name, ctx.upstream_model_name);
        let mut slot_counter = MediaSlotCounter::new();
        let (prepared, registry, xml_tool_defs) = preextract_messages_and_registry_scoped(
            messages,
            &model_name,
            ctx.vision_registry,
            &mut slot_counter,
            ctx.locale,
            ctx.elide_scope(),
        );
        extract_chat_from_prepared(root, messages, prepared, registry, xml_tool_defs, ctx)
    }

    fn extract_owned(
        &self,
        mut root: JsonObject,
        ctx: &ExtractContext<'_>,
    ) -> ExtractedProtocolPayload {
        let model_name =
            resolve_effective_model_name(&root, ctx.fallback_model_name, ctx.upstream_model_name);
        let mut slot_counter = MediaSlotCounter::new();
        let (prepared, registry, xml_tool_defs) = {
            let Some(messages) = root.get_mut("messages").and_then(Value::as_array_mut) else {
                return ExtractedProtocolPayload::default();
            };
            preextract_messages_and_registry_owned_scoped(
                messages,
                &model_name,
                ctx.vision_registry,
                &mut slot_counter,
                ctx.locale,
                ctx.elide_scope(),
            )
        };
        let Some(messages) = root.get("messages").and_then(Value::as_array) else {
            return ExtractedProtocolPayload::default();
        };
        extract_chat_from_prepared(&root, messages, prepared, registry, xml_tool_defs, ctx)
    }

    fn visit_inline_media<'a>(
        &self,
        root: &'a JsonObject,
        include_preview: bool,
        visitor: &mut dyn FnMut(ValidatedMediaSource<'a>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        let Some(messages) = root.get("messages").and_then(Value::as_array) else {
            return ControlFlow::Continue(());
        };
        for msg_val in messages {
            let Some(msg) = msg_val.as_object() else {
                continue;
            };
            if is_tool_only_system_message(msg) {
                continue;
            }
            visit_message_inline_media_sources(msg, include_preview, visitor)?;
        }
        ControlFlow::Continue(())
    }
}
