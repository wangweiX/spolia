//! OpenAI Responses API (`/v1/responses` and `/v1/responses/compact`) wire protocol adapter.
//!
//! Orchestrates OpenAI Responses payload extraction with strict 1:1 inline media slot traversal.

use std::ops::ControlFlow;

use rustc_hash::FxHashSet;
use serde_json::Value;

use crate::media::elide_dom::PreviewMode;
use crate::media::part_resolvers::resolve_generated_image_source_deferred;
use crate::media::part_resolvers_av::{
    visit_assistant_audio_inline_media_source, visit_content_inline_media_sources,
};
use crate::media::source::CONTENT_PART_TYPES;
use crate::protocols::chat_chunks::{
    AssistantChunkArgs, emit_nonempty_fallback_role_chunk_batched,
    extract_assistant_chunks_owned_batched, push_tool_call_chunk_batched,
    resolve_effective_model_name,
};
use crate::protocols::chat_chunks_user::{
    UserMessageExtractArgs, collect_known_tool_names, extract_user_message_chunks_owned_batched,
};
use crate::protocols::detect::detect_openai_responses;
use crate::protocols::request_config::extract_responses_request_config;
use crate::protocols::responses_emitters::{
    EmitResponsesToolOutputArgs, emit_compaction_chunk_batched, emit_misc_item_chunk_batched,
    emit_tool_output_chunks_batched, flush_standalone_reasonings_batched,
};
use crate::protocols::responses_hosted::{HostedItemArgs, emit_hosted_item_chunks_batched};
use crate::protocols::responses_items::{
    COMPACTION_TYPES, HostedToolKind, PreparedReasoningItem, RESPONSES_TOOL_CALL_TYPES,
    RESPONSES_TOOL_OUTPUT_TYPES, classify_item_type, resolve_message_role,
    resolve_responses_held_history_ref,
};
use crate::protocols::responses_preextract::{
    PreparedResponsesState, coalesce_pending_reasonings, preextract_responses_state,
    preextract_responses_state_owned,
};
use crate::protocols::turn_sink::{ProtocolTurnSink, StandardRoleTurn};
use crate::registry::protocol::{
    BuiltinFastIngress, DetectContext, ExtractContext, ExtractedProtocolPayload, JsonObject,
    ProtocolDetection, WireProtocol,
};
use crate::tools::definitions::{
    ToolDefsSink, extract_all_tools_batched, is_tool_only_system_message,
};
use crate::tools::linkage::CausalStep;
use crate::types::media_scope::{MediaElideScope, ValidatedMediaSource};
use crate::types::{
    ContextCategory, DeclaredToolGroup, MESSAGE_OVERHEAD_TOKENS, MediaSlotCounter, RequestConfig,
    WireRole,
};

fn emit_leading_responses_system_prefix(
    input_items: &[Value],
    state: &mut PreparedResponsesState,
    sink: &mut ProtocolTurnSink<'_>,
) -> usize {
    if let Some(ins_msg) = state.take_instructions() {
        sink.emit_system_turn(ins_msg, None, true);
    }
    let mut first_non_system_idx = 0usize;
    while first_non_system_idx < input_items.len() {
        let Some(item) = input_items[first_non_system_idx].as_object() else {
            break;
        };
        let item_type = classify_item_type(item);
        if matches!(item_type.as_str(), "additional_tools" | "mcp_list_tools") {
            first_non_system_idx += 1;
            continue;
        }
        let role = resolve_message_role(item, &item_type);
        if item_type != "message" || !role.is_system_or_developer() {
            break;
        }
        if is_tool_only_system_message(item) {
            first_non_system_idx += 1;
            continue;
        }
        if let Some(prepared_msg) = state.take_message(first_non_system_idx) {
            sink.emit_system_turn(prepared_msg, None, true);
        }
        first_non_system_idx += 1;
    }
    first_non_system_idx
}

struct ResponsesItemEmitter<'a> {
    known_call_ids: &'a FxHashSet<String>,
    known_tool_names: &'a FxHashSet<String>,
    pending_reasonings: Vec<PreparedReasoningItem>,
    hosted_called_names: Vec<String>,
}

impl ResponsesItemEmitter<'_> {
    fn emit_item(
        &mut self,
        idx: usize,
        item: &JsonObject,
        state: &mut PreparedResponsesState,
        sink: &mut ProtocolTurnSink<'_>,
    ) {
        let item_type = classify_item_type(item);
        let locator = format!("input[{idx}]");
        if matches!(
            item_type.as_str(),
            "additional_tools" | "mcp_list_tools" | "compaction_trigger"
        ) || (item_type == "message" && is_tool_only_system_message(item))
        {
            return;
        }

        if item_type == "reasoning" {
            if let Some(rs_item) = state.take_non_empty_reasoning(idx) {
                self.pending_reasonings.push(rs_item);
            }
            return;
        }

        if !self.pending_reasonings.is_empty()
            && let Some(prepared_msg) = state.take_assistant_message(idx)
        {
            let (coalesced_msg, is_placeholder) =
                coalesce_pending_reasonings(prepared_msg, &mut self.pending_reasonings);
            let call_entries = state.registry().assistant_calls_at(idx);
            sink.cursor = extract_assistant_chunks_owned_batched(
                coalesced_msg,
                AssistantChunkArgs {
                    cursor: sink.cursor,
                    call_entries,
                    source_locator: Some(&locator),
                    reasoning_is_placeholder: is_placeholder,
                },
                sink.ctx,
                &mut sink.chunks,
                &mut sink.batch,
            );
            return;
        }

        if !self.pending_reasonings.is_empty() {
            sink.cursor = flush_standalone_reasonings_batched(
                &mut self.pending_reasonings,
                sink.cursor,
                sink.ctx.locale,
                &mut sink.chunks,
                &mut sink.batch,
            );
        }

        if let Some(prepared_msg) = state.take_message(idx) {
            if let Some(fallback_msg) = sink.emit_standard_role_message(
                prepared_msg,
                StandardRoleTurn {
                    msg_idx: idx,
                    locator: &locator,
                    assistant_locator: Some(&locator),
                    known_call_ids: self.known_call_ids,
                    known_tool_names: self.known_tool_names,
                },
                state.registry_mut(),
            ) {
                sink.cursor = emit_nonempty_fallback_role_chunk_batched(
                    fallback_msg,
                    sink.cursor,
                    &locator,
                    sink.ctx.locale,
                    &mut sink.chunks,
                    &mut sink.batch,
                );
            }
            return;
        }

        if RESPONSES_TOOL_CALL_TYPES.contains(&item_type.as_str())
            || item_type == "mcp_approval_request"
        {
            if let Some(call_entry) = state.tool_call_at(idx) {
                push_tool_call_chunk_batched(
                    call_entry,
                    &locator,
                    sink.cursor.order,
                    sink.ctx.locale,
                    MESSAGE_OVERHEAD_TOKENS,
                    &mut sink.chunks,
                    &mut sink.batch,
                );
                sink.cursor.order += 1;
            }
            return;
        }

        if RESPONSES_TOOL_OUTPUT_TYPES.contains(&item_type.as_str())
            || item_type == "mcp_approval_response"
        {
            sink.cursor.order = emit_tool_output_chunks_batched(
                EmitResponsesToolOutputArgs {
                    item,
                    item_type: &item_type,
                    idx,
                    prepared_output: state.take_media_output(idx),
                    order: sink.cursor.order,
                    locale: sink.ctx.locale,
                },
                state.registry_mut(),
                &mut sink.chunks,
                &mut sink.batch,
            );
            return;
        }

        if let Some(kind) = HostedToolKind::parse(&item_type) {
            let before_hosted = sink.chunks.len();
            sink.cursor.order = emit_hosted_item_chunks_batched(
                HostedItemArgs {
                    item,
                    kind,
                    idx,
                    prepared_output: state.take_media_output(idx),
                    order: sink.cursor.order,
                    locale: sink.ctx.locale,
                },
                &mut sink.chunks,
                &mut sink.batch,
            );
            for c in &sink.chunks[before_hosted..] {
                if c.category == ContextCategory::ToolCall
                    && let Some(ref name) = c.tool_name
                {
                    self.hosted_called_names.push(name.clone());
                }
            }
            return;
        }

        if COMPACTION_TYPES.contains(&item_type.as_str()) {
            sink.cursor.order = emit_compaction_chunk_batched(
                item,
                idx,
                sink.cursor.order,
                sink.ctx.locale,
                &mut sink.chunks,
                &mut sink.batch,
            );
            return;
        }

        sink.cursor.order = emit_misc_item_chunk_batched(
            item,
            &item_type,
            idx,
            sink.cursor.order,
            sink.ctx.locale,
            &mut sink.chunks,
            &mut sink.batch,
        );
    }
}

fn extract_responses_from_state(
    root: &JsonObject,
    mut state: PreparedResponsesState,
    ctx: &ExtractContext<'_>,
) -> ExtractedProtocolPayload {
    let held_history_ref = resolve_responses_held_history_ref(root);
    let input_items: &[Value] = root
        .get("input")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice);
    let mut sink = ProtocolTurnSink::new(ctx);
    let first_non_system_idx =
        emit_leading_responses_system_prefix(input_items, &mut state, &mut sink);

    let tool_start_idx = sink.chunks.len();
    let mut declared_tools: Vec<DeclaredToolGroup> = Vec::new();
    sink.cursor.order = extract_all_tools_batched(
        root,
        &[],
        sink.cursor.order,
        ctx.locale,
        state.extra_tools(),
        &mut ToolDefsSink {
            chunks: &mut sink.chunks,
            declared_tools: &mut declared_tools,
            batch: &mut sink.batch,
        },
    );
    let known_call_ids = state.registry().known_call_ids();
    let known_tool_names =
        collect_known_tool_names(state.registry(), &sink.chunks[tool_start_idx..]);

    if let Some(string_input) = state.take_string_input() {
        let _ = extract_user_message_chunks_owned_batched(
            string_input,
            UserMessageExtractArgs {
                cursor: sink.cursor,
                causal_step: CausalStep::new(0),
                known_call_ids: &known_call_ids,
                known_tool_names: &known_tool_names,
                source_locator: Some("input"),
            },
            state.registry_mut(),
            ctx,
            &mut sink.chunks,
            &mut sink.batch,
        );
        sink.resolve_tokens();
        let linkage = state.into_registry().into_summary();
        return ExtractedProtocolPayload {
            chunks: sink.chunks,
            held_history_ref,
            declared_tools,
            orphan_call_ids: linkage.orphan_call_ids,
            orphan_result_call_ids: linkage.orphan_result_call_ids,
            called_tool_names: linkage.called_tool_names,
        };
    }

    let mut emitter = ResponsesItemEmitter {
        known_call_ids: &known_call_ids,
        known_tool_names: &known_tool_names,
        pending_reasonings: Vec::new(),
        hosted_called_names: Vec::new(),
    };
    for (idx, item_val) in input_items.iter().enumerate().skip(first_non_system_idx) {
        if let Some(item) = item_val.as_object() {
            emitter.emit_item(idx, item, &mut state, &mut sink);
        }
    }
    if !emitter.pending_reasonings.is_empty() {
        let _ = flush_standalone_reasonings_batched(
            &mut emitter.pending_reasonings,
            sink.cursor,
            ctx.locale,
            &mut sink.chunks,
            &mut sink.batch,
        );
    }

    sink.resolve_tokens();

    let mut linkage = state.into_registry().into_summary();
    linkage
        .called_tool_names
        .extend(emitter.hosted_called_names);
    ExtractedProtocolPayload {
        chunks: sink.chunks,
        held_history_ref,
        declared_tools,
        orphan_call_ids: linkage.orphan_call_ids,
        orphan_result_call_ids: linkage.orphan_result_call_ids,
        called_tool_names: linkage.called_tool_names,
    }
}

/// Wire protocol adapter for OpenAI Responses API (`/v1/responses` and `/v1/responses/compact`).
#[derive(Debug, Default, Clone, Copy)]
pub struct OpenAiResponsesProtocol;

impl WireProtocol for OpenAiResponsesProtocol {
    fn id(&self) -> &'static str {
        "openai_responses"
    }

    fn __spolia_builtin_fast_ingress(&self) -> BuiltinFastIngress {
        BuiltinFastIngress(Some(self.id()))
    }

    fn priority(&self) -> i32 {
        90
    }

    fn supports_capability(&self, normalized_capability: &str) -> bool {
        matches!(
            normalized_capability,
            "chat" | "responses" | "response" | "openai_responses"
        )
    }

    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection {
        detect_openai_responses(ctx)
    }

    fn extract_request_config(&self, root: &JsonObject) -> Option<RequestConfig> {
        Some(extract_responses_request_config(root))
    }

    fn extract(&self, root: &JsonObject, ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        let model_name =
            resolve_effective_model_name(root, ctx.fallback_model_name, ctx.upstream_model_name);
        let mut slot_counter = MediaSlotCounter::new();
        let state = preextract_responses_state(root, &model_name, ctx, &mut slot_counter);
        extract_responses_from_state(root, state, ctx)
    }

    fn extract_owned(
        &self,
        mut root: JsonObject,
        ctx: &ExtractContext<'_>,
    ) -> ExtractedProtocolPayload {
        let model_name =
            resolve_effective_model_name(&root, ctx.fallback_model_name, ctx.upstream_model_name);
        let mut slot_counter = MediaSlotCounter::new();
        let state =
            preextract_responses_state_owned(&mut root, &model_name, ctx, &mut slot_counter);
        extract_responses_from_state(&root, state, ctx)
    }

    fn visit_inline_media<'a>(
        &self,
        root: &'a JsonObject,
        include_preview: bool,
        visitor: &mut dyn FnMut(ValidatedMediaSource<'a>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        if let Some(instructions @ Value::Array(_)) = root.get("instructions") {
            visit_content_inline_media_sources(Some(instructions), include_preview, visitor)?;
        }
        let Some(raw_input) = root.get("input").and_then(Value::as_array) else {
            return ControlFlow::Continue(());
        };
        let mode = PreviewMode::from_include_preview(include_preview);
        for item_val in raw_input {
            let Some(item) = item_val.as_object() else {
                continue;
            };
            let item_type = classify_item_type(item);
            if matches!(item_type.as_str(), "message" | "agent_message") {
                if item_type == "message" && is_tool_only_system_message(item) {
                    continue;
                }
                visit_content_inline_media_sources(item.get("content"), include_preview, visitor)?;
                if resolve_message_role(item, &item_type) == WireRole::Assistant {
                    visit_assistant_audio_inline_media_source(item, include_preview, visitor)?;
                }
            } else if CONTENT_PART_TYPES.contains(&item_type.as_str()) {
                visit_content_inline_media_sources(Some(item_val), include_preview, visitor)?;
            } else if RESPONSES_TOOL_OUTPUT_TYPES.contains(&item_type.as_str())
                || item_type == "mcp_call"
            {
                visit_content_inline_media_sources(item.get("output"), include_preview, visitor)?;
            } else if item_type == "code_interpreter_call" {
                if let Some(outputs @ Value::Array(_)) = item.get("outputs") {
                    visit_content_inline_media_sources(Some(outputs), include_preview, visitor)?;
                }
            } else if item_type == "image_generation_call" {
                let (gen_src, _) = resolve_generated_image_source_deferred(
                    item.get("result"),
                    item.get("output_format"),
                    mode,
                    MediaElideScope::NONE,
                );
                if gen_src.is_inline_binary() {
                    visitor(gen_src)?;
                }
            }
        }
        ControlFlow::Continue(())
    }
}
