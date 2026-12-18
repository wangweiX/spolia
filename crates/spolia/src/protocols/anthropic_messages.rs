//! Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`, Bedrock/Vertex) wire adapter.
//!
//! Emits prompt chunks in Anthropic KV-cache prefix order (`tools` -> `system` -> `messages`),
//! attaches explicit `cache_control` breakpoints, and maintains 1:1 inline media slot traversal.

use std::ops::ControlFlow;

use rustc_hash::FxHashSet;
use serde_json::Value;

use crate::protocols::anthropic_blocks::{
    AnthropicMsgEvent, PreparedAnthropicPayload, preextract_anthropic_payload,
    preextract_anthropic_payload_owned,
};
use crate::protocols::anthropic_media::visit_anthropic_root_inline_media;
use crate::protocols::chat_chunks::{push_tool_call_chunk_batched, resolve_effective_model_name};
use crate::protocols::chat_chunks_user::collect_known_tool_names;
use crate::protocols::detect::detect_anthropic_messages;
use crate::protocols::request_config::extract_anthropic_request_config;
use crate::protocols::turn_sink::{ProtocolTurnSink, SegmentedUserTurn, UserTurnTracker};
use crate::registry::protocol::{
    BuiltinFastIngress, DetectContext, ExtractContext, ExtractedProtocolPayload, JsonObject,
    ProtocolDetection, WireProtocol,
};
use crate::tools::json_repair::value_to_trimmed_string;
use crate::tools::linkage::{AssistantCallEntry, ToolCallRegistry};
use crate::tools::linkage_emit::{
    EmitToolResultRequest, ToolResultProvenance, ToolResultTokenSource,
    emit_tool_result_chunks_batched,
};
use crate::tools::preextract::PreExtractedMessage;
use crate::types::json_util::dump_bounded_serializable_split;
use crate::types::request_config::parse_cache_control;
use crate::types::{
    ChunkBody, ChunkCacheBreakpoint, ChunkFlags, ContextCategory, DeclaredToolGroup,
    ExtractedChunk, ExtractedChunkCold, MESSAGE_OVERHEAD_TOKENS, MediaSlotCounter, OriginRole,
    RequestConfig, ValidatedMediaSource, WireRole, badge,
};

fn attach_breakpoint_to_last(
    chunks: &mut [ExtractedChunk],
    start_len: usize,
    bp: Option<ChunkCacheBreakpoint>,
    fallback_leading: bool,
) {
    let Some(bp) = bp else {
        return;
    };
    if chunks.len() > start_len {
        if let Some(last) = chunks.last_mut() {
            last.set_cache_breakpoint(Some(bp));
        }
    } else if fallback_leading
        && let Some(prev) = chunks.last_mut()
        && prev.is_leading_prefix
        && prev.cache_breakpoint().is_none()
    {
        prev.set_cache_breakpoint(Some(bp));
    }
}

fn emit_anthropic_mcp_servers_batched(
    root: &JsonObject,
    sink: &mut ProtocolTurnSink<'_>,
    declared_tools: &mut Vec<DeclaredToolGroup>,
) {
    let Some(servers) = root.get("mcp_servers").and_then(Value::as_array) else {
        return;
    };
    let mut existing: FxHashSet<String> = declared_tools
        .iter()
        .filter_map(|g| g.mcp_server.clone())
        .collect();
    for (idx, srv_val) in servers.iter().enumerate() {
        let Some(srv) = srv_val.as_object() else {
            continue;
        };
        let raw_name = value_to_trimmed_string(srv.get("name"));
        let server_name = if raw_name.is_empty() {
            format!("mcp_server_{}", idx + 1)
        } else {
            raw_name
        };
        if !existing.insert(server_name.clone()) {
            continue;
        }
        let allowed_names: Vec<String> = srv
            .get("tool_configuration")
            .and_then(Value::as_object)
            .and_then(|tc| tc.get("allowed_tools"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![server_name.clone()]);
        let unit_count = allowed_names.len().max(1);
        let (pretty, distinct_compact) = dump_bounded_serializable_split(srv, !srv.is_empty());
        let chunk_idx = sink.chunks.len();
        sink.chunks.push(ExtractedChunk {
            category: ContextCategory::Tool,
            title: server_name.clone(),
            subtitle: Some(sink.ctx.locale.labels().mcp_toolset_subtitle.to_string()),
            badge: Some(badge::MCP.to_string()),
            content: ChunkBody::Text(pretty),
            order_index: sink.cursor.order,
            merge_key: Some(format!("mcp:{server_name}")),
            source_ref: Some(server_name.clone()),
            unit_count,
            is_leading_prefix: true,
            cold: ExtractedChunkCold::from_cache_breakpoint(parse_cache_control(
                srv.get("cache_control"),
            )),
            ..ExtractedChunk::default()
        });
        declared_tools.push(DeclaredToolGroup {
            chunk_idx,
            mcp_server: Some(server_name),
            tool_names: allowed_names,
        });
        match distinct_compact {
            Some(compact) => sink.batch.push_side_text(chunk_idx, compact, 0, 0, 1),
            None => sink.batch.push_content(chunk_idx, 0, 0, 1),
        }
        sink.cursor.order += 1;
    }
}

struct AnthropicTurnEmitter<'a> {
    known_call_ids: &'a FxHashSet<String>,
    known_tool_names: &'a FxHashSet<String>,
    user_turn: UserTurnTracker,
    emitted_assistant_chunk: bool,
}

impl AnthropicTurnEmitter<'_> {
    fn next_assistant_overhead(&mut self) -> u64 {
        if self.emitted_assistant_chunk {
            0
        } else {
            self.emitted_assistant_chunk = true;
            MESSAGE_OVERHEAD_TOKENS
        }
    }

    fn emit_compaction(
        msg_role: &WireRole,
        text: String,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
        sink: &mut ProtocolTurnSink<'_>,
    ) {
        let chunk_idx = sink.chunks.len();
        sink.batch
            .push_content(chunk_idx, 0, MESSAGE_OVERHEAD_TOKENS, 1);
        sink.chunks.push(ExtractedChunk {
            category: ContextCategory::Message,
            title: sink
                .ctx
                .locale
                .labels()
                .compaction_summary_title
                .to_string(),
            subtitle: Some(locator.clone()),
            badge: Some(badge::COMPACTED.to_string()),
            content: ChunkBody::Text(text),
            order_index: sink.cursor.order,
            merge_key: Some("message:compacted".to_string()),
            source_ref: Some(locator),
            origin_role: msg_role.origin_role(),
            flags: ChunkFlags::COMPACTION,
            cold: ExtractedChunkCold::from_cache_breakpoint(cache_breakpoint),
            ..ExtractedChunk::default()
        });
        sink.cursor.order += 1;
    }

    fn emit_tool_use(
        &mut self,
        call_entry: &AssistantCallEntry,
        locator: &str,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
        sink: &mut ProtocolTurnSink<'_>,
    ) {
        let ev_start = sink.chunks.len();
        let overhead = self.next_assistant_overhead();
        push_tool_call_chunk_batched(
            call_entry,
            locator,
            sink.cursor.order,
            sink.ctx.locale,
            overhead,
            &mut sink.chunks,
            &mut sink.batch,
        );
        sink.cursor.order += 1;
        attach_breakpoint_to_last(&mut sink.chunks, ev_start, cache_breakpoint, false);
    }

    fn emit_event(
        &mut self,
        msg_idx: usize,
        msg_role: &WireRole,
        ev: AnthropicMsgEvent,
        sink: &mut ProtocolTurnSink<'_>,
        registry: &mut ToolCallRegistry,
    ) {
        match ev {
            AnthropicMsgEvent::UserSegment {
                turn_step,
                content,
                precomputed_span_id,
                weights,
                media,
                hash_override,
                locator,
                cache_breakpoint,
            } => {
                let seg_start = sink.chunks.len();
                sink.emit_segmented_user_or_fallback(
                    PreExtractedMessage {
                        msg_idx,
                        role: msg_role.clone(),
                        content,
                        precomputed_span_id,
                        modality_weights: weights,
                        media,
                        reasoning_text: String::new(),
                        sealed_tokens: 0,
                        hash_override,
                    },
                    SegmentedUserTurn {
                        turn_step,
                        locator: &locator,
                        known_call_ids: self.known_call_ids,
                        known_tool_names: self.known_tool_names,
                    },
                    registry,
                    &mut self.user_turn,
                );
                attach_breakpoint_to_last(&mut sink.chunks, seg_start, cache_breakpoint, false);
            }
            AnthropicMsgEvent::ToolResult {
                causal_step,
                call_id,
                fallback_name,
                content,
                precomputed_span_id,
                weights,
                media,
                hash_override,
                locator,
                wire_error_hint,
                allow_file_promotion,
                cache_breakpoint,
            } => {
                let ev_start = sink.chunks.len();
                let offset = weights.total() + MESSAGE_OVERHEAD_TOKENS;
                sink.cursor.order = emit_tool_result_chunks_batched(
                    EmitToolResultRequest {
                        causal_step,
                        content,
                        precomputed_span_id,
                        call_id: call_id.as_deref(),
                        legacy_name: fallback_name.as_deref(),
                        order: sink.cursor.order,
                        modality_weights: weights,
                        media,
                        hash_override,
                        allow_positional_xml: false,
                        allow_file_promotion,
                        source_locator: Some(locator),
                        locale: sink.ctx.locale,
                    },
                    ToolResultTokenSource::VerbatimText { offset },
                    ToolResultProvenance {
                        origin_role: OriginRole::Tool,
                        wire_error_hint,
                    },
                    registry,
                    &mut sink.chunks,
                    &mut sink.batch,
                );
                attach_breakpoint_to_last(&mut sink.chunks, ev_start, cache_breakpoint, false);
            }
            AnthropicMsgEvent::Thinking {
                text,
                sig_tokens,
                locator,
                cache_breakpoint,
            } => {
                let overhead = self.next_assistant_overhead();
                sink.emit_thinking_chunk(
                    "assistant",
                    text,
                    sig_tokens,
                    overhead,
                    locator,
                    cache_breakpoint,
                );
            }
            AnthropicMsgEvent::RedactedThinking {
                enc_chars,
                locator,
                cache_breakpoint,
            } => {
                let overhead = self.next_assistant_overhead();
                sink.emit_encrypted_reasoning_chunk(enc_chars, overhead, locator, cache_breakpoint);
            }
            AnthropicMsgEvent::AssistantText {
                content,
                precomputed_span_id,
                weights,
                media,
                hash_override,
                locator,
                cache_breakpoint,
            } => {
                let ev_start = sink.chunks.len();
                if !content.is_empty() || weights.total() > 0 || !media.is_empty() {
                    let overhead = self.next_assistant_overhead();
                    sink.cursor.dialog_seq += 1;
                    let chunk_idx = sink.chunks.len();
                    let fixed_offset = weights.total() + overhead;
                    let raw_tokens = if content.is_empty() {
                        fixed_offset
                    } else {
                        sink.batch.push_content(chunk_idx, 0, fixed_offset, 0);
                        0
                    };
                    sink.chunks.push(ExtractedChunk {
                        category: ContextCategory::Message,
                        title: sink
                            .ctx
                            .locale
                            .format_message_title(sink.cursor.dialog_seq, "assistant"),
                        subtitle: Some(locator),
                        badge: Some(badge::ASSISTANT.to_string()),
                        content,
                        precomputed_span_id,
                        raw_tokens,
                        order_index: sink.cursor.order,
                        modality_weights: weights,
                        media,
                        origin_role: Some(OriginRole::Assistant),
                        cold: hash_override.and_then(ExtractedChunkCold::from_hash_override),
                        ..ExtractedChunk::default()
                    });
                    sink.cursor.order += 1;
                }
                attach_breakpoint_to_last(&mut sink.chunks, ev_start, cache_breakpoint, false);
            }
            AnthropicMsgEvent::ToolUse {
                call_entry,
                locator,
                cache_breakpoint,
            } => self.emit_tool_use(&call_entry, &locator, cache_breakpoint, sink),
            AnthropicMsgEvent::Compaction {
                text,
                locator,
                cache_breakpoint,
            } => Self::emit_compaction(msg_role, text, locator, cache_breakpoint, sink),
        }
    }
}

fn extract_anthropic_from_prepared(
    root: &JsonObject,
    mut prepared: PreparedAnthropicPayload,
    ctx: &ExtractContext<'_>,
) -> ExtractedProtocolPayload {
    let mut sink = ProtocolTurnSink::new(ctx);

    // 1. Anthropic KV-cache prefix stage 1: tools + mcp_servers (is_leading_prefix = true).
    let mut declared_tools: Vec<DeclaredToolGroup> = Vec::new();
    let (tool_start_idx, _) =
        sink.emit_declared_tools(root, &[], &prepared.xml_tool_defs, &mut declared_tools);
    emit_anthropic_mcp_servers_batched(root, &mut sink, &mut declared_tools);
    let tool_end_idx = sink.chunks.len();

    // 2. Anthropic KV-cache prefix stage 2: system blocks (is_leading_prefix = true).
    for seg in prepared.system_segments {
        let before_len = sink.chunks.len();
        sink.emit_system_turn(
            PreExtractedMessage {
                msg_idx: 0,
                role: WireRole::System,
                content: seg.content,
                precomputed_span_id: seg.precomputed_span_id,
                modality_weights: seg.weights,
                media: seg.media,
                reasoning_text: String::new(),
                sealed_tokens: 0,
                hash_override: seg.hash_override,
            },
            seg.subtitle.as_deref(),
            true,
        );
        attach_breakpoint_to_last(&mut sink.chunks, before_len, seg.cache_breakpoint, true);
    }

    let known_call_ids = prepared.registry.known_call_ids();
    let known_tool_names = collect_known_tool_names(
        &prepared.registry,
        &sink.chunks[tool_start_idx..tool_end_idx],
    );

    // 3. Anthropic KV-cache stage 3: chronological messages.
    for msg in prepared.messages {
        let msg_start_len = sink.chunks.len();
        let mut emitter = AnthropicTurnEmitter {
            known_call_ids: &known_call_ids,
            known_tool_names: &known_tool_names,
            user_turn: UserTurnTracker::default(),
            emitted_assistant_chunk: false,
        };
        for ev in msg.events {
            emitter.emit_event(
                msg.msg_idx,
                &msg.role,
                ev,
                &mut sink,
                &mut prepared.registry,
            );
        }
        emitter.user_turn.finalize(&mut sink.chunks);
        if let Some(msg_bp) = msg.msg_cache_control
            && sink.chunks.len() > msg_start_len
            && let Some(last) = sink.chunks.last_mut()
            && last.cache_breakpoint().is_none()
        {
            last.set_cache_breakpoint(Some(msg_bp));
        }
    }

    sink.resolve_tokens();

    let linkage = prepared.registry.into_summary();
    ExtractedProtocolPayload {
        chunks: sink.chunks,
        held_history_ref: None,
        declared_tools,
        orphan_call_ids: linkage.orphan_call_ids,
        orphan_result_call_ids: linkage.orphan_result_call_ids,
        called_tool_names: linkage.called_tool_names,
    }
}

/// Wire protocol adapter for Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`, Bedrock/Vertex).
#[derive(Debug, Default, Clone, Copy)]
pub struct AnthropicMessagesProtocol;

impl WireProtocol for AnthropicMessagesProtocol {
    fn id(&self) -> &'static str {
        "anthropic_messages"
    }

    fn __spolia_builtin_fast_ingress(&self) -> BuiltinFastIngress {
        BuiltinFastIngress(Some(self.id()))
    }

    fn priority(&self) -> i32 {
        150
    }

    fn supports_capability(&self, normalized_capability: &str) -> bool {
        matches!(
            normalized_capability,
            "chat" | "messages" | "anthropic_messages"
        )
    }

    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection {
        detect_anthropic_messages(ctx)
    }

    fn extract_request_config(&self, root: &JsonObject) -> Option<RequestConfig> {
        Some(extract_anthropic_request_config(root))
    }

    fn extract(&self, root: &JsonObject, ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        let model_name =
            resolve_effective_model_name(root, ctx.fallback_model_name, ctx.upstream_model_name);
        let mut slot_counter = MediaSlotCounter::new();
        let prepared = preextract_anthropic_payload(
            root,
            &model_name,
            ctx.vision_registry,
            &mut slot_counter,
            ctx.locale,
            ctx.elide_scope(),
        );
        extract_anthropic_from_prepared(root, prepared, ctx)
    }

    fn extract_owned(
        &self,
        mut root: JsonObject,
        ctx: &ExtractContext<'_>,
    ) -> ExtractedProtocolPayload {
        let model_name =
            resolve_effective_model_name(&root, ctx.fallback_model_name, ctx.upstream_model_name);
        let mut slot_counter = MediaSlotCounter::new();
        let prepared = preextract_anthropic_payload_owned(
            &mut root,
            &model_name,
            ctx.vision_registry,
            &mut slot_counter,
            ctx.locale,
            ctx.elide_scope(),
        );
        extract_anthropic_from_prepared(&root, prepared, ctx)
    }

    fn visit_inline_media<'a>(
        &self,
        root: &'a JsonObject,
        include_preview: bool,
        visitor: &mut dyn FnMut(ValidatedMediaSource<'a>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        visit_anthropic_root_inline_media(root, include_preview, visitor)
    }
}
