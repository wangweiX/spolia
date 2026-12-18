//! Shared cross-protocol turn sink, cursor tracking, and role chunk orchestration.
//!
//! Coordinates system, user, assistant, reasoning, and tool-declaration chunk emission across
//! OpenAI Chat, OpenAI Responses, Anthropic Messages, and Gemini `generateContent` adapters.

use rustc_hash::FxHashSet;
use serde_json::Value;

use crate::protocols::chat_chunks::{
    AssistantChunkArgs, SystemMessageExtractOptions, emit_nonempty_fallback_role_chunk_batched,
    extract_assistant_chunks_owned_batched, extract_system_message_chunks_owned_batched,
};
use crate::protocols::chat_chunks_user::{
    UserMessageExtractArgs, extract_user_message_chunks_owned_batched,
};
use crate::registry::protocol::{ExtractContext, JsonObject};
use crate::tokenizer::ChunkTokenBatch;
use crate::tools::definitions::{ToolDefsSink, extract_all_tools_batched};
use crate::tools::json_repair::{REASONING_HEADER, format_encrypted_reasoning_placeholder};
use crate::tools::linkage::{CausalStep, ToolCallRegistry};
use crate::tools::preextract::{PreExtractedMessage, estimate_char_div4_tokens};
use crate::types::{
    ChunkBody, ChunkCacheBreakpoint, ChunkFlags, ContextCategory, DeclaredToolGroup,
    ExtractedChunk, ExtractedChunkCold, OriginRole, WireRole, badge,
};

/// Monotonic dialog-sequence and chronological chunk-order cursor shared across turn emitters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TurnCursor {
    pub(crate) dialog_seq: usize,
    pub(crate) order: usize,
}

#[derive(Default)]
pub(crate) struct UserTurnTracker {
    pub(crate) first_idx: Option<usize>,
    pub(crate) saw_real_user: bool,
}

impl UserTurnTracker {
    pub(crate) fn finalize(&self, chunks: &mut [ExtractedChunk]) {
        if self.saw_real_user
            && let Some(idx) = self.first_idx
        {
            chunks[idx].set_starts_user_turn(true);
        }
    }
}

pub(crate) struct StandardRoleTurn<'a> {
    pub(crate) msg_idx: usize,
    pub(crate) locator: &'a str,
    pub(crate) assistant_locator: Option<&'a str>,
    pub(crate) known_call_ids: &'a FxHashSet<String>,
    pub(crate) known_tool_names: &'a FxHashSet<String>,
}

pub(crate) struct SegmentedUserTurn<'a> {
    pub(crate) turn_step: CausalStep,
    pub(crate) locator: &'a str,
    pub(crate) known_call_ids: &'a FxHashSet<String>,
    pub(crate) known_tool_names: &'a FxHashSet<String>,
}

pub(crate) struct ProtocolTurnSink<'a> {
    pub(crate) system_seq: usize,
    pub(crate) cursor: TurnCursor,
    pub(crate) chunks: Vec<ExtractedChunk>,
    pub(crate) batch: ChunkTokenBatch,
    pub(crate) ctx: &'a ExtractContext<'a>,
}

impl<'a> ProtocolTurnSink<'a> {
    pub(crate) fn new(ctx: &'a ExtractContext<'a>) -> Self {
        Self {
            system_seq: 0,
            cursor: TurnCursor::default(),
            chunks: Vec::new(),
            batch: ChunkTokenBatch::new(),
            ctx,
        }
    }

    pub(crate) fn resolve_tokens(&mut self) {
        self.batch
            .resolve_scoped(&mut self.chunks, self.ctx.tokenizer, self.ctx.elide_scope());
    }

    pub(crate) fn emit_declared_tools(
        &mut self,
        root: &JsonObject,
        messages: &[Value],
        xml_tool_defs: &[Value],
        declared_tools: &mut Vec<DeclaredToolGroup>,
    ) -> (usize, usize) {
        let start_idx = self.chunks.len();
        self.cursor.order = extract_all_tools_batched(
            root,
            messages,
            self.cursor.order,
            self.ctx.locale,
            xml_tool_defs,
            &mut ToolDefsSink {
                chunks: &mut self.chunks,
                declared_tools,
                batch: &mut self.batch,
            },
        );
        (start_idx, self.chunks.len())
    }

    pub(crate) fn emit_thinking_chunk(
        &mut self,
        role_label: &str,
        text: String,
        sig_tokens: u64,
        overhead: u64,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    ) {
        self.cursor.dialog_seq += 1;
        let chunk_idx = self.chunks.len();
        let content = format!("{REASONING_HEADER}{text}");
        let raw_tokens = if text.is_empty() {
            (sig_tokens + overhead).max(1)
        } else {
            self.batch.push_content_slice(
                chunk_idx,
                REASONING_HEADER.len(),
                content.len(),
                0,
                sig_tokens + overhead,
                1,
            );
            0
        };
        self.chunks.push(ExtractedChunk {
            category: ContextCategory::Message,
            title: self
                .ctx
                .locale
                .format_message_title(self.cursor.dialog_seq, role_label),
            subtitle: Some(locator),
            badge: Some(badge::THINKING.to_string()),
            content: ChunkBody::Text(content),
            raw_tokens,
            order_index: self.cursor.order,
            origin_role: Some(OriginRole::Assistant),
            flags: ChunkFlags::REASONING,
            cold: ExtractedChunkCold::from_cache_breakpoint(cache_breakpoint),
            ..ExtractedChunk::default()
        });
        self.cursor.order += 1;
    }

    pub(crate) fn emit_encrypted_reasoning_chunk(
        &mut self,
        enc_chars: usize,
        overhead: u64,
        locator: String,
        cache_breakpoint: Option<ChunkCacheBreakpoint>,
    ) {
        let est_tokens = estimate_char_div4_tokens(enc_chars).max(1);
        self.chunks.push(ExtractedChunk {
            category: ContextCategory::Message,
            title: self
                .ctx
                .locale
                .labels()
                .encrypted_reasoning_title
                .to_string(),
            subtitle: Some(locator.clone()),
            badge: Some(badge::REASONING.to_string()),
            content: ChunkBody::Text(format_encrypted_reasoning_placeholder(enc_chars)),
            raw_tokens: est_tokens + overhead,
            order_index: self.cursor.order,
            merge_key: Some("reasoning:encrypted".to_string()),
            source_ref: Some(locator),
            origin_role: Some(OriginRole::Assistant),
            flags: ChunkFlags::REASONING,
            cold: ExtractedChunkCold::from_cache_breakpoint(cache_breakpoint),
            ..ExtractedChunk::default()
        });
        self.cursor.order += 1;
    }

    pub(crate) fn emit_segmented_user_or_fallback(
        &mut self,
        pre: PreExtractedMessage,
        turn: SegmentedUserTurn<'_>,
        registry: &mut ToolCallRegistry,
        turn_tracker: &mut UserTurnTracker,
    ) {
        let seg_start = self.chunks.len();
        if pre.role.is_user_or_empty() {
            self.cursor = extract_user_message_chunks_owned_batched(
                pre,
                UserMessageExtractArgs {
                    cursor: self.cursor,
                    causal_step: turn.turn_step,
                    known_call_ids: turn.known_call_ids,
                    known_tool_names: turn.known_tool_names,
                    source_locator: Some(turn.locator),
                },
                registry,
                self.ctx,
                &mut self.chunks,
                &mut self.batch,
            );
            if self.chunks.len() > seg_start {
                turn_tracker.first_idx.get_or_insert(seg_start);
                for c in &mut self.chunks[seg_start..] {
                    if c.starts_user_turn() {
                        turn_tracker.saw_real_user = true;
                        c.set_starts_user_turn(false);
                    }
                }
            }
        } else if pre.role.is_system_or_developer() {
            self.emit_system_turn(pre, Some(turn.locator), false);
        } else {
            self.cursor = emit_nonempty_fallback_role_chunk_batched(
                pre,
                self.cursor,
                turn.locator,
                self.ctx.locale,
                &mut self.chunks,
                &mut self.batch,
            );
        }
    }

    pub(crate) fn emit_system_turn(
        &mut self,
        prepared_msg: PreExtractedMessage,
        locator: Option<&str>,
        is_leading_prefix: bool,
    ) {
        let candidate_sys_seq = self.system_seq + 1;
        let role_badge = (!is_leading_prefix).then(|| prepared_msg.role.as_str().to_string());
        let (next_order, emitted) = extract_system_message_chunks_owned_batched(
            prepared_msg,
            SystemMessageExtractOptions {
                system_seq: candidate_sys_seq,
                fallback_subtitle: locator,
                fallback_badge: role_badge.as_deref(),
                order: self.cursor.order,
                is_leading_prefix,
            },
            self.ctx,
            &mut self.chunks,
            &mut self.batch,
        );
        self.cursor.order = next_order;
        if emitted {
            self.system_seq = candidate_sys_seq;
        }
    }

    /// Dispatches `system`/`developer`/`user`/`assistant` roles; returns `Some(msg)` otherwise.
    pub(crate) fn emit_standard_role_message(
        &mut self,
        prepared_msg: PreExtractedMessage,
        turn: StandardRoleTurn<'_>,
        registry: &mut ToolCallRegistry,
    ) -> Option<PreExtractedMessage> {
        match prepared_msg.role {
            WireRole::System | WireRole::Developer => {
                self.emit_system_turn(prepared_msg, Some(turn.locator), false);
                None
            }
            WireRole::User => {
                self.cursor = extract_user_message_chunks_owned_batched(
                    prepared_msg,
                    UserMessageExtractArgs {
                        cursor: self.cursor,
                        causal_step: CausalStep::new(turn.msg_idx),
                        known_call_ids: turn.known_call_ids,
                        known_tool_names: turn.known_tool_names,
                        source_locator: Some(turn.locator),
                    },
                    registry,
                    self.ctx,
                    &mut self.chunks,
                    &mut self.batch,
                );
                None
            }
            WireRole::Assistant => {
                let call_entries = registry.assistant_calls_at(turn.msg_idx);
                self.cursor = extract_assistant_chunks_owned_batched(
                    prepared_msg,
                    AssistantChunkArgs {
                        cursor: self.cursor,
                        call_entries,
                        source_locator: turn.assistant_locator,
                        reasoning_is_placeholder: false,
                    },
                    self.ctx,
                    &mut self.chunks,
                    &mut self.batch,
                );
                None
            }
            _ => Some(prepared_msg),
        }
    }
}
