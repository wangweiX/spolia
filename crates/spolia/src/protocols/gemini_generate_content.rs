//! Google Gemini `generateContent` / `streamGenerateContent` / `countTokens` wire protocol adapter.
//!
//! Dissects `systemInstruction`, `tools`/`functionDeclarations`, `contents` (`inlineData`, `fileData`,
//! `thought`/`thoughtSignature`, `functionCall`/`functionResponse`, `executableCode`/`codeExecutionResult`),
//! and explicit `cachedContent` references using zero-copy owned DOM moves and single-batch BPE.

use std::ops::ControlFlow;

use rustc_hash::FxHashSet;
use serde_json::Value;

use crate::protocols::chat_chunks::{push_tool_call_chunk_batched, resolve_effective_model_name};
use crate::protocols::chat_chunks_user::collect_known_tool_names;
use crate::protocols::detect::{detect_gemini_generate_content, unwrap_gemini_root};
use crate::protocols::gemini_media::{get_camel_or_snake, visit_gemini_root_inline_media};
use crate::protocols::gemini_parts::{
    GeminiTurnEvent, PreparedGeminiPayload, preextract_gemini_payload,
    preextract_gemini_payload_owned,
};
use crate::protocols::request_config::extract_gemini_request_config;
use crate::protocols::turn_sink::{ProtocolTurnSink, SegmentedUserTurn, UserTurnTracker};
use crate::registry::protocol::{
    BuiltinFastIngress, DetectContext, ExtractContext, ExtractedProtocolPayload, JsonObject,
    ProtocolDetection, WireProtocol,
};
use crate::tools::linkage::ToolCallRegistry;
use crate::tools::linkage_emit::{
    EmitToolResultRequest, ToolResultProvenance, ToolResultTokenSource,
    emit_tool_result_chunks_batched,
};
use crate::tools::preextract::PreExtractedMessage;
use crate::types::{
    ContextCategory, DeclaredToolGroup, ExtractedChunk, ExtractedChunkCold,
    MESSAGE_OVERHEAD_TOKENS, MediaSlotCounter, OriginRole, RequestConfig, ValidatedMediaSource,
    WireRole, badge,
};

fn resolve_gemini_held_history_ref(root: &JsonObject) -> Option<String> {
    get_camel_or_snake(root, "cachedContent", "cached_content")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|name| format!("cachedContent: {name}"))
}

struct GeminiTurnEmitter<'a> {
    known_call_ids: &'a FxHashSet<String>,
    known_tool_names: &'a FxHashSet<String>,
    user_turn: UserTurnTracker,
    emitted_model_chunk: bool,
}

impl GeminiTurnEmitter<'_> {
    fn next_model_overhead(&mut self) -> u64 {
        if self.emitted_model_chunk {
            0
        } else {
            self.emitted_model_chunk = true;
            MESSAGE_OVERHEAD_TOKENS
        }
    }

    fn emit_event(
        &mut self,
        content_idx: usize,
        role: &WireRole,
        ev: GeminiTurnEvent,
        sink: &mut ProtocolTurnSink<'_>,
        registry: &mut ToolCallRegistry,
    ) {
        match ev {
            GeminiTurnEvent::UserSegment {
                turn_step,
                content,
                precomputed_span_id,
                weights,
                media,
                hash_override,
                locator,
            } => {
                sink.emit_segmented_user_or_fallback(
                    PreExtractedMessage {
                        msg_idx: content_idx,
                        role: role.clone(),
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
            }
            GeminiTurnEvent::ToolResult {
                causal_step,
                call_id,
                fallback_name,
                content,
                precomputed_span_id,
                compact_token_text,
                weights,
                media,
                hash_override,
                locator,
                wire_error_hint,
                allow_file_promotion,
            } => {
                let offset = weights.total() + MESSAGE_OVERHEAD_TOKENS;
                let token_source = match compact_token_text {
                    Some(compact) => ToolResultTokenSource::SideText {
                        text: compact,
                        min_text: 0,
                        offset,
                    },
                    None => ToolResultTokenSource::VerbatimText { offset },
                };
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
                    token_source,
                    ToolResultProvenance {
                        origin_role: OriginRole::Tool,
                        wire_error_hint,
                    },
                    registry,
                    &mut sink.chunks,
                    &mut sink.batch,
                );
            }
            GeminiTurnEvent::Thinking {
                text,
                sig_tokens,
                locator,
            } => {
                let overhead = self.next_model_overhead();
                sink.emit_thinking_chunk("model", text, sig_tokens, overhead, locator, None);
            }
            GeminiTurnEvent::EncryptedReasoning { enc_chars, locator } => {
                let overhead = self.next_model_overhead();
                sink.emit_encrypted_reasoning_chunk(enc_chars, overhead, locator, None);
            }
            GeminiTurnEvent::ModelText {
                content,
                precomputed_span_id,
                sig_tokens,
                weights,
                media,
                hash_override,
                locator,
            } => {
                if !content.is_empty() || sig_tokens > 0 || weights.total() > 0 || !media.is_empty()
                {
                    let overhead = self.next_model_overhead();
                    sink.cursor.dialog_seq += 1;
                    let chunk_idx = sink.chunks.len();
                    let fixed_offset = weights.total() + overhead + sig_tokens;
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
                            .format_message_title(sink.cursor.dialog_seq, "model"),
                        subtitle: Some(locator),
                        badge: Some(badge::MODEL.to_string()),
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
            }
            GeminiTurnEvent::FunctionCall {
                call_entry,
                sig_tokens,
                locator,
            } => {
                let overhead = self.next_model_overhead();
                push_tool_call_chunk_batched(
                    &call_entry,
                    &locator,
                    sink.cursor.order,
                    sink.ctx.locale,
                    overhead + sig_tokens,
                    &mut sink.chunks,
                    &mut sink.batch,
                );
                sink.cursor.order += 1;
            }
        }
    }
}

fn extract_gemini_from_prepared(
    root: &JsonObject,
    mut prepared: PreparedGeminiPayload,
    ctx: &ExtractContext<'_>,
) -> ExtractedProtocolPayload {
    let mut sink = ProtocolTurnSink::new(ctx);

    // 1. Leading prefix stage 1: systemInstruction (is_leading_prefix = true).
    for seg in prepared.system_segments {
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
            None,
            true,
        );
    }

    // 2. Leading prefix stage 2: tools (functionDeclarations / hosted tools) + responseSchema.
    let mut declared_tools: Vec<DeclaredToolGroup> = Vec::new();
    let (tool_start_idx, tool_end_idx) =
        sink.emit_declared_tools(root, &[], &prepared.xml_tool_defs, &mut declared_tools);

    let known_call_ids = prepared.registry.known_call_ids();
    let known_tool_names = collect_known_tool_names(
        &prepared.registry,
        &sink.chunks[tool_start_idx..tool_end_idx],
    );

    // 3. Chronological contents[] turns.
    for turn in prepared.contents {
        let mut emitter = GeminiTurnEmitter {
            known_call_ids: &known_call_ids,
            known_tool_names: &known_tool_names,
            user_turn: UserTurnTracker::default(),
            emitted_model_chunk: false,
        };
        for ev in turn.events {
            emitter.emit_event(
                turn.content_idx,
                &turn.role,
                ev,
                &mut sink,
                &mut prepared.registry,
            );
        }
        emitter.user_turn.finalize(&mut sink.chunks);
    }

    sink.resolve_tokens();

    let linkage = prepared.registry.into_summary();
    ExtractedProtocolPayload {
        chunks: sink.chunks,
        held_history_ref: resolve_gemini_held_history_ref(root),
        declared_tools,
        orphan_call_ids: linkage.orphan_call_ids,
        orphan_result_call_ids: linkage.orphan_result_call_ids,
        called_tool_names: linkage.called_tool_names,
    }
}

/// Wire protocol adapter for Google Gemini `generateContent` / `streamGenerateContent` / `countTokens`.
#[derive(Debug, Default, Clone, Copy)]
pub struct GeminiGenerateContentProtocol;

impl WireProtocol for GeminiGenerateContentProtocol {
    fn id(&self) -> &'static str {
        "gemini_generate_content"
    }

    fn __spolia_builtin_fast_ingress(&self) -> BuiltinFastIngress {
        BuiltinFastIngress(Some(self.id()))
    }

    fn priority(&self) -> i32 {
        140
    }

    fn supports_capability(&self, normalized_capability: &str) -> bool {
        matches!(
            normalized_capability,
            "chat" | "generate_content" | "stream_generate_content" | "gemini_generate_content"
        )
    }

    fn detect(&self, ctx: &DetectContext<'_>) -> ProtocolDetection {
        detect_gemini_generate_content(ctx)
    }

    fn extract_request_config(&self, root: &JsonObject) -> Option<RequestConfig> {
        Some(extract_gemini_request_config(root))
    }

    fn extract(&self, root: &JsonObject, ctx: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        let (eff_root, _) = unwrap_gemini_root(root);
        let fallback_model = eff_root
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                root.get("model")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or(ctx.fallback_model_name);
        let model_name =
            resolve_effective_model_name(eff_root, fallback_model, ctx.upstream_model_name);
        let mut slot_counter = MediaSlotCounter::new();
        let prepared = preextract_gemini_payload(
            eff_root,
            &model_name,
            ctx.vision_registry,
            &mut slot_counter,
            ctx.locale,
            ctx.elide_scope(),
        );
        extract_gemini_from_prepared(eff_root, prepared, ctx)
    }

    fn extract_owned(
        &self,
        mut root: JsonObject,
        ctx: &ExtractContext<'_>,
    ) -> ExtractedProtocolPayload {
        let unwrapped = if !root.contains_key("messages")
            && !root.contains_key("input")
            && !root.contains_key("contents")
        {
            let key = if root.contains_key("generateContentRequest") {
                Some("generateContentRequest")
            } else if root.contains_key("generate_content_request") {
                Some("generate_content_request")
            } else {
                None
            };
            if let Some(k) = key
                && root.get(k).is_some_and(Value::is_object)
                && let Some(Value::Object(mut inner)) = root.remove(k)
            {
                let inner_has_model = inner
                    .get("model")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty());
                if !inner_has_model && let Some(outer_model) = root.remove("model") {
                    inner.insert("model".to_string(), outer_model);
                }
                Some(inner)
            } else {
                None
            }
        } else {
            None
        };
        let mut eff_root = unwrapped.unwrap_or(root);
        let model_name = resolve_effective_model_name(
            &eff_root,
            ctx.fallback_model_name,
            ctx.upstream_model_name,
        );
        let mut slot_counter = MediaSlotCounter::new();
        let prepared = preextract_gemini_payload_owned(
            &mut eff_root,
            &model_name,
            ctx.vision_registry,
            &mut slot_counter,
            ctx.locale,
            ctx.elide_scope(),
        );
        extract_gemini_from_prepared(&eff_root, prepared, ctx)
    }

    fn visit_inline_media<'a>(
        &self,
        root: &'a JsonObject,
        include_preview: bool,
        visitor: &mut dyn FnMut(ValidatedMediaSource<'a>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        visit_gemini_root_inline_media(root, include_preview, visitor)
    }
}
