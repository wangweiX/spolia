//! Single-pass message pre-extraction unifying multimodal slot allocation, XML tool parsing, and registry building.
//!
//! Eliminates redundant scans by unifying multimodal slot allocation, XML extraction, and reasoning cleanup in one pass.

use rustc_hash::FxHashMap;
use serde_json::Value;

use crate::locale::Locale;
use crate::media::slot::ObjectSlot;
use crate::media::weights::{extract_content_body_owned_scoped, extract_content_body_scoped};
use crate::media::weights_parts::{
    AssistantAudioExtract, ExtractedContentBody, extract_assistant_audio_owned_scoped,
    extract_assistant_audio_scoped,
};
use crate::registry::vision::VisionRegistry;
use crate::tools::definitions::is_tool_only_system_message;
use crate::tools::json_repair::{
    extract_reasoning_text, parse_tool_arguments_from_slot, parse_tool_arguments_once,
    try_split_leading_inline_thought, value_to_trimmed_string,
};
use crate::tools::linkage::{AssistantCallEntry, CausalStep, RegisterToolCall, ToolCallRegistry};
use crate::tools::xml_calls::{ParsedXmlToolCall, extract_xml_tool_calls_from_assistant_text};
use crate::tools::xml_defs::extract_xml_tools_with_override;
use crate::types::json_util::{JsonObject, first_non_empty_str};
use crate::types::media_scope::MediaElideScope;
use crate::types::{ChunkBody, ExtractedMedia, MediaSlotCounter, ModalityWeights, WireRole};

/// Single-pass pre-extracted message avoiding redundant multimodal and XML parsing.
#[derive(Debug, Clone, Default)]
pub struct PreExtractedMessage {
    /// Zero-based index inside the original `messages` array.
    pub msg_idx: usize,
    /// Parsed wire role.
    pub role: WireRole,
    /// Extracted message body (materialized text or `SummaryOnly` elided stats).
    pub content: ChunkBody,
    /// Optional Stage-0 precomputed span index for zero-rework BPE and fingerprinting.
    pub precomputed_span_id: Option<u32>,
    /// Multimodal token weights attached to this message.
    pub modality_weights: ModalityWeights,
    /// Sanitized media entries with assigned inline binary slots.
    pub media: Vec<ExtractedMedia>,
    /// Extracted reasoning text (explicit field or leading `<think>` block).
    pub reasoning_text: String,
    /// Estimated tokens for encrypted reasoning blocks.
    pub sealed_tokens: u64,
    /// Optional canonical English hash source for localized synthetic media placeholders.
    pub hash_override: Option<String>,
}

/// Estimates opaque signature or encrypted payload tokens using ceiling 4-char division.
#[inline]
#[must_use]
pub(crate) const fn estimate_char_div4_tokens(chars: usize) -> u64 {
    chars.div_ceil(4) as u64
}

fn strip_leading_thought_with_override(
    text: &mut String,
    hash_override: &mut Option<String>,
    precomputed_span_id: &mut Option<u32>,
) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    let (thought, remaining) = try_split_leading_inline_thought(text)?;
    *text = remaining;
    *precomputed_span_id = None;
    if let Some(en) = hash_override.as_mut()
        && let Some((_, en_rem)) = try_split_leading_inline_thought(en)
    {
        *en = en_rem;
    }
    Some(thought)
}

fn extract_xml_calls_with_override(
    text: &mut String,
    hash_override: &mut Option<String>,
    precomputed_span_id: &mut Option<u32>,
) -> Vec<ParsedXmlToolCall> {
    if !text.contains('<') {
        return Vec::new();
    }
    let (cleaned, xml_calls) = extract_xml_tool_calls_from_assistant_text(text, None);
    if !xml_calls.is_empty() {
        *text = cleaned;
        *precomputed_span_id = None;
        if let Some(en) = hash_override.as_mut() {
            let (en_cleaned, _) = extract_xml_tool_calls_from_assistant_text(en, None);
            *en = en_cleaned;
        }
    }
    xml_calls
}

fn append_paragraph_with_override(
    text: &mut String,
    ov: &mut Option<String>,
    extra: &str,
    extra_ov: Option<&str>,
) {
    if ov.is_some() || extra_ov.is_some() {
        let mut en = ov.take().unwrap_or_else(|| text.clone());
        if text.is_empty() {
            en.clear();
        } else {
            en.push_str("\n\n");
        }
        en.push_str(extra_ov.unwrap_or(extra));
        *ov = Some(en);
    }
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    text.push_str(extra);
}

/// Prose event decomposed from a protocol turn for shared inline-thought and XML tool expansion.
pub(crate) struct ExpandableProseTurn<M> {
    pub(crate) content: ChunkBody,
    pub(crate) precomputed_span_id: Option<u32>,
    pub(crate) weights: ModalityWeights,
    pub(crate) media: Vec<ExtractedMedia>,
    pub(crate) hash_override: Option<String>,
    pub(crate) locator: String,
    pub(crate) meta: M,
}

/// Protocol-specific event adapter for [`expand_inline_thought_and_xml_calls`].
pub(crate) trait InlineAssistantEventAdapter<E> {
    type Meta: Clone;

    fn into_prose(ev: E) -> Result<ExpandableProseTurn<Self::Meta>, E>;
    fn make_thinking(text: String, locator: String) -> E;
    fn make_prose(turn: ExpandableProseTurn<Self::Meta>, carry_meta: bool) -> E;
    fn make_tool_call(
        call_entry: AssistantCallEntry,
        locator: String,
        meta: Option<Self::Meta>,
    ) -> E;
}

/// Expands leading inline `<think>` blocks and XML `<tool_call>` blocks inside assistant prose events.
pub(crate) fn expand_inline_thought_and_xml_calls<E, A: InlineAssistantEventAdapter<E>>(
    link_prefix: &str,
    turn_step: CausalStep,
    events: Vec<E>,
    has_structured_tool_use: bool,
    has_structured_thinking: bool,
    registry: &mut ToolCallRegistry,
) -> Vec<E> {
    let mut expanded = Vec::with_capacity(events.len());
    for ev in events {
        let mut turn = match A::into_prose(ev) {
            Ok(prose) => prose,
            Err(passthrough) => {
                expanded.push(passthrough);
                continue;
            }
        };
        if let ChunkBody::Text(ref mut text) = turn.content {
            if !has_structured_thinking
                && let Some(thought) = strip_leading_thought_with_override(
                    text,
                    &mut turn.hash_override,
                    &mut turn.precomputed_span_id,
                )
                && !thought.is_empty()
            {
                expanded.push(A::make_thinking(thought, turn.locator.clone()));
            }
            if !has_structured_tool_use {
                let xml_calls = extract_xml_calls_with_override(
                    text,
                    &mut turn.hash_override,
                    &mut turn.precomputed_span_id,
                );
                if !xml_calls.is_empty() {
                    let locator = turn.locator.clone();
                    let meta = turn.meta.clone();
                    if !turn.content.is_empty()
                        || turn.weights.total() > 0
                        || !turn.media.is_empty()
                    {
                        expanded.push(A::make_prose(turn, false));
                    }
                    let last_idx = xml_calls.len().saturating_sub(1);
                    for (call_idx, xcall) in xml_calls.into_iter().enumerate() {
                        let call_entry = registry.register_xml_call_entry(
                            xcall,
                            format!("{link_prefix}[{call_idx}]"),
                            turn_step,
                        );
                        expanded.push(A::make_tool_call(
                            call_entry,
                            locator.clone(),
                            (call_idx == last_idx).then(|| meta.clone()),
                        ));
                    }
                    continue;
                }
            }
        }
        expanded.push(A::make_prose(turn, true));
    }
    expanded
}

/// Inputs for [`finalize_assistant_preextraction_scoped`].
#[derive(Debug, Clone)]
pub(crate) struct AssistantPreExtractInput<'a> {
    pub(crate) msg: &'a JsonObject,
    pub(crate) msg_idx: usize,
    pub(crate) role: WireRole,
    pub(crate) content: ChunkBody,
    pub(crate) precomputed_span_id: Option<u32>,
    pub(crate) modality_weights: ModalityWeights,
    pub(crate) media: Vec<ExtractedMedia>,
    pub(crate) hash_override: Option<String>,
    pub(crate) structured_entries: Vec<AssistantCallEntry>,
    pub(crate) xml_link_prefix: String,
    pub(crate) locale: Locale,
}

pub(crate) fn finalize_assistant_preextraction_scoped(
    input: AssistantPreExtractInput<'_>,
    slot_counter: &mut MediaSlotCounter,
    registry: &mut ToolCallRegistry,
    scope: MediaElideScope<'_>,
) -> PreExtractedMessage {
    let audio = extract_assistant_audio_scoped(
        input.msg.get("audio"),
        Some(slot_counter),
        input.locale,
        scope,
    );
    finalize_assistant_preextraction_with_audio(input, audio, registry)
}

pub(crate) fn finalize_assistant_preextraction_with_audio(
    mut input: AssistantPreExtractInput<'_>,
    audio: AssistantAudioExtract,
    registry: &mut ToolCallRegistry,
) -> PreExtractedMessage {
    if audio.tokens > 0 {
        input.modality_weights.audio += audio.tokens;
    }
    if let Some(m) = audio.media {
        input.media.push(m);
    }

    let (mut reasoning_text, sealed_tokens) = extract_reasoning_text(input.msg);
    let mut entries = input.structured_entries;
    if let ChunkBody::Text(ref mut text) = input.content {
        if reasoning_text.is_empty()
            && sealed_tokens == 0
            && let Some(inline_thought) = strip_leading_thought_with_override(
                text,
                &mut input.hash_override,
                &mut input.precomputed_span_id,
            )
            && !inline_thought.is_empty()
        {
            reasoning_text = inline_thought;
        }

        if entries.is_empty() {
            let xml_calls = extract_xml_calls_with_override(
                text,
                &mut input.hash_override,
                &mut input.precomputed_span_id,
            );
            for (call_idx, xcall) in xml_calls.into_iter().enumerate() {
                let entry = registry.register_xml_call_entry(
                    xcall,
                    format!("{}[{call_idx}]", input.xml_link_prefix),
                    CausalStep::new(input.msg_idx),
                );
                entries.push(entry);
            }
        }

        if let Some(top_refusal) = input.msg.get("refusal").and_then(Value::as_str) {
            let cleaned_refusal = top_refusal.trim();
            if !cleaned_refusal.is_empty() && !text.contains(cleaned_refusal) {
                append_paragraph_with_override(
                    text,
                    &mut input.hash_override,
                    cleaned_refusal,
                    None,
                );
                input.precomputed_span_id = None;
            }
        }
        if !audio.text.is_empty() && !text.contains(&audio.text) {
            append_paragraph_with_override(
                text,
                &mut input.hash_override,
                &audio.text,
                audio.hash_override.as_deref(),
            );
            input.precomputed_span_id = None;
        }
    }

    registry.set_assistant_calls(input.msg_idx, entries);

    PreExtractedMessage {
        msg_idx: input.msg_idx,
        role: input.role,
        content: input.content,
        precomputed_span_id: input.precomputed_span_id,
        modality_weights: input.modality_weights,
        media: input.media,
        reasoning_text,
        sealed_tokens,
        hash_override: input.hash_override,
    }
}

struct PreExtractState<'a> {
    prepared: FxHashMap<usize, PreExtractedMessage>,
    registry: ToolCallRegistry,
    xml_tool_defs: Vec<Value>,
    locale: Locale,
    scope: MediaElideScope<'a>,
}

impl<'a> PreExtractState<'a> {
    fn new(locale: Locale, scope: MediaElideScope<'a>) -> Self {
        Self {
            prepared: FxHashMap::default(),
            registry: ToolCallRegistry::default(),
            xml_tool_defs: Vec::new(),
            locale,
            scope,
        }
    }

    fn register_structured_call(
        &mut self,
        msg_idx: usize,
        mut func_slot: ObjectSlot<'_>,
        call_id: Option<String>,
        link_id: String,
        register_empty_name: bool,
    ) -> AssistantCallEntry {
        let raw_name = value_to_trimmed_string(func_slot.as_ref().get("name"));
        let call_name = if raw_name.is_empty() {
            "unknown_tool".to_string()
        } else {
            raw_name.clone()
        };
        let parsed_args = parse_tool_arguments_from_slot(&mut func_slot, &["arguments"], false)
            .unwrap_or_else(|| parse_tool_arguments_once(None));
        if register_empty_name || !raw_name.is_empty() {
            self.registry.register_call(RegisterToolCall {
                raw_name: &raw_name,
                parsed_args: &parsed_args,
                link_id: link_id.clone(),
                call_id: call_id.clone(),
                causal_step: CausalStep::new(msg_idx),
                is_xml: false,
                resolve_files: true,
            });
        }
        AssistantCallEntry {
            call_id,
            name: call_name,
            parsed_args,
            link_id: Some(link_id),
            raw_token_text: None,
        }
    }

    fn finish_message(
        &mut self,
        msg_idx: usize,
        mut msg_slot: ObjectSlot<'_>,
        role: WireRole,
        extracted: ExtractedContentBody,
        pre_audio: Option<AssistantAudioExtract>,
        slot_counter: &mut MediaSlotCounter,
    ) {
        let ExtractedContentBody {
            content: body,
            precomputed_span_id: span_id,
            modality_weights,
            media,
            hash_override,
        } = extracted;
        if role.is_system_or_developer() {
            let (cleaned, cleaned_ov, found_tools) =
                extract_xml_tools_with_override(body.into_text(), hash_override);
            let kept_span_id = found_tools.is_empty().then_some(span_id).flatten();
            self.xml_tool_defs.extend(found_tools);
            self.prepared.insert(
                msg_idx,
                PreExtractedMessage {
                    msg_idx,
                    role,
                    content: ChunkBody::Text(cleaned),
                    precomputed_span_id: kept_span_id,
                    modality_weights,
                    media,
                    hash_override: cleaned_ov,
                    ..PreExtractedMessage::default()
                },
            );
            return;
        }

        if role != WireRole::Assistant {
            self.prepared.insert(
                msg_idx,
                PreExtractedMessage {
                    msg_idx,
                    role,
                    content: body,
                    precomputed_span_id: span_id,
                    modality_weights,
                    media,
                    hash_override,
                    ..PreExtractedMessage::default()
                },
            );
            return;
        }

        self.registry
            .record_assistant_step(CausalStep::new(msg_idx));
        let mut entries: Vec<AssistantCallEntry> = Vec::new();

        if let Some(tool_calls_slot) = msg_slot.get_field_slot_mut("tool_calls")
            && let Some(call_slots) = tool_calls_slot.into_array_items()
        {
            for (call_idx, call_val_slot) in call_slots.into_iter().enumerate() {
                let Ok(call_slot) = call_val_slot.into_object() else {
                    continue;
                };
                let valid_id = first_non_empty_str(call_slot.as_ref(), &["id", "call_id"])
                    .map(ToString::to_string);
                let func_slot = if call_slot
                    .as_ref()
                    .get("function")
                    .is_some_and(Value::is_object)
                {
                    match call_slot
                        .get_slot("function")
                        .and_then(|s| s.into_object().ok())
                    {
                        Some(f) => f,
                        None => continue,
                    }
                } else {
                    call_slot
                };
                let link_id = valid_id
                    .clone()
                    .unwrap_or_else(|| format!("tool_call@messages[{msg_idx}][{call_idx}]"));
                entries.push(
                    self.register_structured_call(msg_idx, func_slot, valid_id, link_id, true),
                );
            }
        }

        if let Some(fc_val_slot) = msg_slot.get_field_slot_mut("function_call")
            && let Ok(fc_slot) = fc_val_slot.into_object()
            && !fc_slot.as_ref().is_empty()
        {
            let link_id = format!("function_call@messages[{msg_idx}]");
            entries.push(self.register_structured_call(msg_idx, fc_slot, None, link_id, false));
        }

        let pre_input = AssistantPreExtractInput {
            msg: msg_slot.as_ref(),
            msg_idx,
            role,
            content: body,
            precomputed_span_id: span_id,
            modality_weights,
            media,
            hash_override,
            structured_entries: entries,
            xml_link_prefix: format!("tool_call@messages[{msg_idx}]"),
            locale: self.locale,
        };
        let pre = match pre_audio {
            Some(audio) => {
                finalize_assistant_preextraction_with_audio(pre_input, audio, &mut self.registry)
            }
            None => finalize_assistant_preextraction_scoped(
                pre_input,
                slot_counter,
                &mut self.registry,
                self.scope,
            ),
        };
        self.prepared.insert(msg_idx, pre);
    }
}

pub(crate) fn preextract_messages_and_registry_scoped(
    messages: &[Value],
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: &mut MediaSlotCounter,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> (
    FxHashMap<usize, PreExtractedMessage>,
    ToolCallRegistry,
    Vec<Value>,
) {
    let mut state = PreExtractState::new(locale, scope);

    for (msg_idx, msg_val) in messages.iter().enumerate() {
        let Some(msg) = msg_val.as_object() else {
            continue;
        };
        if is_tool_only_system_message(msg) {
            continue;
        }
        let role = WireRole::from_json(msg.get("role"));
        let content = extract_content_body_scoped(
            msg.get("content"),
            model_name,
            vision_registry,
            Some(slot_counter),
            locale,
            scope,
        );
        state.finish_message(
            msg_idx,
            ObjectSlot::Borrowed(msg),
            role,
            content,
            None,
            slot_counter,
        );
    }

    (state.prepared, state.registry, state.xml_tool_defs)
}

/// Mutable zero-copy variant of [`preextract_messages_and_registry`] moving plain `content` and
/// inline media strings out of `messages`.
pub(crate) fn preextract_messages_and_registry_owned_scoped(
    messages: &mut [Value],
    model_name: &str,
    vision_registry: &VisionRegistry,
    slot_counter: &mut MediaSlotCounter,
    locale: Locale,
    scope: MediaElideScope<'_>,
) -> (
    FxHashMap<usize, PreExtractedMessage>,
    ToolCallRegistry,
    Vec<Value>,
) {
    let mut state = PreExtractState::new(locale, scope);

    for (msg_idx, msg_val) in messages.iter_mut().enumerate() {
        let Some(msg) = msg_val.as_object_mut() else {
            continue;
        };
        if is_tool_only_system_message(msg) {
            continue;
        }
        let role = WireRole::from_json(msg.get("role"));
        let content = extract_content_body_owned_scoped(
            msg.get_mut("content"),
            model_name,
            vision_registry,
            Some(slot_counter),
            locale,
            scope,
        );
        let pre_audio = (role == WireRole::Assistant).then(|| {
            extract_assistant_audio_owned_scoped(
                msg.get_mut("audio"),
                Some(slot_counter),
                locale,
                scope,
            )
        });
        state.finish_message(
            msg_idx,
            ObjectSlot::Owned(msg),
            role,
            content,
            pre_audio,
            slot_counter,
        );
    }

    (state.prepared, state.registry, state.xml_tool_defs)
}
