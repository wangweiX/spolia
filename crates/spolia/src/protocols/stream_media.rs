//! Zero-DOM streaming JSON slot locator for built-in Anthropic Messages, OpenAI Chat, and Responses APIs.
//!
//! Drives `serde_json::Deserializer` directly with `DeserializeSeed` and `IgnoredAny` to locate
//! the `target_slot`-th inline binary media attachment without constructing a `serde_json::Value` DOM.

use std::borrow::Cow;
use std::fmt;

use serde::de::{DeserializeSeed, Deserializer, MapAccess, Visitor};

use crate::media::stream_scalars::{
    IsJsonArrayFlag, IsJsonObjectFlag, OptStr, SkipJsonValue, StreamMediaHit,
    impl_ignore_numbers_bool, impl_ignore_seq, impl_ignore_str, impl_ignore_unit,
    impl_key_deserialize,
};
use crate::protocols::detect::{
    NON_DIALOG_MODEL_MARKERS, NON_DIALOG_PAYLOAD_KEYS, RESPONSES_ENDPOINT_SUFFIXES,
    RESPONSES_EXCLUSIVE_KEYS, is_anthropic_messages_endpoint, is_gemini_generate_content_endpoint,
    is_non_dialog_endpoint, normalize_endpoint_path,
};
use crate::protocols::stream_media_anthropic::{
    DualMessagesField, DualMessagesSeed, ProviderToolsProbe,
};
use crate::protocols::stream_media_anthropic_blocks::{AnthropicSystemField, AnthropicSystemSeed};
use crate::protocols::stream_media_gemini::{
    GeminiContentsField, GeminiContentsSeed, GeminiSystemField, GeminiSystemSeed,
};
use crate::protocols::stream_media_responses::{
    ConversationIdFlag, InputSeed, InstructionsField, InstructionsSeed, ResponsesInputField,
};
use crate::types::MediaBinaryStatus;

#[derive(Debug, Default)]
struct GeminiStreamFields<'a> {
    has_messages_key: bool,
    has_input_key: bool,
    has_contents_key: bool,
    has_gemini_tools: bool,
    contents: GeminiContentsField<'a>,
    sys: [Option<GeminiSystemField<'a>>; 2],
    gen_cfg: [Option<bool>; 2],
    tool_cfg: [Option<bool>; 2],
    safety: [Option<bool>; 2],
    cached: [Option<Option<Cow<'a, str>>>; 2],
}

impl<'a> GeminiStreamFields<'a> {
    fn read_gemini_key<'de, A: MapAccess<'de>>(
        &mut self,
        key: RootKey,
        map: &mut A,
        max_needed: usize,
        allow_gemini: bool,
        need_marker: bool,
    ) -> Result<bool, A::Error>
    where
        'de: 'a,
    {
        match key {
            RootKey::Contents => {
                self.has_contents_key = true;
                if allow_gemini {
                    self.contents = map.next_value_seed(GeminiContentsSeed {
                        max_needed,
                        need_marker,
                    })?;
                } else {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
            RootKey::SystemInstruction(idx) => {
                if allow_gemini {
                    self.sys[idx] = Some(map.next_value_seed(GeminiSystemSeed { max_needed })?);
                } else {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
            RootKey::GenerationConfig(idx) => {
                self.gen_cfg[idx] = Some(map.next_value::<IsJsonObjectFlag>()?.0);
            }
            RootKey::ToolConfig(idx) => {
                self.tool_cfg[idx] = Some(map.next_value::<IsJsonObjectFlag>()?.0);
            }
            RootKey::SafetySettings(idx) => {
                self.safety[idx] = Some(map.next_value::<IsJsonArrayFlag>()?.0);
            }
            RootKey::CachedContent(idx) => {
                self.cached[idx] = Some(map.next_value::<OptStr<'de>>()?.0);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn match_and_take_slot(
        self,
        target_slot: usize,
        is_ep_or_wrapped: bool,
        outer_has_messages_or_input: bool,
    ) -> Option<Option<StreamMediaHit<'a>>> {
        let [sys_c, sys_s] = self.sys;
        let gemini_sys = sys_c.or(sys_s);
        let [cached_c, cached_s] = self.cached;
        let has_cached_content = cached_c
            .or(cached_s)
            .flatten()
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        let has_gemini_root_marker = gemini_sys
            .as_ref()
            .is_some_and(GeminiSystemField::is_marker)
            || self.gen_cfg[0].or(self.gen_cfg[1]).unwrap_or(false)
            || self.tool_cfg[0].or(self.tool_cfg[1]).unwrap_or(false)
            || self.safety[0].or(self.safety[1]).unwrap_or(false);
        let matched = match &self.contents {
            GeminiContentsField::Array {
                has_gemini_marker, ..
            } => {
                is_ep_or_wrapped
                    || has_cached_content
                    || has_gemini_root_marker
                    || self.has_gemini_tools
                    || *has_gemini_marker
            }
            GeminiContentsField::AbsentOrNull => {
                !outer_has_messages_or_input
                    && !self.has_messages_key
                    && !self.has_input_key
                    && (has_cached_content
                        || (is_ep_or_wrapped
                            && (gemini_sys
                                .as_ref()
                                .is_some_and(GeminiSystemField::is_non_empty)
                                || self.has_gemini_tools)))
            }
            GeminiContentsField::Other => false,
        };
        if !matched {
            return None;
        }
        let mut sys_hits = gemini_sys.map_or_else(Vec::new, GeminiSystemField::into_hits);
        if target_slot < sys_hits.len() {
            return Some(Some(sys_hits.swap_remove(target_slot)));
        }
        let remaining = target_slot - sys_hits.len();
        let mut content_hits = match self.contents {
            GeminiContentsField::Array { hits, .. } => hits,
            GeminiContentsField::AbsentOrNull | GeminiContentsField::Other => Vec::new(),
        };
        Some((remaining < content_hits.len()).then(|| content_hits.swap_remove(remaining)))
    }
}

struct GeminiWrappedRootSeed {
    max_needed: usize,
}

impl<'de> DeserializeSeed<'de> for GeminiWrappedRootSeed {
    type Value = Option<GeminiStreamFields<'de>>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for GeminiWrappedRootSeed {
    type Value = Option<GeminiStreamFields<'de>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gemini generateContentRequest object")
    }
    impl_ignore_numbers_bool!(None);
    impl_ignore_str!(None);
    impl_ignore_unit!(None);
    impl_ignore_seq!(None);
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut fields = GeminiStreamFields::default();
        while let Some(key) = map.next_key::<RootKey>()? {
            if fields.read_gemini_key(key, &mut map, self.max_needed, true, false)? {
                continue;
            }
            match key {
                RootKey::Tools => {
                    fields.has_gemini_tools = map.next_value::<ProviderToolsProbe>()?.has_gemini;
                }
                RootKey::Messages => {
                    fields.has_messages_key = true;
                    let _: SkipJsonValue = map.next_value()?;
                }
                RootKey::Input => {
                    fields.has_input_key = true;
                    let _: SkipJsonValue = map.next_value()?;
                }
                _ => {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
        }
        Ok(Some(fields))
    }
}

#[derive(Debug, Default)]
struct StreamRoot<'a> {
    has_messages_key: bool,
    has_input_key: bool,
    messages: DualMessagesField<'a>,
    system: AnthropicSystemField<'a>,
    has_anthropic_version: bool,
    has_anthropic_beta: bool,
    has_cache_control_obj: bool,
    has_output_config_obj: bool,
    has_context_mgmt_obj: bool,
    has_mcp_servers_arr: bool,
    has_anthropic_tools: bool,
    has_chat_tool_veto: bool,
    gemini: GeminiStreamFields<'a>,
    gemini_req: [Option<Option<GeminiStreamFields<'a>>>; 2],
    model: Option<Cow<'a, str>>,
    has_non_dialog_payload_key: bool,
    has_exclusive_signal: bool,
    previous_response_id: Option<Cow<'a, str>>,
    has_conversation_id: bool,
    instructions: InstructionsField<'a>,
    input: ResponsesInputField<'a>,
}

#[derive(Clone, Copy)]
enum RootKey {
    Messages,
    System,
    AnthropicVersion,
    AnthropicBeta,
    CacheControl,
    OutputConfig,
    ContextManagement,
    McpServers,
    Tools,
    Contents,
    GenerateContentRequest(usize),
    SystemInstruction(usize),
    GenerationConfig(usize),
    ToolConfig(usize),
    SafetySettings(usize),
    CachedContent(usize),
    Model,
    Input,
    Instructions,
    PreviousResponseId,
    Conversation,
    NonDialogPayloadKey,
    ResponsesExclusiveOnly,
    Other,
}

impl_key_deserialize!(RootKey, "root request key", |v| match v {
    "messages" => RootKey::Messages,
    "system" => RootKey::System,
    "anthropic_version" => RootKey::AnthropicVersion,
    "anthropic_beta" => RootKey::AnthropicBeta,
    "cache_control" => RootKey::CacheControl,
    "output_config" => RootKey::OutputConfig,
    "context_management" => RootKey::ContextManagement,
    "mcp_servers" => RootKey::McpServers,
    "tools" => RootKey::Tools,
    "contents" => RootKey::Contents,
    "generateContentRequest" => RootKey::GenerateContentRequest(0),
    "generate_content_request" => RootKey::GenerateContentRequest(1),
    "systemInstruction" => RootKey::SystemInstruction(0),
    "system_instruction" => RootKey::SystemInstruction(1),
    "generationConfig" => RootKey::GenerationConfig(0),
    "generation_config" => RootKey::GenerationConfig(1),
    "toolConfig" => RootKey::ToolConfig(0),
    "tool_config" => RootKey::ToolConfig(1),
    "safetySettings" => RootKey::SafetySettings(0),
    "safety_settings" => RootKey::SafetySettings(1),
    "cachedContent" => RootKey::CachedContent(0),
    "cached_content" => RootKey::CachedContent(1),
    "model" => RootKey::Model,
    "input" => RootKey::Input,
    "instructions" => RootKey::Instructions,
    "previous_response_id" => RootKey::PreviousResponseId,
    "conversation" => RootKey::Conversation,
    _ if NON_DIALOG_PAYLOAD_KEYS.contains(&v) => RootKey::NonDialogPayloadKey,
    _ if RESPONSES_EXCLUSIVE_KEYS.contains(&v) => RootKey::ResponsesExclusiveOnly,
    _ => RootKey::Other,
});

struct RootSeed {
    target_slot: usize,
    allow_anthropic: bool,
    is_anthropic_endpoint: bool,
    allow_gemini: bool,
    is_gemini_endpoint: bool,
}

impl<'de> DeserializeSeed<'de> for RootSeed {
    type Value = Option<StreamRoot<'de>>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for RootSeed {
    type Value = Option<StreamRoot<'de>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON root value")
    }
    impl_ignore_numbers_bool!(None);
    impl_ignore_str!(None);
    impl_ignore_unit!(None);
    impl_ignore_seq!(None);
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let max_needed = self.target_slot.saturating_add(1);
        let mut root = StreamRoot::default();
        while let Some(key) = map.next_key::<RootKey>()? {
            if root.gemini.read_gemini_key(
                key,
                &mut map,
                max_needed,
                self.allow_gemini,
                !self.is_gemini_endpoint,
            )? {
                continue;
            }
            match key {
                RootKey::Messages => {
                    root.has_messages_key = true;
                    root.messages = map.next_value_seed(DualMessagesSeed {
                        target_slot: self.target_slot,
                        collect_chat: !self.is_anthropic_endpoint,
                        collect_anth: self.allow_anthropic,
                        need_anth_marker: self.allow_anthropic && !self.is_anthropic_endpoint,
                    })?;
                }
                RootKey::System => {
                    root.system = map.next_value_seed(AnthropicSystemSeed {
                        max_needed: if self.allow_anthropic { max_needed } else { 0 },
                    })?;
                }
                RootKey::AnthropicVersion => {
                    root.has_anthropic_version = true;
                    let _: SkipJsonValue = map.next_value()?;
                }
                RootKey::AnthropicBeta => {
                    root.has_anthropic_beta = true;
                    let _: SkipJsonValue = map.next_value()?;
                }
                RootKey::CacheControl => {
                    root.has_cache_control_obj = map.next_value::<IsJsonObjectFlag>()?.0;
                }
                RootKey::OutputConfig => {
                    root.has_output_config_obj = map.next_value::<IsJsonObjectFlag>()?.0;
                }
                RootKey::ContextManagement => {
                    root.has_context_mgmt_obj = map.next_value::<IsJsonObjectFlag>()?.0;
                }
                RootKey::McpServers => {
                    root.has_mcp_servers_arr = map.next_value::<IsJsonArrayFlag>()?.0;
                }
                RootKey::Tools => {
                    let probe_anth = self.allow_anthropic && !self.is_anthropic_endpoint;
                    if probe_anth || self.allow_gemini {
                        let probe = map.next_value::<ProviderToolsProbe>()?;
                        root.has_anthropic_tools = probe.has_anthropic;
                        root.gemini.has_gemini_tools = probe.has_gemini;
                        root.has_chat_tool_veto = probe.has_chat_veto;
                    } else {
                        let _: SkipJsonValue = map.next_value()?;
                    }
                }
                RootKey::GenerateContentRequest(idx) => {
                    if self.allow_gemini {
                        root.gemini_req[idx] =
                            Some(map.next_value_seed(GeminiWrappedRootSeed { max_needed })?);
                    } else {
                        let _: SkipJsonValue = map.next_value()?;
                    }
                }
                RootKey::Model => root.model = map.next_value::<OptStr<'de>>()?.0,
                RootKey::Input => {
                    root.has_input_key = true;
                    root.input = map.next_value_seed(InputSeed { max_needed })?;
                }
                RootKey::Instructions => {
                    root.has_exclusive_signal = true;
                    root.instructions = map.next_value_seed(InstructionsSeed { max_needed })?;
                }
                RootKey::PreviousResponseId => {
                    root.has_exclusive_signal = true;
                    root.previous_response_id = map.next_value::<OptStr<'de>>()?.0;
                }
                RootKey::Conversation => {
                    root.has_exclusive_signal = true;
                    root.has_conversation_id = map.next_value::<ConversationIdFlag>()?.0;
                }
                RootKey::NonDialogPayloadKey => {
                    root.has_non_dialog_payload_key = true;
                    let _: SkipJsonValue = map.next_value()?;
                }
                RootKey::ResponsesExclusiveOnly => {
                    root.has_exclusive_signal = true;
                    let _: SkipJsonValue = map.next_value()?;
                }
                _ => {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
        }
        Ok(Some(root))
    }
}

/// Locates the `target_slot`-th inline binary media attachment in a built-in Anthropic Messages,
/// Google Gemini `generateContent`, OpenAI Chat, or OpenAI Responses payload without constructing a DOM.
pub(crate) fn extract_builtin_media_at_slot_streaming<'a>(
    body_bytes: &'a [u8],
    target_slot: usize,
    request_endpoint: Option<&str>,
) -> Result<Option<StreamMediaHit<'a>>, MediaBinaryStatus> {
    let clean_path = normalize_endpoint_path(request_endpoint);
    let is_responses_endpoint = RESPONSES_ENDPOINT_SUFFIXES
        .iter()
        .any(|suffix| clean_path.ends_with(suffix));
    let is_chat_completions_endpoint = clean_path.ends_with("/chat/completions");
    let is_gemini_endpoint = !is_chat_completions_endpoint
        && !is_responses_endpoint
        && is_gemini_generate_content_endpoint(&clean_path);
    let is_anthropic_endpoint = !is_chat_completions_endpoint
        && !is_responses_endpoint
        && !is_gemini_endpoint
        && is_anthropic_messages_endpoint(&clean_path);
    let allow_anthropic =
        !is_chat_completions_endpoint && !is_responses_endpoint && !is_gemini_endpoint;
    let allow_gemini =
        !is_chat_completions_endpoint && !is_responses_endpoint && !is_anthropic_endpoint;

    let mut de = serde_json::Deserializer::from_slice(body_bytes);
    let root_opt = RootSeed {
        target_slot,
        allow_anthropic,
        is_anthropic_endpoint,
        allow_gemini,
        is_gemini_endpoint,
    }
    .deserialize(&mut de)
    .map_err(|_| MediaBinaryStatus::Truncated)?;
    de.end().map_err(|_| MediaBinaryStatus::Truncated)?;
    let Some(root) = root_opt else {
        return Err(MediaBinaryStatus::Unsupported);
    };

    if is_non_dialog_endpoint(&clean_path) {
        return Err(MediaBinaryStatus::Unsupported);
    }

    if let DualMessagesField::Array {
        chat_hit,
        mut anth_hits,
        has_anthropic_marker,
        has_chat_veto: has_msg_chat_veto,
    } = root.messages
    {
        let has_exclusive_anth_root = is_anthropic_endpoint
            || root.has_anthropic_version
            || root.has_anthropic_beta
            || root.system.is_string_or_array()
            || root.has_output_config_obj
            || root.has_context_mgmt_obj
            || root.has_mcp_servers_arr;
        let has_chat_veto = root.has_chat_tool_veto || has_msg_chat_veto;
        let matched_anthropic = allow_anthropic
            && (has_exclusive_anth_root
                || (!has_chat_veto
                    && (root.has_cache_control_obj
                        || root.has_anthropic_tools
                        || has_anthropic_marker)));
        if matched_anthropic {
            let mut sys_hits = match root.system {
                AnthropicSystemField::Array { hits } => hits,
                AnthropicSystemField::AbsentOrOther | AnthropicSystemField::String => Vec::new(),
            };
            if target_slot < sys_hits.len() {
                return Ok(Some(sys_hits.swap_remove(target_slot)));
            }
            let remaining = target_slot - sys_hits.len();
            return Ok((remaining < anth_hits.len()).then(|| anth_hits.swap_remove(remaining)));
        }
        return Ok(chat_hit);
    }

    if allow_gemini {
        let outer_has_msg_or_in = root.has_messages_key || root.has_input_key;
        let [req_c, req_s] = root.gemini_req;
        let wrapped = if !outer_has_msg_or_in && !root.gemini.has_contents_key {
            req_c.or(req_s).flatten()
        } else {
            None
        };
        let (eff_gemini, is_ep_or_wrapped) = match wrapped {
            Some(inner) => (inner, true),
            None => (root.gemini, is_gemini_endpoint),
        };
        if let Some(hit) =
            eff_gemini.match_and_take_slot(target_slot, is_ep_or_wrapped, outer_has_msg_or_in)
        {
            return Ok(hit);
        }
    }

    if root.has_non_dialog_payload_key {
        return Err(MediaBinaryStatus::Unsupported);
    }

    let model_lower = root
        .model
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if !model_lower.is_empty()
        && !is_responses_endpoint
        && NON_DIALOG_MODEL_MARKERS
            .iter()
            .any(|marker| model_lower.contains(marker))
    {
        return Err(MediaBinaryStatus::Unsupported);
    }

    let matched_responses = match &root.input {
        ResponsesInputField::Array {
            is_empty,
            has_typed_or_role_item,
            ..
        } => {
            if !*is_empty {
                (is_responses_endpoint || !is_chat_completions_endpoint) && *has_typed_or_role_item
            } else {
                is_responses_endpoint
                    || (!is_chat_completions_endpoint && root.has_exclusive_signal)
            }
        }
        ResponsesInputField::String => {
            is_responses_endpoint || (!is_chat_completions_endpoint && root.has_exclusive_signal)
        }
        ResponsesInputField::AbsentOrNull => {
            if is_chat_completions_endpoint {
                false
            } else if root
                .previous_response_id
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                || root.has_conversation_id
            {
                true
            } else {
                matches!(
                    root.instructions,
                    InstructionsField::NonEmptyString
                        | InstructionsField::Array {
                            is_empty: false,
                            ..
                        }
                )
            }
        }
        ResponsesInputField::Other => false,
    };

    if !matched_responses {
        return Err(MediaBinaryStatus::Unsupported);
    }

    let mut ins_hits = match root.instructions {
        InstructionsField::Array { hits, .. } => hits,
        InstructionsField::EmptyOrOther | InstructionsField::NonEmptyString => Vec::new(),
    };
    if target_slot < ins_hits.len() {
        return Ok(Some(ins_hits.swap_remove(target_slot)));
    }
    let remaining_slot = target_slot - ins_hits.len();
    let mut input_hits = match root.input {
        ResponsesInputField::Array { hits, .. } => hits,
        _ => Vec::new(),
    };
    if remaining_slot < input_hits.len() {
        Ok(Some(input_hits.swap_remove(remaining_slot)))
    } else {
        Ok(None)
    }
}
