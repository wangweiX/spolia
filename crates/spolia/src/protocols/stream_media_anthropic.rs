//! Zero-DOM streaming serde visitors for Anthropic root flags, `tools`, `system`, and dual `messages`.
//!
//! Pairs with [`crate::protocols::stream_media_anthropic_blocks`] to keep streaming slot lookup
//! strictly below 600 lines with exact last-write-wins semantics on duplicate keys.

use std::borrow::Cow;
use std::fmt;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::media::stream_objects::StreamAudioObj;
use crate::media::stream_scalars::{
    IsJsonArrayFlag, IsJsonObjectFlag, NonEmptyArrayFlag, OptStr, SkipJsonValue, StreamMediaHit,
    impl_ignore_map, impl_ignore_numbers_bool, impl_ignore_seq, impl_ignore_str, impl_ignore_unit,
    impl_key_deserialize,
};
use crate::protocols::detect::is_anthropic_builtin_tool_type;
use crate::protocols::stream_media_anthropic_blocks::{DualContentField, DualContentSeed};
use crate::tools::schemas::GEMINI_HOSTED_TOOL_KEYS;
use crate::types::WireRole;

#[derive(Clone, Copy)]
enum ToolProbeKey {
    InputSchema,
    CacheControl,
    Type,
    Function,
    FnDeclsCamel,
    FnDeclsSnake,
    GeminiHosted(usize),
    Other,
}

impl_key_deserialize!(ToolProbeKey, "tool object key", |v| match v {
    "input_schema" => ToolProbeKey::InputSchema,
    "cache_control" => ToolProbeKey::CacheControl,
    "type" => ToolProbeKey::Type,
    "function" => ToolProbeKey::Function,
    "functionDeclarations" => ToolProbeKey::FnDeclsCamel,
    "function_declarations" => ToolProbeKey::FnDeclsSnake,
    other => match GEMINI_HOSTED_TOOL_KEYS.iter().position(|&k| k == other) {
        Some(idx) => ToolProbeKey::GeminiHosted(idx),
        None => ToolProbeKey::Other,
    },
});

struct ProviderToolElemProbe {
    anthropic: bool,
    gemini: bool,
    chat_veto: bool,
}

impl<'de> de::Deserialize<'de> for ProviderToolElemProbe {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ProviderToolElemProbe;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("tool definition")
            }
            impl_ignore_numbers_bool!(ProviderToolElemProbe {
                anthropic: false,
                gemini: false,
                chat_veto: false,
            });
            impl_ignore_str!(ProviderToolElemProbe {
                anthropic: false,
                gemini: false,
                chat_veto: false,
            });
            impl_ignore_unit!(ProviderToolElemProbe {
                anthropic: false,
                gemini: false,
                chat_veto: false,
            });
            impl_ignore_seq!(ProviderToolElemProbe {
                anthropic: false,
                gemini: false,
                chat_veto: false,
            });
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut has_input_schema = false;
                let mut cache_control_is_obj = false;
                let mut tool_type: Option<Cow<'de, str>> = None;
                let mut function_is_obj = false;
                let mut fn_decls_camel: Option<bool> = None;
                let mut fn_decls_snake: Option<bool> = None;
                let mut gemini_hosted = [false; 10];
                while let Some(key) = map.next_key::<ToolProbeKey>()? {
                    match key {
                        ToolProbeKey::InputSchema => {
                            has_input_schema = true;
                            let _: SkipJsonValue = map.next_value()?;
                        }
                        ToolProbeKey::CacheControl => {
                            cache_control_is_obj = map.next_value::<IsJsonObjectFlag>()?.0;
                        }
                        ToolProbeKey::Type => {
                            tool_type = map.next_value::<OptStr<'de>>()?.0;
                        }
                        ToolProbeKey::Function => {
                            function_is_obj = map.next_value::<IsJsonObjectFlag>()?.0;
                        }
                        ToolProbeKey::FnDeclsCamel => {
                            fn_decls_camel = Some(map.next_value::<IsJsonArrayFlag>()?.0);
                        }
                        ToolProbeKey::FnDeclsSnake => {
                            fn_decls_snake = Some(map.next_value::<IsJsonArrayFlag>()?.0);
                        }
                        ToolProbeKey::GeminiHosted(idx) => {
                            gemini_hosted[idx] = map.next_value::<IsJsonObjectFlag>()?.0;
                        }
                        ToolProbeKey::Other => {
                            let _: SkipJsonValue = map.next_value()?;
                        }
                    }
                }
                let anthropic = has_input_schema
                    || cache_control_is_obj
                    || tool_type
                        .as_deref()
                        .is_some_and(is_anthropic_builtin_tool_type);
                let gemini = fn_decls_camel.or(fn_decls_snake).unwrap_or(false)
                    || gemini_hosted.into_iter().any(|b| b);
                let chat_veto = !has_input_schema
                    && function_is_obj
                    && tool_type
                        .as_deref()
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("function"));
                Ok(ProviderToolElemProbe {
                    anthropic,
                    gemini,
                    chat_veto,
                })
            }
        }
        deserializer.deserialize_any(V)
    }
}

/// Probes top-level `tools` in one streaming pass for Anthropic, Gemini, and OpenAI Chat markers.
#[derive(Debug, Default)]
pub(super) struct ProviderToolsProbe {
    pub(super) has_anthropic: bool,
    pub(super) has_gemini: bool,
    pub(super) has_chat_veto: bool,
}

impl<'de> de::Deserialize<'de> for ProviderToolsProbe {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ProviderToolsProbe;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("tools array")
            }
            impl_ignore_numbers_bool!(ProviderToolsProbe::default());
            impl_ignore_str!(ProviderToolsProbe::default());
            impl_ignore_unit!(ProviderToolsProbe::default());
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = ProviderToolsProbe::default();
                while let Some(elem) = seq.next_element::<ProviderToolElemProbe>()? {
                    out.has_anthropic |= elem.anthropic;
                    out.has_gemini |= elem.gemini;
                    out.has_chat_veto |= elem.chat_veto;
                    if out.has_anthropic && out.has_gemini && out.has_chat_veto {
                        while seq.next_element::<SkipJsonValue>()?.is_some() {}
                        return Ok(out);
                    }
                }
                Ok(out)
            }
            impl_ignore_map!(ProviderToolsProbe::default());
        }
        deserializer.deserialize_any(V)
    }
}

#[derive(Clone, Copy)]
enum DualMsgKey {
    Role,
    Tools,
    ToolCalls,
    FunctionCall,
    Content,
    Audio,
    CacheControl,
    Other,
}

impl_key_deserialize!(DualMsgKey, "dialog message key", |v| match v {
    "role" => DualMsgKey::Role,
    "tools" => DualMsgKey::Tools,
    "tool_calls" => DualMsgKey::ToolCalls,
    "function_call" => DualMsgKey::FunctionCall,
    "content" => DualMsgKey::Content,
    "audio" => DualMsgKey::Audio,
    "cache_control" => DualMsgKey::CacheControl,
    _ => DualMsgKey::Other,
});

/// Streamed top-level `messages` array supporting both OpenAI Chat and Anthropic Messages slots.
#[derive(Debug, Default)]
pub(super) enum DualMessagesField<'a> {
    #[default]
    AbsentOrNonArray,
    Array {
        chat_hit: Option<StreamMediaHit<'a>>,
        anth_hits: Vec<StreamMediaHit<'a>>,
        has_anthropic_marker: bool,
        has_chat_veto: bool,
    },
}

struct DualMessageSeed<'b, 'a> {
    target_slot: usize,
    chat_slot: &'b mut usize,
    chat_found: &'b mut Option<StreamMediaHit<'a>>,
    anth_hits: &'b mut Vec<StreamMediaHit<'a>>,
    anth_max: usize,
    collect_chat: bool,
    collect_anth: bool,
    has_anthropic_marker: &'b mut bool,
    has_chat_veto: &'b mut bool,
}

impl<'de> DeserializeSeed<'de> for DualMessageSeed<'_, 'de> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for DualMessageSeed<'_, 'de> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("dialog message")
    }
    impl_ignore_numbers_bool!(());
    impl_ignore_str!(());
    impl_ignore_unit!(());
    impl_ignore_seq!(());
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let chat_rem = if self.collect_chat && self.chat_found.is_none() {
            self.target_slot
                .saturating_add(1)
                .saturating_sub(*self.chat_slot)
        } else {
            0
        };
        let anth_rem = if self.collect_anth {
            self.anth_max.saturating_sub(self.anth_hits.len())
        } else {
            0
        };
        let mut role: Option<Cow<'de, str>> = None;
        let mut has_non_empty_tools = false;
        let mut tool_calls_is_arr = false;
        let mut function_call_is_obj = false;
        let mut content: Option<DualContentField<'de>> = None;
        let mut audio: Option<StreamAudioObj<'de>> = None;
        let mut msg_cache_control = false;

        while let Some(key) = map.next_key::<DualMsgKey>()? {
            match key {
                DualMsgKey::Role => role = map.next_value::<OptStr<'de>>()?.0,
                DualMsgKey::Tools => {
                    has_non_empty_tools = map.next_value::<NonEmptyArrayFlag>()?.0;
                }
                DualMsgKey::ToolCalls => {
                    tool_calls_is_arr = map.next_value::<IsJsonArrayFlag>()?.0;
                }
                DualMsgKey::FunctionCall => {
                    function_call_is_obj = map.next_value::<IsJsonObjectFlag>()?.0;
                }
                DualMsgKey::Content => {
                    content = Some(map.next_value_seed(DualContentSeed {
                        chat_max: chat_rem,
                        anth_max: anth_rem,
                        depth: 0,
                    })?);
                }
                DualMsgKey::Audio => {
                    audio = Some(map.next_value::<StreamAudioObj<'de>>()?);
                }
                DualMsgKey::CacheControl => {
                    msg_cache_control = map.next_value::<IsJsonObjectFlag>()?.0;
                }
                DualMsgKey::Other => {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
        }

        if msg_cache_control || content.as_ref().is_some_and(|c| c.has_anthropic_marker) {
            *self.has_anthropic_marker = true;
        }

        let wire_role = role.as_deref().map_or(WireRole::Empty, WireRole::parse);
        if wire_role.is_openai_chat_exclusive()
            || tool_calls_is_arr
            || function_call_is_obj
            || content.as_ref().is_some_and(|c| c.has_chat_veto)
        {
            *self.has_chat_veto = true;
        }
        let is_empty_content = content.as_ref().is_none_or(|c| c.is_empty);
        let skip_chat =
            wire_role.is_system_or_developer() && has_non_empty_tools && is_empty_content;

        if let Some(c) = content {
            if self.collect_anth {
                for hit in c.anth_hits {
                    if self.anth_hits.len() >= self.anth_max {
                        break;
                    }
                    self.anth_hits.push(hit);
                }
            }
            if self.collect_chat && !skip_chat && self.chat_found.is_none() {
                for hit in c.chat_hits {
                    if *self.chat_slot == self.target_slot {
                        *self.chat_found = Some(hit);
                        break;
                    }
                    *self.chat_slot += 1;
                }
            }
        }
        if self.collect_chat
            && !skip_chat
            && self.chat_found.is_none()
            && wire_role == WireRole::Assistant
            && let Some(audio_obj) = audio
            && let Some(hit) = audio_obj.resolve_assistant_audio()
        {
            if *self.chat_slot == self.target_slot {
                *self.chat_found = Some(hit);
            } else {
                *self.chat_slot += 1;
            }
        }
        Ok(())
    }
}

pub(super) struct DualMessagesSeed {
    pub(super) target_slot: usize,
    pub(super) collect_chat: bool,
    pub(super) collect_anth: bool,
    pub(super) need_anth_marker: bool,
}

impl<'de> DeserializeSeed<'de> for DualMessagesSeed {
    type Value = DualMessagesField<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for DualMessagesSeed {
    type Value = DualMessagesField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("messages array")
    }
    impl_ignore_numbers_bool!(DualMessagesField::AbsentOrNonArray);
    impl_ignore_str!(DualMessagesField::AbsentOrNonArray);
    impl_ignore_unit!(DualMessagesField::AbsentOrNonArray);
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let anth_max = self.target_slot.saturating_add(1);
        let mut chat_slot = 0usize;
        let mut chat_found: Option<StreamMediaHit<'de>> = None;
        let mut anth_hits: Vec<StreamMediaHit<'de>> = Vec::new();
        let mut has_anthropic_marker = false;
        let mut has_chat_veto = false;

        loop {
            let need_chat = self.collect_chat && chat_found.is_none();
            let need_anth = self.collect_anth && anth_hits.len() < anth_max;
            let need_probe = self.need_anth_marker && !has_chat_veto;
            if !need_chat && !need_anth && !need_probe {
                break;
            }
            if seq
                .next_element_seed(DualMessageSeed {
                    target_slot: self.target_slot,
                    chat_slot: &mut chat_slot,
                    chat_found: &mut chat_found,
                    anth_hits: &mut anth_hits,
                    anth_max,
                    collect_chat: self.collect_chat,
                    collect_anth: self.collect_anth,
                    has_anthropic_marker: &mut has_anthropic_marker,
                    has_chat_veto: &mut has_chat_veto,
                })?
                .is_none()
            {
                return Ok(DualMessagesField::Array {
                    chat_hit: chat_found,
                    anth_hits,
                    has_anthropic_marker,
                    has_chat_veto,
                });
            }
        }
        while seq.next_element::<SkipJsonValue>()?.is_some() {}
        Ok(DualMessagesField::Array {
            chat_hit: chat_found,
            anth_hits,
            has_anthropic_marker,
            has_chat_veto,
        })
    }
    impl_ignore_map!(DualMessagesField::AbsentOrNonArray);
}
