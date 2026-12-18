//! Zero-DOM streaming serde visitors for OpenAI Responses `conversation`, `instructions`, and `input`.
//!
//! Decouples Responses-specific item and slot deserialization seeds from Chat Completions and root
//! protocol dispatch in [`crate::protocols::stream_media`].

use std::borrow::Cow;
use std::fmt;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::media::source::CONTENT_PART_TYPES;
use crate::media::stream_parts::{
    ContentField, ContentFieldSeed, PartKey, StreamPartData, collect_seq_part_hits,
};
use crate::media::stream_scalars::{
    NonEmptyArrayFlag, OptStr, SkipJsonValue, StreamMediaHit, TypeRoleField, impl_ignore_map,
    impl_ignore_numbers_bool, impl_ignore_seq, impl_ignore_str, impl_ignore_unit,
    impl_key_deserialize, resolve_cow_generated_image,
};
use crate::protocols::responses_items::RESPONSES_TOOL_OUTPUT_TYPES;

#[derive(Debug, Default)]
pub(super) struct ConversationIdFlag(pub(super) bool);

#[derive(Clone, Copy)]
enum ConvKey {
    Id,
    Other,
}

impl_key_deserialize!(ConvKey, "conversation key", |v| if v == "id" {
    ConvKey::Id
} else {
    ConvKey::Other
});

impl<'de> de::Deserialize<'de> for ConversationIdFlag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ConversationIdFlag;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("conversation string or object")
            }
            impl_ignore_numbers_bool!(ConversationIdFlag(false));
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ConversationIdFlag(!v.trim().is_empty()))
            }
            impl_ignore_unit!(ConversationIdFlag(false));
            impl_ignore_seq!(ConversationIdFlag(false));
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut has_id = false;
                while let Some(key) = map.next_key::<ConvKey>()? {
                    match key {
                        ConvKey::Id => {
                            has_id = map
                                .next_value::<OptStr<'de>>()?
                                .0
                                .as_deref()
                                .is_some_and(|s| !s.trim().is_empty());
                        }
                        ConvKey::Other => {
                            let _: SkipJsonValue = map.next_value()?;
                        }
                    }
                }
                Ok(ConversationIdFlag(has_id))
            }
        }
        deserializer.deserialize_any(V)
    }
}

#[derive(Debug, Default)]
pub(super) enum InstructionsField<'a> {
    #[default]
    EmptyOrOther,
    NonEmptyString,
    Array {
        is_empty: bool,
        hits: Vec<StreamMediaHit<'a>>,
    },
}

pub(super) struct InstructionsSeed {
    pub(super) max_needed: usize,
}

impl<'de> DeserializeSeed<'de> for InstructionsSeed {
    type Value = InstructionsField<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for InstructionsSeed {
    type Value = InstructionsField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("instructions string or array")
    }
    impl_ignore_numbers_bool!(InstructionsField::EmptyOrOther);
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(if v.trim().is_empty() {
            InstructionsField::EmptyOrOther
        } else {
            InstructionsField::NonEmptyString
        })
    }
    impl_ignore_unit!(InstructionsField::EmptyOrOther);
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        let (is_empty, hits) = collect_seq_part_hits(seq, self.max_needed)?;
        Ok(InstructionsField::Array { is_empty, hits })
    }
    impl_ignore_map!(InstructionsField::EmptyOrOther);
}

#[derive(Clone, Copy)]
enum RespItemKey {
    Type,
    Role,
    Tools,
    Content,
    Output,
    Outputs,
    Result,
    OutputFormat,
    Part(PartKey),
}

impl_key_deserialize!(RespItemKey, "responses item key", |v| match v {
    "type" => RespItemKey::Type,
    "role" => RespItemKey::Role,
    "tools" => RespItemKey::Tools,
    "content" => RespItemKey::Content,
    "output" => RespItemKey::Output,
    "outputs" => RespItemKey::Outputs,
    "result" => RespItemKey::Result,
    "output_format" => RespItemKey::OutputFormat,
    other => RespItemKey::Part(PartKey::from_str(other)),
});

struct ResponsesItemSeed<'b, 'a> {
    out: &'b mut Vec<StreamMediaHit<'a>>,
    max_needed: usize,
    has_typed_or_role_item: &'b mut bool,
}

impl<'de> DeserializeSeed<'de> for ResponsesItemSeed<'_, 'de> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ResponsesItemSeed<'_, 'de> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("responses input item")
    }
    impl_ignore_numbers_bool!(());
    impl_ignore_str!(());
    impl_ignore_unit!(());
    impl_ignore_seq!(());
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let remaining = self.max_needed.saturating_sub(self.out.len());
        let mut raw_type = TypeRoleField::default();
        let mut raw_role = TypeRoleField::default();
        let mut has_non_empty_tools = false;
        let mut content: Option<ContentField<'de>> = None;
        let mut output: Option<ContentField<'de>> = None;
        let mut outputs: Option<ContentField<'de>> = None;
        let mut result: Option<Cow<'de, str>> = None;
        let mut output_format: Option<Cow<'de, str>> = None;
        let mut part = StreamPartData::default();

        while let Some(key) = map.next_key::<RespItemKey>()? {
            match key {
                RespItemKey::Type => {
                    *self.has_typed_or_role_item = true;
                    raw_type = map.next_value::<TypeRoleField<'de>>()?;
                }
                RespItemKey::Role => {
                    *self.has_typed_or_role_item = true;
                    raw_role = map.next_value::<TypeRoleField<'de>>()?;
                }
                RespItemKey::Tools => {
                    has_non_empty_tools = map.next_value::<NonEmptyArrayFlag>()?.0;
                }
                RespItemKey::Content => {
                    content = Some(map.next_value_seed(ContentFieldSeed {
                        max_needed: remaining,
                    })?);
                }
                RespItemKey::Output => {
                    output = Some(map.next_value_seed(ContentFieldSeed {
                        max_needed: remaining,
                    })?);
                }
                RespItemKey::Outputs => {
                    outputs = Some(map.next_value_seed(ContentFieldSeed {
                        max_needed: remaining,
                    })?);
                }
                RespItemKey::Result => result = map.next_value::<OptStr<'de>>()?.0,
                RespItemKey::OutputFormat => {
                    output_format = map.next_value::<OptStr<'de>>()?.0;
                }
                RespItemKey::Part(pk) => {
                    if !part.read_part_key(pk, &mut map, remaining)? {
                        let _: SkipJsonValue = map.next_value()?;
                    }
                }
            }
        }

        if remaining == 0 {
            return Ok(());
        }

        let item_type = if raw_type.is_empty_trimmed() && raw_role.is_non_null() {
            "message".to_string()
        } else {
            raw_type.as_trimmed_str().unwrap_or("").to_ascii_lowercase()
        };

        if matches!(item_type.as_str(), "message" | "agent_message") {
            let role_trimmed = raw_role.as_trimmed_str().unwrap_or("");
            let is_empty_content = content.as_ref().is_none_or(|c| c.is_empty);
            if item_type == "message"
                && (role_trimmed.eq_ignore_ascii_case("system")
                    || role_trimmed.eq_ignore_ascii_case("developer"))
                && has_non_empty_tools
                && is_empty_content
            {
                return Ok(());
            }
            if let Some(c) = content {
                for hit in c.hits {
                    if self.out.len() >= self.max_needed {
                        return Ok(());
                    }
                    self.out.push(hit);
                }
            }
            if self.out.len() < self.max_needed
                && role_trimmed.eq_ignore_ascii_case("assistant")
                && let Some(audio_obj) = part.take_audio_obj()
                && let Some(hit) = audio_obj.resolve_assistant_audio()
            {
                self.out.push(hit);
            }
        } else if CONTENT_PART_TYPES.contains(&item_type.as_str()) {
            let raw_part_type = raw_type.as_raw_str().unwrap_or("").to_ascii_lowercase();
            part.resolve_into_hits_with_type(&raw_part_type, self.out, self.max_needed);
        } else if RESPONSES_TOOL_OUTPUT_TYPES.contains(&item_type.as_str())
            || item_type == "mcp_call"
        {
            if let Some(out_field) = output {
                for hit in out_field.hits {
                    if self.out.len() >= self.max_needed {
                        break;
                    }
                    self.out.push(hit);
                }
            }
        } else if item_type == "code_interpreter_call" {
            if let Some(out_field) = outputs
                && out_field.was_array
            {
                for hit in out_field.hits {
                    if self.out.len() >= self.max_needed {
                        break;
                    }
                    self.out.push(hit);
                }
            }
        } else if item_type == "image_generation_call"
            && let Some(hit) = resolve_cow_generated_image(result, output_format.as_deref())
        {
            self.out.push(hit);
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
pub(super) enum ResponsesInputField<'a> {
    #[default]
    AbsentOrNull,
    String,
    Array {
        is_empty: bool,
        has_typed_or_role_item: bool,
        hits: Vec<StreamMediaHit<'a>>,
    },
    Other,
}

pub(super) struct InputSeed {
    pub(super) max_needed: usize,
}

impl<'de> DeserializeSeed<'de> for InputSeed {
    type Value = ResponsesInputField<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for InputSeed {
    type Value = ResponsesInputField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("responses input field")
    }
    impl_ignore_numbers_bool!(ResponsesInputField::Other);
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(ResponsesInputField::String)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(ResponsesInputField::AbsentOrNull)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut is_empty = true;
        let mut has_typed_or_role_item = false;
        let mut hits = Vec::new();
        while hits.len() < self.max_needed || !has_typed_or_role_item {
            if seq
                .next_element_seed(ResponsesItemSeed {
                    out: &mut hits,
                    max_needed: self.max_needed,
                    has_typed_or_role_item: &mut has_typed_or_role_item,
                })?
                .is_none()
            {
                return Ok(ResponsesInputField::Array {
                    is_empty,
                    has_typed_or_role_item,
                    hits,
                });
            }
            is_empty = false;
        }
        while seq.next_element::<SkipJsonValue>()?.is_some() {
            is_empty = false;
        }
        Ok(ResponsesInputField::Array {
            is_empty,
            has_typed_or_role_item,
            hits,
        })
    }
    impl_ignore_map!(ResponsesInputField::Other);
}
