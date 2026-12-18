//! Zero-DOM streaming serde visitors for Anthropic content blocks, `source` descriptors, and dual `content` fields.
//!
//! Pairs with [`crate::protocols::stream_media_anthropic`] to keep every streaming module strictly below 600 lines.

use std::borrow::Cow;
use std::fmt;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::media::source::{CONTENT_PART_TYPES, classify_inline_media_type, split_data_uri_header};
use crate::media::stream_parts::{PartKey, StreamPartData};
use crate::media::stream_scalars::{
    IsJsonObjectFlag, OptStr, SkipJsonKey, SkipJsonValue, StreamMediaHit, impl_ignore_map,
    impl_ignore_numbers_bool, impl_ignore_seq, impl_ignore_str, impl_ignore_unit,
    impl_key_deserialize, sanitize_cow_media_source,
};
use crate::protocols::anthropic_media::MAX_ANTHROPIC_MEDIA_DEPTH;
use crate::protocols::detect::{
    is_anthropic_exclusive_block_type, is_anthropic_server_tool_result_type,
    is_openai_chat_exclusive_part_type,
};
use crate::types::MediaType;

#[derive(Debug, Default)]
struct AnthropicSourceObj<'a> {
    is_obj: bool,
    source_type: Option<Cow<'a, str>>,
    url: Option<Cow<'a, str>>,
    data: Option<Cow<'a, str>>,
    media_type_snake: Option<Cow<'a, str>>,
    media_type_camel: Option<Cow<'a, str>>,
    content_hits: Vec<StreamMediaHit<'a>>,
}

#[derive(Clone, Copy)]
enum SourceKey {
    Type,
    Url,
    Data,
    MediaTypeSnake,
    MediaTypeCamel,
    Content,
    Other,
}

impl_key_deserialize!(SourceKey, "anthropic source key", |v| match v {
    "type" => SourceKey::Type,
    "url" => SourceKey::Url,
    "data" => SourceKey::Data,
    "media_type" => SourceKey::MediaTypeSnake,
    "mediaType" => SourceKey::MediaTypeCamel,
    "content" => SourceKey::Content,
    _ => SourceKey::Other,
});

struct AnthropicSourceSeed {
    max_needed: usize,
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for AnthropicSourceSeed {
    type Value = AnthropicSourceObj<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for AnthropicSourceSeed {
    type Value = AnthropicSourceObj<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("anthropic media source")
    }
    impl_ignore_numbers_bool!(AnthropicSourceObj::default());
    impl_ignore_str!(AnthropicSourceObj::default());
    impl_ignore_unit!(AnthropicSourceObj::default());
    impl_ignore_seq!(AnthropicSourceObj::default());
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = AnthropicSourceObj {
            is_obj: true,
            ..AnthropicSourceObj::default()
        };
        while let Some(key) = map.next_key::<SourceKey>()? {
            match key {
                SourceKey::Type => out.source_type = map.next_value::<OptStr<'de>>()?.0,
                SourceKey::Url => out.url = map.next_value::<OptStr<'de>>()?.0,
                SourceKey::Data => out.data = map.next_value::<OptStr<'de>>()?.0,
                SourceKey::MediaTypeSnake => {
                    out.media_type_snake = map.next_value::<OptStr<'de>>()?.0;
                }
                SourceKey::MediaTypeCamel => {
                    out.media_type_camel = map.next_value::<OptStr<'de>>()?.0;
                }
                SourceKey::Content => {
                    if self.depth < MAX_ANTHROPIC_MEDIA_DEPTH && self.max_needed > 0 {
                        out.content_hits = map
                            .next_value_seed(DualContentSeed {
                                chat_max: 0,
                                anth_max: self.max_needed,
                                depth: self.depth + 1,
                            })?
                            .anth_hits;
                    } else {
                        let _: SkipJsonValue = map.next_value()?;
                    }
                }
                SourceKey::Other => {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
        }
        Ok(out)
    }
}

fn first_non_empty_mime_opt(opts: [Option<&str>; 3]) -> Option<String> {
    opts.into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
}

#[derive(Clone, Copy)]
enum DualBlockKey {
    Type,
    CacheControl,
    Source,
    Content,
    Part(PartKey),
}

impl_key_deserialize!(DualBlockKey, "content block key", |v| match v {
    "type" => DualBlockKey::Type,
    "cache_control" => DualBlockKey::CacheControl,
    "source" => DualBlockKey::Source,
    "content" => DualBlockKey::Content,
    other => DualBlockKey::Part(PartKey::from_str(other)),
});

struct DualBlockSeed<'b, 'a> {
    chat_out: &'b mut Vec<StreamMediaHit<'a>>,
    chat_max: usize,
    anth_out: &'b mut Vec<StreamMediaHit<'a>>,
    anth_max: usize,
    depth: usize,
    is_array_elem: bool,
    has_anthropic_marker: &'b mut bool,
    has_chat_veto: &'b mut bool,
}

impl<'de> DeserializeSeed<'de> for DualBlockSeed<'_, 'de> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for DualBlockSeed<'_, 'de> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("content block")
    }
    impl_ignore_numbers_bool!(());
    impl_ignore_str!(());
    impl_ignore_unit!(());
    impl_ignore_seq!(());
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let chat_rem = self.chat_max.saturating_sub(self.chat_out.len());
        let anth_rem = self.anth_max.saturating_sub(self.anth_out.len());
        let need_probe = self.depth == 0 && self.is_array_elem && !*self.has_chat_veto;
        if chat_rem == 0 && anth_rem == 0 && !need_probe {
            while map.next_entry::<SkipJsonKey, SkipJsonValue>()?.is_some() {}
            return Ok(());
        }

        let max_frames = chat_rem.max(anth_rem);
        let mut raw_type: Option<Cow<'de, str>> = None;
        let mut cache_control_is_obj = false;
        let mut source = AnthropicSourceObj::default();
        let mut nested_content: Vec<StreamMediaHit<'de>> = Vec::new();
        let mut part = StreamPartData::default();

        while let Some(key) = map.next_key::<DualBlockKey>()? {
            match key {
                DualBlockKey::Type => raw_type = map.next_value::<OptStr<'de>>()?.0,
                DualBlockKey::CacheControl => {
                    cache_control_is_obj = map.next_value::<IsJsonObjectFlag>()?.0;
                }
                DualBlockKey::Source => {
                    source = map.next_value_seed(AnthropicSourceSeed {
                        max_needed: anth_rem,
                        depth: self.depth,
                    })?;
                }
                DualBlockKey::Content => {
                    if self.depth < MAX_ANTHROPIC_MEDIA_DEPTH && anth_rem > 0 {
                        nested_content = map
                            .next_value_seed(DualContentSeed {
                                chat_max: 0,
                                anth_max: anth_rem,
                                depth: self.depth + 1,
                            })?
                            .anth_hits;
                    } else {
                        let _: SkipJsonValue = map.next_value()?;
                    }
                }
                DualBlockKey::Part(pk) => {
                    if max_frames == 0 || !part.read_part_key(pk, &mut map, max_frames)? {
                        let _: SkipJsonValue = map.next_value()?;
                    }
                }
            }
        }

        let raw_lower = raw_type.as_deref().unwrap_or("").to_ascii_lowercase();
        let trimmed_lower = raw_type
            .as_deref()
            .map_or("", str::trim)
            .to_ascii_lowercase();
        if self.depth == 0 && self.is_array_elem {
            if is_openai_chat_exclusive_part_type(&trimmed_lower) {
                *self.has_chat_veto = true;
            }
            if cache_control_is_obj
                || is_anthropic_exclusive_block_type(&trimmed_lower)
                || (trimmed_lower == "image" && source.is_obj)
            {
                *self.has_anthropic_marker = true;
            }
        }

        let outer_mime = part.own_mime();
        let is_nested_container = matches!(
            trimmed_lower.as_str(),
            "tool_result" | "mcp_tool_result" | "web_fetch_result" | "search_result"
        ) || (self.depth == 0
            && is_anthropic_server_tool_result_type(&trimmed_lower));
        let mut part_hits = Vec::new();
        let need_part = chat_rem > 0
            || (anth_rem > 0
                && ((trimmed_lower == "image" && !source.is_obj)
                    || (trimmed_lower != "image"
                        && trimmed_lower != "document"
                        && !is_nested_container
                        && CONTENT_PART_TYPES.contains(&trimmed_lower.as_str()))));
        if need_part {
            part.resolve_into_hits_with_type(&raw_lower, &mut part_hits, max_frames);
        }

        if chat_rem > 0 && !part_hits.is_empty() {
            let take = chat_rem.min(part_hits.len());
            if anth_rem == 0 {
                self.chat_out.extend(part_hits.drain(..take));
            } else {
                self.chat_out.extend(part_hits[..take].iter().cloned());
            }
        }

        if anth_rem == 0 {
            return Ok(());
        }

        if trimmed_lower == "image" {
            if source.is_obj {
                let stype = source.source_type.as_deref().map_or("", str::trim);
                if stype.eq_ignore_ascii_case("url") || (stype.is_empty() && source.url.is_some()) {
                    if let Some(u) = source.url
                        && let Some(hit) = sanitize_cow_media_source(u, MediaType::Image, None)
                    {
                        self.anth_out.push(hit);
                    }
                } else if !stype.eq_ignore_ascii_case("file")
                    && let Some(data) = source.data
                {
                    let mime = first_non_empty_mime_opt([
                        source.media_type_snake.as_deref(),
                        source.media_type_camel.as_deref(),
                        outer_mime.as_deref(),
                    ]);
                    if let Some(hit) =
                        sanitize_cow_media_source(data, MediaType::Image, mime.as_deref())
                    {
                        self.anth_out.push(hit);
                    }
                }
            } else {
                for hit in part_hits.into_iter().take(anth_rem) {
                    self.anth_out.push(hit);
                }
            }
        } else if trimmed_lower == "document" && source.is_obj {
            let stype = source.source_type.as_deref().map_or("", str::trim);
            if stype.eq_ignore_ascii_case("content") {
                for hit in source.content_hits.into_iter().take(anth_rem) {
                    self.anth_out.push(hit);
                }
            } else if (stype.eq_ignore_ascii_case("base64")
                || (stype.is_empty() && source.data.is_some()))
                && let Some(data) = source.data
                && !data.trim().is_empty()
            {
                let mime = split_data_uri_header(data.trim())
                    .map(|(m, _)| m)
                    .or_else(|| {
                        first_non_empty_mime_opt([
                            source.media_type_snake.as_deref(),
                            source.media_type_camel.as_deref(),
                            outer_mime.as_deref(),
                        ])
                    });
                if let Some(m) = mime
                    && let Some(mt) = classify_inline_media_type(&m)
                    && let Some(hit) = sanitize_cow_media_source(data, mt, Some(&m))
                {
                    self.anth_out.push(hit);
                }
            }
        } else if is_nested_container {
            for hit in nested_content.into_iter().take(anth_rem) {
                self.anth_out.push(hit);
            }
        } else if CONTENT_PART_TYPES.contains(&trimmed_lower.as_str()) {
            for hit in part_hits.into_iter().take(anth_rem) {
                self.anth_out.push(hit);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
pub(super) struct DualContentField<'a> {
    pub(super) is_empty: bool,
    pub(super) chat_hits: Vec<StreamMediaHit<'a>>,
    pub(super) anth_hits: Vec<StreamMediaHit<'a>>,
    pub(super) has_anthropic_marker: bool,
    pub(super) has_chat_veto: bool,
}

pub(super) struct DualContentSeed {
    pub(super) chat_max: usize,
    pub(super) anth_max: usize,
    pub(super) depth: usize,
}

impl<'de> DeserializeSeed<'de> for DualContentSeed {
    type Value = DualContentField<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for DualContentSeed {
    type Value = DualContentField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("message content field")
    }
    impl_ignore_numbers_bool!(DualContentField::default());
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(DualContentField {
            is_empty: v.trim().is_empty(),
            ..DualContentField::default()
        })
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(DualContentField {
            is_empty: true,
            ..DualContentField::default()
        })
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut out = DualContentField {
            is_empty: true,
            ..DualContentField::default()
        };
        while out.chat_hits.len() < self.chat_max
            || out.anth_hits.len() < self.anth_max
            || (self.depth == 0 && !out.has_chat_veto)
        {
            if seq
                .next_element_seed(DualBlockSeed {
                    chat_out: &mut out.chat_hits,
                    chat_max: self.chat_max,
                    anth_out: &mut out.anth_hits,
                    anth_max: self.anth_max,
                    depth: self.depth,
                    is_array_elem: true,
                    has_anthropic_marker: &mut out.has_anthropic_marker,
                    has_chat_veto: &mut out.has_chat_veto,
                })?
                .is_none()
            {
                return Ok(out);
            }
            out.is_empty = false;
        }
        while seq.next_element::<SkipJsonValue>()?.is_some() {
            out.is_empty = false;
        }
        Ok(out)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        let mut out = DualContentField::default();
        DualBlockSeed {
            chat_out: &mut out.chat_hits,
            chat_max: self.chat_max,
            anth_out: &mut out.anth_hits,
            anth_max: self.anth_max,
            depth: self.depth,
            is_array_elem: false,
            has_anthropic_marker: &mut out.has_anthropic_marker,
            has_chat_veto: &mut out.has_chat_veto,
        }
        .visit_map(map)?;
        Ok(out)
    }
}

/// Streamed top-level Anthropic `system` field.
#[derive(Debug, Default)]
pub(super) enum AnthropicSystemField<'a> {
    #[default]
    AbsentOrOther,
    String,
    Array {
        hits: Vec<StreamMediaHit<'a>>,
    },
}

impl AnthropicSystemField<'_> {
    pub(super) const fn is_string_or_array(&self) -> bool {
        matches!(self, Self::String | Self::Array { .. })
    }
}

pub(super) struct AnthropicSystemSeed {
    pub(super) max_needed: usize,
}

impl<'de> DeserializeSeed<'de> for AnthropicSystemSeed {
    type Value = AnthropicSystemField<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for AnthropicSystemSeed {
    type Value = AnthropicSystemField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("anthropic system field")
    }
    impl_ignore_numbers_bool!(AnthropicSystemField::AbsentOrOther);
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(AnthropicSystemField::String)
    }
    impl_ignore_unit!(AnthropicSystemField::AbsentOrOther);
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut hits = Vec::new();
        let mut unused_chat = Vec::new();
        let mut unused_flag = false;
        let mut unused_veto = false;
        while hits.len() < self.max_needed {
            if seq
                .next_element_seed(DualBlockSeed {
                    chat_out: &mut unused_chat,
                    chat_max: 0,
                    anth_out: &mut hits,
                    anth_max: self.max_needed,
                    depth: 0,
                    is_array_elem: false,
                    has_anthropic_marker: &mut unused_flag,
                    has_chat_veto: &mut unused_veto,
                })?
                .is_none()
            {
                return Ok(AnthropicSystemField::Array { hits });
            }
        }
        while seq.next_element::<SkipJsonValue>()?.is_some() {}
        Ok(AnthropicSystemField::Array { hits })
    }
    impl_ignore_map!(AnthropicSystemField::AbsentOrOther);
}
