//! Zero-DOM streaming serde visitors for Google Gemini `generateContent` `systemInstruction` and `contents`.
//!
//! Locates inline binary media slots in `inlineData` / `inline_data` and nested `functionResponse.parts`
//! without constructing a `serde_json::Value` DOM while preserving exact `camelCase.or(snake_case)`
//! and last-write-wins semantics on duplicate JSON keys.

use std::borrow::Cow;
use std::fmt;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::media::source::{classify_inline_media_type, split_data_uri_header};
use crate::media::stream_scalars::{
    IsJsonObjectFlag, OptStr, SkipJsonKey, SkipJsonValue, StreamMediaHit, impl_ignore_map,
    impl_ignore_numbers_bool, impl_ignore_seq, impl_ignore_str, impl_ignore_unit,
    impl_key_deserialize, sanitize_cow_media_source,
};
use crate::protocols::gemini_media::MAX_GEMINI_MEDIA_DEPTH;

/// Streamed top-level `systemInstruction` / `system_instruction` value.
#[derive(Debug, Default)]
pub(super) enum GeminiSystemField<'a> {
    #[default]
    Other,
    Str {
        non_empty: bool,
    },
    ObjOrArr {
        non_empty: bool,
        hits: Vec<StreamMediaHit<'a>>,
    },
}

impl<'a> GeminiSystemField<'a> {
    pub(super) const fn is_marker(&self) -> bool {
        !matches!(self, Self::Other)
    }

    pub(super) const fn is_non_empty(&self) -> bool {
        match self {
            Self::Other => false,
            Self::Str { non_empty } | Self::ObjOrArr { non_empty, .. } => *non_empty,
        }
    }

    pub(super) fn into_hits(self) -> Vec<StreamMediaHit<'a>> {
        match self {
            Self::ObjOrArr { hits, .. } => hits,
            Self::Other | Self::Str { .. } => Vec::new(),
        }
    }
}

/// Streamed top-level Gemini `contents` field.
#[derive(Debug, Default)]
pub(super) enum GeminiContentsField<'a> {
    #[default]
    AbsentOrNull,
    Other,
    Array {
        has_gemini_marker: bool,
        hits: Vec<StreamMediaHit<'a>>,
    },
}

struct IsBoolFlag(bool);

impl<'de> de::Deserialize<'de> for IsBoolFlag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = IsBoolFlag;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(IsBoolFlag(true))
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(IsBoolFlag(false))
            }
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(IsBoolFlag(false))
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(IsBoolFlag(false))
            }
            impl_ignore_str!(IsBoolFlag(false));
            impl_ignore_unit!(IsBoolFlag(false));
            impl_ignore_seq!(IsBoolFlag(false));
            impl_ignore_map!(IsBoolFlag(false));
        }
        deserializer.deserialize_any(V)
    }
}

#[derive(Clone, Copy)]
enum InlineDataKey {
    Data,
    MimeCamel,
    MimeSnake,
    MediaType,
    Other,
}

impl_key_deserialize!(InlineDataKey, "gemini inlineData key", |v| match v {
    "data" => InlineDataKey::Data,
    "mimeType" => InlineDataKey::MimeCamel,
    "mime_type" => InlineDataKey::MimeSnake,
    "media_type" => InlineDataKey::MediaType,
    _ => InlineDataKey::Other,
});

struct GeminiInlineDataObj<'a> {
    data: Option<Cow<'a, str>>,
    mime_camel: Option<Cow<'a, str>>,
    mime_snake: Option<Cow<'a, str>>,
    media_type: Option<Cow<'a, str>>,
}

impl<'a> GeminiInlineDataObj<'a> {
    fn into_hit(self) -> Option<StreamMediaHit<'a>> {
        let data = self.data?;
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mime = split_data_uri_header(trimmed).map(|(m, _)| m).or_else(|| {
            [
                self.mime_camel.as_deref(),
                self.mime_snake.as_deref(),
                self.media_type.as_deref(),
            ]
            .into_iter()
            .flatten()
            .map(str::trim)
            .find(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
        })?;
        let media_type = classify_inline_media_type(&mime)?;
        sanitize_cow_media_source(data, media_type, Some(&mime))
    }
}

struct OptInlineDataSeed {
    capture: bool,
}

impl<'de> DeserializeSeed<'de> for OptInlineDataSeed {
    type Value = Option<GeminiInlineDataObj<'de>>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptInlineDataSeed {
    type Value = Option<GeminiInlineDataObj<'de>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gemini inlineData object")
    }
    impl_ignore_numbers_bool!(None);
    impl_ignore_str!(None);
    impl_ignore_unit!(None);
    impl_ignore_seq!(None);
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = GeminiInlineDataObj {
            data: None,
            mime_camel: None,
            mime_snake: None,
            media_type: None,
        };
        if !self.capture {
            while map.next_entry::<SkipJsonKey, SkipJsonValue>()?.is_some() {}
            return Ok(Some(out));
        }
        while let Some(key) = map.next_key::<InlineDataKey>()? {
            match key {
                InlineDataKey::Data => out.data = map.next_value::<OptStr<'de>>()?.0,
                InlineDataKey::MimeCamel => out.mime_camel = map.next_value::<OptStr<'de>>()?.0,
                InlineDataKey::MimeSnake => out.mime_snake = map.next_value::<OptStr<'de>>()?.0,
                InlineDataKey::MediaType => out.media_type = map.next_value::<OptStr<'de>>()?.0,
                InlineDataKey::Other => {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
        }
        Ok(Some(out))
    }
}

#[derive(Clone, Copy)]
enum FrKey {
    Parts,
    Other,
}

impl_key_deserialize!(FrKey, "gemini functionResponse key", |v| match v {
    "parts" => FrKey::Parts,
    _ => FrKey::Other,
});

struct OptFuncRespSeed {
    max_needed: usize,
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for OptFuncRespSeed {
    type Value = Option<Vec<StreamMediaHit<'de>>>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptFuncRespSeed {
    type Value = Option<Vec<StreamMediaHit<'de>>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gemini functionResponse object")
    }
    impl_ignore_numbers_bool!(None);
    impl_ignore_str!(None);
    impl_ignore_unit!(None);
    impl_ignore_seq!(None);
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut hits: Vec<StreamMediaHit<'de>> = Vec::new();
        while let Some(key) = map.next_key::<FrKey>()? {
            match key {
                FrKey::Parts => {
                    if self.depth < MAX_GEMINI_MEDIA_DEPTH && self.max_needed > 0 {
                        hits = map
                            .next_value_seed(OptPartsArraySeed {
                                max_needed: self.max_needed,
                                depth: self.depth + 1,
                            })?
                            .unwrap_or_default();
                    } else {
                        let _: SkipJsonValue = map.next_value()?;
                    }
                }
                FrKey::Other => {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
        }
        Ok(Some(hits))
    }
}

#[derive(Clone, Copy)]
enum GeminiObjKey {
    Parts,
    Text,
    InlineCamel,
    InlineSnake,
    FuncRespCamel,
    FuncRespSnake,
    OtherObjMarker(usize),
    ThoughtSigCamel,
    ThoughtSigSnake,
    Thought,
    Other,
}

impl_key_deserialize!(GeminiObjKey, "gemini content or part key", |v| match v {
    "parts" => GeminiObjKey::Parts,
    "text" => GeminiObjKey::Text,
    "inlineData" => GeminiObjKey::InlineCamel,
    "inline_data" => GeminiObjKey::InlineSnake,
    "functionResponse" => GeminiObjKey::FuncRespCamel,
    "function_response" => GeminiObjKey::FuncRespSnake,
    "fileData" => GeminiObjKey::OtherObjMarker(0),
    "file_data" => GeminiObjKey::OtherObjMarker(1),
    "functionCall" => GeminiObjKey::OtherObjMarker(2),
    "function_call" => GeminiObjKey::OtherObjMarker(3),
    "executableCode" => GeminiObjKey::OtherObjMarker(4),
    "executable_code" => GeminiObjKey::OtherObjMarker(5),
    "codeExecutionResult" => GeminiObjKey::OtherObjMarker(6),
    "code_execution_result" => GeminiObjKey::OtherObjMarker(7),
    "thoughtSignature" => GeminiObjKey::ThoughtSigCamel,
    "thought_signature" => GeminiObjKey::ThoughtSigSnake,
    "thought" => GeminiObjKey::Thought,
    _ => GeminiObjKey::Other,
});

struct OptPartsArraySeed {
    max_needed: usize,
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for OptPartsArraySeed {
    type Value = Option<Vec<StreamMediaHit<'de>>>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptPartsArraySeed {
    type Value = Option<Vec<StreamMediaHit<'de>>>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gemini parts array")
    }
    impl_ignore_numbers_bool!(None);
    impl_ignore_str!(None);
    impl_ignore_unit!(None);
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut hits = Vec::new();
        while hits.len() < self.max_needed {
            let Some(mut elem) = seq.next_element_seed(GeminiPartOrContentSeed {
                max_needed: self.max_needed - hits.len(),
                depth: self.depth,
                allow_parts_array: false,
            })?
            else {
                return Ok(Some(hits));
            };
            hits.append(&mut elem.hits);
        }
        while seq.next_element::<SkipJsonValue>()?.is_some() {}
        Ok(Some(hits))
    }
    impl_ignore_map!(None);
}

#[derive(Default)]
struct ParsedGeminiObj<'a> {
    non_empty_obj: bool,
    has_gemini_marker: bool,
    hits: Vec<StreamMediaHit<'a>>,
}

struct GeminiPartOrContentSeed {
    max_needed: usize,
    depth: usize,
    allow_parts_array: bool,
}

impl<'de> DeserializeSeed<'de> for GeminiPartOrContentSeed {
    type Value = ParsedGeminiObj<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for GeminiPartOrContentSeed {
    type Value = ParsedGeminiObj<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gemini content or part object")
    }
    impl_ignore_numbers_bool!(ParsedGeminiObj::default());
    impl_ignore_str!(ParsedGeminiObj::default());
    impl_ignore_unit!(ParsedGeminiObj::default());
    impl_ignore_seq!(ParsedGeminiObj::default());
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut non_empty_obj = false;
        let mut parts_arr: Option<Vec<StreamMediaHit<'de>>> = None;
        let mut inline_camel: Option<Option<GeminiInlineDataObj<'de>>> = None;
        let mut inline_snake: Option<Option<GeminiInlineDataObj<'de>>> = None;
        let mut fr_camel: Option<Option<Vec<StreamMediaHit<'de>>>> = None;
        let mut fr_snake: Option<Option<Vec<StreamMediaHit<'de>>>> = None;
        let mut text_is_str = false;
        let mut thought_sig_camel_str = false;
        let mut thought_sig_snake_str = false;
        let mut thought_is_bool = false;
        let mut other_obj_flags = [false; 8];

        while let Some(key) = map.next_key::<GeminiObjKey>()? {
            non_empty_obj = true;
            match key {
                GeminiObjKey::Parts => {
                    if self.allow_parts_array {
                        parts_arr = map.next_value_seed(OptPartsArraySeed {
                            max_needed: self.max_needed,
                            depth: self.depth,
                        })?;
                    } else {
                        let _: SkipJsonValue = map.next_value()?;
                    }
                }
                GeminiObjKey::Text => {
                    text_is_str = map.next_value::<OptStr<'de>>()?.0.is_some();
                }
                GeminiObjKey::InlineCamel => {
                    inline_camel = Some(map.next_value_seed(OptInlineDataSeed {
                        capture: self.max_needed > 0,
                    })?);
                }
                GeminiObjKey::InlineSnake => {
                    inline_snake = Some(map.next_value_seed(OptInlineDataSeed {
                        capture: self.max_needed > 0,
                    })?);
                }
                GeminiObjKey::FuncRespCamel => {
                    fr_camel = Some(map.next_value_seed(OptFuncRespSeed {
                        max_needed: self.max_needed,
                        depth: self.depth,
                    })?);
                }
                GeminiObjKey::FuncRespSnake => {
                    fr_snake = Some(map.next_value_seed(OptFuncRespSeed {
                        max_needed: self.max_needed,
                        depth: self.depth,
                    })?);
                }
                GeminiObjKey::OtherObjMarker(idx) => {
                    other_obj_flags[idx] = map.next_value::<IsJsonObjectFlag>()?.0;
                }
                GeminiObjKey::ThoughtSigCamel => {
                    thought_sig_camel_str = map.next_value::<OptStr<'de>>()?.0.is_some();
                }
                GeminiObjKey::ThoughtSigSnake => {
                    thought_sig_snake_str = map.next_value::<OptStr<'de>>()?.0.is_some();
                }
                GeminiObjKey::Thought => {
                    thought_is_bool = map.next_value::<IsBoolFlag>()?.0;
                }
                GeminiObjKey::Other => {
                    let _: SkipJsonValue = map.next_value()?;
                }
            }
        }

        let has_inline_obj = inline_camel.as_ref().is_some_and(Option::is_some)
            || inline_snake.as_ref().is_some_and(Option::is_some);
        let has_fr_obj = fr_camel.as_ref().is_some_and(Option::is_some)
            || fr_snake.as_ref().is_some_and(Option::is_some);
        let has_gemini_marker = parts_arr.is_some()
            || text_is_str
            || has_inline_obj
            || has_fr_obj
            || thought_sig_camel_str
            || thought_sig_snake_str
            || thought_is_bool
            || other_obj_flags.into_iter().any(|b| b);

        let hits = if let Some(p_hits) = parts_arr {
            p_hits
        } else if self.max_needed == 0 {
            Vec::new()
        } else if let Some(fr_hits) = fr_camel.or(fr_snake).flatten() {
            fr_hits.into_iter().take(self.max_needed).collect()
        } else if let Some(hit) = inline_camel
            .or(inline_snake)
            .flatten()
            .and_then(GeminiInlineDataObj::into_hit)
        {
            vec![hit]
        } else {
            Vec::new()
        };

        Ok(ParsedGeminiObj {
            non_empty_obj,
            has_gemini_marker,
            hits,
        })
    }
}

pub(super) struct GeminiSystemSeed {
    pub(super) max_needed: usize,
}

impl<'de> DeserializeSeed<'de> for GeminiSystemSeed {
    type Value = GeminiSystemField<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for GeminiSystemSeed {
    type Value = GeminiSystemField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gemini systemInstruction field")
    }
    impl_ignore_numbers_bool!(GeminiSystemField::Other);
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(GeminiSystemField::Str {
            non_empty: !v.trim().is_empty(),
        })
    }
    impl_ignore_unit!(GeminiSystemField::Other);
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut non_empty = false;
        let mut hits = Vec::new();
        while hits.len() < self.max_needed {
            let Some(mut elem) = seq.next_element_seed(GeminiPartOrContentSeed {
                max_needed: self.max_needed - hits.len(),
                depth: 0,
                allow_parts_array: true,
            })?
            else {
                return Ok(GeminiSystemField::ObjOrArr { non_empty, hits });
            };
            non_empty = true;
            hits.append(&mut elem.hits);
        }
        while seq.next_element::<SkipJsonValue>()?.is_some() {
            non_empty = true;
        }
        Ok(GeminiSystemField::ObjOrArr { non_empty, hits })
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        let parsed = GeminiPartOrContentSeed {
            max_needed: self.max_needed,
            depth: 0,
            allow_parts_array: true,
        }
        .visit_map(map)?;
        Ok(GeminiSystemField::ObjOrArr {
            non_empty: parsed.non_empty_obj,
            hits: parsed.hits,
        })
    }
}

pub(super) struct GeminiContentsSeed {
    pub(super) max_needed: usize,
    pub(super) need_marker: bool,
}

impl<'de> DeserializeSeed<'de> for GeminiContentsSeed {
    type Value = GeminiContentsField<'de>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for GeminiContentsSeed {
    type Value = GeminiContentsField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gemini contents array")
    }
    impl_ignore_numbers_bool!(GeminiContentsField::Other);
    impl_ignore_str!(GeminiContentsField::Other);
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(GeminiContentsField::AbsentOrNull)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut has_gemini_marker = false;
        let mut hits = Vec::new();
        while hits.len() < self.max_needed || (self.need_marker && !has_gemini_marker) {
            let rem = self.max_needed.saturating_sub(hits.len());
            let Some(mut elem) = seq.next_element_seed(GeminiPartOrContentSeed {
                max_needed: rem,
                depth: 0,
                allow_parts_array: true,
            })?
            else {
                return Ok(GeminiContentsField::Array {
                    has_gemini_marker,
                    hits,
                });
            };
            has_gemini_marker |= elem.has_gemini_marker;
            hits.append(&mut elem.hits);
        }
        while seq.next_element::<SkipJsonValue>()?.is_some() {}
        Ok(GeminiContentsField::Array {
            has_gemini_marker,
            hits,
        })
    }
    impl_ignore_map!(GeminiContentsField::Other);
}
