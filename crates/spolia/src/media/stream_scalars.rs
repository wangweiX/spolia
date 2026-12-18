//! Zero-DOM streaming serde scalar visitors, Cow media validators, and visitor helper macros.
//!
//! Borrows unescaped Base64 and Data-URI slices as `Cow<'de, str>` while skipping non-matching
//! JSON shapes via `IgnoredAny` without constructing any `serde_json::Value` DOM nodes.

use std::borrow::Cow;
use std::fmt;

use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::media::part_resolvers::sniff_raw_image_base64_mime_str;
use crate::media::part_resolvers_av::map_audio_format_to_mime;
use crate::media::source::{
    ALLOWED_AUDIO_MIMES, has_data_uri_prefix, has_http_prefix, is_allowed_media_mime,
    sanitize_media_source_with_options, split_data_uri_header, validate_and_measure_base64,
};
use crate::types::MediaType;
use crate::types::media_scope::MediaElideScope;

/// Zero-copy validated inline media hit returned by the streaming JSON slot locator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StreamMediaHit<'a> {
    pub media_type: MediaType,
    pub mime_type: String,
    pub b64_carrier: Cow<'a, str>,
    pub b64_offset: usize,
}

/// Validates a `Cow<'a, str>` URL/Data-URI/raw-Base64 source without allocating `preview_url`.
pub(crate) fn sanitize_cow_media_source<'a>(
    raw_url: Cow<'a, str>,
    media_type: MediaType,
    fallback_mime: Option<&str>,
) -> Option<StreamMediaHit<'a>> {
    match raw_url {
        Cow::Borrowed(s) => {
            let validated = sanitize_media_source_with_options(
                s,
                media_type,
                fallback_mime,
                false,
                MediaElideScope::NONE,
            );
            if !validated.is_inline_binary() {
                return None;
            }
            Some(StreamMediaHit {
                media_type,
                mime_type: validated.mime_type?,
                b64_carrier: validated.b64_carrier?,
                b64_offset: validated.b64_offset,
            })
        }
        Cow::Owned(mut owned) => {
            if owned.trim().len() != owned.len() {
                owned = owned.trim().to_string();
            }
            let (mime_type, b64_offset) = {
                let validated = sanitize_media_source_with_options(
                    &owned,
                    media_type,
                    fallback_mime,
                    false,
                    MediaElideScope::NONE,
                );
                if !validated.is_inline_binary() {
                    return None;
                }
                (validated.mime_type?, validated.b64_offset)
            };
            Some(StreamMediaHit {
                media_type,
                mime_type,
                b64_carrier: Cow::Owned(owned),
                b64_offset,
            })
        }
    }
}

/// Validates a raw Base64 audio `Cow<'a, str>` paired with an optional `format` string.
pub(crate) fn resolve_cow_raw_base64_audio<'a>(
    raw_data: Cow<'a, str>,
    fmt_str: Option<&str>,
) -> Option<StreamMediaHit<'a>> {
    let fmt = fmt_str
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let mime_str = if fmt.starts_with("audio/") {
        ALLOWED_AUDIO_MIMES
            .contains(&fmt.as_str())
            .then_some(fmt.as_str())
    } else {
        map_audio_format_to_mime(&fmt)
    }?;

    match raw_data {
        Cow::Borrowed(s) => {
            let stripped = s.trim();
            if stripped.is_empty() {
                return None;
            }
            validate_and_measure_base64(stripped, 0)?;
            Some(StreamMediaHit {
                media_type: MediaType::Audio,
                mime_type: mime_str.to_string(),
                b64_carrier: Cow::Borrowed(stripped),
                b64_offset: 0,
            })
        }
        Cow::Owned(mut owned) => {
            if owned.trim().len() != owned.len() {
                owned = owned.trim().to_string();
            }
            if owned.is_empty() {
                return None;
            }
            validate_and_measure_base64(&owned, 0)?;
            Some(StreamMediaHit {
                media_type: MediaType::Audio,
                mime_type: mime_str.to_string(),
                b64_carrier: Cow::Owned(owned),
                b64_offset: 0,
            })
        }
    }
}

/// Resolves an `image_generation_call.result` field without constructing a `Value` DOM.
pub(crate) fn resolve_cow_generated_image<'a>(
    raw_result: Option<Cow<'a, str>>,
    output_format: Option<&str>,
) -> Option<StreamMediaHit<'a>> {
    let raw = raw_result?;
    if raw.trim().is_empty() {
        return None;
    }
    let head = raw.trim_start();
    if has_http_prefix(head) || has_data_uri_prefix(head) {
        return sanitize_cow_media_source(raw, MediaType::Image, None);
    }
    let fallback_mime = sniff_raw_image_base64_mime_str(&raw, output_format);
    sanitize_cow_media_source(raw, MediaType::Image, fallback_mime.as_deref())
}

/// Resolves a single Qwen-VL video frame entry in a single Base64 validation pass.
pub(crate) fn resolve_cow_video_frame(raw_frame: Cow<'_, str>) -> Option<StreamMediaHit<'_>> {
    let (mime, _) = split_data_uri_header(raw_frame.trim())?;
    if is_allowed_media_mime(&mime, MediaType::Image) {
        sanitize_cow_media_source(raw_frame, MediaType::Image, None)
    } else if is_allowed_media_mime(&mime, MediaType::Video) {
        sanitize_cow_media_source(raw_frame, MediaType::Video, None)
    } else {
        None
    }
}

macro_rules! impl_ignore_numbers_bool {
    ($ret:expr) => {
        fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok($ret)
        }
        fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok($ret)
        }
        fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok($ret)
        }
        fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok($ret)
        }
    };
}
pub(crate) use impl_ignore_numbers_bool;

macro_rules! impl_ignore_str {
    ($ret:expr) => {
        fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok($ret)
        }
    };
}
pub(crate) use impl_ignore_str;

macro_rules! impl_ignore_unit {
    ($ret:expr) => {
        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok($ret)
        }
    };
}
pub(crate) use impl_ignore_unit;

macro_rules! impl_ignore_seq {
    ($ret:expr) => {
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            while seq
                .next_element::<crate::media::stream_scalars::SkipJsonValue>()?
                .is_some()
            {}
            Ok($ret)
        }
    };
}
pub(crate) use impl_ignore_seq;

macro_rules! impl_ignore_map {
    ($ret:expr) => {
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            while map
                .next_entry::<crate::media::stream_scalars::SkipJsonKey, crate::media::stream_scalars::SkipJsonValue>()?
                .is_some()
            {}
            Ok($ret)
        }
    };
}
pub(crate) use impl_ignore_map;

/// Zero-allocation JSON object key skipper that validates UTF-8 and escape sequences on byte slices.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct SkipJsonKey;

/// Zero-DOM JSON value skipper that preserves `serde_json`'s exact recursion depth limit.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct SkipJsonValue;

impl<'de> de::Deserialize<'de> for SkipJsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = SkipJsonValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }
            impl_ignore_numbers_bool!(SkipJsonValue);
            impl_ignore_str!(SkipJsonValue);
            impl_ignore_unit!(SkipJsonValue);
            impl_ignore_seq!(SkipJsonValue);
            impl_ignore_map!(SkipJsonValue);
        }
        deserializer.deserialize_any(V)
    }
}

macro_rules! impl_key_deserialize {
    ($ty:ty, $expecting:literal, |$v:ident| $body:expr) => {
        impl<'de> serde::de::Deserialize<'de> for $ty {
            fn deserialize<D: serde::de::Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Self, D::Error> {
                struct K;
                impl serde::de::Visitor<'_> for K {
                    type Value = $ty;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str($expecting)
                    }
                    fn visit_str<E: serde::de::Error>(self, $v: &str) -> Result<Self::Value, E> {
                        Ok($body)
                    }
                }
                deserializer.deserialize_str(K)
            }
        }
    };
}
pub(crate) use impl_key_deserialize;

impl_key_deserialize!(SkipJsonKey, "JSON object key", |_k| SkipJsonKey);

/// Deserializes any JSON value, retaining a zero-copy `Cow<'de, str>` only for JSON strings.
#[derive(Debug, Default)]
pub(crate) struct OptStr<'a>(pub Option<Cow<'a, str>>);

impl<'de> de::Deserialize<'de> for OptStr<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = OptStr<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }
            impl_ignore_numbers_bool!(OptStr(None));
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Owned(v.to_owned()))))
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Borrowed(v))))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Owned(v))))
            }
            impl_ignore_unit!(OptStr(None));
            impl_ignore_seq!(OptStr(None));
            impl_ignore_map!(OptStr(None));
        }
        deserializer.deserialize_any(V)
    }
}

/// Captures null vs string vs non-null non-string JSON values (`format` field semantics).
#[derive(Debug, Default)]
pub(crate) enum ScalarStrField<'a> {
    #[default]
    Null,
    Str(Cow<'a, str>),
    OtherNonNull,
}

impl ScalarStrField<'_> {
    pub const fn is_non_null(&self) -> bool {
        !matches!(self, Self::Null)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_ref()),
            Self::Null | Self::OtherNonNull => None,
        }
    }
}

impl<'de> de::Deserialize<'de> for ScalarStrField<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ScalarStrField<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }
            impl_ignore_numbers_bool!(ScalarStrField::OtherNonNull);
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ScalarStrField::Str(Cow::Owned(v.to_owned())))
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(ScalarStrField::Str(Cow::Borrowed(v)))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ScalarStrField::Str(Cow::Owned(v)))
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(ScalarStrField::Null)
            }
            impl_ignore_seq!(ScalarStrField::OtherNonNull);
            impl_ignore_map!(ScalarStrField::OtherNonNull);
        }
        deserializer.deserialize_any(V)
    }
}

/// Captures exact `value_to_trimmed_string` and `!v.is_null()` semantics for `type` and `role`.
#[derive(Debug, Default)]
pub(crate) enum TypeRoleField<'a> {
    #[default]
    Null,
    EmptyOrFalsy,
    Str(Cow<'a, str>),
    NonEmptyNonStr,
}

impl TypeRoleField<'_> {
    pub const fn is_non_null(&self) -> bool {
        !matches!(self, Self::Null)
    }

    pub fn is_empty_trimmed(&self) -> bool {
        match self {
            Self::Null | Self::EmptyOrFalsy => true,
            Self::Str(s) => s.trim().is_empty(),
            Self::NonEmptyNonStr => false,
        }
    }

    pub fn as_trimmed_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.trim()),
            _ => None,
        }
    }

    pub fn as_raw_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_ref()),
            _ => None,
        }
    }
}

impl<'de> de::Deserialize<'de> for TypeRoleField<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = TypeRoleField<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(if v {
                    TypeRoleField::NonEmptyNonStr
                } else {
                    TypeRoleField::EmptyOrFalsy
                })
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(if v == 0 {
                    TypeRoleField::EmptyOrFalsy
                } else {
                    TypeRoleField::NonEmptyNonStr
                })
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(if v == 0 {
                    TypeRoleField::EmptyOrFalsy
                } else {
                    TypeRoleField::NonEmptyNonStr
                })
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(if v == 0.0 {
                    TypeRoleField::EmptyOrFalsy
                } else {
                    TypeRoleField::NonEmptyNonStr
                })
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(TypeRoleField::Str(Cow::Owned(v.to_owned())))
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(TypeRoleField::Str(Cow::Borrowed(v)))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(TypeRoleField::Str(Cow::Owned(v)))
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(TypeRoleField::Null)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut non_empty = false;
                while seq.next_element::<SkipJsonValue>()?.is_some() {
                    non_empty = true;
                }
                Ok(if non_empty {
                    TypeRoleField::NonEmptyNonStr
                } else {
                    TypeRoleField::EmptyOrFalsy
                })
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut non_empty = false;
                while map.next_entry::<SkipJsonKey, SkipJsonValue>()?.is_some() {
                    non_empty = true;
                }
                Ok(if non_empty {
                    TypeRoleField::NonEmptyNonStr
                } else {
                    TypeRoleField::EmptyOrFalsy
                })
            }
        }
        deserializer.deserialize_any(V)
    }
}

/// Checks whether a JSON value is a non-empty array while skipping all elements via `IgnoredAny`.
#[derive(Debug, Default)]
pub(crate) struct NonEmptyArrayFlag(pub bool);

impl<'de> de::Deserialize<'de> for NonEmptyArrayFlag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = NonEmptyArrayFlag;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }
            impl_ignore_numbers_bool!(NonEmptyArrayFlag(false));
            impl_ignore_str!(NonEmptyArrayFlag(false));
            impl_ignore_unit!(NonEmptyArrayFlag(false));
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut non_empty = false;
                while seq.next_element::<SkipJsonValue>()?.is_some() {
                    non_empty = true;
                }
                Ok(NonEmptyArrayFlag(non_empty))
            }
            impl_ignore_map!(NonEmptyArrayFlag(false));
        }
        deserializer.deserialize_any(V)
    }
}

/// Deserializes any JSON value and reports whether it is a JSON object (`Value::is_object`).
#[derive(Debug, Default)]
pub(crate) struct IsJsonObjectFlag(pub bool);

impl<'de> de::Deserialize<'de> for IsJsonObjectFlag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = IsJsonObjectFlag;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }
            impl_ignore_numbers_bool!(IsJsonObjectFlag(false));
            impl_ignore_str!(IsJsonObjectFlag(false));
            impl_ignore_unit!(IsJsonObjectFlag(false));
            impl_ignore_seq!(IsJsonObjectFlag(false));
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<SkipJsonKey, SkipJsonValue>()?.is_some() {}
                Ok(IsJsonObjectFlag(true))
            }
        }
        deserializer.deserialize_any(V)
    }
}

/// Deserializes any JSON value and reports whether it is a JSON array (`Value::is_array`).
#[derive(Debug, Default)]
pub(crate) struct IsJsonArrayFlag(pub bool);

impl<'de> de::Deserialize<'de> for IsJsonArrayFlag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = IsJsonArrayFlag;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }
            impl_ignore_numbers_bool!(IsJsonArrayFlag(false));
            impl_ignore_str!(IsJsonArrayFlag(false));
            impl_ignore_unit!(IsJsonArrayFlag(false));
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<SkipJsonValue>()?.is_some() {}
                Ok(IsJsonArrayFlag(true))
            }
            impl_ignore_map!(IsJsonArrayFlag(false));
        }
        deserializer.deserialize_any(V)
    }
}
