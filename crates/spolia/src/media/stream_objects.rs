//! Zero-DOM streaming serde visitors for nested audio, URL, video-frame, and file descriptor objects.
//!
//! Composes over `stream_scalars` primitives so `stream_parts` and `protocols::stream_media` extract
//! nested media fields without allocating a `serde_json::Value` DOM.

use std::borrow::Cow;
use std::fmt;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::media::stream_scalars::{
    OptStr, ScalarStrField, SkipJsonValue, StreamMediaHit, impl_ignore_numbers_bool,
    impl_ignore_seq, impl_ignore_str, impl_ignore_unit, impl_key_deserialize,
    resolve_cow_raw_base64_audio, resolve_cow_video_frame,
};

/// Deserializes `audio` / `input_audio` objects (`{ data, format }`) or string values.
#[derive(Debug, Default)]
pub(crate) struct StreamAudioObj<'a> {
    pub is_obj: bool,
    pub str_val: Option<Cow<'a, str>>,
    pub data: Option<Cow<'a, str>>,
    pub format: Option<ScalarStrField<'a>>,
}

impl<'a> StreamAudioObj<'a> {
    pub fn resolve_assistant_audio(self) -> Option<StreamMediaHit<'a>> {
        if !self.is_obj {
            return None;
        }
        let raw_data = self.data?;
        if raw_data.trim().is_empty() {
            return None;
        }
        resolve_cow_raw_base64_audio(
            raw_data,
            self.format.as_ref().and_then(ScalarStrField::as_str),
        )
    }
}

#[derive(Clone, Copy)]
enum AudioObjKey {
    Data,
    Format,
    Other,
}

impl_key_deserialize!(AudioObjKey, "audio object key", |v| match v {
    "data" => AudioObjKey::Data,
    "format" => AudioObjKey::Format,
    _ => AudioObjKey::Other,
});

impl<'de> de::Deserialize<'de> for StreamAudioObj<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = StreamAudioObj<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("audio object or string")
            }
            impl_ignore_numbers_bool!(StreamAudioObj::default());
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StreamAudioObj {
                    str_val: Some(Cow::Owned(v.to_owned())),
                    ..StreamAudioObj::default()
                })
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(StreamAudioObj {
                    str_val: Some(Cow::Borrowed(v)),
                    ..StreamAudioObj::default()
                })
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StreamAudioObj {
                    str_val: Some(Cow::Owned(v)),
                    ..StreamAudioObj::default()
                })
            }
            impl_ignore_unit!(StreamAudioObj::default());
            impl_ignore_seq!(StreamAudioObj::default());
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = StreamAudioObj {
                    is_obj: true,
                    ..StreamAudioObj::default()
                };
                while let Some(key) = map.next_key::<AudioObjKey>()? {
                    match key {
                        AudioObjKey::Data => out.data = map.next_value::<OptStr<'de>>()?.0,
                        AudioObjKey::Format => {
                            out.format = Some(map.next_value::<ScalarStrField<'de>>()?);
                        }
                        AudioObjKey::Other => {
                            let _: SkipJsonValue = map.next_value()?;
                        }
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_any(V)
    }
}

#[derive(Clone, Copy)]
enum UrlObjKey {
    Url,
    Other,
}

impl_key_deserialize!(UrlObjKey, "url object key", |v| if v == "url" {
    UrlObjKey::Url
} else {
    UrlObjKey::Other
});

fn read_url_from_map<'de, A: MapAccess<'de>>(
    mut map: A,
) -> Result<Option<Cow<'de, str>>, A::Error> {
    let mut url = None;
    while let Some(key) = map.next_key::<UrlObjKey>()? {
        match key {
            UrlObjKey::Url => url = map.next_value::<OptStr<'de>>()?.0,
            UrlObjKey::Other => {
                let _: SkipJsonValue = map.next_value()?;
            }
        }
    }
    Ok(url)
}

/// Deserializes a string or `{ "url": "..." }` descriptor (used for `image_url` and `audio_url`).
#[derive(Debug, Default)]
pub(crate) enum StrOrUrlObj<'a> {
    Str(Cow<'a, str>),
    Obj {
        url: Option<Cow<'a, str>>,
    },
    #[default]
    Other,
}

impl<'de> de::Deserialize<'de> for StrOrUrlObj<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = StrOrUrlObj<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("string or url object")
            }
            impl_ignore_numbers_bool!(StrOrUrlObj::Other);
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StrOrUrlObj::Str(Cow::Owned(v.to_owned())))
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(StrOrUrlObj::Str(Cow::Borrowed(v)))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StrOrUrlObj::Str(Cow::Owned(v)))
            }
            impl_ignore_unit!(StrOrUrlObj::Other);
            impl_ignore_seq!(StrOrUrlObj::Other);
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                Ok(StrOrUrlObj::Obj {
                    url: read_url_from_map(map)?,
                })
            }
        }
        deserializer.deserialize_any(V)
    }
}

/// Deserializes `video` / `video_url` as string, `{ "url": ... }`, or bounded Qwen-VL frame list.
#[derive(Debug, Default)]
pub(crate) enum VideoField<'a> {
    Str(Cow<'a, str>),
    Obj {
        url: Option<Cow<'a, str>>,
    },
    Frames(Vec<StreamMediaHit<'a>>),
    #[default]
    Other,
}

/// Bounded `DeserializeSeed` for [`VideoField`].
pub(crate) struct VideoFieldSeed {
    pub max_frames: usize,
}

impl<'de> DeserializeSeed<'de> for VideoFieldSeed {
    type Value = VideoField<'de>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for VideoFieldSeed {
    type Value = VideoField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("video string, object, or frame array")
    }
    impl_ignore_numbers_bool!(VideoField::Other);
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(VideoField::Str(Cow::Owned(v.to_owned())))
    }
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        Ok(VideoField::Str(Cow::Borrowed(v)))
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(VideoField::Str(Cow::Owned(v)))
    }
    impl_ignore_unit!(VideoField::Other);
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut hits = Vec::new();
        while hits.len() < self.max_frames {
            let Some(OptStr(opt_frame)) = seq.next_element::<OptStr<'de>>()? else {
                return Ok(VideoField::Frames(hits));
            };
            if let Some(frame) = opt_frame
                && !frame.trim().is_empty()
                && let Some(hit) = resolve_cow_video_frame(frame)
            {
                hits.push(hit);
            }
        }
        while seq.next_element::<SkipJsonValue>()?.is_some() {}
        Ok(VideoField::Frames(hits))
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        Ok(VideoField::Obj {
            url: read_url_from_map(map)?,
        })
    }
}

/// Deserializes a nested `file` descriptor object (`file_data`, `data`, `file_url`, `mediaType`, `media_type`).
#[derive(Debug, Default)]
pub(crate) struct NestedFileObj<'a> {
    pub is_obj: bool,
    pub file_data: Option<Cow<'a, str>>,
    pub data: Option<Cow<'a, str>>,
    pub file_url: Option<Cow<'a, str>>,
    pub media_type_camel: Option<Cow<'a, str>>,
    pub media_type_snake: Option<Cow<'a, str>>,
}

#[derive(Clone, Copy)]
enum FileObjKey {
    FileData,
    Data,
    FileUrl,
    MediaTypeCamel,
    MediaTypeSnake,
    Other,
}

impl_key_deserialize!(FileObjKey, "file object key", |v| match v {
    "file_data" => FileObjKey::FileData,
    "data" => FileObjKey::Data,
    "file_url" => FileObjKey::FileUrl,
    "mediaType" => FileObjKey::MediaTypeCamel,
    "media_type" => FileObjKey::MediaTypeSnake,
    _ => FileObjKey::Other,
});

impl<'de> de::Deserialize<'de> for NestedFileObj<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = NestedFileObj<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("file descriptor object")
            }
            impl_ignore_numbers_bool!(NestedFileObj::default());
            impl_ignore_str!(NestedFileObj::default());
            impl_ignore_unit!(NestedFileObj::default());
            impl_ignore_seq!(NestedFileObj::default());
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = NestedFileObj {
                    is_obj: true,
                    ..NestedFileObj::default()
                };
                while let Some(key) = map.next_key::<FileObjKey>()? {
                    match key {
                        FileObjKey::FileData => out.file_data = map.next_value::<OptStr<'de>>()?.0,
                        FileObjKey::Data => out.data = map.next_value::<OptStr<'de>>()?.0,
                        FileObjKey::FileUrl => out.file_url = map.next_value::<OptStr<'de>>()?.0,
                        FileObjKey::MediaTypeCamel => {
                            out.media_type_camel = map.next_value::<OptStr<'de>>()?.0;
                        }
                        FileObjKey::MediaTypeSnake => {
                            out.media_type_snake = map.next_value::<OptStr<'de>>()?.0;
                        }
                        FileObjKey::Other => {
                            let _: SkipJsonValue = map.next_value()?;
                        }
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_any(V)
    }
}
