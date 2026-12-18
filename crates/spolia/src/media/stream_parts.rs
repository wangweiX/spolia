//! Zero-DOM streaming deserializers for multimodal content parts and `content`/`output`/`outputs` fields.
//!
//! Resolves image, audio, video, and file content parts in exact slot alignment with `part_resolvers`
//! while short-circuiting trailing parts via `IgnoredAny`.

use std::borrow::Cow;
use std::fmt;

use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::media::source::{
    IMAGE_CONTENT_PART_TYPES, classify_inline_media_type, has_data_uri_prefix, has_http_prefix,
    split_data_uri_header,
};
use crate::media::stream_objects::{
    NestedFileObj, StrOrUrlObj, StreamAudioObj, VideoField, VideoFieldSeed,
};
use crate::media::stream_scalars::{
    OptStr, ScalarStrField, SkipJsonKey, SkipJsonValue, StreamMediaHit, impl_ignore_numbers_bool,
    impl_ignore_seq, impl_ignore_str, impl_ignore_unit, impl_key_deserialize,
    resolve_cow_raw_base64_audio, sanitize_cow_media_source,
};
use crate::types::MediaType;

/// Streamed fields of a single multimodal content part (or Responses top-level content-part item).
#[derive(Debug, Default)]
pub(crate) struct StreamPartData<'a> {
    part_type: Option<Cow<'a, str>>,
    image_url: StrOrUrlObj<'a>,
    image: Option<Cow<'a, str>>,
    url: Option<Cow<'a, str>>,
    data: Option<Cow<'a, str>>,
    media_type_camel: Option<Cow<'a, str>>,
    media_type_snake: Option<Cow<'a, str>>,
    format: Option<ScalarStrField<'a>>,
    input_audio: Option<StreamAudioObj<'a>>,
    audio_url: StrOrUrlObj<'a>,
    audio: Option<StreamAudioObj<'a>>,
    video_url: VideoField<'a>,
    video: VideoField<'a>,
    file: Option<NestedFileObj<'a>>,
    file_data: Option<Cow<'a, str>>,
    file_url: Option<Cow<'a, str>>,
}

#[derive(Clone, Copy)]
pub(crate) enum PartKey {
    Type,
    ImageUrl,
    Image,
    Url,
    Data,
    MediaTypeCamel,
    MediaTypeSnake,
    Format,
    InputAudio,
    AudioUrl,
    Audio,
    VideoUrl,
    Video,
    File,
    FileData,
    FileUrl,
    Other,
}

impl PartKey {
    pub(crate) fn from_str(v: &str) -> Self {
        match v {
            "type" => Self::Type,
            "image_url" => Self::ImageUrl,
            "image" => Self::Image,
            "url" => Self::Url,
            "data" => Self::Data,
            "mediaType" => Self::MediaTypeCamel,
            "media_type" => Self::MediaTypeSnake,
            "format" => Self::Format,
            "input_audio" => Self::InputAudio,
            "audio_url" => Self::AudioUrl,
            "audio" => Self::Audio,
            "video_url" => Self::VideoUrl,
            "video" => Self::Video,
            "file" => Self::File,
            "file_data" => Self::FileData,
            "file_url" => Self::FileUrl,
            _ => Self::Other,
        }
    }
}

impl_key_deserialize!(PartKey, "content part key", |v| PartKey::from_str(v));

fn first_non_empty_cow(opts: [Option<Cow<'_, str>>; 6]) -> Option<Cow<'_, str>> {
    opts.into_iter().flatten().find(|s| !s.trim().is_empty())
}

fn first_non_empty_mime(opts: [Option<&str>; 4]) -> Option<String> {
    opts.into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
}

impl<'a> StreamPartData<'a> {
    pub(crate) fn read_part_key<'de, A: MapAccess<'de>>(
        &mut self,
        key: PartKey,
        map: &mut A,
        max_frames: usize,
    ) -> Result<bool, A::Error>
    where
        'de: 'a,
    {
        match key {
            PartKey::Type => self.part_type = map.next_value::<OptStr<'de>>()?.0,
            PartKey::ImageUrl => self.image_url = map.next_value::<StrOrUrlObj<'de>>()?,
            PartKey::Image => self.image = map.next_value::<OptStr<'de>>()?.0,
            PartKey::Url => self.url = map.next_value::<OptStr<'de>>()?.0,
            PartKey::Data => self.data = map.next_value::<OptStr<'de>>()?.0,
            PartKey::MediaTypeCamel => {
                self.media_type_camel = map.next_value::<OptStr<'de>>()?.0;
            }
            PartKey::MediaTypeSnake => {
                self.media_type_snake = map.next_value::<OptStr<'de>>()?.0;
            }
            PartKey::Format => self.format = Some(map.next_value::<ScalarStrField<'de>>()?),
            PartKey::InputAudio => {
                self.input_audio = Some(map.next_value::<StreamAudioObj<'de>>()?)
            }
            PartKey::AudioUrl => self.audio_url = map.next_value::<StrOrUrlObj<'de>>()?,
            PartKey::Audio => self.audio = Some(map.next_value::<StreamAudioObj<'de>>()?),
            PartKey::VideoUrl => {
                self.video_url = map.next_value_seed(VideoFieldSeed { max_frames })?;
            }
            PartKey::Video => {
                self.video = map.next_value_seed(VideoFieldSeed { max_frames })?;
            }
            PartKey::File => self.file = Some(map.next_value::<NestedFileObj<'de>>()?),
            PartKey::FileData => self.file_data = map.next_value::<OptStr<'de>>()?.0,
            PartKey::FileUrl => self.file_url = map.next_value::<OptStr<'de>>()?.0,
            PartKey::Other => return Ok(false),
        }
        Ok(true)
    }

    /// Extracts the `audio` field for assistant top-level `audio.data` resolution.
    pub fn take_audio_obj(&mut self) -> Option<StreamAudioObj<'a>> {
        self.audio.take()
    }

    /// Returns the lowercased `mediaType`/`media_type` hint captured on this part, if any.
    pub(crate) fn own_mime(&self) -> Option<String> {
        first_non_empty_mime([
            self.media_type_camel.as_deref(),
            self.media_type_snake.as_deref(),
            None,
            None,
        ])
    }

    /// Resolves this part into inline binary hits using its own `type` field.
    pub fn resolve_into_hits(self, out: &mut Vec<StreamMediaHit<'a>>, max_needed: usize) {
        let part_type = self.part_type.as_deref().unwrap_or("").to_ascii_lowercase();
        self.resolve_into_hits_with_type(&part_type, out, max_needed);
    }

    /// Resolves this part into inline binary hits using an externally supplied lowercase `part_type`.
    pub fn resolve_into_hits_with_type(
        self,
        part_type: &str,
        out: &mut Vec<StreamMediaHit<'a>>,
        max_needed: usize,
    ) {
        if out.len() >= max_needed {
            return;
        }
        let own_mime = first_non_empty_mime([
            self.media_type_camel.as_deref(),
            self.media_type_snake.as_deref(),
            None,
            None,
        ]);

        if IMAGE_CONTENT_PART_TYPES.contains(&part_type) {
            self.resolve_image(own_mime, out);
        } else if matches!(part_type, "input_audio" | "audio_url" | "audio") {
            self.resolve_audio(own_mime, out);
        } else if matches!(part_type, "video_url" | "input_video" | "video") {
            self.resolve_video(own_mime, out, max_needed);
        } else if matches!(part_type, "file" | "input_file") {
            self.resolve_file(own_mime, out);
        }
    }

    fn resolve_image(self, own_mime: Option<String>, out: &mut Vec<StreamMediaHit<'a>>) {
        let (raw_url, fallback_mime) = match self.image_url {
            StrOrUrlObj::Obj { url } => (url, None),
            StrOrUrlObj::Str(s) => (Some(s), None),
            StrOrUrlObj::Other => {
                if let Some(s) = self.image {
                    (Some(s), None)
                } else if let Some(s) = self.url {
                    (Some(s), None)
                } else if let Some(d) = self.data {
                    (Some(d), own_mime)
                } else {
                    (None, None)
                }
            }
        };
        if let Some(u) = raw_url
            && let Some(hit) =
                sanitize_cow_media_source(u, MediaType::Image, fallback_mime.as_deref())
        {
            out.push(hit);
        }
    }

    fn resolve_audio(self, own_mime: Option<String>, out: &mut Vec<StreamMediaHit<'a>>) {
        if let Some(ia) = self.input_audio
            && ia.is_obj
            && let Some(data) = ia.data
        {
            if let Some(hit) = resolve_cow_raw_base64_audio(
                data,
                ia.format.as_ref().and_then(ScalarStrField::as_str),
            ) {
                out.push(hit);
            }
            return;
        }
        let audio_url_str = match self.audio_url {
            StrOrUrlObj::Obj { url } => url,
            StrOrUrlObj::Str(s) => Some(s),
            StrOrUrlObj::Other => None,
        };
        let audio_str = self.audio.and_then(|a| a.str_val);
        if let Some(u) = audio_url_str.or(audio_str) {
            if let Some(hit) = sanitize_cow_media_source(u, MediaType::Audio, None) {
                out.push(hit);
            }
        } else if let Some(data) = self.data {
            let head = data.trim_start();
            let has_non_null_fmt = self
                .format
                .as_ref()
                .is_some_and(ScalarStrField::is_non_null);
            if own_mime.is_none()
                && has_non_null_fmt
                && !has_http_prefix(head)
                && !has_data_uri_prefix(head)
            {
                if let Some(hit) = resolve_cow_raw_base64_audio(
                    data,
                    self.format.as_ref().and_then(ScalarStrField::as_str),
                ) {
                    out.push(hit);
                }
            } else if let Some(hit) =
                sanitize_cow_media_source(data, MediaType::Audio, own_mime.as_deref())
            {
                out.push(hit);
            }
        }
    }

    fn resolve_video(
        self,
        own_mime: Option<String>,
        out: &mut Vec<StreamMediaHit<'a>>,
        max_needed: usize,
    ) {
        if let VideoField::Frames(frames) = self.video {
            for hit in frames {
                if out.len() >= max_needed {
                    break;
                }
                out.push(hit);
            }
            return;
        }
        if let VideoField::Frames(frames) = self.video_url {
            for hit in frames {
                if out.len() >= max_needed {
                    break;
                }
                out.push(hit);
            }
            return;
        }
        let v_url_str = match self.video_url {
            VideoField::Obj { url } => url,
            VideoField::Str(s) => Some(s),
            VideoField::Frames(_) | VideoField::Other => None,
        };
        let v_str = match self.video {
            VideoField::Str(s) => Some(s),
            VideoField::Obj { .. } | VideoField::Frames(_) | VideoField::Other => None,
        };
        let (raw_video, fallback_mime) = if let Some(u) = v_url_str.or(v_str) {
            (Some(u), None)
        } else if let Some(d) = self.data {
            (Some(d), own_mime)
        } else {
            (None, None)
        };
        if let Some(u) = raw_video
            && let Some(hit) =
                sanitize_cow_media_source(u, MediaType::Video, fallback_mime.as_deref())
        {
            out.push(hit);
        }
    }

    fn resolve_file(self, own_mime: Option<String>, out: &mut Vec<StreamMediaHit<'a>>) {
        let nested = self.file.filter(|f| f.is_obj);
        let (raw_data, mime_hint) = match nested {
            Some(f) => {
                let hint = first_non_empty_mime([
                    f.media_type_camel.as_deref(),
                    f.media_type_snake.as_deref(),
                    self.media_type_camel.as_deref(),
                    self.media_type_snake.as_deref(),
                ]);
                let raw = first_non_empty_cow([
                    f.file_data,
                    self.file_data,
                    f.data,
                    self.data,
                    f.file_url,
                    self.file_url,
                ]);
                (raw, hint)
            }
            None => {
                let raw = first_non_empty_cow([
                    self.file_data,
                    self.data,
                    self.file_url,
                    None,
                    None,
                    None,
                ]);
                (raw, own_mime)
            }
        };
        let Some(raw_data) = raw_data else {
            return;
        };
        let detected_mime = split_data_uri_header(raw_data.trim())
            .map(|(m, _)| m)
            .or(mime_hint);
        let Some(mime) = detected_mime else {
            return;
        };
        if let Some(media_type) = classify_inline_media_type(&mime)
            && let Some(hit) = sanitize_cow_media_source(raw_data, media_type, Some(&mime))
        {
            out.push(hit);
        }
    }
}

fn read_part_map<'de, A: MapAccess<'de>>(
    mut map: A,
    max_frames: usize,
) -> Result<StreamPartData<'de>, A::Error> {
    let mut part = StreamPartData::default();
    while let Some(key) = map.next_key::<PartKey>()? {
        if !part.read_part_key(key, &mut map, max_frames)? {
            let _: SkipJsonValue = map.next_value()?;
        }
    }
    Ok(part)
}

/// `DeserializeSeed` streaming a single content-part element and appending hits up to `max_needed`.
pub(crate) struct PartIntoHitsSeed<'b, 'a> {
    pub out: &'b mut Vec<StreamMediaHit<'a>>,
    pub max_needed: usize,
}

impl<'de> DeserializeSeed<'de> for PartIntoHitsSeed<'_, 'de> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for PartIntoHitsSeed<'_, 'de> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("content part value")
    }
    impl_ignore_numbers_bool!(());
    impl_ignore_str!(());
    impl_ignore_unit!(());
    impl_ignore_seq!(());
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let remaining = self.max_needed.saturating_sub(self.out.len());
        if remaining == 0 {
            while map.next_entry::<SkipJsonKey, SkipJsonValue>()?.is_some() {}
            return Ok(());
        }
        let part = read_part_map(map, remaining)?;
        part.resolve_into_hits(self.out, self.max_needed);
        Ok(())
    }
}

/// Streamed `content` / `output` / `outputs` field carrying emptiness, array flag, and bounded hits.
#[derive(Debug, Default)]
pub(crate) struct ContentField<'a> {
    pub is_empty: bool,
    pub was_array: bool,
    pub hits: Vec<StreamMediaHit<'a>>,
}

/// `DeserializeSeed` streaming a `content` / `output` / `outputs` field and skipping trailing parts.
pub(crate) struct ContentFieldSeed {
    pub max_needed: usize,
}

impl<'de> DeserializeSeed<'de> for ContentFieldSeed {
    type Value = ContentField<'de>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

/// Streams a JSON sequence of content parts into bounded `StreamMediaHit`s, skipping trailing items.
pub(crate) fn collect_seq_part_hits<'de, A: SeqAccess<'de>>(
    mut seq: A,
    max_needed: usize,
) -> Result<(bool, Vec<StreamMediaHit<'de>>), A::Error> {
    let mut is_empty = true;
    let mut hits = Vec::new();
    while hits.len() < max_needed {
        if seq
            .next_element_seed(PartIntoHitsSeed {
                out: &mut hits,
                max_needed,
            })?
            .is_none()
        {
            return Ok((is_empty, hits));
        }
        is_empty = false;
    }
    while seq.next_element::<SkipJsonValue>()?.is_some() {
        is_empty = false;
    }
    Ok((is_empty, hits))
}

impl<'de> Visitor<'de> for ContentFieldSeed {
    type Value = ContentField<'de>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("message content field")
    }
    impl_ignore_numbers_bool!(ContentField::default());
    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(ContentField {
            is_empty: v.trim().is_empty(),
            was_array: false,
            hits: Vec::new(),
        })
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(ContentField {
            is_empty: true,
            was_array: false,
            hits: Vec::new(),
        })
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        let (is_empty, hits) = collect_seq_part_hits(seq, self.max_needed)?;
        Ok(ContentField {
            is_empty,
            was_array: true,
            hits,
        })
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        if self.max_needed == 0 {
            while map.next_entry::<SkipJsonKey, SkipJsonValue>()?.is_some() {}
            return Ok(ContentField::default());
        }
        let part = read_part_map(map, self.max_needed)?;
        let mut hits = Vec::new();
        part.resolve_into_hits(&mut hits, self.max_needed);
        Ok(ContentField {
            is_empty: false,
            was_array: false,
            hits,
        })
    }
}
