//! Per-call authenticated token elision for oversized (`> 2 MiB` decoded) inline Base64 media strings.
//!
//! Avoids allocating multi-hundred-MB `Value::String` copies during `Engine::analyze` while preserving
//! exact MIME types, validated decoded byte sizes, bounded image dimension headers, and spoof resistance.

use serde_json::Value;

use crate::types::MAX_INLINE_MEDIA_PREVIEW_BYTES;
use crate::types::json_util::{ELIDE_PREFIX, JsonObject};

/// Minimum raw Base64 byte length eligible for elision (`> 2.03 MiB` decoded, guaranteeing `preview_url == None`).
pub(crate) const ELIDE_MIN_RAW_BYTES: usize = 2_850_000;
pub(crate) const DU_PREFIX: &str = "\0SPOLIA_DU\0";
pub(crate) const RAW_PREFIX: &str = "\0SPOLIA_RAW\0";
pub(crate) const BAD_PREFIX: &str = "\0SPOLIA_BAD\0";

/// Controls how `preview_url` is materialized during media source sanitization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreviewMode {
    /// Skip `preview_url`, HTTP(S) URLs, and image `detail` (slot lookup path).
    Skip,
    /// Allocate `preview_url` directly from borrowed `&str`.
    Allocate,
    /// Defer `preview_url` materialization so owned extraction moves `Value::String` in O(1).
    DeferTake,
}

impl PreviewMode {
    #[inline]
    pub(crate) const fn from_include_preview(include_preview: bool) -> Self {
        if include_preview {
            Self::Allocate
        } else {
            Self::Skip
        }
    }
}

/// Deferred ownership action returned under [`PreviewMode::DeferTake`] once a source validates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeferPreview {
    /// Valid inline media without preview (`SummaryOnly` or `> 2 MiB`): drop owned buffer early.
    DropOwnedOnly,
    /// Valid HTTP(S) URL or `<= 2 MiB` Data-URI: move `String` in O(1) when untrimmed, else trim.
    MoveOrTrim,
    /// Valid `<= 2 MiB` raw Base64: format `data:{mime};base64,{trimmed}` and drop owned buffer.
    WrapBase64,
}

/// Field location of a media payload `Value::String` inside a content-part JSON object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MediaFieldLoc {
    Top(&'static str),
    Nested(&'static str, &'static str),
}

impl MediaFieldLoc {
    pub(crate) fn get_mut_string(self, obj: &mut JsonObject) -> Option<&mut String> {
        match self {
            Self::Top(key) => match obj.get_mut(key)? {
                Value::String(s) => Some(s),
                _ => None,
            },
            Self::Nested(parent, key) => {
                match obj.get_mut(parent)?.as_object_mut()?.get_mut(key)? {
                    Value::String(s) => Some(s),
                    _ => None,
                }
            }
        }
    }
}

/// Materializes or releases a deferred owned media `Value::String` after validation finishes.
pub(crate) fn materialize_deferred_preview(
    slot: Option<&mut String>,
    kind: DeferPreview,
    mime: Option<&str>,
) -> Option<String> {
    let s = slot?;
    let owned = std::mem::take(s);
    match kind {
        DeferPreview::DropOwnedOnly => None,
        DeferPreview::MoveOrTrim => {
            let trimmed = owned.trim();
            if trimmed.len() == owned.len() {
                Some(owned)
            } else {
                Some(trimmed.to_string())
            }
        }
        DeferPreview::WrapBase64 => {
            let mime_str = mime?;
            Some(format!("data:{mime_str};base64,{}", owned.trim()))
        }
    }
}

/// Computes `(preview_url, deferred_action)` for a validated inline binary payload.
pub(crate) fn decide_inline_preview(
    mode: PreviewMode,
    summary_only: bool,
    size_bytes: usize,
    wrap_mime: Option<&str>,
    raw_trimmed: &str,
) -> (Option<String>, Option<DeferPreview>) {
    let want_preview = !summary_only && size_bytes <= MAX_INLINE_MEDIA_PREVIEW_BYTES;
    match mode {
        PreviewMode::Skip => (None, None),
        PreviewMode::Allocate => (
            want_preview.then(|| match wrap_mime {
                Some(mime) => format!("data:{mime};base64,{raw_trimmed}"),
                None => raw_trimmed.to_string(),
            }),
            None,
        ),
        PreviewMode::DeferTake => (
            None,
            Some(if !want_preview {
                DeferPreview::DropOwnedOnly
            } else if wrap_mime.is_some() {
                DeferPreview::WrapBase64
            } else {
                DeferPreview::MoveOrTrim
            }),
        ),
    }
}

#[inline]
pub(crate) fn strip_tagged_prefix<'a>(
    raw: &'a str,
    prefix: &str,
    expected_tag: u64,
) -> Option<&'a str> {
    if expected_tag == 0 {
        return None;
    }
    let (tag_hex, rest) = raw.strip_prefix(prefix)?.split_once('\0')?;
    (u64::from_str_radix(tag_hex, 16).ok()? == expected_tag).then_some(rest)
}

/// Pre-validated compact representation of an oversized or corrupted inline Base64 payload elided during DOM parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElidedMediaToken<'a> {
    /// Oversized `data:<mime>;base64,...` URI with pre-validated decoded length and bounded header snippet.
    DataUri {
        mime: &'a str,
        size_bytes: usize,
        char_count: usize,
        header_b64: &'a str,
    },
    /// Oversized raw Base64 body with pre-validated decoded length and leading magic/header snippet.
    RawBase64 {
        size_bytes: usize,
        char_count: usize,
        header_b64: &'a str,
    },
    /// Unescaped corrupted `data:...` payload short-circuited without retaining its multi-MB body.
    Corrupted {
        header_mime: Option<&'a str>,
        char_count: usize,
    },
}

impl ElidedMediaToken<'_> {
    #[inline]
    pub(crate) const fn valid_size_bytes(&self) -> Option<usize> {
        match self {
            Self::DataUri { size_bytes, .. } | Self::RawBase64 { size_bytes, .. } => {
                Some(*size_bytes)
            }
            Self::Corrupted { .. } => None,
        }
    }

    #[inline]
    pub(crate) const fn original_char_count(&self) -> usize {
        match *self {
            Self::DataUri { char_count, .. }
            | Self::RawBase64 { char_count, .. }
            | Self::Corrupted { char_count, .. } => char_count,
        }
    }
}

/// Parses a compact elided Base64 token emitted by `fast_json::parse_body_dom_fast_bytes`.
#[inline]
#[must_use]
pub(crate) fn parse_elided_media_token(
    raw: &str,
    expected_tag: u64,
) -> Option<ElidedMediaToken<'_>> {
    if expected_tag == 0 || !raw.starts_with(ELIDE_PREFIX) {
        return None;
    }
    if let Some(rest) = strip_tagged_prefix(raw, DU_PREFIX, expected_tag) {
        let (mime, rest_after_mime) = rest.split_once('\0')?;
        let (size_str, rest_after_size) = rest_after_mime.split_once('\0')?;
        let (chars_str, header_b64) = rest_after_size.split_once('\0')?;
        return Some(ElidedMediaToken::DataUri {
            mime,
            size_bytes: size_str.parse::<usize>().ok()?,
            char_count: chars_str.parse::<usize>().ok()?,
            header_b64,
        });
    }
    if let Some(rest) = strip_tagged_prefix(raw, RAW_PREFIX, expected_tag) {
        let (size_str, rest_after_size) = rest.split_once('\0')?;
        let (chars_str, header_b64) = rest_after_size.split_once('\0')?;
        return Some(ElidedMediaToken::RawBase64 {
            size_bytes: size_str.parse::<usize>().ok()?,
            char_count: chars_str.parse::<usize>().ok()?,
            header_b64,
        });
    }
    if let Some(rest) = strip_tagged_prefix(raw, BAD_PREFIX, expected_tag) {
        let (mime, chars_str) = rest.split_once('\0')?;
        return Some(ElidedMediaToken::Corrupted {
            header_mime: (!mime.is_empty()).then_some(mime),
            char_count: chars_str.parse::<usize>().ok()?,
        });
    }
    None
}
