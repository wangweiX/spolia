//! Core inline media descriptor, pre-validated metadata, and dependency-inverted elision scope seam.
//!
//! Keeps [`ValidatedMediaSource`] and [`MediaElideScope`] at Rank 0 so `registry`, `media`,
//! `tools`, `protocols`, and `json_ingress` collaborate strictly acyclically.

use std::borrow::Cow;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::{ChunkBody, MediaType};

/// Zero-copy validated media source descriptor pointing into the original payload string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedMediaSource<'a> {
    /// Target media category.
    pub media_type: MediaType,
    /// Renderable HTTP(S) URL or `<= 2 MiB` Data-URI (`None` when oversized or blocked).
    pub preview_url: Option<String>,
    /// Lowercased whitelisted MIME type for inline binary attachments.
    pub mime_type: Option<String>,
    /// Estimated decoded byte length for inline binary attachments.
    pub size_bytes: Option<usize>,
    /// Bounded header snippet (`<= 64 KiB`) used for header-only image dimension parsing.
    pub header_b64: Option<Cow<'a, str>>,
    /// Original string carrier holding the Base64 body starting at [`Self::b64_offset`].
    pub b64_carrier: Option<Cow<'a, str>>,
    /// Byte offset inside [`Self::b64_carrier`] where the Base64 body begins.
    pub b64_offset: usize,
}

impl ValidatedMediaSource<'_> {
    /// Creates an empty media source carrying only `media_type`.
    #[must_use]
    pub const fn empty(media_type: MediaType) -> Self {
        Self {
            media_type,
            preview_url: None,
            mime_type: None,
            size_bytes: None,
            header_b64: None,
            b64_carrier: None,
            b64_offset: 0,
        }
    }

    /// Returns true when this source holds a validated inline binary attachment eligible for slot allocation.
    #[must_use]
    pub const fn is_inline_binary(&self) -> bool {
        self.b64_carrier.is_some() && self.mime_type.is_some() && self.size_bytes.is_some()
    }
}

/// Pre-validated inline Base64/Data-URI metadata computed in parallel during deferred span resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PrevalidatedMedia {
    DataUri {
        mime: String,
        body_start: usize,
        size_bytes: usize,
    },
    PrewrappedRawBase64 {
        mime: String,
        body_start: usize,
        size_bytes: usize,
    },
    RawBase64 {
        size_bytes: usize,
    },
}

impl PrevalidatedMedia {
    #[inline]
    pub(crate) const fn size_bytes(&self) -> usize {
        match self {
            Self::DataUri { size_bytes, .. }
            | Self::PrewrappedRawBase64 { size_bytes, .. }
            | Self::RawBase64 { size_bytes } => *size_bytes,
        }
    }
}

/// Dependency-inverted read-only lookup seam decoupling `media`, `tokenizer`, and `registry` from `json_ingress`.
pub(crate) trait PrecomputedScopeLookup: Send + Sync + fmt::Debug {
    fn has_lookup(&self) -> bool;
    fn resolve_text_owned(&self, raw: String, tag: u64) -> (ChunkBody, Option<u32>);
    fn resolve_text_borrowed(&self, raw: &str, tag: u64) -> (ChunkBody, Option<u32>);
    fn span_tokens(&self, span_id: u32) -> Option<u64>;
    fn precomputed_chars(&self, raw: &str, tag: u64) -> Option<usize>;
    fn media_span_meta(&self, raw: &str, tag: u64) -> Option<(u32, &PrevalidatedMedia, &str)>;
    fn take_media_carrier(&self, span_id: u32) -> Option<String>;
    fn clone_media_carrier(&self, span_id: u32) -> Option<String>;
}

static ELIDE_TAG_SEQ: AtomicU64 = AtomicU64::new(1);

/// Generates a non-zero unpredictable per-call elision tag preventing spoofed control tokens.
pub(crate) fn next_elide_tag() -> u64 {
    let seq = ELIDE_TAG_SEQ.fetch_add(1, Ordering::Relaxed);
    let tag = RandomState::new().hash_one(seq);
    if tag == 0 { 1 } else { tag }
}

/// Explicit per-call authentication scope for zero-DOM Base64 elision, `SummaryOnly` previews,
/// and explicit `span_id`-indexed parallel text/media precomputation lookup.
///
/// Outside an active engine scope (`tag == 0`), elided token parsing always returns `None`,
/// preventing untrusted inputs from forging internal elision tokens without relying on thread-locals.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MediaElideScope<'a> {
    pub(crate) tag: u64,
    pub(crate) summary_only: bool,
    pub(crate) precomputed: Option<&'a dyn PrecomputedScopeLookup>,
}

impl MediaElideScope<'static> {
    pub(crate) const NONE: Self = Self {
        tag: 0,
        summary_only: false,
        precomputed: None,
    };

    pub(crate) fn new(summary_only: bool) -> Self {
        Self {
            tag: next_elide_tag(),
            summary_only,
            precomputed: None,
        }
    }
}

impl<'a> MediaElideScope<'a> {
    #[inline]
    pub(crate) fn with_precomputed(
        self,
        stats: &dyn PrecomputedScopeLookup,
    ) -> MediaElideScope<'_> {
        MediaElideScope {
            tag: self.tag,
            summary_only: self.summary_only,
            precomputed: stats.has_lookup().then_some(stats),
        }
    }

    #[inline]
    pub(crate) fn resolve_chunk_body_owned(self, raw: String) -> (ChunkBody, Option<u32>) {
        if self.tag == 0 {
            return (ChunkBody::Text(raw), None);
        }
        match self.precomputed {
            Some(pre) => pre.resolve_text_owned(raw, self.tag),
            None => (ChunkBody::Text(raw), None),
        }
    }

    #[inline]
    pub(crate) fn resolve_chunk_body_borrowed(self, raw: &str) -> (ChunkBody, Option<u32>) {
        if self.tag == 0 {
            return (ChunkBody::Text(raw.to_string()), None);
        }
        match self.precomputed {
            Some(pre) => pre.resolve_text_borrowed(raw, self.tag),
            None => (ChunkBody::Text(raw.to_string()), None),
        }
    }

    #[inline]
    pub(crate) fn span_tokens(self, span_id: u32) -> Option<u64> {
        self.precomputed?.span_tokens(span_id)
    }

    #[inline]
    pub(crate) fn precomputed_chars(self, raw: &str) -> Option<usize> {
        if self.tag == 0 {
            return None;
        }
        self.precomputed?.precomputed_chars(raw, self.tag)
    }

    #[inline]
    pub(crate) fn media_span_meta(
        self,
        raw: &str,
    ) -> Option<(u32, &'a PrevalidatedMedia, &'a str)> {
        if self.tag == 0 {
            return None;
        }
        self.precomputed?.media_span_meta(raw, self.tag)
    }

    #[inline]
    pub(crate) fn take_media_carrier(self, span_id: u32) -> Option<String> {
        self.precomputed?.take_media_carrier(span_id)
    }

    #[inline]
    pub(crate) fn clone_media_carrier(self, span_id: u32) -> Option<String> {
        self.precomputed?.clone_media_carrier(span_id)
    }
}
