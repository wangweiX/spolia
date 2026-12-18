//! Shared leaf types, span markers, and `span_id`-indexed precomputed text/media tables for direct-byte JSON ingress.
//!
//! Anchors the bottom of the intra-`json_ingress` DAG so decode, stitch, parallel BPE, raw media
//! inspection, span scheduling, and the top-level parser remain strictly acyclic.

use std::sync::Mutex;

use serde_json::Value;

use crate::media::elide_dom::strip_tagged_prefix;
use crate::registry::protocol::ProtocolRegistry;
use crate::tokenizer::bpe::O200kTokenizer;
use crate::tokenizer::executor::ParallelExecutor;
use crate::tokenizer::token_cache::{TokenCache, TokenizerCacheId};
use crate::types::json_util::ELIDE_PREFIX;
use crate::types::media_scope::{PrecomputedScopeLookup, PrevalidatedMedia};
use crate::types::{ChunkBody, TextFingerprint};

/// Minimum raw byte length for deferred parallel decoding and precomputed stats caching.
pub(crate) const DEFERRED_TEXT_MIN_BYTES: usize = 64 * 1024;
pub(super) const TXT_PREFIX: &str = "\0SPOLIA_TXT\0";
pub(super) const CHR_PREFIX: &str = "\0SPOLIA_CHR\0";
pub(super) const MED_PREFIX: &str = "\0SPOLIA_MED\0";
pub(super) const MURL_PREFIX: &str = "\0SPOLIA_MURL\0";
pub(super) const SPAN_MARKER: &str = "\0SPOLIA_SPAN\0";

pub(super) const DEFERRED_ROOT_KEYS: [&str; 9] = [
    "messages",
    "input",
    "instructions",
    "system",
    "contents",
    "generateContentRequest",
    "generate_content_request",
    "systemInstruction",
    "system_instruction",
];

#[inline]
pub(super) fn is_deferred_root_key(key: &str) -> bool {
    DEFERRED_ROOT_KEYS.contains(&key)
}

#[inline]
pub(crate) fn is_media_payload_key(key: &str) -> bool {
    matches!(
        key,
        "url"
            | "image_url"
            | "image"
            | "data"
            | "audio_url"
            | "audio"
            | "video_url"
            | "video"
            | "file_data"
            | "file_url"
            | "result"
    )
}

#[inline]
pub(super) fn trim_raw_ascii_bounds(raw_bytes: &[u8]) -> (usize, usize) {
    let mut start = 0usize;
    let mut end = raw_bytes.len();
    while start < end && raw_bytes[start] == b' ' {
        start += 1;
    }
    while end > start && raw_bytes[end - 1] == b' ' {
        end -= 1;
    }
    (start, end)
}

/// Returns true when raw JSON string bytes start with ASCII `data:` after optional ASCII spaces.
#[inline]
pub(crate) fn has_raw_data_uri_prefix(raw_bytes: &[u8]) -> bool {
    let (s, e) = trim_raw_ascii_bounds(raw_bytes);
    raw_bytes[s..e]
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"data:"))
}

#[inline]
pub(super) fn parse_span_marker(s: &str) -> Option<usize> {
    s.strip_prefix(SPAN_MARKER)?.parse::<usize>().ok()
}

/// Encodes an authenticated per-call DOM span reference carrying only `(tag, span_id)`.
#[inline]
pub(super) fn encode_span_ref(prefix: &str, tag: u64, span_id: u32) -> String {
    format!("{prefix}{tag:016x}\0{span_id}")
}

/// Parses an authenticated DOM span reference against `expected_tag`, returning its `span_id`.
#[inline]
pub(super) fn parse_span_ref(raw: &str, prefix: &str, expected_tag: u64) -> Option<u32> {
    strip_tagged_prefix(raw, prefix, expected_tag)?
        .parse::<u32>()
        .ok()
}

pub(super) fn count_surviving_spans(val: &Value, counts: &mut [u32]) {
    match val {
        Value::String(s) => {
            if let Some(id) = parse_span_marker(s)
                && let Some(slot) = counts.get_mut(id)
            {
                *slot = slot.saturating_add(1);
            }
        }
        Value::Array(arr) => {
            for elem in arr {
                count_surviving_spans(elem, counts);
            }
        }
        Value::Object(map) => {
            for elem in map.values() {
                count_surviving_spans(elem, counts);
            }
        }
        _ => {}
    }
}

pub(super) fn substitute_resolved_spans(val: &mut Value, resolved: &mut [String]) {
    match val {
        Value::String(s) => {
            if let Some(id) = parse_span_marker(s)
                && let Some(slot) = resolved.get_mut(id)
            {
                *s = std::mem::take(slot);
            }
        }
        Value::Array(arr) => {
            for elem in arr {
                substitute_resolved_spans(elem, resolved);
            }
        }
        Value::Object(map) => {
            for elem in map.values_mut() {
                substitute_resolved_spans(elem, resolved);
            }
        }
        _ => {}
    }
}

/// Precomputed Stage-0 span record addressed strictly by explicit `u32` `span_id`.
#[derive(Debug)]
pub(crate) enum PrecomputedSpan {
    FullText {
        text: Mutex<Option<String>>,
        tokens: Option<u64>,
        chars: usize,
        fp: Option<TextFingerprint>,
    },
    ElidedSummary {
        tokens: u64,
        chars: usize,
        fp: TextFingerprint,
        raw_range: Option<(usize, usize)>,
    },
    CharCount {
        chars: usize,
    },
    Media {
        original_chars: usize,
        header_b64: Box<str>,
        meta: PrevalidatedMedia,
        carrier: Mutex<Option<String>>,
        raw_range: Option<(usize, usize)>,
        stream_tag: u64,
    },
}

/// Request-scoped flat table of Stage-0 precomputed text, summary, char-count, and media spans
/// indexed in O(1) by explicit `span_id` (eliminating raw pointer lookups and ABA reuse hazards).
#[derive(Debug, Default)]
pub(crate) struct PrecomputedTextStats {
    spans: Vec<Option<PrecomputedSpan>>,
    populated: bool,
}

impl PrecomputedTextStats {
    pub(crate) fn with_slot_count(count: usize) -> Self {
        let mut spans = Vec::with_capacity(count);
        spans.resize_with(count, || None);
        Self {
            spans,
            populated: false,
        }
    }

    pub(crate) fn insert_span(&mut self, span_id: u32, span: PrecomputedSpan) {
        let idx = span_id as usize;
        if idx >= self.spans.len() {
            self.spans.resize_with(idx + 1, || None);
        }
        self.spans[idx] = Some(span);
        self.populated = true;
    }

    #[inline]
    fn get_span(&self, span_id: u32) -> Option<&PrecomputedSpan> {
        self.spans.get(span_id as usize)?.as_ref()
    }

    #[inline]
    pub(crate) fn has_entries(&self) -> bool {
        self.populated
    }

    #[inline]
    pub(crate) fn get_span_chars_and_fingerprint(
        &self,
        span_id: u32,
    ) -> Option<(usize, Option<TextFingerprint>)> {
        match self.get_span(span_id)? {
            PrecomputedSpan::FullText { chars, fp, .. } => Some((*chars, *fp)),
            PrecomputedSpan::ElidedSummary { chars, fp, .. } => Some((*chars, Some(*fp))),
            PrecomputedSpan::CharCount { .. } | PrecomputedSpan::Media { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn span_raw_range(&self, span_id: u32) -> Option<(usize, usize)> {
        match self.get_span(span_id)? {
            PrecomputedSpan::ElidedSummary { raw_range, .. } => *raw_range,
            _ => None,
        }
    }

    pub(crate) fn resolve_media_stream_url(
        &self,
        raw_url: &str,
    ) -> Option<(Option<String>, usize, usize)> {
        let idx = raw_url.find(MURL_PREFIX)?;
        if idx > 0 {
            let prefix = &raw_url[..idx];
            if !prefix.starts_with("data:") || !prefix.ends_with(";base64,") {
                return None;
            }
        }
        let token = &raw_url[idx..];
        let body = token.strip_prefix(MURL_PREFIX)?;
        let (_, id_str) = body.split_once('\0')?;
        let span_id = id_str.parse::<u32>().ok()?;
        match self.get_span(span_id)? {
            PrecomputedSpan::Media {
                meta,
                raw_range: Some((start, end)),
                stream_tag,
                ..
            } if *stream_tag != 0
                && parse_span_ref(token, MURL_PREFIX, *stream_tag) == Some(span_id) =>
            {
                if idx > 0 {
                    Some((Some(raw_url[..idx].to_string()), *start, *end))
                } else if let PrevalidatedMedia::PrewrappedRawBase64 { mime, .. } = meta {
                    Some((Some(format!("data:{mime};base64,")), *start, *end))
                } else {
                    Some((None, *start, *end))
                }
            }
            _ => None,
        }
    }
    fn resolve_text_span(
        &self,
        raw: &str,
        tag: u64,
        take_owned: bool,
    ) -> Option<(ChunkBody, Option<u32>)> {
        if !raw.starts_with(TXT_PREFIX) {
            return None;
        }
        let span_id = parse_span_ref(raw, TXT_PREFIX, tag)?;
        match self.get_span(span_id)? {
            PrecomputedSpan::ElidedSummary {
                tokens,
                chars,
                fp,
                raw_range,
            } => Some((
                ChunkBody::ElidedSummary {
                    tokens: *tokens,
                    chars: *chars,
                    fp: *fp,
                },
                raw_range.map(|_| span_id),
            )),
            PrecomputedSpan::FullText { text, .. } => {
                let mut guard = text.lock().ok()?;
                let s = if take_owned {
                    guard.take()?
                } else {
                    guard.clone()?
                };
                Some((ChunkBody::Text(s), Some(span_id)))
            }
            PrecomputedSpan::CharCount { .. } | PrecomputedSpan::Media { .. } => None,
        }
    }
}

impl PrecomputedScopeLookup for PrecomputedTextStats {
    #[inline]
    fn has_lookup(&self) -> bool {
        self.populated
    }

    fn resolve_text_owned(&self, raw: String, tag: u64) -> (ChunkBody, Option<u32>) {
        self.resolve_text_span(&raw, tag, true)
            .unwrap_or((ChunkBody::Text(raw), None))
    }

    fn resolve_text_borrowed(&self, raw: &str, tag: u64) -> (ChunkBody, Option<u32>) {
        self.resolve_text_span(raw, tag, false)
            .unwrap_or_else(|| (ChunkBody::Text(raw.to_string()), None))
    }

    #[inline]
    fn span_tokens(&self, span_id: u32) -> Option<u64> {
        match self.get_span(span_id)? {
            PrecomputedSpan::FullText { tokens, .. } => *tokens,
            PrecomputedSpan::ElidedSummary { tokens, .. } => Some(*tokens),
            PrecomputedSpan::CharCount { .. } | PrecomputedSpan::Media { .. } => None,
        }
    }

    fn precomputed_chars(&self, raw: &str, tag: u64) -> Option<usize> {
        if !raw.starts_with(ELIDE_PREFIX) {
            return None;
        }
        if let Some(id) = parse_span_ref(raw, CHR_PREFIX, tag)
            && let Some(PrecomputedSpan::CharCount { chars }) = self.get_span(id)
        {
            return Some(*chars);
        }
        if let Some(id) = parse_span_ref(raw, MED_PREFIX, tag)
            && let Some(PrecomputedSpan::Media { original_chars, .. }) = self.get_span(id)
        {
            return Some(*original_chars);
        }
        if let Some(id) = parse_span_ref(raw, TXT_PREFIX, tag) {
            return match self.get_span(id)? {
                PrecomputedSpan::FullText { chars, .. }
                | PrecomputedSpan::ElidedSummary { chars, .. } => Some(*chars),
                PrecomputedSpan::CharCount { .. } | PrecomputedSpan::Media { .. } => None,
            };
        }
        None
    }

    fn media_span_meta(&self, raw: &str, tag: u64) -> Option<(u32, &PrevalidatedMedia, &str)> {
        let trimmed = raw.trim();
        if !trimmed.starts_with(MED_PREFIX) {
            return None;
        }
        let span_id = parse_span_ref(trimmed, MED_PREFIX, tag)?;
        match self.get_span(span_id)? {
            PrecomputedSpan::Media {
                meta, header_b64, ..
            } => Some((span_id, meta, header_b64)),
            _ => None,
        }
    }

    fn take_media_carrier(&self, span_id: u32) -> Option<String> {
        match self.get_span(span_id)? {
            PrecomputedSpan::Media { carrier, .. } => carrier.lock().ok()?.take(),
            _ => None,
        }
    }

    fn clone_media_carrier(&self, span_id: u32) -> Option<String> {
        match self.get_span(span_id)? {
            PrecomputedSpan::Media { carrier, .. } => carrier.lock().ok()?.clone(),
            _ => None,
        }
    }
}

/// Classification policy for a deferred raw JSON span inside recognized media payload positions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SafeMediaPolicy {
    /// Not a recognized single-reference media payload field; preserve verbatim on invalid Data-URIs.
    #[default]
    Untrusted,
    /// Known plain-text `"data"` payload (e.g. Anthropic `document` text or `redacted_thinking`)
    /// that must bypass raw Base64 media elision and be decoded as normal text.
    PlainText,
    /// Recognized media payload field eligible for corrupt-`data:` token elision and span-indexed prevalidation.
    CorruptElidable,
    /// Recognized raw Base64 media field eligible for corrupt-`data:` elision and parallel
    /// `Full`-mode `data:{mime};base64,{trimmed}` pre-wrapping on sub-2MiB payloads.
    PrewrapRawBase64 {
        explicit_mime: Option<&'static str>,
        sniff_image_magic: bool,
    },
}

impl SafeMediaPolicy {
    #[inline]
    pub(super) const fn allow_corrupt_elide(self) -> bool {
        !matches!(self, Self::Untrusted | Self::PlainText)
    }
}

pub(super) enum DeferredSpan {
    Raw {
        start: usize,
        end: usize,
        in_media_key: bool,
    },
    EscapedLiteral(String),
}

impl DeferredSpan {
    #[inline]
    pub(super) const fn as_raw_slice(&self, media_policy: SafeMediaPolicy) -> Option<RawSpanSlice> {
        match *self {
            Self::Raw {
                start,
                end,
                in_media_key,
            } => Some(RawSpanSlice {
                start,
                end,
                in_media_key,
                media_policy,
            }),
            Self::EscapedLiteral(_) => None,
        }
    }
}

/// Protocol-verified text decoding target for a surviving single-reference deferred raw JSON span.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SpanTargetKind {
    /// Unclassified or multi-part JSON string decoded directly into the DOM without tracking.
    #[default]
    Untracked,
    /// Single-text message/tool-output leaf tracked by `span_id` for zero-rework BPE and hashing.
    TrackedFullText,
    /// `SummaryOnly` verbatim-elidable leaf (emits `ElidedSummary` without retaining heap text).
    VerbatimSummaryElidable { require_no_lt: bool },
    /// Opaque char-count-only field (`redacted_thinking.data`, `thoughtSignature`).
    OpaqueCharCount,
}

/// Optional borrowed `(TokenCache, TokenizerCacheId)` passed into Stage-0 inline BPE paths.
pub(crate) type InlineTokenCache<'a> = Option<(&'a TokenCache, TokenizerCacheId)>;

/// Shared immutable environment for parallel deferred-span decoding and elision.
#[derive(Clone, Copy)]
pub(crate) struct SpanResolveEnv<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) tag: u64,
    pub(crate) max_threads: usize,
    pub(crate) executor: &'a dyn ParallelExecutor,
    pub(crate) inline_bpe: Option<&'a O200kTokenizer>,
    pub(crate) inline_token_cache: InlineTokenCache<'a>,
    pub(crate) summary_only: bool,
    pub(crate) stream_full_spans: bool,
    pub(crate) protocols: &'a ProtocolRegistry,
    pub(crate) request_endpoint: Option<&'a str>,
    pub(crate) capability: Option<&'a str>,
}

/// Byte bounds and media-key context of a single deferred raw JSON string span.
#[derive(Clone, Copy)]
pub(super) struct RawSpanSlice {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) in_media_key: bool,
    pub(super) media_policy: SafeMediaPolicy,
}

impl RawSpanSlice {
    pub(super) fn finish_decoded_text(
        self,
        decoded: String,
        has_escapes: bool,
        tok: Option<u64>,
        chars: usize,
        fp: Option<TextFingerprint>,
        tracked: bool,
    ) -> DecodedSpanPayload {
        if self.in_media_key && has_escapes && decoded.trim_start().starts_with(ELIDE_PREFIX) {
            return DecodedSpanPayload::UntrackedText("\0".to_string());
        }
        if tracked {
            DecodedSpanPayload::TrackedText {
                text: decoded,
                tokens: tok,
                chars,
                fp,
            }
        } else {
            DecodedSpanPayload::UntrackedText(decoded)
        }
    }
}

/// Typed outcome produced by resolving a single deferred raw JSON span.
pub(super) enum DecodedSpanPayload {
    UntrackedText(String),
    TrackedText {
        text: String,
        tokens: Option<u64>,
        chars: usize,
        fp: Option<TextFingerprint>,
    },
    ElidedSummary {
        tokens: u64,
        chars: usize,
        fp: TextFingerprint,
    },
    CharCountOnly {
        chars: usize,
    },
    ElidedMedia(String),
    PrevalidatedMedia {
        original_chars: usize,
        header_b64: Box<str>,
        meta: PrevalidatedMedia,
        carrier: String,
    },
    StreamedMedia {
        original_chars: usize,
        header_b64: Box<str>,
        meta: PrevalidatedMedia,
        trimmed_range: (usize, usize),
    },
}
