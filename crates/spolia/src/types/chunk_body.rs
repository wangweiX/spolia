//! Typed chunk text payload (`ChunkBody`), compact bitflags (`ChunkFlags`), out-of-line cold
//! metadata (`ExtractedChunkCold`), and zero-allocation content fingerprint (`TextFingerprint`).
//!
//! Replaces in-band text elision sentinels and inline cold provenance fields on
//! [`crate::types::ExtractedChunk`] with compact, strongly typed value objects.

/// Zero-allocation content identity, ASCII scalar count, and head/tail error signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextFingerprint {
    /// Lowercase ASCII hex encoding of the first 8 SHA-256 bytes (16 hex characters).
    pub hash16: [u8; 16],
    /// Count of ASCII scalar bytes (`< 0x80`) in the text.
    pub ascii_chars: usize,
    /// True when the bounded head/tail window matched tool-error heuristics.
    pub error_hint: bool,
}

impl TextFingerprint {
    /// Converts the 16-byte ASCII hex prefix into an owned [`String`].
    #[must_use]
    pub fn hash16_string(self) -> String {
        self.hash16.into_iter().map(char::from).collect()
    }

    /// Parses a 16-character lowercase ASCII hex digest prefix.
    #[must_use]
    pub fn parse_hash16(raw: &str) -> Option<[u8; 16]> {
        let bytes = raw.as_bytes();
        if bytes.len() != 16 || !bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        let mut out = [0u8; 16];
        out.copy_from_slice(bytes);
        Some(out)
    }
}

/// Text payload or zero-allocation `SummaryOnly` summary attached to an [`crate::types::ExtractedChunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkBody {
    /// Materialized UTF-8 text payload.
    Text(String),
    /// Zero-allocation `SummaryOnly` elided payload carrying exact precomputed BPE tokens,
    /// Unicode scalar count, and locale-neutral SHA-256 content fingerprint.
    ElidedSummary {
        /// Precomputed raw BPE token count of the elided text.
        tokens: u64,
        /// Exact Unicode scalar value (`char`) count of the elided text.
        chars: usize,
        /// Precomputed SHA-256 hex16, ASCII count, and head/tail error hint.
        fp: TextFingerprint,
    },
}

impl Default for ChunkBody {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

impl From<String> for ChunkBody {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for ChunkBody {
    fn from(text: &str) -> Self {
        Self::Text(text.to_string())
    }
}

impl PartialEq<str> for ChunkBody {
    fn eq(&self, other: &str) -> bool {
        matches!(self, Self::Text(s) if s == other)
    }
}

impl PartialEq<&str> for ChunkBody {
    fn eq(&self, other: &&str) -> bool {
        matches!(self, Self::Text(s) if s == *other)
    }
}

impl ChunkBody {
    /// Returns the materialized UTF-8 text slice, or `""` when [`Self::ElidedSummary`].
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Text(s) => s.as_str(),
            Self::ElidedSummary { .. } => "",
        }
    }

    /// Returns `Some(&str)` for [`Self::Text`] and `None` for [`Self::ElidedSummary`].
    #[inline]
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::ElidedSummary { .. } => None,
        }
    }

    /// Consumes the body, moving the owned [`String`] for [`Self::Text`] or returning `""` when elided.
    #[inline]
    #[must_use]
    pub fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::ElidedSummary { .. } => String::new(),
        }
    }

    /// Returns true when this body holds a `SummaryOnly` precomputed summary without retained text.
    #[inline]
    #[must_use]
    pub const fn is_elided(&self) -> bool {
        matches!(self, Self::ElidedSummary { .. })
    }

    /// Returns the byte length of materialized text (`0` when elided).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_str().len()
    }

    /// Returns true when the body contains zero characters (empty text or zero-char elided summary).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Text(s) => s.is_empty(),
            Self::ElidedSummary { chars, .. } => *chars == 0,
        }
    }

    /// Returns true when the body is blank whitespace (`false` for non-empty elided summaries).
    #[inline]
    #[must_use]
    pub fn is_blank(&self) -> bool {
        match self {
            Self::Text(s) => s.trim().is_empty(),
            Self::ElidedSummary { chars, .. } => *chars == 0,
        }
    }

    /// Returns true when materialized text contains `pat` (`false` when elided).
    #[inline]
    #[must_use]
    pub fn contains(&self, pat: &str) -> bool {
        self.as_str().contains(pat)
    }
}

/// Explicit prompt-cache breakpoint metadata attached to an [`crate::types::ExtractedChunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkCacheBreakpoint {
    /// Normalized cache control type (e.g. `"ephemeral"`).
    pub kind: String,
    /// Optional declared cache retention TTL (e.g. `"5m"`, `"1h"`).
    pub ttl: Option<String>,
}

/// Compact 1-byte bitflag set for profiler provenance markers on [`crate::types::ExtractedChunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ChunkFlags(u8);

impl ChunkFlags {
    /// Empty flag set with no profiler bits enabled.
    pub const EMPTY: Self = Self(0);
    /// Synthetic `held_history` or `upstream_injection` chunk excluded from calibration factor.
    pub const SYNTHETIC: Self = Self(1 << 0);
    /// Assistant reasoning or thinking summary chunk.
    pub const REASONING: Self = Self(1 << 1);
    /// Context compaction chunk (wire-native or harness archive).
    pub const COMPACTION: Self = Self(1 << 2);
    /// Chunk produced by a harness [`crate::registry::harness_templates::DynamicBoundaryTemplate`].
    pub const DYNAMIC_BOUNDARY: Self = Self(1 << 3);
    /// Logical tool execution output chunk (including primary promoted reads).
    pub const TOOL_RESULT_ORIGIN: Self = Self(1 << 4);
    /// First chunk of a real top-level user turn (excluding pure tool-response carriers).
    pub const STARTS_USER_TURN: Self = Self(1 << 5);

    /// Returns true when no flags are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns true when all bits in `other` are set on `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the bitwise union of `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Enables all bits in `other`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Sets or clears all bits in `other` according to `enabled`.
    #[inline]
    pub fn set(&mut self, other: Self, enabled: bool) {
        if enabled {
            self.0 |= other.0;
        } else {
            self.0 &= !other.0;
        }
    }
}

/// Out-of-line cold harness, file-provenance, hash-override, and cache-breakpoint metadata
/// attached to an [`crate::types::ExtractedChunk`] behind `Option<Box<ExtractedChunkCold>>`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExtractedChunkCold {
    /// Declarative harness rule identifier that produced this chunk, if any.
    pub rule_id: Option<String>,
    /// High-confidence agent harness identifier attributed to this chunk, if any.
    pub harness: Option<String>,
    /// Outer recursive container harnesses preserved for `meta.detected_harnesses`.
    pub outer_harnesses: Vec<String>,
    /// Normalized canonical workspace file path for `repeated_file_read` detection.
    pub canonical_path: Option<String>,
    /// Optional locale-neutral hash source overriding `content` for synthetic localized chunks.
    pub hash_override: Option<String>,
    /// Optional explicit prompt-cache breakpoint marker declared on this chunk (e.g. Anthropic `cache_control`).
    pub cache_breakpoint: Option<ChunkCacheBreakpoint>,
}

impl ExtractedChunkCold {
    /// Returns true when every cold field is `None` or empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rule_id.is_none()
            && self.harness.is_none()
            && self.outer_harnesses.is_empty()
            && self.canonical_path.is_none()
            && self.hash_override.is_none()
            && self.cache_breakpoint.is_none()
    }

    /// Boxes `self` only when at least one cold field is populated, preserving canonical `None`.
    #[inline]
    #[must_use]
    pub fn into_boxed_opt(self) -> Option<Box<Self>> {
        (!self.is_empty()).then(|| Box::new(self))
    }

    /// Boxes cold metadata populated solely with `hash_override`.
    #[inline]
    #[must_use]
    pub fn from_hash_override(ov: String) -> Option<Box<Self>> {
        Some(Box::new(Self {
            hash_override: Some(ov),
            ..Self::default()
        }))
    }

    /// Boxes cold metadata populated solely with `cache_breakpoint`, or `None` when absent.
    #[inline]
    #[must_use]
    pub fn from_cache_breakpoint(bp: Option<ChunkCacheBreakpoint>) -> Option<Box<Self>> {
        bp.map(|cache_breakpoint| {
            Box::new(Self {
                cache_breakpoint: Some(cache_breakpoint),
                ..Self::default()
            })
        })
    }
}

impl crate::types::ExtractedChunk {
    /// Returns the text-only raw token weight excluding attached multimodal weights.
    #[must_use]
    pub const fn text_raw_tokens(&self) -> u64 {
        self.raw_tokens
            .saturating_sub(self.modality_weights.total())
    }

    /// Returns the declarative harness rule identifier attached to this chunk, if any.
    #[inline]
    #[must_use]
    pub fn rule_id(&self) -> Option<&str> {
        self.cold.as_deref().and_then(|c| c.rule_id.as_deref())
    }

    /// Returns the attributed agent harness identifier for this chunk, if any.
    #[inline]
    #[must_use]
    pub fn harness(&self) -> Option<&str> {
        self.cold.as_deref().and_then(|c| c.harness.as_deref())
    }

    /// Returns outer recursive container harness identifiers attached to this chunk.
    #[inline]
    #[must_use]
    pub fn outer_harnesses(&self) -> &[String] {
        self.cold
            .as_deref()
            .map_or(&[], |c| c.outer_harnesses.as_slice())
    }

    /// Returns the normalized canonical workspace file path for this chunk, if any.
    #[inline]
    #[must_use]
    pub fn canonical_path(&self) -> Option<&str> {
        self.cold
            .as_deref()
            .and_then(|c| c.canonical_path.as_deref())
    }

    /// Returns the optional locale-neutral hash source overriding `content`.
    #[inline]
    #[must_use]
    pub fn hash_override(&self) -> Option<&str> {
        self.cold
            .as_deref()
            .and_then(|c| c.hash_override.as_deref())
    }

    /// Returns the optional explicit prompt-cache breakpoint marker declared on this chunk.
    #[inline]
    #[must_use]
    pub fn cache_breakpoint(&self) -> Option<&ChunkCacheBreakpoint> {
        self.cold
            .as_deref()
            .and_then(|c| c.cache_breakpoint.as_ref())
    }

    #[inline]
    fn normalize_cold(&mut self) {
        if self
            .cold
            .as_deref()
            .is_some_and(ExtractedChunkCold::is_empty)
        {
            self.cold = None;
        }
    }

    /// Sets or clears the explicit prompt-cache breakpoint marker while keeping `cold` canonical.
    pub fn set_cache_breakpoint(&mut self, bp: Option<ChunkCacheBreakpoint>) {
        if let Some(bp) = bp {
            self.cold
                .get_or_insert_with(Default::default)
                .cache_breakpoint = Some(bp);
        } else if let Some(cold) = self.cold.as_deref_mut() {
            cold.cache_breakpoint = None;
            self.normalize_cold();
        }
    }

    /// Sets or clears the locale-neutral hash source override while keeping `cold` canonical.
    pub fn set_hash_override(&mut self, ov: Option<String>) {
        if let Some(ov) = ov {
            self.cold.get_or_insert_with(Default::default).hash_override = Some(ov);
        } else if let Some(cold) = self.cold.as_deref_mut() {
            cold.hash_override = None;
            self.normalize_cold();
        }
    }

    /// Returns true for synthetic `held_history` and `upstream_injection` chunks.
    #[inline]
    #[must_use]
    pub const fn is_synthetic(&self) -> bool {
        self.flags.contains(ChunkFlags::SYNTHETIC)
    }

    /// Returns true for assistant reasoning/thinking summary chunks.
    #[inline]
    #[must_use]
    pub const fn is_reasoning(&self) -> bool {
        self.flags.contains(ChunkFlags::REASONING)
    }

    /// Returns true for context compaction chunks.
    #[inline]
    #[must_use]
    pub const fn is_compaction(&self) -> bool {
        self.flags.contains(ChunkFlags::COMPACTION)
    }

    /// Returns true when produced by a harness dynamic boundary rule.
    #[inline]
    #[must_use]
    pub const fn is_dynamic_boundary(&self) -> bool {
        self.flags.contains(ChunkFlags::DYNAMIC_BOUNDARY)
    }

    /// Returns true when this chunk represents a logical tool execution output.
    #[inline]
    #[must_use]
    pub const fn is_tool_result_origin(&self) -> bool {
        self.flags.contains(ChunkFlags::TOOL_RESULT_ORIGIN)
    }

    /// Returns true on the first chunk of a real top-level user turn.
    #[inline]
    #[must_use]
    pub const fn starts_user_turn(&self) -> bool {
        self.flags.contains(ChunkFlags::STARTS_USER_TURN)
    }

    /// Sets or clears [`ChunkFlags::STARTS_USER_TURN`].
    #[inline]
    pub fn set_starts_user_turn(&mut self, enabled: bool) {
        self.flags.set(ChunkFlags::STARTS_USER_TURN, enabled);
    }
}
