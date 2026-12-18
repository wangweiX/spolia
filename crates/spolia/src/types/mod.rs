//! Core domain value objects, enums, and constants for `spolia`.
//!
//! Shared across registries, wire protocol adapters, the calibration pipeline, insights, and CLI.

pub mod badge;
mod chunk_body;
mod compression;
mod hot_summary;
mod insights;
pub(crate) mod json_util;
pub(crate) mod media_scope;
mod report;
pub(crate) mod request_config;
mod wire_role;

use serde::{Deserialize, Serialize};

pub use chunk_body::{
    ChunkBody, ChunkCacheBreakpoint, ChunkFlags, ExtractedChunkCold, TextFingerprint,
};
pub use compression::{
    CompressionOptions, DEFAULT_COMPRESSION_LEVEL, MAX_COMPRESSION_LEVEL, StreamCompression,
};
pub use hot_summary::ReportHotSummary;
pub use insights::{
    AnalysisInsights, CacheBreakpoint, CacheInsights, ConversationInsights, DuplicateGroup,
    DuplicateKind, LowEfficiencyItem, McpServerStat, RedundancyInsights, RoleStat, ToolErrorStreak,
    ToolsInsights, TurnSummary, VolatilePrefixSignal, VolatileSignalKind,
};
pub use json_util::{JsonObject, count_utf8_chars};
pub(crate) use json_util::{
    count_utf8_chars_bytes, read_u32_le, read_u64_le, swar_sum_non_ascii_bytes,
};
pub use media_scope::ValidatedMediaSource;
pub use report::{
    AnalysisCategory, AnalysisInput, AnalysisItem, AnalysisItemSpan, AnalysisMeta, AnalysisReport,
    AnalysisSummary, MediaBinaryOutcome, MediaBinaryRequest, ResolvedMediaBinary,
};
pub use request_config::RequestConfig;
pub use wire_role::WireRole;

/// Current JSON output contract schema version for `spolia` reports.
pub const SCHEMA_VERSION: u32 = 1;

/// Default upper limit (256 MiB) for inbound request body UTF-8 bytes before degrading to `oversized`.
pub const MAX_ANALYZE_BODY_BYTES: usize = 256 * 1024 * 1024;

/// Default upper limit (2,000,000) for parsed JSON DOM value nodes before degrading to `oversized`.
pub const MAX_DOM_NODES: usize = 2_000_000;

/// Maximum decoded byte size (2 MiB) for inline Base64 media preview URLs kept in reports.
pub const MAX_INLINE_MEDIA_PREVIEW_BYTES: usize = 2 * 1024 * 1024;

/// Maximum supported pixel width or height (65,535) for decoded or caller-supplied image dimensions.
pub const MAX_IMAGE_DIM: u32 = 65_535;

/// Fixed per-message structural token overhead used in raw estimation.
pub const MESSAGE_OVERHEAD_TOKENS: u64 = 4;

/// Maximum character length (256 KiB) for pretty-printing compact JSON payloads.
pub const MAX_PRETTY_PRINT_JSON_CHARS: usize = 262_144;

/// Default maximum character length for preserved HTTP(S) media URLs before redacting to `None`.
pub const DEFAULT_MAX_MEDIA_URL_CHARS: usize = 2048;

/// Ordered list of all seven context anatomy categories.
pub const CATEGORY_ORDER: [ContextCategory; 7] = [
    ContextCategory::System,
    ContextCategory::Tool,
    ContextCategory::Skill,
    ContextCategory::File,
    ContextCategory::ToolCall,
    ContextCategory::ToolResult,
    ContextCategory::Message,
];

/// Ordered list of tracked multimodal usage keys.
pub const MULTIMODAL_KEYS: [&str; 4] = ["image", "audio", "video", "document"];

/// Policy controlling how external HTTP(S) media URLs are emitted in [`ExtractedMedia::url`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaUrlPolicy {
    /// Preserve HTTP(S) URLs up to `max_media_url_chars` (default).
    #[default]
    Preserve,
    /// Strip query strings (`?...`) and fragments (`#...`) before enforcing `max_media_url_chars`.
    StripQuery,
    /// Always omit HTTP(S) URLs (`url = None`) to prevent credential or pre-signed token leakage.
    Redact,
}

impl MediaUrlPolicy {
    /// Returns the canonical snake_case identifier for this media URL policy.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preserve => "preserve",
            Self::StripQuery => "strip_query",
            Self::Redact => "redact",
        }
    }
}

/// Semantic category assigned to every extracted context chunk.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextCategory {
    /// System prompt, developer instructions, and harness runtime metadata.
    System,
    /// Tool declarations, MCP toolsets, namespaces, and JSON output schemas.
    Tool,
    /// Skill catalogs, invoked skills, and `SKILL.md` files.
    Skill,
    /// Injected workspace files and files read via read/shell tools.
    File,
    /// Model-issued tool call invocations.
    ToolCall,
    /// Tool execution outputs not promoted to file/skill reads.
    ToolResult,
    /// User/assistant dialog turns, reasoning summaries, compaction, and held history.
    Message,
}

impl ContextCategory {
    /// Returns the canonical snake_case identifier for this category.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Tool => "tool",
            Self::Skill => "skill",
            Self::File => "file",
            Self::ToolCall => "tool_call",
            Self::ToolResult => "tool_result",
            Self::Message => "message",
        }
    }

    /// Returns the canonical `0..CATEGORY_ORDER.len()` array slot index for this category.
    #[inline]
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::System => 0,
            Self::Tool => 1,
            Self::Skill => 2,
            Self::File => 3,
            Self::ToolCall => 4,
            Self::ToolResult => 5,
            Self::Message => 6,
        }
    }
}

const _: () = {
    let mut i = 0;
    while i < CATEGORY_ORDER.len() {
        assert!(CATEGORY_ORDER[i].index() == i);
        i += 1;
    }
};

/// Originating wire-protocol message role for an extracted context chunk.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OriginRole {
    /// System instruction message or top-level Responses `instructions`.
    System,
    /// Developer instruction message (`role = "developer"`).
    Developer,
    /// User conversation turn or user-injected context message (`role = "user"`).
    User,
    /// Assistant reply, reasoning summary, or model-issued tool call (`role = "assistant"`).
    Assistant,
    /// Tool execution output message (`role = "tool"` or Responses tool output item).
    Tool,
}

impl OriginRole {
    /// Canonical ordering used when emitting `insights.conversation.role_stats`.
    pub const CANONICAL_ORDER: [Self; 5] = [
        Self::System,
        Self::Developer,
        Self::User,
        Self::Assistant,
        Self::Tool,
    ];

    /// Maps a wire role string to an [`OriginRole`], if recognized.
    #[must_use]
    pub fn from_wire_role(role: &str) -> Option<Self> {
        WireRole::parse(role).origin_role()
    }

    /// Returns the canonical snake_case identifier for this origin role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Controls whether [`AnalysisReport`] materializes full item bodies and inline media previews
/// or runs in zero-content-allocation summary telemetry mode.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisDetail {
    /// Full context anatomy report including `AnalysisItem::content` and `<= 2 MiB` inline Data-URI previews.
    #[default]
    Full,
    /// Zero-content-allocation telemetry mode preserving exact token, category, `char_count`,
    /// `content_hash`, prefix-cache attribution, tool-call linkage, insights, and media slot
    /// metadata while omitting `AnalysisItem::content` (`""`) and inline Base64 preview URLs (`None`).
    SummaryOnly,
}

impl AnalysisDetail {
    /// Returns the canonical snake_case identifier for this detail mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::SummaryOnly => "summary_only",
        }
    }
}

/// Token accounting mode describing how report totals were produced.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountingMode {
    /// Calibrated with Hamilton largest-remainder to match upstream billed prompt tokens.
    Calibrated,
    /// Estimated locally via the configured tokenizer without upstream prompt token calibration.
    Estimated,
    /// Request body was absent or blank.
    PayloadMissing,
    /// Request body was truncated, invalid UTF-8, contained unescaped control bytes or invalid
    /// JSON escapes, exceeded maximum nesting depth, or failed RFC 8259 syntax validation.
    Truncated,
    /// Request body exceeded `max_body_bytes` or `max_dom_nodes`, or was explicitly flagged oversized.
    Oversized,
    /// Request capability or wire payload is non-dialog and unsupported.
    Unsupported,
}

impl CountingMode {
    /// Returns the canonical snake_case identifier for this counting mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calibrated => "calibrated",
            Self::Estimated => "estimated",
            Self::PayloadMissing => "payload_missing",
            Self::Truncated => "truncated",
            Self::Oversized => "oversized",
            Self::Unsupported => "unsupported",
        }
    }
}

/// Context window utilization health tier.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthStatus {
    /// Window utilization strictly below 60%.
    Healthy,
    /// Window utilization at least 60% and strictly below 85%.
    Warning,
    /// Window utilization at least 85%.
    Critical,
}

impl HealthStatus {
    /// Returns the canonical snake_case identifier for this health tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }
}

/// Prefix-cache attribution status for a context item or span.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheStatus {
    /// Entire item or span falls within the cached prefix range.
    Hit,
    /// Item straddles the cached prefix boundary or merges mixed hit/miss chunks.
    Partial,
    /// Item or span lies beyond the cached prefix boundary (or no cache hit occurred).
    Miss,
}

impl CacheStatus {
    /// Returns the canonical snake_case identifier for this prefix-cache status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Partial => "partial",
            Self::Miss => "miss",
        }
    }
}

/// Supported multimodal attachment media kind.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaType {
    /// Raster image attachment.
    Image,
    /// Audio clip attachment.
    Audio,
    /// Video clip or frame sequence attachment.
    Video,
    /// Inline or external binary document attachment (e.g. `application/pdf`).
    Document,
}

impl MediaType {
    /// Returns the canonical snake_case identifier for this media kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Document => "document",
        }
    }
}

/// Outcome status when extracting a single inline media binary by slot index.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaBinaryStatus {
    /// Target inline media slot was located and Base64-decoded cleanly.
    Ok,
    /// Target slot was negative or out of bounds.
    NotFound,
    /// Request body was missing or blank.
    PayloadMissing,
    /// Request body was truncated, invalid UTF-8, malformed JSON/escapes/controls, or exceeded nesting depth.
    Truncated,
    /// Request body exceeded `max_body_bytes` or `max_dom_nodes`.
    Oversized,
    /// Request payload did not match any registered dialog protocol.
    Unsupported,
    /// Target slot contained malformed Base64 data.
    Corrupted,
}

impl MediaBinaryStatus {
    /// Returns the canonical snake_case identifier for this extraction outcome status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::NotFound => "not_found",
            Self::PayloadMissing => "payload_missing",
            Self::Truncated => "truncated",
            Self::Oversized => "oversized",
            Self::Unsupported => "unsupported",
            Self::Corrupted => "corrupted",
        }
    }
}

/// Checks in O(1) whether a UTF-8 string exceeds `limit` bytes.
#[must_use]
pub const fn exceeds_utf8_byte_limit(text: &str, limit: usize) -> bool {
    text.len() > limit
}

/// Estimated non-text modality token weights attached to a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModalityWeights {
    /// Estimated image vision tokens.
    pub image: u64,
    /// Estimated audio tokens.
    pub audio: u64,
    /// Estimated video tokens.
    pub video: u64,
    /// Estimated document attachment tokens.
    pub document: u64,
    /// True when at least one image fell back to unmeasured detail heuristics.
    pub unmeasured_image: bool,
    /// True when at least one video fell back to unmeasured heuristics.
    pub unmeasured_video: bool,
}

impl ModalityWeights {
    /// Returns the sum of all modality token weights.
    #[must_use]
    pub const fn total(self) -> u64 {
        self.image
            .saturating_add(self.audio)
            .saturating_add(self.video)
            .saturating_add(self.document)
    }

    /// Returns the weight associated with a named modality (`image`, `audio`, `video`, `document`).
    #[must_use]
    pub fn weight_of(self, modality: &str) -> u64 {
        match modality {
            "image" => self.image,
            "audio" => self.audio,
            "video" => self.video,
            "document" => self.document,
            _ => 0,
        }
    }
}

/// Calibrated total and multimodal token attribution for a single [`ExtractedChunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CalibratedChunkTokens {
    /// Total calibrated tokens for the chunk (`text() + media`).
    pub total: u64,
    /// Calibrated multimodal tokens for the chunk (always `<= total`).
    pub media: u64,
}

impl CalibratedChunkTokens {
    /// Returns calibrated text-only tokens (`total - media`).
    #[must_use]
    pub const fn text(self) -> u64 {
        self.total.saturating_sub(self.media)
    }
}

/// Structured metadata for declared tools emitted into a single `tool` chunk.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeclaredToolGroup {
    /// Index of the emitted `tool` chunk in the protocol payload's `chunks` slice.
    pub chunk_idx: usize,
    /// Optional MCP server namespace shared by tools in this group (e.g. `"jira"`).
    pub mcp_server: Option<String>,
    /// Declared tool names belonging to this chunk (excluding structured output `schema` items).
    pub tool_names: Vec<String>,
}

/// Metadata for a single media attachment referenced in a context item.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedMedia {
    /// Media kind (`image`, `audio`, `video`, or `document`).
    #[serde(rename = "type")]
    pub media_type: MediaType,
    /// Renderable HTTP(S) URL or `<= 2 MiB` Data-URI preview (`None` when omitted, redacted, or oversized).
    pub url: Option<String>,
    /// Validated whitelisted MIME type for inline binary attachments.
    pub mime_type: Option<String>,
    /// Optional vision detail level (`low`, `high`, `auto`, `original`).
    pub detail: Option<String>,
    /// Estimated decoded byte size for inline binary attachments.
    pub size_bytes: Option<usize>,
    /// Stable 0-based inline media slot index matching binary extraction.
    pub slot: Option<usize>,
}

impl ExtractedMedia {
    /// Creates an empty [`ExtractedMedia`] descriptor for `media_type` (for custom protocol authors).
    #[must_use]
    pub const fn new(media_type: MediaType) -> Self {
        Self {
            media_type,
            url: None,
            mime_type: None,
            detail: None,
            size_bytes: None,
            slot: None,
        }
    }
}

/// Monotonic inline media slot allocator scoped to a single request analysis.
#[derive(Debug, Default)]
pub struct MediaSlotCounter {
    next_slot: usize,
}

impl MediaSlotCounter {
    /// Creates a new counter starting at slot `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self { next_slot: 0 }
    }

    /// Allocates and returns the next 0-based inline media slot.
    pub fn allocate(&mut self) -> usize {
        let current = self.next_slot;
        self.next_slot += 1;
        current
    }
}

/// Intermediate semantic chunk emitted by protocol extractors before calibration and aggregation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedChunk {
    /// Assigned semantic category.
    pub category: ContextCategory,
    /// Display title.
    pub title: String,
    /// Optional secondary locator or directory subtitle.
    pub subtitle: Option<String>,
    /// Optional short badge label (`user`, `assistant`, `mcp`, `harness`, `read`, `shell`, etc.).
    pub badge: Option<String>,
    /// Extracted human-readable text payload or zero-allocation `SummaryOnly` summary.
    pub content: ChunkBody,
    /// Optional Stage-0 deferred span identifier linking verbatim text to precomputed stats.
    pub precomputed_span_id: Option<u32>,
    /// Raw estimated token weight prior to upstream calibration.
    pub raw_tokens: u64,
    /// Chronological prompt-prefix order index.
    pub order_index: usize,
    /// Optional grouping key merged under `(category, merge_key)` during aggregation.
    pub merge_key: Option<String>,
    /// Optional source locator used in merged block headers and tool name discovery.
    pub source_ref: Option<String>,
    /// Logical unit count contributed by this chunk (e.g. tools inside a namespace).
    pub unit_count: usize,
    /// Attached multimodal token weights.
    pub modality_weights: ModalityWeights,
    /// Extracted media attachments belonging to this chunk.
    pub media: Vec<ExtractedMedia>,
    /// Linked tool call identifiers connecting invocations with results/files.
    pub tool_call_ids: Vec<String>,
    /// True when this chunk belongs to the leading system/tools prefix before conversation turns.
    pub is_leading_prefix: bool,
    /// Originating wire-protocol message role (`None` for tool definitions and synthetic chunks).
    pub origin_role: Option<OriginRole>,
    /// Associated tool name for tool calls, tool results, and promoted file/skill reads.
    pub tool_name: Option<String>,
    /// Explicit wire-level tool error status (`Some(true)` failed, `Some(false)` ok, `None` inspect content).
    pub wire_error_hint: Option<bool>,
    /// Packed 1-byte bitflags for synthetic, reasoning, compaction, dynamic boundary, and turn markers.
    pub flags: ChunkFlags,
    /// Out-of-line cold harness, canonical path, hash override, and cache-breakpoint metadata.
    pub cold: Option<Box<ExtractedChunkCold>>,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<ExtractedChunk>() <= 352);

impl Default for ExtractedChunk {
    fn default() -> Self {
        Self {
            category: ContextCategory::Message,
            title: String::new(),
            subtitle: None,
            badge: None,
            content: ChunkBody::default(),
            precomputed_span_id: None,
            raw_tokens: 0,
            order_index: 0,
            merge_key: None,
            source_ref: None,
            unit_count: 1,
            modality_weights: ModalityWeights::default(),
            media: Vec::new(),
            tool_call_ids: Vec::new(),
            is_leading_prefix: false,
            origin_role: None,
            tool_name: None,
            wire_error_hint: None,
            flags: ChunkFlags::EMPTY,
            cold: None,
        }
    }
}
