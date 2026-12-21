//! Chunk modality token weights, calibration pairs, tool group metadata, and media slot counters.
//!
//! Pure zero-dependency value types supporting [`crate::types::ExtractedChunk`] and protocol
//! extraction pipelines.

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

/// Calibrated total and multimodal token attribution for a single [`crate::types::ExtractedChunk`].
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
