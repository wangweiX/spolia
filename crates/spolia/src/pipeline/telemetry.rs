//! Unified per-chunk prefix-cache slices and Stage 4-6 diagnostic telemetry records.
//!
//! Replaces parallel per-chunk vectors across calibration, aggregation, and Agent Profiler
//! insight passes with a single coherent [`ChunkTelemetry`] record per prompt chunk.

use crate::types::{
    CacheStatus, CalibratedChunkTokens, ChunkCacheBreakpoint, ContextCategory, OriginRole,
};

/// Prefix-cache token offset, hit token share, and cache status for a single prompt chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChunkCacheSlice {
    pub(crate) token_offset: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) status: CacheStatus,
}

/// Assigns cumulative `token_offset`, exact `cached_tokens`, and `CacheStatus` along prompt order.
#[must_use]
pub(crate) fn attribute_prefix_cache_slices(
    calibrated: &[CalibratedChunkTokens],
    cache_read_tokens: u64,
) -> Vec<ChunkCacheSlice> {
    let mut slices = Vec::with_capacity(calibrated.len());
    let mut cursor = 0u64;
    for cal in calibrated {
        let token_offset = cursor;
        let end = cursor.saturating_add(cal.total);
        let cached_tokens = if cache_read_tokens <= cursor {
            0
        } else {
            (cache_read_tokens - cursor).min(cal.total)
        };
        let status = if cache_read_tokens == 0 || cursor >= cache_read_tokens {
            CacheStatus::Miss
        } else if end <= cache_read_tokens {
            CacheStatus::Hit
        } else {
            CacheStatus::Partial
        };
        slices.push(ChunkCacheSlice {
            token_offset,
            cached_tokens,
            status,
        });
        cursor = end;
    }
    slices
}

/// Combines constituent chunk [`CacheStatus`] values for a merged [`crate::types::AnalysisItem`].
#[must_use]
pub(crate) fn combine_cache_statuses(
    statuses: impl IntoIterator<Item = CacheStatus>,
) -> CacheStatus {
    let mut saw_hit = false;
    let mut saw_miss = false;
    let mut saw_partial = false;
    for st in statuses {
        match st {
            CacheStatus::Hit => saw_hit = true,
            CacheStatus::Miss => saw_miss = true,
            CacheStatus::Partial => saw_partial = true,
        }
    }
    if saw_hit && !saw_miss && !saw_partial {
        CacheStatus::Hit
    } else if saw_miss && !saw_hit && !saw_partial {
        CacheStatus::Miss
    } else {
        CacheStatus::Partial
    }
}

/// Unified per-chunk calibrated, prefix-cache, aggregation, and profiler telemetry record.
#[derive(Debug, Clone)]
pub(crate) struct ChunkTelemetry {
    pub(crate) category: ContextCategory,
    pub(crate) order_index: usize,
    pub(crate) unit_count: usize,
    pub(crate) origin_role: Option<OriginRole>,
    pub(crate) tool_name: Option<String>,
    pub(crate) canonical_path: Option<String>,
    pub(crate) is_leading_prefix: bool,
    pub(crate) is_synthetic: bool,
    pub(crate) is_reasoning: bool,
    pub(crate) is_compaction: bool,
    pub(crate) is_tool_result_origin: bool,
    pub(crate) starts_user_turn: bool,
    pub(crate) cache_breakpoint: Option<ChunkCacheBreakpoint>,
    pub(crate) calibrated: CalibratedChunkTokens,
    pub(crate) cache: ChunkCacheSlice,
    pub(crate) item_id: String,
    pub(crate) content_hash: String,
    pub(crate) char_count: usize,
    pub(crate) is_error: bool,
}
