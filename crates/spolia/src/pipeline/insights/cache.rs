//! Prefix-cache stability, headroom, break offset, and volatile signal diagnostics.
//!
//! Scans bounded 32 KiB prefixes of non-synthetic leading prefix chunks for high-confidence
//! cache-busting patterns (`iso_timestamp`, `current_date_line`, `uuid_v4`, `dynamic_context_boundary`).

use std::sync::LazyLock;

use regex::Regex;
use rustc_hash::FxHashSet;

use crate::pipeline::telemetry::ChunkTelemetry;
use crate::types::json_util::compile_static_regex;
use crate::types::{
    CacheBreakpoint, CacheInsights, ChunkBody, ExtractedChunk, VolatilePrefixSignal,
    VolatileSignalKind,
};

const VOLATILE_SCAN_BYTES: usize = 32 * 1024;
const SAMPLE_MAX_CHARS: usize = 64;

/// Detects ISO-8601 date/time timestamps in leading prefix chunks.
pub(crate) static ISO_TIMESTAMP_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b",
    )
});

/// Detects explicit `Current date:` / `Current time:` lines in leading prefix chunks.
pub(crate) static CURRENT_DATE_LINE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?m)^[ \t]*Current (?:date|time):[^\r\n]*"));

/// Detects version-4 UUID literals in leading prefix chunks.
pub(crate) static UUID_V4_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    )
});

/// Pre-aggregation volatile prefix signal tied to its originating chunk index.
#[derive(Debug, Clone)]
pub(crate) struct RawVolatileSignal {
    pub(crate) chunk_idx: usize,
    pub(crate) kind: VolatileSignalKind,
    pub(crate) sample: String,
}

fn bounded_prefix_str(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn truncate_sample(raw: &str) -> String {
    raw.trim().chars().take(SAMPLE_MAX_CHARS).collect()
}

/// Scans leading non-synthetic prefix chunks (at most 32 KiB each) for volatile cache-busting signals.
pub(crate) fn scan_leading_prefix_signals(chunks: &[ExtractedChunk]) -> Vec<RawVolatileSignal> {
    let mut out = Vec::new();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        if !chunk.is_leading_prefix || chunk.is_synthetic() {
            continue;
        }
        let ChunkBody::Text(ref text) = chunk.content else {
            continue;
        };
        let window = bounded_prefix_str(text, VOLATILE_SCAN_BYTES);
        if let Some(m) = ISO_TIMESTAMP_RE.find(window) {
            out.push(RawVolatileSignal {
                chunk_idx,
                kind: VolatileSignalKind::IsoTimestamp,
                sample: truncate_sample(m.as_str()),
            });
        }
        if let Some(m) = CURRENT_DATE_LINE_RE.find(window) {
            out.push(RawVolatileSignal {
                chunk_idx,
                kind: VolatileSignalKind::CurrentDateLine,
                sample: truncate_sample(m.as_str()),
            });
        }
        if let Some(m) = UUID_V4_RE.find(window) {
            out.push(RawVolatileSignal {
                chunk_idx,
                kind: VolatileSignalKind::UuidV4,
                sample: truncate_sample(m.as_str()),
            });
        }
        if chunk.is_dynamic_boundary() {
            let sample = window
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map_or_else(String::new, truncate_sample);
            out.push(RawVolatileSignal {
                chunk_idx,
                kind: VolatileSignalKind::DynamicContextBoundary,
                sample,
            });
        }
    }
    out
}

/// Builds the [`CacheInsights`] diagnostic panel.
pub(crate) fn build_cache_insights(
    telemetry: &[ChunkTelemetry],
    raw_signals: Vec<RawVolatileSignal>,
    prompt_tokens: u64,
    cache_read_tokens: u64,
) -> CacheInsights {
    let mut static_prefix_tokens = 0u64;
    for chunk in telemetry {
        if !chunk.is_leading_prefix {
            break;
        }
        if !chunk.is_synthetic {
            static_prefix_tokens = static_prefix_tokens.saturating_add(chunk.calibrated.total);
        }
    }
    let cacheable_headroom_tokens = static_prefix_tokens.saturating_sub(cache_read_tokens);

    let (prefix_break_token_offset, prefix_break_item_id) = if cache_read_tokens > 0
        && cache_read_tokens < prompt_tokens
    {
        let break_chunk = telemetry
            .iter()
            .find(|c| {
                c.calibrated.total > 0
                    && c.cache.token_offset.saturating_add(c.calibrated.total) > cache_read_tokens
            })
            .or_else(|| {
                telemetry
                    .iter()
                    .find(|c| c.cache.token_offset >= cache_read_tokens)
            });
        let break_item_id = break_chunk
            .map(|c| &c.item_id)
            .filter(|id| !id.is_empty())
            .cloned();
        (Some(cache_read_tokens), break_item_id)
    } else {
        (None, None)
    };

    let mut seen: FxHashSet<(String, VolatileSignalKind)> = FxHashSet::default();
    let mut volatile_prefix_signals = Vec::with_capacity(raw_signals.len());
    for sig in raw_signals {
        let Some(item_id) = telemetry
            .get(sig.chunk_idx)
            .map(|c| &c.item_id)
            .filter(|id| !id.is_empty())
        else {
            continue;
        };
        if seen.insert((item_id.clone(), sig.kind)) {
            volatile_prefix_signals.push(VolatilePrefixSignal {
                item_id: item_id.clone(),
                kind: sig.kind,
                sample: sig.sample,
            });
        }
    }

    let mut explicit_breakpoints = Vec::new();
    for chunk in telemetry {
        let Some(ref bp) = chunk.cache_breakpoint else {
            continue;
        };
        if chunk.item_id.is_empty() {
            continue;
        }
        explicit_breakpoints.push(CacheBreakpoint {
            breakpoint_index: explicit_breakpoints.len() + 1,
            item_id: chunk.item_id.clone(),
            order_index: chunk.order_index,
            prefix_tokens: chunk
                .cache
                .token_offset
                .saturating_add(chunk.calibrated.total),
            kind: bp.kind.clone(),
            ttl: bp.ttl.clone(),
            status: chunk.cache.status,
        });
    }

    CacheInsights {
        static_prefix_tokens,
        cacheable_headroom_tokens,
        prefix_break_token_offset,
        prefix_break_item_id,
        volatile_prefix_signals,
        explicit_breakpoints,
    }
}
