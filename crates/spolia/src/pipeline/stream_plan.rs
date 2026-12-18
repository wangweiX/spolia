//! Zero-copy item content and media URL streaming plans plus JSON output capacity estimation.
//!
//! Leaf sibling inside `pipeline` decoupling bounded content accumulation, media URL sanitization,
//! and segmented raw-span stream plans from [`crate::pipeline::aggregation`] and
//! [`crate::pipeline::json_stream`].

use std::fmt::Write as _;

use crate::json_ingress::precomputed::PrecomputedTextStats;
use crate::locale::Locale;
use crate::media::source::{has_data_uri_prefix, has_http_prefix};
use crate::types::{
    AnalysisReport, CacheStatus, ChunkBody, ExtractedMedia, MediaUrlPolicy, count_utf8_chars,
};

const SHRINK_EXCESS_BYTES: usize = 4096;
const SMALL_LITERAL_COALESCE_BYTES: usize = 4096;

#[inline]
pub(crate) fn maybe_shrink_excess(buf: &mut String) {
    if buf.capacity().saturating_sub(buf.len()) > SHRINK_EXCESS_BYTES {
        buf.shrink_to_fit();
    }
}

/// Applies `SummaryOnly` Data-URI omission and HTTP(S) [`MediaUrlPolicy`] sanitization in place.
#[inline]
pub(crate) fn sanitize_output_media_urls(
    media: &mut [ExtractedMedia],
    include_content: bool,
    policy: MediaUrlPolicy,
    max_url_chars: Option<usize>,
) {
    for entry in media {
        if !include_content
            && (entry.slot.is_some() || entry.url.as_deref().is_some_and(has_data_uri_prefix))
        {
            entry.url = None;
            continue;
        }
        let Some(raw_url) = entry.url.as_deref().filter(|u| has_http_prefix(u)) else {
            continue;
        };
        if policy == MediaUrlPolicy::Redact {
            entry.url = None;
            continue;
        }
        let cut = if policy == MediaUrlPolicy::StripQuery {
            raw_url.find(['?', '#']).unwrap_or(raw_url.len())
        } else {
            raw_url.len()
        };
        let candidate = &raw_url[..cut];
        if max_url_chars.is_some_and(|limit| count_utf8_chars(candidate) > limit) {
            entry.url = None;
        } else if cut < raw_url.len() {
            entry.url = Some(candidate.to_string());
        }
    }
}

/// Writes the merged-item sub-entry separator header (`--- #N (locator · cache) ---\n`) into `buf`.
pub(crate) fn write_merged_entry_header(
    buf: &mut String,
    idx: usize,
    src_ref: Option<&str>,
    has_cache_hit: bool,
    entry_status: CacheStatus,
    locale: Locale,
) {
    let prefix = if idx > 0 { "\n\n" } else { "" };
    let _ = write!(buf, "{prefix}--- #{}", idx + 1);
    let cache_lbl = has_cache_hit.then(|| locale.cache_status_label(entry_status));
    match (src_ref, cache_lbl) {
        (Some(src), Some(lbl)) => {
            let _ = write!(buf, " ({src} · {lbl})");
        }
        (Some(src), None) => {
            let _ = write!(buf, " ({src})");
        }
        (None, Some(lbl)) => {
            let _ = write!(buf, " ({lbl})");
        }
        (None, None) => {}
    }
    buf.push_str(" ---\n");
}

/// Bounded materialized string accumulator honoring `max_content_chars` for in-memory reports.
pub(crate) struct BoundedContent {
    buf: String,
    rem: Option<usize>,
    truncated: bool,
}

impl BoundedContent {
    pub(crate) fn new(include: bool, estimated_len: usize, limit: Option<usize>) -> Self {
        let cap = if include {
            limit.map_or(estimated_len, |m| estimated_len.min(m.saturating_mul(4)))
        } else {
            0
        };
        Self {
            buf: String::with_capacity(cap),
            rem: include.then_some(limit).flatten(),
            truncated: false,
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, src: &str, known_chars: usize) {
        match self.rem {
            None => self.buf.push_str(src),
            Some(0) if !src.is_empty() => self.truncated = true,
            Some(0) => {}
            Some(left) if known_chars <= left => {
                self.buf.push_str(src);
                self.rem = Some(left - known_chars);
            }
            Some(left) => {
                if let Some((byte_idx, _)) = src.char_indices().nth(left) {
                    self.buf.push_str(&src[..byte_idx]);
                }
                self.rem = Some(0);
                self.truncated = true;
            }
        }
    }

    pub(crate) fn finish(mut self) -> (String, bool) {
        if self.truncated {
            maybe_shrink_excess(&mut self.buf);
        }
        (self.buf, self.truncated)
    }
}

/// One zero-copy raw JSON slice or literal text segment belonging to a streamed item's `content`.
#[derive(Debug)]
pub(crate) enum ContentStreamSegment {
    Literal(String),
    RawJsonSpan {
        start: usize,
        end: usize,
        max_chars: Option<usize>,
    },
}

/// Streaming source for a single [`ExtractedMedia::url`] entry.
#[derive(Debug)]
pub(crate) enum MediaUrlStreamPlan {
    Materialized,
    RawAsciiSlice {
        prefix: Option<String>,
        start: usize,
        end: usize,
    },
}

/// Lockstep streaming plan aligned 1:1 with [`AnalysisReport::items`].
#[derive(Debug, Default)]
pub(crate) struct ItemStreamPlan {
    pub(crate) content_segments: Vec<ContentStreamSegment>,
    pub(crate) media_urls: Vec<MediaUrlStreamPlan>,
}

/// Zero-concatenation segmented content accumulator honoring `max_content_chars` for JSON streaming.
pub(crate) struct BoundedStreamContent {
    segments: Vec<ContentStreamSegment>,
    rem: Option<usize>,
    truncated: bool,
}

impl BoundedStreamContent {
    pub(crate) fn new(limit: Option<usize>) -> Self {
        Self {
            segments: Vec::new(),
            rem: limit,
            truncated: false,
        }
    }

    fn push_literal_raw(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        if text.len() <= SMALL_LITERAL_COALESCE_BYTES
            && let Some(ContentStreamSegment::Literal(prev)) = self.segments.last_mut()
            && prev.len() + text.len() <= SMALL_LITERAL_COALESCE_BYTES
        {
            prev.push_str(&text);
            return;
        }
        self.segments.push(ContentStreamSegment::Literal(text));
    }

    pub(crate) fn push_literal(&mut self, mut text: String, known_chars: usize) {
        match self.rem {
            None => self.push_literal_raw(text),
            Some(0) if known_chars > 0 => self.truncated = true,
            Some(0) => {}
            Some(left) if known_chars <= left => {
                self.push_literal_raw(text);
                self.rem = Some(left - known_chars);
            }
            Some(left) => {
                if let Some((byte_idx, _)) = text.char_indices().nth(left) {
                    text.truncate(byte_idx);
                    maybe_shrink_excess(&mut text);
                }
                self.push_literal_raw(text);
                self.rem = Some(0);
                self.truncated = true;
            }
        }
    }

    pub(crate) fn push_raw_span(&mut self, start: usize, end: usize, known_chars: usize) {
        match self.rem {
            None => {
                if end > start {
                    self.segments.push(ContentStreamSegment::RawJsonSpan {
                        start,
                        end,
                        max_chars: None,
                    });
                }
            }
            Some(0) if known_chars > 0 => self.truncated = true,
            Some(0) => {}
            Some(left) if known_chars <= left => {
                if end > start {
                    self.segments.push(ContentStreamSegment::RawJsonSpan {
                        start,
                        end,
                        max_chars: None,
                    });
                }
                self.rem = Some(left - known_chars);
            }
            Some(left) => {
                if end > start {
                    self.segments.push(ContentStreamSegment::RawJsonSpan {
                        start,
                        end,
                        max_chars: Some(left),
                    });
                }
                self.rem = Some(0);
                self.truncated = true;
            }
        }
    }

    pub(crate) fn push_chunk_body(
        &mut self,
        body: ChunkBody,
        span_id: Option<u32>,
        known_chars: usize,
        precomputed: Option<&PrecomputedTextStats>,
    ) {
        match body {
            ChunkBody::Text(text) => self.push_literal(text, known_chars),
            ChunkBody::ElidedSummary { .. } => {
                if let Some((start, end)) =
                    span_id.and_then(|id| precomputed.and_then(|p| p.span_raw_range(id)))
                {
                    self.push_raw_span(start, end, known_chars);
                }
            }
        }
    }

    pub(crate) fn finish(self) -> (Vec<ContentStreamSegment>, bool) {
        (self.segments, self.truncated)
    }
}

/// Resolves Stage-0 authenticated media URL carrier tokens into zero-copy raw ASCII slices.
pub(crate) fn extract_media_stream_plans(
    media: &mut [ExtractedMedia],
    precomputed: Option<&PrecomputedTextStats>,
) -> Vec<MediaUrlStreamPlan> {
    let Some(pre) = precomputed else {
        return Vec::new();
    };
    let mut has_streamed = false;
    let mut plans = Vec::with_capacity(media.len());
    for entry in media.iter_mut() {
        if let Some((prefix, start, end)) = entry
            .url
            .as_deref()
            .and_then(|u| pre.resolve_media_stream_url(u))
        {
            entry.url = None;
            has_streamed = true;
            plans.push(MediaUrlStreamPlan::RawAsciiSlice { prefix, start, end });
        } else {
            plans.push(MediaUrlStreamPlan::Materialized);
        }
    }
    if has_streamed { plans } else { Vec::new() }
}

/// Estimates serialized JSON byte length closely enough to allocate output buffers in one shot.
pub(crate) fn estimate_report_json_capacity(
    report: &AnalysisReport,
    plans: &[ItemStreamPlan],
    compact: bool,
) -> usize {
    let insights_est = report.insights.as_ref().map_or(0, |ins| {
        8192usize
            .saturating_add(ins.conversation.turns.len().saturating_mul(256))
            .saturating_add(ins.tools.unused_tools.len().saturating_mul(64))
            .saturating_add(ins.tools.mcp_servers.len().saturating_mul(128))
            .saturating_add(ins.redundancy.duplicate_groups.len().saturating_mul(256))
            .saturating_add(ins.cache.volatile_prefix_signals.len().saturating_mul(256))
            .saturating_add(ins.cache.explicit_breakpoints.len().saturating_mul(160))
    });
    let mut cap = 8192usize
        .saturating_add(insights_est)
        .saturating_add(report.categories.len().saturating_mul(160))
        .saturating_add(report.items.len().saturating_mul(128));
    let item_base = if compact { 448 } else { 768 };
    let span_est = if compact { 256 } else { 384 };
    let media_base = if compact { 160 } else { 256 };

    for (idx, item) in report.items.iter().enumerate() {
        let plan = plans.get(idx);
        cap = cap
            .saturating_add(item_base)
            .saturating_add(item.title.len())
            .saturating_add(item.subtitle.as_ref().map_or(0, String::len))
            .saturating_add(item.spans.len().saturating_mul(span_est))
            .saturating_add(item.tool_call_ids.len().saturating_mul(48))
            .saturating_add(item.media.len().saturating_mul(media_base));

        if let Some(segs) = plan
            .map(|p| p.content_segments.as_slice())
            .filter(|s| !s.is_empty())
        {
            for seg in segs {
                match seg {
                    ContentStreamSegment::Literal(s) => {
                        cap = cap.saturating_add(s.len() + (s.len() >> 5) + 16);
                    }
                    ContentStreamSegment::RawJsonSpan {
                        start,
                        end,
                        max_chars,
                    } => {
                        let raw_len = end.saturating_sub(*start);
                        let est = match max_chars {
                            Some(limit) => raw_len.min(limit.saturating_mul(6)),
                            None => raw_len,
                        };
                        cap = cap.saturating_add(est);
                    }
                }
            }
        } else {
            let len = item.content.len();
            cap = cap.saturating_add(len + (len >> 5) + 16);
        }

        for (m_idx, media) in item.media.iter().enumerate() {
            match plan.and_then(|p| p.media_urls.get(m_idx)) {
                Some(MediaUrlStreamPlan::RawAsciiSlice { prefix, start, end }) => {
                    let p_len = prefix.as_ref().map_or(0, String::len);
                    cap = cap.saturating_add(p_len.saturating_add(end.saturating_sub(*start)));
                }
                _ => {
                    if let Some(ref url) = media.url {
                        cap = cap.saturating_add(url.len() + 16);
                    }
                }
            }
        }
    }
    cap
}
