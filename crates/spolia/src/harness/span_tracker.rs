//! Non-overlapping section span claim tracker, outer Markdown heading index, and linear XML tag pairer.
//!
//! Tracks claimed text intervals outside CommonMark fences and pairs outer XML tags in O(N) time.

use std::sync::LazyLock;

use regex::Regex;
use rustc_hash::FxHashMap;

use crate::harness::fence_scanner::{find_iter_in_range, scan_fenced_code_ranges};
use crate::harness::paths::{
    canonicalize_file_path, is_skill_file_path, posix_basename, skill_title_from_path,
    split_file_path,
};
use crate::locale::Locale;
use crate::registry::harness::HarnessRegistry;
use crate::types::json_util::compile_static_regex;
use crate::types::{ContextCategory, badge};

pub(crate) static HEADING_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?m)^(#{1,3})[ \t]+([^\r\n]+?)[ \t]*\r?$"));

pub(crate) static BLANK_LINE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\r?\n[ \t]*\r?\n"));

/// Returns the shared compiled blank-line regex (`\r?\n[ \t]*\r?\n`).
pub(crate) fn blank_line_re() -> &'static Regex {
    &BLANK_LINE_RE
}

/// Claimed non-overlapping text span; `category == None` denotes structural markers consumed without output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextSpan {
    /// Start UTF-8 byte offset.
    pub start: usize,
    /// Exclusive end UTF-8 byte offset.
    pub end: usize,
    /// Semantic category, or `None` for consumed structural wrappers.
    pub category: Option<ContextCategory>,
    /// Extracted span title.
    pub title: String,
    /// Optional extracted subtitle.
    pub subtitle: Option<String>,
    /// Optional badge label.
    pub badge: Option<String>,
    /// Extracted content body.
    pub content: String,
    /// Matched declarative rule identifier.
    pub rule_id: Option<String>,
    /// High-confidence agent harness identifier from the matched rule.
    pub harness: Option<String>,
    /// Outer recursive container harnesses preserved for top-level detection telemetry.
    pub outer_harnesses: Vec<String>,
    /// Normalized canonical workspace file path when extracted from a file/skill rule.
    pub canonical_path: Option<String>,
    /// True when matched by a compaction-archive harness tag contributing to `compaction_count`.
    pub is_compaction: bool,
}

impl TextSpan {
    /// Creates a structural consumed span (`category = None`).
    #[must_use]
    pub const fn structural(start: usize, end: usize) -> Self {
        Self {
            start,
            end,
            category: None,
            title: String::new(),
            subtitle: None,
            badge: None,
            content: String::new(),
            rule_id: None,
            harness: None,
            outer_harnesses: Vec::new(),
            canonical_path: None,
            is_compaction: false,
        }
    }
}

/// Paired outer XML tag span discovered outside code fences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairedXmlTag<'a> {
    /// Start byte offset of opening tag.
    pub start: usize,
    /// Exclusive end byte offset of closing tag.
    pub end: usize,
    /// Start byte offset of inner body.
    pub inner_start: usize,
    /// Exclusive end byte offset of inner body.
    pub inner_end: usize,
    /// Lowercased XML tag name.
    pub tag: String,
    /// Raw attribute substring inside the opening tag.
    pub attrs: &'a str,
    /// Inner body slice between opening and closing tags.
    pub body: &'a str,
}

/// Tracks fenced code ranges, Markdown headings, non-overlapping claimed spans, and XML scan counters.
#[derive(Debug)]
pub struct SpanClaimTracker<'a> {
    text: &'a str,
    fenced_starts: Vec<usize>,
    fenced_ends: Vec<usize>,
    /// Outer Markdown headings `(start, end, level, trimmed_title)`.
    pub headings: Vec<(usize, usize, usize, String)>,
    /// Sorted start byte offsets corresponding to [`Self::headings`].
    pub heading_starts: Vec<usize>,
    starts: Vec<usize>,
    spans: Vec<TextSpan>,
    /// Deterministic count of open-tag full scans executed.
    pub xml_open_scans: usize,
    /// Deterministic count of close-tag full scans executed.
    pub xml_close_scans: usize,
    /// Deterministic count of close-tag binary-search lookups executed.
    pub xml_close_queries: usize,
    /// Deterministic count of fenced open tags skipped.
    pub xml_fenced_skips: usize,
    /// Deterministic sum of Unicode scalar counts across paired XML tag bodies.
    pub xml_paired_body_chars: usize,
}

impl<'a> SpanClaimTracker<'a> {
    /// Creates a new tracker by scanning fenced ranges and outer Markdown headings in `text`.
    #[must_use]
    pub fn new(text: &'a str) -> Self {
        let (fenced_starts, fenced_ends) = scan_fenced_code_ranges(text);
        let mut headings = Vec::new();
        for caps in HEADING_RE.captures_iter(text) {
            let (Some(full), Some(hashes), Some(title_m)) = (caps.get(0), caps.get(1), caps.get(2))
            else {
                continue;
            };
            if in_sorted_ranges(&fenced_starts, &fenced_ends, full.start()) {
                continue;
            }
            headings.push((
                full.start(),
                full.end(),
                hashes.as_str().len(),
                title_m.as_str().trim().to_string(),
            ));
        }
        let heading_starts = headings.iter().map(|h| h.0).collect();
        Self {
            text,
            fenced_starts,
            fenced_ends,
            headings,
            heading_starts,
            starts: Vec::new(),
            spans: Vec::new(),
            xml_open_scans: 0,
            xml_close_scans: 0,
            xml_close_queries: 0,
            xml_fenced_skips: 0,
            xml_paired_body_chars: 0,
        }
    }

    /// Returns the tracked text slice.
    #[must_use]
    pub const fn text(&self) -> &'a str {
        self.text
    }

    /// Aggregates deterministic XML scan metrics from a nested child tracker.
    pub fn absorb_child_metrics(&mut self, child: &SpanClaimTracker<'_>) {
        self.xml_open_scans += child.xml_open_scans;
        self.xml_close_scans += child.xml_close_scans;
        self.xml_close_queries += child.xml_close_queries;
        self.xml_fenced_skips += child.xml_fenced_skips;
        self.xml_paired_body_chars += child.xml_paired_body_chars;
    }

    /// Returns all claimed spans sorted by ascending start byte offset.
    #[must_use]
    pub fn spans(&self) -> &[TextSpan] {
        &self.spans
    }

    pub(crate) fn take_spans(&mut self) -> Vec<TextSpan> {
        self.starts.clear();
        std::mem::take(&mut self.spans)
    }

    /// Returns true if byte offset `pos` lies inside a fenced code block.
    #[must_use]
    pub fn in_fence(&self, pos: usize) -> bool {
        in_sorted_ranges(&self.fenced_starts, &self.fenced_ends, pos)
    }

    /// Returns true if `[start, end)` overlaps any already-claimed span.
    #[must_use]
    pub fn overlaps(&self, start: usize, end: usize) -> bool {
        let idx = self.starts.partition_point(|&s| s <= start);
        if idx > 0 && self.spans[idx - 1].end > start {
            return true;
        }
        idx < self.spans.len() && self.spans[idx].start < end
    }

    /// Returns the earliest claimed span start strictly after `pos`, bounded by `default`.
    #[must_use]
    pub fn next_claimed_after(&self, pos: usize, default: usize) -> usize {
        let idx = self.starts.partition_point(|&s| s <= pos);
        if idx < self.spans.len() {
            default.min(self.spans[idx].start)
        } else {
            default
        }
    }

    /// Returns the start offset of the first blank line at or after `pos`, bounded by `default`.
    #[must_use]
    pub fn next_blank_after(&self, mut pos: usize, default: usize) -> usize {
        let bytes = self.text.as_bytes();
        if pos > 0 && pos < bytes.len() && bytes[pos] == b'\n' && bytes[pos - 1] == b'\r' {
            pos -= 1;
        }
        if pos >= default || pos >= bytes.len() {
            return default;
        }
        while pos < bytes.len() && !self.text.is_char_boundary(pos) {
            pos += 1;
        }
        let mut scan_end = default.min(bytes.len());
        while scan_end < bytes.len() && !self.text.is_char_boundary(scan_end) {
            scan_end += 1;
        }
        while scan_end < bytes.len() && matches!(bytes[scan_end], b' ' | b'\t' | b'\r' | b'\n') {
            scan_end += 1;
        }
        if pos >= scan_end {
            return default;
        }
        BLANK_LINE_RE
            .find_at(&self.text[..scan_end], pos)
            .map_or(default, |m| default.min(m.start()))
    }

    /// Claims `span` if non-empty and non-overlapping, maintaining sorted order.
    pub fn try_claim(&mut self, span: TextSpan) -> bool {
        if span.end <= span.start || self.overlaps(span.start, span.end) {
            return false;
        }
        let idx = self.starts.partition_point(|&s| s <= span.start);
        self.starts.insert(idx, span.start);
        self.spans.insert(idx, span);
        true
    }

    /// Returns the earliest non-fenced match start across `patterns` within `[start, end)`.
    #[must_use]
    pub fn earliest_marker(&self, start: usize, end: usize, patterns: &[Regex]) -> usize {
        let mut limit = end;
        for pattern in patterns {
            for mat in find_iter_in_range(pattern, self.text, start, limit) {
                if !self.in_fence(mat.start()) {
                    limit = limit.min(mat.start());
                    break;
                }
            }
        }
        limit
    }
}

fn in_sorted_ranges(starts: &[usize], ends: &[usize], pos: usize) -> bool {
    let idx = starts.partition_point(|&s| s <= pos);
    idx > 0 && pos < ends[idx - 1]
}

/// Scans paired outer XML tags in linear time using single-pass regex indexing and binary search.
pub fn iter_paired_xml_tags<'a>(
    tracker: &mut SpanClaimTracker<'a>,
    open_re: &Regex,
    close_res: &FxHashMap<String, Regex>,
) -> Vec<PairedXmlTag<'a>> {
    let text = tracker.text();
    let bytes = text.as_bytes();
    let mut opens: Vec<(usize, usize, String, &'a str, bool)> = Vec::new();
    let mut anchored_starts_by_tag: FxHashMap<String, Vec<usize>> = FxHashMap::default();

    tracker.xml_open_scans += 1;
    for caps in open_re.captures_iter(text) {
        let (Some(full), Some(tag_m)) = (caps.get(0), caps.get(1)) else {
            continue;
        };
        let open_start = full.start();
        let inner_start = full.end();
        if tracker.in_fence(open_start) {
            tracker.xml_fenced_skips += 1;
            continue;
        }
        let raw_attrs = caps.get(2).map_or("", |m| m.as_str());
        if raw_attrs.trim_end().ends_with('/') {
            continue;
        }
        let mut pos = open_start;
        while pos > 0 && matches!(bytes[pos - 1], b' ' | b'\t') {
            pos -= 1;
        }
        let is_line_anchored = pos == 0 || matches!(bytes[pos - 1], b'\r' | b'\n');
        let tag_name = tag_m.as_str().to_ascii_lowercase();
        if is_line_anchored {
            anchored_starts_by_tag
                .entry(tag_name.clone())
                .or_default()
                .push(open_start);
        }
        opens.push((
            open_start,
            inner_start,
            tag_name,
            raw_attrs,
            is_line_anchored,
        ));
    }

    let mut close_index_by_tag: FxHashMap<String, (Vec<usize>, Vec<usize>)> = FxHashMap::default();
    let mut results = Vec::new();
    let mut cursor = 0usize;

    for (open_start, inner_start, tag_name, raw_attrs, is_line_anchored) in opens {
        if open_start < cursor {
            continue;
        }
        if !close_index_by_tag.contains_key(&tag_name) {
            tracker.xml_close_scans += 1;
            let mut starts = Vec::new();
            let mut ends = Vec::new();
            if let Some(close_re) = close_res.get(&tag_name) {
                for mat in find_iter_in_range(close_re, text, inner_start, text.len()) {
                    if !tracker.in_fence(mat.start()) {
                        starts.push(mat.start());
                        ends.push(mat.end());
                    }
                }
            }
            close_index_by_tag.insert(tag_name.clone(), (starts, ends));
        }

        tracker.xml_close_queries += 1;
        let Some((close_starts, close_ends)) = close_index_by_tag.get(&tag_name) else {
            continue;
        };
        let close_idx = close_starts.partition_point(|&s| s < inner_start);
        if close_idx >= close_starts.len() {
            continue;
        }
        let close_start = close_starts[close_idx];
        let close_end = close_ends[close_idx];

        if !is_line_anchored && let Some(anchored) = anchored_starts_by_tag.get(&tag_name) {
            let next_anchored = anchored.partition_point(|&s| s <= open_start);
            if next_anchored < anchored.len() && anchored[next_anchored] < close_start {
                continue;
            }
        }

        let body = &text[inner_start..close_start];
        tracker.xml_paired_body_chars += body.chars().count();
        results.push(PairedXmlTag {
            start: open_start,
            end: close_end,
            inner_start,
            inner_end: close_start,
            tag: tag_name,
            attrs: raw_attrs,
            body,
        });
        cursor = close_end;
    }

    results
}

/// Shared rule execution environment passed across linear and nested XML rule matchers.
#[derive(Clone, Copy)]
pub(super) struct RuleExecEnv<'a> {
    pub(super) registry: &'a HarnessRegistry,
    pub(super) fallback_subtitle: Option<&'a str>,
    pub(super) locale: Locale,
}

pub(super) struct PathSpanSpec<'a> {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) raw_path: &'a str,
    pub(super) body: String,
    pub(super) default_badge: &'a str,
    pub(super) default_subtitle: Option<&'a str>,
    pub(super) force_category: Option<ContextCategory>,
    pub(super) force_badge: Option<&'a str>,
    pub(super) rule_id: &'a str,
    pub(super) harness: Option<&'a str>,
    pub(super) locale: Locale,
}

pub(super) fn build_path_span(spec: PathSpanSpec<'_>) -> TextSpan {
    let cleaned_path = spec.raw_path.trim().trim_matches('`');
    let canonical_path = canonicalize_file_path(cleaned_path);
    let rule_id = Some(spec.rule_id.to_string());
    let harness = spec.harness.map(ToString::to_string);
    if spec.force_category == Some(ContextCategory::Skill) || is_skill_file_path(cleaned_path) {
        let normalized_owned = cleaned_path.replace('\\', "/");
        let normalized = normalized_owned.trim_end_matches('/');
        let (title, subtitle) = if spec.force_category == Some(ContextCategory::Skill)
            && !is_skill_file_path(cleaned_path)
        {
            let base = posix_basename(normalized);
            let title = if base.is_empty() {
                cleaned_path.to_string()
            } else {
                base.to_string()
            };
            let sub = if normalized.is_empty() {
                None
            } else {
                Some(normalized.to_string())
            };
            (title, sub)
        } else {
            skill_title_from_path(cleaned_path, spec.locale)
        };
        return TextSpan {
            start: spec.start,
            end: spec.end,
            category: Some(ContextCategory::Skill),
            title,
            subtitle,
            badge: Some(spec.force_badge.unwrap_or(badge::SKILLS).to_string()),
            content: spec.body,
            rule_id,
            harness,
            outer_harnesses: Vec::new(),
            canonical_path,
            is_compaction: false,
        };
    }

    let (filename, directory) = split_file_path(cleaned_path);
    TextSpan {
        start: spec.start,
        end: spec.end,
        category: Some(spec.force_category.unwrap_or(ContextCategory::File)),
        title: filename,
        subtitle: directory.or_else(|| spec.default_subtitle.map(ToString::to_string)),
        badge: Some(spec.force_badge.unwrap_or(spec.default_badge).to_string()),
        content: spec.body,
        rule_id,
        harness,
        outer_harnesses: Vec::new(),
        canonical_path,
        is_compaction: false,
    }
}

pub(super) fn suffix_char_window_start(text: &str, end: usize, max_chars: usize) -> usize {
    let clamped_end = end.min(text.len());
    if clamped_end <= max_chars {
        return 0;
    }
    let prefix = &text[..clamped_end];
    match prefix.char_indices().rev().nth(max_chars) {
        Some((idx, ch)) => idx + ch.len_utf8(),
        None => 0,
    }
}

pub(super) fn within_char_distance(text: &str, start: usize, end: usize, max_chars: usize) -> bool {
    let bytes = end.saturating_sub(start);
    bytes <= max_chars
        || (bytes <= max_chars.saturating_mul(4) && text[start..end].chars().count() <= max_chars)
}

pub(super) fn collect_unclaimed_gaps(
    text: &str,
    spans: &[TextSpan],
    limit: usize,
) -> (Vec<(usize, usize)>, String) {
    let mut gaps = Vec::new();
    let mut parts = Vec::new();
    let mut cursor = 0usize;
    for sp in spans {
        if sp.start >= limit {
            break;
        }
        if sp.start > cursor {
            gaps.push((cursor, sp.start));
            let seg = text[cursor..sp.start].trim();
            if !seg.is_empty() {
                parts.push(seg);
            }
        }
        cursor = cursor.max(sp.end);
    }
    if cursor < limit {
        gaps.push((cursor, limit));
        let seg = text[cursor..limit].trim();
        if !seg.is_empty() {
            parts.push(seg);
        }
    }
    (gaps, parts.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_regexes_compile() {
        assert!(!HEADING_RE.as_str().is_empty());
        assert!(!BLANK_LINE_RE.as_str().is_empty());
    }

    #[test]
    fn tracker_claims_non_overlapping_spans_and_pairs_outer_xml() {
        let text = "# Title\n\n```xml\n<note>fenced</note>\n```\n<note id=\"1\">live</note>\n";
        let mut tracker = SpanClaimTracker::new(text);
        assert_eq!(tracker.headings.len(), 1);
        assert_eq!(tracker.headings[0].3, "Title");
        assert!(tracker.try_claim(TextSpan::structural(0, 7)));
        assert!(!tracker.try_claim(TextSpan::structural(4, 10)));

        let open_re = Regex::new(r"(?i)<(note)([^>]*)>").expect("open regex compiles");
        let mut close_res = FxHashMap::default();
        close_res.insert(
            "note".to_string(),
            Regex::new(r"(?i)</note\s*>").expect("close regex compiles"),
        );
        let paired = iter_paired_xml_tags(&mut tracker, &open_re, &close_res);
        assert_eq!(paired.len(), 1);
        assert_eq!(paired[0].body, "live");
        assert_eq!(tracker.xml_fenced_skips, 1);
    }
}
