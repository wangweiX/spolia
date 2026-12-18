//! Monotonic single-pass regex span cache and text splicing helpers shared across XML tool parsers.
//!
//! Single-pass `find_iter` + binary-search span cache preventing quadratic suffix scans on unclosed tags.

use std::sync::LazyLock;

use regex::{Captures, Match, Regex};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::types::json_util::compile_static_regex;

pub(crate) static NS_CONTAINER_OPEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(r"(?i)<([A-Za-z_][0-9A-Za-z_-]{0,31}):(function_calls|tool_call)\s*>")
});
pub(crate) static NS_CONTAINER_CLOSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(r"(?i)</\s*([A-Za-z_][0-9A-Za-z_-]{0,31}):(function_calls|tool_call)\s*>")
});

/// Key identifying a cached static regex inside [`MonotonicRegexCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XmlRegexKey {
    /// `<tool_call>` or `<|tool_call|>` open tag.
    ToolCallOpen,
    /// `</tool_call>`, `</tool_calls>`, or `<|/tool_call|>` close tag.
    ToolCallClose,
    /// `</arg_key>` close tag.
    GlmArgKeyClose,
    /// `</arg_value>` close tag.
    GlmArgValClose,
    /// `<｜DSML｜function_calls>` open tag.
    DsmlContainerOpen,
    /// `</｜DSML｜function_calls>` close tag.
    DsmlContainerClose,
    /// `<function_calls>` open tag.
    PlainContainerOpen,
    /// `</function_calls>` close tag.
    PlainContainerClose,
    /// `<invoke name="...">` open tag.
    InvokeOpen,
    /// `</invoke>` close tag.
    InvokeClose,
    /// `<｜tool▁calls▁begin｜>` open tag.
    DeepSeekCallsOpen,
    /// `<｜tool▁calls▁end｜>` close tag.
    DeepSeekCallsClose,
    /// `</tool_response>` close tag.
    ToolResponseClose,
    /// `</function_results>` close tag.
    FunctionResultsClose,
    /// `<result ...>` open tag.
    ResultOpen,
    /// `</result>` close tag.
    ResultClose,
}

type SpanIndex = (Vec<usize>, Vec<usize>);
type NsIndex = FxHashMap<(String, String), SpanIndex>;

/// Lazy single-pass `find_iter` + binary-search cache guaranteeing O(N) total scan work per regex.
#[derive(Debug)]
pub struct MonotonicRegexCache<'a> {
    text: &'a str,
    spans_by_key: FxHashMap<XmlRegexKey, SpanIndex>,
    ns_opens: Option<NsIndex>,
    ns_closes: Option<NsIndex>,
    pub(crate) failed_control_closes: FxHashSet<usize>,
    pub(crate) glm_failed_until: usize,
    /// Deterministic count of full-text regex scans performed.
    pub pattern_scans: usize,
    /// Deterministic count of full-text namespace tag scans performed.
    pub ns_scans: usize,
    /// Deterministic count of binary-search span queries performed.
    pub queries: usize,
    /// Deterministic count of JSON control-char escape fallback attempts performed.
    pub control_escape_attempts: usize,
    /// Deterministic count of body characters sliced for dialect parsing.
    pub region_sliced_chars: usize,
}

impl<'a> MonotonicRegexCache<'a> {
    /// Creates an empty cache bound to `text`.
    #[must_use]
    pub fn new(text: &'a str) -> Self {
        Self {
            text,
            spans_by_key: FxHashMap::default(),
            ns_opens: None,
            ns_closes: None,
            failed_control_closes: FxHashSet::default(),
            glm_failed_until: 0,
            pattern_scans: 0,
            ns_scans: 0,
            queries: 0,
            control_escape_attempts: 0,
            region_sliced_chars: 0,
        }
    }

    fn bisect_span(
        indexed: Option<&SpanIndex>,
        min_pos: usize,
        limit: usize,
    ) -> Option<(usize, usize)> {
        let (starts, ends) = indexed?;
        let idx = starts.partition_point(|&s| s < min_pos);
        if idx < starts.len() && starts[idx] < limit {
            Some((starts[idx], ends[idx]))
        } else {
            None
        }
    }

    /// Searches for the earliest match of `pattern` starting within `[min_pos, end_pos)`.
    pub fn search(
        &mut self,
        key: XmlRegexKey,
        pattern: &Regex,
        min_pos: usize,
        end_pos: Option<usize>,
    ) -> Option<(usize, usize)> {
        let limit = end_pos.unwrap_or(self.text.len());
        if min_pos >= limit {
            return None;
        }
        self.queries += 1;
        if !self.spans_by_key.contains_key(&key) {
            self.pattern_scans += 1;
            let mut starts = Vec::new();
            let mut ends = Vec::new();
            for mat in pattern.find_iter(self.text) {
                starts.push(mat.start());
                ends.push(mat.end());
            }
            self.spans_by_key.insert(key, (starts, ends));
        }
        Self::bisect_span(self.spans_by_key.get(&key), min_pos, limit)
    }

    fn ensure_ns_index(&mut self, is_close: bool) -> &NsIndex {
        let slot = if is_close {
            &mut self.ns_closes
        } else {
            &mut self.ns_opens
        };
        if slot.is_none() {
            self.ns_scans += 1;
            let re = if is_close {
                &*NS_CONTAINER_CLOSE_RE
            } else {
                &*NS_CONTAINER_OPEN_RE
            };
            let mut by_key: NsIndex = FxHashMap::default();
            for caps in re.captures_iter(self.text) {
                let (Some(full), Some(ns_m), Some(kind_m)) =
                    (caps.get(0), caps.get(1), caps.get(2))
                else {
                    continue;
                };
                let key = (
                    ns_m.as_str().to_ascii_lowercase(),
                    kind_m.as_str().to_ascii_lowercase(),
                );
                let entry = by_key
                    .entry(key)
                    .or_insert_with(|| (Vec::new(), Vec::new()));
                entry.0.push(full.start());
                entry.1.push(full.end());
            }
            *slot = Some(by_key);
        }
        slot.get_or_insert_with(FxHashMap::default)
    }

    /// Searches for a namespaced open or close container tag within `[min_pos, end_pos)`.
    pub fn search_ns(
        &mut self,
        ns_name: &str,
        tag_kind: &str,
        min_pos: usize,
        end_pos: Option<usize>,
        is_close: bool,
    ) -> Option<(usize, usize)> {
        let limit = end_pos.unwrap_or(self.text.len());
        if min_pos >= limit {
            return None;
        }
        self.queries += 1;
        let index = self.ensure_ns_index(is_close);
        let key = (ns_name.to_string(), tag_kind.to_string());
        Self::bisect_span(index.get(&key), min_pos, limit)
    }
}

/// Advances `pos` past ASCII whitespace (` `, `\t`, `\r`, `\n`).
#[must_use]
pub fn skip_ws(text: &str, mut pos: usize) -> usize {
    let bytes = text.as_bytes();
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
        pos += 1;
    }
    pos
}

/// Removes consumed byte spans from `text` and smooths excess blank lines at splice boundaries.
#[must_use]
pub fn splice_out_spans(text: &str, spans: &[(usize, usize)]) -> String {
    if spans.is_empty() {
        return text.to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    let mut cursor = 0usize;
    let text_len = text.len();
    for &(start, end) in spans.iter().chain(std::iter::once(&(text_len, text_len))) {
        if start > cursor {
            let mut segment = &text[cursor..start];
            if let Some(prev) = parts.last_mut()
                && prev.ends_with('\n')
                && (segment.starts_with('\n') || segment.starts_with("\r\n"))
            {
                let trimmed_prev = prev.trim_end_matches(['\r', '\n']).to_string();
                *prev = trimmed_prev;
                segment = segment.trim_start_matches(['\r', '\n']);
                parts.push(format!("\n\n{segment}"));
            } else {
                parts.push(segment.to_string());
            }
        }
        cursor = cursor.max(end);
    }
    parts.concat().trim().to_string()
}

/// Safely slices `text` starting at byte offset `start` up to at most `max_chars` Unicode scalars.
#[must_use]
pub(crate) fn prefix_char_window(text: &str, start: usize, max_chars: usize) -> &str {
    if start >= text.len() || !text.is_char_boundary(start) {
        return "";
    }
    let tail = &text[start..];
    if tail.len() <= max_chars {
        return tail;
    }
    match tail.char_indices().nth(max_chars) {
        Some((rel_end, _)) => &tail[..rel_end],
        None => tail,
    }
}

/// Matches `re` anchored at byte offset `pos` within a bounded prefix character window (Python `re.match` equivalent).
#[must_use]
pub(crate) fn match_prefix_captures<'a>(
    re: &Regex,
    text: &'a str,
    pos: usize,
    max_chars: usize,
) -> Option<Captures<'a>> {
    let window = prefix_char_window(text, pos, max_chars);
    let caps = re.captures(window)?;
    caps.get(0).is_some_and(|m| m.start() == 0).then_some(caps)
}

/// Matches `re` anchored at byte offset `pos` within a bounded prefix character window, returning the match span.
#[must_use]
pub(crate) fn match_prefix_find<'a>(
    re: &Regex,
    text: &'a str,
    pos: usize,
    max_chars: usize,
) -> Option<Match<'a>> {
    let window = prefix_char_window(text, pos, max_chars);
    let mat = re.find(window)?;
    (mat.start() == 0).then_some(mat)
}
