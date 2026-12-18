//! CommonMark fence/backtick-aware linear outer scanner and UTF-8 bounded regex range primitives.
//!
//! Single source of truth for CommonMark code-fence state, inline backtick skipping, and UTF-8 safe slicing.

use regex::{Captures, Match, Regex};

use crate::error::SpoliaError;
use crate::types::json_util::floor_char_boundary;

/// Returns the first non-empty trimmed capture group (`1..`) from `caps`.
#[must_use]
pub(crate) fn first_capture_group<'a>(caps: &Captures<'a>) -> Option<&'a str> {
    for idx in 1..caps.len() {
        if let Some(mat) = caps.get(idx) {
            let trimmed = mat.as_str().trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

/// Iterates matches of `re` within `[start, limit)` while preserving `^` / `\b` lookbehind before `start`.
pub(crate) fn find_iter_in_range<'a>(
    re: &'a Regex,
    text: &'a str,
    start: usize,
    limit: usize,
) -> RangeMatchIter<'a> {
    let bounded_limit = floor_char_boundary(text, limit);
    let bounded_start = floor_char_boundary(text, start).min(bounded_limit);
    RangeMatchIter {
        re,
        haystack: &text[..bounded_limit],
        pos: bounded_start,
    }
}

/// Lazy iterator yielding regex matches within a bounded byte range without losing line-start context.
pub(crate) struct RangeMatchIter<'a> {
    re: &'a Regex,
    haystack: &'a str,
    pos: usize,
}

impl<'a> Iterator for RangeMatchIter<'a> {
    type Item = Match<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos > self.haystack.len() {
            return None;
        }
        let mat = self.re.find_at(self.haystack, self.pos)?;
        if mat.end() > mat.start() {
            self.pos = mat.end();
        } else if mat.end() < self.haystack.len() {
            let step = self.haystack[mat.end()..]
                .chars()
                .next()
                .map_or(1, char::len_utf8);
            self.pos = mat.end() + step;
        } else {
            self.pos = self.haystack.len() + 1;
        }
        Some(mat)
    }
}

fn match_opening_fence_line(
    bytes: &[u8],
    line_start: usize,
    line_end: usize,
) -> Option<(u8, usize)> {
    let mut probe = line_start;
    let indent_limit = line_end.min(line_start + 4);
    while probe < indent_limit && matches!(bytes[probe], b' ' | b'\t') {
        probe += 1;
    }
    if probe - line_start > 3 || probe >= line_end {
        return None;
    }
    let ch = bytes[probe];
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let mut run_end = probe;
    while run_end < line_end && bytes[run_end] == ch {
        run_end += 1;
    }
    let run = run_end - probe;
    if run < 3 {
        return None;
    }
    if ch == b'`' && memchr::memchr(b'`', &bytes[run_end..line_end]).is_some() {
        return None;
    }
    Some((ch, run))
}

fn is_closing_fence_line(
    bytes: &[u8],
    line_start: usize,
    line_end: usize,
    ch: u8,
    min_len: usize,
) -> bool {
    let mut content_end = line_end;
    while content_end > line_start && bytes[content_end - 1] == b'\r' {
        content_end -= 1;
    }
    let mut probe = line_start;
    let indent_limit = content_end.min(line_start + 4);
    while probe < indent_limit && matches!(bytes[probe], b' ' | b'\t') {
        probe += 1;
    }
    if probe - line_start > 3 {
        return false;
    }
    let mut run_end = probe;
    while run_end < content_end && bytes[run_end] == ch {
        run_end += 1;
    }
    if run_end - probe < min_len {
        return false;
    }
    let mut tail = run_end;
    while tail < content_end && matches!(bytes[tail], b' ' | b'\t') {
        tail += 1;
    }
    tail == content_end
}

fn skip_inline_backtick_span(bytes: &[u8], pos: usize, line_end: usize) -> usize {
    let mut end = pos;
    while end < line_end && bytes[end] == b'`' {
        end += 1;
    }
    let run_len = end - pos;
    let mut search_pos = end;
    while search_pos < line_end {
        let Some(rel_bt) = memchr::memchr(b'`', &bytes[search_pos..line_end]) else {
            return end;
        };
        let bt = search_pos + rel_bt;
        let mut bt_end = bt;
        while bt_end < line_end && bytes[bt_end] == b'`' {
            bt_end += 1;
        }
        if bt_end - bt == run_len {
            return bt_end;
        }
        search_pos = bt_end;
    }
    end
}

/// Linearly scans CommonMark fenced code block byte ranges `(starts, ends)` in `text`.
#[must_use]
pub fn scan_fenced_code_ranges(text: &str) -> (Vec<usize>, Vec<usize>) {
    let bytes = text.as_bytes();
    let length = bytes.len();
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    let mut open_char: Option<u8> = None;
    let mut open_len = 0usize;
    let mut fence_start = 0usize;
    let mut idx = 0usize;

    while idx < length {
        let raw_line_end = memchr::memchr(b'\n', &bytes[idx..]).map_or(length, |rel| idx + rel);
        let next_idx = if raw_line_end >= length {
            length
        } else {
            raw_line_end + 1
        };
        match open_char {
            None => {
                if raw_line_end - idx >= 3
                    && matches!(bytes[idx], b' ' | b'\t' | b'`' | b'~')
                    && let Some((ch, len)) = match_opening_fence_line(bytes, idx, raw_line_end)
                {
                    open_char = Some(ch);
                    open_len = len;
                    fence_start = idx;
                }
            }
            Some(ch) => {
                if raw_line_end - idx >= open_len
                    && (bytes[idx] == b' ' || bytes[idx] == b'\t' || bytes[idx] == ch)
                    && is_closing_fence_line(bytes, idx, raw_line_end, ch, open_len)
                {
                    starts.push(fence_start);
                    ends.push(next_idx);
                    open_char = None;
                    open_len = 0;
                }
            }
        }
        idx = next_idx;
    }

    if open_char.is_some() {
        starts.push(fence_start);
        ends.push(length);
    }
    (starts, ends)
}

/// Lazy linear iterator scanning outer prose blocks while skipping CommonMark fences and inline backticks.
pub struct OuterBlockIter<'a, T, F>
where
    F: FnMut(&'a str, usize) -> Option<(usize, T)>,
{
    text: &'a str,
    anchor: &'a str,
    anchor_first: u8,
    try_parse_at: F,
    idx: usize,
    at_line_start: bool,
    fence_char: Option<u8>,
    fence_len: usize,
    next_anchor: usize,
    next_bt: usize,
    next_nl: usize,
    anchor_ready: bool,
    bt_ready: bool,
    nl_ready: bool,
}

impl<'a, T, F: FnMut(&'a str, usize) -> Option<(usize, T)>> std::fmt::Debug
    for OuterBlockIter<'a, T, F>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OuterBlockIter")
            .field("idx", &self.idx)
            .field("anchor", &self.anchor)
            .finish()
    }
}

/// Constructs a lazy [`OuterBlockIter`] over `text` for non-empty `anchor` not starting with `\n` or `` ` ``.
///
/// # Errors
/// Returns [`SpoliaError::InvalidConfig`] if `anchor` is empty or begins with `\n` or `` ` ``.
pub fn try_iter_outer_blocks<'a, T, F>(
    text: &'a str,
    anchor: &'a str,
    try_parse_at: F,
) -> Result<OuterBlockIter<'a, T, F>, SpoliaError>
where
    F: FnMut(&'a str, usize) -> Option<(usize, T)>,
{
    let Some(&anchor_first) = anchor.as_bytes().first() else {
        return Err(SpoliaError::InvalidConfig(
            "anchor must be non-empty and cannot start with '\\n' or '`'".to_string(),
        ));
    };
    if anchor_first == b'\n' || anchor_first == b'`' {
        return Err(SpoliaError::InvalidConfig(
            "anchor must be non-empty and cannot start with '\\n' or '`'".to_string(),
        ));
    }
    Ok(OuterBlockIter {
        text,
        anchor,
        anchor_first,
        try_parse_at,
        idx: 0,
        at_line_start: true,
        fence_char: None,
        fence_len: 0,
        next_anchor: 0,
        next_bt: 0,
        next_nl: 0,
        anchor_ready: false,
        bt_ready: false,
        nl_ready: false,
    })
}

impl<'a, T, F> Iterator for OuterBlockIter<'a, T, F>
where
    F: FnMut(&'a str, usize) -> Option<(usize, T)>,
{
    type Item = (usize, usize, T);

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.text.as_bytes();
        let length = bytes.len();

        while self.idx < length {
            if self.at_line_start {
                if !self.nl_ready || self.next_nl < self.idx {
                    self.next_nl = memchr::memchr(b'\n', &bytes[self.idx..])
                        .map_or(length, |rel| self.idx + rel);
                    self.nl_ready = true;
                }
                let raw_line_end = self.next_nl;
                if let Some(fc) = self.fence_char {
                    if raw_line_end - self.idx >= self.fence_len
                        && (bytes[self.idx] == b' '
                            || bytes[self.idx] == b'\t'
                            || bytes[self.idx] == fc)
                        && is_closing_fence_line(bytes, self.idx, raw_line_end, fc, self.fence_len)
                    {
                        self.fence_char = None;
                        self.fence_len = 0;
                    }
                    self.idx = if raw_line_end >= length {
                        length
                    } else {
                        raw_line_end + 1
                    };
                    self.at_line_start = true;
                    continue;
                }
                if raw_line_end - self.idx >= 3
                    && matches!(bytes[self.idx], b' ' | b'\t' | b'`' | b'~')
                    && let Some((fc, flen)) =
                        match_opening_fence_line(bytes, self.idx, raw_line_end)
                {
                    self.fence_char = Some(fc);
                    self.fence_len = flen;
                    self.idx = if raw_line_end >= length {
                        length
                    } else {
                        raw_line_end + 1
                    };
                    self.at_line_start = true;
                    continue;
                }
                self.at_line_start = false;
            }

            let byte = bytes[self.idx];
            if byte == b'\n' {
                self.idx += 1;
                self.at_line_start = true;
                continue;
            }
            if byte == b'`' {
                if !self.nl_ready || self.next_nl < self.idx {
                    self.next_nl = memchr::memchr(b'\n', &bytes[self.idx..])
                        .map_or(length, |rel| self.idx + rel);
                    self.nl_ready = true;
                }
                self.idx = skip_inline_backtick_span(bytes, self.idx, self.next_nl);
                continue;
            }
            if byte == self.anchor_first
                && (self.anchor.len() == 1 || self.text[self.idx..].starts_with(self.anchor))
            {
                let start = self.idx;
                if let Some((end_pos, payload)) = (self.try_parse_at)(self.text, start)
                    && end_pos > start
                    && end_pos <= length
                    && self.text.is_char_boundary(end_pos)
                {
                    self.idx = end_pos;
                    self.at_line_start = end_pos > 0 && bytes[end_pos - 1] == b'\n';
                    return Some((start, end_pos, payload));
                }
                let step = self.text[start..].chars().next().map_or(1, char::len_utf8);
                self.idx = start + step;
                continue;
            }

            let search_from = self.idx + 1;
            let search_char = floor_char_boundary(self.text, search_from);
            let next_after = if search_char <= self.idx {
                self.idx
                    + self.text[self.idx..]
                        .chars()
                        .next()
                        .map_or(1, char::len_utf8)
            } else {
                search_char
            };
            if next_after >= length {
                self.idx = length;
                break;
            }

            if !self.anchor_ready || self.next_anchor <= self.idx {
                self.next_anchor = if self.anchor.len() == 1 {
                    memchr::memchr(self.anchor_first, &bytes[next_after..])
                } else {
                    self.text[next_after..].find(self.anchor)
                }
                .map_or(length, |rel| next_after + rel);
                self.anchor_ready = true;
            }
            if !self.bt_ready || self.next_bt <= self.idx {
                self.next_bt = memchr::memchr(b'`', &bytes[next_after..])
                    .map_or(length, |rel| next_after + rel);
                self.bt_ready = true;
            }
            if !self.nl_ready || self.next_nl <= self.idx {
                self.next_nl = memchr::memchr(b'\n', &bytes[next_after..])
                    .map_or(length, |rel| next_after + rel);
                self.nl_ready = true;
            }
            self.idx = self.next_anchor.min(self.next_bt).min(self.next_nl);
        }

        None
    }
}

/// Scans outer prose XML blocks anchored on `<`, skipping fences and inline backticks in O(N).
pub fn scan_outer_xml_blocks<T, F>(text: &str, try_parse_at: F) -> Vec<(usize, usize, T)>
where
    F: FnMut(&str, usize) -> Option<(usize, T)>,
{
    match try_iter_outer_blocks(text, "<", try_parse_at) {
        Ok(iter) => iter.collect(),
        Err(_) => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::json_util::prefix_window;

    #[test]
    fn utf8_prefix_and_boundary_helpers_align_multibyte_chars() {
        let sample = "你好world";
        assert_eq!(floor_char_boundary(sample, 1), 0);
        assert_eq!(floor_char_boundary(sample, 4), 3);
        assert_eq!(prefix_window(sample, 0, 4), "你");
        assert_eq!(prefix_window(sample, 1, 4), "");
        assert_eq!(prefix_window(sample, 3, 5), "好wo");
    }

    #[test]
    fn fenced_ranges_and_outer_blocks_skip_code_and_inline_backticks() {
        let text = concat!(
            "Intro ``<ignored>``\n",
            "~~~xml\n",
            "<fenced>body</fenced>\n",
            "~~~\n",
            "Real <tag>ok</tag> and [[multi]]"
        );
        let (starts, ends) = scan_fenced_code_ranges(text);
        assert_eq!(starts.len(), 1);
        assert!(text[starts[0]..ends[0]].contains("<fenced>"));

        let xml_hits = scan_outer_xml_blocks(text, |src, pos| {
            src[pos..]
                .starts_with("<tag>ok</tag>")
                .then_some((pos + "<tag>ok</tag>".len(), "hit"))
        });
        assert_eq!(xml_hits.len(), 1);
        assert_eq!(xml_hits[0].2, "hit");

        let multi_hits: Vec<_> = try_iter_outer_blocks(text, "[[", |src, pos| {
            src[pos..]
                .starts_with("[[multi]]")
                .then_some((pos + "[[multi]]".len(), "multi"))
        })
        .expect("valid multi-byte anchor")
        .collect();
        assert_eq!(multi_hits.len(), 1);
        assert_eq!(multi_hits[0].2, "multi");
    }
}
