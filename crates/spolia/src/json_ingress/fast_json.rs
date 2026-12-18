//! Direct-byte RFC 8259 JSON parser with SIMD quote skipping and deferred span delegation.
//!
//! Avoids serial 256 MiB UTF-8 validation and escape loops on the main thread by locating string boundaries
//! via `memchr(b'"')` and delegating deferred `>= 64 KiB` span decoding, media elision, and L2-hot BPE
//! to `fast_json_spans`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use serde::de::IgnoredAny;
use serde_json::{Map, Value};

use super::fast_json_decode::{FingerprintMode, decode_and_validate_bytes};
use super::fast_json_spans::{resolve_builtin_before_external, resolve_deferred_spans};
use super::fast_json_swar::{
    FastJsonError, FastResult, raw_is_all_json_whitespace, validate_only_bytes,
};
use super::precomputed::{
    DEFERRED_TEXT_MIN_BYTES, DeferredSpan, PrecomputedTextStats, SPAN_MARKER, SpanResolveEnv,
    is_deferred_root_key, is_media_payload_key,
};
use crate::tokenizer::executor::ParallelExecutor;
use crate::tools::json_dom_cap::is_known_builtin_root_key;
use crate::types::json_util::ELIDE_PREFIX;

const MAX_JSON_DEPTH: usize = 128;
const QUOTE_PARALLEL_PROBE_BYTES: usize = 256 * 1024;
const QUOTE_PARALLEL_MIN_REM_BYTES: usize = 1024 * 1024;
const QUOTE_TILE_BYTES: usize = 1024 * 1024;
const QUOTE_INDEX_MIN_BYTES: usize = 4 * 1024 * 1024;
const QUOTE_INDEX_TILE_BYTES: usize = 2 * 1024 * 1024;
const MAX_RAW_QUOTES_PER_TILE: usize = 4096;

#[inline]
fn is_quote_escaped(bytes: &[u8], string_start: usize, quote_pos: usize) -> bool {
    if quote_pos == string_start || bytes[quote_pos - 1] != b'\\' {
        return false;
    }
    if quote_pos == string_start + 1 || bytes[quote_pos - 2] != b'\\' {
        return true;
    }
    let mut bs = 2usize;
    while quote_pos > string_start + bs && bytes[quote_pos - 1 - bs] == b'\\' {
        bs += 1;
    }
    bs % 2 == 1
}

fn find_unescaped_quote_parallel(
    bytes: &[u8],
    string_start: usize,
    scan_from: usize,
    max_threads: usize,
    executor: &dyn ParallelExecutor,
) -> Option<usize> {
    let rem_len = bytes.len().saturating_sub(scan_from);
    if rem_len == 0 {
        return None;
    }
    let num_tiles = rem_len.div_ceil(QUOTE_TILE_BYTES);
    let tile_cursor = AtomicUsize::new(0);
    let earliest = AtomicUsize::new(usize::MAX);
    let workers = max_threads.min(num_tiles).max(1);
    let stage = || loop {
        let tile_idx = tile_cursor.fetch_add(1, Ordering::Relaxed);
        if tile_idx >= num_tiles {
            break;
        }
        let tile_start = scan_from + tile_idx * QUOTE_TILE_BYTES;
        if tile_start >= earliest.load(Ordering::Relaxed) {
            break;
        }
        let tile_end = (tile_start + QUOTE_TILE_BYTES).min(bytes.len());
        for rel in memchr::memchr_iter(b'"', &bytes[tile_start..tile_end]) {
            let quote_pos = tile_start + rel;
            if quote_pos >= earliest.load(Ordering::Relaxed) {
                break;
            }
            if !is_quote_escaped(bytes, string_start, quote_pos) {
                earliest.fetch_min(quote_pos, Ordering::Relaxed);
                break;
            }
        }
    };
    executor.execute(workers, &stage);
    let found = earliest.into_inner();
    (found != usize::MAX).then_some(found)
}

struct QuoteCursor {
    tiles: Vec<Vec<usize>>,
    tile_idx: usize,
    elem_idx: usize,
}

impl QuoteCursor {
    #[inline]
    fn next_quote(&mut self) -> Option<usize> {
        while self.tile_idx < self.tiles.len() {
            let tile = &self.tiles[self.tile_idx];
            if self.elem_idx < tile.len() {
                let q = tile[self.elem_idx];
                self.elem_idx += 1;
                return Some(q);
            }
            self.tile_idx += 1;
            self.elem_idx = 0;
        }
        None
    }
}

/// Parallel `2 MiB`-tiled global unescaped-quote indexer (`>= 4 MiB`, `max_threads > 1`).
///
/// Aborts gracefully if any tile exceeds `MAX_QUOTES_PER_TILE` (dense tiny-string JSON).
fn build_quote_cursor_parallel(
    bytes: &[u8],
    max_threads: usize,
    executor: &dyn ParallelExecutor,
) -> Option<QuoteCursor> {
    if bytes.len() < QUOTE_INDEX_MIN_BYTES || max_threads <= 1 {
        return None;
    }
    let num_tiles = bytes.len().div_ceil(QUOTE_INDEX_TILE_BYTES);
    let slots: Vec<OnceLock<Vec<usize>>> = (0..num_tiles).map(|_| OnceLock::new()).collect();
    let tile_cursor = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    let workers = max_threads.min(num_tiles).max(1);
    let stage = || loop {
        if aborted.load(Ordering::Relaxed) {
            break;
        }
        let tile_idx = tile_cursor.fetch_add(1, Ordering::Relaxed);
        if tile_idx >= num_tiles {
            break;
        }
        let tile_start = tile_idx * QUOTE_INDEX_TILE_BYTES;
        let tile_end = (tile_start + QUOTE_INDEX_TILE_BYTES).min(bytes.len());
        let mut quotes = Vec::new();
        let mut raw_quotes_seen = 0usize;
        for rel in memchr::memchr_iter(b'"', &bytes[tile_start..tile_end]) {
            raw_quotes_seen += 1;
            if raw_quotes_seen > MAX_RAW_QUOTES_PER_TILE {
                aborted.store(true, Ordering::Relaxed);
                return;
            }
            let q = tile_start + rel;
            if !is_quote_escaped(bytes, 0, q) {
                quotes.push(q);
            }
        }
        let _ = slots[tile_idx].set(quotes);
    };
    executor.execute(workers, &stage);
    if aborted.load(Ordering::Relaxed) {
        return None;
    }
    let mut tiles = Vec::with_capacity(num_tiles);
    for slot in slots {
        tiles.push(slot.into_inner()?);
    }
    Some(QuoteCursor {
        tiles,
        tile_idx: 0,
        elem_idx: 0,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseScope {
    Root,
    Metadata,
    Elidable,
    ElidableMedia,
    DeferredPlain,
}

impl ParseScope {
    #[inline]
    const fn is_deferrable(self) -> bool {
        matches!(
            self,
            Self::Elidable | Self::ElidableMedia | Self::DeferredPlain
        )
    }

    #[inline]
    const fn is_media_key(self) -> bool {
        matches!(self, Self::ElidableMedia)
    }

    #[inline]
    const fn array_elem_scope(self) -> Self {
        match self {
            Self::Root => Self::Metadata,
            other => other,
        }
    }

    #[inline]
    fn object_field_scope(self, key: &str, skip_unknown_root_keys: bool) -> Self {
        match self {
            Self::Root => {
                if is_deferred_root_key(key) {
                    Self::Elidable
                } else if skip_unknown_root_keys || is_known_builtin_root_key(key) {
                    Self::Metadata
                } else {
                    Self::DeferredPlain
                }
            }
            Self::Elidable | Self::ElidableMedia => {
                if matches!(key, "role" | "type" | "cachedContent" | "cached_content") {
                    Self::Metadata
                } else if is_media_payload_key(key) {
                    Self::ElidableMedia
                } else {
                    Self::Elidable
                }
            }
            Self::DeferredPlain => Self::DeferredPlain,
            Self::Metadata => Self::Metadata,
        }
    }
}

struct FastJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    max_threads: usize,
    executor: &'a dyn ParallelExecutor,
    quote_cursor: Option<QuoteCursor>,
    spans: Vec<DeferredSpan>,
    remaining_nodes: usize,
    skip_unknown_root_keys: bool,
}

impl<'a> FastJsonParser<'a> {
    fn new(
        bytes: &'a [u8],
        max_threads: usize,
        executor: &'a dyn ParallelExecutor,
        max_dom_nodes: usize,
        skip_unknown_root_keys: bool,
    ) -> Self {
        let quote_cursor = build_quote_cursor_parallel(bytes, max_threads, executor);
        Self {
            bytes,
            pos: 0,
            max_threads,
            executor,
            quote_cursor,
            spans: Vec::new(),
            remaining_nodes: max_dom_nodes,
            skip_unknown_root_keys,
        }
    }

    #[inline]
    fn consume_node(&mut self) -> FastResult<()> {
        if self.remaining_nodes == 0 {
            return Err(FastJsonError::NodeLimitExceeded);
        }
        self.remaining_nodes -= 1;
        Ok(())
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    /// Finds closing unescaped `"` in O(1) via [`QuoteCursor`] when indexed, or SIMD `memchr_iter`.
    fn find_string_span(&mut self) -> FastResult<(usize, usize)> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(FastJsonError::Syntax);
        }
        if let Some(ref mut qc) = self.quote_cursor {
            let open_q = qc.next_quote().ok_or(FastJsonError::Syntax)?;
            if open_q != self.pos {
                return Err(FastJsonError::Syntax);
            }
            let close_q = qc.next_quote().ok_or(FastJsonError::Syntax)?;
            self.pos = close_q + 1;
            return Ok((open_q + 1, close_q));
        }
        let start = self.pos + 1;
        let probe_end = (start + QUOTE_PARALLEL_PROBE_BYTES).min(self.bytes.len());
        let mut escaped_quotes = 0usize;
        for rel in memchr::memchr_iter(b'"', &self.bytes[start..probe_end]) {
            let quote_pos = start + rel;
            if !is_quote_escaped(self.bytes, start, quote_pos) {
                self.pos = quote_pos + 1;
                return Ok((start, quote_pos));
            }
            escaped_quotes += 1;
        }
        if probe_end < self.bytes.len() {
            if escaped_quotes > 0
                && self.max_threads > 1
                && self.bytes.len() - probe_end >= QUOTE_PARALLEL_MIN_REM_BYTES
            {
                if let Some(quote_pos) = find_unescaped_quote_parallel(
                    self.bytes,
                    start,
                    probe_end,
                    self.max_threads,
                    self.executor,
                ) {
                    self.pos = quote_pos + 1;
                    return Ok((start, quote_pos));
                }
                return Err(FastJsonError::Syntax);
            }
            for rel in memchr::memchr_iter(b'"', &self.bytes[probe_end..]) {
                let quote_pos = probe_end + rel;
                if !is_quote_escaped(self.bytes, start, quote_pos) {
                    self.pos = quote_pos + 1;
                    return Ok((start, quote_pos));
                }
            }
        }
        Err(FastJsonError::Syntax)
    }

    fn parse_key_string(&mut self) -> FastResult<String> {
        let (start, end) = self.find_string_span()?;
        Ok(decode_and_validate_bytes(&self.bytes[start..end], None, FingerprintMode::Skip)?.text)
    }

    fn parse_string_value(&mut self, scope: ParseScope) -> FastResult<Value> {
        let (start, end) = self.find_string_span()?;
        let raw = &self.bytes[start..end];
        let raw_len = end - start;

        if scope.is_deferrable()
            && raw_len >= DEFERRED_TEXT_MIN_BYTES
            && !raw_is_all_json_whitespace(raw)
        {
            let id = self.spans.len();
            self.spans.push(DeferredSpan::Raw {
                start,
                end,
                in_media_key: scope.is_media_key(),
            });
            return Ok(Value::String(format!("{SPAN_MARKER}{id}")));
        }

        let dec = decode_and_validate_bytes(raw, None, FingerprintMode::Skip)?;
        let mut decoded = dec.text;
        if scope.is_deferrable() {
            if scope.is_media_key()
                && dec.has_escapes
                && decoded.trim_start().starts_with(ELIDE_PREFIX)
            {
                decoded = "\0".to_string();
            }
            if decoded.starts_with(SPAN_MARKER) {
                let id = self.spans.len();
                self.spans.push(DeferredSpan::EscapedLiteral(decoded));
                return Ok(Value::String(format!("{SPAN_MARKER}{id}")));
            }
        }
        Ok(Value::String(decoded))
    }

    fn scan_number_str(&mut self) -> FastResult<&'a str> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
            )
        {
            self.pos += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| FastJsonError::Syntax)
    }

    fn parse_number(&mut self) -> FastResult<Value> {
        let num_str = self.scan_number_str()?;
        serde_json::from_str::<Value>(num_str).map_err(|_| FastJsonError::Syntax)
    }

    #[inline]
    fn consume_lit(&mut self, lit: &[u8]) -> FastResult<()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(FastJsonError::Syntax)
        }
    }

    #[inline]
    fn next_container_sep(&mut self, close: u8) -> FastResult<bool> {
        self.skip_ws();
        match self.bytes.get(self.pos) {
            Some(&b',') => {
                self.pos += 1;
                self.skip_ws();
                Ok(true)
            }
            Some(&c) if c == close => {
                self.pos += 1;
                Ok(false)
            }
            _ => Err(FastJsonError::Syntax),
        }
    }

    fn parse_array(&mut self, depth: usize, scope: ParseScope) -> FastResult<Value> {
        if depth == 0 {
            return Err(FastJsonError::DepthExceeded);
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(Value::Array(out));
        }
        let elem_scope = scope.array_elem_scope();
        loop {
            out.push(self.parse_value(depth - 1, elem_scope)?);
            if !self.next_container_sep(b']')? {
                return Ok(Value::Array(out));
            }
        }
    }

    fn parse_object(&mut self, depth: usize, scope: ParseScope) -> FastResult<Value> {
        if depth == 0 {
            return Err(FastJsonError::DepthExceeded);
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Map::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(Value::Object(out));
        }
        loop {
            let key = self.parse_key_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(FastJsonError::Syntax);
            }
            self.pos += 1;
            self.skip_ws();
            if scope == ParseScope::Root
                && self.skip_unknown_root_keys
                && !is_known_builtin_root_key(&key)
            {
                self.skip_value(depth - 1)?;
            } else {
                let child_scope = scope.object_field_scope(&key, self.skip_unknown_root_keys);
                let val = self.parse_value(depth - 1, child_scope)?;
                out.insert(key, val);
            }
            if !self.next_container_sep(b'}')? {
                return Ok(Value::Object(out));
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> FastResult<()> {
        self.skip_ws();
        self.consume_node()?;
        let &b = self.bytes.get(self.pos).ok_or(FastJsonError::Syntax)?;
        match b {
            b'"' => {
                let (s, e) = self.find_string_span()?;
                validate_only_bytes(&self.bytes[s..e])
            }
            b'{' | b'[' => {
                if depth == 0 {
                    return Err(FastJsonError::DepthExceeded);
                }
                let (is_obj, close) = if b == b'{' {
                    (true, b'}')
                } else {
                    (false, b']')
                };
                self.pos += 1;
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&close) {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    if is_obj {
                        let (ks, ke) = self.find_string_span()?;
                        validate_only_bytes(&self.bytes[ks..ke])?;
                        self.skip_ws();
                        if self.bytes.get(self.pos) != Some(&b':') {
                            return Err(FastJsonError::Syntax);
                        }
                        self.pos += 1;
                    }
                    self.skip_value(depth - 1)?;
                    if !self.next_container_sep(close)? {
                        return Ok(());
                    }
                }
            }
            b't' => self.consume_lit(b"true"),
            b'f' => self.consume_lit(b"false"),
            b'n' => self.consume_lit(b"null"),
            b'-' | b'0'..=b'9' => {
                let num_str = self.scan_number_str()?;
                serde_json::from_str::<IgnoredAny>(num_str)
                    .map(|_| ())
                    .map_err(|_| FastJsonError::Syntax)
            }
            _ => Err(FastJsonError::Syntax),
        }
    }

    fn parse_value(&mut self, depth: usize, scope: ParseScope) -> FastResult<Value> {
        self.skip_ws();
        self.consume_node()?;
        let &b = self.bytes.get(self.pos).ok_or(FastJsonError::Syntax)?;
        match b {
            b'"' => self.parse_string_value(scope),
            b'{' => self.parse_object(depth, scope),
            b'[' => self.parse_array(depth, scope),
            b't' => self.consume_lit(b"true").map(|()| Value::Bool(true)),
            b'f' => self.consume_lit(b"false").map(|()| Value::Bool(false)),
            b'n' => self.consume_lit(b"null").map(|()| Value::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(FastJsonError::Syntax),
        }
    }
}

/// Parses raw UTF-8 JSON bytes into `(Value, PrecomputedTextStats, used_elide_scope)` using SIMD
/// quote skipping, two-stage skeleton detection, zero-DOM Base64 elision, and parallel L2-hot BPE.
pub(crate) fn parse_body_dom_fast_bytes(
    env: SpanResolveEnv<'_>,
    max_dom_nodes: usize,
) -> FastResult<(Value, PrecomputedTextStats, bool)> {
    let skip_unknown_root_keys = !env.protocols.has_external_protocols();
    let mut parser = FastJsonParser::new(
        env.bytes,
        env.max_threads,
        env.executor,
        max_dom_nodes,
        skip_unknown_root_keys,
    );
    let mut root = parser.parse_value(MAX_JSON_DEPTH, ParseScope::Root)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(FastJsonError::Syntax);
    }
    if parser.spans.is_empty() {
        let used_elide = resolve_builtin_before_external(&root, env).is_some();
        return Ok((root, PrecomputedTextStats::default(), used_elide));
    }
    let (stats, used_elide) = resolve_deferred_spans(&mut root, parser.spans, env)?;
    Ok((root, stats, used_elide))
}
