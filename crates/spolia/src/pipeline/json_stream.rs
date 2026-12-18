//! Single-pass zero-copy streaming JSON emitter with bit-for-bit `serde_json` parity.
//!
//! Streams [`AnalysisReport`] (`schema_version = 1`) in both compact and 2-space pretty formats
//! directly to any [`std::io::Write`], passing Stage-0 validated raw JSON string spans and
//! `<= 2 MiB` inline Base64 media previews straight through without heap re-materialization.

use std::borrow::Borrow;
use std::io::{self, BufWriter, Write};

use serde::Serialize;

use crate::error::SpoliaError;
use crate::json_ingress::fast_json_swar::decode_escape_at;
use crate::pipeline::stream_plan::{
    ContentStreamSegment, ItemStreamPlan, MediaUrlStreamPlan, estimate_report_json_capacity,
};
use crate::tokenizer::bpe_chunks::advance_n_utf8_chars_bytes;
use crate::types::{AnalysisItem, AnalysisReport, ExtractedMedia, count_utf8_chars_bytes};

const STREAM_BUF_CAP: usize = 64 * 1024;
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

const fn build_json_escape_lut() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut b = 0usize;
    while b < 0x20 {
        table[b] = 0xFF;
        b += 1;
    }
    table[b'\x08' as usize] = b'b';
    table[b'\x0C' as usize] = b'f';
    table[b'\n' as usize] = b'n';
    table[b'\r' as usize] = b'r';
    table[b'\t' as usize] = b't';
    table[b'"' as usize] = b'"';
    table[b'\\' as usize] = b'\\';
    table
}

const JSON_ESC_LUT: [u8; 256] = build_json_escape_lut();

/// Shifts every structural newline emitted by `serde_json::to_writer_pretty` by `indent`.
struct IndentedWriter<'a, W: Write> {
    inner: &'a mut W,
    indent: &'static [u8],
}

impl<W: Write> Write for IndentedWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut start = 0usize;
        while let Some(rel) = memchr::memchr(b'\n', &buf[start..]) {
            let nl = start + rel;
            self.inner.write_all(&buf[start..=nl])?;
            self.inner.write_all(self.indent)?;
            start = nl + 1;
        }
        if start < buf.len() {
            self.inner.write_all(&buf[start..])?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[inline]
fn write_u64<W: Write>(w: &mut W, mut n: u64) -> io::Result<()> {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    w.write_all(&buf[i..])
}

#[inline]
fn write_ctrl_hex<W: Write>(w: &mut W, b: u8) -> io::Result<()> {
    w.write_all(&[
        b'\\',
        b'u',
        b'0',
        b'0',
        HEX_LOWER[(b >> 4) as usize],
        HEX_LOWER[(b & 0x0F) as usize],
    ])
}

#[inline]
fn write_escaped_char<W: Write>(w: &mut W, ch: char) -> io::Result<()> {
    let cp = ch as u32;
    if cp < 0x80 {
        let b = cp as u8;
        match JSON_ESC_LUT[b as usize] {
            0 => w.write_all(&[b]),
            0xFF => write_ctrl_hex(w, b),
            esc => w.write_all(&[b'\\', esc]),
        }
    } else {
        let mut utf8 = [0u8; 4];
        w.write_all(ch.encode_utf8(&mut utf8).as_bytes())
    }
}

fn write_json_escaped_str_contents<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let bytes = s.as_bytes();
    let mut flush = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = JSON_ESC_LUT[b as usize];
        if esc != 0 {
            if i > flush {
                w.write_all(&bytes[flush..i])?;
            }
            if esc == 0xFF {
                write_ctrl_hex(w, b)?;
            } else {
                w.write_all(&[b'\\', esc])?;
            }
            flush = i + 1;
        }
    }
    if flush < bytes.len() {
        w.write_all(&bytes[flush..])?;
    }
    Ok(())
}

fn truncate_raw_json_span_prefix(raw: &[u8], max_chars: usize) -> io::Result<&[u8]> {
    if max_chars == 0 {
        return Ok(&raw[..0]);
    }
    let mut pos = 0usize;
    let mut rem = max_chars;
    while pos < raw.len() && rem > 0 {
        let bs_opt = memchr::memchr(b'\\', &raw[pos..]).map(|r| pos + r);
        let seg_end = bs_opt.unwrap_or(raw.len());
        if seg_end > pos {
            let seg = &raw[pos..seg_end];
            let seg_chars = count_utf8_chars_bytes(seg);
            if seg_chars >= rem {
                let rel = advance_n_utf8_chars_bytes(seg, rem).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8 boundary")
                })?;
                return Ok(&raw[..pos + rel]);
            }
            rem -= seg_chars;
            pos = seg_end;
        }
        if let Some(bs) = bs_opt {
            let (_, next_pos) = decode_escape_at(raw, bs + 1)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid JSON escape"))?;
            rem -= 1;
            pos = next_pos;
        }
    }
    Ok(&raw[..pos])
}

/// Streams a Stage-0 validated raw JSON string slice into `w` in exact canonical `serde_json` form.
fn write_canonical_raw_json_span<W: Write>(
    w: &mut W,
    raw: &[u8],
    max_chars: Option<usize>,
) -> io::Result<()> {
    let slice = match max_chars {
        Some(0) => return Ok(()),
        Some(limit) => truncate_raw_json_span_prefix(raw, limit)?,
        None => raw,
    };
    let mut flush_start = 0usize;
    let mut scan_pos = 0usize;
    while let Some(rel) = memchr::memchr(b'\\', &slice[scan_pos..]) {
        let bs = scan_pos + rel;
        let Some(&esc) = slice.get(bs + 1) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated escape",
            ));
        };
        match esc {
            b'"' | b'\\' | b'b' | b'f' | b'n' | b'r' | b't' => scan_pos = bs + 2,
            b'/' => {
                if bs > flush_start {
                    w.write_all(&slice[flush_start..bs])?;
                }
                w.write_all(b"/")?;
                flush_start = bs + 2;
                scan_pos = bs + 2;
            }
            b'u' => {
                if bs > flush_start {
                    w.write_all(&slice[flush_start..bs])?;
                }
                let (ch, next_pos) = decode_escape_at(slice, bs + 1).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid unicode escape")
                })?;
                write_escaped_char(w, ch)?;
                flush_start = next_pos;
                scan_pos = next_pos;
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid escape sequence",
                ));
            }
        }
    }
    if flush_start < slice.len() {
        w.write_all(&slice[flush_start..])?;
    }
    Ok(())
}

struct ReportJsonWriter<'a, W: Write> {
    w: &'a mut W,
    compact: bool,
}

impl<W: Write> ReportJsonWriter<'_, W> {
    #[inline]
    fn key(&mut self, first: bool, indent: &[u8], key: &str) -> io::Result<()> {
        if !first {
            self.w.write_all(b",")?;
        }
        if !self.compact {
            self.w.write_all(b"\n")?;
            self.w.write_all(indent)?;
        }
        self.w.write_all(b"\"")?;
        self.w.write_all(key.as_bytes())?;
        self.w
            .write_all(if self.compact { b"\":" } else { b"\": " })
    }

    #[inline]
    fn kv_str(&mut self, first: bool, indent: &[u8], k: &str, v: &str) -> io::Result<()> {
        self.key(first, indent, k)?;
        self.w.write_all(b"\"")?;
        write_json_escaped_str_contents(self.w, v)?;
        self.w.write_all(b"\"")
    }

    #[inline]
    fn kv_opt_str(&mut self, indent: &[u8], k: &str, v: Option<&str>) -> io::Result<()> {
        self.key(false, indent, k)?;
        match v {
            Some(s) => {
                self.w.write_all(b"\"")?;
                write_json_escaped_str_contents(self.w, s)?;
                self.w.write_all(b"\"")
            }
            None => self.w.write_all(b"null"),
        }
    }

    #[inline]
    fn kv_u64(&mut self, first: bool, indent: &[u8], k: &str, v: u64) -> io::Result<()> {
        self.key(first, indent, k)?;
        write_u64(self.w, v)
    }

    #[inline]
    fn kv_opt_usize(&mut self, indent: &[u8], k: &str, v: Option<usize>) -> io::Result<()> {
        self.key(false, indent, k)?;
        match v {
            Some(n) => write_u64(self.w, n as u64),
            None => self.w.write_all(b"null"),
        }
    }

    #[inline]
    fn kv_bool(&mut self, indent: &[u8], k: &str, v: bool) -> io::Result<()> {
        self.key(false, indent, k)?;
        self.w.write_all(if v { b"true" } else { b"false" })
    }

    #[inline]
    fn kv_opt_bool(&mut self, indent: &[u8], k: &str, v: Option<bool>) -> io::Result<()> {
        self.key(false, indent, k)?;
        match v {
            Some(b) => self.w.write_all(if b { b"true" } else { b"false" }),
            None => self.w.write_all(b"null"),
        }
    }

    fn kv_serde<T: Serialize + ?Sized>(
        &mut self,
        indent: &'static [u8],
        k: &str,
        val: &T,
    ) -> io::Result<()> {
        self.key(false, indent, k)?;
        if self.compact {
            serde_json::to_writer(&mut *self.w, val).map_err(io::Error::from)
        } else {
            let mut ind = IndentedWriter {
                inner: self.w,
                indent,
            };
            serde_json::to_writer_pretty(&mut ind, val).map_err(io::Error::from)
        }
    }

    fn write_media_entry(
        &mut self,
        media: &ExtractedMedia,
        url_plan: Option<&MediaUrlStreamPlan>,
        raw_body: Option<&[u8]>,
    ) -> io::Result<()> {
        const F: &[u8] = b"          ";
        self.w.write_all(b"{")?;
        self.kv_str(true, F, "type", media.media_type.as_str())?;
        match (url_plan, raw_body) {
            (Some(MediaUrlStreamPlan::RawAsciiSlice { prefix, start, end }), Some(body)) => {
                let slice = body.get(*start..*end).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "media slice out of bounds")
                })?;
                self.key(false, F, "url")?;
                self.w.write_all(b"\"")?;
                if let Some(p) = prefix {
                    self.w.write_all(p.as_bytes())?;
                }
                self.w.write_all(slice)?;
                self.w.write_all(b"\"")?;
            }
            _ => self.kv_opt_str(F, "url", media.url.as_deref())?,
        }
        self.kv_opt_str(F, "mime_type", media.mime_type.as_deref())?;
        self.kv_opt_str(F, "detail", media.detail.as_deref())?;
        self.kv_opt_usize(F, "size_bytes", media.size_bytes)?;
        self.kv_opt_usize(F, "slot", media.slot)?;
        if !self.compact {
            self.w.write_all(b"\n        ")?;
        }
        self.w.write_all(b"}")
    }

    fn write_item_content(
        &mut self,
        item: &AnalysisItem,
        plan: Option<&ItemStreamPlan>,
        raw_body: Option<&[u8]>,
    ) -> io::Result<()> {
        self.w.write_all(b"\"")?;
        if let Some(segs) = plan
            .map(|p| p.content_segments.as_slice())
            .filter(|s| !s.is_empty())
        {
            for seg in segs {
                match seg {
                    ContentStreamSegment::Literal(s) => write_json_escaped_str_contents(self.w, s)?,
                    ContentStreamSegment::RawJsonSpan {
                        start,
                        end,
                        max_chars,
                    } => {
                        let body = raw_body.ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "missing raw body")
                        })?;
                        let slice = body.get(*start..*end).ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "raw span out of bounds")
                        })?;
                        write_canonical_raw_json_span(self.w, slice, *max_chars)?;
                    }
                }
            }
        } else {
            write_json_escaped_str_contents(self.w, &item.content)?;
        }
        self.w.write_all(b"\"")
    }

    fn write_item(
        &mut self,
        item: &AnalysisItem,
        plan: Option<&ItemStreamPlan>,
        raw_body: Option<&[u8]>,
    ) -> io::Result<()> {
        const F: &[u8] = b"      ";
        self.w.write_all(b"{")?;
        self.kv_str(true, F, "id", &item.id)?;
        self.kv_str(false, F, "category", item.category.as_str())?;
        self.kv_str(false, F, "title", &item.title)?;
        self.kv_opt_str(F, "subtitle", item.subtitle.as_deref())?;
        self.kv_opt_str(F, "badge", item.badge.as_deref())?;
        self.kv_opt_str(F, "rule_id", item.rule_id.as_deref())?;
        self.kv_opt_str(F, "harness", item.harness.as_deref())?;
        self.kv_opt_str(F, "origin_role", item.origin_role.map(|r| r.as_str()))?;
        self.kv_u64(false, F, "group_count", item.group_count as u64)?;
        self.kv_u64(false, F, "order_index", item.order_index as u64)?;
        self.kv_u64(false, F, "token_offset", item.token_offset)?;
        self.kv_u64(false, F, "tokens", item.tokens)?;
        self.kv_u64(false, F, "text_tokens", item.text_tokens)?;
        self.kv_u64(false, F, "media_tokens", item.media_tokens)?;
        self.kv_u64(false, F, "cached_tokens", item.cached_tokens)?;
        self.kv_str(false, F, "cache_status", item.cache_status.as_str())?;
        self.kv_u64(false, F, "char_count", item.char_count as u64)?;
        self.kv_str(false, F, "content_hash", &item.content_hash)?;
        self.kv_bool(F, "content_truncated", item.content_truncated)?;
        self.kv_opt_bool(F, "is_error", item.is_error)?;
        self.key(false, F, "content")?;
        self.write_item_content(item, plan, raw_body)?;
        self.key(false, F, "media")?;
        if item.media.is_empty() {
            self.w.write_all(b"[]")?;
        } else {
            self.w.write_all(b"[")?;
            for (m_idx, media) in item.media.iter().enumerate() {
                if m_idx > 0 {
                    self.w.write_all(b",")?;
                }
                if !self.compact {
                    self.w.write_all(b"\n        ")?;
                }
                let url_plan = plan.and_then(|p| p.media_urls.get(m_idx));
                self.write_media_entry(media, url_plan, raw_body)?;
            }
            if !self.compact {
                self.w.write_all(b"\n      ")?;
            }
            self.w.write_all(b"]")?;
        }
        self.kv_serde(F, "tool_call_ids", &item.tool_call_ids)?;
        self.kv_serde(F, "spans", &item.spans)?;
        if !self.compact {
            self.w.write_all(b"\n    ")?;
        }
        self.w.write_all(b"}")
    }
}

fn write_report_parts<W, I, ItemRef, PlanRef>(
    w: &mut W,
    compact: bool,
    report: &AnalysisReport,
    items_len: usize,
    items: I,
    raw_body: Option<&[u8]>,
) -> io::Result<()>
where
    W: Write,
    ItemRef: Borrow<AnalysisItem>,
    PlanRef: Borrow<ItemStreamPlan>,
    I: Iterator<Item = (ItemRef, Option<PlanRef>)>,
{
    const TOP: &[u8] = b"  ";
    let mut jw = ReportJsonWriter { w, compact };
    jw.w.write_all(b"{")?;
    jw.kv_u64(
        true,
        TOP,
        "schema_version",
        u64::from(report.schema_version),
    )?;
    jw.kv_bool(TOP, "supported", report.supported)?;
    jw.kv_opt_str(
        TOP,
        "unsupported_reason",
        report.unsupported_reason.as_deref(),
    )?;
    jw.kv_serde(TOP, "meta", &report.meta)?;
    jw.kv_serde(TOP, "request_config", &report.request_config)?;
    jw.kv_serde(TOP, "summary", &report.summary)?;
    jw.kv_serde(TOP, "categories", &report.categories)?;
    jw.key(false, TOP, "items")?;
    if items_len == 0 {
        jw.w.write_all(b"[]")?;
    } else {
        jw.w.write_all(b"[")?;
        for (idx, (item, plan)) in items.enumerate() {
            if idx > 0 {
                jw.w.write_all(b",")?;
            }
            if !jw.compact {
                jw.w.write_all(b"\n    ")?;
            }
            jw.write_item(item.borrow(), plan.as_ref().map(Borrow::borrow), raw_body)?;
        }
        if !jw.compact {
            jw.w.write_all(b"\n  ")?;
        }
        jw.w.write_all(b"]")?;
    }
    jw.kv_serde(TOP, "insights", &report.insights)?;
    if !jw.compact {
        jw.w.write_all(b"\n")?;
    }
    jw.w.write_all(b"}")
}

/// Streams a borrowed [`AnalysisReport`] and optional lockstep plans directly to `writer`.
pub(crate) fn write_report_json<W: Write>(
    report: &AnalysisReport,
    plans: &[ItemStreamPlan],
    raw_body: Option<&[u8]>,
    writer: &mut W,
    compact: bool,
) -> io::Result<()> {
    let iter = report
        .items
        .iter()
        .enumerate()
        .map(|(i, item)| (item, plans.get(i)));
    write_report_parts(writer, compact, report, report.items.len(), iter, raw_body)
}

/// Streams an owned [`AnalysisReport`] and lockstep plans, dropping each item progressively.
pub(crate) fn write_report_json_owned<W: Write>(
    mut report: AnalysisReport,
    plans: Vec<ItemStreamPlan>,
    raw_body: Option<&[u8]>,
    writer: &mut W,
    compact: bool,
) -> io::Result<()> {
    let items = std::mem::take(&mut report.items);
    let items_len = items.len();
    let mut plan_iter = plans.into_iter();
    let iter = items.into_iter().map(|item| (item, plan_iter.next()));
    write_report_parts(writer, compact, &report, items_len, iter, raw_body)
}

impl AnalysisReport {
    /// Streams canonical Schema v1 UTF-8 JSON directly to `writer` via a 64 KiB buffer.
    ///
    /// Output is byte-for-byte identical to `serde_json::to_writer` (`compact = true`) and
    /// `serde_json::to_writer_pretty` (`compact = false`).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing to or flushing `writer` fails.
    pub fn write_json_to<W: Write>(&self, writer: W, compact: bool) -> io::Result<()> {
        let mut buf = BufWriter::with_capacity(STREAM_BUF_CAP, writer);
        write_report_json(self, &[], None, &mut buf, compact)?;
        buf.flush()
    }

    /// Consumes `self` and streams canonical Schema v1 UTF-8 JSON directly to `writer`, dropping
    /// each [`AnalysisItem`] progressively as it finishes streaming.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing to or flushing `writer` fails.
    pub fn into_json_writer<W: Write>(self, writer: W, compact: bool) -> io::Result<()> {
        let mut buf = BufWriter::with_capacity(STREAM_BUF_CAP, writer);
        write_report_json_owned(self, Vec::new(), None, &mut buf, compact)?;
        buf.flush()
    }

    /// Serializes `self` into a single pre-sized UTF-8 JSON byte vector without exponential doubling.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if serialization fails.
    pub fn to_json_bytes(&self, compact: bool) -> Result<Vec<u8>, SpoliaError> {
        let mut out = Vec::with_capacity(estimate_report_json_capacity(self, &[], compact));
        write_report_json(self, &[], None, &mut out, compact).map_err(|err| {
            SpoliaError::InvalidConfig(format!("failed to serialize report: {err}"))
        })?;
        Ok(out)
    }

    /// Consumes `self` and serializes into a single pre-sized UTF-8 JSON byte vector, dropping
    /// each [`AnalysisItem`] progressively as it is written.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if serialization fails.
    pub fn into_json_bytes(self, compact: bool) -> Result<Vec<u8>, SpoliaError> {
        let mut out = Vec::with_capacity(estimate_report_json_capacity(&self, &[], compact));
        write_report_json_owned(self, Vec::new(), None, &mut out, compact).map_err(|err| {
            SpoliaError::InvalidConfig(format!("failed to serialize report: {err}"))
        })?;
        Ok(out)
    }
}
