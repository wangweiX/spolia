//! Single-pass zero-copy streaming HTML block-heatmap report emitter.
//!
//! Streams an offline, self-contained interactive HTML5 document embedding canonical Schema v1
//! compact JSON inside `<script id="spolia-report-data" type="application/json">`, escaping `<`
//! and `>` via SIMD `memchr2` so script-tag or HTML-comment breakouts are structurally impossible.

use std::io::{self, BufWriter, Write};

use crate::error::SpoliaError;
use crate::pipeline::json_stream::{write_report_json, write_report_json_owned};
use crate::pipeline::stream_plan::{ItemStreamPlan, estimate_report_json_capacity};
use crate::types::AnalysisReport;

const STREAM_BUF_CAP: usize = 64 * 1024;

const REPORT_CSS: &str = include_str!("html_assets/report.css");
const REPORT_BODY_HTML: &str = include_str!("html_assets/report_body.html");
const REPORT_JS: &str = include_str!("html_assets/report.js");

const HTML_HEAD_PREFIX: &str = "<!DOCTYPE html>\n<html lang=\"";
const HTML_HEAD_MID: &str = concat!(
    "\">\n<head>\n<meta charset=\"utf-8\">\n",
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n",
    "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; ",
    "script-src 'unsafe-inline'; style-src 'unsafe-inline'; ",
    "img-src data: blob: https: http:; media-src data: blob: https: http:; ",
    "font-src data:; base-uri 'none'; form-action 'none';\">\n",
    "<title>",
);
const HTML_STYLE_OPEN: &str = "</title>\n<style>\n";
const HTML_BODY_OPEN: &str = "\n</style>\n</head>\n<body>\n";
const HTML_SCRIPT_MID: &str = "</script>\n<script>\n";
const HTML_DOC_SUFFIX: &str = "\n</script>\n</body>\n</html>\n";

const HTML_STATIC_OVERHEAD_BYTES: usize = HTML_HEAD_PREFIX.len()
    + HTML_HEAD_MID.len()
    + HTML_STYLE_OPEN.len()
    + REPORT_CSS.len()
    + HTML_BODY_OPEN.len()
    + REPORT_BODY_HTML.len()
    + HTML_SCRIPT_MID.len()
    + REPORT_JS.len()
    + HTML_DOC_SUFFIX.len()
    + 128;

/// Streaming `Write` adapter that escapes `<` and `>` as JSON Unicode escapes (`\u003c`/`\u003e`).
///
/// In valid RFC 8259 JSON, `<` and `>` can appear only inside string literals, so escaping them
/// preserves exact `JSON.parse` / `serde_json` semantics while preventing `</script>` and `<!--`
/// breakout inside HTML `<script type="application/json">` blocks.
struct HtmlSafeJsonWriter<'a, W: Write> {
    inner: &'a mut W,
}

impl<W: Write> Write for HtmlSafeJsonWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut start = 0usize;
        while let Some(rel) = memchr::memchr2(b'<', b'>', &buf[start..]) {
            let pos = start + rel;
            if pos > start {
                self.inner.write_all(&buf[start..pos])?;
            }
            let escaped: &[u8] = if buf[pos] == b'<' {
                b"\\u003c"
            } else {
                b"\\u003e"
            };
            self.inner.write_all(escaped)?;
            start = pos + 1;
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

fn write_html_escaped<W: Write>(w: &mut W, text: &str) -> io::Result<()> {
    let bytes = text.as_bytes();
    let mut flush = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let entity: Option<&[u8]> = match b {
            b'&' => Some(b"&amp;"),
            b'<' => Some(b"&lt;"),
            b'>' => Some(b"&gt;"),
            b'"' => Some(b"&quot;"),
            b'\'' => Some(b"&#39;"),
            _ => None,
        };
        if let Some(ent) = entity {
            if i > flush {
                w.write_all(&bytes[flush..i])?;
            }
            w.write_all(ent)?;
            flush = i + 1;
        }
    }
    if flush < bytes.len() {
        w.write_all(&bytes[flush..])?;
    }
    Ok(())
}

fn infer_report_lang(report: &AnalysisReport) -> &'static str {
    let is_zh = report
        .categories
        .first()
        .is_some_and(|c| c.label == "系统提示词")
        || report
            .unsupported_reason
            .as_deref()
            .is_some_and(|r| r.contains("暂不支持"));
    if is_zh { "zh-CN" } else { "en" }
}

fn write_html_prefix<W: Write>(w: &mut W, report: &AnalysisReport) -> io::Result<()> {
    w.write_all(HTML_HEAD_PREFIX.as_bytes())?;
    w.write_all(infer_report_lang(report).as_bytes())?;
    w.write_all(HTML_HEAD_MID.as_bytes())?;
    w.write_all(b"spolia")?;
    let model = report.meta.model_name.trim();
    if !model.is_empty() {
        w.write_all(" · ".as_bytes())?;
        write_html_escaped(w, model)?;
    }
    let req_id = report.meta.request_id.trim();
    if !req_id.is_empty() {
        w.write_all(" · ".as_bytes())?;
        write_html_escaped(w, req_id)?;
    }
    w.write_all(HTML_STYLE_OPEN.as_bytes())?;
    w.write_all(REPORT_CSS.as_bytes())?;
    w.write_all(HTML_BODY_OPEN.as_bytes())?;
    w.write_all(REPORT_BODY_HTML.as_bytes())
}

fn write_html_suffix<W: Write>(w: &mut W) -> io::Result<()> {
    w.write_all(HTML_SCRIPT_MID.as_bytes())?;
    w.write_all(REPORT_JS.as_bytes())?;
    w.write_all(HTML_DOC_SUFFIX.as_bytes())
}

/// Estimates serialized HTML report byte length to size in-memory output buffers in one allocation.
pub(crate) fn estimate_report_html_capacity(
    report: &AnalysisReport,
    plans: &[ItemStreamPlan],
) -> usize {
    estimate_report_json_capacity(report, plans, true)
        .saturating_add(HTML_STATIC_OVERHEAD_BYTES)
        .saturating_add(1024)
}

/// Streams a borrowed [`AnalysisReport`] and optional lockstep plans directly as standalone HTML.
pub(crate) fn write_report_html<W: Write>(
    report: &AnalysisReport,
    plans: &[ItemStreamPlan],
    raw_body: Option<&[u8]>,
    writer: &mut W,
) -> io::Result<()> {
    write_html_prefix(writer, report)?;
    {
        let mut safe_json = HtmlSafeJsonWriter { inner: writer };
        write_report_json(report, plans, raw_body, &mut safe_json, true)?;
    }
    write_html_suffix(writer)
}

/// Streams an owned [`AnalysisReport`] and lockstep plans directly as standalone HTML, dropping
/// items progressively as they finish serializing.
pub(crate) fn write_report_html_owned<W: Write>(
    report: AnalysisReport,
    plans: Vec<ItemStreamPlan>,
    raw_body: Option<&[u8]>,
    writer: &mut W,
) -> io::Result<()> {
    write_html_prefix(writer, &report)?;
    {
        let mut safe_json = HtmlSafeJsonWriter { inner: writer };
        write_report_json_owned(report, plans, raw_body, &mut safe_json, true)?;
    }
    write_html_suffix(writer)
}

impl AnalysisReport {
    /// Streams a self-contained offline interactive HTML block-heatmap report directly to `writer`.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing to or flushing `writer` fails.
    pub fn write_html_to<W: Write>(&self, writer: W) -> io::Result<()> {
        let mut buf = BufWriter::with_capacity(STREAM_BUF_CAP, writer);
        write_report_html(self, &[], None, &mut buf)?;
        buf.flush()
    }

    /// Consumes `self` and streams a self-contained offline interactive HTML block-heatmap report
    /// directly to `writer`, dropping each [`crate::AnalysisItem`] progressively as it streams.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing to or flushing `writer` fails.
    pub fn into_html_writer<W: Write>(self, writer: W) -> io::Result<()> {
        let mut buf = BufWriter::with_capacity(STREAM_BUF_CAP, writer);
        write_report_html_owned(self, Vec::new(), None, &mut buf)?;
        buf.flush()
    }

    /// Serializes `self` into a self-contained UTF-8 HTML block-heatmap report byte vector.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if HTML serialization fails.
    pub fn to_html_bytes(&self) -> Result<Vec<u8>, SpoliaError> {
        let mut out = Vec::with_capacity(estimate_report_html_capacity(self, &[]));
        write_report_html(self, &[], None, &mut out).map_err(|err| {
            SpoliaError::InvalidConfig(format!("failed to serialize HTML report: {err}"))
        })?;
        Ok(out)
    }

    /// Consumes `self` and serializes into a self-contained UTF-8 HTML block-heatmap report byte
    /// vector, dropping each [`crate::AnalysisItem`] progressively as it is written.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if HTML serialization fails.
    pub fn into_html_bytes(self) -> Result<Vec<u8>, SpoliaError> {
        let mut out = Vec::with_capacity(estimate_report_html_capacity(&self, &[]));
        write_report_html_owned(self, Vec::new(), None, &mut out).map_err(|err| {
            SpoliaError::InvalidConfig(format!("failed to serialize HTML report: {err}"))
        })?;
        Ok(out)
    }
}
