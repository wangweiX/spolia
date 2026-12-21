//! Pure-Rust zero-copy compressed streaming JSON sinks (`gzip`, `zlib`, `deflate`).
//!
//! Wraps [`crate::pipeline::json_stream`] emitters with a 64 KiB coalescing buffer feeding
//! `flate2` encoders and explicitly finalizes framing trailers so I/O errors are never dropped.

use std::io::{self, BufWriter, Write};

#[cfg(feature = "compression")]
use flate2::Compression;
#[cfg(feature = "compression")]
use flate2::write::{DeflateEncoder, GzEncoder, ZlibEncoder};

use crate::pipeline::html_stream::{write_report_html, write_report_html_owned};
use crate::pipeline::json_stream::{write_report_json, write_report_json_owned};
use crate::pipeline::stream_plan::ItemStreamPlan;
use crate::types::{AnalysisReport, CompressionOptions, StreamCompression};

const STREAM_BUF_CAP: usize = 64 * 1024;

trait ReportEmitter {
    fn emit<W: Write>(self, writer: &mut W) -> io::Result<()>;
}

struct BorrowedReportEmitter<'a> {
    report: &'a AnalysisReport,
    plans: &'a [ItemStreamPlan],
    raw_body: Option<&'a [u8]>,
    compact: bool,
}

impl ReportEmitter for BorrowedReportEmitter<'_> {
    fn emit<W: Write>(self, writer: &mut W) -> io::Result<()> {
        write_report_json(self.report, self.plans, self.raw_body, writer, self.compact)
    }
}

struct OwnedReportEmitter<'a> {
    report: AnalysisReport,
    plans: Vec<ItemStreamPlan>,
    raw_body: Option<&'a [u8]>,
    compact: bool,
}

impl ReportEmitter for OwnedReportEmitter<'_> {
    fn emit<W: Write>(self, writer: &mut W) -> io::Result<()> {
        write_report_json_owned(self.report, self.plans, self.raw_body, writer, self.compact)
    }
}

struct BorrowedHtmlEmitter<'a> {
    report: &'a AnalysisReport,
    plans: &'a [ItemStreamPlan],
    raw_body: Option<&'a [u8]>,
}

impl ReportEmitter for BorrowedHtmlEmitter<'_> {
    fn emit<W: Write>(self, writer: &mut W) -> io::Result<()> {
        write_report_html(self.report, self.plans, self.raw_body, writer)
    }
}

struct OwnedHtmlEmitter<'a> {
    report: AnalysisReport,
    plans: Vec<ItemStreamPlan>,
    raw_body: Option<&'a [u8]>,
}

impl ReportEmitter for OwnedHtmlEmitter<'_> {
    fn emit<W: Write>(self, writer: &mut W) -> io::Result<()> {
        write_report_html_owned(self.report, self.plans, self.raw_body, writer)
    }
}

#[cfg(feature = "compression")]
fn run_flate_encoder<W, E, Em, Fin>(encoder: E, emitter: Em, finish: Fin) -> io::Result<()>
where
    W: Write,
    E: Write,
    Em: ReportEmitter,
    Fin: FnOnce(E) -> io::Result<W>,
{
    let mut buf = BufWriter::with_capacity(STREAM_BUF_CAP, encoder);
    emitter.emit(&mut buf)?;
    let encoder = buf.into_inner().map_err(io::IntoInnerError::into_error)?;
    let mut inner = finish(encoder)?;
    inner.flush()
}

fn dispatch_compressed<W: Write, Em: ReportEmitter>(
    writer: W,
    compression: CompressionOptions,
    emitter: Em,
) -> io::Result<()> {
    match compression.codec() {
        StreamCompression::None => {
            let mut buf = BufWriter::with_capacity(STREAM_BUF_CAP, writer);
            emitter.emit(&mut buf)?;
            buf.flush()
        }
        #[cfg(feature = "compression")]
        StreamCompression::Gzip => {
            let level = Compression::new(compression.level());
            run_flate_encoder(GzEncoder::new(writer, level), emitter, GzEncoder::finish)
        }
        #[cfg(feature = "compression")]
        StreamCompression::Zlib => {
            let level = Compression::new(compression.level());
            run_flate_encoder(
                ZlibEncoder::new(writer, level),
                emitter,
                ZlibEncoder::finish,
            )
        }
        #[cfg(feature = "compression")]
        StreamCompression::Deflate => {
            let level = Compression::new(compression.level());
            run_flate_encoder(
                DeflateEncoder::new(writer, level),
                emitter,
                DeflateEncoder::finish,
            )
        }
        #[cfg(not(feature = "compression"))]
        StreamCompression::Gzip | StreamCompression::Zlib | StreamCompression::Deflate => {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "streaming compression requires the `compression` Cargo feature on `spolia`",
            ))
        }
    }
}

/// Streams a borrowed [`AnalysisReport`] through an optional pure-Rust compression sink.
pub(crate) fn write_compressed_report<W: Write>(
    report: &AnalysisReport,
    plans: &[ItemStreamPlan],
    raw_body: Option<&[u8]>,
    writer: W,
    compact: bool,
    compression: CompressionOptions,
) -> io::Result<()> {
    dispatch_compressed(
        writer,
        compression,
        BorrowedReportEmitter {
            report,
            plans,
            raw_body,
            compact,
        },
    )
}

/// Streams an owned [`AnalysisReport`] through an optional pure-Rust compression sink,
/// dropping items progressively as they finish serializing.
pub(crate) fn write_compressed_report_owned<W: Write>(
    report: AnalysisReport,
    plans: Vec<ItemStreamPlan>,
    raw_body: Option<&[u8]>,
    writer: W,
    compact: bool,
    compression: CompressionOptions,
) -> io::Result<()> {
    dispatch_compressed(
        writer,
        compression,
        OwnedReportEmitter {
            report,
            plans,
            raw_body,
            compact,
        },
    )
}

/// Streams a borrowed [`AnalysisReport`] as standalone HTML through an optional compression sink.
pub(crate) fn write_compressed_html_report<W: Write>(
    report: &AnalysisReport,
    plans: &[ItemStreamPlan],
    raw_body: Option<&[u8]>,
    writer: W,
    compression: CompressionOptions,
) -> io::Result<()> {
    dispatch_compressed(
        writer,
        compression,
        BorrowedHtmlEmitter {
            report,
            plans,
            raw_body,
        },
    )
}

/// Streams an owned [`AnalysisReport`] as standalone HTML through an optional compression sink,
/// dropping items progressively as they finish serializing.
pub(crate) fn write_compressed_html_report_owned<W: Write>(
    report: AnalysisReport,
    plans: Vec<ItemStreamPlan>,
    raw_body: Option<&[u8]>,
    writer: W,
    compression: CompressionOptions,
) -> io::Result<()> {
    dispatch_compressed(
        writer,
        compression,
        OwnedHtmlEmitter {
            report,
            plans,
            raw_body,
        },
    )
}

impl AnalysisReport {
    /// Streams canonical Schema v1 UTF-8 JSON through `compression` directly into `writer`.
    ///
    /// Decompressing the resulting stream produces byte-for-byte identical JSON to
    /// [`Self::write_json_to`].
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing, finalizing compression framing, or flushing fails,
    /// or [`std::io::ErrorKind::Unsupported`] when `compression` is enabled without the Cargo
    /// `compression` feature.
    pub fn write_compressed_json_to<W: Write>(
        &self,
        writer: W,
        compact: bool,
        compression: CompressionOptions,
    ) -> io::Result<()> {
        write_compressed_report(self, &[], None, writer, compact, compression)
    }

    /// Consumes `self` and streams canonical Schema v1 UTF-8 JSON through `compression` directly
    /// into `writer`, dropping each [`crate::AnalysisItem`] progressively as it finishes streaming.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing, finalizing compression framing, or flushing fails,
    /// or [`std::io::ErrorKind::Unsupported`] when `compression` is enabled without the Cargo
    /// `compression` feature.
    pub fn into_compressed_json_writer<W: Write>(
        self,
        writer: W,
        compact: bool,
        compression: CompressionOptions,
    ) -> io::Result<()> {
        write_compressed_report_owned(self, Vec::new(), None, writer, compact, compression)
    }

    /// Streams a standalone interactive HTML block-heatmap report through `compression` directly
    /// into `writer`.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing, finalizing compression framing, or flushing fails,
    /// or [`std::io::ErrorKind::Unsupported`] when compression is requested without the Cargo
    /// `compression` feature.
    pub fn write_compressed_html_to<W: Write>(
        &self,
        writer: W,
        compression: CompressionOptions,
    ) -> io::Result<()> {
        write_compressed_html_report(self, &[], None, writer, compression)
    }

    /// Consumes `self` and streams a standalone interactive HTML block-heatmap report through
    /// `compression` directly into `writer`, dropping items progressively as they finish.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing, finalizing compression framing, or flushing fails,
    /// or [`std::io::ErrorKind::Unsupported`] when compression is requested without the Cargo
    /// `compression` feature.
    pub fn into_compressed_html_writer<W: Write>(
        self,
        writer: W,
        compression: CompressionOptions,
    ) -> io::Result<()> {
        write_compressed_html_report_owned(self, Vec::new(), None, writer, compression)
    }
}
