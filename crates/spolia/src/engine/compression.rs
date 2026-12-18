//! Compressed zero-copy streaming JSON entry points on [`Engine`] and validated level builders.
//!
//! Keeps compressed streaming codecs orthogonal to core analysis orchestration while eliminating
//! intermediate multi-megabyte uncompressed JSON buffers.

use std::io::{self, Write};

use super::{DualTrackOutput, Engine};
use crate::error::SpoliaError;
use crate::pipeline::analyze::{StreamableAnalysis, run_analysis_for_json_stream};
use crate::pipeline::compressed_stream::write_compressed_report_owned;
use crate::pipeline::ingress::RawBody;
use crate::pipeline::stream_plan::estimate_report_json_capacity;
use crate::types::{
    AnalysisDetail, AnalysisInput, CompressionOptions, MAX_COMPRESSION_LEVEL, ReportHotSummary,
    StreamCompression,
};

const MIN_COMPRESSED_BUF_CAP: usize = 4096;
const MAX_COMPRESSED_BUF_CAP: usize = 16 * 1024 * 1024;

fn stream_compressed_to_vec(
    out: StreamableAnalysis<'_>,
    compact: bool,
    compression: CompressionOptions,
) -> Result<Vec<u8>, SpoliaError> {
    let est = estimate_report_json_capacity(&out.report, &out.stream_plans, compact);
    let mut buf =
        Vec::with_capacity((est / 4).clamp(MIN_COMPRESSED_BUF_CAP, MAX_COMPRESSED_BUF_CAP));
    write_compressed_report_owned(
        out.report,
        out.stream_plans,
        out.raw_body_bytes,
        &mut buf,
        compact,
        compression,
    )
    .map_err(|err| SpoliaError::InvalidConfig(format!("failed to compress report: {err}")))?;
    Ok(buf)
}

impl CompressionOptions {
    /// Builds validated [`CompressionOptions`] for `codec` and effort `level` (`0..=9`).
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] when `level > MAX_COMPRESSION_LEVEL` (`9`).
    pub fn with_level(codec: StreamCompression, level: u32) -> Result<Self, SpoliaError> {
        Self::try_with_level(codec, level).ok_or_else(|| {
            SpoliaError::InvalidConfig(format!(
                "compression level {level} exceeds maximum supported level {MAX_COMPRESSION_LEVEL}"
            ))
        })
    }
}

impl Engine {
    /// Analyzes borrowed raw bytes and streams canonical Schema v1 UTF-8 JSON through
    /// `compression` directly into `writer` without materializing intermediate uncompressed JSON.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing, finalizing compression framing, or flushing fails,
    /// or [`std::io::ErrorKind::Unsupported`] when compression is requested without the
    /// `compression` Cargo feature.
    pub fn analyze_to_compressed_writer<W: Write>(
        &self,
        writer: W,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compact: bool,
        compression: CompressionOptions,
    ) -> io::Result<()> {
        let detail = detail_override.unwrap_or(self.opts.detail);
        let env = self.analyze_env(self.opts.include_insights);
        let out = run_analysis_for_json_stream(&env, input, RawBody::Bytes(raw_body), detail);
        write_compressed_report_owned(
            out.report,
            out.stream_plans,
            out.raw_body_bytes,
            writer,
            compact,
            compression,
        )
    }

    /// Analyzes borrowed raw bytes in a single pass, streaming canonical Schema v1 UTF-8 JSON
    /// through `compression` directly into `writer` and returning a zero-parse
    /// [`ReportHotSummary`].
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing, finalizing compression framing, or flushing fails,
    /// or [`std::io::ErrorKind::Unsupported`] when compression is requested without the
    /// `compression` Cargo feature.
    pub fn analyze_dual_to_compressed_writer<W: Write>(
        &self,
        writer: W,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compact: bool,
        compression: CompressionOptions,
    ) -> io::Result<ReportHotSummary> {
        let detail = detail_override.unwrap_or(self.opts.detail);
        let env = self.analyze_env(self.opts.include_insights);
        let out = run_analysis_for_json_stream(&env, input, RawBody::Bytes(raw_body), detail);
        let summary = ReportHotSummary::from_report(&out.report);
        write_compressed_report_owned(
            out.report,
            out.stream_plans,
            out.raw_body_bytes,
            writer,
            compact,
            compression,
        )?;
        Ok(summary)
    }

    /// Analyzes borrowed raw bytes and returns Schema v1 JSON bytes compressed with `compression`,
    /// streaming straight into the compressor without buffering uncompressed output in RAM.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if serialization or compression fails.
    pub fn analyze_compressed_json_bytes(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compact: bool,
        compression: CompressionOptions,
    ) -> Result<Vec<u8>, SpoliaError> {
        if !compression.codec().is_compressed() {
            return self.analyze_json_bytes(input, raw_body, detail_override, compact);
        }
        let detail = detail_override.unwrap_or(self.opts.detail);
        let env = self.analyze_env(self.opts.include_insights);
        let out = run_analysis_for_json_stream(&env, input, RawBody::Bytes(raw_body), detail);
        stream_compressed_to_vec(out, compact, compression)
    }

    /// Analyzes borrowed raw bytes in a single pass, returning both optionally compressed Schema
    /// v1 JSON bytes and a zero-parse [`ReportHotSummary`].
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if serialization or compression fails.
    pub fn analyze_dual_compressed_bytes(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compact: bool,
        compression: CompressionOptions,
    ) -> Result<DualTrackOutput, SpoliaError> {
        if !compression.codec().is_compressed() {
            return self.analyze_dual_bytes(input, raw_body, detail_override, compact);
        }
        let detail = detail_override.unwrap_or(self.opts.detail);
        let env = self.analyze_env(self.opts.include_insights);
        let out = run_analysis_for_json_stream(&env, input, RawBody::Bytes(raw_body), detail);
        let summary = ReportHotSummary::from_report(&out.report);
        let buf = stream_compressed_to_vec(out, compact, compression)?;
        Ok(DualTrackOutput::new(buf, summary))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compression_options_validates_level_and_feature_behavior() {
        assert!(CompressionOptions::with_level(StreamCompression::Gzip, 0).is_ok());
        assert!(CompressionOptions::with_level(StreamCompression::Gzip, 9).is_ok());
        assert!(CompressionOptions::with_level(StreamCompression::Gzip, 10).is_err());

        let engine = Engine::new().expect("engine builds");
        let input = AnalysisInput {
            request_id: "comp-unit".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        };
        let body = br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hello world"}]}"#;

        let mut plain = Vec::new();
        let summary = engine
            .analyze_dual_to_compressed_writer(
                &mut plain,
                &input,
                Some(body),
                None,
                true,
                CompressionOptions::none(),
            )
            .expect("uncompressed writer succeeds under all feature sets");
        assert!(summary.supported);
        assert!(!plain.is_empty());

        let mut gz = Vec::new();
        let res = engine.analyze_to_compressed_writer(
            &mut gz,
            &input,
            Some(body),
            None,
            true,
            CompressionOptions::gzip(),
        );
        #[cfg(feature = "compression")]
        {
            assert!(res.is_ok());
            assert!(gz.starts_with(&[0x1f, 0x8b]));
        }
        #[cfg(not(feature = "compression"))]
        {
            let err = res.expect_err("without compression feature gzip returns Unsupported");
            assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        }
    }
}
