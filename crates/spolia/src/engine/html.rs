//! Zero-copy streaming HTML block-heatmap and format-dispatched entry points on [`Engine`].
//!
//! Keeps offline interactive HTML rendering orthogonal to core request analysis while preserving
//! single-pass zero-copy streaming and optional `flate2` compression parity.

use std::io::{self, Write};

use super::Engine;
use crate::error::SpoliaError;
use crate::pipeline::analyze::{StreamableAnalysis, run_analysis_for_json_stream};
use crate::pipeline::compressed_stream::{
    write_compressed_html_report_owned, write_compressed_report_owned,
};
use crate::pipeline::html_stream::{estimate_report_html_capacity, write_report_html_owned};
use crate::pipeline::ingress::RawBody;
use crate::types::{AnalysisDetail, AnalysisInput, CompressionOptions, OutputFormat};

impl Engine {
    fn prepare_streamable<'a>(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&'a [u8]>,
        detail_override: Option<AnalysisDetail>,
    ) -> StreamableAnalysis<'a> {
        let detail = detail_override.unwrap_or(self.opts.detail);
        let env = self.analyze_env(self.opts.include_insights);
        run_analysis_for_json_stream(&env, input, RawBody::Bytes(raw_body), detail)
    }

    /// Analyzes borrowed raw bytes and serializes a self-contained interactive HTML block-heatmap
    /// report in a single pre-sized UTF-8 byte vector.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] if HTML serialization fails.
    pub fn analyze_html_bytes(
        &self,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
    ) -> Result<Vec<u8>, SpoliaError> {
        let out = self.prepare_streamable(input, raw_body, detail_override);
        let mut buf = Vec::with_capacity(estimate_report_html_capacity(
            &out.report,
            &out.stream_plans,
        ));
        write_report_html_owned(out.report, out.stream_plans, out.raw_body_bytes, &mut buf)
            .map_err(|err| {
                SpoliaError::InvalidConfig(format!("failed to serialize HTML report: {err}"))
            })?;
        Ok(buf)
    }

    /// Analyzes borrowed raw bytes and streams a self-contained interactive HTML block-heatmap
    /// report directly into `writer` without buffering intermediate report JSON in RAM.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing to or flushing `writer` fails.
    pub fn analyze_html_to_writer<W: Write>(
        &self,
        writer: W,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
    ) -> io::Result<()> {
        self.analyze_html_to_compressed_writer(
            writer,
            input,
            raw_body,
            detail_override,
            CompressionOptions::none(),
        )
    }

    /// Analyzes borrowed raw bytes and streams a self-contained interactive HTML block-heatmap
    /// report through `compression` directly into `writer`.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing, finalizing compression framing, or flushing fails,
    /// or [`std::io::ErrorKind::Unsupported`] when compression is requested without the
    /// `compression` Cargo feature.
    pub fn analyze_html_to_compressed_writer<W: Write>(
        &self,
        writer: W,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        compression: CompressionOptions,
    ) -> io::Result<()> {
        let out = self.prepare_streamable(input, raw_body, detail_override);
        write_compressed_html_report_owned(
            out.report,
            out.stream_plans,
            out.raw_body_bytes,
            writer,
            compression,
        )
    }

    /// Analyzes borrowed raw bytes and streams either Schema v1 JSON or an interactive HTML
    /// block-heatmap report through `compression` directly into `writer`.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing, finalizing compression framing, or flushing fails,
    /// or [`std::io::ErrorKind::Unsupported`] when compression is requested without the
    /// `compression` Cargo feature.
    #[expect(clippy::too_many_arguments)]
    pub fn analyze_formatted_to_compressed_writer<W: Write>(
        &self,
        writer: W,
        input: &AnalysisInput,
        raw_body: Option<&[u8]>,
        detail_override: Option<AnalysisDetail>,
        format: OutputFormat,
        compact: bool,
        compression: CompressionOptions,
    ) -> io::Result<()> {
        let out = self.prepare_streamable(input, raw_body, detail_override);
        match format {
            OutputFormat::Json => write_compressed_report_owned(
                out.report,
                out.stream_plans,
                out.raw_body_bytes,
                writer,
                compact,
                compression,
            ),
            OutputFormat::Html => write_compressed_html_report_owned(
                out.report,
                out.stream_plans,
                out.raw_body_bytes,
                writer,
                compression,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_compressed_writer_honors_compression_feature() {
        let engine = Engine::new().expect("engine builds");
        let input = AnalysisInput {
            request_id: "html-unit".into(),
            model_name: "gpt-4o".into(),
            ..AnalysisInput::default()
        };
        let body = br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hello html"}]}"#;

        let mut plain = Vec::new();
        engine
            .analyze_html_to_writer(&mut plain, &input, Some(body), None)
            .expect("plain html writer succeeds");
        assert!(plain.starts_with(b"<!DOCTYPE html>"));
        assert!(plain.ends_with(b"</html>\n"));

        let mut gz = Vec::new();
        let res = engine.analyze_html_to_compressed_writer(
            &mut gz,
            &input,
            Some(body),
            None,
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
