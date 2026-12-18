//! Integration tests for pure-Rust zero-copy streaming compression (`gzip`, `zlib`, `deflate`).
//!
//! Verifies bit-for-bit round-trip `serde_json` parity across codecs, levels, compact/pretty
//! modes, `Full`/`SummaryOnly` modes, high compression ratios, and mid-stream error propagation.

#![forbid(unsafe_code)]

use std::io::{self, Read, Write};
use std::path::Path;

use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use spolia::{
    AnalysisDetail, AnalysisInput, CompressionOptions, Engine, MAX_COMPRESSION_LEVEL,
    StreamCompression,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn decompress_stream(codec: StreamCompression, compressed: &[u8]) -> TestResult<Vec<u8>> {
    let mut out = Vec::new();
    match codec {
        StreamCompression::None => out.extend_from_slice(compressed),
        StreamCompression::Gzip => {
            assert!(
                compressed.starts_with(&[0x1f, 0x8b]),
                "gzip stream must start with RFC 1952 magic bytes"
            );
            GzDecoder::new(compressed).read_to_end(&mut out)?;
        }
        StreamCompression::Zlib => {
            ZlibDecoder::new(compressed).read_to_end(&mut out)?;
        }
        StreamCompression::Deflate => {
            DeflateDecoder::new(compressed).read_to_end(&mut out)?;
        }
        other => return Err(format!("unexpected codec {other:?}").into()),
    }
    Ok(out)
}

fn sample_input() -> AnalysisInput {
    AnalysisInput {
        request_id: "compress-parity".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        context_window: Some(128_000),
        prompt_tokens: Some(420),
        cache_read_tokens: Some(200),
        ..AnalysisInput::default()
    }
}

fn sample_body() -> TestResult<Vec<u8>> {
    Ok(serde_json::to_vec(&serde_json::json!({
        "model": "gpt-4o",
        "messages": [
            {
                "role": "system",
                "content": "Pinned system prompt with escapes \"quote\" \\ slash \n and emoji 🚀.\n<file path=\"src/app.rs\">fn main() { println!(\"hello\"); }</file>"
            },
            {
                "role": "user",
                "content": "Summarize all modules and keep output structured."
            }
        ]
    }))?)
}

#[test]
fn compressed_streaming_matches_serde_json_bit_for_bit_across_all_codecs_and_modes() -> TestResult {
    let engine = Engine::new()?;
    let input = sample_input();
    let body = sample_body()?;

    let codecs = [
        StreamCompression::None,
        StreamCompression::Gzip,
        StreamCompression::Zlib,
        StreamCompression::Deflate,
    ];
    let levels = [0u32, 1, 6, MAX_COMPRESSION_LEVEL];

    for detail in [AnalysisDetail::Full, AnalysisDetail::SummaryOnly] {
        let report = match detail {
            AnalysisDetail::Full => engine.analyze_bytes(&input, Some(&body)),
            AnalysisDetail::SummaryOnly => engine.analyze_summary_bytes(&input, Some(&body)),
            other => return Err(format!("unexpected detail {other:?}").into()),
        };
        for compact in [true, false] {
            let expected = if compact {
                serde_json::to_vec(&report)?
            } else {
                serde_json::to_vec_pretty(&report)?
            };

            for codec in codecs {
                for &level in &levels {
                    let opts = CompressionOptions::with_level(codec, level)?;

                    let mut streamed = Vec::new();
                    engine.analyze_to_compressed_writer(
                        &mut streamed,
                        &input,
                        Some(&body),
                        Some(detail),
                        compact,
                        opts,
                    )?;
                    assert_eq!(decompress_stream(codec, &streamed)?, expected);

                    let mut dual_streamed = Vec::new();
                    let hot = engine.analyze_dual_to_compressed_writer(
                        &mut dual_streamed,
                        &input,
                        Some(&body),
                        Some(detail),
                        compact,
                        opts,
                    )?;
                    assert_eq!(hot.prompt_tokens, report.summary.prompt_tokens);
                    assert_eq!(decompress_stream(codec, &dual_streamed)?, expected);

                    let compressed_bytes = engine.analyze_compressed_json_bytes(
                        &input,
                        Some(&body),
                        Some(detail),
                        compact,
                        opts,
                    )?;
                    assert_eq!(decompress_stream(codec, &compressed_bytes)?, expected);

                    let dual_bytes = engine.analyze_dual_compressed_bytes(
                        &input,
                        Some(&body),
                        Some(detail),
                        compact,
                        opts,
                    )?;
                    assert_eq!(dual_bytes.summary, hot);
                    assert_eq!(decompress_stream(codec, &dual_bytes.json)?, expected);

                    let mut from_report = Vec::new();
                    report.write_compressed_json_to(&mut from_report, compact, opts)?;
                    assert_eq!(decompress_stream(codec, &from_report)?, expected);

                    let mut from_owned = Vec::new();
                    report
                        .clone()
                        .into_compressed_json_writer(&mut from_owned, compact, opts)?;
                    assert_eq!(decompress_stream(codec, &from_owned)?, expected);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn gzip_streaming_achieves_high_compression_ratio_on_large_repetitive_agent_context() -> TestResult
{
    let engine = Engine::new()?;
    let input = sample_input();
    let repeated_log = "2026-12-21T12:00:00Z INFO agent::tool_call status=ok bytes=1024 path=/workspace/src/engine.rs\n"
        .repeat(30_000);
    let body = serde_json::to_vec(&serde_json::json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": repeated_log}],
    }))?;

    let plain = engine.analyze_json_bytes(&input, Some(&body), Some(AnalysisDetail::Full), true)?;
    let mut gz = Vec::new();
    let summary = engine.analyze_dual_to_compressed_writer(
        &mut gz,
        &input,
        Some(&body),
        Some(AnalysisDetail::Full),
        true,
        CompressionOptions::gzip(),
    )?;

    assert!(summary.supported);
    assert!(plain.len() > 2_000_000);
    assert!(
        gz.len() * 10 < plain.len(),
        "expected >= 10x compression on repetitive log payload (plain={}, gz={})",
        plain.len(),
        gz.len()
    );
    assert_eq!(decompress_stream(StreamCompression::Gzip, &gz)?, plain);
    Ok(())
}

#[test]
fn compression_metadata_validation_and_writer_error_propagation() -> TestResult {
    assert_eq!(StreamCompression::None.as_str(), "none");
    assert_eq!(StreamCompression::Gzip.as_str(), "gzip");
    assert_eq!(StreamCompression::Zlib.as_str(), "zlib");
    assert_eq!(StreamCompression::Deflate.as_str(), "deflate");
    assert_eq!(StreamCompression::None.content_encoding(), None);
    assert_eq!(StreamCompression::Gzip.content_encoding(), Some("gzip"));
    assert_eq!(StreamCompression::Zlib.content_encoding(), Some("deflate"));
    assert_eq!(
        StreamCompression::Deflate.content_encoding(),
        Some("deflate")
    );

    assert_eq!(
        StreamCompression::parse_ascii("GZ"),
        Some(StreamCompression::Gzip)
    );
    assert_eq!(
        StreamCompression::parse_ascii("identity"),
        Some(StreamCompression::None)
    );
    assert_eq!(StreamCompression::parse_ascii("lz4"), None);

    assert_eq!(
        StreamCompression::from_path_extension(Path::new("audit.json.gz")),
        StreamCompression::Gzip
    );
    assert_eq!(
        StreamCompression::from_path_extension(Path::new("AUDIT.GZIP")),
        StreamCompression::Gzip
    );
    assert_eq!(
        StreamCompression::from_path_extension(Path::new("audit.zlib")),
        StreamCompression::Zlib
    );
    assert_eq!(
        StreamCompression::from_path_extension(Path::new("audit.deflate")),
        StreamCompression::Deflate
    );
    assert_eq!(
        StreamCompression::from_path_extension(Path::new("audit.json")),
        StreamCompression::None
    );

    assert!(CompressionOptions::with_level(StreamCompression::Gzip, 10).is_err());
    let parsed: CompressionOptions = serde_json::from_str(r#"{"codec":"gzip","level":3}"#)?;
    assert_eq!(parsed.codec(), StreamCompression::Gzip);
    assert_eq!(parsed.level(), 3);
    assert!(serde_json::from_str::<CompressionOptions>(r#"{"codec":"gzip","level":11}"#).is_err());

    struct FailingWriter {
        budget: usize,
    }
    impl Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.budget == 0 {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "sink full"));
            }
            let n = buf.len().min(self.budget);
            self.budget -= n;
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "flush failed"))
        }
    }

    let engine = Engine::new()?;
    let input = sample_input();
    let body = sample_body()?;
    let res = engine.analyze_to_compressed_writer(
        FailingWriter { budget: 16 },
        &input,
        Some(&body),
        None,
        true,
        CompressionOptions::gzip(),
    );
    let Err(err) = res else {
        return Err("failing sink must propagate I/O error during write or trailer finish".into());
    };
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    Ok(())
}
