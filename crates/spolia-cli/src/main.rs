//! Thin command-line wrapper around the zero-I/O [`spolia::Engine`].
//!
//! Isolates filesystem and stdin/stdout I/O from `spolia` while exposing `analyze` and `media` subcommands.

#![forbid(unsafe_code)]

mod cli;

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use base64::write::EncoderWriter;
use clap::Parser;
use cli::{AnalyzeArgs, Cli, Command, MediaArgs};
use serde_json::Value;
use spolia::{
    AnalysisDetail, AnalysisInput, CompressionOptions, CountingMode, DEFAULT_COMPRESSION_LEVEL,
    Engine, Locale, MAX_ANALYZE_BODY_BYTES, MediaBinaryOutcome, MediaBinaryStatus, MediaUrlPolicy,
    StreamCompression,
};

const READ_CHUNK_BYTES: usize = 65_536;
const MAX_INITIAL_CAP_HINT_BYTES: usize = 8 * 1024 * 1024;
const MAX_OVERSIZED_WHITESPACE_SCAN_BYTES: usize = 8 * 1024 * 1024;
const MAX_AUX_CONFIG_FILE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
enum BoundedPayload {
    Bytes(Vec<u8>),
    OversizedNonEmpty,
}

enum BoundedReadOutcome {
    WithinLimit(Vec<u8>),
    Exceeded {
        prefix_all_whitespace: bool,
        probe_all_whitespace: bool,
        probe_len: usize,
    },
}

fn read_retry_eintr<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        match reader.read(buf) {
            Ok(n) => return Ok(n),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
}

fn read_up_to_limit<R: Read>(
    reader: &mut R,
    limit: usize,
    size_hint: Option<u64>,
) -> io::Result<BoundedReadOutcome> {
    let initial_cap = size_hint
        .filter(|&len| len <= limit as u64)
        .map_or(0, |len| (len as usize).min(MAX_INITIAL_CAP_HINT_BYTES));
    let mut buf = Vec::with_capacity(initial_cap);
    let mut scratch = [0u8; READ_CHUNK_BYTES];

    while buf.len() < limit {
        let to_read = scratch.len().min(limit - buf.len());
        let n = read_retry_eintr(reader, &mut scratch[..to_read])?;
        if n == 0 {
            return Ok(BoundedReadOutcome::WithinLimit(buf));
        }
        if buf.capacity() - buf.len() < n {
            let target_cap = buf
                .capacity()
                .max(8 * 1024)
                .saturating_mul(2)
                .max(buf.len() + n)
                .min(limit);
            buf.reserve_exact(target_cap - buf.len());
        }
        buf.extend_from_slice(&scratch[..n]);
    }

    let probe_len = read_retry_eintr(reader, &mut scratch)?;
    if probe_len == 0 {
        return Ok(BoundedReadOutcome::WithinLimit(buf));
    }
    let prefix_all_whitespace = buf.iter().all(u8::is_ascii_whitespace);
    drop(buf);
    let probe_all_whitespace = scratch[..probe_len].iter().all(u8::is_ascii_whitespace);
    Ok(BoundedReadOutcome::Exceeded {
        prefix_all_whitespace,
        probe_all_whitespace,
        probe_len,
    })
}

fn read_bounded_reader_with_hint<R: Read>(
    mut reader: R,
    max_body_bytes: usize,
    size_hint: Option<u64>,
) -> io::Result<BoundedPayload> {
    match read_up_to_limit(&mut reader, max_body_bytes, size_hint)? {
        BoundedReadOutcome::WithinLimit(buf) => Ok(BoundedPayload::Bytes(buf)),
        BoundedReadOutcome::Exceeded {
            prefix_all_whitespace,
            probe_all_whitespace,
            probe_len,
        } => {
            if !prefix_all_whitespace || !probe_all_whitespace {
                return Ok(BoundedPayload::OversizedNonEmpty);
            }
            let mut scanned_extra = probe_len;
            let mut scratch = [0u8; READ_CHUNK_BYTES];
            while scanned_extra <= MAX_OVERSIZED_WHITESPACE_SCAN_BYTES {
                let n = read_retry_eintr(&mut reader, &mut scratch)?;
                if n == 0 {
                    return Ok(BoundedPayload::Bytes(Vec::new()));
                }
                if !scratch[..n].iter().all(u8::is_ascii_whitespace) {
                    return Ok(BoundedPayload::OversizedNonEmpty);
                }
                scanned_extra = scanned_extra.saturating_add(n);
            }
            Ok(BoundedPayload::OversizedNonEmpty)
        }
    }
}

#[cfg(test)]
fn read_bounded_reader<R: Read>(reader: R, max_body_bytes: usize) -> io::Result<BoundedPayload> {
    read_bounded_reader_with_hint(reader, max_body_bytes, None)
}

fn read_bounded_byte_source(source: &str, max_body_bytes: usize) -> Result<BoundedPayload> {
    if source == "-" {
        return read_bounded_reader_with_hint(io::stdin().lock(), max_body_bytes, None)
            .context("failed to read request payload from stdin");
    }
    let file =
        File::open(source).with_context(|| format!("failed to open input file '{source}'"))?;
    let size_hint = file
        .metadata()
        .ok()
        .filter(fs::Metadata::is_file)
        .map(|meta| meta.len());
    read_bounded_reader_with_hint(file, max_body_bytes, size_hint)
        .with_context(|| format!("failed to read input file '{source}'"))
}

fn read_bounded_utf8_file(path: &Path, max_bytes: usize, label: &str) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open {label} '{}'", path.display()))?;
    let size_hint = file
        .metadata()
        .ok()
        .filter(fs::Metadata::is_file)
        .map(|meta| meta.len());
    if size_hint.is_some_and(|len| len > max_bytes as u64) {
        bail!(
            "{label} '{}' exceeds maximum size of {max_bytes} bytes",
            path.display()
        );
    }
    match read_up_to_limit(&mut file, max_bytes, size_hint)
        .with_context(|| format!("failed to read {label} '{}'", path.display()))?
    {
        BoundedReadOutcome::WithinLimit(bytes) => String::from_utf8(bytes)
            .with_context(|| format!("failed to decode UTF-8 in {label} '{}'", path.display())),
        BoundedReadOutcome::Exceeded { .. } => bail!(
            "{label} '{}' exceeds maximum size of {max_bytes} bytes",
            path.display()
        ),
    }
}

fn parse_usage_arg(raw: &str) -> Result<Value> {
    let json_text = if let Some(path) = raw.strip_prefix('@') {
        read_bounded_utf8_file(Path::new(path), MAX_AUX_CONFIG_FILE_BYTES, "usage file")?
    } else {
        raw.to_string()
    };
    serde_json::from_str(&json_text).context("failed to parse --usage JSON")
}

struct EngineBuildOpts<'a> {
    locale: Locale,
    detail: AnalysisDetail,
    include_insights: bool,
    max_content_chars: Option<usize>,
    media_url_policy: MediaUrlPolicy,
    max_media_url_chars: Option<usize>,
    max_body_bytes: Option<usize>,
    bpe_max_threads: Option<usize>,
    bpe_global_budget: Option<usize>,
    harness_packs: &'a [PathBuf],
    prepend_harness_packs: &'a [PathBuf],
    disabled_harness_rules: &'a [String],
    without_builtin_harness: bool,
}

fn build_engine(opts: EngineBuildOpts<'_>) -> Result<Engine> {
    let mut builder = Engine::builder()
        .locale(opts.locale)
        .detail(opts.detail)
        .include_insights(opts.include_insights)
        .max_content_chars(opts.max_content_chars)
        .media_url_policy(opts.media_url_policy);
    if let Some(limit) = opts.max_media_url_chars {
        builder = builder.max_media_url_chars(Some(limit));
    }
    if let Some(limit) = opts.max_body_bytes {
        builder = builder.max_body_bytes(limit);
    }
    if let Some(threads) = opts.bpe_max_threads {
        builder = builder.bpe_max_threads(threads);
    }
    if let Some(budget) = opts.bpe_global_budget {
        builder = builder.bpe_global_budget(budget);
    }
    if opts.without_builtin_harness {
        builder = builder.without_builtin_harness();
    }
    for rule_name in opts.disabled_harness_rules {
        builder = builder.disable_harness_rule(rule_name);
    }
    for pack_path in opts.prepend_harness_packs {
        let raw = read_bounded_utf8_file(
            pack_path,
            MAX_AUX_CONFIG_FILE_BYTES,
            "prepended harness pack",
        )?;
        builder = builder.prepend_harness_pack_json(&raw).with_context(|| {
            format!(
                "failed to parse prepended harness pack '{}'",
                pack_path.display()
            )
        })?;
    }
    for pack_path in opts.harness_packs {
        let raw = read_bounded_utf8_file(pack_path, MAX_AUX_CONFIG_FILE_BYTES, "harness pack")?;
        builder = builder
            .with_harness_pack_json(&raw)
            .with_context(|| format!("failed to parse harness pack '{}'", pack_path.display()))?;
    }
    builder.build().context("failed to build spolia engine")
}

fn build_analysis_input(
    args: &AnalyzeArgs,
    max_body_bytes: usize,
) -> Result<(AnalysisInput, Option<BoundedPayload>)> {
    let mut input = if let Some(ref envelope_path) = args.envelope {
        let max_envelope_bytes = max_body_bytes.saturating_add(MAX_AUX_CONFIG_FILE_BYTES);
        let raw = read_bounded_utf8_file(envelope_path, max_envelope_bytes, "envelope")?;
        serde_json::from_str::<AnalysisInput>(&raw)
            .with_context(|| format!("failed to parse envelope '{}'", envelope_path.display()))?
    } else {
        AnalysisInput {
            request_id: "cli".to_string(),
            ..AnalysisInput::default()
        }
    };

    let raw_body_bytes = if let Some(ref input_src) = args.input {
        input.request_body = None;
        Some(read_bounded_byte_source(input_src, max_body_bytes)?)
    } else {
        None
    };
    if let Some(ref request_id) = args.request_id {
        input.request_id = request_id.clone();
    }
    if let Some(ref model) = args.model {
        input.model_name = model.clone();
    }
    if let Some(ref upstream_model) = args.upstream_model {
        input.upstream_model_name = Some(upstream_model.clone());
    }
    if let Some(ref scope) = args.scope {
        input.scope = Some(scope.clone());
    }
    if let Some(ref capability) = args.capability {
        input.capability = Some(capability.clone());
    }
    if let Some(ref endpoint) = args.endpoint {
        input.request_endpoint = Some(endpoint.clone());
    }
    if let Some(context_window) = args.context_window {
        input.context_window = Some(context_window);
    }
    if let Some(prompt_tokens) = args.prompt_tokens {
        input.prompt_tokens = Some(prompt_tokens);
    }
    if let Some(completion_tokens) = args.completion_tokens {
        input.completion_tokens = Some(completion_tokens);
    }
    if let Some(cache_read_tokens) = args.cache_read_tokens {
        input.cache_read_tokens = Some(cache_read_tokens);
    }
    if let Some(cache_rate) = args.cache_rate {
        input.cache_rate = Some(cache_rate);
    }
    if let Some(ref usage_arg) = args.usage {
        input.usage = Some(parse_usage_arg(usage_arg)?);
    }
    Ok((input, raw_body_bytes))
}

fn write_media_outcome_json<W: Write>(mut writer: W, outcome: &MediaBinaryOutcome) -> Result<()> {
    writer.write_all(b"{\n  \"status\": ")?;
    serde_json::to_writer(&mut writer, &outcome.status)?;
    if let Some(ref m) = outcome.media {
        writer.write_all(b",\n  \"media\": {\n    \"slot\": ")?;
        serde_json::to_writer(&mut writer, &m.slot)?;
        writer.write_all(b",\n    \"type\": ")?;
        serde_json::to_writer(&mut writer, &m.media_type)?;
        writer.write_all(b",\n    \"mime_type\": ")?;
        serde_json::to_writer(&mut writer, &m.mime_type)?;
        writer.write_all(b",\n    \"byte_len\": ")?;
        serde_json::to_writer(&mut writer, &m.data.len())?;
        writer.write_all(b",\n    \"data_base64\": \"")?;
        {
            let mut enc =
                EncoderWriter::new(&mut writer, &base64::engine::general_purpose::STANDARD);
            enc.write_all(&m.data)?;
            enc.finish()?;
        }
        writer.write_all(b"\"\n  }\n}\n")?;
    } else {
        writer.write_all(b",\n  \"media\": null\n}\n")?;
    }
    Ok(())
}

fn write_binary_output(path: &Path, data: &[u8]) -> Result<()> {
    fs::write(path, data).with_context(|| format!("failed to write '{}'", path.display()))
}

fn resolve_analyze_compression(args: &AnalyzeArgs) -> Result<CompressionOptions> {
    let codec = args
        .compress
        .map(StreamCompression::from)
        .unwrap_or_else(|| {
            args.output
                .as_deref()
                .filter(|p| *p != Path::new("-"))
                .map_or(
                    StreamCompression::None,
                    StreamCompression::from_path_extension,
                )
        });
    let level = args.compress_level.unwrap_or(DEFAULT_COMPRESSION_LEVEL);
    CompressionOptions::with_level(codec, level).context("invalid compression options")
}

fn stream_analyze_to_writer<W: Write>(args: &AnalyzeArgs, mut writer: W) -> Result<()> {
    let compression = resolve_analyze_compression(args)?;
    let detail = if args.summary_only {
        AnalysisDetail::SummaryOnly
    } else {
        AnalysisDetail::Full
    };
    let engine = build_engine(EngineBuildOpts {
        locale: args.locale.into(),
        detail,
        include_insights: !args.no_insights,
        max_content_chars: args.max_content_chars,
        media_url_policy: args.media_url_policy.into(),
        max_media_url_chars: args.max_media_url_chars,
        max_body_bytes: args.max_body_bytes,
        bpe_max_threads: args.bpe_max_threads,
        bpe_global_budget: args.bpe_global_budget,
        harness_packs: &args.harness_packs,
        prepend_harness_packs: &args.prepend_harness_packs,
        disabled_harness_rules: &args.disabled_harness_rules,
        without_builtin_harness: args.without_builtin_harness,
    })?;
    let (mut input, raw_body_bytes) = build_analysis_input(args, engine.max_body_bytes())?;
    match raw_body_bytes {
        Some(BoundedPayload::Bytes(ref bytes)) => {
            engine.analyze_to_compressed_writer(
                &mut writer,
                &input,
                Some(bytes),
                None,
                args.compact,
                compression,
            )?;
        }
        Some(BoundedPayload::OversizedNonEmpty) => {
            if input.forced_counting_mode.is_none() {
                input.forced_counting_mode = Some(CountingMode::Oversized);
            }
            engine.analyze_to_compressed_writer(
                &mut writer,
                &input,
                None,
                None,
                args.compact,
                compression,
            )?;
        }
        None => {
            let body_ref = input.request_body.as_deref().map(str::as_bytes);
            engine.analyze_to_compressed_writer(
                &mut writer,
                &input,
                body_ref,
                None,
                args.compact,
                compression,
            )?;
        }
    }
    if !compression.codec().is_compressed() {
        writeln!(writer)?;
    }
    Ok(())
}

#[cfg(test)]
fn run_analyze(args: &AnalyzeArgs) -> Result<String> {
    let mut buf = Vec::new();
    stream_analyze_to_writer(args, &mut buf)?;
    Ok(String::from_utf8(buf)?)
}

fn resolve_media_outcome(args: &MediaArgs) -> Result<MediaBinaryOutcome> {
    let engine = build_engine(EngineBuildOpts {
        locale: Locale::En,
        detail: AnalysisDetail::Full,
        include_insights: false,
        max_content_chars: None,
        media_url_policy: MediaUrlPolicy::Preserve,
        max_media_url_chars: None,
        max_body_bytes: args.max_body_bytes,
        bpe_max_threads: None,
        bpe_global_budget: None,
        harness_packs: &[],
        prepend_harness_packs: &[],
        disabled_harness_rules: &[],
        without_builtin_harness: false,
    })?;
    let limit = args.max_body_bytes.unwrap_or(MAX_ANALYZE_BODY_BYTES);
    let outcome = match read_bounded_byte_source(&args.input, limit)? {
        BoundedPayload::Bytes(body) => {
            engine.extract_media_binary_bytes(Some(&body), args.slot, args.endpoint.as_deref())
        }
        BoundedPayload::OversizedNonEmpty => {
            MediaBinaryOutcome::degraded(MediaBinaryStatus::Oversized)
        }
    };
    Ok(outcome)
}

fn handle_media_output<W: Write>(
    args: &MediaArgs,
    outcome: &MediaBinaryOutcome,
    writer: W,
) -> Result<bool> {
    if let Some(ref out_path) = args.output {
        if outcome.status != MediaBinaryStatus::Ok {
            bail!(
                "media extraction for slot {} failed with status {:?}",
                args.slot,
                outcome.status
            );
        }
        if let Some(ref media) = outcome.media {
            write_binary_output(out_path, &media.data)?;
        }
        return Ok(false);
    }
    write_media_outcome_json(writer, outcome)?;
    Ok(true)
}

#[cfg(test)]
fn run_media(args: &MediaArgs) -> Result<Option<String>> {
    let outcome = resolve_media_outcome(args)?;
    let mut buf = Vec::new();
    if handle_media_output(args, &outcome, &mut buf)? {
        Ok(Some(String::from_utf8(buf)?))
    } else {
        Ok(None)
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Analyze(args) => {
            if let Some(out_path) = args.output.as_deref().filter(|p| *p != Path::new("-")) {
                let file = File::create(out_path)
                    .with_context(|| format!("failed to create '{}'", out_path.display()))?;
                let mut writer = BufWriter::new(file);
                stream_analyze_to_writer(&args, &mut writer)?;
                writer.flush()?;
            } else {
                let mut stdout = BufWriter::new(io::stdout().lock());
                stream_analyze_to_writer(&args, &mut stdout)?;
                stdout.flush()?;
            }
        }
        Command::Media(args) => {
            let outcome = resolve_media_outcome(&args)?;
            let mut stdout = BufWriter::new(io::stdout().lock());
            if handle_media_output(&args, &outcome, &mut stdout)? {
                stdout.flush()?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
