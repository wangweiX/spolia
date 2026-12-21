//! Command-line argument schemas for the `spolia` binary.
//!
//! Isolates `clap` parser definitions and CLI locale mappings from streaming I/O execution in `main`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use spolia::{Locale, MediaUrlPolicy, OutputFormat, StreamCompression};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliOutputFormat {
    #[value(name = "json")]
    Json,
    #[value(name = "html", alias = "htm")]
    Html,
}

impl From<CliOutputFormat> for OutputFormat {
    fn from(value: CliOutputFormat) -> Self {
        match value {
            CliOutputFormat::Json => Self::Json,
            CliOutputFormat::Html => Self::Html,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliCompression {
    #[value(name = "none")]
    None,
    #[value(name = "gzip", alias = "gz")]
    Gzip,
    #[value(name = "zlib", alias = "zz")]
    Zlib,
    #[value(name = "deflate")]
    Deflate,
}

impl From<CliCompression> for StreamCompression {
    fn from(value: CliCompression) -> Self {
        match value {
            CliCompression::None => Self::None,
            CliCompression::Gzip => Self::Gzip,
            CliCompression::Zlib => Self::Zlib,
            CliCompression::Deflate => Self::Deflate,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub(crate) enum CliMediaUrlPolicy {
    #[value(name = "preserve")]
    Preserve,
    #[value(name = "strip-query", alias = "strip_query")]
    StripQuery,
    #[value(name = "redact")]
    Redact,
}

impl From<CliMediaUrlPolicy> for MediaUrlPolicy {
    fn from(value: CliMediaUrlPolicy) -> Self {
        match value {
            CliMediaUrlPolicy::Preserve => Self::Preserve,
            CliMediaUrlPolicy::StripQuery => Self::StripQuery,
            CliMediaUrlPolicy::Redact => Self::Redact,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub(crate) enum CliLocale {
    #[value(name = "en")]
    En,
    #[value(name = "zh-CN", alias = "zh-cn", alias = "zh")]
    ZhCn,
}

impl From<CliLocale> for Locale {
    fn from(value: CliLocale) -> Self {
        match value {
            CliLocale::En => Self::En,
            CliLocale::ZhCn => Self::ZhCn,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "spolia",
    version,
    about = "LLM context anatomy, token calibration, and prefix-cache attribution engine"
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Analyze an LLM API request payload and emit a JSON or interactive HTML context anatomy report.
    Analyze(Box<AnalyzeArgs>),
    /// Extract and Base64-decode a single inline media attachment by 0-based slot index.
    Media(MediaArgs),
}

#[derive(Debug, Args)]
pub(crate) struct AnalyzeArgs {
    /// Path to raw request JSON payload, or '-' to read from stdin.
    #[arg(short, long)]
    pub(crate) input: Option<String>,
    /// Path to a full AnalysisInput JSON envelope file.
    #[arg(long)]
    pub(crate) envelope: Option<PathBuf>,
    /// Request identifier recorded in report metadata.
    #[arg(long)]
    pub(crate) request_id: Option<String>,
    /// Logical model name.
    #[arg(long)]
    pub(crate) model: Option<String>,
    /// Resolved upstream model name overriding aliases for vision pricing.
    #[arg(long)]
    pub(crate) upstream_model: Option<String>,
    /// Optional neutral caller scope tag.
    #[arg(long)]
    pub(crate) scope: Option<String>,
    /// Request capability label (e.g. chat, responses).
    #[arg(long)]
    pub(crate) capability: Option<String>,
    /// HTTP request endpoint path or URL (e.g. /v1/chat/completions, /v1/responses).
    #[arg(long)]
    pub(crate) endpoint: Option<String>,
    /// Model context window size in tokens.
    #[arg(long)]
    pub(crate) context_window: Option<i64>,
    /// Upstream reported prompt/input tokens.
    #[arg(long)]
    pub(crate) prompt_tokens: Option<i64>,
    /// Upstream reported completion/output tokens.
    #[arg(long)]
    pub(crate) completion_tokens: Option<i64>,
    /// Upstream reported cached prompt tokens.
    #[arg(long)]
    pub(crate) cache_read_tokens: Option<i64>,
    /// Precomputed cache hit rate percentage (0..=100).
    #[arg(long)]
    pub(crate) cache_rate: Option<f64>,
    /// Raw vendor usage JSON object, or '@path/to/usage.json'.
    #[arg(long)]
    pub(crate) usage: Option<String>,
    /// Extra JSON HarnessPack file(s) appended to built-in rules (repeatable).
    #[arg(long = "harness-pack")]
    pub(crate) harness_packs: Vec<PathBuf>,
    /// Extra JSON HarnessPack file(s) prepended ahead of built-in rules (repeatable).
    #[arg(long = "prepend-harness-pack")]
    pub(crate) prepend_harness_packs: Vec<PathBuf>,
    /// Disable specific built-in harness rule, dynamic boundary, or prefix anchor name(s) (repeatable).
    #[arg(long = "disable-harness-rule")]
    pub(crate) disabled_harness_rules: Vec<String>,
    /// Disable the 18 built-in agent harness rules so only explicitly loaded harness packs run.
    #[arg(long)]
    pub(crate) without_builtin_harness: bool,
    /// Output language for labels and titles.
    #[arg(long, value_enum, default_value_t = CliLocale::En)]
    pub(crate) locale: CliLocale,
    /// Override maximum request body UTF-8 bytes before degrading to oversized.
    #[arg(long)]
    pub(crate) max_body_bytes: Option<usize>,
    /// Maximum worker threads per large-text BPE pass (1 = single-threaded; default 8).
    #[arg(long)]
    pub(crate) bpe_max_threads: Option<usize>,
    /// Process-wide concurrent worker budget cap across parallel BPE/JSON passes.
    #[arg(long)]
    pub(crate) bpe_global_budget: Option<usize>,
    /// Omit item bodies and inline Base64 previews (`SummaryOnly` zero-content-allocation telemetry mode).
    #[arg(long)]
    pub(crate) summary_only: bool,
    /// Disable Stage-6 Agent Profiler diagnostic `insights` panels (`insights: null`).
    #[arg(long)]
    pub(crate) no_insights: bool,
    /// Truncate `items[].content` to at most N Unicode characters in full mode (preserving full `char_count`).
    #[arg(long)]
    pub(crate) max_content_chars: Option<usize>,
    /// Policy for external HTTP(S) media URLs emitted in `items[].media[].url`.
    #[arg(long, value_enum, default_value_t = CliMediaUrlPolicy::Preserve)]
    pub(crate) media_url_policy: CliMediaUrlPolicy,
    /// Cap preserved HTTP(S) media URLs to at most N Unicode characters (default 2048).
    #[arg(long)]
    pub(crate) max_media_url_chars: Option<usize>,
    /// Emit compact single-line JSON instead of pretty-printed JSON.
    #[arg(long)]
    pub(crate) compact: bool,
    /// Report output format (`json` or `html`; defaults to `--output` extension for `.html`/`.htm`, otherwise `json`).
    #[arg(short = 'f', long = "format", value_enum)]
    pub(crate) format: Option<CliOutputFormat>,
    /// Write report output to this file path instead of stdout (`-` writes to stdout; `.html`/`.htm` auto-selects HTML format and `.gz`/`.zlib`/`.deflate` auto-selects compression).
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
    /// Stream-compress JSON output (`none`, `gzip`, `zlib`, `deflate`; defaults to `--output` extension or `none` for stdout).
    #[arg(long, value_enum)]
    pub(crate) compress: Option<CliCompression>,
    /// Compression effort level `0..=9` when streaming compressed output (default `6`).
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..=9))]
    pub(crate) compress_level: Option<u32>,
}

#[derive(Debug, Args)]
pub(crate) struct MediaArgs {
    /// Path to raw request JSON payload, or '-' to read from stdin.
    #[arg(short, long)]
    pub(crate) input: String,
    /// Zero-based inline media slot index.
    #[arg(long, default_value_t = 0)]
    pub(crate) slot: i64,
    /// Optional HTTP request endpoint path for protocol disambiguation.
    #[arg(long)]
    pub(crate) endpoint: Option<String>,
    /// Override maximum request body UTF-8 bytes before degrading to oversized.
    #[arg(long)]
    pub(crate) max_body_bytes: Option<usize>,
    /// Write raw decoded attachment bytes to this path instead of printing JSON metadata.
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
}
