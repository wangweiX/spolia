//! 256 MiB edge-media benchmark payload builders and isolated child-process peak-RSS probes.
//!
//! Covers OpenAI Responses `image_generation_call` raw-Base64 batches, corrupted Data-URI fallback
//! payloads, retained report heap accounting, and `/usr/bin/time -l` / `VmHWM` memory isolation.

use std::hint::black_box;
use std::io;
use std::process::Command;
use std::time::Instant;

use spolia::{
    AnalysisDetail, AnalysisInput, AnalysisReport, Engine, MAX_ANALYZE_BODY_BYTES, O200kTokenizer,
};

use super::{
    build_256mb_agent_logs_payload, build_256mb_single_span_logs_payload,
    build_256mb_sub2m_media_payload, sample_png_data_uri, sample_png_raw_base64,
};

pub fn chat_256m_input(id: &str) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    }
}

pub fn responses_256m_input(id: &str) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: "gpt-5".into(),
        capability: Some("responses".into()),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    }
}

/// Builds a ~255.6 MiB `/v1/responses` payload containing 134 sub-2MiB raw-Base64 PNG
/// `image_generation_call.result` items (`output_format: "png"`).
pub fn build_256mb_responses_image_gen_payload() -> Result<String, Box<dyn std::error::Error>> {
    let raw_png_b64 = sample_png_raw_base64(1280, 720, 1_500_000);
    let mut out = String::with_capacity(MAX_ANALYZE_BODY_BYTES);
    out.push_str(
        r#"{"model":"gpt-5","instructions":"Inspect generated images cleanly.","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"Generate 134 sub-2MiB PNG previews."}]}"#,
    );
    for idx in 0..134 {
        out.push_str(r#",{"type":"image_generation_call","id":"ig_"#);
        out.push_str(&idx.to_string());
        out.push_str(r#"","status":"completed","output_format":"png","result":""#);
        out.push_str(&raw_png_b64);
        out.push_str(r#""}"#);
    }
    out.push_str("]}");

    if out.len() < 255 * 1024 * 1024 || out.len() > MAX_ANALYZE_BODY_BYTES {
        return Err(format!(
            "unexpected 256MB Responses image_generation_call size: {} bytes (expected 255..=256 MiB)",
            out.len()
        )
        .into());
    }
    Ok(out)
}

/// Builds a ~255.1 MiB `/v1/chat/completions` payload with valid dialog turns plus 64 ~4 MiB
/// `data:image/png;base64,...` image parts corrupted mid-payload with invalid Base64 characters.
pub fn build_256mb_corrupted_data_uri_payload() -> Result<String, Box<dyn std::error::Error>> {
    let mut corrupt_uri = sample_png_data_uri(1920, 1080, 3_135_000);
    let mid = corrupt_uri.len() / 2;
    let marker = "%%%CORRUPTED_B64%%%";
    corrupt_uri.replace_range(mid..mid + marker.len(), marker);

    let mut out = String::with_capacity(MAX_ANALYZE_BODY_BYTES);
    out.push_str(
        r#"{"model":"gpt-4o","messages":[{"role":"system","content":"Reject corrupted Base64 attachments gracefully without wasting BPE."},{"role":"user","content":[{"type":"text","text":"Audit 64 corrupted 4 MiB Data-URIs."}"#,
    );
    for _ in 0..64 {
        out.push_str(r#",{"type":"image_url","image_url":{"url":""#);
        out.push_str(&corrupt_uri);
        out.push_str(r#""}}"#);
    }
    out.push_str(r#"]},{"role":"assistant","content":"Corrupted payloads safely ignored."}]}"#);

    if out.len() < 255 * 1024 * 1024 || out.len() > MAX_ANALYZE_BODY_BYTES {
        return Err(format!(
            "unexpected 256MB corrupted Data-URI payload size: {} bytes (expected 255..=256 MiB)",
            out.len()
        )
        .into());
    }
    Ok(out)
}

/// Estimates retained heap buffer capacity owned by an [`AnalysisReport`] without unsafe allocation hooks.
pub fn report_retained_heap_bytes(report: &AnalysisReport) -> usize {
    let mut total = report.meta.request_id.capacity()
        + report.meta.model_name.capacity()
        + report.meta.scope.as_ref().map_or(0, String::capacity)
        + report
            .unsupported_reason
            .as_ref()
            .map_or(0, String::capacity)
        + report.categories.capacity() * std::mem::size_of::<spolia::AnalysisCategory>()
        + report.items.capacity() * std::mem::size_of::<spolia::AnalysisItem>();
    for cat in &report.categories {
        total += cat.label.capacity();
    }
    for item in &report.items {
        total += item.id.capacity()
            + item.title.capacity()
            + item.subtitle.as_ref().map_or(0, String::capacity)
            + item.badge.as_ref().map_or(0, String::capacity)
            + item.content.capacity()
            + item.media.capacity() * std::mem::size_of::<spolia::ExtractedMedia>()
            + item.tool_call_ids.capacity() * std::mem::size_of::<String>();
        for cid in &item.tool_call_ids {
            total += cid.capacity();
        }
        for media in &item.media {
            total += media.url.as_ref().map_or(0, String::capacity)
                + media.mime_type.as_ref().map_or(0, String::capacity)
                + media.detail.as_ref().map_or(0, String::capacity);
        }
    }
    total
}

pub struct IsolatedMemSample {
    pub peak_rss_bytes: Option<u64>,
    pub retained_report_bytes: usize,
    pub tokens: u64,
}

pub fn run_isolated_rss_case(case: &str) -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::new()?;
    let _ = O200kTokenizer::warmup();
    let (mode, dataset) = case
        .split_once('-')
        .ok_or_else(|| format!("unknown --isolated-rss case: {case}"))?;
    let payload = match dataset {
        "logs" => build_256mb_agent_logs_payload()?,
        "sub2m" => build_256mb_sub2m_media_payload()?,
        "single" => build_256mb_single_span_logs_payload()?,
        _ => return Err(format!("unknown --isolated-rss dataset: {dataset}").into()),
    };
    let input = chat_256m_input(case);
    let (retained, tokens) = match mode {
        "baseline" => {
            black_box(payload.len());
            (0, 0)
        }
        "full" => {
            let rep = engine.analyze_bytes(&input, Some(payload.as_bytes()));
            let out = (report_retained_heap_bytes(&rep), rep.summary.prompt_tokens);
            black_box(rep);
            out
        }
        "stream" => {
            let summary = engine.analyze_dual_to_writer(
                io::sink(),
                &input,
                Some(payload.as_bytes()),
                Some(AnalysisDetail::Full),
                true,
            )?;
            let tokens = summary.prompt_tokens;
            black_box(summary);
            (0, tokens)
        }
        "dual" => {
            let dual = engine.analyze_dual_bytes(
                &input,
                Some(payload.as_bytes()),
                Some(AnalysisDetail::Full),
                true,
            )?;
            let out = (dual.json.capacity(), dual.summary.prompt_tokens);
            black_box(dual);
            out
        }
        "summary" => {
            let rep = engine.analyze_summary_bytes(&input, Some(payload.as_bytes()));
            let out = (report_retained_heap_bytes(&rep), rep.summary.prompt_tokens);
            black_box(rep);
            out
        }
        _ => return Err(format!("unknown --isolated-rss mode: {mode}").into()),
    };
    println!("REPORT_HEAP_BYTES={retained}");
    println!("TOKENS={tokens}");
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:")
                && let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
            {
                println!("VMHWM_BYTES={}", kb.saturating_mul(1024));
            }
        }
    }
    Ok(())
}

fn format_opt_mib(bytes: Option<u64>) -> String {
    match bytes {
        Some(b) => format!("{:>8.2} MiB", b as f64 / (1024.0 * 1024.0)),
        None => "         N/A".to_string(),
    }
}

pub fn format_payload_size(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:>7.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:>7.1} KiB", bytes as f64 / 1024.0)
    }
}

pub fn run_256mb_memory_comparison() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n256 MiB Peak RSS & Retained Report Heap (Isolated Child Processes, zero unsafe)");
    println!(
        "{:<38} | {:>12} | {:>14} | {:>14}",
        "Workload Mode", "Peak RSS", "Engine Delta", "Retained Heap"
    );
    println!("{}", "-".repeat(87));

    for (label, base_case, full_case, stream_case, dual_case, sum_case) in [
        (
            "256 MiB Agent Logs (64x4MiB text)",
            "baseline-logs",
            "full-logs",
            "stream-logs",
            "dual-logs",
            "summary-logs",
        ),
        (
            "256 MiB Sub-2MB Previews (134 PNGs)",
            "baseline-sub2m",
            "full-sub2m",
            "stream-sub2m",
            "dual-sub2m",
            "summary-sub2m",
        ),
        (
            "256 MiB Single Escaped Span (1x255M)",
            "baseline-single",
            "full-single",
            "stream-single",
            "dual-single",
            "summary-single",
        ),
    ] {
        let base = measure_isolated_rss_case(base_case)?;
        let full = measure_isolated_rss_case(full_case)?;
        let stream = measure_isolated_rss_case(stream_case)?;
        let dual = measure_isolated_rss_case(dual_case)?;
        let sum = measure_isolated_rss_case(sum_case)?;
        if full.tokens != sum.tokens || stream.tokens != sum.tokens || dual.tokens != sum.tokens {
            return Err(format!(
                "RSS parity token mismatch on {label}: full={} stream={} dual={} summary={}",
                full.tokens, stream.tokens, dual.tokens, sum.tokens
            )
            .into());
        }
        let delta = |sample: &IsolatedMemSample| {
            sample
                .peak_rss_bytes
                .zip(base.peak_rss_bytes)
                .map(|(p, b)| p.saturating_sub(b))
        };
        for (tag, sample) in [
            ("Base", &base),
            ("Full", &full),
            ("Full->Stream", &stream),
            ("Full->DualVec", &dual),
            ("Summary", &sum),
        ] {
            let d = if tag == "Base" {
                Some(0)
            } else {
                delta(sample)
            };
            println!(
                "{:<38} | {:>12} | {:>14} | {:>14}",
                format!("{label} [{tag}]"),
                format_opt_mib(sample.peak_rss_bytes),
                format_opt_mib(d),
                format_payload_size(sample.retained_report_bytes),
            );
        }
        println!("{}", "-".repeat(87));
    }
    Ok(())
}

fn bench_json_row(
    label: &str,
    len: usize,
    mut f: impl FnMut() -> Result<usize, Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    black_box(f()?);
    let iters = 2usize;
    let start = Instant::now();
    for _ in 0..iters {
        black_box(f()?);
    }
    let secs = start.elapsed().as_secs_f64();
    let ms = (secs * 1000.0) / (iters as f64);
    let mib_s = ((len as f64 * iters as f64) / (1024.0 * 1024.0)) / secs.max(1e-9);
    println!(
        "{label:<52} | {:>11} | {:>5} iters | {:>8.2} ms/iter | {:>8.2} MiB/s",
        format_payload_size(len),
        iters,
        ms,
        mib_s
    );
    Ok(())
}

/// Benchmarks 256 MiB `Full`-mode JSON serialization across `serde_json::to_vec`,
/// single-alloc `analyze_dual_bytes`, and zero-copy `analyze_to_writer(io::sink())`.
pub fn run_256mb_streaming_json_benchmarks(
    engine: &Engine,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n256 MiB Full-Mode JSON Serialization & Streaming Benchmarks (compact=true)");
    println!(
        "{:<52} | {:>11} | {:>11} | {:>16} | {:>14}",
        "Workload", "Payload", "Iterations", "Latency", "Throughput"
    );
    println!("{}", "-".repeat(116));

    type PayloadBuilder = fn() -> Result<String, Box<dyn std::error::Error>>;
    let builders: [(&str, PayloadBuilder); 3] = [
        ("9a. 256MB Agent Logs", build_256mb_agent_logs_payload),
        (
            "9b. 256MB Sub-2MB Previews",
            build_256mb_sub2m_media_payload,
        ),
        (
            "9c. 256MB Single Escaped Span",
            build_256mb_single_span_logs_payload,
        ),
    ];
    for (prefix, build_payload) in builders {
        let payload = build_payload()?;
        let input = chat_256m_input(prefix);
        let bytes = payload.as_bytes();
        let len = bytes.len();
        bench_json_row(&format!("{prefix} [serde_json::to_vec]"), len, || {
            let rep = engine.analyze_bytes(&input, Some(bytes));
            Ok(serde_json::to_vec(&rep)?.len())
        })?;
        bench_json_row(&format!("{prefix} [analyze_dual_bytes]"), len, || {
            Ok(engine
                .analyze_dual_bytes(&input, Some(bytes), Some(AnalysisDetail::Full), true)?
                .json
                .len())
        })?;
        bench_json_row(&format!("{prefix} [analyze_to_writer]"), len, || {
            let summary = engine.analyze_dual_to_writer(
                io::sink(),
                &input,
                Some(bytes),
                Some(AnalysisDetail::Full),
                true,
            )?;
            Ok(summary.prompt_tokens as usize)
        })?;
    }
    Ok(())
}

pub fn measure_isolated_rss_case(
    case: &str,
) -> Result<IsolatedMemSample, Box<dyn std::error::Error>> {
    let exe = std::env::current_exe()?;
    let output = if cfg!(target_os = "macos") && std::path::Path::new("/usr/bin/time").exists() {
        Command::new("/usr/bin/time")
            .arg("-l")
            .arg(&exe)
            .arg("--isolated-rss")
            .arg(case)
            .output()?
    } else {
        Command::new(&exe)
            .arg("--isolated-rss")
            .arg(case)
            .output()?
    };
    if !output.status.success() {
        return Err(format!(
            "isolated RSS probe '{case}' failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut retained_report_bytes = 0usize;
    let mut tokens = 0u64;
    let mut peak_rss_bytes = None;
    for line in stdout.lines() {
        if let Some(v) = line.strip_prefix("REPORT_HEAP_BYTES=") {
            retained_report_bytes = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("TOKENS=") {
            tokens = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("VMHWM_BYTES=") {
            peak_rss_bytes = v.trim().parse().ok();
        }
    }
    if peak_rss_bytes.is_none() {
        for line in stderr.lines() {
            if line.contains("maximum resident set size")
                && let Some(first) = line.split_whitespace().next()
                && let Ok(val) = first.parse::<u64>()
            {
                peak_rss_bytes = Some(val);
                break;
            }
        }
    }
    Ok(IsolatedMemSample {
        peak_rss_bytes,
        retained_report_bytes,
        tokens,
    })
}
