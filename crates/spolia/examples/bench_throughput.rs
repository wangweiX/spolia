//! Release-mode throughput benchmark for `spolia` core analysis, BPE tokenization, media extraction,
//! and 256 MiB `1/2/4/8` thread-scaling concurrency gradients.
//!
//! Run with: `cargo run --release -p spolia --example bench_throughput --offline`

#![forbid(unsafe_code)]

mod bench_payloads;

use std::hint::black_box;
use std::time::Instant;

use bench_payloads::{
    build_256mb_agent_logs_payload, build_256mb_corrupted_data_uri_payload,
    build_256mb_multimodal_payload, build_256mb_responses_image_gen_payload,
    build_256mb_single_span_logs_payload, build_256mb_sub2m_media_payload,
    build_chat_harness_payload, build_extreme_12mb_media_payload, build_multi_image_payload,
    build_responses_payload, chat_256m_input, format_payload_size, responses_256m_input,
    run_256mb_memory_comparison, run_256mb_streaming_json_benchmarks, run_isolated_rss_case,
};
use spolia::{
    AnalysisInput, CountingMode, Engine, MediaBinaryRequest, MediaBinaryStatus, O200kTokenizer,
    TokenCounter,
};

fn format_latency(us_per_iter: f64) -> String {
    if us_per_iter >= 10_000.0 {
        format!("{:>8.2} ms/iter", us_per_iter / 1000.0)
    } else {
        format!("{:>8.1} us/iter", us_per_iter)
    }
}

fn measure<T>(
    label: &str,
    payload_bytes: usize,
    warmup: usize,
    iters: usize,
    mut f: impl FnMut() -> Result<T, Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    for _ in 0..warmup {
        black_box(f()?);
    }
    let start = Instant::now();
    for _ in 0..iters {
        black_box(f()?);
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    let us_per_iter = (secs * 1_000_000.0) / (iters as f64);
    let total_mb = (payload_bytes as f64 * iters as f64) / (1024.0 * 1024.0);
    let mb_per_sec = if secs > 0.0 { total_mb / secs } else { 0.0 };
    println!(
        "{label:<52} | {:>11} | {:>5} iters | {:>16} | {:>8.2} MiB/s",
        format_payload_size(payload_bytes),
        iters,
        format_latency(us_per_iter),
        mb_per_sec
    );
    Ok(())
}

const THREAD_TIERS: [usize; 4] = [1, 2, 4, 8];
const GRADIENT_ITERS: usize = 2;

struct TierMetrics {
    us_per_iter: f64,
    mb_per_sec: f64,
    value: u64,
}

fn run_tier_iters(
    payload_bytes: usize,
    iters: usize,
    mut f: impl FnMut() -> Result<u64, Box<dyn std::error::Error>>,
) -> Result<TierMetrics, Box<dyn std::error::Error>> {
    let mut last_val = 0u64;
    let start = Instant::now();
    for _ in 0..iters {
        last_val = black_box(f()?);
    }
    let secs = start.elapsed().as_secs_f64();
    let us_per_iter = (secs * 1_000_000.0) / (iters as f64);
    let total_mb = (payload_bytes as f64 * iters as f64) / (1024.0 * 1024.0);
    let mb_per_sec = if secs > 0.0 { total_mb / secs } else { 0.0 };
    Ok(TierMetrics {
        us_per_iter,
        mb_per_sec,
        value: last_val,
    })
}

fn print_gradient_row(label: &str, threads: usize, metrics: &TierMetrics, base_mb_s: f64) {
    let speedup = if base_mb_s > 0.0 {
        metrics.mb_per_sec / base_mb_s
    } else {
        1.0
    };
    let per_thread = metrics.mb_per_sec / (threads as f64);
    let eff_pct = (speedup / (threads as f64)) * 100.0;
    println!(
        "{label:<36} | {:>7} | {:>16} | {:>8.2} MiB/s | {:>6.2}x | {:>7.2} MiB/s/T ({:>3.0}%)",
        threads,
        format_latency(metrics.us_per_iter),
        metrics.mb_per_sec,
        speedup,
        per_thread,
        eff_pct,
    );
}

fn run_256mb_thread_gradient(
    payload_256m_logs: &str,
    logs_256m_input: &AnalysisInput,
) -> Result<(), Box<dyn std::error::Error>> {
    let payload_bytes = payload_256m_logs.len();
    let host_cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    println!(
        "\n256 MiB BPE Thread-Scaling Gradient (payload: {}, host logical cores: {host_cores}, {GRADIENT_ITERS} iters/tier)",
        format_payload_size(payload_bytes).trim()
    );
    println!(
        "{:<36} | {:>7} | {:>16} | {:>14} | {:>7} | {:>22}",
        "Workload Path", "Threads", "Latency", "Throughput", "Speedup", "Per-Thread (Eff.)"
    );
    println!("{}", "-".repeat(117));

    let global_tok = O200kTokenizer::global();
    let baseline_bpe_tokens =
        black_box(global_tok.count_tokens_with_max_threads(payload_256m_logs, 8));
    let mut base_bpe_mb_s: Option<f64> = None;
    for threads in THREAD_TIERS {
        let metrics = run_tier_iters(payload_bytes, GRADIENT_ITERS, || {
            let tokens = global_tok.count_tokens_with_max_threads(payload_256m_logs, threads);
            if tokens != baseline_bpe_tokens {
                return Err(format!(
                    "pure BPE token parity mismatch at threads={threads}: expected {baseline_bpe_tokens}, got {tokens}"
                )
                .into());
            }
            Ok(tokens)
        })?;
        let base = *base_bpe_mb_s.get_or_insert(metrics.mb_per_sec);
        print_gradient_row("7a. Pure BPE (count_tokens_max_t)", threads, &metrics, base);
    }

    println!("{}", "-".repeat(117));

    let mut base_e2e_mb_s: Option<f64> = None;
    let mut expected_e2e_tokens: Option<u64> = None;
    for threads in THREAD_TIERS {
        let tiered_engine = Engine::builder().bpe_max_threads(threads).build()?;
        let metrics = run_tier_iters(payload_bytes, GRADIENT_ITERS, || {
            let rep =
                tiered_engine.analyze_bytes(logs_256m_input, Some(payload_256m_logs.as_bytes()));
            if !rep.supported
                || rep.meta.counting_mode != CountingMode::Estimated
                || rep.summary.prompt_tokens < 40_000_000
            {
                return Err(format!(
                    "expected supported estimated >40M tokens at threads={threads}, got supported={} mode={:?} tokens={}",
                    rep.supported, rep.meta.counting_mode, rep.summary.prompt_tokens
                )
                .into());
            }
            if expected_e2e_tokens.is_some_and(|exp| rep.summary.prompt_tokens != exp) {
                return Err(format!(
                    "analyze_bytes token parity mismatch at threads={threads}: expected {:?}, got {}",
                    expected_e2e_tokens, rep.summary.prompt_tokens
                )
                .into());
            }
            Ok(rep.summary.prompt_tokens)
        })?;
        let exp = *expected_e2e_tokens.get_or_insert(metrics.value);
        if metrics.value != exp {
            return Err(format!(
                "analyze_bytes token parity mismatch at threads={threads}: expected {exp}, got {}",
                metrics.value
            )
            .into());
        }
        let base = *base_e2e_mb_s.get_or_insert(metrics.mb_per_sec);
        print_gradient_row("7b. Full Anatomy (analyze_bytes)", threads, &metrics, base);
    }

    println!("{}", "-".repeat(117));

    let mut base_sum_mb_s: Option<f64> = None;
    for threads in THREAD_TIERS {
        let tiered_engine = Engine::builder().bpe_max_threads(threads).build()?;
        let metrics = run_tier_iters(payload_bytes, GRADIENT_ITERS, || {
            let rep = tiered_engine
                .analyze_summary_bytes(logs_256m_input, Some(payload_256m_logs.as_bytes()));
            if !rep.supported || rep.meta.counting_mode != CountingMode::Estimated {
                return Err(format!(
                    "expected supported estimated SummaryOnly report at threads={threads}"
                )
                .into());
            }
            if expected_e2e_tokens.is_some_and(|exp| rep.summary.prompt_tokens != exp) {
                return Err(format!(
                    "analyze_summary_bytes token parity mismatch at threads={threads}: expected {:?}, got {}",
                    expected_e2e_tokens, rep.summary.prompt_tokens
                )
                .into());
            }
            Ok(rep.summary.prompt_tokens)
        })?;
        let base = *base_sum_mb_s.get_or_insert(metrics.mb_per_sec);
        print_gradient_row(
            "7c. Summary-Only (analyze_summary)",
            threads,
            &metrics,
            base,
        );
    }
    println!("{}", "-".repeat(117));
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() == Some("--isolated-rss") {
        let case = args.next().ok_or("missing case name for --isolated-rss")?;
        return run_isolated_rss_case(&case);
    }
    let engine = Engine::new()?;
    let _ = O200kTokenizer::warmup();
    let tokenizer = O200kTokenizer::global();

    let chat_body = build_chat_harness_payload()?;
    let chat_input = AnalysisInput {
        prompt_tokens: Some(12_000),
        cache_read_tokens: Some(6_000),
        ..chat_256m_input("bench-chat")
    };
    let resp_body = build_responses_payload()?;
    let resp_input = AnalysisInput {
        prompt_tokens: Some(14_000),
        cache_read_tokens: Some(7_000),
        ..responses_256m_input("bench-resp")
    };

    let unbroken_32k = "QmFzZTY0UGF5bG9hZFRva2VuMTIzNDU2Nzg5MA".repeat(865);
    let mixed_1m =
        "Hello Rust world! 你好上下文分解引擎 — token calibration & cache 2026.\n".repeat(12_500);
    let media_body = build_multi_image_payload()?;
    let extreme_media_body = build_extreme_12mb_media_payload()?;

    println!(
        "{:<52} | {:>11} | {:>11} | {:>16} | {:>14}",
        "Workload", "Payload", "Iterations", "Latency", "Throughput"
    );
    println!("{}", "-".repeat(116));

    measure(
        "1. Chat + 18-rule Harness (analyze_with_body)",
        chat_body.len(),
        3,
        60,
        || {
            let rep = engine.analyze_with_body(&chat_input, Some(&chat_body));
            Ok(rep.summary.prompt_tokens)
        },
    )?;

    measure(
        "2. Responses + Tools/Reasoning (analyze_with_body)",
        resp_body.len(),
        3,
        60,
        || {
            let rep = engine.analyze_with_body(&resp_input, Some(&resp_body));
            Ok(rep.summary.prompt_tokens)
        },
    )?;

    measure(
        "3a. Pathological 32 KiB unbroken BPE piece",
        unbroken_32k.len(),
        3,
        30,
        || Ok(tokenizer.count_tokens(&unbroken_32k)),
    )?;

    measure(
        "3b. 1 MiB mixed CJK/ASCII BPE tokenization",
        mixed_1m.len(),
        3,
        10,
        || Ok(tokenizer.count_tokens(&mixed_1m)),
    )?;

    measure(
        "4. Slot-0 PNG extract (2 MiB multi-image)",
        media_body.len(),
        3,
        40,
        || {
            let out = engine.extract_media_binary(MediaBinaryRequest {
                request_body: Some(&media_body),
                slot: 0,
                request_endpoint: Some("/v1/chat/completions"),
            });
            if out.status != MediaBinaryStatus::Ok {
                return Err(format!("expected Ok, got {:?}", out.status).into());
            }
            Ok(out.media.map_or(0, |m| m.data.len()))
        },
    )?;

    measure(
        "5. Slot-0 PNG extract (12 MiB img+20 tools)",
        extreme_media_body.len(),
        3,
        20,
        || {
            let out = engine.extract_media_binary(MediaBinaryRequest {
                request_body: Some(&extreme_media_body),
                slot: 0,
                request_endpoint: Some("/v1/chat/completions"),
            });
            if out.status != MediaBinaryStatus::Ok {
                return Err(format!("expected Ok, got {:?}", out.status).into());
            }
            Ok(out.media.map_or(0, |m| m.data.len()))
        },
    )?;

    drop(extreme_media_body);
    drop(media_body);

    let payload_256m_media = build_256mb_multimodal_payload()?;
    let media_256m_input = AnalysisInput {
        prompt_tokens: Some(128_000),
        cache_read_tokens: Some(64_000),
        ..chat_256m_input("bench-256m-media")
    };

    measure(
        "6a. 256MB Multimodal Slot-0 (extract_media_bytes)",
        payload_256m_media.len(),
        1,
        5,
        || {
            let out = engine.extract_media_binary_bytes(
                Some(payload_256m_media.as_bytes()),
                0,
                Some("/v1/chat/completions"),
            );
            if out.status != MediaBinaryStatus::Ok {
                return Err(format!("slot 0 expected Ok, got {:?}", out.status).into());
            }
            Ok(out.media.map_or(0, |m| m.data.len()))
        },
    )?;

    measure(
        "6b. 256MB Multimodal Tail Slot-63 (extract_bytes)",
        payload_256m_media.len(),
        1,
        5,
        || {
            let out = engine.extract_media_binary_bytes(
                Some(payload_256m_media.as_bytes()),
                63,
                Some("/v1/chat/completions"),
            );
            if out.status != MediaBinaryStatus::Ok {
                return Err(format!("slot 63 expected Ok, got {:?}", out.status).into());
            }
            Ok(out.media.map_or(0, |m| m.data.len()))
        },
    )?;

    measure(
        "6c. 256MB Multimodal Full Anatomy (analyze_bytes)",
        payload_256m_media.len(),
        1,
        3,
        || {
            let rep = engine.analyze_bytes(&media_256m_input, Some(payload_256m_media.as_bytes()));
            if !rep.supported || rep.meta.counting_mode != CountingMode::Calibrated {
                return Err(format!(
                    "expected supported calibrated report, got supported={} mode={:?}",
                    rep.supported, rep.meta.counting_mode
                )
                .into());
            }
            Ok(rep.summary.prompt_tokens)
        },
    )?;

    drop(payload_256m_media);

    let payload_256m_sub2m = build_256mb_sub2m_media_payload()?;
    let sub2m_256m_input = chat_256m_input("bench-256m-sub2m");

    measure(
        "6d. 256MB Sub-2MB Previews Full (analyze_bytes)",
        payload_256m_sub2m.len(),
        1,
        2,
        || {
            let rep = engine.analyze_bytes(&sub2m_256m_input, Some(payload_256m_sub2m.as_bytes()));
            Ok(rep.summary.prompt_tokens)
        },
    )?;

    measure(
        "6e. 256MB Sub-2MB Previews SummaryOnly (summary)",
        payload_256m_sub2m.len(),
        1,
        3,
        || {
            let rep = engine
                .analyze_summary_bytes(&sub2m_256m_input, Some(payload_256m_sub2m.as_bytes()));
            Ok(rep.summary.prompt_tokens)
        },
    )?;

    drop(payload_256m_sub2m);

    let payload_256m_imggen = build_256mb_responses_image_gen_payload()?;
    let imggen_input = responses_256m_input("bench-256m-imggen");
    let mut imggen_full_tokens = 0u64;
    measure(
        "6f. 256MB Responses image_generation_call Full",
        payload_256m_imggen.len(),
        1,
        2,
        || {
            let rep = engine.analyze_bytes(&imggen_input, Some(payload_256m_imggen.as_bytes()));
            let media: Vec<_> = rep.items.iter().flat_map(|i| &i.media).collect();
            if !rep.supported
                || media.len() != 134
                || media.iter().any(|m| m.slot.is_none() || m.url.is_none())
            {
                return Err(format!("6f invariant failed: media={}", media.len()).into());
            }
            imggen_full_tokens = rep.summary.prompt_tokens;
            Ok(rep.summary.prompt_tokens)
        },
    )?;
    measure(
        "6g. 256MB Responses image_generation_call Summary",
        payload_256m_imggen.len(),
        1,
        3,
        || {
            let rep =
                engine.analyze_summary_bytes(&imggen_input, Some(payload_256m_imggen.as_bytes()));
            let media: Vec<_> = rep.items.iter().flat_map(|i| &i.media).collect();
            if !rep.supported
                || rep.summary.prompt_tokens != imggen_full_tokens
                || media.len() != 134
                || media.iter().any(|m| m.slot.is_none() || m.url.is_some())
            {
                return Err(format!(
                    "6g parity failed: tokens={} vs {imggen_full_tokens}",
                    rep.summary.prompt_tokens
                )
                .into());
            }
            Ok(rep.summary.prompt_tokens)
        },
    )?;
    drop(payload_256m_imggen);

    let payload_256m_corrupt = build_256mb_corrupted_data_uri_payload()?;
    let corrupt_input = chat_256m_input("bench-256m-corrupt");
    measure(
        "6h. 256MB Corrupted Data-URI Fallback (analyze)",
        payload_256m_corrupt.len(),
        1,
        3,
        || {
            let rep = engine.analyze_bytes(&corrupt_input, Some(payload_256m_corrupt.as_bytes()));
            let slots = rep
                .items
                .iter()
                .flat_map(|i| &i.media)
                .filter(|m| m.slot.is_some())
                .count();
            if !rep.supported || slots != 0 || rep.summary.prompt_tokens >= 50_000 {
                return Err(format!(
                    "6h fallback failed: supported={} slots={slots} tokens={}",
                    rep.supported, rep.summary.prompt_tokens
                )
                .into());
            }
            Ok(rep.summary.prompt_tokens)
        },
    )?;
    drop(payload_256m_corrupt);

    let check_40m = |rep: spolia::AnalysisReport| -> Result<u64, Box<dyn std::error::Error>> {
        if !rep.supported
            || rep.meta.counting_mode != CountingMode::Estimated
            || rep.summary.prompt_tokens < 40_000_000
        {
            return Err(format!(
                "expected supported estimated >40M tokens, got supported={} mode={:?} tokens={}",
                rep.supported, rep.meta.counting_mode, rep.summary.prompt_tokens
            )
            .into());
        }
        Ok(rep.summary.prompt_tokens)
    };

    let payload_256m_logs = build_256mb_agent_logs_payload()?;
    let logs_256m_input = chat_256m_input("bench-256m-logs");

    measure(
        "7a. 256MB Agent Code/Logs Full BPE (analyze_bytes)",
        payload_256m_logs.len(),
        1,
        2,
        || check_40m(engine.analyze_bytes(&logs_256m_input, Some(payload_256m_logs.as_bytes()))),
    )?;
    measure(
        "7b. 256MB Agent Code/Logs SummaryOnly (summary)",
        payload_256m_logs.len(),
        1,
        2,
        || {
            check_40m(
                engine.analyze_summary_bytes(&logs_256m_input, Some(payload_256m_logs.as_bytes())),
            )
        },
    )?;

    run_256mb_thread_gradient(&payload_256m_logs, &logs_256m_input)?;
    drop(payload_256m_logs);

    let payload_256m_single = build_256mb_single_span_logs_payload()?;
    let single_256m_input = chat_256m_input("bench-256m-single");
    measure(
        "8a. 256MB Single Escaped Span Full (analyze_bytes)",
        payload_256m_single.len(),
        1,
        2,
        || {
            check_40m(
                engine.analyze_bytes(&single_256m_input, Some(payload_256m_single.as_bytes())),
            )
        },
    )?;
    measure(
        "8b. 256MB Single Escaped Span SummaryOnly (summary)",
        payload_256m_single.len(),
        1,
        2,
        || {
            check_40m(
                engine.analyze_summary_bytes(
                    &single_256m_input,
                    Some(payload_256m_single.as_bytes()),
                ),
            )
        },
    )?;
    drop(payload_256m_single);

    run_256mb_streaming_json_benchmarks(&engine)?;
    run_256mb_memory_comparison()?;

    Ok(())
}
