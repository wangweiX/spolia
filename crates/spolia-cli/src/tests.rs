//! Unit tests for CLI parsing, custom harness packs, media extraction, and bounded I/O.

use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine as _;
use serde_json::json;

use super::*;

static NEXT_TEMP_DIR_ID: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TEMP_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn parses_analyze_and_media_subcommands() {
    let cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--model",
        "gpt-4o",
        "--endpoint",
        "/v1/chat/completions",
        "--prompt-tokens",
        "120",
        "--locale",
        "zh-CN",
        "--bpe-max-threads",
        "1",
        "--bpe-global-budget",
        "4",
        "--summary-only",
        "--no-insights",
        "--max-content-chars",
        "24",
        "--media-url-policy",
        "strip-query",
        "--max-media-url-chars",
        "256",
        "--compact",
    ])
    .expect("analyze args should parse");
    let Command::Analyze(args) = cli.command else {
        panic!("expected analyze command");
    };
    assert_eq!(args.bpe_max_threads, Some(1));
    assert_eq!(args.bpe_global_budget, Some(4));
    assert!(args.summary_only);
    assert!(args.no_insights);
    assert_eq!(args.max_content_chars, Some(24));
    assert_eq!(args.max_media_url_chars, Some(256));
    let engine = build_engine(EngineBuildOpts {
        locale: Locale::En,
        detail: AnalysisDetail::SummaryOnly,
        include_insights: !args.no_insights,
        max_content_chars: args.max_content_chars,
        media_url_policy: args.media_url_policy.into(),
        max_media_url_chars: args.max_media_url_chars,
        max_body_bytes: None,
        bpe_max_threads: args.bpe_max_threads,
        bpe_global_budget: args.bpe_global_budget,
        harness_packs: &[],
        prepend_harness_packs: &[],
        disabled_harness_rules: &[],
        without_builtin_harness: false,
    })
    .expect("engine with bpe_max_threads=1 and global budget builds");
    assert_eq!(engine.bpe_max_threads(), 1);
    assert_eq!(engine.detail(), AnalysisDetail::SummaryOnly);
    assert!(!engine.include_insights());
    assert_eq!(engine.max_content_chars(), Some(24));
    assert_eq!(engine.media_url_policy(), MediaUrlPolicy::StripQuery);
    assert_eq!(engine.max_media_url_chars(), Some(256));

    let media_cli = Cli::try_parse_from([
        "spolia",
        "media",
        "--input",
        "payload.json",
        "--slot",
        "2",
        "--endpoint",
        "/v1/responses",
    ])
    .expect("media args should parse");
    assert!(matches!(media_cli.command, Command::Media(_)));
}

#[test]
fn analyzes_temp_payload_with_custom_harness_pack() {
    let dir = TempDir::new("spolia-cli-test");
    let payload_path = dir.join("req.json");
    let pack_path = dir.join("pack.json");

    fs::write(
        &payload_path,
        r#"{"model":"gpt-4o","messages":[{"role":"system","content":"Intro\n<custom_rule>Pinned</custom_rule>"},{"role":"user","content":"Hi"}]}"#,
    )
    .expect("write payload");
    fs::write(
        &pack_path,
        r#"{
          "name": "cli-pack",
          "version": "1.0.0",
          "rules": [{
            "kind": "xml_section_block",
            "name": "custom_rule_block",
            "scopes": ["system"],
            "tags": ["custom_rule"],
            "category": "system",
            "badge": "custom",
            "default_title": "Custom Rule"
          }]
        }"#,
    )
    .expect("write pack");

    let cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--input",
        payload_path.to_str().expect("utf8 path"),
        "--harness-pack",
        pack_path.to_str().expect("utf8 path"),
        "--locale",
        "en",
        "--compact",
    ])
    .expect("parse analyze");

    let Command::Analyze(args) = cli.command else {
        panic!("expected analyze command");
    };
    let output = run_analyze(&args).expect("run analyze");
    let parsed: Value = serde_json::from_str(&output).expect("valid report json");
    assert_eq!(parsed["supported"], true);
    let items = parsed["items"].as_array().expect("items array");
    assert!(items.iter().any(|item| item["title"] == "Custom Rule"));

    let summary_cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--input",
        payload_path.to_str().expect("utf8 path"),
        "--harness-pack",
        pack_path.to_str().expect("utf8 path"),
        "--locale",
        "en",
        "--summary-only",
        "--compact",
    ])
    .expect("parse summary analyze");
    let Command::Analyze(summary_args) = summary_cli.command else {
        panic!("expected analyze command");
    };
    let summary_parsed: Value =
        serde_json::from_str(&run_analyze(&summary_args).expect("run summary"))
            .expect("valid summary json");
    assert_eq!(summary_parsed["summary"], parsed["summary"]);
    assert_eq!(summary_parsed["categories"], parsed["categories"]);
    let summary_items = summary_parsed["items"].as_array().expect("summary items");
    assert_eq!(summary_items.len(), items.len());
    for (s_item, f_item) in summary_items.iter().zip(items.iter()) {
        assert_eq!(s_item["content"], "");
        assert_eq!(s_item["tokens"], f_item["tokens"]);
        assert_eq!(s_item["char_count"], f_item["char_count"]);
        assert_eq!(s_item["cache_status"], f_item["cache_status"]);
    }
}

#[test]
fn media_subcommand_extracts_binary_and_metadata_from_raw_bytes() {
    let dir = TempDir::new("spolia-cli-media-bytes");
    let payload_path = dir.join("media_req.json");
    let wav_out_path = dir.join("slot1.wav");
    let missing_out_path = dir.join("missing.bin");

    let png_bytes: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, b'I', b'D', b'A', b'T', b'x', 0x9C, b'c', 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, b'I',
        b'E', b'N', b'D', 0xAE, b'B', 0x60, 0x82,
    ];
    let wav_bytes: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt ";
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(png_bytes);
    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(wav_bytes);
    let payload = json!({
        "model": "gpt-4o",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}")}},
                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
            ]
        }]
    });
    fs::write(&payload_path, serde_json::to_vec(&payload).expect("json")).expect("write");

    let meta_cli = Cli::try_parse_from([
        "spolia",
        "media",
        "--input",
        payload_path.to_str().expect("utf8 path"),
        "--slot",
        "0",
    ])
    .expect("parse media metadata");
    let Command::Media(meta_args) = meta_cli.command else {
        panic!("expected media command");
    };
    let rendered = run_media(&meta_args)
        .expect("slot 0 succeeds")
        .expect("json output");
    let parsed: Value = serde_json::from_str(&rendered).expect("valid json");
    assert_eq!(parsed["status"], "ok");
    assert_eq!(parsed["media"]["slot"], 0);
    assert_eq!(parsed["media"]["mime_type"], "image/png");
    assert_eq!(parsed["media"]["byte_len"], png_bytes.len());
    assert_eq!(parsed["media"]["data_base64"], png_b64);

    let bin_cli = Cli::try_parse_from([
        "spolia",
        "media",
        "--input",
        payload_path.to_str().expect("utf8 path"),
        "--slot",
        "1",
        "--output",
        wav_out_path.to_str().expect("utf8 path"),
    ])
    .expect("parse media binary");
    let Command::Media(bin_args) = bin_cli.command else {
        panic!("expected media command");
    };
    assert!(run_media(&bin_args).expect("slot 1 succeeds").is_none());
    assert_eq!(fs::read(&wav_out_path).expect("read wav"), wav_bytes);

    let missing_cli = Cli::try_parse_from([
        "spolia",
        "media",
        "--input",
        payload_path.to_str().expect("utf8 path"),
        "--slot",
        "9",
        "--output",
        missing_out_path.to_str().expect("utf8 path"),
    ])
    .expect("parse missing slot");
    let Command::Media(missing_args) = missing_cli.command else {
        panic!("expected media command");
    };
    let err = run_media(&missing_args).expect_err("slot 9 should fail");
    assert!(err.to_string().contains("NotFound"));
    assert!(!missing_out_path.exists());
}

#[test]
fn raw_byte_entrypoints_degrade_truncated_utf8_and_override_envelope() {
    let dir = TempDir::new("spolia-cli-truncated-utf8");
    let truncated_path = dir.join("truncated.json");
    let truncated_out = dir.join("truncated.bin");
    let envelope_path = dir.join("envelope.json");
    let valid_path = dir.join("valid.json");

    // Truncated right in the middle of a 3-byte UTF-8 character (`0xE4 0xB8`).
    fs::write(
        &truncated_path,
        b"{\"model\":\"gpt-4o\",\"messages\":[{\"role\":\"user\",\"content\":\"\xe4\xb8",
    )
    .expect("write truncated utf8");

    let media_cli = Cli::try_parse_from([
        "spolia",
        "media",
        "--input",
        truncated_path.to_str().expect("utf8 path"),
        "--slot",
        "0",
    ])
    .expect("parse media truncated");
    let Command::Media(media_args) = media_cli.command else {
        panic!("expected media command");
    };
    let media_json = run_media(&media_args)
        .expect("invalid utf8 degrades instead of crashing")
        .expect("json output");
    let media_parsed: Value = serde_json::from_str(&media_json).expect("valid json");
    assert_eq!(media_parsed["status"], "truncated");
    assert!(media_parsed["media"].is_null());

    let media_out_cli = Cli::try_parse_from([
        "spolia",
        "media",
        "--input",
        truncated_path.to_str().expect("utf8 path"),
        "--output",
        truncated_out.to_str().expect("utf8 path"),
    ])
    .expect("parse media truncated output");
    let Command::Media(media_out_args) = media_out_cli.command else {
        panic!("expected media command");
    };
    let err = run_media(&media_out_args).expect_err("truncated binary write fails cleanly");
    assert!(err.to_string().contains("Truncated"));

    let analyze_trunc_cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--input",
        truncated_path.to_str().expect("utf8 path"),
        "--model",
        "gpt-4o",
        "--compact",
    ])
    .expect("parse analyze truncated");
    let Command::Analyze(analyze_trunc_args) = analyze_trunc_cli.command else {
        panic!("expected analyze command");
    };
    let trunc_report: Value =
        serde_json::from_str(&run_analyze(&analyze_trunc_args).expect("degraded report"))
            .expect("valid report json");
    assert_eq!(trunc_report["supported"], true);
    assert_eq!(trunc_report["meta"]["counting_mode"], "truncated");

    fs::write(
        &envelope_path,
        r#"{"request_id":"env-42","model_name":"gpt-4o","prompt_tokens":50,"request_body":"{invalid"}"#,
    )
    .expect("write envelope");
    fs::write(
        &valid_path,
        r#"{"model":"gpt-4o","messages":[{"role":"user","content":"Hello override"}]}"#,
    )
    .expect("write valid input");

    let override_cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--envelope",
        envelope_path.to_str().expect("utf8 path"),
        "--input",
        valid_path.to_str().expect("utf8 path"),
        "--compact",
    ])
    .expect("parse analyze envelope override");
    let Command::Analyze(override_args) = override_cli.command else {
        panic!("expected analyze command");
    };
    let override_report: Value =
        serde_json::from_str(&run_analyze(&override_args).expect("override report"))
            .expect("valid report json");
    assert_eq!(override_report["supported"], true);
    assert_eq!(override_report["meta"]["request_id"], "env-42");
    assert_eq!(override_report["meta"]["counting_mode"], "calibrated");
    assert_eq!(override_report["summary"]["prompt_tokens"], 50);
}

#[test]
fn bounded_streaming_reader_degrades_oversized_and_all_whitespace_without_oom() {
    let dir = TempDir::new("spolia-cli-bounded");
    let big_path = dir.join("oversized.json");
    let ws_path = dir.join("whitespace.json");

    let big_body = format!(
        "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
        "x".repeat(256 * 1024)
    );
    fs::write(&big_path, big_body.as_bytes()).expect("write oversized payload");
    fs::write(&ws_path, " \t\n".repeat(30_000).as_bytes()).expect("write whitespace payload");

    let analyze_cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--input",
        big_path.to_str().expect("utf8 path"),
        "--max-body-bytes",
        "64",
        "--compact",
    ])
    .expect("parse oversized analyze");
    let Command::Analyze(analyze_args) = analyze_cli.command else {
        panic!("expected analyze command");
    };
    let rep: Value = serde_json::from_str(&run_analyze(&analyze_args).expect("oversized report"))
        .expect("valid json");
    assert_eq!(rep["supported"], true);
    assert_eq!(rep["meta"]["counting_mode"], "oversized");

    let media_cli = Cli::try_parse_from([
        "spolia",
        "media",
        "--input",
        big_path.to_str().expect("utf8 path"),
        "--max-body-bytes",
        "64",
    ])
    .expect("parse oversized media");
    let Command::Media(media_args) = media_cli.command else {
        panic!("expected media command");
    };
    let media_rep: Value = serde_json::from_str(
        &run_media(&media_args)
            .expect("oversized media json")
            .expect("json"),
    )
    .expect("valid json");
    assert_eq!(media_rep["status"], "oversized");

    let ws_cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--input",
        ws_path.to_str().expect("utf8 path"),
        "--max-body-bytes",
        "64",
        "--compact",
    ])
    .expect("parse whitespace analyze");
    let Command::Analyze(ws_args) = ws_cli.command else {
        panic!("expected analyze command");
    };
    let ws_rep: Value = serde_json::from_str(&run_analyze(&ws_args).expect("whitespace report"))
        .expect("valid json");
    assert_eq!(ws_rep["meta"]["counting_mode"], "payload_missing");
    assert_eq!(ws_rep["schema_version"], 1);
    assert!(ws_rep["insights"].is_null());
}

#[test]
fn cli_supports_no_insights_and_max_content_chars_truncation() {
    let dir = TempDir::new("spolia-cli-profiler-flags");
    let payload_path = dir.join("profiler.json");
    fs::write(
        &payload_path,
        r#"{"model":"gpt-4o","messages":[{"role":"user","content":"你好世界abcdefghijklmnopqrstuvwxyz"}]}"#,
    )
    .expect("write payload");

    let cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--input",
        payload_path.to_str().expect("utf8 path"),
        "--no-insights",
        "--max-content-chars",
        "6",
        "--compact",
    ])
    .expect("parse profiler flags");
    let Command::Analyze(args) = cli.command else {
        panic!("expected analyze command");
    };
    let parsed: Value =
        serde_json::from_str(&run_analyze(&args).expect("run analyze")).expect("valid json");
    assert_eq!(parsed["schema_version"], 1);
    assert!(parsed["insights"].is_null());
    let item = &parsed["items"][0];
    assert_eq!(item["content"], "你好世界ab");
    assert_eq!(item["content_truncated"], true);
    assert_eq!(item["char_count"], 30);
}

#[test]
fn cli_supports_prepend_harness_pack_and_disable_harness_rule() {
    let dir = TempDir::new("spolia-cli-prepend");
    let payload_path = dir.join("req.json");
    let pack_path = dir.join("prepend.json");

    fs::write(
        &payload_path,
        r#"{"model":"gpt-4o","messages":[{"role":"system","content":"<available_skills>s</available_skills>\n<file path=\"a.rs\">fn a(){}</file>"}]}"#,
    )
    .expect("write payload");
    fs::write(
        &pack_path,
        r#"{"name":"cli-pre","rules":[{"kind":"xml_section_block","name":"pre_skills","scopes":["system"],"tags":["available_skills"],"category":"system","badge":"pre","default_title":"CLI Prepended Skills"}]}"#,
    )
    .expect("write pack");

    let cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--input",
        payload_path.to_str().expect("utf8 path"),
        "--prepend-harness-pack",
        pack_path.to_str().expect("utf8 path"),
        "--disable-harness-rule",
        "xml_injected_files",
        "--compact",
    ])
    .expect("parse prepend/disable flags");
    let Command::Analyze(args) = cli.command else {
        panic!("expected analyze command");
    };
    let parsed: Value =
        serde_json::from_str(&run_analyze(&args).expect("run analyze")).expect("valid json");
    let items = parsed["items"].as_array().expect("items");
    assert!(items.iter().any(|i| i["title"] == "CLI Prepended Skills"));
    assert!(!items.iter().any(|i| i["title"] == "a.rs"));

    // `--without-builtin-harness` disables built-in <available_skills> / <file> splitting.
    let no_builtin_cli = Cli::try_parse_from([
        "spolia",
        "analyze",
        "--input",
        payload_path.to_str().expect("utf8 path"),
        "--without-builtin-harness",
        "--compact",
    ])
    .expect("parse without-builtin-harness");
    let Command::Analyze(no_builtin_args) = no_builtin_cli.command else {
        panic!("expected analyze command");
    };
    let no_builtin: Value =
        serde_json::from_str(&run_analyze(&no_builtin_args).expect("run without builtins"))
            .expect("valid json");
    let no_builtin_items = no_builtin["items"].as_array().expect("items");
    assert_eq!(no_builtin_items.len(), 1);
    assert_eq!(no_builtin_items[0]["category"], "system");
}

#[test]
fn temp_dir_raii_cleans_up_on_drop_and_bounded_io_caps_whitespace_capacity_and_aux_files() {
    let dropped_path = {
        let dir = TempDir::new("spolia-cli-raii-drop");
        fs::write(dir.join("marker.txt"), b"ok").expect("write marker");
        assert!(dir.path.exists());
        dir.path.clone()
    };
    assert!(!dropped_path.exists());

    // Infinite whitespace stream terminates cleanly instead of looping forever.
    let infinite_ws = read_bounded_reader(io::repeat(b' '), 64).expect("infinite ws stops");
    assert!(matches!(infinite_ws, BoundedPayload::OversizedNonEmpty));

    // Exact-limit reads never double Vec capacity past `max_body_bytes`.
    for limit in [65_536usize, 131_073] {
        let exact = vec![b'a'; limit];
        let payload = read_bounded_reader(&exact[..], limit).expect("exact read");
        let BoundedPayload::Bytes(buf) = payload else {
            panic!("exact limit {limit} must not degrade");
        };
        assert_eq!(buf.len(), limit);
        assert!(buf.capacity() <= limit);

        let over = vec![b'a'; limit + 1];
        let over_payload = read_bounded_reader(&over[..], limit).expect("over read");
        assert!(matches!(over_payload, BoundedPayload::OversizedNonEmpty));
    }

    // Auxiliary config reads enforce byte caps cleanly.
    let dir = TempDir::new("spolia-cli-aux-limit");
    let aux_path = dir.join("oversized.json");
    fs::write(&aux_path, vec![b' '; 128]).expect("write aux file");
    let err = read_bounded_utf8_file(&aux_path, 64, "harness pack")
        .expect_err("oversized aux file must fail");
    assert!(err.to_string().contains("exceeds maximum size"));
    assert_eq!(
        read_bounded_utf8_file(&aux_path, 128, "harness pack")
            .expect("exact-limit aux file succeeds")
            .len(),
        128
    );
}
