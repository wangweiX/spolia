//! Differential byte-for-byte parity tests for the single-pass zero-copy streaming JSON emitter.
//!
//! Proves exact binary identity against `serde_json::to_vec` (`compact = true`) and
//! `serde_json::to_vec_pretty` (`compact = false`) across all four built-in protocols, escape
//! transcoding edge cases, scalar `max_content_chars` truncation, merged multi-chunk items,
//! `<= 2 MiB` / `> 2 MiB` inline media previews, degraded modes, and I/O error propagation.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{self, Write};

use base64::Engine as _;
use spolia::{
    AnalysisDetail, AnalysisInput, CountingMode, Engine, Locale, MediaUrlPolicy, ReportHotSummary,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn assert_all_emitters_identical(
    engine: &Engine,
    input: &AnalysisInput,
    body: Option<&[u8]>,
    detail_override: Option<AnalysisDetail>,
    label: &str,
) -> TestResult {
    let effective_detail = detail_override.unwrap_or_else(|| engine.detail());
    let report = match effective_detail {
        AnalysisDetail::Full => {
            if engine.detail() == AnalysisDetail::Full {
                engine.analyze_bytes(input, body)
            } else {
                let full_eng = Engine::builder()
                    .locale(engine.locale())
                    .detail(AnalysisDetail::Full)
                    .include_insights(engine.include_insights())
                    .max_content_chars(engine.max_content_chars())
                    .media_url_policy(engine.media_url_policy())
                    .max_media_url_chars(engine.max_media_url_chars())
                    .max_body_bytes(engine.max_body_bytes())
                    .bpe_max_threads(engine.bpe_max_threads())
                    .fast_json_ingress(engine.fast_json_ingress())
                    .build()?;
                full_eng.analyze_bytes(input, body)
            }
        }
        AnalysisDetail::SummaryOnly => engine.analyze_summary_bytes(input, body),
        _ => unreachable!("exhausted AnalysisDetail variants"),
    };
    let expected_summary = ReportHotSummary::from_report(&report);

    for compact in [true, false] {
        let mode = if compact { "compact" } else { "pretty" };
        let expected = if compact {
            serde_json::to_vec(&report)?
        } else {
            serde_json::to_vec_pretty(&report)?
        };

        let json_bytes = engine.analyze_json_bytes(input, body, detail_override, compact)?;
        assert_eq!(
            json_bytes, expected,
            "{label} ({mode}): analyze_json_bytes mismatch"
        );

        let dual = engine.analyze_dual_bytes(input, body, detail_override, compact)?;
        assert_eq!(
            dual.json, expected,
            "{label} ({mode}): analyze_dual_bytes json mismatch"
        );
        assert_eq!(
            dual.summary, expected_summary,
            "{label} ({mode}): analyze_dual_bytes summary mismatch"
        );

        let mut writer_buf = Vec::new();
        engine.analyze_to_writer(&mut writer_buf, input, body, detail_override, compact)?;
        assert_eq!(
            writer_buf, expected,
            "{label} ({mode}): analyze_to_writer mismatch"
        );

        let mut dual_writer_buf = Vec::new();
        let writer_summary = engine.analyze_dual_to_writer(
            &mut dual_writer_buf,
            input,
            body,
            detail_override,
            compact,
        )?;
        assert_eq!(
            dual_writer_buf, expected,
            "{label} ({mode}): analyze_dual_to_writer json mismatch"
        );
        assert_eq!(
            writer_summary, expected_summary,
            "{label} ({mode}): analyze_dual_to_writer summary mismatch"
        );

        let rep_bytes = report.to_json_bytes(compact)?;
        assert_eq!(
            rep_bytes, expected,
            "{label} ({mode}): AnalysisReport::to_json_bytes mismatch"
        );

        let rep_owned = report.clone().into_json_bytes(compact)?;
        assert_eq!(
            rep_owned, expected,
            "{label} ({mode}): AnalysisReport::into_json_bytes mismatch"
        );

        let mut rep_w = Vec::new();
        report.write_json_to(&mut rep_w, compact)?;
        assert_eq!(
            rep_w, expected,
            "{label} ({mode}): AnalysisReport::write_json_to mismatch"
        );

        let mut rep_owned_w = Vec::new();
        report.clone().into_json_writer(&mut rep_owned_w, compact)?;
        assert_eq!(
            rep_owned_w, expected,
            "{label} ({mode}): AnalysisReport::into_json_writer mismatch"
        );
    }
    Ok(())
}

fn sample_png_b64(payload_bytes: usize) -> String {
    let mut raw = Vec::with_capacity(32 + payload_bytes);
    raw.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    raw.extend_from_slice(&13u32.to_be_bytes());
    raw.extend_from_slice(b"IHDR");
    raw.extend_from_slice(&640u32.to_be_bytes());
    raw.extend_from_slice(&480u32.to_be_bytes());
    raw.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    raw.resize(raw.len() + payload_bytes, 0x5A);
    base64::engine::general_purpose::STANDARD.encode(raw)
}

fn sample_wav_b64(payload_bytes: usize) -> String {
    let mut raw = Vec::with_capacity(16 + payload_bytes);
    raw.extend_from_slice(b"RIFF\x24\x00\x00\x00WAVEfmt ");
    raw.resize(raw.len() + payload_bytes, 0x33);
    base64::engine::general_purpose::STANDARD.encode(raw)
}

fn sample_pdf_b64(payload_bytes: usize) -> String {
    let mut raw = Vec::with_capacity(16 + payload_bytes);
    raw.extend_from_slice(b"%PDF-1.7\n");
    raw.resize(raw.len() + payload_bytes, b'A');
    base64::engine::general_purpose::STANDARD.encode(raw)
}

fn build_escape_rich_raw_segment(min_bytes: usize) -> String {
    // Raw JSON string content (already JSON-escaped) exercising every RFC 8259 escape form:
    // canonical 2-byte escapes, `\/` (transcodes to `/`), control `\u0000`..`\u001F` with
    // uppercase hex (`\u001B` -> `\u001b`, `\u000A` -> `\n`, `\u0022` -> `\"`, `\u005C` -> `\\`),
    // BMP `\u4E2D`, surrogate pair `\uD83D\uDE80`, literal `\\u0041`, DEL (0x7F), and raw UTF-8.
    let unit = concat!(
        r#"log line \"quoted\" \\path\\ \/slash\/ \b\f\n\r\t "#,
        r#"\u0000\u0007\u0008\u0009\u000A\u000B\u000C\u000D\u001B\u001F"#,
        r#"\u0022\u005C\u002F\u0041\u4E2D\uD83D\uDE80 \\u0041 "#,
        "中文🚀\x7F end\\n"
    );
    let mut out = String::with_capacity(min_bytes + unit.len());
    while out.len() < min_bytes {
        out.push_str(unit);
    }
    out
}

#[test]
fn verbatim_large_spans_escapes_merges_and_truncation_match_serde_json_byte_for_byte() -> TestResult
{
    let seg_a = build_escape_rich_raw_segment(72 * 1024);
    let seg_b = build_escape_rich_raw_segment(68 * 1024);
    let plain_asst = format!(
        "{}{}",
        r#"Assistant plain prose with \/slash\/ and \uD83D\uDE80\n"#,
        "中文摘要条目 ".repeat(10_000)
    );
    let raw_body = format!(
        concat!(
            r#"{{"model":"gpt-4o","messages":["#,
            r#"{{"role":"system","content":"System prompt with \"quotes\" and \nnewlines."}},"#,
            r#"{{"role":"user","content":"Inspect both tool outputs and read a file."}},"#,
            r#"{{"role":"assistant","content":"Calling tools.","tool_calls":["#,
            r#"{{"id":"c1","type":"function","function":{{"name":"grep_logs","arguments":"{{\"q\":\"err\"}}"}}}},"#,
            r#"{{"id":"c2","type":"function","function":{{"name":"grep_logs","arguments":"{{\"q\":\"warn\"}}"}}}},"#,
            r#"{{"id":"c3","type":"function","function":{{"name":"read_file","arguments":"{{\"path\":\"/repo/src/lib.rs\"}}"}}}}"#,
            r#"]}},"#,
            r#"{{"role":"tool","tool_call_id":"c1","name":"grep_logs","content":"{seg_a}"}},"#,
            r#"{{"role":"tool","tool_call_id":"c2","name":"grep_logs","content":"{seg_b}"}},"#,
            r#"{{"role":"tool","tool_call_id":"c3","name":"read_file","content":"{seg_a}"}},"#,
            r#"{{"role":"assistant","content":"{plain_asst}"}}"#,
            r#"]}}"#
        ),
        seg_a = seg_a,
        seg_b = seg_b,
        plain_asst = plain_asst,
    );

    let mut tags = BTreeMap::new();
    tags.insert("env".to_string(), "prod".to_string());
    tags.insert("finish_reason".to_string(), "stop".to_string());
    let input = AnalysisInput {
        request_id: "req-escape-merge".to_string(),
        model_name: "gpt-4o".to_string(),
        scope: Some("gateway".to_string()),
        tags,
        capability: Some("chat".to_string()),
        request_endpoint: Some("/v1/chat/completions".to_string()),
        context_window: Some(128_000),
        prompt_tokens: Some(45_000),
        completion_tokens: Some(512),
        cache_read_tokens: Some(12_000),
        ..AnalysisInput::default()
    };

    for (locale, include_insights) in [(Locale::En, true), (Locale::ZhCn, false)] {
        for max_chars in [None, Some(0), Some(1), Some(19), Some(70_000)] {
            let engine = Engine::builder()
                .locale(locale)
                .include_insights(include_insights)
                .max_content_chars(max_chars)
                .build()?;
            assert_all_emitters_identical(
                &engine,
                &input,
                Some(raw_body.as_bytes()),
                None,
                &format!("chat-{locale:?}-ins={include_insights}-max={max_chars:?}"),
            )?;
            assert_all_emitters_identical(
                &engine,
                &input,
                Some(raw_body.as_bytes()),
                Some(AnalysisDetail::SummaryOnly),
                &format!("chat-summary-{locale:?}-max={max_chars:?}"),
            )?;
        }
    }

    // Verify fast_json_ingress(false) fallback produces identical output as well.
    let slow_engine = Engine::builder()
        .fast_json_ingress(false)
        .max_content_chars(Some(128))
        .build()?;
    assert_all_emitters_identical(
        &slow_engine,
        &input,
        Some(raw_body.as_bytes()),
        None,
        "chat-slow-ingress",
    )?;
    Ok(())
}

#[test]
fn all_four_protocols_and_inline_media_previews_match_serde_json_byte_for_byte() -> TestResult {
    let sub2m_png = sample_png_b64(60 * 1024); // ~80 KiB b64 (>= 64 KiB, <= 2 MiB)
    let over2m_png = sample_png_b64(2_200 * 1024); // > 2 MiB decoded -> elided preview
    let sub2m_wav = sample_wav_b64(60 * 1024);
    let sub2m_pdf = sample_pdf_b64(60 * 1024);
    let large_tool_text = build_escape_rich_raw_segment(70 * 1024);

    // 1. OpenAI Chat: padded Data-URI, >2MiB Data-URI, raw Base64 input_audio, and HTTP URL.
    let chat_media_body = format!(
        concat!(
            r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":["#,
            r#"{{"type":"text","text":"Inspect inline media and URLs."}},"#,
            r#"{{"type":"image_url","image_url":{{"url":"  data:image/png;base64,{sub2m_png}  ","detail":"high"}}}},"#,
            r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{over2m_png}","detail":"low"}}}},"#,
            r#"{{"type":"input_audio","input_audio":{{"data":"{sub2m_wav}","format":"wav"}}}},"#,
            r#"{{"type":"image_url","image_url":{{"url":"https://cdn.example.com/a.png?token=secret#frag"}}}}"#,
            r#"]}}]}}"#
        ),
        sub2m_png = sub2m_png,
        over2m_png = over2m_png,
        sub2m_wav = sub2m_wav,
    );
    let chat_in = AnalysisInput {
        request_id: "media-chat".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };
    for policy in [
        MediaUrlPolicy::Preserve,
        MediaUrlPolicy::StripQuery,
        MediaUrlPolicy::Redact,
    ] {
        let engine = Engine::builder()
            .media_url_policy(policy)
            .max_media_url_chars(Some(64))
            .build()?;
        assert_all_emitters_identical(
            &engine,
            &chat_in,
            Some(chat_media_body.as_bytes()),
            None,
            &format!("chat-media-{policy:?}"),
        )?;
    }

    // 2. OpenAI Responses: function_call_output, mcp_call, and raw-Base64 image_generation_call.
    let responses_body = format!(
        concat!(
            r#"{{"model":"gpt-5","instructions":"Audit Responses payloads.","input":["#,
            r#"{{"type":"function_call","call_id":"fc_1","name":"shell","arguments":"{{\"cmd\":\"ls\"}}"}},"#,
            r#"{{"type":"function_call_output","call_id":"fc_1","output":"{large_tool_text}"}},"#,
            r#"{{"type":"mcp_call","id":"mcp_1","server_label":"git","name":"diff","arguments":"{{}}","output":"{large_tool_text}"}},"#,
            r#"{{"type":"image_generation_call","id":"ig_1","status":"completed","output_format":"png","result":"{sub2m_png}"}}"#,
            r#"]}}"#
        ),
        large_tool_text = large_tool_text,
        sub2m_png = sub2m_png,
    );
    let resp_in = AnalysisInput {
        request_id: "media-responses".into(),
        model_name: "gpt-5".into(),
        capability: Some("responses".into()),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    };
    let engine = Engine::new()?;
    assert_all_emitters_identical(
        &engine,
        &resp_in,
        Some(responses_body.as_bytes()),
        None,
        "responses-media-and-tools",
    )?;

    // 3. Anthropic Messages: tool_result verbatim span, raw Base64 image & PDF document, plain assistant.
    let anthropic_body = format!(
        concat!(
            r#"{{"model":"claude-sonnet-4-5","max_tokens":1024,"system":"Be thorough.","messages":["#,
            r#"{{"role":"user","content":["#,
            r#"{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{sub2m_png}"}}}},"#,
            r#"{{"type":"document","source":{{"type":"base64","media_type":"application/pdf","data":"{sub2m_pdf}"}}}}"#,
            r#"]}},"#,
            r#"{{"role":"assistant","content":[{{"type":"tool_use","id":"tu_1","name":"search","input":{{"q":"a"}}}}]}},"#,
            r#"{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"tu_1","content":"{large_tool_text}"}}]}},"#,
            r#"{{"role":"assistant","content":"{large_tool_text}"}}"#,
            r#"]}}"#
        ),
        sub2m_png = sub2m_png,
        sub2m_pdf = sub2m_pdf,
        large_tool_text = large_tool_text,
    );
    let anth_in = AnalysisInput {
        request_id: "media-anthropic".into(),
        model_name: "claude-sonnet-4-5".into(),
        request_endpoint: Some("/v1/messages".into()),
        ..AnalysisInput::default()
    };
    assert_all_emitters_identical(
        &engine,
        &anth_in,
        Some(anthropic_body.as_bytes()),
        None,
        "anthropic-media-and-tools",
    )?;

    // 4. Google Gemini: inlineData raw Base64, functionResponse verbatim span, and plain model turn.
    let gemini_body = format!(
        concat!(
            r#"{{"contents":["#,
            r#"{{"role":"user","parts":[{{"inlineData":{{"mimeType":"image/png","data":"{sub2m_png}"}}}}]}},"#,
            r#"{{"role":"model","parts":[{{"functionCall":{{"name":"fetch","args":{{"id":1}}}}}}]}},"#,
            r#"{{"role":"user","parts":[{{"functionResponse":{{"name":"fetch","response":{{"output":"{large_tool_text}"}}}}}}]}},"#,
            r#"{{"role":"model","parts":[{{"text":"{large_tool_text}"}}]}}"#,
            r#"]}}"#
        ),
        sub2m_png = sub2m_png,
        large_tool_text = large_tool_text,
    );
    let gem_in = AnalysisInput {
        request_id: "media-gemini".into(),
        model_name: "gemini-2.5-pro".into(),
        request_endpoint: Some("/v1beta/models/gemini-2.5-pro:generateContent".into()),
        ..AnalysisInput::default()
    };
    assert_all_emitters_identical(
        &engine,
        &gem_in,
        Some(gemini_body.as_bytes()),
        None,
        "gemini-media-and-tools",
    )?;
    Ok(())
}

#[test]
fn degraded_modes_and_writer_broken_pipe_errors_behave_exact() -> TestResult {
    let engine = Engine::builder().max_body_bytes(64).build()?;

    let cases: [(&str, AnalysisInput, Option<&[u8]>); 5] = [
        (
            "payload-missing",
            AnalysisInput {
                request_id: "d1".into(),
                model_name: "gpt-4o".into(),
                ..AnalysisInput::default()
            },
            None,
        ),
        (
            "truncated-json",
            AnalysisInput {
                request_id: "d2".into(),
                model_name: "gpt-4o".into(),
                ..AnalysisInput::default()
            },
            Some(b"{\"messages\":[{\"role\":\"user\""),
        ),
        (
            "oversized-body",
            AnalysisInput {
                request_id: "d3".into(),
                model_name: "gpt-4o".into(),
                ..AnalysisInput::default()
            },
            Some(
                br#"{"model":"gpt-4o","messages":[{"role":"user","content":"exceeds 64 bytes limit cleanly"}]}"#,
            ),
        ),
        (
            "forced-oversized",
            AnalysisInput {
                request_id: "d4".into(),
                model_name: "gpt-4o".into(),
                forced_counting_mode: Some(CountingMode::Oversized),
                ..AnalysisInput::default()
            },
            Some(b"{}"),
        ),
        (
            "unsupported-capability",
            AnalysisInput {
                request_id: "d5".into(),
                model_name: "text-embedding-3-small".into(),
                capability: Some("embeddings".into()),
                ..AnalysisInput::default()
            },
            Some(b"{\"input\":\"hi\"}"),
        ),
    ];

    for (label, input, body) in cases {
        assert_all_emitters_identical(&engine, &input, body, None, label)?;
    }

    struct FailingWriter {
        remaining: usize,
    }

    impl Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.remaining == 0 {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"));
            }
            let take = buf.len().min(self.remaining);
            self.remaining -= take;
            Ok(take)
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.remaining == 0 {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "flush failed"));
            }
            Ok(())
        }
    }

    let ok_engine = Engine::new()?;
    let ok_in = AnalysisInput {
        request_id: "err-prop".into(),
        model_name: "gpt-4o".into(),
        ..AnalysisInput::default()
    };
    let ok_body = br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hello world"}]}"#;
    for compact in [true, false] {
        let res = ok_engine.analyze_to_writer(
            FailingWriter { remaining: 24 },
            &ok_in,
            Some(ok_body),
            None,
            compact,
        );
        assert_eq!(res.err().map(|e| e.kind()), Some(io::ErrorKind::BrokenPipe));

        let res2 = ok_engine.analyze_dual_to_writer(
            FailingWriter { remaining: 0 },
            &ok_in,
            Some(ok_body),
            None,
            compact,
        );
        assert_eq!(
            res2.err().map(|e| e.kind()),
            Some(io::ErrorKind::BrokenPipe)
        );
    }
    Ok(())
}
