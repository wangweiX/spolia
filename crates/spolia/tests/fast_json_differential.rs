//! Differential, adversarial, and property-based equivalence tests for direct-byte `fast_json`,
//! fused L2-hot BPE, and single/few-span escaped zero-allocation parallel BPE.

#![forbid(unsafe_code)]

use std::sync::Arc;

use proptest::prelude::*;
use serde_json::json;
use spolia::registry::protocol::{
    DetectContext, ExtractContext, ExtractedProtocolPayload, JsonObject, ProtocolDetection,
    WireProtocol,
};
use spolia::{AnalysisInput, BoundedParallelExecutor, CountingMode, Engine, ValidatedMediaSource};

#[derive(Debug)]
struct NoMatchSentinelProtocol;

impl WireProtocol for NoMatchSentinelProtocol {
    fn id(&self) -> &'static str {
        "no_match_sentinel"
    }

    fn priority(&self) -> i32 {
        -1000
    }

    fn supports_capability(&self, _: &str) -> bool {
        true
    }

    fn detect(&self, _: &DetectContext<'_>) -> ProtocolDetection {
        ProtocolDetection::NoMatch
    }

    fn extract(&self, _: &JsonObject, _: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        ExtractedProtocolPayload::default()
    }

    fn iter_inline_media<'a>(&self, _: &'a JsonObject) -> Vec<ValidatedMediaSource<'a>> {
        Vec::new()
    }
}

fn build_serde_reference_engine(max_threads: usize) -> Result<Engine, spolia::SpoliaError> {
    Engine::builder()
        .bpe_max_threads(max_threads)
        .fast_json_ingress(false)
        .with_protocol(Arc::new(NoMatchSentinelProtocol))
        .build()
}

fn chat_input(id: &str) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    }
}

fn responses_input(id: &str) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: "gpt-5".into(),
        capability: Some("responses".into()),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    }
}

#[test]
fn c2_giant_single_escaped_span_matches_serde_json_bit_for_bit() {
    let unit = "line_data \"quoted\" \\\\ path/file.rs \u{1F680} 上下文校准\n";
    let mut big = String::with_capacity(2_700_000);
    while big.len() < 2_650_000 {
        big.push_str(unit);
    }
    let body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": big}
        ]
    }))
    .expect("serialize giant span");

    let input = chat_input("giant-single-span");
    let fast_1t = Engine::builder().bpe_max_threads(1).build().expect("1T");
    let fast_4t = Engine::builder().bpe_max_threads(4).build().expect("4T");
    let serde_ref = build_serde_reference_engine(4).expect("build serde reference engine");

    let rep_ref = serde_ref.analyze_bytes(&input, Some(body.as_bytes()));
    let rep_1t = fast_1t.analyze_bytes(&input, Some(body.as_bytes()));
    let rep_4t = fast_4t.analyze_bytes(&input, Some(body.as_bytes()));

    assert!(rep_ref.supported);
    assert_eq!(rep_1t, rep_ref);
    assert_eq!(rep_4t, rep_ref);
}

#[test]
fn c2_single_and_few_span_escaped_summary_parallel_bpe_matches_full_bit_for_bit() {
    let eng_8t = Engine::builder().bpe_max_threads(8).build().expect("8T");
    let eng_1t = Engine::builder().bpe_max_threads(1).build().expect("1T");
    let meta = chat_input("c2-single-few-escaped");

    // Single ~3.2 MiB escaped tool output (mixed ASCII, quotes, backslashes, `\n`, CJK, emoji, `\u000a`)
    let unit =
        "2026-12-19 INFO fn run(s: &str) -> \"ok\" \\\\ 上下文校准 🚀\n  indented continuation\n";
    let mut big_escaped = String::with_capacity(3_300_000);
    while big_escaped.len() < 3_250_000 {
        big_escaped.push_str(unit);
    }
    let single_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"/repo/huge.log\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": big_escaped}
        ]
    }))
    .expect("serialize single escaped");

    let mut expected_single = eng_8t.analyze_bytes(&meta, Some(single_body.as_bytes()));
    for item in &mut expected_single.items {
        item.content = String::new();
    }
    let summary_single_8t = eng_8t.analyze_summary_bytes(&meta, Some(single_body.as_bytes()));
    let summary_single_1t = eng_1t.analyze_summary_bytes(&meta, Some(single_body.as_bytes()));
    let eng_2t = Engine::builder().bpe_max_threads(2).build().expect("2T");
    let eng_4t = Engine::builder().bpe_max_threads(4).build().expect("4T");
    let eng_bounded = Engine::builder()
        .bpe_max_threads(8)
        .parallel_executor(BoundedParallelExecutor::shared(3))
        .build()
        .expect("bounded");
    assert_eq!(summary_single_8t, expected_single);
    assert_eq!(summary_single_1t, expected_single);
    assert_eq!(
        eng_2t.analyze_summary_bytes(&meta, Some(single_body.as_bytes())),
        expected_single
    );
    assert_eq!(
        eng_4t.analyze_summary_bytes(&meta, Some(single_body.as_bytes())),
        expected_single
    );
    assert_eq!(
        eng_bounded.analyze_summary_bytes(&meta, Some(single_body.as_bytes())),
        expected_single
    );
    assert!(
        summary_single_8t
            .items
            .iter()
            .all(|i| i.content.is_empty() && i.content.capacity() == 0)
    );

    // Dense escaped `\n\n` every 2 chars (>450 KiB raw) exercises exact parity boundary snapping.
    let dense_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "tool", "name": "bash", "content": format!("head\n{}", "a\n\n".repeat(120_000))}
        ]
    }))
    .expect("serialize dense");
    let mut expected_dense = eng_1t.analyze_bytes(&meta, Some(dense_body.as_bytes()));
    for item in &mut expected_dense.items {
        item.content = String::new();
    }
    assert_eq!(
        eng_8t.analyze_summary_bytes(&meta, Some(dense_body.as_bytes())),
        expected_dense
    );

    // Few-span (2 x ~1.5 MiB escaped tool outputs on 8T: `alive_raw_count=2 < max_threads=8`)
    let half_escaped = unit.repeat(18_000);
    let few_body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"echo 1\"}"}},
                {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"echo 2\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": half_escaped},
            {"role": "tool", "tool_call_id": "c2", "name": "bash", "content": half_escaped}
        ]
    }))
    .expect("serialize few escaped");

    let mut expected_few = eng_8t.analyze_bytes(&meta, Some(few_body.as_bytes()));
    for item in &mut expected_few.items {
        item.content = String::new();
    }
    let summary_few_8t = eng_8t.analyze_summary_bytes(&meta, Some(few_body.as_bytes()));
    let summary_few_1t = eng_1t.analyze_summary_bytes(&meta, Some(few_body.as_bytes()));
    assert_eq!(summary_few_8t, expected_few);
    assert_eq!(summary_few_1t, expected_few);

    // Single ~1.2 MiB escaped span with invalid UTF-8 in chunk 2 must degrade cleanly to Truncated.
    let good_prefix = "line with escape \\n and text ".repeat(20_000);
    let bad_single = [
        br#"{"model":"gpt-4o","messages":[{"role":"tool","name":"bash","content":""#.as_slice(),
        good_prefix.as_bytes(),
        &[0xE4, 0xB8],
        good_prefix.as_bytes(),
        br#""}]}"#.as_slice(),
    ]
    .concat();
    assert_eq!(
        eng_8t
            .analyze_summary_bytes(&meta, Some(&bad_single))
            .meta
            .counting_mode,
        CountingMode::Truncated
    );

    // Single ~1 MiB assistant span containing escaped `\u003cthink\u003e` falls back cleanly and matches Full.
    let asst_escaped_lt = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"assistant","content":"\u003cthink\u003ePlan\u003c/think\u003e{}"}}]}}"#,
        "body line\\n".repeat(60_000)
    );
    let mut expected_asst = eng_8t.analyze_bytes(&meta, Some(asst_escaped_lt.as_bytes()));
    for item in &mut expected_asst.items {
        item.content = String::new();
    }
    assert_eq!(
        eng_8t.analyze_summary_bytes(&meta, Some(asst_escaped_lt.as_bytes())),
        expected_asst
    );
}

#[test]
fn c2_adversarial_malformed_and_spoofed_json_bytes_match_serde_json() {
    let fast_4t = Engine::builder().bpe_max_threads(4).build().expect("4T");
    let fast_1t = Engine::builder().bpe_max_threads(1).build().expect("1T");
    let serde_ref = build_serde_reference_engine(4).expect("build serde reference engine");
    let meta = chat_input("adversarial");

    let pad_70k = "A".repeat(70_000);
    let pad_3m_b64 = "QUFB".repeat(750_000);
    let chat_msg = |body: &[u8]| {
        [
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":""#.as_slice(),
            body,
            br#""}]}"#.as_slice(),
        ]
        .concat()
    };
    let dup_msg = |body: &[u8]| {
        [
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":""#.as_slice(),
            body,
            br#"","content":"clean survivor"}]}"#.as_slice(),
        ]
        .concat()
    };
    let media_msg = |suffix: &[u8]| {
        [
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"#.as_slice(),
            pad_3m_b64.as_bytes(),
            suffix,
            br#""}}]}]}"#.as_slice(),
        ]
        .concat()
    };

    let invalid_cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "bad_utf8_deferred_text",
            chat_msg(&[pad_70k.as_bytes(), &[0xE4, 0xB8]].concat()),
        ),
        ("bad_utf8_oversized_media", media_msg(&[0xE4, 0xB8])),
        (
            "bad_utf8_overwritten_dup_key",
            dup_msg(&[pad_70k.as_bytes(), &[0xFF, 0xFE]].concat()),
        ),
        (
            "raw_ctrl_overwritten_dup_key",
            dup_msg(&[pad_70k.as_bytes(), &[0x07]].concat()),
        ),
        ("raw_nul_small", chat_msg(b"hi\x00there")),
        (
            "raw_tab_deferred",
            chat_msg(&[pad_70k.as_bytes(), b"\t"].concat()),
        ),
        (
            "raw_lf_deferred",
            chat_msg(&[pad_70k.as_bytes(), b"\n"].concat()),
        ),
        (
            "raw_us_deferred",
            chat_msg(&[pad_70k.as_bytes(), &[0x1F]].concat()),
        ),
        ("raw_lf_oversized_media", media_msg(b"\n")),
        ("lone_high_surrogate", chat_msg(br"\uD800")),
        ("lone_low_surrogate", chat_msg(br"\uDC00")),
        ("broken_surrogate_pair", chat_msg(br"\uD800\u0041")),
        ("invalid_hex_escape", chat_msg(br"\x41")),
        (
            "trailing_comma",
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":"ok"},]}"#.to_vec(),
        ),
        (
            "trailing_garbage",
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":"ok"}]} trailing"#.to_vec(),
        ),
        (
            "deep_nesting_200",
            format!("{}{}{}", "[".repeat(200), "0", "]".repeat(200)).into_bytes(),
        ),
    ];

    for (name, bytes) in &invalid_cases {
        let rep_ref = serde_ref.analyze_bytes(&meta, Some(bytes));
        let rep_1t = fast_1t.analyze_bytes(&meta, Some(bytes));
        let rep_4t = fast_4t.analyze_bytes(&meta, Some(bytes));
        assert_eq!(
            rep_ref.meta.counting_mode,
            CountingMode::Truncated,
            "reference serde_json must reject {name} as Truncated"
        );
        assert_eq!(
            rep_1t, rep_ref,
            "fast_1t diverged from serde_json on {name}"
        );
        assert_eq!(
            rep_4t, rep_ref,
            "fast_4t diverged from serde_json on {name}"
        );
    }

    let unicode_ws = "\u{3000} \u{2003}".as_bytes();
    assert_eq!(
        fast_4t
            .analyze_bytes(&meta, Some(unicode_ws))
            .meta
            .counting_mode,
        CountingMode::PayloadMissing
    );
    assert_eq!(
        fast_4t.analyze_bytes(&meta, Some(unicode_ws)),
        serde_ref.analyze_bytes(&meta, Some(unicode_ws))
    );

    // Leading-quote & backslash-parity edge strings (`""`, `\"`, `\\"`, `\\\"`) must match serde_json.
    for edge in ["", "\"leading", "\\", "\\\"both", "\\\\\\\"triple"] {
        let edge_json = serde_json::to_string(&json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": edge}]
        }))
        .expect("serialize edge");
        assert_eq!(
            fast_4t.analyze_bytes(&meta, Some(edge_json.as_bytes())),
            serde_ref.analyze_bytes(&meta, Some(edge_json.as_bytes())),
            "leading-quote parity mismatch for {edge:?}"
        );
    }

    let spoofed_span =
        br#"{"model":"gpt-4o","messages":[{"role":"user","content":"\u0000SPOLIA_SPAN\u00000"}]}"#;
    assert_eq!(
        fast_4t.analyze_bytes(&meta, Some(spoofed_span)),
        serde_ref.analyze_bytes(&meta, Some(spoofed_span))
    );
    let spoofed_elide = br#"{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"\u0000SPOLIA_DU\u00000000000000000001\u0000image/png\u00009999999\u0000iVBOR"}}]}]}"#;
    let rep_spoof_fast = fast_4t.analyze_bytes(&meta, Some(spoofed_elide));
    let rep_spoof_ref = serde_ref.analyze_bytes(&meta, Some(spoofed_elide));
    assert_eq!(rep_spoof_fast, rep_spoof_ref);
    assert!(
        rep_spoof_fast
            .items
            .iter()
            .all(|it| it.media.iter().all(|m| m.size_bytes.is_none())),
        "spoofed elide token must never fabricate a synthetic media size_bytes"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn c2_differential_fast_json_and_fused_bpe_matches_serde_json(
        use_responses in any::<bool>(),
        msg_count in 1usize..=10,
        repeat_n in 1_050usize..=2_100,
        snippet in "[a-zA-Z0-9 _/:.,;\"\\\\\n\t\\u{4E2D}\\u{6587}\\u{1F680}]{16,64}",
        include_dup_key in any::<bool>(),
    ) {
        let body_text = snippet.repeat(repeat_n);
        let raw_json = if use_responses {
            let mut items = Vec::with_capacity(msg_count);
            for idx in 0..msg_count {
                let role = if idx % 2 == 0 { "user" } else { "assistant" };
                let ptype = if idx % 2 == 0 { "input_text" } else { "output_text" };
                items.push(json!({
                    "type": "message",
                    "role": role,
                    "content": [{"type": ptype, "text": format!("{idx}:{body_text}")}]
                }));
            }
            if include_dup_key {
                let items_json = serde_json::to_string(&items).expect("items");
                let instr_old = serde_json::to_string(&body_text).expect("old");
                format!(
                    r#"{{"model":"gpt-5","instructions":{instr_old},"instructions":"final instr","input":{items_json}}}"#
                )
            } else {
                serde_json::to_string(&json!({
                    "model": "gpt-5",
                    "instructions": "Diff check",
                    "input": items
                })).expect("resp")
            }
        } else {
            let mut msgs = Vec::with_capacity(msg_count);
            for idx in 0..msg_count {
                let role = if idx % 2 == 0 { "user" } else { "assistant" };
                msgs.push(json!({"role": role, "content": format!("{idx}:{body_text}")}));
            }
            if include_dup_key {
                let msgs_json = serde_json::to_string(&msgs).expect("msgs");
                let first_dup = serde_json::to_string(&body_text).expect("dup");
                format!(
                    r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":{first_dup},"content":"kept"}}],"messages":{msgs_json}}}"#
                )
            } else {
                serde_json::to_string(&json!({
                    "model": "gpt-4o",
                    "messages": msgs
                })).expect("chat")
            }
        };

        let meta = if use_responses {
            responses_input("diff-resp")
        } else {
            chat_input("diff-chat")
        };
        let fast_1t = Engine::builder().bpe_max_threads(1).build().expect("1T");
        let fast_4t = Engine::builder().bpe_max_threads(4).build().expect("4T");
        let serde_ref = build_serde_reference_engine(4).expect("build serde reference engine");

        let rep_ref = serde_ref.analyze_bytes(&meta, Some(raw_json.as_bytes()));
        let rep_1t = fast_1t.analyze_bytes(&meta, Some(raw_json.as_bytes()));
        let rep_4t = fast_4t.analyze_bytes(&meta, Some(raw_json.as_bytes()));

        prop_assert_eq!(&rep_1t, &rep_ref);
        prop_assert_eq!(&rep_4t, &rep_ref);
    }

    #[test]
    fn c2_proptest_single_and_few_span_escaped_summary_matches_full(
        span_count in 1usize..=3,
        repeat_n in 5_200usize..=8_500,
        snippet in "[a-zA-Z0-9 _/:.,;\"\\\\\n\t\\u{4E2D}\\u{6587}\\u{1F680}]{24,64}",
    ) {
        // Ensures single-span (>400 KiB, crossing 131,072-char chunk boundaries) & few-span (<8T)
        // escaped verbatim SummaryOnly BPE matches Full bit-for-bit across 1T and 8T.
        let body_text = format!("prefix\n{}", snippet.repeat(repeat_n));
        let mut msgs = Vec::with_capacity(span_count);
        for idx in 0..span_count {
            msgs.push(json!({
                "role": "tool",
                "name": format!("tool_{idx}"),
                "content": format!("span-{idx}:{body_text}")
            }));
        }
        let raw_json = serde_json::to_string(&json!({
            "model": "gpt-4o",
            "messages": msgs
        }))
        .expect("serialize");
        let meta = chat_input("prop-single-escaped");
        let eng_8t = Engine::builder().bpe_max_threads(8).build().expect("8T");
        let eng_1t = Engine::builder().bpe_max_threads(1).build().expect("1T");

        let mut expected = eng_8t.analyze_bytes(&meta, Some(raw_json.as_bytes()));
        for item in &mut expected.items {
            item.content = String::new();
        }
        let sum_8t = eng_8t.analyze_summary_bytes(&meta, Some(raw_json.as_bytes()));
        let sum_1t = eng_1t.analyze_summary_bytes(&meta, Some(raw_json.as_bytes()));
        prop_assert_eq!(&sum_8t, &expected);
        prop_assert_eq!(&sum_1t, &expected);
    }
}

#[test]
fn c2_parallel_quote_dense_tile_boundaries_and_single_buffer_full_bpe() {
    let fast_1t = Engine::builder().bpe_max_threads(1).build().expect("1T");
    let fast_4t = Engine::builder().bpe_max_threads(4).build().expect("4T");
    let serde_ref = build_serde_reference_engine(4).expect("serde ref");
    let meta = chat_input("quote-dense-tiles");

    // 1. ~2.4 MiB quote-dense span crossing 256 KiB / 1 MiB / 2 MiB tile boundaries + later message.
    let unit = r#"log \"q1\" \\ \"q2\" \\\"q3\\\" \u00e9\u4e2d\uD83D\uDE80\n"#;
    let mut dense = String::with_capacity(2_500_000);
    while dense.len() < 2_400_000 {
        dense.push_str(unit);
    }
    let body = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"tool","name":"bash","content":"{dense}"}},{{"role":"user","content":"follow-up \"quoted\" turn"}}]}}"#
    );
    let rep_ref = serde_ref.analyze_bytes(&meta, Some(body.as_bytes()));
    assert_eq!(fast_1t.analyze_bytes(&meta, Some(body.as_bytes())), rep_ref);
    assert_eq!(fast_4t.analyze_bytes(&meta, Some(body.as_bytes())), rep_ref);
    let mut sum_ref = rep_ref;
    for it in &mut sum_ref.items {
        it.content = String::new();
    }
    assert_eq!(
        fast_4t.analyze_summary_bytes(&meta, Some(body.as_bytes())),
        sum_ref
    );

    // 2. Backslash run straddling exact `256 KiB + 1 MiB` tile boundary (even closing vs odd escaped).
    let prefix = r#"\"a\""#.repeat(52_429); // > 256 KiB with dense escaped quotes
    let tile_boundary = 256 * 1024 + 1024 * 1024;
    let pad = "x".repeat(tile_boundary - prefix.len() - 2);
    let even_json = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":"{prefix}{pad}\\\\"}}]}}"#
    );
    let odd_json = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":"{prefix}{pad}\\\\\"tail"}}]}}"#
    );
    for raw in [&even_json, &odd_json] {
        assert_eq!(
            fast_4t.analyze_bytes(&meta, Some(raw.as_bytes())),
            serde_ref.analyze_bytes(&meta, Some(raw.as_bytes()))
        );
    }

    // 3. Control byte 0x1F and invalid UTF-8 0xFF past 1.5 MiB inside quote-dense span -> Truncated.
    let big_pad = r#"\"x\""#.repeat(390_000);
    for bad in [b"\x1f".as_slice(), &[0xFF, 0xFE]] {
        let mut malformed =
            br#"{"model":"gpt-4o","messages":[{"role":"tool","name":"bash","content":""#.to_vec();
        malformed.extend_from_slice(big_pad.as_bytes());
        malformed.extend_from_slice(bad);
        malformed.extend_from_slice(br#"tail"}]}"#);
        assert_eq!(
            fast_4t
                .analyze_bytes(&meta, Some(&malformed))
                .meta
                .counting_mode,
            CountingMode::Truncated
        );
        assert_eq!(
            fast_4t
                .analyze_summary_bytes(&meta, Some(&malformed))
                .meta
                .counting_mode,
            CountingMode::Truncated
        );
    }
}
