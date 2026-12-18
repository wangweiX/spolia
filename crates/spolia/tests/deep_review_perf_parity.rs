//! Performance fast-path equivalence tests covering O(M log M) BPE, two-tier image headers,
//! 16-byte LUT Base64/SWAR UTF-8, oversized media DOM elision, and multi-thread BPE determinism.

#![forbid(unsafe_code)]

mod common;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use common::dom_forced_engine_no_fast_ingress;
use serde_json::json;
use spolia::protocols::extensions::{parse_inline_image_dimensions, validate_and_measure_base64};
use spolia::types::count_utf8_chars;
use spolia::{
    AnalysisInput, DEFAULT_BPE_MAX_THREADS, Engine, MAX_ANALYZE_BODY_BYTES, O200kTokenizer,
    TokenCounter,
};

#[test]
fn bpe_32k_unbroken_token_and_streaming_unicode_chunking() {
    let tok = O200kTokenizer::from_embedded().expect("embedded o200k loads");

    let unbroken_32k = "QmFzZTY0UGF5bG9hZFRva2VuMTIzNDU2Nzg5MA".repeat(865);
    let tokens_32k = tok.count_tokens(&unbroken_32k);
    assert!(tokens_32k > 1_000 && tokens_32k < unbroken_32k.len() as u64);
    assert_eq!(
        tokens_32k,
        tok.count_tokens_with_max_threads(&unbroken_32k, 4)
    );

    // Streaming >280k-char mixed Unicode document (forces 3x 131,072-char chunks).
    let line_a = "你好世界🚀Rust上下文引擎 token calibration 2026!\n";
    let line_b = "  indented continuation line with emoji 🎯\n\n";
    let mut big_unicode = String::with_capacity(600_000);
    for idx in 0..7_000 {
        big_unicode.push_str(if idx % 5 == 0 { line_b } else { line_a });
    }
    assert!(big_unicode.chars().count() > 270_000);
    let total = tok.count_tokens(&big_unicode);
    assert!(total > 100_000);
}

#[test]
fn two_tier_stack_image_dimensions_png_gif_webp_bmp_and_exif_jpeg() {
    // GIF89a (640x480)
    let mut gif = Vec::from(&b"GIF89a"[..]);
    gif.extend_from_slice(&640u16.to_le_bytes());
    gif.extend_from_slice(&480u16.to_le_bytes());
    gif.extend_from_slice(&[0u8; 8]);
    assert_eq!(
        parse_inline_image_dimensions(&BASE64_STANDARD.encode(&gif)),
        Some((640, 480))
    );

    // BMP top-down negative height (800x-600 -> 800x600)
    let mut bmp = vec![0u8; 32];
    bmp[0] = b'B';
    bmp[1] = b'M';
    bmp[18..22].copy_from_slice(&800i32.to_le_bytes());
    bmp[22..26].copy_from_slice(&(-600i32).to_le_bytes());
    assert_eq!(
        parse_inline_image_dimensions(&BASE64_STANDARD.encode(&bmp)),
        Some((800, 600))
    );

    // WebP VP8X (1024x768)
    let mut webp = vec![0u8; 32];
    webp[0..4].copy_from_slice(b"RIFF");
    webp[8..12].copy_from_slice(b"WEBP");
    webp[12..16].copy_from_slice(b"VP8X");
    let w_minus_1 = 1023u32.to_le_bytes();
    let h_minus_1 = 767u32.to_le_bytes();
    webp[24..27].copy_from_slice(&w_minus_1[..3]);
    webp[27..30].copy_from_slice(&h_minus_1[..3]);
    assert_eq!(
        parse_inline_image_dimensions(&BASE64_STANDARD.encode(&webp)),
        Some((1024, 768))
    );

    // JPEG with a 4 KiB APP1/EXIF segment before SOF0 (forces Tier-2 64 KiB fallback).
    let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1];
    let exif_seg_len: u16 = 4098;
    jpeg.extend_from_slice(&exif_seg_len.to_be_bytes());
    jpeg.resize(jpeg.len() + 4096, 0x11);
    jpeg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8]);
    jpeg.extend_from_slice(&1080u16.to_be_bytes());
    jpeg.extend_from_slice(&1920u16.to_be_bytes());
    jpeg.extend_from_slice(&[1, 1, 0x11, 0]);
    assert_eq!(
        parse_inline_image_dimensions(&BASE64_STANDARD.encode(&jpeg)),
        Some((1920, 1080))
    );
}

#[test]
fn default_256_mib_limit_and_lut_bpe_utf8_fastpaths_parity() {
    assert_eq!(MAX_ANALYZE_BODY_BYTES, 256 * 1024 * 1024);
    let engine = Engine::new().expect("default engine builds");
    assert_eq!(engine.max_body_bytes(), 256 * 1024 * 1024);

    // Differential check for 16-byte LUT Base64 validator across chunk boundaries, whitespace, padding, and invalid bytes.
    assert_eq!(validate_and_measure_base64("", 0), None);
    let mut b64 = String::new();
    for len in 1..=80usize {
        let raw: Vec<u8> = (0..len).map(|i| (i * 37) as u8).collect();
        let encoded = BASE64_STANDARD.encode(&raw);
        assert_eq!(validate_and_measure_base64(&encoded, 0), Some(len));
        if !encoded.is_empty() {
            b64.clear();
            b64.push_str("  \t");
            for (idx, ch) in encoded.chars().enumerate() {
                if idx == 15 || idx == 16 || idx == 31 {
                    b64.push('\n');
                }
                b64.push(ch);
            }
            b64.push_str("\r\n ");
            assert_eq!(validate_and_measure_base64(&b64, 0), Some(len));
        }
    }
    assert_eq!(validate_and_measure_base64("   \t\r\n  ", 0), Some(0));
    for bad_pos in [0usize, 1, 15, 16, 17, 31, 32, 47] {
        let mut s = "QUFB".repeat(16);
        s.replace_range(bad_pos..bad_pos + 1, "!");
        assert_eq!(validate_and_measure_base64(&s, 0), None);
    }

    // Differential check for auto-vectorized UTF-8 scalar counter across 1..4-byte code points.
    for sample in [
        "",
        "plain ascii 0123456789",
        "café naïve résumé — Привет мир",
        "你好上下文分解引擎🚀🔥✅",
        &"Rust🦀中文2026\n".repeat(500),
    ] {
        assert_eq!(count_utf8_chars(sample), sample.chars().count());
    }

    // Verify ASCII fast-paths and 512-slot stack memoization in O200kTokenizer agree across edge cases.
    let tok = O200kTokenizer::global();
    let edge_unit = concat!(
        "HTTPServer fooBar FOOBarBAZ FOO123 7 42 123 12345 42² ",
        "don't WE'RE user's 's 's's .rs /v1/responses ",
        "    \t  indented\r\n\n  \u{00A0}你好世界🚀\n"
    );
    let single = tok.count_tokens(edge_unit);
    let repeated = edge_unit.repeat(20);
    assert!(repeated.len() >= 2048);
    assert_eq!(tok.count_tokens(&repeated), single * 20);
}

#[test]
fn elided_oversized_media_dom_matches_full_dom_and_blocks_spoofed_tokens() {
    let mut big_png = Vec::with_capacity(2_300_032);
    big_png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    big_png.extend_from_slice(&13u32.to_be_bytes());
    big_png.extend_from_slice(b"IHDR");
    big_png.extend_from_slice(&1920u32.to_be_bytes());
    big_png.extend_from_slice(&1080u32.to_be_bytes());
    big_png.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    big_png.resize(2_300_000, 0x5A);
    let png_uri = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&big_png));
    assert!(png_uri.len() >= 2_850_000);

    let mut big_jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1];
    big_jpeg.extend_from_slice(&4098u16.to_be_bytes());
    big_jpeg.resize(big_jpeg.len() + 4096, 0x22);
    big_jpeg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8]);
    big_jpeg.extend_from_slice(&900u16.to_be_bytes());
    big_jpeg.extend_from_slice(&1600u16.to_be_bytes());
    big_jpeg.extend_from_slice(&[1, 1, 0x11, 0]);
    big_jpeg.resize(2_300_000, 0x77);
    let jpeg_uri = format!(
        "data:image/jpeg;base64,{}",
        BASE64_STANDARD.encode(&big_jpeg)
    );

    let mut big_wav = Vec::from(&b"RIFF\x24\x00\x00\x00WAVEfmt "[..]);
    big_wav.resize(2_300_000, 0x33);
    let wav_b64 = BASE64_STANDARD.encode(&big_wav);

    let mut big_pdf = Vec::from(&b"%PDF-1.7\n"[..]);
    big_pdf.resize(2_300_000, b'A');
    let pdf_uri = format!(
        "data:application/pdf;base64,{}",
        BASE64_STANDARD.encode(&big_pdf)
    );

    let payload = json!({
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect oversized attachments and spoof attempt."},
                    {"type": "image_url", "image_url": {"url": png_uri}},
                    {"type": "image_url", "image_url": {"url": jpeg_uri}},
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                    {"type": "file", "file": {"filename": "spec.pdf", "file_data": pdf_uri}},
                    {"type": "image_url", "image_url": {"url": "\u{0000}SPOLIA_DU\u{0000}image/png\u{0000}99999999\u{0000}iVBORw0KGgo"}}
                ]
            },
            {
                "role": "user",
                "content": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
            }
        ]
    });
    let raw = serde_json::to_string(&payload).expect("serialize payload");

    let elided_engine = Engine::new().expect("default engine");
    let dom_engine = dom_forced_engine_no_fast_ingress().expect("dom-forced engine");
    let input = AnalysisInput {
        request_id: "elided-parity".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };

    let rep_elided = elided_engine.analyze_bytes(&input, Some(raw.as_bytes()));
    let rep_dom = dom_engine.analyze_bytes(&input, Some(raw.as_bytes()));
    assert_eq!(rep_elided, rep_dom);

    // Confirm all 4 oversized inline binary slots exist with exact sizes, preview omitted, and spoof blocked.
    let all_media: Vec<_> = rep_elided
        .items
        .iter()
        .flat_map(|item| item.media.iter())
        .collect();
    assert_eq!(all_media.len(), 5);
    assert_eq!(all_media[0].slot, Some(0));
    assert_eq!(all_media[0].size_bytes, Some(2_300_000));
    assert_eq!(all_media[0].url, None);
    assert_eq!(all_media[1].slot, Some(1));
    assert_eq!(all_media[1].size_bytes, Some(2_300_000));
    assert_eq!(all_media[1].url, None);
    assert_eq!(all_media[2].slot, Some(2));
    assert_eq!(all_media[2].size_bytes, Some(2_300_000));
    assert_eq!(all_media[3].slot, Some(3));
    assert_eq!(all_media[3].media_type, spolia::MediaType::Document);
    assert_eq!(all_media[3].size_bytes, Some(2_300_000));
    assert_eq!(all_media[3].url, None);
    // Spoofed token was rejected identically to full DOM (no slot, no size, no mime).
    assert_eq!(all_media[4].slot, None);
    assert_eq!(all_media[4].size_bytes, None);
    assert_eq!(all_media[4].mime_type, None);
}

#[test]
fn parallel_bpe_and_ascii_punct_fastpath_match_sequential_reference() {
    let tok = O200kTokenizer::global();
    let ascii_unit = concat!(
        "2026-12-19T12:00:00Z INFO spolia::pipeline::calibration ",
        "fn calibrate(a: u64, b: usize) -> usize { (a as usize) + b };\r\n// ",
        "status=ok\x0B\x0C   indented_field=\"quoted\" [0..=9]!\n"
    );
    let ascii_single = tok.count_tokens(ascii_unit);
    let ascii_big = ascii_unit.repeat(4000);
    assert!(ascii_big.len() > 512 * 1024);
    assert_eq!(tok.count_tokens(&ascii_big), ascii_single * 4000);

    let unicode_unit = concat!(
        "spolia::engine::analyze -> Result<Report>;\n",
        ".你好 ::— // 上下文校准与前缀缓存归因 🚀 latency_us=412\n"
    );
    let unicode_single = tok.count_tokens(unicode_unit);
    let unicode_big = unicode_unit.repeat(12_000);
    assert!(unicode_big.len() > 1024 * 1024);
    assert_eq!(tok.count_tokens(&unicode_big), unicode_single * 12_000);
}

#[test]
fn engine_bpe_max_threads_clamps_zero_and_matches_across_thread_caps() {
    let default_engine = Engine::new().expect("default engine");
    assert_eq!(default_engine.bpe_max_threads(), DEFAULT_BPE_MAX_THREADS);
    assert_eq!(
        O200kTokenizer::global().with_max_threads(0).max_threads(),
        1
    );
    assert_eq!(
        O200kTokenizer::from_embedded()
            .expect("embedded bpe")
            .with_max_threads(0)
            .max_threads(),
        1
    );

    let big_log =
        "2026-12-19 INFO spolia::engine fn run(x: usize) -> usize { x } // 上下文校准 🚀\n"
            .repeat(7_000);
    assert!(big_log.len() > 512 * 1024);
    let body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": big_log}]
    }))
    .expect("serialize payload");
    let input = AnalysisInput {
        request_id: "bpe-thread-caps".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };

    let baseline = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("1-thread engine")
        .analyze_bytes(&input, Some(body.as_bytes()));
    assert!(baseline.supported && baseline.summary.prompt_tokens > 100_000);

    for cap in [0usize, 1, 2, 4, 8, 16] {
        let eng = Engine::builder()
            .bpe_max_threads(cap)
            .build()
            .expect("engine with cap");
        assert_eq!(eng.bpe_max_threads(), cap.max(1));
        assert_eq!(eng.analyze_bytes(&input, Some(body.as_bytes())), baseline);
    }
}

#[test]
fn single_span_escaped_ring_pipeline_matches_1t_and_bounded_budgets_without_deadlock() {
    use spolia::{BoundedParallelExecutor, CountingMode};

    // Build a > 600 KiB single escaped JSON span mixing escaped CJK/surrogates and > 150 KiB
    // unescaped stretches so both escaped and zero-copy unescaped ring slots are exercised.
    let mut raw_text = String::with_capacity(800 * 1024);
    for i in 0..4_000 {
        raw_text.push_str("2026-12-19 INFO idx=");
        raw_text.push_str(&i.to_string());
        raw_text.push_str(" msg=\"上下文校准与转义🚀\"\tline\n");
    }
    // Insert a > 200 KiB unescaped ASCII/CJK block (no escapes inside JSON) to exercise
    // the zero-copy `raw_str` path inside `OrderedDecodeRing`.
    raw_text.push_str(&"UNESCAPED_CHUNK_ASCII_中文_1234567890 ".repeat(6_000));
    for i in 0..4_000 {
        raw_text.push_str("tail=");
        raw_text.push_str(&i.to_string());
        raw_text.push_str(" quote=\"ok\" slash=\\\\end\n");
    }
    assert!(raw_text.len() > 600 * 1024);

    let payload = serde_json::to_vec(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_ring", "type": "function", "function": {"name": "read_log", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_ring", "content": raw_text}
        ]
    }))
    .expect("serialize payload");

    let input = AnalysisInput {
        request_id: "ring-decode-parity".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };

    let baseline_full = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("1t engine")
        .analyze_bytes(&input, Some(&payload));
    assert!(baseline_full.supported);
    assert_eq!(baseline_full.items.len(), 2);
    let baseline_tool = baseline_full
        .items
        .iter()
        .find(|item| item.title == "read_log")
        .expect("tool result item");
    assert_eq!(baseline_tool.content, raw_text);

    for (threads, budget) in [(8usize, 1usize), (8, 2), (8, 4), (8, 8)] {
        let eng = Engine::builder()
            .bpe_max_threads(threads)
            .parallel_executor(BoundedParallelExecutor::shared(budget))
            .build()
            .expect("bounded engine");
        let full = eng.analyze_bytes(&input, Some(&payload));
        assert_eq!(
            full, baseline_full,
            "Full ring pipeline must match 1T baseline (threads={threads}, budget={budget})"
        );
        let summary = eng.analyze_summary_bytes(&input, Some(&payload));
        assert_eq!(summary.summary, baseline_full.summary);
        assert_eq!(summary.categories, baseline_full.categories);
    }

    // Malformed escape deep inside a > 500 KiB single span must abort the ring cleanly without hanging.
    let mut bad_payload = Vec::from(br#"{"model":"gpt-4o","messages":[{"role":"tool","content":""#);
    for _ in 0..16_000 {
        bad_payload.extend_from_slice(r#"line=\"ok\" 中文\n"#.as_bytes());
    }
    bad_payload.extend_from_slice(br#"\xINVALID"#);
    for _ in 0..8_000 {
        bad_payload.extend_from_slice(br#"tail=\"ok\"\n"#);
    }
    bad_payload.extend_from_slice(br#""}]}"#);

    let eng8 = Engine::builder()
        .bpe_max_threads(8)
        .build()
        .expect("8t engine");
    let degraded = eng8.analyze_bytes(&input, Some(&bad_payload));
    assert_eq!(degraded.meta.counting_mode, CountingMode::Truncated);
}

#[test]
fn sub2m_parallel_prevalidated_media_matches_1t_and_rejects_corrupted_b64() {
    use base64::Engine as _;

    // Construct > 96 KiB PNG Data-URI, > 96 KiB raw WAV Base64, > 96 KiB PDF Data-URI, and a
    // > 96 KiB Data-URI corrupted at the tail so parallel prevalidation and rejection are tested.
    let mut png = vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x08, 0x06, 0x00, 0x00, 0x00,
    ];
    png.resize(96 * 1024, 0x5A);
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let png_uri = format!("data:image/png;base64,{png_b64}");
    let wav_b64 = "A".repeat(96 * 1024);
    let pdf_uri = format!("data:application/pdf;base64,{}", "Q".repeat(96 * 1024));
    let corrupt_uri = format!("data:image/png;base64,{}!!!", "iVBORw0KGgo".repeat(9_000));

    let payload = serde_json::to_vec(&json!({
        "model": "gpt-4o",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "check sub-2MB parallel prevalidation"},
                {"type": "image_url", "image_url": {"url": png_uri}},
                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                {"type": "file", "file": {"filename": "doc.pdf", "file_data": pdf_uri}},
                {"type": "image_url", "image_url": {"url": corrupt_uri}}
            ]
        }]
    }))
    .expect("serialize payload");

    let input = AnalysisInput {
        request_id: "sub2m-prevalidated-parity".into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    };

    let rep_1t = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("1t")
        .analyze_bytes(&input, Some(&payload));
    let rep_4t = Engine::builder()
        .bpe_max_threads(4)
        .build()
        .expect("4t")
        .analyze_bytes(&input, Some(&payload));
    assert_eq!(rep_4t, rep_1t);
    assert!(rep_4t.supported);
    let media = &rep_4t.items[0].media;
    assert_eq!(media.len(), 4);
    assert_eq!(media[0].size_bytes, Some(96 * 1024));
    assert_eq!(media[0].url.as_deref(), Some(png_uri.as_str()));
    assert_eq!(media[0].slot, Some(0));
    assert_eq!(media[1].slot, Some(1));
    assert_eq!(media[2].slot, Some(2));
    assert_eq!(media[2].media_type, spolia::MediaType::Document);
    assert_eq!(media[2].size_bytes, Some(72 * 1024));
    assert_eq!(media[3].url, None);
    assert_eq!(media[3].slot, None);

    let sum_4t = Engine::builder()
        .bpe_max_threads(4)
        .build()
        .expect("4t summary")
        .analyze_summary_bytes(&input, Some(&payload));
    assert_eq!(sum_4t.summary, rep_4t.summary);
    assert_eq!(sum_4t.categories, rep_4t.categories);
}

#[test]
fn line_memo_and_fast_pretok_match_unmemoized_across_adversarial_boundaries() {
    let tok = O200kTokenizer::from_embedded().expect("o200k");
    let tricky_block = concat!(
        "2026-12-19T12:00:00Z INFO spolia::bpe fn count(x: u64) -> usize { x as usize } // 上下文校准\n",
        "---punctuation-run---\n// slash-after-nl must merge with prior punct run!\n",
        "---punctuation-run---\n2026-next-line-printable-ascii\n",
        "   indented-with-crlf   \r\nnext_word_after_crlf\n",
        "contraction_edge_word'\ns shouldn't can't they're we've I'll he'd\n",
        "unicode-ws-next-line-edge-case\n\u{00A0}nbsp_prefixed_line\n",
        "1 12 123 1234 99999 中文1234混合 🚀emoji\t\ttabs  spaces  \n",
        "supercalifragilisticexpialidocious_unbroken_token_over_64_bytes_0123456789abcdef\n",
    );
    // Repeat to trigger PieceMemoCache (>= 48 KiB), LineMemoSlot hits, and multi-chunk boundaries.
    let mut text = tricky_block.repeat(260);
    // Append unique non-repeating lines to exercise adaptive miss backoff too.
    for i in 0..800 {
        text.push_str(&format!(
            "unique-line-{i:04}: status=ok delta={i} // 唯一行回退验证 ---\n"
        ));
    }
    assert!(text.len() > 140_000);

    // Verify both single-chunk (<131k chars) and full multi-chunk texts directly against piece sums.
    let mut cut = 96_000.min(text.len());
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    let single_chunk = &text[..cut];
    let expected_single: u64 = tok
        .split_pieces(single_chunk)
        .into_iter()
        .map(|p| tok.count_tokens(p))
        .sum();
    assert_eq!(
        tok.count_tokens_with_max_threads(single_chunk, 1),
        expected_single
    );
    assert_eq!(
        tok.count_tokens_with_max_threads(single_chunk, 4),
        expected_single
    );

    let t1 = tok.count_tokens_with_max_threads(&text, 1);
    let t4 = tok.count_tokens_with_max_threads(&text, 4);
    assert_eq!(t1, t4);
    assert!(t1 > 30_000);
    // Spot-check repeated adversarial lines match unmemoized piece-by-piece sums exactly.
    let mut mini = String::with_capacity(60_000);
    for _ in 0..110 {
        mini.push_str(tricky_block);
    }
    let expected: u64 = tok
        .split_pieces(&mini)
        .into_iter()
        .map(|p| tok.count_tokens(p))
        .sum();
    assert_eq!(tok.count_tokens_with_max_threads(&mini, 1), expected);
    assert_eq!(tok.count_tokens_with_max_threads(&mini, 4), expected);
}
