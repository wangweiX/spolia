//! Proptest invariants for pre-tokenization equivalence, token conservation, media slot bijection, and UTF-8 fuzzing.
//!
//! Validates linear `o200k` equivalence, sum conservation, media slot bijection, fence agreement, and UTF-8 panic freedom.

#![forbid(unsafe_code)]

mod common;

use std::sync::LazyLock;

use base64::Engine as _;
use common::{png_b64_dims, wav_b64_tag};
use fancy_regex::Regex as FancyRegex;
use proptest::prelude::*;
use serde_json::{Value, json};
use spolia::protocols::extensions::is_allowed_inline_mime;
use spolia::{
    AnalysisInput, CountingMode, Engine, Locale, MediaBinaryRequest, MediaBinaryStatus,
    O200kTokenizer, calibrate_tokens,
};

static SHARED_O200K: LazyLock<Option<O200kTokenizer>> =
    LazyLock::new(|| O200kTokenizer::from_embedded().ok());
static SHARED_FANCY_O200K: LazyLock<Option<FancyRegex>> =
    LazyLock::new(|| FancyRegex::new(O200K_PAT_STR).ok());

const O200K_PAT_STR: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

fn sample_png_b64(tag: u32) -> String {
    png_b64_dims(16 + (tag % 32), 16 + (tag % 16), (tag & 0xFF) as u8)
}

fn sample_wav_b64(tag: u32) -> String {
    wav_b64_tag(tag)
}

fn sample_mp4_b64(tag: u32) -> String {
    let mut raw = Vec::from(&b"\x00\x00\x00\x18ftypmp42"[..]);
    raw.extend_from_slice(&tag.to_be_bytes());
    base64::engine::general_purpose::STANDARD.encode(raw)
}

fn content_part_from_kind(kind: u8, idx: u32) -> Value {
    let png = sample_png_b64(idx);
    let wav = sample_wav_b64(idx);
    let mp4 = sample_mp4_b64(idx);
    match kind % 16 {
        0 => json!({"type": "text", "text": "check logs"}),
        1 => {
            json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png}")}})
        }
        2 => {
            json!({"type": "image_url", "image_url": {"url": format!("https://cdn.example.com/{idx}.png")}})
        }
        3 => {
            json!({"type": "image_url", "image_url": {"url": format!("data:image/svg+xml;base64,{png}")}})
        }
        4 => json!({"type": "image_url", "image_url": {"url": "javascript:alert(1)"}}),
        5 => json!({"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}),
        6 => json!({"type": "input_audio", "input_audio": {"data": wav, "format": "mp3"}}),
        7 => json!({"type": "input_audio", "input_audio": {"data": wav, "format": "html"}}),
        8 => {
            json!({"type": "audio_url", "audio_url": {"url": format!("data:audio/html;base64,{wav}")}})
        }
        9 => {
            json!({"type": "video_url", "video_url": {"url": format!("data:video/mp4;base64,{mp4}")}})
        }
        10 => {
            json!({"type": "video", "video": ["https://cdn.example.com/frame.png", format!("data:image/png;base64,{png}")]})
        }
        11 => {
            json!({"type": "file", "file": {"filename": "a.png", "file_data": format!("data:image/png;base64,{png}")}})
        }
        12 => {
            json!({"type": "file", "file": {"filename": "a.wav", "file_data": format!("data:audio/wav;base64,{wav}")}})
        }
        13 => {
            json!({"type": "file", "file": {"filename": "a.mp4", "file_data": format!("data:video/mp4;base64,{mp4}")}})
        }
        14 => {
            json!({"type": "file", "file": {"filename": "a.svg", "file_data": format!("data:image/svg+xml;base64,{png}")}})
        }
        _ => {
            json!({"type": "file", "file": {"filename": "doc.pdf", "file_data": format!("data:application/pdf;base64,{wav}")}})
        }
    }
}

fn chat_message_from_spec(variant: u8, parts_spec: &[(u8, u32)], extra_flag: bool) -> Value {
    let parts: Vec<Value> = parts_spec
        .iter()
        .map(|&(k, i)| content_part_from_kind(k, i))
        .collect();
    match variant % 8 {
        0 => json!({"role": "system", "content": "Be concise."}),
        1 => json!({
            "role": "system",
            "content": "",
            "tools": [{"type": "function", "function": {"name": "dyn_tool", "parameters": {}}}]
        }),
        2 => {
            json!({"role": "user", "content": if parts.is_empty() { vec![content_part_from_kind(0, 0)] } else { parts }})
        }
        3 => {
            let mut xml_parts =
                vec![json!({"type": "text", "text": "<tool_response>ok result</tool_response>"})];
            if extra_flag {
                xml_parts.push(content_part_from_kind(1, 0));
            }
            json!({"role": "user", "content": xml_parts})
        }
        4 => {
            let mut msg = json!({"role": "assistant", "content": parts});
            if extra_flag {
                msg["audio"] =
                    json!({"data": sample_wav_b64(1), "format": "wav", "transcript": "spoken"});
            }
            msg
        }
        5 => json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "bash", "arguments": "{\"command\":\"cat /a.py /b.py\"}"}
            }]
        }),
        6 => {
            json!({"role": "assistant", "content": "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"/a.py\"}}</tool_call>"})
        }
        _ => {
            json!({"role": "tool", "tool_call_id": "call-1", "name": "bash", "content": if parts.is_empty() { vec![content_part_from_kind(0, 0)] } else { parts }})
        }
    }
}

fn responses_item_from_spec(variant: u8, idx: u32, extra_flag: bool) -> Value {
    let png = sample_png_b64(idx);
    let wav = sample_wav_b64(idx);
    match variant % 10 {
        0 => {
            json!({"type": "message", "role": "system", "content": [{"type": "input_text", "text": "System instructions."}]})
        }
        1 => {
            json!({"type": "message", "role": "user", "content": [content_part_from_kind(1, idx), content_part_from_kind(5, idx)]})
        }
        2 => json!({"type": "input_image", "image_url": format!("data:image/png;base64,{png}")}),
        3 => {
            json!({"type": "input_audio", "data": wav, "format": if extra_flag { "wav" } else { "html" }})
        }
        4 => {
            json!({"type": "reasoning", "summary": if extra_flag { json!([{"type": "summary_text", "text": "plan"}]) } else { json!([]) }, "encrypted_content": "E".repeat(256)})
        }
        5 => {
            json!({"type": "function_call", "call_id": format!("fc_{idx}"), "name": "exec_command", "arguments": "{\"cmd\":\"cat /a.py\"}"})
        }
        6 => {
            json!({"type": "function_call_output", "call_id": format!("fc_{idx}"), "output": [content_part_from_kind(1, idx)]})
        }
        7 => {
            json!({"type": "code_interpreter_call", "id": format!("ci_{idx}"), "code": "print(1)", "outputs": [{"type": "logs", "logs": "1\n"}, {"type": "image_url", "image_url": format!("data:image/png;base64,{png}")}]})
        }
        8 => {
            json!({"type": "image_generation_call", "id": format!("ig_{idx}"), "output_format": "png", "result": png})
        }
        _ => {
            json!({"type": "mcp_call", "id": format!("mcp_{idx}"), "server_label": "demo", "name": "snapshot", "arguments": "{}", "output": [content_part_from_kind(11, idx)]})
        }
    }
}

#[test]
fn mixed_cjk_and_ascii_letter_permutations_match_fancy_regex() {
    let fancy = SHARED_FANCY_O200K
        .as_ref()
        .expect("o200k fancy regex compiles");
    let o200k = SHARED_O200K.as_ref().expect("embedded o200k_base loads");
    let samples = [
        "流式BPE",
        "BPE基准",
        "流式BPE基准",
        "// 单跨度含转义零分配流式BPE基准 status=ok latency_us=412\n",
        "流式BPEfoo",
        "流式fooBPE",
        "foo流式BPE",
        "BPEfoo基准",
        "Rust上下文",
        "上下文Rust",
        "HTTPServer上下文",
        "/单跨度BPE",
        "!BPE基准",
        "流式BPE's",
        "流式's",
        "BPE's基准",
        "流式BPEé",
        "流式éBPE",
        "don't",
        "DON'T",
        "we're",
        "WE'RE",
        "I've",
        "i'm",
        "you'll",
        "he'd",
        "foo'r",
        "foo'x",
        "foo'",
        "'s't",
        "!'s",
        "!\r\n",
        "{ n + 1 }",
        "\t1\t{\x0b!\x0c9",
        "a 1 23 456 7890",
        " ",
        "\t",
    ];
    for sample in samples {
        let expected: Vec<&str> = fancy
            .find_iter(sample)
            .map(|m| m.expect("fancy match").as_str())
            .collect();
        assert_eq!(
            o200k.split_pieces(sample),
            expected,
            "o200k pretokenizer diverged from fancy-regex on {sample:?}"
        );
    }

    // Exhaustively check all 128 x 128 pure-ASCII 2-byte pairs against fancy-regex.
    let mut pair_buf = [0u8; 2];
    for b0 in 0u8..128 {
        for b1 in 0u8..128 {
            pair_buf[0] = b0;
            pair_buf[1] = b1;
            let s = std::str::from_utf8(&pair_buf).expect("ascii");
            let expected: Vec<&str> = fancy
                .find_iter(s)
                .map(|m| m.expect("fancy match").as_str())
                .collect();
            assert_eq!(
                o200k.split_pieces(s),
                expected,
                "ASCII pair mismatch for ({b0:#04x}, {b1:#04x}) = {s:?}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn proptest_o200k_pure_ascii_zero_regex_fast_path_matches_fancy_regex(
        text in "[\x00-\x7f]{0,400}"
    ) {
        let fancy = SHARED_FANCY_O200K.as_ref().expect("o200k fancy regex compiles");
        let o200k = SHARED_O200K.as_ref().expect("embedded o200k_base loads");
        let expected: Vec<&str> = fancy
            .find_iter(&text)
            .map(|m| m.expect("fancy match").as_str())
            .collect();
        let actual = o200k.split_pieces(&text);
        prop_assert_eq!(actual, expected);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn proptest_o200k_linear_pretokenizer_matches_fancy_regex(
        text in "([a-zA-Z0-9 \t\r\n.,!?'\u{4e00}-\u{4e20}\u{1f600}-\u{1f605}]){0,96}"
    ) {
        let fancy = SHARED_FANCY_O200K.as_ref().expect("o200k fancy regex compiles");
        let o200k = SHARED_O200K.as_ref().expect("embedded o200k_base loads");
        let expected: Vec<&str> = fancy
            .find_iter(&text)
            .map(|m| m.expect("fancy match").as_str())
            .collect();
        let actual = o200k.split_pieces(&text);
        prop_assert_eq!(actual, expected);
    }

    #[test]
    fn proptest_calibrate_tokens_strictly_conserves_sum(
        weights in prop::collection::vec(0u64..100_000, 1..32),
        target in 0u64..5_000_000,
    ) {
        let out = calibrate_tokens(&weights, target);
        prop_assert_eq!(out.len(), weights.len());
        let sum: u64 = out.iter().copied().sum();
        prop_assert_eq!(sum, target);
    }

    #[test]
    fn proptest_chat_media_slots_bijection_and_token_conservation(
        specs in prop::collection::vec(
            (any::<u8>(), prop::collection::vec((any::<u8>(), 0u32..4), 0..3), any::<bool>()),
            0..6
        ),
        upstream_prompt in 0u64..50_000,
        cache_bp in 0u64..=10_000,
        image_tokens in 0u64..2048,
    ) {
        let engine = Engine::with_locale(Locale::En).expect("engine builds");
        let messages: Vec<Value> = specs
            .iter()
            .map(|(v, p, f)| chat_message_from_spec(*v, p, *f))
            .collect();
        let raw_body = serde_json::to_string(&json!({"model": "qwen3-vl-plus", "messages": messages}))
            .expect("serialize");
        let cache_read = (upstream_prompt * cache_bp) / 10_000;
        let report = engine.analyze(&AnalysisInput {
            request_id: "prop-chat".to_string(),
            model_name: "qwen3-vl-plus".to_string(),
            capability: Some("chat".to_string()),
            prompt_tokens: Some(upstream_prompt as i64),
            cache_read_tokens: Some(cache_read as i64),
            usage: Some(json!({
                "prompt_tokens": upstream_prompt,
                "prompt_tokens_details": {"cached_tokens": cache_read, "image_tokens": image_tokens}
            })),
            request_body: Some(raw_body.clone()),
            ..AnalysisInput::default()
        });
        prop_assert!(report.supported);
        let item_sum: u64 = report.items.iter().map(|i| i.tokens).sum();
        let cat_sum: u64 = report.categories.iter().map(|c| c.tokens).sum();
        prop_assert_eq!(item_sum, report.summary.prompt_tokens);
        prop_assert_eq!(cat_sum, report.summary.prompt_tokens);
        if upstream_prompt > 0 {
            prop_assert_eq!(report.meta.counting_mode, CountingMode::Calibrated);
            prop_assert_eq!(report.summary.prompt_tokens, upstream_prompt);
        } else {
            prop_assert_eq!(report.meta.counting_mode, CountingMode::Estimated);
        }

        let slotted: Vec<_> = report
            .items
            .iter()
            .flat_map(|i| i.media.iter())
            .filter(|m| m.slot.is_some())
            .collect();
        let mut slots: Vec<usize> = slotted.iter().filter_map(|m| m.slot).collect();
        slots.sort_unstable();
        let expected_slots: Vec<usize> = (0..slots.len()).collect();
        prop_assert_eq!(&slots, &expected_slots);

        for media in &slotted {
            let slot = media.slot.expect("filtered");
            prop_assert!(media.mime_type.as_deref().is_some_and(is_allowed_inline_mime));
            let extracted = engine.extract_media_binary(MediaBinaryRequest {
                request_body: Some(&raw_body),
                slot: slot as i64,
                request_endpoint: Some("/v1/chat/completions"),
            });
            prop_assert_eq!(extracted.status, MediaBinaryStatus::Ok);
            let bin = extracted.media.expect("ok media");
            prop_assert_eq!(bin.slot, slot);
            prop_assert_eq!(bin.media_type, media.media_type);
            prop_assert_eq!(Some(bin.mime_type), media.mime_type.clone());
            prop_assert_eq!(Some(bin.data.len()), media.size_bytes);
        }
        let oob = engine.extract_media_binary(MediaBinaryRequest {
            request_body: Some(&raw_body),
            slot: slots.len() as i64,
            request_endpoint: Some("/v1/chat/completions"),
        });
        prop_assert_eq!(oob.status, MediaBinaryStatus::NotFound);
    }

    #[test]
    fn proptest_responses_media_slots_bijection_and_token_conservation(
        specs in prop::collection::vec((any::<u8>(), 0u32..4, any::<bool>()), 0..6),
        include_prev in any::<bool>(),
        upstream_prompt in 0u64..50_000,
    ) {
        let engine = Engine::with_locale(Locale::En).expect("engine builds");
        let items: Vec<Value> = specs
            .iter()
            .map(|&(v, i, f)| responses_item_from_spec(v, i, f))
            .collect();
        let mut payload = json!({"model": "gpt-5", "input": items});
        if include_prev {
            payload["previous_response_id"] = json!("resp_prev_prop");
        }
        let raw_body = serde_json::to_string(&payload).expect("serialize");
        let report = engine.analyze(&AnalysisInput {
            request_id: "prop-resp".to_string(),
            model_name: "gpt-5".to_string(),
            capability: Some("responses".to_string()),
            request_endpoint: Some("/v1/responses".to_string()),
            prompt_tokens: Some(upstream_prompt as i64),
            request_body: Some(raw_body.clone()),
            ..AnalysisInput::default()
        });
        prop_assert!(report.supported);
        let item_sum: u64 = report.items.iter().map(|i| i.tokens).sum();
        let cat_sum: u64 = report.categories.iter().map(|c| c.tokens).sum();
        prop_assert_eq!(item_sum, report.summary.prompt_tokens);
        prop_assert_eq!(cat_sum, report.summary.prompt_tokens);

        let slotted: Vec<_> = report
            .items
            .iter()
            .flat_map(|i| i.media.iter())
            .filter(|m| m.slot.is_some())
            .collect();
        let mut slots: Vec<usize> = slotted.iter().filter_map(|m| m.slot).collect();
        slots.sort_unstable();
        let expected_slots: Vec<usize> = (0..slots.len()).collect();
        prop_assert_eq!(&slots, &expected_slots);

        for media in &slotted {
            let slot = media.slot.expect("filtered");
            let extracted = engine.extract_media_binary(MediaBinaryRequest {
                request_body: Some(&raw_body),
                slot: slot as i64,
                request_endpoint: Some("/v1/responses"),
            });
            prop_assert_eq!(extracted.status, MediaBinaryStatus::Ok);
            let bin = extracted.media.expect("ok media");
            prop_assert_eq!(bin.slot, slot);
            prop_assert_eq!(Some(bin.data.len()), media.size_bytes);
        }
    }

    #[test]
    fn proptest_arbitrary_utf8_never_panics_engine(raw in "\\PC{0,256}") {
        let engine = Engine::with_locale(Locale::En).expect("engine builds");
        let _ = engine.analyze(&AnalysisInput {
            request_id: "fuzz".to_string(),
            model_name: "gpt-4o".to_string(),
            request_body: Some(raw.clone()),
            ..AnalysisInput::default()
        });
        let _ = engine.extract_media_binary(MediaBinaryRequest {
            request_body: Some(&raw),
            slot: 0,
            request_endpoint: None,
        });
    }
}
