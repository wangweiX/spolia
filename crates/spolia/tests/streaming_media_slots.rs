//! Deterministic differential DOM-vs-streaming equivalence, adversarial JSON edge cases, and raw-byte tests
//! for the zero-DOM streaming inline media slot locator.

#![forbid(unsafe_code)]

mod common;

use common::{b64_tag, png_b64, streaming_and_dom_engines};
use serde_json::json;
use spolia::{Engine, MediaBinaryRequest, MediaBinaryStatus, MediaType};

fn assert_parity_range(
    streaming: &Engine,
    dom: &Engine,
    body: &str,
    endpoint: Option<&str>,
    max_slot: i64,
) -> usize {
    let mut ok_count = 0usize;
    for slot in -1..=max_slot {
        let req = MediaBinaryRequest {
            request_body: Some(body),
            slot,
            request_endpoint: endpoint,
        };
        let s_out = streaming.extract_media_binary(req);
        let d_out = dom.extract_media_binary(req);
        assert_eq!(
            s_out, d_out,
            "streaming/DOM mismatch at slot={slot} endpoint={endpoint:?}"
        );
        if s_out.status == MediaBinaryStatus::Ok {
            ok_count += 1;
        }
    }
    ok_count
}

#[test]
fn differential_chat_all_media_modalities_and_edge_shapes() {
    let (streaming, dom) = streaming_and_dom_engines().expect("build engines");

    let payload = json!({
        "model": "gpt-4o",
        "messages": [
            {
                "role": "system",
                "tools": [{"type": "function", "function": {"name": "noop"}}],
                "content": ""
            },
            {
                "role": "user",
                "audio": {"data": b64_tag(b"ignored-user-audio"), "format": "wav"},
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/remote.png"}},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", png_b64(1))}},
                    {"type": "image_url", "image_url": {}, "data": png_b64(99), "media_type": "image/png"},
                    {"type": "image_url", "image_url": format!("data:image/webp;base64,{}", b64_tag(b"webp-2"))},
                    {"type": "input_image", "image": format!("data:image/gif;base64,{}", b64_tag(b"gif-3"))},
                    {"type": "image", "url": format!("data:image/jpeg;base64,{}", b64_tag(b"jpg-4"))},
                    {"type": "computer_screenshot", "data": b64_tag(b"bmp-5"), "mediaType": "image/bmp"},
                    {"type": "input_audio", "input_audio": {"data": b64_tag(b"mp3-6"), "format": "mp3"}},
                    {"type": "audio_url", "audio_url": {}, "data": b64_tag(b"ogg-7"), "format": "ogg"},
                    {"type": "audio", "audio": format!("data:audio/wav;base64,{}", b64_tag(b"wav-8"))},
                    {
                        "type": "video_url",
                        "video": [
                            "https://example.com/frame-skip.png",
                            format!("data:image/png;base64,{}", png_b64(9)),
                            format!("data:video/mp4;base64,{}", b64_tag(b"mp4-10"))
                        ]
                    },
                    {"type": "video", "video": [], "video_url": format!("data:video/mp4;base64,{}", b64_tag(b"skipped-empty-frames"))},
                    {"type": "input_video", "video_url": {"url": format!("data:video/webm;base64,{}", b64_tag(b"webm-11"))}},
                    {"type": "file", "file": {"file_data": format!("data:image/gif;base64,{}", b64_tag(b"file-gif-12"))}},
                    {"type": "input_file", "data": b64_tag(b"file-flac-13"), "media_type": "audio/flac"},
                    {"type": "file", "file": {"file_data": format!("data:application/pdf;base64,{}", b64_tag(b"pdf-skip"))}}
                ]
            },
            {
                "role": "assistant",
                "content": {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", png_b64(14))}},
                "audio": {"data": b64_tag(b"asst-audio-15"), "format": "wav"}
            },
            "non-object-message-ignored",
            null
        ]
    });

    let body = serde_json::to_string(&payload).expect("serialize chat payload");
    let count = assert_parity_range(&streaming, &dom, &body, Some("/v1/chat/completions"), 18);
    assert_eq!(count, 16);
}

#[test]
fn differential_responses_all_item_variants_and_type_classification() {
    let (streaming, dom) = streaming_and_dom_engines().expect("build engines");

    let payload = json!({
        "model": "gpt-5",
        "instructions": [
            {"type": "input_text", "text": "system guide"},
            {"type": "input_image", "image_url": format!("data:image/png;base64,{}", png_b64(1))}
        ],
        "input": [
            {
                "role": "system",
                "tools": [{"type": "function", "name": "noop"}],
                "content": null
            },
            {
                "role": "user",
                "content": [{"type": "input_image", "image_url": format!("data:image/png;base64,{}", png_b64(2))}]
            },
            {
                "type": "agent_message",
                "content": [{"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", png_b64(3))}}]
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "input_image", "image_url": format!("data:image/png;base64,{}", png_b64(4))}],
                "audio": {"data": b64_tag(b"resp-asst-5"), "format": "mp3"}
            },
            {
                "type": "input_image",
                "image_url": format!("data:image/png;base64,{}", png_b64(6))
            },
            {
                "type": " input_image ",
                "image_url": format!("data:image/png;base64,{}", png_b64(99))
            },
            {
                "type": "function_call_output",
                "call_id": "fc_1",
                "output": [
                    {"type": "input_image", "image_url": format!("data:image/png;base64,{}", png_b64(7))},
                    {"type": "input_audio", "input_audio": {"data": b64_tag(b"tool-audio-8"), "format": "wav"}}
                ]
            },
            {
                "type": "mcp_call",
                "output": {"type": "image_url", "image_url": format!("data:image/png;base64,{}", png_b64(9))}
            },
            {
                "type": "code_interpreter_call",
                "outputs": [{"type": "image_url", "image_url": format!("data:image/png;base64,{}", png_b64(10))}]
            },
            {
                "type": "code_interpreter_call",
                "outputs": {"type": "image_url", "image_url": format!("data:image/png;base64,{}", png_b64(88))}
            },
            {
                "type": "image_generation_call",
                "result": png_b64(11)
            },
            {
                "type": "image_generation_call",
                "output_format": "webp",
                "result": b64_tag(b"gen-webp-12")
            },
            {
                "type": 0,
                "role": "user",
                "content": [{"type": "input_image", "image_url": format!("data:image/png;base64,{}", png_b64(13))}]
            },
            {
                "type": 1,
                "role": "user",
                "content": [{"type": "input_image", "image_url": format!("data:image/png;base64,{}", png_b64(77))}]
            }
        ]
    });

    let body = serde_json::to_string(&payload).expect("serialize responses payload");
    let count = assert_parity_range(&streaming, &dom, &body, Some("/v1/responses"), 16);
    assert_eq!(count, 13);
}

#[test]
fn adversarial_key_ordering_matches_dom() {
    let (streaming, dom) = streaming_and_dom_engines().expect("build engines");

    // `input` placed BEFORE `instructions`, plus `result` before `output_format` and `type`,
    // plus `output` before `type`, plus `audio` before `role` and `content`.
    let raw_responses = format!(
        r#"{{
            "input": [
                {{"audio":{{"format":"wav","data":"{a1}"}},"content":[{{"image_url":"data:image/png;base64,{p1}","type":"input_image"}}],"role":"assistant","type":"message"}},
                {{"output":[{{"data":"{a2}","format":"mp3","type":"input_audio"}}],"type":"function_call_output"}},
                {{"result":"{g1}","output_format":"webp","type":"image_generation_call"}}
            ],
            "instructions": [
                {{"image_url":"data:image/png;base64,{p0}","type":"input_image"}}
            ],
            "model": "gpt-5"
        }}"#,
        a1 = b64_tag(b"asst-audio"),
        p1 = png_b64(2),
        a2 = b64_tag(b"tool-mp3"),
        g1 = b64_tag(b"gen-webp"),
        p0 = png_b64(1),
    );
    let count = assert_parity_range(&streaming, &dom, &raw_responses, Some("/v1/responses"), 6);
    assert_eq!(count, 5);
    let slot0 = streaming.extract_media_binary(MediaBinaryRequest {
        request_body: Some(&raw_responses),
        slot: 0,
        request_endpoint: Some("/v1/responses"),
    });
    assert_eq!(
        slot0.media.as_ref().map(|m| m.data.last().copied()),
        Some(Some(1))
    );
}

#[test]
fn duplicate_keys_last_write_wins_parity() {
    let (streaming, dom) = streaming_and_dom_engines().expect("build engines");

    // Duplicate messages (second wins), duplicate content, duplicate role (assistant -> user),
    // duplicate type (image_url -> text).
    let chat_dup = format!(
        r#"{{
            "model": "gpt-4o",
            "messages": [{{"role":"user","content":[{{"type":"image_url","image_url":"data:image/png;base64,{old}"}}]}}],
            "messages": [
                {{
                    "role": "assistant",
                    "role": "user",
                    "audio": {{"data": "{aud}", "format": "wav"}},
                    "content": [{{"type": "image_url", "image_url": "data:image/png;base64,{old}"}}],
                    "content": [
                        {{"type": "image_url", "type": "text", "image_url": "data:image/png;base64,{old}"}},
                        {{"type": "image_url", "image_url": "data:image/png;base64,{new}"}}
                    ]
                }}
            ]
        }}"#,
        old = png_b64(1),
        new = png_b64(2),
        aud = b64_tag(b"should-not-emit"),
    );
    assert_eq!(assert_parity_range(&streaming, &dom, &chat_dup, None, 3), 1);

    // Duplicate messages overwritten by non-array -> falls through to Responses (Unsupported here).
    let msg_overwritten = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":"data:image/png;base64,{}"}}]}}],"messages":"not-an-array"}}"#,
        png_b64(1)
    );
    assert_parity_range(&streaming, &dom, &msg_overwritten, None, 1);

    // Duplicate model: non-dialog embedding model overwritten by gpt-5 -> Supported;
    // gpt-5 overwritten by text-embedding-3-small -> Unsupported.
    let resp_model_ok = format!(
        r#"{{"model":"text-embedding-3-small","model":"gpt-5","input":[{{"type":"input_image","image_url":"data:image/png;base64,{}"}}]}}"#,
        png_b64(3)
    );
    assert_eq!(
        assert_parity_range(&streaming, &dom, &resp_model_ok, None, 2),
        1
    );

    let resp_model_reject = format!(
        r#"{{"model":"gpt-5","model":"text-embedding-3-small","input":[{{"type":"input_image","image_url":"data:image/png;base64,{}"}}]}}"#,
        png_b64(3)
    );
    assert_eq!(
        assert_parity_range(&streaming, &dom, &resp_model_reject, None, 1),
        0
    );

    // Duplicate conversation.id overwritten by null -> Unsupported (no input/instructions/prev_id).
    let conv_null = r#"{"conversation":{"id":"conv_1","id":null}}"#;
    assert_parity_range(&streaming, &dom, conv_null, None, 0);
}

#[test]
fn escaped_keys_and_escaped_data_uris_match_dom() {
    let (streaming, dom) = streaming_and_dom_engines().expect("build engines");

    let raw = format!(
        r#"{{"\u006dodel":"gpt-4o","\u006dessages":[{{"role":"user","\u0063ontent":[{{"type":"image_url","\u0069mage_url":{{"url":"  data:image\/png;base64,{}  "}}}}]}}]}}"#,
        png_b64(42)
    );
    let count = assert_parity_range(&streaming, &dom, &raw, None, 2);
    assert_eq!(count, 1);

    let out = streaming.extract_media_binary(MediaBinaryRequest {
        request_body: Some(&raw),
        slot: 0,
        request_endpoint: None,
    });
    assert_eq!(out.status, MediaBinaryStatus::Ok);
    let media = out.media.expect("decoded media");
    assert_eq!(media.media_type, MediaType::Image);
    assert_eq!(media.mime_type, "image/png");
    assert_eq!(media.data.last().copied(), Some(42));
}

#[test]
fn post_slot0_syntax_depth_trailing_non_dialog_and_non_object_guards() {
    let (streaming, dom) = streaming_and_dom_engines().expect("build engines");
    let status0 = |body: &str, ep| {
        streaming
            .extract_media_binary_bytes(Some(body.as_bytes()), 0, ep)
            .status
    };
    let img = png_b64(7);

    // 1. Valid slot 0 followed by truncated tail -> Truncated.
    let truncated_tail = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":"data:image/png;base64,{img}"}}]}}],"extra":[1,2"#
    );
    assert_parity_range(&streaming, &dom, &truncated_tail, None, 0);
    assert_eq!(status0(&truncated_tail, None), MediaBinaryStatus::Truncated);

    // 2. Valid slot 0 followed by trailing garbage after root `}` -> Truncated.
    let trailing_garbage = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":"data:image/png;base64,{img}"}}]}}]}} trailing"#
    );
    assert_parity_range(&streaming, &dom, &trailing_garbage, None, 0);
    assert_eq!(
        status0(&trailing_garbage, None),
        MediaBinaryStatus::Truncated
    );

    // 3. Valid slot 0 followed by 5000-deep nested array in `tools` -> Truncated (recursion guard).
    let deep_tail = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":"data:image/png;base64,{img}"}}]}}],"tools":{}{}}}"#,
        "[".repeat(5000),
        "]".repeat(5000)
    );
    assert_parity_range(&streaming, &dom, &deep_tail, None, 0);
    assert_eq!(status0(&deep_tail, None), MediaBinaryStatus::Truncated);

    // 4. Valid Responses slot 0 followed by non-dialog `encoding_format` -> Unsupported.
    let resp_non_dialog = format!(
        r#"{{"model":"gpt-5","input":[{{"type":"input_image","image_url":"data:image/png;base64,{img}"}}],"encoding_format":"float"}}"#
    );
    assert_parity_range(&streaming, &dom, &resp_non_dialog, None, 0);
    assert_eq!(
        status0(&resp_non_dialog, None),
        MediaBinaryStatus::Unsupported
    );

    // 5. Chat Completions priority (100) still matches when `messages` is array + `encoding_format`.
    let chat_with_enc = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":"data:image/png;base64,{img}"}}]}}],"encoding_format":"float"}}"#
    );
    assert_eq!(
        assert_parity_range(&streaming, &dom, &chat_with_enc, None, 0),
        1
    );

    // 6. Valid non-object roots -> Unsupported.
    for root in ["[1, 2, 3]", "\"hello\"", "42", "true", "null"] {
        assert_parity_range(&streaming, &dom, root, None, 0);
        assert_eq!(status0(root, None), MediaBinaryStatus::Unsupported);
    }

    // 7. Malformed JSON sent to non-dialog `/v1/embeddings` -> Truncated (syntax checked first).
    assert_parity_range(&streaming, &dom, "{bad json", Some("/v1/embeddings"), 0);
    assert_eq!(
        status0("{bad json", Some("/v1/embeddings")),
        MediaBinaryStatus::Truncated
    );
}

#[test]
fn extract_media_binary_bytes_handles_utf8_bounds_and_missing_inputs() {
    let engine = Engine::new().expect("engine");
    let body = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":"data:image/png;base64,{}"}}]}}]}}"#,
        png_b64(9)
    );

    let ok = engine.extract_media_binary_bytes(Some(body.as_bytes()), 0, None);
    assert_eq!(ok.status, MediaBinaryStatus::Ok);
    assert_eq!(
        ok.media.as_ref().map(|m| m.data.last().copied()),
        Some(Some(9))
    );

    let invalid_utf8 = engine.extract_media_binary_bytes(Some(&[0xff, 0xfe, 0x00]), 0, None);
    assert_eq!(invalid_utf8.status, MediaBinaryStatus::Truncated);

    let missing = engine.extract_media_binary_bytes(None, 0, None);
    assert_eq!(missing.status, MediaBinaryStatus::PayloadMissing);

    let blank = engine.extract_media_binary_bytes(Some(b"   \t\n  "), 0, None);
    assert_eq!(blank.status, MediaBinaryStatus::PayloadMissing);

    let neg = engine.extract_media_binary_bytes(Some(body.as_bytes()), -1, None);
    assert_eq!(neg.status, MediaBinaryStatus::NotFound);

    let small_cap = Engine::builder()
        .max_body_bytes(32)
        .build()
        .expect("engine");
    let oversized = small_cap.extract_media_binary_bytes(Some(body.as_bytes()), 0, None);
    assert_eq!(oversized.status, MediaBinaryStatus::Oversized);

    let oversized_ws = small_cap.extract_media_binary_bytes(Some(&[b' '; 64]), 0, None);
    assert_eq!(oversized_ws.status, MediaBinaryStatus::PayloadMissing);
}

#[test]
fn responses_duplicate_instructions_and_exclusive_overwrites_match_dom() {
    let (streaming, dom) = streaming_and_dom_engines().expect("build engines");
    let p1 = png_b64(11);
    let p2 = png_b64(22);
    let p3 = png_b64(33);
    let p4 = png_b64(44);
    let a1 = b64_tag(b"ins-audio-1");
    let endpoints = [
        None,
        Some("/v1/responses"),
        Some("/v1/responses/compact"),
        Some("/v1/chat/completions"),
    ];

    let dup_ins_arr = format!(
        r#"{{"model":"gpt-5","instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p1}"}},{{"type":"input_audio","input_audio":{{"data":"{a1}","format":"wav"}}}}],"instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p3}"}}],"input":[{{"type":"input_image","image_url":"data:image/png;base64,{p4}"}}]}}"#
    );
    let interleaved = format!(
        r#"{{"input":[{{"type":"input_image","image_url":"data:image/png;base64,{p4}"}}],"instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p1}"}}],"model":"gpt-5","instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p2}"}}]}}"#
    );
    let arr_to_str = format!(
        r#"{{"model":"gpt-5","instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p1}"}}],"instructions":"plain guide","input":[{{"type":"input_image","image_url":"data:image/png;base64,{p4}"}}]}}"#
    );
    let str_to_arr = format!(
        r#"{{"model":"gpt-5","instructions":"plain guide","instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p2}"}}],"input":[{{"type":"input_image","image_url":"data:image/png;base64,{p4}"}}]}}"#
    );
    let dup_prev_and_conv = format!(
        r#"{{"previous_response_id":"resp_1","previous_response_id":null,"conversation":"conv_1","conversation":{{"id":""}},"instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p1}"}}],"instructions":null}}"#
    );
    let dup_prev_ok = r#"{"previous_response_id":null,"previous_response_id":"resp_2","conversation":null,"conversation":{"id":"conv_2"}}"#.to_string();
    let dup_input_chain = format!(
        r#"{{"model":"gpt-5","input":[{{"type":"input_image","image_url":"data:image/png;base64,{p1}"}}],"input":"plain","input":[{{"type":"input_image","image_url":"data:image/png;base64,{p3}"}}]}}"#
    );
    let dup_input_bad = format!(
        r#"{{"model":"gpt-5","input":[{{"type":"input_image","image_url":"data:image/png;base64,{p1}"}}],"input":123}}"#
    );

    let mut cases = vec![
        dup_ins_arr.clone(),
        interleaved.clone(),
        arr_to_str,
        str_to_arr,
        dup_prev_and_conv,
        dup_prev_ok,
        dup_input_chain,
        dup_input_bad,
    ];
    for replacement in ["[]", r#""""#, "null", "42"] {
        cases.push(format!(
            r#"{{"instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p1}"}}],"instructions":{replacement},"input":"hi"}}"#
        ));
        cases.push(format!(
            r#"{{"instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{p1}"}}],"instructions":{replacement}}}"#
        ));
    }

    for body in &cases {
        for &ep in &endpoints {
            assert_parity_range(&streaming, &dom, body, ep, 4);
        }
    }

    // Confirm interleaved winning `instructions` takes slot 0 ahead of earlier `input` at slot 1.
    let s0 = streaming.extract_media_binary_bytes(Some(interleaved.as_bytes()), 0, None);
    let s1 = streaming.extract_media_binary_bytes(Some(interleaved.as_bytes()), 1, None);
    let s2 = streaming.extract_media_binary_bytes(Some(interleaved.as_bytes()), 2, None);
    assert_eq!(
        s0.media.as_ref().and_then(|m| m.data.last().copied()),
        Some(22)
    );
    assert_eq!(
        s1.media.as_ref().and_then(|m| m.data.last().copied()),
        Some(44)
    );
    assert_eq!(s2.status, MediaBinaryStatus::NotFound);
    assert_eq!(
        assert_parity_range(&streaming, &dom, &dup_ins_arr, Some("/v1/responses"), 3),
        2
    );
}
