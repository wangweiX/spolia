//! Property-based differential fuzzing comparing zero-DOM streaming inline media slot lookup
//! against DOM extraction under randomized key permutations and duplicate-key overwrites.

#![forbid(unsafe_code)]

mod common;

use common::{b64_tag, perm_obj, png_b64, streaming_and_dom_engines};
use proptest::prelude::*;

fn gen_part_json(kind: u8, tag: u8, perm: usize, dup_shadow: bool) -> String {
    let p = png_b64(tag);
    let a = b64_tag(&[b'A', tag, b'U', tag.wrapping_add(1)]);
    let p_obj = format!(r#"{{"url":"data:image/png;base64,{p}"}}"#);
    let webp_s = format!(r#""data:image/webp;base64,{a}""#);
    let p_s = format!(r#""{p}""#);
    let a_s = format!(r#""{a}""#);
    let ia = format!(r#"{{"format":"mp3","data":"{a}"}}"#);
    let vid_arr = format!(
        r#"["https://example.com/s.png","data:image/png;base64,{p}","data:video/mp4;base64,{a}"]"#
    );
    let webm_obj = format!(r#"{{"url":"data:video/webm;base64,{a}"}}"#);
    let gif_file = format!(r#"{{"file_data":"data:image/gif;base64,{a}"}}"#);
    let txt = format!(r#""plain-{tag}""#);
    let mut obj = match kind % 10 {
        0 => perm_obj(&[("type", r#""image_url""#), ("image_url", &p_obj)], perm),
        1 => perm_obj(
            &[("type", r#""input_image""#), ("image_url", &webp_s)],
            perm,
        ),
        2 => perm_obj(
            &[
                ("type", r#""image_url""#),
                ("image_url", "{}"),
                ("data", &p_s),
                ("media_type", r#""image/png""#),
            ],
            perm,
        ),
        3 => perm_obj(&[("type", r#""input_audio""#), ("input_audio", &ia)], perm),
        4 => perm_obj(
            &[
                ("type", r#""audio_url""#),
                ("audio_url", "{}"),
                ("data", &a_s),
                ("format", r#""ogg""#),
            ],
            perm,
        ),
        5 => perm_obj(&[("type", r#""video""#), ("video", &vid_arr)], perm),
        6 => perm_obj(
            &[("type", r#""input_video""#), ("video_url", &webm_obj)],
            perm,
        ),
        7 => perm_obj(&[("type", r#""file""#), ("file", &gif_file)], perm),
        8 => perm_obj(
            &[
                ("type", r#""input_file""#),
                ("data", &a_s),
                ("mediaType", r#""audio/flac""#),
            ],
            perm,
        ),
        _ => perm_obj(&[("type", r#""text""#), ("text", &txt)], perm),
    };
    if dup_shadow && obj.len() > 2 {
        let shadow = format!(
            r#""type":"image_url","image_url":"data:image/png;base64,{}","#,
            png_b64(250)
        );
        obj.insert_str(1, &shadow);
    }
    obj
}

fn gen_responses_item_json(kind: u8, tag: u8, perm: usize) -> String {
    let part = gen_part_json(kind.wrapping_add(1), tag, perm, tag.is_multiple_of(3));
    let part_arr = format!("[{part}]");
    let p_str = format!(r#""data:image/png;base64,{}""#, png_b64(tag));
    let a = b64_tag(&[b'R', tag, b'S', tag.wrapping_add(3)]);
    let a_str = format!(r#""{a}""#);
    let audio_obj = format!(r#"{{"format":"wav","data":"{a}"}}"#);
    let num_t = if tag.is_multiple_of(2) { "0" } else { "1" };
    let ci_out = if tag.is_multiple_of(2) {
        &part_arr
    } else {
        &part
    };
    match kind % 9 {
        0 => perm_obj(
            &[
                ("type", r#""message""#),
                ("role", r#""assistant""#),
                ("content", &part_arr),
                ("audio", &audio_obj),
            ],
            perm,
        ),
        1 => perm_obj(
            &[("type", r#""agent_message""#), ("content", &part_arr)],
            perm,
        ),
        2 => perm_obj(&[("type", r#""input_image""#), ("image_url", &p_str)], perm),
        3 => perm_obj(
            &[("type", r#"" input_image ""#), ("image_url", &p_str)],
            perm,
        ),
        4 => perm_obj(
            &[("type", r#""function_call_output""#), ("output", &part_arr)],
            perm,
        ),
        5 => perm_obj(&[("type", r#""mcp_call""#), ("output", &part)], perm),
        6 => perm_obj(
            &[("type", r#""code_interpreter_call""#), ("outputs", ci_out)],
            perm,
        ),
        7 => perm_obj(
            &[
                ("type", r#""image_generation_call""#),
                ("output_format", r#""webp""#),
                ("result", &a_str),
            ],
            perm,
        ),
        _ => perm_obj(
            &[
                ("type", num_t),
                ("role", r#""user""#),
                ("content", &part_arr),
            ],
            perm,
        ),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn proptest_chat_random_key_order_and_duplicate_overwrites_match_dom(
        msgs in prop::collection::vec(
            (0u8..5, prop::collection::vec((0u8..10, any::<u8>(), any::<usize>(), any::<bool>()), 0..=4), any::<usize>(), any::<bool>(), any::<bool>()),
            1..=4
        ),
        root_perm in any::<usize>(),
        dup_messages in any::<bool>(),
        add_encoding_format in any::<bool>(),
        ep_idx in 0usize..4,
    ) {
        let (streaming, dom) = streaming_and_dom_engines().expect("build engines");
        let endpoints = [None, Some("/v1/chat/completions"), Some("/v1/responses"), Some("/v1/embeddings")];
        let mut msg_jsons = Vec::with_capacity(msgs.len());
        let tools_json = r#"[{"type":"function","function":{"name":"f"}}]"#;
        let audio_json = format!(r#"{{"data":"{}","format":"wav"}}"#, b64_tag(b"a-wav"));
        for (role_idx, parts, perm, dup_role_content, single_part_obj) in msgs {
            let role = [r#""system""#, r#""developer""#, r#""user""#, r#""assistant""#, r#"" Assistant ""#][usize::from(role_idx)];
            let content_val = if single_part_obj && parts.len() == 1 {
                let (k, t, p, d) = parts[0];
                gen_part_json(k, t, p, d)
            } else if role_idx <= 1 && parts.is_empty() {
                r#""""#.to_string()
            } else {
                let rendered: Vec<String> = parts.into_iter().map(|(k, t, p, d)| gen_part_json(k, t, p, d)).collect();
                format!("[{}]", rendered.join(","))
            };
            let mut mfields: Vec<(&str, &str)> = vec![("role", role), ("content", &content_val)];
            if role_idx <= 1 { mfields.push(("tools", tools_json)); }
            if role_idx >= 3 { mfields.push(("audio", &audio_json)); }
            let mut msg_obj = perm_obj(&mfields, perm);
            if dup_role_content && msg_obj.len() > 2 {
                msg_obj.insert_str(1, &format!(r#""role":"assistant","content":[{{"type":"image_url","image_url":"data:image/png;base64,{}"}}],"#, png_b64(240)));
            }
            msg_jsons.push(msg_obj);
        }

        let msgs_arr = format!("[{}]", msg_jsons.join(","));
        let mut root_fields: Vec<(&str, &str)> = vec![("model", r#""gpt-4o""#), ("messages", &msgs_arr)];
        if add_encoding_format { root_fields.push(("encoding_format", r#""float""#)); }
        let mut raw = perm_obj(&root_fields, root_perm);
        if dup_messages {
            raw.insert_str(1, &format!(r#""messages":[{{"role":"user","content":[{{"type":"image_url","image_url":"data:image/png;base64,{}"}}]}}],"#, png_b64(241)));
        }
        let ep = endpoints[ep_idx];
        for slot in -1..=8 {
            prop_assert_eq!(
                streaming.extract_media_binary_bytes(Some(raw.as_bytes()), slot, ep),
                dom.extract_media_binary_bytes(Some(raw.as_bytes()), slot, ep),
                "chat mismatch slot={} ep={:?} raw={}", slot, ep, raw
            );
        }
    }

    #[test]
    fn proptest_responses_random_key_order_and_duplicate_instructions_match_dom(
        ins_kind in 0u8..5,
        ins_shadow_kind in 0u8..4,
        input_mode in 0u8..4,
        items in prop::collection::vec((0u8..9, any::<u8>(), any::<usize>()), 1..=4),
        dup_input in any::<bool>(),
        embed_model in any::<bool>(),
        add_encoding_format in any::<bool>(),
        root_perm in any::<usize>(),
        ep_idx in 0usize..4,
    ) {
        let (streaming, dom) = streaming_and_dom_engines().expect("build engines");
        let endpoints = [None, Some("/v1/responses"), Some("/v1/chat/completions"), Some("/v1/moderations")];
        let ins_arr = format!("[{}]", gen_part_json(0, 77, root_perm, false));
        let input_arr = format!("[{}]", items.into_iter().map(|(k, t, p)| gen_responses_item_json(k, t, p)).collect::<Vec<_>>().join(","));
        let mut root_fields: Vec<(&str, &str)> = vec![("model", if embed_model { r#""text-embedding-3-small""# } else { r#""gpt-5""# })];
        match ins_kind {
            1 => root_fields.push(("instructions", r#""system guide""#)),
            2 => root_fields.push(("instructions", "[]")),
            3 => root_fields.push(("instructions", &ins_arr)),
            4 => root_fields.push(("instructions", "null")),
            _ => {}
        }
        match input_mode {
            1 => root_fields.push(("input", r#""hello""#)),
            2 => root_fields.push(("input", "[]")),
            3 => root_fields.push(("input", &input_arr)),
            _ => {}
        }
        if add_encoding_format { root_fields.push(("encoding_format", r#""float""#)); }
        let mut raw = perm_obj(&root_fields, root_perm);
        if ins_shadow_kind > 0 {
            let shadow = match ins_shadow_kind {
                1 => format!(r#""instructions":[{{"type":"input_image","image_url":"data:image/png;base64,{}"}}],"#, png_b64(242)),
                2 => r#""instructions":"shadow-str","#.to_string(),
                _ => r#""instructions":null,"#.to_string(),
            };
            raw.insert_str(1, &shadow);
        }
        if dup_input {
            raw.insert_str(1, &format!(r#""input":[{{"type":"input_image","image_url":"data:image/png;base64,{}"}}],"#, png_b64(243)));
        }
        let ep = endpoints[ep_idx];
        for slot in -1..=8 {
            prop_assert_eq!(
                streaming.extract_media_binary_bytes(Some(raw.as_bytes()), slot, ep),
                dom.extract_media_binary_bytes(Some(raw.as_bytes()), slot, ep),
                "responses mismatch slot={} ep={:?} raw={}", slot, ep, raw
            );
        }
    }
}
