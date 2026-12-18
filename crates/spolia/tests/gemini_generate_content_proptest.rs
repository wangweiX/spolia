//! Property-based differential fuzzing for `GeminiGenerateContentProtocol` streaming slots and conservation.
//!
//! Verifies 100% parity between zero-DOM streaming slot lookup and DOM fallback under randomized
//! key permutations, camelCase/snake_case mixes, and duplicate-key overwrites, plus conservation invariants.

#![forbid(unsafe_code)]

mod common;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use common::{dom_forced_engine_no_fast_ingress, perm_obj, png_b64_dims};
use proptest::prelude::*;
use spolia::{AnalysisInput, Engine};

fn gen_gemini_part(kind: u8, tag: u8, perm: usize, snake: bool, dup_shadow: bool) -> String {
    let p = png_b64_dims(32, 32, tag);
    let p2 = png_b64_dims(32, 32, tag.wrapping_add(100));
    let inline_key = if snake { "inline_data" } else { "inlineData" };
    let mime_key = if snake { "mime_type" } else { "mimeType" };
    let fr_key = if snake {
        "function_response"
    } else {
        "functionResponse"
    };
    let fc_key = if snake {
        "function_call"
    } else {
        "functionCall"
    };
    let inline_img = perm_obj(
        &[(mime_key, r#""image/png""#), ("data", &format!(r#""{p}""#))],
        perm,
    );
    let inline_pdf = perm_obj(
        &[
            (mime_key, r#""application/pdf""#),
            ("data", &format!(r#""{}""#, BASE64_STANDARD.encode(b"%PDF"))),
        ],
        perm,
    );
    let mut obj = match kind % 6 {
        0 => perm_obj(&[(inline_key, &inline_img)], perm),
        1 => perm_obj(&[(inline_key, &inline_pdf)], perm),
        2 => {
            let fr_obj = perm_obj(
                &[
                    ("name", r#""shot""#),
                    ("response", r#"{"output":"ok"}"#),
                    ("parts", &format!(r#"[{{"{inline_key}":{inline_img}}}]"#)),
                ],
                perm,
            );
            perm_obj(&[(fr_key, &fr_obj)], perm)
        }
        3 => {
            let fc_obj = perm_obj(&[("name", r#""shot""#), ("args", r#"{"x":1}"#)], perm);
            perm_obj(&[(fc_key, &fc_obj)], perm)
        }
        4 => perm_obj(
            &[(
                "fileData",
                r#"{"mimeType":"image/png","fileUri":"gs://b/a.png"}"#,
            )],
            perm,
        ),
        _ => perm_obj(&[("text", &format!(r#""hello-{tag}""#))], perm),
    };
    if dup_shadow && obj.len() > 2 {
        obj.insert_str(
            1,
            &format!(r#""{inline_key}":{{"{mime_key}":"image/png","data":"{p2}"}},"#),
        );
    }
    obj
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn proptest_gemini_streaming_vs_dom_and_conservation_invariants(
        sys_mode in 0u8..5,
        sys_shadow in 0u8..3,
        add_gen_cfg in any::<bool>(),
        add_tools in any::<bool>(),
        add_cached in any::<bool>(),
        turns in prop::collection::vec(
            (
                any::<bool>(),
                prop::collection::vec((0u8..6, any::<u8>(), any::<usize>(), any::<bool>(), any::<bool>()), 1..=3),
                any::<usize>()
            ),
            1..=3
        ),
        root_perm in any::<usize>(),
        wrap_mode in 0u8..3,
        ep_idx in 0usize..4,
        cal_prompt in 200i64..4000i64,
        cal_cached in 0i64..2500i64,
    ) {
        let streaming = Engine::new().expect("streaming engine");
        let dom = dom_forced_engine_no_fast_ingress().expect("dom engine");
        let endpoints = [
            None,
            Some("/v1beta/models/gemini-2.5-pro:generateContent"),
            Some("/v1/chat/completions"),
            Some("/v1beta/models/text-embedding-004:embedContent"),
        ];

        let sys_obj = format!(
            r#"{{"parts":[{}]}}"#,
            gen_gemini_part(0, 91, root_perm, false, false)
        );
        let mut content_jsons = Vec::with_capacity(turns.len());
        for (is_model, parts, perm) in turns {
            let role = if is_model { r#""model""# } else { r#""user""# };
            let parts_arr = format!(
                "[{}]",
                parts
                    .into_iter()
                    .map(|(k, t, p, s, d)| gen_gemini_part(k, t, p, s, d))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            content_jsons.push(perm_obj(&[("role", role), ("parts", &parts_arr)], perm));
        }
        let contents_arr = format!("[{}]", content_jsons.join(","));
        let mut root_fields: Vec<(&str, &str)> = vec![("contents", &contents_arr)];
        if add_gen_cfg {
            root_fields.push(("generationConfig", r#"{"temperature":0.2}"#));
        }
        if add_tools {
            root_fields.push(("tools", r#"[{"functionDeclarations":[{"name":"shot"}]}]"#));
        }
        if add_cached {
            root_fields.push(("cachedContent", r#""cachedContents/prop-1""#));
        }
        match sys_mode {
            1 => root_fields.push(("systemInstruction", r#""You are Gemini.""#)),
            2 => root_fields.push(("systemInstruction", &sys_obj)),
            3 => root_fields.push(("system_instruction", &sys_obj)),
            4 => {
                root_fields.push(("systemInstruction", "null"));
                root_fields.push(("system_instruction", &sys_obj));
            }
            _ => {}
        }
        let mut raw = perm_obj(&root_fields, root_perm);
        if sys_shadow == 1 {
            raw.insert_str(
                1,
                &format!(
                    r#""systemInstruction":{{"parts":[{}]}},"#,
                    gen_gemini_part(0, 222, root_perm, false, false)
                ),
            );
        } else if sys_shadow == 2 {
            raw.insert_str(1, r#""system_instruction":"shadow","#);
        }
        let raw = match wrap_mode {
            1 => format!(r#"{{"generateContentRequest":{raw}}}"#),
            2 => format!(r#"{{"generate_content_request":{raw}}}"#),
            _ => raw,
        };

        let ep = endpoints[ep_idx];
        for slot in -1..=6 {
            prop_assert_eq!(
                streaming.extract_media_binary_bytes(Some(raw.as_bytes()), slot, ep),
                dom.extract_media_binary_bytes(Some(raw.as_bytes()), slot, ep),
                "gemini streaming/DOM mismatch slot={} ep={:?} raw={}",
                slot,
                ep,
                raw
            );
        }

        if ep_idx != 2 && ep_idx != 3 {
            let input = AnalysisInput {
                request_id: "prop-gem".into(),
                model_name: "gemini-2.5-pro".into(),
                request_endpoint: ep.map(str::to_string),
                prompt_tokens: Some(cal_prompt),
                cache_read_tokens: Some(cal_cached),
                ..AnalysisInput::default()
            };
            let full = streaming.analyze_bytes(&input, Some(raw.as_bytes()));
            let summary = streaming.analyze_summary_bytes(&input, Some(raw.as_bytes()));
            prop_assert!(full.supported);
            prop_assert_eq!(
                full.items.iter().map(|i| i.tokens).sum::<u64>(),
                full.summary.prompt_tokens
            );
            prop_assert_eq!(
                full.categories.iter().map(|c| c.tokens).sum::<u64>(),
                full.summary.prompt_tokens
            );
            prop_assert_eq!(
                full.items.iter().map(|i| i.cached_tokens).sum::<u64>(),
                full.summary.cache_read_tokens.min(full.summary.prompt_tokens)
            );
            prop_assert_eq!(&full.insights, &summary.insights);
            for (fi, si) in full.items.iter().zip(summary.items.iter()) {
                prop_assert_eq!(fi.text_tokens + fi.media_tokens, fi.tokens);
                prop_assert_eq!(&fi.content_hash, &si.content_hash);
            }
        }
    }
}
