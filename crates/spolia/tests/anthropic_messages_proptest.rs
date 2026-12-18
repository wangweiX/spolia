//! Property-based differential fuzzing for `AnthropicMessagesProtocol` streaming media slots and conservation.
//!
//! Verifies 100% parity between zero-DOM streaming slot lookup and DOM fallback under randomized
//! key permutations and duplicate-key overwrites, plus token/cache conservation and `SummaryOnly` parity.

#![forbid(unsafe_code)]

mod common;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use common::{dom_forced_engine_no_fast_ingress, perm_obj, png_b64_dims};
use proptest::prelude::*;
use spolia::{AnalysisInput, Engine};

fn gen_anth_block(kind: u8, tag: u8, perm: usize, dup_shadow: bool) -> String {
    let p = png_b64_dims(32, 32, tag);
    let p2 = png_b64_dims(32, 32, tag.wrapping_add(100));
    let src_b64 = perm_obj(
        &[
            ("type", r#""base64""#),
            ("media_type", r#""image/png""#),
            ("data", &format!(r#""{p}""#)),
        ],
        perm,
    );
    let src_pdf = perm_obj(
        &[
            ("type", r#""base64""#),
            ("media_type", r#""application/pdf""#),
            ("data", &format!(r#""{}""#, BASE64_STANDARD.encode(b"%PDF"))),
        ],
        perm,
    );
    let src_content = perm_obj(
        &[
            ("type", r#""content""#),
            (
                "content",
                &format!(r#"[{{"type":"image","source":{src_b64}}}]"#),
            ),
        ],
        perm,
    );
    let mut obj = match kind % 8 {
        0 => perm_obj(&[("type", r#""image""#), ("source", &src_b64)], perm),
        1 => perm_obj(&[("type", r#""document""#), ("source", &src_pdf)], perm),
        2 => perm_obj(&[("type", r#""document""#), ("source", &src_content)], perm),
        3 => perm_obj(
            &[
                ("type", r#""tool_result""#),
                ("tool_use_id", r#""t1""#),
                (
                    "content",
                    &format!(r#"[{{"type":"image","source":{src_b64}}}]"#),
                ),
            ],
            perm,
        ),
        4 => perm_obj(
            &[
                ("type", r#""tool_use""#),
                ("id", r#""t1""#),
                ("name", r#""Read""#),
                ("input", r#"{"path":"a.rs"}"#),
            ],
            perm,
        ),
        5 => perm_obj(
            &[
                ("type", r#""image_url""#),
                ("image_url", &format!(r#""data:image/png;base64,{p}""#)),
            ],
            perm,
        ),
        6 => {
            let wf_doc = perm_obj(&[("type", r#""document""#), ("source", &src_pdf)], perm);
            let wf_res = perm_obj(
                &[
                    ("type", r#""web_fetch_result""#),
                    ("url", r#""https://example.com/a.pdf""#),
                    ("content", &wf_doc),
                ],
                perm,
            );
            perm_obj(
                &[
                    ("type", r#""web_fetch_tool_result""#),
                    ("tool_use_id", r#""srv_1""#),
                    ("content", &wf_res),
                ],
                perm,
            )
        }
        _ => perm_obj(
            &[
                ("type", r#""text""#),
                ("text", &format!(r#""hello-{tag}""#)),
                ("cache_control", r#"{"type":"ephemeral"}"#),
            ],
            perm,
        ),
    };
    if dup_shadow && obj.len() > 2 {
        obj.insert_str(
            1,
            &format!(
                r#""type":"image","source":{{"type":"base64","media_type":"image/png","data":"{p2}"}},"#
            ),
        );
    }
    obj
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn proptest_anthropic_streaming_vs_dom_and_conservation_invariants(
        sys_mode in 0u8..4,
        sys_shadow in 0u8..3,
        add_anth_ver in any::<bool>(),
        add_anth_tools in any::<bool>(),
        msgs in prop::collection::vec(
            (any::<bool>(), prop::collection::vec((0u8..8, any::<u8>(), any::<usize>(), any::<bool>()), 1..=3), any::<usize>()),
            1..=3
        ),
        root_perm in any::<usize>(),
        ep_idx in 0usize..4,
        cal_prompt in 200i64..4000i64,
        cal_cached in 0i64..2500i64,
    ) {
        let streaming = Engine::new().expect("streaming engine");
        let dom = dom_forced_engine_no_fast_ingress().expect("dom engine");
        let endpoints = [None, Some("/v1/messages"), Some("/v1/chat/completions"), Some("/v1/embeddings")];

        let sys_arr = format!("[{}]", gen_anth_block(0, 91, root_perm, false));
        let mut msg_jsons = Vec::with_capacity(msgs.len());
        for (is_asst, blocks, perm) in msgs {
            let role = if is_asst { r#""assistant""# } else { r#""user""# };
            let content = format!(
                "[{}]",
                blocks
                    .into_iter()
                    .map(|(k, t, p, d)| gen_anth_block(k, t, p, d))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            msg_jsons.push(perm_obj(&[("role", role), ("content", &content)], perm));
        }
        let msgs_arr = format!("[{}]", msg_jsons.join(","));
        let mut root_fields: Vec<(&str, &str)> = vec![
            ("model", r#""claude-sonnet-4-5""#),
            ("max_tokens", "1024"),
            ("messages", &msgs_arr),
        ];
        if add_anth_ver {
            root_fields.push(("anthropic_version", r#""2023-06-01""#));
        }
        if add_anth_tools {
            root_fields.push(("tools", r#"[{"name":"Read","input_schema":{"type":"object"}}]"#));
        }
        match sys_mode {
            1 => root_fields.push(("system", r#""You are Claude.""#)),
            2 => root_fields.push(("system", &sys_arr)),
            3 => root_fields.push(("system", "null")),
            _ => {}
        }
        let mut raw = perm_obj(&root_fields, root_perm);
        if sys_shadow == 1 {
            raw.insert_str(1, &format!(r#""system":[{}],"#, gen_anth_block(0, 222, root_perm, false)));
        } else if sys_shadow == 2 {
            raw.insert_str(1, r#""system":"shadow","#);
        }

        let ep = endpoints[ep_idx];
        for slot in -1..=6 {
            prop_assert_eq!(
                streaming.extract_media_binary_bytes(Some(raw.as_bytes()), slot, ep),
                dom.extract_media_binary_bytes(Some(raw.as_bytes()), slot, ep),
                "anthropic streaming/DOM mismatch slot={} ep={:?} raw={}",
                slot,
                ep,
                raw
            );
        }

        if ep_idx != 3 {
            let input = AnalysisInput {
                request_id: "prop-anth".into(),
                model_name: "claude-sonnet-4-5".into(),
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
