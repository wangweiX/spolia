//! Whitebox unit tests for internal harness fence-scanning, span tracking, and zero-copy splitting.
//!
//! Guards linear-time O(N) XML/Markdown scan ceilings, zero-copy `Cow::Owned` pointer identity,
//! CJK character-window lead-paragraph absorption, and randomized fence-range equivalence.

#![cfg(test)]

use std::borrow::Cow;

use proptest::prelude::*;

use crate::harness::builtin_harness_registry;
use crate::harness::fence_scanner::{
    scan_fenced_code_ranges, scan_outer_xml_blocks, try_iter_outer_blocks,
};
use crate::harness::span_tracker::SpanClaimTracker;
use crate::harness::splitter::{SplitTextRequest, split_annotated_text};
use crate::locale::Locale;
use crate::registry::harness::HarnessRegistry;
use crate::tokenizer::FallbackTokenizer;
use crate::types::{ContextCategory, ModalityWeights};

#[test]
fn section_parser_16mb_adversarial_unclosed_and_fenced_stays_linear() {
    let fenced_noise = "```xml\n<file path='/ignored.py'>in fence</file>\n```\n".repeat(500);
    let unclosed_noise = concat!(
        r#"<attached_file path="/unclosed.py">missing end "#,
        "<system-reminder>unclosed ",
        "<available_skills><skill name='x'>unclosed "
    )
    .repeat(500);
    let filler = "a".repeat(16 * 1024 * 1024);
    let tail_valid = "\n<file path=\"/repo/real.py\">print(\"ok\")</file>\n";
    let text = format!("{fenced_noise}{unclosed_noise}{filler}{tail_valid}");

    let registry = builtin_harness_registry(Locale::En);
    let tokenizer = FallbackTokenizer;
    let mut tracker = SpanClaimTracker::new(&text);
    let (chunks, _) = split_annotated_text(
        SplitTextRequest {
            text: Cow::Borrowed(&text),
            precomputed_span_id: None,
            is_system: true,
            fallback_category: ContextCategory::System,
            fallback_title: "Agent Prompt",
            fallback_subtitle: None,
            fallback_badge: None,
            locale: Locale::En,
            modality_weights: ModalityWeights::default(),
            media: Vec::new(),
            start_order: 0,
            registry: &registry,
            is_leading_prefix: true,
        },
        &tokenizer,
        Some(&mut tracker),
    );

    assert_eq!(tracker.xml_fenced_skips, 500);
    assert!(tracker.xml_open_scans <= 8);
    assert_eq!(tracker.xml_close_scans, 4);
    assert_eq!(tracker.xml_close_queries, 1501);
    assert_eq!(tracker.xml_paired_body_chars, "print(\"ok\")".len());

    let real_files: Vec<_> = chunks
        .iter()
        .filter(|c| c.category == ContextCategory::File && c.title == "real.py")
        .collect();
    assert_eq!(real_files.len(), 1);
    assert_eq!(real_files[0].content, "print(\"ok\")");
}

#[test]
fn outer_block_scanner_early_exit_and_invalid_anchor_guards() {
    let huge_tail = format!(
        "{}{}",
        "<tool_call>noise</tool_call>\n".repeat(4000),
        "a".repeat(8 * 1024 * 1024)
    );
    let thought_payload = format!("<think>short plan</think>\n{huge_tail}");

    let mut visited_anchors = 0usize;
    let first_hit = try_iter_outer_blocks(&thought_payload, "</", |src, idx| {
        visited_anchors += 1;
        src[idx..]
            .starts_with("</think>")
            .then_some((idx + "</think>".len(), "</think>"))
    })
    .expect("valid anchor")
    .next();
    assert!(first_hit.is_some());
    assert_eq!(visited_anchors, 1);

    for bad_anchor in ["", "\n", "`", "`<"] {
        assert!(try_iter_outer_blocks("abc", bad_anchor, |_, _| None::<(usize, ())>).is_err());
    }

    let mut seen = Vec::new();
    let res = scan_outer_xml_blocks("<a><b>", |_, idx| {
        seen.push(idx);
        Some((idx, ()))
    });
    assert!(res.is_empty());
    assert_eq!(seen, vec![0, 3]);
}

#[test]
fn unsplit_owned_system_and_user_strings_preserve_pointer_identity() {
    let harness = builtin_harness_registry(Locale::En);
    let tokenizer = FallbackTokenizer;

    for is_system in [true, false] {
        let large_owned = format!(
            "{}END",
            "2026-12-19 INFO zero_copy_pointer_check payload line\n".repeat(3_000)
        );
        assert!(large_owned.len() >= 128 * 1024);
        let orig_ptr = large_owned.as_ptr();
        let orig_len = large_owned.len();
        let (chunks, _) = split_annotated_text(
            SplitTextRequest {
                text: Cow::Owned(large_owned),
                precomputed_span_id: None,
                is_system,
                fallback_category: if is_system {
                    ContextCategory::System
                } else {
                    ContextCategory::Message
                },
                fallback_title: if is_system { "System" } else { "User" },
                fallback_subtitle: None,
                fallback_badge: None,
                locale: Locale::En,
                modality_weights: ModalityWeights::default(),
                media: Vec::new(),
                start_order: 0,
                registry: &harness,
                is_leading_prefix: is_system,
            },
            &tokenizer,
            None,
        );
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content.len(), orig_len);
        assert_eq!(
            chunks[0].content.as_str().as_ptr(),
            orig_ptr,
            "unsplit owned string (is_system={is_system}) must move without reallocation"
        );
    }
}

#[test]
fn unicode_cjk_char_window_absorbs_lead_paragraph_before_available_skills() {
    // 2000 CJK chars (~6000 UTF-8 bytes, <4096 chars) lead paragraph before <available_skills>.
    let lead_para = format!(
        "The following skills provide specialized instructions: {}",
        "技".repeat(1900)
    );
    let sys_text = format!(
        "Intro paragraph.\n\n{lead_para}\n\n<available_skills><skill name=\"s1\">desc</skill></available_skills>"
    );
    let registry = builtin_harness_registry(Locale::En);
    let (chunks, _) = split_annotated_text(
        SplitTextRequest {
            text: Cow::Borrowed(&sys_text),
            precomputed_span_id: None,
            is_system: true,
            fallback_category: ContextCategory::System,
            fallback_title: "System",
            fallback_subtitle: None,
            fallback_badge: None,
            locale: Locale::En,
            modality_weights: ModalityWeights::default(),
            media: Vec::new(),
            start_order: 0,
            registry: &registry,
            is_leading_prefix: true,
        },
        &FallbackTokenizer,
        None,
    );
    let skill_chunk = chunks
        .iter()
        .find(|c| c.category == ContextCategory::Skill)
        .expect("available_skills chunk extracted");
    assert!(skill_chunk.content.contains("specialized instructions"));
}

#[test]
fn empty_and_unmatched_scope_short_circuit_preserves_trim_span_id_and_pointer_identity() {
    let empty_reg = HarnessRegistry::empty();
    let system_only_reg = HarnessRegistry::empty()
        .with_pack_json(
            r#"{
              "name": "sys-only",
              "rules": [{
                "kind": "xml_section_block",
                "name": "sys_note",
                "scopes": ["system"],
                "tags": ["sys_note"],
                "category": "system",
                "badge": "note"
              }]
            }"#,
        )
        .expect("sys-only pack");
    assert!(!empty_reg.has_rules_for_scope(crate::registry::RuleScope::System));
    assert!(system_only_reg.has_rules_for_scope(crate::registry::RuleScope::System));
    assert!(!system_only_reg.has_rules_for_scope(crate::registry::RuleScope::User));

    for (reg, is_system) in [
        (&empty_reg, true),
        (&empty_reg, false),
        (&system_only_reg, false),
    ] {
        let untrimmed = format!("{}END", "untrimmed_payload_line\n".repeat(4_000));
        let orig_ptr = untrimmed.as_ptr();
        let (chunks, _) = split_annotated_text(
            SplitTextRequest {
                text: Cow::Owned(untrimmed),
                precomputed_span_id: Some(7),
                is_system,
                fallback_category: ContextCategory::Message,
                fallback_title: "Msg",
                fallback_subtitle: None,
                fallback_badge: None,
                locale: Locale::En,
                modality_weights: ModalityWeights::default(),
                media: Vec::new(),
                start_order: 0,
                registry: reg,
                is_leading_prefix: false,
            },
            &FallbackTokenizer,
            None,
        );
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content.as_str().as_ptr(), orig_ptr);
        assert_eq!(chunks[0].precomputed_span_id, Some(7));

        let padded = "  \nhello trimmed world\t\n ".to_string();
        let (trimmed_chunks, _) = split_annotated_text(
            SplitTextRequest {
                text: Cow::Owned(padded),
                precomputed_span_id: Some(9),
                is_system,
                fallback_category: ContextCategory::Message,
                fallback_title: "Msg",
                fallback_subtitle: None,
                fallback_badge: None,
                locale: Locale::En,
                modality_weights: ModalityWeights::default(),
                media: Vec::new(),
                start_order: 0,
                registry: reg,
                is_leading_prefix: false,
            },
            &FallbackTokenizer,
            None,
        );
        assert_eq!(trimmed_chunks.len(), 1);
        assert_eq!(trimmed_chunks[0].content, "hello trimmed world");
        assert_eq!(trimmed_chunks[0].precomputed_span_id, None);
    }

    let (ws_empty, _) = split_annotated_text(
        SplitTextRequest {
            text: Cow::Borrowed(" \t\r\n "),
            precomputed_span_id: Some(3),
            is_system: false,
            fallback_category: ContextCategory::Message,
            fallback_title: "Msg",
            fallback_subtitle: None,
            fallback_badge: None,
            locale: Locale::En,
            modality_weights: ModalityWeights::default(),
            media: Vec::new(),
            start_order: 0,
            registry: &empty_reg,
            is_leading_prefix: false,
        },
        &FallbackTokenizer,
        None,
    );
    assert!(ws_empty.is_empty());

    let (ws_with_media, _) = split_annotated_text(
        SplitTextRequest {
            text: Cow::Borrowed(" \t\n "),
            precomputed_span_id: Some(4),
            is_system: false,
            fallback_category: ContextCategory::Message,
            fallback_title: "Msg",
            fallback_subtitle: None,
            fallback_badge: None,
            locale: Locale::En,
            modality_weights: ModalityWeights {
                image: 85,
                ..ModalityWeights::default()
            },
            media: Vec::new(),
            start_order: 0,
            registry: &empty_reg,
            is_leading_prefix: false,
        },
        &FallbackTokenizer,
        None,
    );
    assert_eq!(ws_with_media.len(), 1);
    assert_eq!(ws_with_media[0].content, "");
    assert_eq!(ws_with_media[0].precomputed_span_id, None);
}

#[test]
fn local_next_blank_after_handles_crlf_utf8_boundaries_and_claim_limits() {
    let text = "头行\r\n\r\n第二段\n   \t  \n尾段";
    let tracker = SpanClaimTracker::new(text);
    let cr_pos = text.find('\r').expect("cr");
    // Landing right between `\r` and `\n` backs up to `\r` just like full-text blank indexing.
    assert_eq!(tracker.next_blank_after(cr_pos + 1, text.len()), cr_pos);
    // Clamping `default` inside a multi-byte UTF-8 char or right before `\r\n\r\n` never panics.
    assert_eq!(tracker.next_blank_after(1, 2), 2);
    assert_eq!(tracker.next_blank_after(0, cr_pos + 1), cr_pos);
    let second_para = cr_pos + 4;
    let second_blank = text[second_para..].find('\n').expect("lf") + second_para;
    assert_eq!(
        tracker.next_blank_after(second_para, text.len()),
        second_blank
    );
    assert_eq!(
        tracker.next_blank_after(second_para, second_blank - 1),
        second_blank - 1
    );
    assert_eq!(
        tracker.next_blank_after(second_blank + 7, text.len()),
        text.len()
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn proptest_outer_block_scanner_matches_fenced_ranges(
        lines in prop::collection::vec(
            prop::sample::select(vec![
                "```", "````", "   ```", "```xml", "~~~", "~~~~",
                "```</think>```</think>", "`</think>`</think>", "</think>",
                "<</think>", "plain line", ""
            ]),
            1..14
        ),
        use_crlf in any::<bool>(),
    ) {
        let sep = if use_crlf { "\r\n" } else { "\n" };
        let text = lines.join(sep);
        let (starts, ends) = scan_fenced_code_ranges(&text);
        let in_fence = |pos: usize| {
            let idx = starts.partition_point(|&s| s <= pos);
            idx > 0 && pos < ends[idx - 1]
        };
        let mut visited_lt = Vec::new();
        let hits_lt: Vec<_> = try_iter_outer_blocks(&text, "<", |src, idx| {
            visited_lt.push(idx);
            src[idx..].starts_with("</think>").then_some((idx + "</think>".len(), ()))
        })
        .expect("valid anchor")
        .collect();
        let mut visited_close = Vec::new();
        let hits_close: Vec<_> = try_iter_outer_blocks(&text, "</", |src, idx| {
            visited_close.push(idx);
            src[idx..].starts_with("</think>").then_some((idx + "</think>".len(), ()))
        })
        .expect("valid anchor")
        .collect();

        prop_assert!(visited_lt.iter().all(|&p| !in_fence(p)));
        prop_assert!(visited_close.iter().all(|&p| !in_fence(p)));
        prop_assert_eq!(hits_lt, hits_close);
    }
}
