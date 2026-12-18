//! Rule executors for the 8 declarative [`CompiledHarnessRule`] variants.
//!
//! Framework-agnostic rule execution layer collaborating with `splitter` over compiled templates.

use regex::Regex;

use crate::harness::fence_scanner::find_iter_in_range;
use crate::harness::paths::looks_like_file_heading;
use crate::harness::rule_exec_xml::{
    apply_recursive_xml_container, apply_xml_path_block, apply_xml_section_block,
};
use crate::harness::span_tracker::{
    PathSpanSpec, RuleExecEnv, SpanClaimTracker, TextSpan, build_path_span, collect_unclaimed_gaps,
};
use crate::locale::Locale;
use crate::registry::harness::{
    CompiledHarnessRule, CompiledHeadingFileContainer, CompiledLeadParagraphBlock,
    CompiledMarkdownSectionBlock, CompiledPreambleBeforeMarker, CompiledPrefixHeaderFiles,
    HarnessRegistry,
};
use crate::registry::harness_templates::{PathExtractMode, RuleScope};
use crate::types::ContextCategory;

fn section_end(
    headings: &[(usize, usize, usize, String)],
    index: usize,
    max_level: usize,
    text_len: usize,
) -> usize {
    for &(next_start, _, next_level, _) in &headings[index + 1..] {
        if next_level <= max_level {
            return next_start;
        }
    }
    text_len
}

fn apply_heading_file_container(
    tracker: &mut SpanClaimTracker<'_>,
    rule: &CompiledHeadingFileContainer,
    locale: Locale,
) {
    let text = tracker.text();
    let total_headings = tracker.headings.len();

    for idx in 0..total_headings {
        let (h_start, h_end, level) = {
            let h = &tracker.headings[idx];
            (h.0, h.1, h.2)
        };
        if level != rule.container_level || tracker.overlaps(h_start, h_end) {
            continue;
        }
        let heading_line = text[h_start..h_end].trim_end_matches('\r');
        if !rule.heading_re.is_match(heading_line) {
            continue;
        }
        let mut block_end = text.len();
        for (s_start, s_end, s_level, _) in &tracker.headings[idx + 1..total_headings] {
            let line = text[*s_start..*s_end].trim_end_matches('\r');
            if rule
                .stop_headings
                .iter()
                .any(|(stop_lvl, stop_re)| *s_level == *stop_lvl && stop_re.is_match(line))
            {
                block_end = *s_start;
                break;
            }
        }
        block_end = tracker.earliest_marker(h_end, block_end, &rule.stop_markers);

        let mut valid_file_indices: Vec<(usize, usize, usize)> = Vec::new();
        for (offset, (s_start, s_end, s_level, s_title)) in
            tracker.headings[idx + 1..total_headings].iter().enumerate()
        {
            if *s_start >= block_end {
                break;
            }
            if *s_level == rule.child_level && looks_like_file_heading(s_title) {
                valid_file_indices.push((*s_start, *s_end, idx + 1 + offset));
            }
        }

        let mut first_claimed_start: Option<usize> = None;
        for (pos, &(s_start, s_end, heading_idx)) in valid_file_indices.iter().enumerate() {
            let next_boundary = if pos + 1 < valid_file_indices.len() {
                valid_file_indices[pos + 1].0
            } else {
                block_end
            };
            let body = text[s_end..next_boundary].trim();
            if body.is_empty() {
                continue;
            }
            let span = build_path_span(PathSpanSpec {
                start: s_start,
                end: next_boundary,
                raw_path: tracker.headings[heading_idx].3.as_str(),
                body: body.to_string(),
                default_badge: &rule.default_badge,
                default_subtitle: rule.default_subtitle.as_deref(),
                force_category: None,
                force_badge: None,
                rule_id: &rule.name,
                harness: rule.harness.as_deref(),
                locale,
            });
            if tracker.try_claim(span) && first_claimed_start.is_none() {
                first_claimed_start = Some(s_start);
            }
        }

        if let Some(preamble_end) = first_claimed_start
            && rule.consume_empty_preamble
            && text[h_end..preamble_end].trim().is_empty()
        {
            tracker.try_claim(TextSpan::structural(h_start, preamble_end));
        }
    }
}

struct MatchedPrefixAnchor<'a> {
    start: usize,
    end: usize,
    raw_path: String,
    rule_id: &'a str,
    harness: Option<&'a str>,
    enclosed_body_re: Option<&'a Regex>,
    closing_line_re: Option<&'a Regex>,
    force_category: Option<ContextCategory>,
    force_badge: Option<&'a str>,
}

fn apply_prefix_header_files(
    tracker: &mut SpanClaimTracker<'_>,
    rule: &CompiledPrefixHeaderFiles,
    scope: RuleScope,
    locale: Locale,
) {
    let text = tracker.text();
    let mut anchors: Vec<MatchedPrefixAnchor<'_>> = Vec::new();
    for spec in &rule.anchors {
        if !spec.scopes.contains(scope) {
            continue;
        }
        for caps in spec.anchor_re.captures_iter(text) {
            let Some(full) = caps.get(0) else {
                continue;
            };
            if tracker.in_fence(full.start()) || tracker.overlaps(full.start(), full.end()) {
                continue;
            }
            let raw_path = match spec.path_mode {
                PathExtractMode::DirGroup2FileGroup1 => {
                    let fname = caps.get(1).map_or("", |m| m.as_str().trim());
                    let directory = caps
                        .get(2)
                        .map_or("", |m| m.as_str().trim().trim_end_matches('/'));
                    if directory.is_empty() {
                        fname.to_string()
                    } else {
                        format!("{directory}/{fname}")
                    }
                }
                PathExtractMode::Group1 => {
                    caps.get(1).map_or("", |m| m.as_str().trim()).to_string()
                }
            };
            anchors.push(MatchedPrefixAnchor {
                start: full.start(),
                end: full.end(),
                raw_path,
                rule_id: &spec.name,
                harness: spec.harness.as_deref().or(rule.harness.as_deref()),
                enclosed_body_re: spec.enclosed_body_re.as_ref(),
                closing_line_re: spec.closing_line_re.as_ref(),
                force_category: spec.force_category,
                force_badge: spec.force_badge.as_deref(),
            });
        }
    }
    if anchors.is_empty() {
        return;
    }
    anchors.sort_by_key(|anchor| anchor.start);

    let text_len = text.len();
    for idx in 0..anchors.len() {
        let a_start = anchors[idx].start;
        let a_end = anchors[idx].end;
        if tracker.overlaps(a_start, a_end) {
            continue;
        }
        let next_limit = if idx + 1 < anchors.len() {
            anchors[idx + 1].start
        } else {
            text_len
        };
        let limit = tracker.next_claimed_after(a_start, next_limit);
        let mut body_end;
        let mut claim_end;

        if let Some(closing_re) = anchors[idx].closing_line_re {
            let close_match = find_iter_in_range(closing_re, text, a_end, limit)
                .find(|mat| !tracker.in_fence(mat.start()));
            if let Some(cm) = close_match {
                body_end = tracker.earliest_marker(a_end, cm.start(), &rule.stop_markers);
                claim_end = cm.end();
            } else {
                body_end = tracker.earliest_marker(a_end, limit, &rule.stop_markers);
                claim_end = body_end;
            }
        } else {
            body_end = tracker.earliest_marker(a_end, limit, &rule.stop_markers);
            claim_end = body_end;
        }

        if let Some(enclosed_re) = anchors[idx].enclosed_body_re
            && let Some(em) = find_iter_in_range(enclosed_re, text, a_end, body_end).next()
            && text[a_end..em.start()].trim().is_empty()
        {
            body_end = em.end();
            claim_end = em.end();
        }

        if body_end <= a_end {
            continue;
        }
        let body = text[a_end..body_end].trim();
        if body.is_empty() {
            continue;
        }
        tracker.try_claim(build_path_span(PathSpanSpec {
            start: a_start,
            end: claim_end,
            raw_path: &anchors[idx].raw_path,
            body: body.to_string(),
            default_badge: &rule.default_badge,
            default_subtitle: rule.default_subtitle.as_deref(),
            force_category: anchors[idx].force_category,
            force_badge: anchors[idx].force_badge,
            rule_id: anchors[idx].rule_id,
            harness: anchors[idx].harness,
            locale,
        }));
    }
}

fn apply_lead_paragraph_block(
    tracker: &mut SpanClaimTracker<'_>,
    rule: &CompiledLeadParagraphBlock,
) {
    let text = tracker.text();
    let bytes = text.as_bytes();
    let matches: Vec<(usize, usize)> = rule
        .lead_re
        .find_iter(text)
        .map(|m| (m.start(), m.end()))
        .collect();

    for (start, match_end) in matches {
        if tracker.in_fence(start) || tracker.overlaps(start, match_end) {
            continue;
        }
        let mut items_start = match_end;
        if rule.skip_leading_blank {
            while items_start < bytes.len() && matches!(bytes[items_start], b'\r' | b'\n') {
                items_start += 1;
            }
        }
        let claim_limit = tracker.next_claimed_after(start, text.len());
        let end = tracker.next_blank_after(items_start, claim_limit);
        let content = text[start..end].trim();
        if !content.is_empty() {
            tracker.try_claim(TextSpan {
                start,
                end,
                category: Some(rule.category),
                title: rule.title.clone(),
                subtitle: rule.subtitle.clone(),
                badge: Some(rule.badge.clone()),
                content: content.to_string(),
                rule_id: Some(rule.name.clone()),
                harness: rule.harness.clone(),
                outer_harnesses: Vec::new(),
                canonical_path: None,
                is_compaction: false,
            });
        }
    }
}

fn apply_markdown_section_block(
    tracker: &mut SpanClaimTracker<'_>,
    rule: &CompiledMarkdownSectionBlock,
) {
    let text = tracker.text();
    let text_len = text.len();
    let total_headings = tracker.headings.len();

    for idx in 0..total_headings {
        let (h_start, h_end, level) = {
            let h = &tracker.headings[idx];
            (h.0, h.1, h.2)
        };
        if tracker.overlaps(h_start, h_end) {
            continue;
        }
        let line = text[h_start..h_end].trim_end_matches('\r');
        let matched = rule.sections.iter().find_map(|(lvl, sec_re, sec_h)| {
            (level == *lvl && sec_re.is_match(line)).then(|| (*lvl, sec_h.clone()))
        });
        let Some((max_level, sec_harness)) = matched else {
            continue;
        };
        let end = section_end(&tracker.headings, idx, max_level, text_len);
        let content = text[h_start..end].trim();
        if !content.is_empty() {
            let title = rule
                .title
                .clone()
                .unwrap_or_else(|| tracker.headings[idx].3.clone());
            tracker.try_claim(TextSpan {
                start: h_start,
                end,
                category: Some(rule.category),
                title,
                subtitle: rule.subtitle.clone(),
                badge: Some(rule.badge.clone()),
                content: content.to_string(),
                rule_id: Some(rule.name.clone()),
                harness: sec_harness.or_else(|| rule.harness.clone()),
                outer_harnesses: Vec::new(),
                canonical_path: None,
                is_compaction: false,
            });
        }
    }
}

fn apply_preamble_before_marker(
    tracker: &mut SpanClaimTracker<'_>,
    rule: &CompiledPreambleBeforeMarker,
    fallback_subtitle: Option<&str>,
) {
    let text = tracker.text();
    let mut last_match: Option<(usize, usize)> = None;
    for mat in rule.delimiter_re.find_iter(text) {
        if !tracker.in_fence(mat.start()) {
            last_match = Some((mat.start(), mat.end()));
        }
    }
    let Some((delim_start, delim_end)) = last_match else {
        return;
    };
    if text[..delim_start].trim().is_empty() {
        return;
    }
    if let Some(prefix_re) = rule.require_prefix_re.as_ref() {
        let has_prefix = find_iter_in_range(prefix_re, text, 0, delim_start)
            .any(|pm| !tracker.in_fence(pm.start()));
        if !has_prefix {
            return;
        }
    }

    let (gaps, mut rem_text) = collect_unclaimed_gaps(text, tracker.spans(), delim_start);
    let mut subtitle = if rule.use_fallback_subtitle {
        fallback_subtitle.map(ToString::to_string)
    } else {
        rule.subtitle.clone()
    };

    let mut emitted = false;
    for (gap_start, gap_end) in gaps {
        if !emitted && !rem_text.is_empty() && !text[gap_start..gap_end].trim().is_empty() {
            tracker.try_claim(TextSpan {
                start: gap_start,
                end: gap_end,
                category: Some(rule.category),
                title: rule.title.clone(),
                subtitle: subtitle.take(),
                badge: Some(rule.badge.clone()),
                content: std::mem::take(&mut rem_text),
                rule_id: Some(rule.name.clone()),
                harness: rule.harness.clone(),
                outer_harnesses: Vec::new(),
                canonical_path: None,
                is_compaction: false,
            });
            emitted = true;
        } else {
            tracker.try_claim(TextSpan::structural(gap_start, gap_end));
        }
    }
    tracker.try_claim(TextSpan::structural(delim_start, delim_end));
}

/// Executes every rule in `registry` matching `scope` sequentially against `tracker`.
pub(crate) fn execute_registry_rules(
    tracker: &mut SpanClaimTracker<'_>,
    registry: &HarnessRegistry,
    scope: RuleScope,
    fallback_subtitle: Option<&str>,
    locale: Locale,
) {
    let env = RuleExecEnv {
        registry,
        fallback_subtitle,
        locale,
    };
    execute_registry_rules_at_depth(tracker, env, scope, 0);
}

fn execute_registry_rules_at_depth(
    tracker: &mut SpanClaimTracker<'_>,
    env: RuleExecEnv<'_>,
    scope: RuleScope,
    depth: usize,
) {
    for rule in env.registry.rules() {
        if !rule.scopes().contains(scope) {
            continue;
        }
        match rule {
            CompiledHarnessRule::HeadingFileContainer(r) => {
                apply_heading_file_container(tracker, r, env.locale);
            }
            CompiledHarnessRule::RecursiveContainerXml(r) => {
                apply_recursive_xml_container(
                    tracker,
                    r,
                    env,
                    depth,
                    execute_registry_rules_at_depth,
                );
            }
            CompiledHarnessRule::PrefixHeaderFiles(r) => {
                apply_prefix_header_files(tracker, r, scope, env.locale);
            }
            CompiledHarnessRule::XmlSectionBlock(r) => {
                apply_xml_section_block(tracker, r, env.fallback_subtitle);
            }
            CompiledHarnessRule::XmlPathBlock(r) => {
                apply_xml_path_block(tracker, r, env.locale);
            }
            CompiledHarnessRule::LeadParagraphBlock(r) => {
                apply_lead_paragraph_block(tracker, r);
            }
            CompiledHarnessRule::MarkdownSectionBlock(r) => {
                apply_markdown_section_block(tracker, r);
            }
            CompiledHarnessRule::PreambleBeforeMarker(r) => {
                apply_preamble_before_marker(tracker, r, env.fallback_subtitle);
            }
        }
    }
}
