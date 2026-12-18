//! Paired and recursive XML container rule executors for declarative harness templates.
//!
//! Framework-agnostic XML section, path-attribute, and nested recursive container matchers
//! collaborating with `rule_exec` and `span_tracker`.

use crate::harness::fence_scanner::first_capture_group;
use crate::harness::span_tracker::{
    PathSpanSpec, RuleExecEnv, SpanClaimTracker, TextSpan, blank_line_re, build_path_span,
    collect_unclaimed_gaps, iter_paired_xml_tags, suffix_char_window_start, within_char_distance,
};
use crate::locale::Locale;
use crate::registry::harness::{
    CompiledRecursiveContainerXml, CompiledXmlPathBlock, CompiledXmlSectionBlock,
};
use crate::registry::harness_templates::RuleScope;

const MAX_RECURSIVE_CONTAINER_DEPTH: usize = 4;

pub(super) fn apply_xml_section_block(
    tracker: &mut SpanClaimTracker<'_>,
    rule: &CompiledXmlSectionBlock,
    fallback_subtitle: Option<&str>,
) {
    let text = tracker.text();
    let bytes = text.as_bytes();
    let tags = iter_paired_xml_tags(tracker, &rule.open_re, &rule.close_res);

    for tag in tags {
        let mut start = tag.start;
        let end = tag.end;
        if tracker.overlaps(start, end) {
            continue;
        }
        let mut absorbed_para = false;
        if rule.absorb_lead_paragraph_re.is_some() || rule.absorb_heading_re.is_some() {
            let mut trimmed_end = start;
            while trimmed_end > 0 && matches!(bytes[trimmed_end - 1], b'\r' | b'\n') {
                trimmed_end -= 1;
            }
            let win_start = suffix_char_window_start(text, trimmed_end, 4160);
            let mut last_blank_end: Option<usize> = None;
            for bm in blank_line_re().find_iter(&text[win_start..trimmed_end]) {
                last_blank_end = Some(win_start + bm.end());
            }
            let para_start = match last_blank_end {
                Some(pos) => pos,
                None if win_start == 0 => 0,
                None => trimmed_end,
            };

            absorbed_para = if let Some(lead_re) = rule.absorb_lead_paragraph_re.as_ref()
                && trimmed_end > para_start
                && within_char_distance(text, para_start, trimmed_end, 4096)
                && !tracker.overlaps(para_start, start)
                && lead_re.is_match(&text[para_start..trimmed_end])
            {
                start = para_start;
                true
            } else {
                false
            };

            if !absorbed_para && let Some(heading_re) = rule.absorb_heading_re.as_ref() {
                let h_pos = tracker.heading_starts.partition_point(|&s| s < start);
                if h_pos > 0 {
                    let (h_start, h_end, _, _) = tracker.headings[h_pos - 1];
                    if within_char_distance(text, h_start, start, rule.max_heading_distance)
                        && !tracker.overlaps(h_start, start)
                        && heading_re.is_match(text[h_start..h_end].trim_end_matches('\r'))
                    {
                        if let Some(lead_re) = rule.absorb_lead_paragraph_re.as_ref() {
                            let after_heading = text[h_end..start].trim_start_matches(['\r', '\n']);
                            if lead_re.is_match(after_heading) {
                                absorbed_para = true;
                            }
                        }
                        start = h_start;
                    }
                }
            }
        }

        let content = if rule.include_outer_tags {
            text[start..end].trim()
        } else {
            tag.body.trim()
        };
        if content.is_empty() {
            continue;
        }

        let mut extracted_title = String::new();
        if let Some(attr_re) = rule.title_attr_re.as_ref()
            && let Some(caps) = attr_re.captures(tag.attrs)
            && let Some(found) = first_capture_group(&caps)
        {
            extracted_title = found.to_string();
        }
        if extracted_title.is_empty()
            && let Some(inner_re) = rule.inner_title_re.as_ref()
            && let Some(caps) = inner_re.captures(content)
            && let Some(found) = caps.get(1)
        {
            extracted_title = found.as_str().trim().to_string();
        }

        let is_compaction = rule.compaction_tags.contains(&tag.tag.to_ascii_lowercase());
        let resolved_harness = if absorbed_para && rule.lead_absorb_harness.is_some() {
            rule.lead_absorb_harness.clone()
        } else {
            rule.tag_harnesses
                .get(&tag.tag)
                .cloned()
                .or_else(|| rule.harness.clone())
        };
        let title = if !extracted_title.is_empty() {
            extracted_title
        } else if let Some(default_title) = rule.default_title.as_ref() {
            default_title.clone()
        } else {
            tag.tag
        };
        let subtitle = if rule.use_fallback_subtitle {
            fallback_subtitle.map(ToString::to_string)
        } else {
            rule.default_subtitle.clone()
        };

        tracker.try_claim(TextSpan {
            start,
            end,
            category: Some(rule.category),
            title,
            subtitle,
            badge: Some(rule.badge.clone()),
            content: content.to_string(),
            rule_id: Some(rule.name.clone()),
            harness: resolved_harness,
            outer_harnesses: Vec::new(),
            canonical_path: None,
            is_compaction,
        });
    }
}

pub(super) fn apply_xml_path_block(
    tracker: &mut SpanClaimTracker<'_>,
    rule: &CompiledXmlPathBlock,
    locale: Locale,
) {
    let tags = iter_paired_xml_tags(tracker, &rule.open_re, &rule.close_res);
    for tag in tags {
        if tracker.overlaps(tag.start, tag.end) {
            continue;
        }
        let Some(caps) = rule.path_attr_re.captures(tag.attrs) else {
            continue;
        };
        let Some(raw_path) = first_capture_group(&caps) else {
            continue;
        };
        let body = tag.body.trim();
        if !body.is_empty() {
            tracker.try_claim(build_path_span(PathSpanSpec {
                start: tag.start,
                end: tag.end,
                raw_path,
                body: body.to_string(),
                default_badge: &rule.default_badge,
                default_subtitle: rule.default_subtitle.as_deref(),
                force_category: None,
                force_badge: None,
                rule_id: &rule.name,
                harness: rule.harness.as_deref(),
                locale,
            }));
        }
    }
}

fn append_recursive_gap(
    tracker: &mut SpanClaimTracker<'_>,
    start: usize,
    end: usize,
    rule: &CompiledRecursiveContainerXml,
    rem_text: &str,
    emitted: bool,
    fallback_subtitle: Option<&str>,
) -> bool {
    if end <= start {
        return emitted;
    }
    if !emitted && !rem_text.is_empty() && !tracker.text()[start..end].trim().is_empty() {
        tracker.try_claim(TextSpan {
            start,
            end,
            category: Some(rule.remainder_category),
            title: rule.remainder_title.clone(),
            subtitle: fallback_subtitle.map(ToString::to_string),
            badge: Some(rule.remainder_badge.clone()),
            content: rem_text.to_string(),
            rule_id: Some(rule.name.clone()),
            harness: rule.harness.clone(),
            outer_harnesses: Vec::new(),
            canonical_path: None,
            is_compaction: false,
        });
        return true;
    }
    tracker.try_claim(TextSpan::structural(start, end));
    emitted
}

pub(super) fn apply_recursive_xml_container(
    tracker: &mut SpanClaimTracker<'_>,
    rule: &CompiledRecursiveContainerXml,
    env: RuleExecEnv<'_>,
    depth: usize,
    run_nested: fn(&mut SpanClaimTracker<'_>, RuleExecEnv<'_>, RuleScope, usize),
) {
    if depth >= MAX_RECURSIVE_CONTAINER_DEPTH {
        return;
    }
    let tags = iter_paired_xml_tags(tracker, &rule.open_re, &rule.close_res);
    for tag in tags {
        if tracker.overlaps(tag.start, tag.end) {
            continue;
        }
        let mut inner_tracker = SpanClaimTracker::new(tag.body);
        run_nested(&mut inner_tracker, env, RuleScope::Nested, depth + 1);
        tracker.absorb_child_metrics(&inner_tracker);

        let (_, rem_text) = collect_unclaimed_gaps(tag.body, inner_tracker.spans(), tag.body.len());

        let mut emitted = false;
        let mut pos = tag.start;
        if tag.inner_start > pos {
            tracker.try_claim(TextSpan::structural(pos, tag.inner_start));
            pos = tag.inner_start;
        }
        for sp in inner_tracker.spans() {
            let abs_start = tag.inner_start + sp.start;
            let abs_end = tag.inner_start + sp.end;
            emitted = append_recursive_gap(
                tracker,
                pos,
                abs_start,
                rule,
                &rem_text,
                emitted,
                env.fallback_subtitle,
            );
            let mut shifted = sp.clone();
            shifted.start = abs_start;
            shifted.end = abs_end;
            if let Some(outer_h) = rule.harness.as_ref()
                && shifted.harness.as_deref() != Some(outer_h.as_str())
                && !shifted.outer_harnesses.iter().any(|h| h == outer_h)
            {
                shifted.outer_harnesses.insert(0, outer_h.clone());
            }
            tracker.try_claim(shifted);
            pos = pos.max(abs_end);
        }
        append_recursive_gap(
            tracker,
            pos,
            tag.inner_end,
            rule,
            &rem_text,
            emitted,
            env.fallback_subtitle,
        );
        if tag.end > tag.inner_end {
            tracker.try_claim(TextSpan::structural(tag.inner_end, tag.end));
        }
    }
}
