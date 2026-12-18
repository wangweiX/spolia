//! Regex compilation routines translating declarative harness templates into compiled rules.
//!
//! Isolated from [`crate::registry::harness`] data definitions to keep each module focused and concise.

use regex::{Regex, RegexBuilder};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::SpoliaError;
use crate::registry::harness::{
    CompiledDynamicBoundary, CompiledHarnessRule, CompiledHeadingFileContainer,
    CompiledLeadParagraphBlock, CompiledMarkdownSectionBlock, CompiledPreambleBeforeMarker,
    CompiledPrefixAnchor, CompiledPrefixHeaderFiles, CompiledRecursiveContainerXml,
    CompiledXmlPathBlock, CompiledXmlSectionBlock,
};
use crate::registry::harness_templates::{
    DynamicBoundaryTemplate, HarnessRuleTemplate, PathExtractMode, PrefixHeaderFilesTemplate,
    RuleScope, ScopeSet, XmlSectionBlockTemplate,
};

const HARNESS_REGEX_SIZE_LIMIT: usize = 512 * 1024;
const MAX_XML_RULE_TAGS: usize = 128;
const MAX_XML_TAG_LEN: usize = 128;
const MIN_HEADING_LEVEL: usize = 1;
const MAX_HEADING_LEVEL: usize = 3;

pub(crate) fn validate_non_empty_ident(kind_label: &str, name: &str) -> Result<(), SpoliaError> {
    if name.trim().is_empty() {
        return Err(SpoliaError::InvalidConfig(format!(
            "{kind_label} name must not be empty"
        )));
    }
    Ok(())
}

pub(crate) fn validate_disabled_rule_names(names: &[String]) -> Result<(), SpoliaError> {
    for name in names {
        validate_non_empty_ident("disabled harness rule", name)?;
    }
    Ok(())
}

fn validate_scopes(
    kind_label: &str,
    name: &str,
    scopes: &[RuleScope],
) -> Result<ScopeSet, SpoliaError> {
    if scopes.is_empty() {
        return Err(SpoliaError::InvalidConfig(format!(
            "{kind_label} '{name}' requires at least one scope"
        )));
    }
    Ok(ScopeSet::from_scopes(scopes))
}

fn validate_heading_level(rule_name: &str, field: &str, level: usize) -> Result<(), SpoliaError> {
    if !(MIN_HEADING_LEVEL..=MAX_HEADING_LEVEL).contains(&level) {
        return Err(SpoliaError::InvalidConfig(format!(
            "harness rule '{rule_name}' has invalid {field} {level}: expected heading level in {MIN_HEADING_LEVEL}..={MAX_HEADING_LEVEL}"
        )));
    }
    Ok(())
}

fn validate_min_capture_groups(
    rule_name: &str,
    field: &str,
    re: &Regex,
    min_groups: usize,
) -> Result<(), SpoliaError> {
    let actual_groups = re.captures_len().saturating_sub(1);
    if actual_groups < min_groups {
        return Err(SpoliaError::InvalidConfig(format!(
            "harness rule '{rule_name}' field '{field}' requires at least {min_groups} regex capture group(s), found {actual_groups}"
        )));
    }
    Ok(())
}

fn is_valid_xml_tag_name(tag: &str) -> bool {
    let bytes = tag.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_XML_TAG_LEN {
        return false;
    }
    let first = bytes[0];
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
}

fn compile_regex(rule_name: &str, pattern: &str) -> Result<Regex, SpoliaError> {
    RegexBuilder::new(pattern)
        .size_limit(HARNESS_REGEX_SIZE_LIMIT)
        .dfa_size_limit(HARNESS_REGEX_SIZE_LIMIT)
        .build()
        .map_err(|source| SpoliaError::InvalidHarnessRegex {
            rule_name: rule_name.to_string(),
            pattern: pattern.to_string(),
            source,
        })
}

fn compile_anchored_start(rule_name: &str, pattern: &str) -> Result<Regex, SpoliaError> {
    let anchored = format!(r"\A(?:{pattern})");
    RegexBuilder::new(&anchored)
        .size_limit(HARNESS_REGEX_SIZE_LIMIT)
        .dfa_size_limit(HARNESS_REGEX_SIZE_LIMIT)
        .build()
        .map_err(|source| SpoliaError::InvalidHarnessRegex {
            rule_name: rule_name.to_string(),
            pattern: pattern.to_string(),
            source,
        })
}

fn compile_tag_pair(
    rule_name: &str,
    tags: &[String],
) -> Result<(Regex, FxHashMap<String, Regex>), SpoliaError> {
    if tags.is_empty() {
        return Err(SpoliaError::InvalidConfig(format!(
            "harness rule '{rule_name}' requires at least one XML tag"
        )));
    }
    if tags.len() > MAX_XML_RULE_TAGS {
        return Err(SpoliaError::InvalidConfig(format!(
            "harness rule '{rule_name}' exceeds maximum of {MAX_XML_RULE_TAGS} XML tags"
        )));
    }
    for tag in tags {
        if !is_valid_xml_tag_name(tag) {
            return Err(SpoliaError::InvalidConfig(format!(
                "harness rule '{rule_name}' contains invalid XML tag name '{tag}'"
            )));
        }
    }
    let joined = tags
        .iter()
        .map(|tag| regex::escape(tag))
        .collect::<Vec<_>>()
        .join("|");
    let open_pat = format!(r"(?i)<({joined})((?:\s[^>]*)?)>");
    let open_re = compile_regex(rule_name, &open_pat)?;
    let mut close_res = FxHashMap::default();
    for tag in tags {
        let close_pat = format!(r"(?i)</{}\s*>", regex::escape(tag));
        close_res.insert(
            tag.to_ascii_lowercase(),
            compile_regex(rule_name, &close_pat)?,
        );
    }
    Ok((open_re, close_res))
}

fn resolve_harness(specific: Option<&str>, fallback: Option<&str>) -> Option<String> {
    specific
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| fallback.map(str::trim).filter(|s| !s.is_empty()))
        .map(ToString::to_string)
}

fn compile_prefix_header_files(
    spec: &PrefixHeaderFilesTemplate,
    pack_harness: Option<&str>,
) -> Result<CompiledHarnessRule, SpoliaError> {
    validate_non_empty_ident("harness rule", &spec.name)?;
    let default_scopes = validate_scopes("harness rule", &spec.name, &spec.scopes)?;
    if spec.anchors.is_empty() {
        return Err(SpoliaError::InvalidConfig(format!(
            "harness rule '{}' requires at least one prefix anchor",
            spec.name
        )));
    }
    let rule_harness = resolve_harness(spec.harness.as_deref(), pack_harness);
    let mut anchors = Vec::with_capacity(spec.anchors.len());
    let mut rule_scopes = ScopeSet::EMPTY;
    for anchor in &spec.anchors {
        validate_non_empty_ident("prefix anchor", &anchor.name)?;
        let anchor_scopes = match anchor.scopes.as_deref() {
            Some(scopes) => validate_scopes("prefix anchor", &anchor.name, scopes)?,
            None => default_scopes,
        };
        let anchor_re = compile_regex(&anchor.name, &anchor.pattern)?;
        let min_groups = match anchor.path_mode {
            PathExtractMode::Group1 => 1,
            PathExtractMode::DirGroup2FileGroup1 => 2,
        };
        validate_min_capture_groups(&anchor.name, "pattern", &anchor_re, min_groups)?;
        rule_scopes = rule_scopes.union(anchor_scopes);
        anchors.push(CompiledPrefixAnchor {
            name: anchor.name.clone(),
            scopes: anchor_scopes,
            anchor_re,
            path_mode: anchor.path_mode,
            enclosed_body_re: anchor
                .enclosed_body_pattern
                .as_deref()
                .map(|pat| compile_regex(&anchor.name, pat))
                .transpose()?,
            closing_line_re: anchor
                .closing_line_pattern
                .as_deref()
                .map(|pat| compile_regex(&anchor.name, pat))
                .transpose()?,
            force_category: anchor.force_category,
            force_badge: anchor.force_badge.clone(),
            harness: resolve_harness(anchor.harness.as_deref(), rule_harness.as_deref()),
        });
    }
    let mut stop_markers = Vec::with_capacity(spec.stop_marker_patterns.len());
    for pat in &spec.stop_marker_patterns {
        stop_markers.push(compile_regex(&spec.name, pat)?);
    }
    Ok(CompiledHarnessRule::PrefixHeaderFiles(Box::new(
        CompiledPrefixHeaderFiles {
            name: spec.name.clone(),
            scopes: rule_scopes,
            anchors,
            stop_markers,
            default_badge: spec.default_badge.clone(),
            default_subtitle: spec.default_subtitle.clone(),
            harness: rule_harness,
        },
    )))
}

fn compile_xml_section_block(
    spec: &XmlSectionBlockTemplate,
    pack_harness: Option<&str>,
) -> Result<CompiledHarnessRule, SpoliaError> {
    validate_non_empty_ident("harness rule", &spec.name)?;
    let scopes = validate_scopes("harness rule", &spec.name, &spec.scopes)?;
    let (open_re, close_res) = compile_tag_pair(&spec.name, &spec.tags)?;
    let mut tag_harnesses = FxHashMap::default();
    for (tag, h) in &spec.tag_harnesses {
        if !spec.tags.iter().any(|t| t.eq_ignore_ascii_case(tag)) {
            return Err(SpoliaError::InvalidConfig(format!(
                "harness rule '{}' tag_harnesses key '{tag}' does not match any declared tag",
                spec.name
            )));
        }
        let cleaned = h.trim();
        if !cleaned.is_empty() {
            tag_harnesses.insert(tag.to_ascii_lowercase(), cleaned.to_string());
        }
    }
    let mut compaction_tags = FxHashSet::default();
    for tag in &spec.compaction_tags {
        if !spec.tags.iter().any(|t| t.eq_ignore_ascii_case(tag)) {
            return Err(SpoliaError::InvalidConfig(format!(
                "harness rule '{}' compaction_tags entry '{tag}' does not match any declared tag",
                spec.name
            )));
        }
        compaction_tags.insert(tag.to_ascii_lowercase());
    }
    let title_attr_re = spec
        .title_attr_pattern
        .as_deref()
        .map(|pat| compile_regex(&spec.name, pat))
        .transpose()?;
    if let Some(ref re) = title_attr_re {
        validate_min_capture_groups(&spec.name, "title_attr_pattern", re, 1)?;
    }
    let inner_title_re = spec
        .inner_title_pattern
        .as_deref()
        .map(|pat| compile_regex(&spec.name, pat))
        .transpose()?;
    if let Some(ref re) = inner_title_re {
        validate_min_capture_groups(&spec.name, "inner_title_pattern", re, 1)?;
    }
    Ok(CompiledHarnessRule::XmlSectionBlock(Box::new(
        CompiledXmlSectionBlock {
            name: spec.name.clone(),
            scopes,
            open_re,
            close_res,
            category: spec.category,
            badge: spec.badge.clone(),
            default_title: spec.default_title.clone(),
            default_subtitle: spec.default_subtitle.clone(),
            use_fallback_subtitle: spec.use_fallback_subtitle,
            include_outer_tags: spec.include_outer_tags,
            title_attr_re,
            inner_title_re,
            absorb_lead_paragraph_re: spec
                .absorb_lead_paragraph_pattern
                .as_deref()
                .map(|pat| compile_anchored_start(&spec.name, pat))
                .transpose()?,
            absorb_heading_re: spec
                .absorb_heading_pattern
                .as_deref()
                .map(|pat| compile_anchored_start(&spec.name, pat))
                .transpose()?,
            max_heading_distance: spec.max_heading_distance,
            harness: resolve_harness(spec.harness.as_deref(), pack_harness),
            tag_harnesses,
            lead_absorb_harness: resolve_harness(spec.lead_absorb_harness.as_deref(), None),
            compaction_tags,
        },
    )))
}

pub(crate) fn compile_rule_template(
    template: &HarnessRuleTemplate,
    pack_harness: Option<&str>,
) -> Result<CompiledHarnessRule, SpoliaError> {
    match template {
        HarnessRuleTemplate::HeadingFileContainer(spec) => {
            validate_non_empty_ident("harness rule", &spec.name)?;
            let scopes = validate_scopes("harness rule", &spec.name, &spec.scopes)?;
            validate_heading_level(&spec.name, "container_level", spec.container_level)?;
            validate_heading_level(&spec.name, "child_level", spec.child_level)?;
            let mut stop_headings = Vec::with_capacity(spec.stop_heading_patterns.len());
            for (lvl, pat) in &spec.stop_heading_patterns {
                validate_heading_level(&spec.name, "stop_heading_patterns", *lvl)?;
                stop_headings.push((*lvl, compile_anchored_start(&spec.name, pat)?));
            }
            let mut stop_markers = Vec::with_capacity(spec.stop_marker_patterns.len());
            for pat in &spec.stop_marker_patterns {
                stop_markers.push(compile_regex(&spec.name, pat)?);
            }
            Ok(CompiledHarnessRule::HeadingFileContainer(Box::new(
                CompiledHeadingFileContainer {
                    name: spec.name.clone(),
                    scopes,
                    container_level: spec.container_level,
                    heading_re: compile_anchored_start(&spec.name, &spec.heading_pattern)?,
                    child_level: spec.child_level,
                    stop_headings,
                    stop_markers,
                    default_badge: spec.default_badge.clone(),
                    default_subtitle: spec.default_subtitle.clone(),
                    consume_empty_preamble: spec.consume_empty_preamble,
                    harness: resolve_harness(spec.harness.as_deref(), pack_harness),
                },
            )))
        }
        HarnessRuleTemplate::RecursiveContainerXml(spec) => {
            validate_non_empty_ident("harness rule", &spec.name)?;
            let scopes = validate_scopes("harness rule", &spec.name, &spec.scopes)?;
            let (open_re, close_res) = compile_tag_pair(&spec.name, &spec.tags)?;
            Ok(CompiledHarnessRule::RecursiveContainerXml(Box::new(
                CompiledRecursiveContainerXml {
                    name: spec.name.clone(),
                    scopes,
                    open_re,
                    close_res,
                    remainder_category: spec.remainder_category,
                    remainder_title: spec.remainder_title.clone(),
                    remainder_badge: spec.remainder_badge.clone(),
                    harness: resolve_harness(spec.harness.as_deref(), pack_harness),
                },
            )))
        }
        HarnessRuleTemplate::PrefixHeaderFiles(spec) => {
            compile_prefix_header_files(spec, pack_harness)
        }
        HarnessRuleTemplate::XmlSectionBlock(spec) => compile_xml_section_block(spec, pack_harness),
        HarnessRuleTemplate::XmlPathBlock(spec) => {
            validate_non_empty_ident("harness rule", &spec.name)?;
            let scopes = validate_scopes("harness rule", &spec.name, &spec.scopes)?;
            let (open_re, close_res) = compile_tag_pair(&spec.name, &spec.tags)?;
            let path_attr_re = compile_regex(&spec.name, &spec.path_attr_pattern)?;
            validate_min_capture_groups(&spec.name, "path_attr_pattern", &path_attr_re, 1)?;
            Ok(CompiledHarnessRule::XmlPathBlock(Box::new(
                CompiledXmlPathBlock {
                    name: spec.name.clone(),
                    scopes,
                    open_re,
                    close_res,
                    path_attr_re,
                    default_badge: spec.default_badge.clone(),
                    default_subtitle: spec.default_subtitle.clone(),
                    harness: resolve_harness(spec.harness.as_deref(), pack_harness),
                },
            )))
        }
        HarnessRuleTemplate::LeadParagraphBlock(spec) => {
            validate_non_empty_ident("harness rule", &spec.name)?;
            let scopes = validate_scopes("harness rule", &spec.name, &spec.scopes)?;
            Ok(CompiledHarnessRule::LeadParagraphBlock(Box::new(
                CompiledLeadParagraphBlock {
                    name: spec.name.clone(),
                    scopes,
                    lead_re: compile_regex(&spec.name, &spec.lead_pattern)?,
                    category: spec.category,
                    title: spec.title.clone(),
                    subtitle: spec.subtitle.clone(),
                    badge: spec.badge.clone(),
                    skip_leading_blank: spec.skip_leading_blank,
                    harness: resolve_harness(spec.harness.as_deref(), pack_harness),
                },
            )))
        }
        HarnessRuleTemplate::MarkdownSectionBlock(spec) => {
            validate_non_empty_ident("harness rule", &spec.name)?;
            let scopes = validate_scopes("harness rule", &spec.name, &spec.scopes)?;
            if spec.section_patterns.is_empty() {
                return Err(SpoliaError::InvalidConfig(format!(
                    "harness rule '{}' requires at least one section pattern",
                    spec.name
                )));
            }
            if spec.section_harnesses.len() > spec.section_patterns.len() {
                return Err(SpoliaError::InvalidConfig(format!(
                    "harness rule '{}' has {} section_harnesses exceeding {} section_patterns",
                    spec.name,
                    spec.section_harnesses.len(),
                    spec.section_patterns.len()
                )));
            }
            let rule_harness = resolve_harness(spec.harness.as_deref(), pack_harness);
            let mut sections = Vec::with_capacity(spec.section_patterns.len());
            for (idx, (lvl, pat)) in spec.section_patterns.iter().enumerate() {
                validate_heading_level(&spec.name, "section_patterns", *lvl)?;
                let sec_harness = spec
                    .section_harnesses
                    .get(idx)
                    .and_then(|opt| opt.as_deref());
                sections.push((
                    *lvl,
                    compile_anchored_start(&spec.name, pat)?,
                    resolve_harness(sec_harness, rule_harness.as_deref()),
                ));
            }
            Ok(CompiledHarnessRule::MarkdownSectionBlock(Box::new(
                CompiledMarkdownSectionBlock {
                    name: spec.name.clone(),
                    scopes,
                    sections,
                    category: spec.category,
                    title: spec.title.clone(),
                    subtitle: spec.subtitle.clone(),
                    badge: spec.badge.clone(),
                    harness: rule_harness,
                },
            )))
        }
        HarnessRuleTemplate::PreambleBeforeMarker(spec) => {
            validate_non_empty_ident("harness rule", &spec.name)?;
            let scopes = validate_scopes("harness rule", &spec.name, &spec.scopes)?;
            Ok(CompiledHarnessRule::PreambleBeforeMarker(Box::new(
                CompiledPreambleBeforeMarker {
                    name: spec.name.clone(),
                    scopes,
                    delimiter_re: compile_regex(&spec.name, &spec.delimiter_pattern)?,
                    require_prefix_re: spec
                        .require_prefix_pattern
                        .as_deref()
                        .map(|pat| compile_regex(&spec.name, pat))
                        .transpose()?,
                    category: spec.category,
                    title: spec.title.clone(),
                    subtitle: spec.subtitle.clone(),
                    badge: spec.badge.clone(),
                    use_fallback_subtitle: spec.use_fallback_subtitle,
                    harness: resolve_harness(spec.harness.as_deref(), pack_harness),
                },
            )))
        }
    }
}

pub(crate) fn compile_dynamic_boundary(
    spec: &DynamicBoundaryTemplate,
    pack_harness: Option<&str>,
) -> Result<CompiledDynamicBoundary, SpoliaError> {
    validate_non_empty_ident("dynamic boundary", &spec.name)?;
    let scopes = validate_scopes("dynamic boundary", &spec.name, &spec.scopes)?;
    validate_heading_level(&spec.name, "level", spec.level)?;
    Ok(CompiledDynamicBoundary {
        name: spec.name.clone(),
        scopes,
        level: spec.level,
        heading_re: compile_anchored_start(&spec.name, &spec.heading_pattern)?,
        title: spec.title.clone(),
        subtitle: spec.subtitle.clone(),
        badge: spec.badge.clone(),
        harness: resolve_harness(spec.harness.as_deref(), pack_harness),
    })
}
