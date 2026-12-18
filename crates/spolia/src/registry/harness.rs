//! Compiled linear-time harness rules and immutable [`HarnessRegistry`].
//!
//! Compiles declarative `HarnessPack` definitions into immutable linear-time regex sets for generic execution.

use std::sync::Arc;

use regex::Regex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::SpoliaError;
use crate::registry::harness_compile::{
    compile_dynamic_boundary, compile_rule_template, validate_disabled_rule_names,
    validate_non_empty_ident,
};
use crate::registry::harness_templates::{
    HarnessPack, PathExtractMode, RuleScope, ScopeSet, validate_pack_major_version,
};
use crate::types::ContextCategory;

/// Compiled linear-time single-line prefix anchor.
#[derive(Debug, Clone)]
pub struct CompiledPrefixAnchor {
    /// Anchor identifier.
    pub name: String,
    /// Eligible scopes for this anchor.
    pub scopes: ScopeSet,
    /// Compiled unanchored anchor regex.
    pub anchor_re: Regex,
    /// Capture-group extraction mode.
    pub path_mode: PathExtractMode,
    /// Optional compiled enclosed body regex.
    pub enclosed_body_re: Option<Regex>,
    /// Optional compiled closing delimiter regex.
    pub closing_line_re: Option<Regex>,
    /// Optional category override.
    pub force_category: Option<ContextCategory>,
    /// Optional badge override.
    pub force_badge: Option<String>,
    /// Optional high-confidence agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled heading file container rule.
#[derive(Debug, Clone)]
pub struct CompiledHeadingFileContainer {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// Container heading level.
    pub container_level: usize,
    /// Start-anchored container heading regex.
    pub heading_re: Regex,
    /// Child file heading level.
    pub child_level: usize,
    /// Start-anchored stop heading matchers.
    pub stop_headings: Vec<(usize, Regex)>,
    /// Unanchored stop marker regexes.
    pub stop_markers: Vec<Regex>,
    /// Default badge.
    pub default_badge: String,
    /// Default subtitle.
    pub default_subtitle: Option<String>,
    /// Whether to consume empty preamble heading.
    pub consume_empty_preamble: bool,
    /// Optional high-confidence agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled recursive XML container rule.
#[derive(Debug, Clone)]
pub struct CompiledRecursiveContainerXml {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// Compiled open tag regex.
    pub open_re: Regex,
    /// Lowercase tag name to compiled close tag regex map.
    pub close_res: FxHashMap<String, Regex>,
    /// Category for unclaimed remainder text.
    pub remainder_category: ContextCategory,
    /// Title for unclaimed remainder text.
    pub remainder_title: String,
    /// Badge for unclaimed remainder text.
    pub remainder_badge: String,
    /// Optional high-confidence agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled prefix-header file group rule.
#[derive(Debug, Clone)]
pub struct CompiledPrefixHeaderFiles {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// Compiled anchors.
    pub anchors: Vec<CompiledPrefixAnchor>,
    /// Unanchored stop marker regexes.
    pub stop_markers: Vec<Regex>,
    /// Default badge.
    pub default_badge: String,
    /// Default subtitle.
    pub default_subtitle: Option<String>,
    /// Optional default agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled paired XML semantic section rule.
#[derive(Debug, Clone)]
pub struct CompiledXmlSectionBlock {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// Compiled open tag regex.
    pub open_re: Regex,
    /// Lowercase tag name to compiled close tag regex map.
    pub close_res: FxHashMap<String, Regex>,
    /// Target category.
    pub category: ContextCategory,
    /// Target badge.
    pub badge: String,
    /// Default title override.
    pub default_title: Option<String>,
    /// Default subtitle.
    pub default_subtitle: Option<String>,
    /// Inherit fallback subtitle flag.
    pub use_fallback_subtitle: bool,
    /// Include outer XML tags flag.
    pub include_outer_tags: bool,
    /// Optional open-tag attribute title regex.
    pub title_attr_re: Option<Regex>,
    /// Optional inner-body title regex.
    pub inner_title_re: Option<Regex>,
    /// Optional start-anchored preceding paragraph absorption regex.
    pub absorb_lead_paragraph_re: Option<Regex>,
    /// Optional start-anchored preceding heading absorption regex.
    pub absorb_heading_re: Option<Regex>,
    /// Max byte distance for heading absorption.
    pub max_heading_distance: usize,
    /// Optional default agent harness identifier.
    pub harness: Option<String>,
    /// Lowercased XML tag to agent harness override map.
    pub tag_harnesses: FxHashMap<String, String>,
    /// Optional agent harness override applied when `absorb_lead_paragraph_re` matches.
    pub lead_absorb_harness: Option<String>,
    /// Lowercased XML tag names whose matched chunks count as context compaction archives.
    pub compaction_tags: FxHashSet<String>,
}

/// Compiled paired XML path block rule.
#[derive(Debug, Clone)]
pub struct CompiledXmlPathBlock {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// Compiled open tag regex.
    pub open_re: Regex,
    /// Lowercase tag name to compiled close tag regex map.
    pub close_res: FxHashMap<String, Regex>,
    /// Attribute path extraction regex.
    pub path_attr_re: Regex,
    /// Default badge.
    pub default_badge: String,
    /// Default subtitle.
    pub default_subtitle: Option<String>,
    /// Optional high-confidence agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled lead-paragraph block rule.
#[derive(Debug, Clone)]
pub struct CompiledLeadParagraphBlock {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// Unanchored lead-line regex.
    pub lead_re: Regex,
    /// Target category.
    pub category: ContextCategory,
    /// Block title.
    pub title: String,
    /// Optional block subtitle.
    pub subtitle: Option<String>,
    /// Block badge.
    pub badge: String,
    /// Skip newlines right after the lead match flag.
    pub skip_leading_blank: bool,
    /// Optional high-confidence agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled Markdown section block rule.
#[derive(Debug, Clone)]
pub struct CompiledMarkdownSectionBlock {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// `(level, start-anchored regex, optional section harness)` triples.
    pub sections: Vec<(usize, Regex, Option<String>)>,
    /// Target category.
    pub category: ContextCategory,
    /// Fixed title override (`None` uses heading title).
    pub title: Option<String>,
    /// Optional subtitle.
    pub subtitle: Option<String>,
    /// Badge.
    pub badge: String,
    /// Optional default agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled preamble-before-marker rule.
#[derive(Debug, Clone)]
pub struct CompiledPreambleBeforeMarker {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// Unanchored delimiter regex.
    pub delimiter_re: Regex,
    /// Optional unanchored prefix guard regex.
    pub require_prefix_re: Option<Regex>,
    /// Category for extracted preamble.
    pub category: ContextCategory,
    /// Title for extracted preamble.
    pub title: String,
    /// Default subtitle.
    pub subtitle: Option<String>,
    /// Badge.
    pub badge: String,
    /// Inherit fallback subtitle flag.
    pub use_fallback_subtitle: bool,
    /// Optional high-confidence agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled dynamic runtime boundary rule.
#[derive(Debug, Clone)]
pub struct CompiledDynamicBoundary {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: ScopeSet,
    /// Heading level.
    pub level: usize,
    /// Start-anchored boundary heading regex.
    pub heading_re: Regex,
    /// Dynamic block title.
    pub title: String,
    /// Optional dynamic block subtitle.
    pub subtitle: Option<String>,
    /// Dynamic block badge.
    pub badge: String,
    /// Optional high-confidence agent harness identifier.
    pub harness: Option<String>,
}

/// Compiled executable harness rule ready for the generic splitter engine.
#[derive(Debug, Clone)]
pub enum CompiledHarnessRule {
    /// Compiled heading container rule.
    HeadingFileContainer(Box<CompiledHeadingFileContainer>),
    /// Compiled recursive XML wrapper rule.
    RecursiveContainerXml(Box<CompiledRecursiveContainerXml>),
    /// Compiled prefix-header file group rule.
    PrefixHeaderFiles(Box<CompiledPrefixHeaderFiles>),
    /// Compiled paired XML semantic block rule.
    XmlSectionBlock(Box<CompiledXmlSectionBlock>),
    /// Compiled paired XML path block rule.
    XmlPathBlock(Box<CompiledXmlPathBlock>),
    /// Compiled lead-paragraph block rule.
    LeadParagraphBlock(Box<CompiledLeadParagraphBlock>),
    /// Compiled Markdown section block rule.
    MarkdownSectionBlock(Box<CompiledMarkdownSectionBlock>),
    /// Compiled preamble-before-marker rule.
    PreambleBeforeMarker(Box<CompiledPreambleBeforeMarker>),
}

impl CompiledHarnessRule {
    /// Returns the rule identifier.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::HeadingFileContainer(r) => &r.name,
            Self::RecursiveContainerXml(r) => &r.name,
            Self::PrefixHeaderFiles(r) => &r.name,
            Self::XmlSectionBlock(r) => &r.name,
            Self::XmlPathBlock(r) => &r.name,
            Self::LeadParagraphBlock(r) => &r.name,
            Self::MarkdownSectionBlock(r) => &r.name,
            Self::PreambleBeforeMarker(r) => &r.name,
        }
    }

    /// Returns the eligible scope bitset for this rule.
    #[must_use]
    pub fn scopes(&self) -> ScopeSet {
        match self {
            Self::HeadingFileContainer(r) => r.scopes,
            Self::RecursiveContainerXml(r) => r.scopes,
            Self::PrefixHeaderFiles(r) => r.scopes,
            Self::XmlSectionBlock(r) => r.scopes,
            Self::XmlPathBlock(r) => r.scopes,
            Self::LeadParagraphBlock(r) => r.scopes,
            Self::MarkdownSectionBlock(r) => r.scopes,
            Self::PreambleBeforeMarker(r) => r.scopes,
        }
    }
}

/// Immutable `Arc`-backed registry of compiled harness splitting rules and dynamic boundaries.
#[derive(Debug, Clone)]
pub struct HarnessRegistry {
    rules: Arc<[CompiledHarnessRule]>,
    dynamic_boundaries: Arc<[CompiledDynamicBoundary]>,
    active_scopes: ScopeSet,
}

impl Default for HarnessRegistry {
    fn default() -> Self {
        Self::empty()
    }
}

impl HarnessRegistry {
    fn from_parts(
        rules: Vec<CompiledHarnessRule>,
        dynamic_boundaries: Vec<CompiledDynamicBoundary>,
    ) -> Self {
        let mut active_scopes = ScopeSet::EMPTY;
        for rule in &rules {
            active_scopes = active_scopes.union(rule.scopes());
        }
        for boundary in &dynamic_boundaries {
            active_scopes = active_scopes.union(boundary.scopes);
        }
        Self {
            rules: Arc::from(rules),
            dynamic_boundaries: Arc::from(dynamic_boundaries),
            active_scopes,
        }
    }

    /// Creates an empty harness registry with zero rules.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            rules: Arc::from([]),
            dynamic_boundaries: Arc::from([]),
            active_scopes: ScopeSet::EMPTY,
        }
    }

    /// Returns true when neither rules nor dynamic boundaries are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty() && self.dynamic_boundaries.is_empty()
    }

    /// Returns the union of scopes covered by registered rules and dynamic boundaries.
    #[must_use]
    pub const fn active_scopes(&self) -> ScopeSet {
        self.active_scopes
    }

    /// Returns true if any registered rule or dynamic boundary is eligible in `scope`.
    #[must_use]
    pub const fn has_rules_for_scope(&self, scope: RuleScope) -> bool {
        self.active_scopes.contains(scope)
    }
}

/// Ordered builder registration action applied while constructing a [`HarnessRegistry`].
pub(crate) enum HarnessRegistration {
    Append(HarnessPack),
    Prepend(HarnessPack),
    DisableRule(String),
}

fn compile_pack_parts(
    pack: &HarnessPack,
) -> Result<(Vec<CompiledHarnessRule>, Vec<CompiledDynamicBoundary>), SpoliaError> {
    validate_pack_major_version(&pack.version)?;
    validate_disabled_rule_names(&pack.disabled_rules)?;
    let pack_harness = pack.harness.as_deref();
    let mut rules = Vec::with_capacity(pack.rules.len());
    for template in &pack.rules {
        rules.push(compile_rule_template(template, pack_harness)?);
    }
    let mut boundaries = Vec::with_capacity(pack.dynamic_boundaries.len());
    for boundary in &pack.dynamic_boundaries {
        boundaries.push(compile_dynamic_boundary(boundary, pack_harness)?);
    }
    Ok((rules, boundaries))
}

impl HarnessRegistry {
    /// Compiles a [`HarnessPack`] into a standalone [`HarnessRegistry`].
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] or [`SpoliaError::InvalidHarnessRegex`] when validation or regex compilation fails.
    pub fn from_pack(pack: &HarnessPack) -> Result<Self, SpoliaError> {
        Self::empty().with_pack(pack)
    }

    /// Returns a new immutable [`HarnessRegistry`] with every rule, dynamic boundary, or prefix anchor
    /// matching `disabled_names` removed.
    #[must_use]
    pub fn without_rules<I, S>(&self, disabled_names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let disabled: FxHashSet<String> = disabled_names
            .into_iter()
            .map(|s| s.as_ref().to_string())
            .collect();
        if disabled.is_empty() {
            return self.clone();
        }
        let mut next_rules = Vec::with_capacity(self.rules.len());
        for rule in self.rules.iter() {
            if disabled.contains(rule.name()) {
                continue;
            }
            if let CompiledHarnessRule::PrefixHeaderFiles(pf) = rule {
                let kept_anchors: Vec<CompiledPrefixAnchor> = pf
                    .anchors
                    .iter()
                    .filter(|a| !disabled.contains(&a.name))
                    .cloned()
                    .collect();
                if kept_anchors.is_empty() {
                    continue;
                }
                if kept_anchors.len() != pf.anchors.len() {
                    let mut updated = (**pf).clone();
                    updated.scopes = kept_anchors
                        .iter()
                        .fold(ScopeSet::EMPTY, |acc, a| acc.union(a.scopes));
                    updated.anchors = kept_anchors;
                    next_rules.push(CompiledHarnessRule::PrefixHeaderFiles(Box::new(updated)));
                    continue;
                }
            }
            next_rules.push(rule.clone());
        }
        let next_boundaries: Vec<CompiledDynamicBoundary> = self
            .dynamic_boundaries
            .iter()
            .filter(|b| !disabled.contains(&b.name))
            .cloned()
            .collect();
        Self::from_parts(next_rules, next_boundaries)
    }

    /// Returns a new immutable [`HarnessRegistry`] applying `pack.disabled_rules` to existing entries
    /// and appending `pack`'s compiled rules and dynamic boundaries in order.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] when `pack.version` or semantic fields are invalid, or
    /// [`SpoliaError::InvalidHarnessRegex`] if any pattern in `pack` fails regex compilation.
    pub fn with_pack(&self, pack: &HarnessPack) -> Result<Self, SpoliaError> {
        let (compiled_rules, compiled_boundaries) = compile_pack_parts(pack)?;
        let base = self.without_rules(&pack.disabled_rules);
        let mut next_rules = Vec::with_capacity(base.rules.len() + compiled_rules.len());
        next_rules.extend(base.rules.iter().cloned());
        next_rules.extend(compiled_rules);

        let mut next_boundaries =
            Vec::with_capacity(base.dynamic_boundaries.len() + compiled_boundaries.len());
        next_boundaries.extend(base.dynamic_boundaries.iter().cloned());
        next_boundaries.extend(compiled_boundaries);
        Ok(Self::from_parts(next_rules, next_boundaries))
    }

    /// Parses JSON into a [`HarnessPack`] and returns a new registry with it appended.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidHarnessJson`], [`SpoliaError::InvalidConfig`], or [`SpoliaError::InvalidHarnessRegex`].
    pub fn with_pack_json(&self, json: &str) -> Result<Self, SpoliaError> {
        let pack = HarnessPack::from_json_str(json)?;
        self.with_pack(&pack)
    }

    /// Returns a new immutable [`HarnessRegistry`] applying `pack.disabled_rules` to existing entries
    /// and prepending `pack`'s compiled rules and dynamic boundaries ahead of existing rules.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] when `pack.version` or semantic fields are invalid, or
    /// [`SpoliaError::InvalidHarnessRegex`] if any pattern in `pack` fails regex compilation.
    pub fn prepend_pack(&self, pack: &HarnessPack) -> Result<Self, SpoliaError> {
        let (compiled_rules, compiled_boundaries) = compile_pack_parts(pack)?;
        let tail = self.without_rules(&pack.disabled_rules);
        let mut next_rules = Vec::with_capacity(compiled_rules.len() + tail.rules.len());
        next_rules.extend(compiled_rules);
        next_rules.extend(tail.rules.iter().cloned());

        let mut next_boundaries =
            Vec::with_capacity(compiled_boundaries.len() + tail.dynamic_boundaries.len());
        next_boundaries.extend(compiled_boundaries);
        next_boundaries.extend(tail.dynamic_boundaries.iter().cloned());
        Ok(Self::from_parts(next_rules, next_boundaries))
    }

    /// Parses JSON into a [`HarnessPack`] and returns a new registry with it prepended ahead of existing rules.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidHarnessJson`], [`SpoliaError::InvalidConfig`], or [`SpoliaError::InvalidHarnessRegex`].
    pub fn prepend_pack_json(&self, json: &str) -> Result<Self, SpoliaError> {
        let pack = HarnessPack::from_json_str(json)?;
        self.prepend_pack(&pack)
    }

    pub(crate) fn apply_registrations(
        mut main_reg: Self,
        ops: Vec<HarnessRegistration>,
    ) -> Result<Self, SpoliaError> {
        let mut prepended = Self::empty();
        for op in ops {
            match op {
                HarnessRegistration::Prepend(pack) => {
                    validate_disabled_rule_names(&pack.disabled_rules)?;
                    main_reg = main_reg.without_rules(&pack.disabled_rules);
                    prepended = prepended.with_pack(&pack)?;
                }
                HarnessRegistration::Append(pack) => {
                    validate_disabled_rule_names(&pack.disabled_rules)?;
                    prepended = prepended.without_rules(&pack.disabled_rules);
                    main_reg = main_reg.with_pack(&pack)?;
                }
                HarnessRegistration::DisableRule(name) => {
                    validate_non_empty_ident("disabled harness rule", &name)?;
                    prepended = prepended.without_rules([name.as_str()]);
                    main_reg = main_reg.without_rules([name.as_str()]);
                }
            }
        }
        if prepended.is_empty() {
            return Ok(main_reg);
        }
        let mut rules = Vec::with_capacity(prepended.rules.len() + main_reg.rules.len());
        rules.extend(prepended.rules.iter().cloned());
        rules.extend(main_reg.rules.iter().cloned());
        let mut boundaries = Vec::with_capacity(
            prepended.dynamic_boundaries.len() + main_reg.dynamic_boundaries.len(),
        );
        boundaries.extend(prepended.dynamic_boundaries.iter().cloned());
        boundaries.extend(main_reg.dynamic_boundaries.iter().cloned());
        Ok(Self::from_parts(rules, boundaries))
    }

    /// Returns the ordered compiled rules slice.
    #[must_use]
    pub fn rules(&self) -> &[CompiledHarnessRule] {
        &self.rules
    }

    /// Returns the ordered compiled dynamic boundaries slice.
    #[must_use]
    pub fn dynamic_boundaries(&self) -> &[CompiledDynamicBoundary] {
        &self.dynamic_boundaries
    }
}
