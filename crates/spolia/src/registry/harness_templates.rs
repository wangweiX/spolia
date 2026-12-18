//! Serde-serializable declarative harness rule templates and [`HarnessPack`] bundles.
//!
//! Pure serde data models decoupled from regex compilation so custom rule packs load directly from JSON.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::SpoliaError;
use crate::types::{ContextCategory, badge};

/// Scope in which a harness rule is eligible to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleScope {
    /// Top-level `system` / `developer` messages.
    System,
    /// Top-level `user` messages.
    User,
    /// Inside a recursively unwrapped container XML tag.
    Nested,
}

/// Compact bitset of [`RuleScope`] values (`Copy`, 1 byte).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopeSet(u8);

impl ScopeSet {
    /// Matches no scopes.
    pub const EMPTY: Self = Self(0);
    /// Matches `system`, `user`, and `nested`.
    pub const ALL: Self = Self(0b111);
    /// Matches `system` and `nested`.
    pub const SYSTEM_AND_NESTED: Self = Self(0b101);
    /// Matches `user` and `nested`.
    pub const USER_AND_NESTED: Self = Self(0b110);
    /// Matches `system` and `user`.
    pub const OUTER: Self = Self(0b011);
    /// Matches `system` only.
    pub const SYSTEM_ONLY: Self = Self(0b001);
    /// Matches `user` only.
    pub const USER_ONLY: Self = Self(0b010);

    /// Builds a [`ScopeSet`] from a slice of [`RuleScope`] entries.
    #[must_use]
    pub fn from_scopes(scopes: &[RuleScope]) -> Self {
        let mut bits = 0u8;
        for &scope in scopes {
            bits |= Self::mask(scope);
        }
        Self(bits)
    }

    /// Returns true if this set contains `scope`.
    #[must_use]
    pub const fn contains(self, scope: RuleScope) -> bool {
        (self.0 & Self::mask(scope)) != 0
    }

    /// Returns true if this set contains no scopes.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the union of two scope bitsets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn mask(scope: RuleScope) -> u8 {
        match scope {
            RuleScope::System => 0b001,
            RuleScope::User => 0b010,
            RuleScope::Nested => 0b100,
        }
    }
}

/// How a prefix-header anchor regex extracts the file path from capture groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathExtractMode {
    /// Use capture group 1 as the complete path.
    #[default]
    Group1,
    /// Combine capture group 2 (directory) and capture group 1 (filename).
    DirGroup2FileGroup1,
}

/// Declarative single-line file header anchor template inside a [`PrefixHeaderFilesTemplate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixAnchorTemplate {
    /// Anchor identifier.
    pub name: String,
    /// Optional eligible scopes override for this anchor (inherits parent rule `scopes` when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scopes: Option<Vec<RuleScope>>,
    /// Regex matching the header line and capturing the file path.
    pub pattern: String,
    /// Path extraction capture-group layout.
    #[serde(default)]
    pub path_mode: PathExtractMode,
    /// Optional regex bounding an explicitly enclosed body right after the header line.
    #[serde(default)]
    pub enclosed_body_pattern: Option<String>,
    /// Optional regex matching an explicit closing delimiter line.
    #[serde(default)]
    pub closing_line_pattern: Option<String>,
    /// Optional category override (e.g. `skill`).
    #[serde(default)]
    pub force_category: Option<ContextCategory>,
    /// Optional badge override (e.g. `skills`).
    #[serde(default)]
    pub force_badge: Option<String>,
    /// Optional high-confidence agent harness override for this anchor.
    #[serde(default)]
    pub harness: Option<String>,
}

/// Declarative template for a Markdown heading container splitting child file headings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadingFileContainerTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// Parent heading level (`1..=3`).
    pub container_level: usize,
    /// Start-anchored regex matching the container heading line.
    pub heading_pattern: String,
    /// Child file heading level (`1..=3`).
    pub child_level: usize,
    /// `(level, regex)` headings that terminate the container block.
    #[serde(default)]
    pub stop_heading_patterns: Vec<(usize, String)>,
    /// Unanchored marker patterns that terminate the container block.
    #[serde(default)]
    pub stop_marker_patterns: Vec<String>,
    /// Default badge for extracted file spans.
    #[serde(default = "default_context_badge")]
    pub default_badge: String,
    /// Default subtitle when a file path has no directory component.
    #[serde(default)]
    pub default_subtitle: Option<String>,
    /// Consumes the container heading line when no non-empty preamble precedes the first file.
    #[serde(default = "default_true")]
    pub consume_empty_preamble: bool,
    /// Optional high-confidence agent harness identifier attributed to matched spans.
    #[serde(default)]
    pub harness: Option<String>,
}

/// Declarative template for a recursive XML container tag unwrapped in `Nested` scope.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecursiveContainerXmlTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// Paired XML tag names to unwrap.
    pub tags: Vec<String>,
    /// Category for unclaimed remainder text inside the wrapper.
    #[serde(default = "default_system_category")]
    pub remainder_category: ContextCategory,
    /// Title for unclaimed remainder text.
    pub remainder_title: String,
    /// Badge for unclaimed remainder text.
    #[serde(default = "default_reminder_badge")]
    pub remainder_badge: String,
    /// Optional high-confidence agent harness identifier attributed to this container.
    #[serde(default)]
    pub harness: Option<String>,
}

/// Declarative template for single-line prefix-anchored file sections.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixHeaderFilesTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// Prefix anchor specifications evaluated together and mutually bounded.
    pub anchors: Vec<PrefixAnchorTemplate>,
    /// Marker patterns that terminate any anchor body.
    #[serde(default)]
    pub stop_marker_patterns: Vec<String>,
    /// Default badge for extracted spans.
    #[serde(default = "default_context_badge")]
    pub default_badge: String,
    /// Default subtitle when no directory component exists.
    #[serde(default)]
    pub default_subtitle: Option<String>,
    /// Optional default agent harness identifier inherited by anchors without overrides.
    #[serde(default)]
    pub harness: Option<String>,
}

/// Declarative template for paired XML semantic section blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XmlSectionBlockTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// Paired XML tag names.
    pub tags: Vec<String>,
    /// Target category for extracted blocks.
    pub category: ContextCategory,
    /// Badge for extracted blocks.
    pub badge: String,
    /// Default title when neither attribute nor inner title matches (falls back to tag name if `None`).
    #[serde(default)]
    pub default_title: Option<String>,
    /// Default subtitle when `use_fallback_subtitle` is false.
    #[serde(default)]
    pub default_subtitle: Option<String>,
    /// When true, inherits the enclosing message fallback subtitle.
    #[serde(default)]
    pub use_fallback_subtitle: bool,
    /// When true, retains outer XML tags in extracted content; otherwise uses inner body only.
    #[serde(default = "default_true")]
    pub include_outer_tags: bool,
    /// Optional regex extracting title from open-tag attributes.
    #[serde(default)]
    pub title_attr_pattern: Option<String>,
    /// Optional regex extracting title from inner body text.
    #[serde(default)]
    pub inner_title_pattern: Option<String>,
    /// Optional start-anchored regex absorbing an immediately preceding lead paragraph.
    #[serde(default)]
    pub absorb_lead_paragraph_pattern: Option<String>,
    /// Optional start-anchored regex absorbing a preceding heading within `max_heading_distance`.
    #[serde(default)]
    pub absorb_heading_pattern: Option<String>,
    /// Maximum byte distance for heading absorption.
    #[serde(default = "default_max_heading_distance")]
    pub max_heading_distance: usize,
    /// Optional default agent harness identifier for matched blocks.
    #[serde(default)]
    pub harness: Option<String>,
    /// Optional per-tag lowercased agent harness overrides (takes precedence over `harness`).
    #[serde(default)]
    pub tag_harnesses: BTreeMap<String, String>,
    /// Optional agent harness override applied when `absorb_lead_paragraph_pattern` matches.
    #[serde(default)]
    pub lead_absorb_harness: Option<String>,
    /// Optional paired XML tag names (from `tags`) whose matched chunks mark `is_compaction = true`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compaction_tags: Vec<String>,
}

/// Declarative template for paired XML blocks carrying a file path attribute.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XmlPathBlockTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// Paired XML tag names.
    pub tags: Vec<String>,
    /// Regex extracting the file path from open-tag attributes.
    pub path_attr_pattern: String,
    /// Default badge for extracted file spans.
    #[serde(default = "default_file_badge")]
    pub default_badge: String,
    /// Default subtitle when the path has no directory component.
    #[serde(default)]
    pub default_subtitle: Option<String>,
    /// Optional high-confidence agent harness identifier attributed to matched blocks.
    #[serde(default)]
    pub harness: Option<String>,
}

/// Declarative template for lead-line paragraph blocks bounded by the next blank line.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeadParagraphBlockTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// Unanchored regex matching the lead line.
    pub lead_pattern: String,
    /// Target category.
    pub category: ContextCategory,
    /// Extracted span title.
    pub title: String,
    /// Optional extracted span subtitle.
    #[serde(default)]
    pub subtitle: Option<String>,
    /// Badge for extracted spans.
    pub badge: String,
    /// When true, skips newlines immediately after the lead line before searching for a blank line.
    #[serde(default = "default_true")]
    pub skip_leading_blank: bool,
    /// Optional high-confidence agent harness identifier attributed to matched blocks.
    #[serde(default)]
    pub harness: Option<String>,
}

/// Declarative template for Markdown heading sections bounded by the next peer/higher heading.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkdownSectionBlockTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// `(level, regex)` pairs matched against Markdown headings.
    pub section_patterns: Vec<(usize, String)>,
    /// Target category.
    pub category: ContextCategory,
    /// Fixed title override (`None` uses the matched heading text).
    #[serde(default)]
    pub title: Option<String>,
    /// Optional subtitle.
    #[serde(default)]
    pub subtitle: Option<String>,
    /// Badge for extracted spans.
    #[serde(default = "default_skills_badge")]
    pub badge: String,
    /// Optional default agent harness identifier for matched sections.
    #[serde(default)]
    pub harness: Option<String>,
    /// Optional per-section agent harness overrides indexed parallel to `section_patterns`.
    #[serde(default)]
    pub section_harnesses: Vec<Option<String>>,
}

/// Declarative template for isolating a harness preamble appearing before a turn delimiter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreambleBeforeMarkerTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// Delimiter regex separating preamble from real user message text.
    pub delimiter_pattern: String,
    /// Optional prefix guard pattern required before the delimiter.
    #[serde(default)]
    pub require_prefix_pattern: Option<String>,
    /// Category for unclaimed preamble text.
    #[serde(default = "default_system_category")]
    pub category: ContextCategory,
    /// Title for extracted preamble.
    pub title: String,
    /// Default subtitle when `use_fallback_subtitle` is false.
    #[serde(default)]
    pub subtitle: Option<String>,
    /// Badge for extracted preamble.
    #[serde(default = "default_harness_badge")]
    pub badge: String,
    /// When true, inherits the enclosing message fallback subtitle.
    #[serde(default = "default_true")]
    pub use_fallback_subtitle: bool,
    /// Optional high-confidence agent harness identifier attributed to matched preambles.
    #[serde(default)]
    pub harness: Option<String>,
}

/// Declarative template for isolating dynamic runtime context trailing a boundary heading.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicBoundaryTemplate {
    /// Rule name.
    pub name: String,
    /// Eligible scopes.
    pub scopes: Vec<RuleScope>,
    /// Heading level (`1..=3`).
    pub level: usize,
    /// Start-anchored regex matching the boundary heading line.
    pub heading_pattern: String,
    /// Title for the dynamic trailing block.
    pub title: String,
    /// Optional subtitle for the dynamic trailing block.
    #[serde(default = "default_dynamic_subtitle")]
    pub subtitle: Option<String>,
    /// Badge for the dynamic trailing block.
    #[serde(default = "default_dynamic_badge")]
    pub badge: String,
    /// Optional high-confidence agent harness identifier attributed to this boundary.
    #[serde(default)]
    pub harness: Option<String>,
}

/// Tagged declarative enum representing all 8 composable harness splitting primitives.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HarnessRuleTemplate {
    /// Markdown heading container splitting child file headings.
    HeadingFileContainer(Box<HeadingFileContainerTemplate>),
    /// Recursive XML container tag unwrapped in `Nested` scope.
    RecursiveContainerXml(Box<RecursiveContainerXmlTemplate>),
    /// Single-line prefix-header file anchors.
    PrefixHeaderFiles(Box<PrefixHeaderFilesTemplate>),
    /// Paired XML semantic section block.
    XmlSectionBlock(Box<XmlSectionBlockTemplate>),
    /// Paired XML file path block.
    XmlPathBlock(Box<XmlPathBlockTemplate>),
    /// Lead-paragraph block bounded by blank line.
    LeadParagraphBlock(Box<LeadParagraphBlockTemplate>),
    /// Markdown section block bounded by peer/higher heading.
    MarkdownSectionBlock(Box<MarkdownSectionBlockTemplate>),
    /// Preamble isolated before a turn delimiter marker.
    PreambleBeforeMarker(Box<PreambleBeforeMarkerTemplate>),
}

/// Named, versioned declarative bundle of harness rules and dynamic boundaries.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarnessPack {
    /// Human-readable pack identifier.
    pub name: String,
    /// Semantic version of the pack.
    #[serde(default = "default_pack_version")]
    pub version: String,
    /// Optional default agent harness identifier inherited by rules/boundaries without overrides.
    #[serde(default)]
    pub harness: Option<String>,
    /// Optional rule, dynamic-boundary, or prefix-anchor names disabled when this pack is applied.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disabled_rules: Vec<String>,
    /// Ordered harness rules executed sequentially.
    #[serde(default)]
    pub rules: Vec<HarnessRuleTemplate>,
    /// Ordered dynamic boundary rules.
    #[serde(default)]
    pub dynamic_boundaries: Vec<DynamicBoundaryTemplate>,
}

/// Validates that a [`HarnessPack::version`] string targets supported major schema version `1.x`.
pub(crate) fn validate_pack_major_version(version: &str) -> Result<(), SpoliaError> {
    let trimmed = version.trim();
    let major = trimmed.split('.').next().unwrap_or("");
    if major == "1" {
        Ok(())
    } else {
        Err(SpoliaError::InvalidConfig(format!(
            "unsupported HarnessPack version '{version}': expected major version 1.x"
        )))
    }
}

impl HarnessPack {
    /// Deserializes a declarative [`HarnessPack`] from JSON text, enforcing major version `1.x` and strict schema fields.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidConfig`] when `version` is outside major `1.x`, or
    /// [`SpoliaError::InvalidHarnessJson`] when JSON is malformed or contains unknown fields.
    pub fn from_json_str(json: &str) -> Result<Self, SpoliaError> {
        let raw_val: serde_json::Value = serde_json::from_str(json)?;
        if let Some(version) = raw_val
            .as_object()
            .and_then(|obj| obj.get("version"))
            .and_then(serde_json::Value::as_str)
        {
            validate_pack_major_version(version)?;
        }
        let pack: Self = serde_json::from_value(raw_val)?;
        validate_pack_major_version(&pack.version)?;
        Ok(pack)
    }

    /// Serializes this [`HarnessPack`] to pretty-printed JSON.
    ///
    /// # Errors
    /// Returns [`SpoliaError::InvalidHarnessJson`] on serialization failure.
    pub fn to_json_pretty(&self) -> Result<String, SpoliaError> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

const fn default_true() -> bool {
    true
}

const fn default_max_heading_distance() -> usize {
    1200
}

const fn default_system_category() -> ContextCategory {
    ContextCategory::System
}

fn default_context_badge() -> String {
    badge::CONTEXT.to_string()
}

fn default_reminder_badge() -> String {
    badge::REMINDER.to_string()
}

fn default_file_badge() -> String {
    badge::FILE.to_string()
}

fn default_skills_badge() -> String {
    badge::SKILLS.to_string()
}

fn default_harness_badge() -> String {
    badge::HARNESS.to_string()
}

fn default_dynamic_badge() -> String {
    badge::DYNAMIC.to_string()
}

fn default_dynamic_subtitle() -> Option<String> {
    Some("Dynamic Context".to_string())
}

fn default_pack_version() -> String {
    "1.0.0".to_string()
}
