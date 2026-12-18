//! Built-in 18-rule Agent Harness pack covering OpenClaw, Pi, Claude Code, Codex, OpenCode,
//! Qwen Code, AgentScope, LangGraph, Cline, Droid, and Alma in exact sequential evaluation order.
//!
//! Pure declarative data table isolating built-in agent-harness patterns from the generic splitter engine.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::locale::{Labels, Locale};
use crate::registry::harness::HarnessRegistry;
use crate::registry::harness_templates::{
    DynamicBoundaryTemplate, HarnessPack, HarnessRuleTemplate, HeadingFileContainerTemplate,
    LeadParagraphBlockTemplate, MarkdownSectionBlockTemplate, PathExtractMode,
    PreambleBeforeMarkerTemplate, PrefixAnchorTemplate, PrefixHeaderFilesTemplate,
    RecursiveContainerXmlTemplate, RuleScope, XmlPathBlockTemplate, XmlSectionBlockTemplate,
};
use crate::types::{ContextCategory, badge};

const PROJECT_CONTEXT_HEADING_PAT: &str =
    r"(?mi)^#[ \t]+(?:dynamic[ \t]+)?project[ \t]+context[ \t]*\r?$";
const DYNAMIC_PROJECT_CONTEXT_PAT: &str =
    r"(?mi)^#[ \t]+dynamic[ \t]+project[ \t]+context[ \t]*\r?$";
const OPENCLAW_TAIL_SECTION_PAT: &str = concat!(
    r"(?i)^##[ \t]+(?:Silent[ \t]+Replies|Heartbeats|Control[ \t]+UI[ \t]+Embed|",
    r"Messaging|Group[ \t]+Chat[ \t]+Context|Inbound[ \t]+Context(?:\b|[ \t]*\()|",
    r"Runtime|Reply[ \t]+Tags)\b"
);
const AGENTSCOPE_SKILL_PAT: &str = r"(?i)^#[ \t]+agent[ \t]+skills\b";
const LANGGRAPH_SKILL_PAT: &str = r"(?i)^##[ \t]+skills[ \t]+system\b";
const PI_SKILLS_LEAD_PAT: &str =
    r"(?m)^[ \t]*The following skills provide specialized instructions\b";
const CLAUDE_SKILLS_LIST_PAT: &str =
    r"(?m)^[ \t]*The following skills are available for use with the Skill tool:[ \t]*\r?$";

const PROJECT_CONTEXT_STOP_PATS: [&str; 5] = [
    PI_SKILLS_LEAD_PAT,
    CLAUDE_SKILLS_LIST_PAT,
    r"(?mi)^[ \t]*<(?:available_skills|skills|skills_instructions)\b",
    r"(?i)</system-reminder>",
    r"(?m)^Current date:[ \t]+",
];

static BUILTIN_REGISTRY_EN: OnceLock<HarnessRegistry> = OnceLock::new();
static BUILTIN_REGISTRY_ZH: OnceLock<HarnessRegistry> = OnceLock::new();

fn str_vec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn opt_str(s: &str) -> Option<String> {
    Some(s.to_string())
}

fn tag_harness_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

fn container_and_file_header_rules(labels: &Labels) -> Vec<HarnessRuleTemplate> {
    let all = vec![RuleScope::System, RuleScope::User, RuleScope::Nested];
    let system_and_nested = vec![RuleScope::System, RuleScope::Nested];
    let outer = vec![RuleScope::System, RuleScope::User];

    let mut prefix_stop_markers = str_vec(&PROJECT_CONTEXT_STOP_PATS);
    prefix_stop_markers.push(PROJECT_CONTEXT_HEADING_PAT.to_string());
    prefix_stop_markers.push(
        r"(?mi)^[ \t]*<(?:environment_context|environment_details|turn_aborted|user_shell_command)\b"
            .to_string(),
    );

    vec![
        // 1. OpenClaw # Project Context heading container
        HarnessRuleTemplate::HeadingFileContainer(Box::new(HeadingFileContainerTemplate {
            name: "openclaw_project_context".to_string(),
            scopes: system_and_nested.clone(),
            container_level: 1,
            heading_pattern: PROJECT_CONTEXT_HEADING_PAT.to_string(),
            child_level: 2,
            stop_heading_patterns: vec![
                (1, PROJECT_CONTEXT_HEADING_PAT.to_string()),
                (1, AGENTSCOPE_SKILL_PAT.to_string()),
                (2, LANGGRAPH_SKILL_PAT.to_string()),
                (2, OPENCLAW_TAIL_SECTION_PAT.to_string()),
            ],
            stop_marker_patterns: str_vec(&PROJECT_CONTEXT_STOP_PATS),
            default_badge: badge::CONTEXT.to_string(),
            default_subtitle: Some("Project Context".to_string()),
            consume_empty_preamble: true,
            harness: opt_str("openclaw"),
        })),
        // 2. <system-reminder> recursive container
        HarnessRuleTemplate::RecursiveContainerXml(Box::new(RecursiveContainerXmlTemplate {
            name: "system_reminder_wrapper".to_string(),
            scopes: outer.clone(),
            tags: str_vec(&["system-reminder"]),
            remainder_category: ContextCategory::System,
            remainder_title: labels.harness_system_reminder.to_string(),
            remainder_badge: badge::REMINDER.to_string(),
            harness: None,
        })),
        // 3. <user_instructions> recursive container
        HarnessRuleTemplate::RecursiveContainerXml(Box::new(RecursiveContainerXmlTemplate {
            name: "user_instructions_wrapper".to_string(),
            scopes: outer.clone(),
            tags: str_vec(&["user_instructions"]),
            remainder_category: ContextCategory::System,
            remainder_title: "user_instructions".to_string(),
            remainder_badge: badge::HARNESS.to_string(),
            harness: None,
        })),
        // 4. <system-notification> recursive container (Droid / agent notifications)
        HarnessRuleTemplate::RecursiveContainerXml(Box::new(RecursiveContainerXmlTemplate {
            name: "system_notification_wrapper".to_string(),
            scopes: outer,
            tags: str_vec(&["system-notification"]),
            remainder_category: ContextCategory::System,
            remainder_title: "system-notification".to_string(),
            remainder_badge: badge::HARNESS.to_string(),
            harness: opt_str("droid"),
        })),
        // 5. All 5 single-line instruction file prefix headers
        HarnessRuleTemplate::PrefixHeaderFiles(Box::new(PrefixHeaderFilesTemplate {
            name: "instruction_file_headers".to_string(),
            scopes: all,
            anchors: vec![
                PrefixAnchorTemplate {
                    name: "claude_contents_of".to_string(),
                    scopes: Some(system_and_nested.clone()),
                    pattern: r"(?m)^Contents of (\S[^\r\n]*?) \(([^()\r\n]*(?:\([^()\r\n]*\)[^()\r\n]*)*)\):[ \t]*\r?$"
                        .to_string(),
                    path_mode: PathExtractMode::Group1,
                    enclosed_body_pattern: None,
                    closing_line_pattern: None,
                    force_category: None,
                    force_badge: None,
                    harness: opt_str("claude_code"),
                },
                PrefixAnchorTemplate {
                    name: "opencode_instructions_from".to_string(),
                    scopes: Some(system_and_nested.clone()),
                    pattern: r"(?m)^Instructions from:[ \t]+(\S[^\r\n]*?)[ \t]*\r?$".to_string(),
                    path_mode: PathExtractMode::Group1,
                    enclosed_body_pattern: None,
                    closing_line_pattern: None,
                    force_category: None,
                    force_badge: None,
                    harness: opt_str("opencode"),
                },
                PrefixAnchorTemplate {
                    name: "codex_agents_for".to_string(),
                    scopes: None,
                    pattern: r"(?m)^#[ \t]+(\S+\.md)[ \t]+instructions[ \t]+for[ \t]+(\S[^\r\n]*?)[ \t]*\r?$"
                        .to_string(),
                    path_mode: PathExtractMode::DirGroup2FileGroup1,
                    enclosed_body_pattern: Some(r"(?is)<INSTRUCTIONS>.*?</INSTRUCTIONS>".to_string()),
                    closing_line_pattern: None,
                    force_category: None,
                    force_badge: None,
                    harness: opt_str("codex"),
                },
                PrefixAnchorTemplate {
                    name: "qwen_gemini_context_from".to_string(),
                    scopes: None,
                    pattern: r"(?m)^---[ \t]+Context from:[ \t]+(\S[^\r\n]*?)[ \t]+---[ \t]*\r?$"
                        .to_string(),
                    path_mode: PathExtractMode::Group1,
                    enclosed_body_pattern: None,
                    closing_line_pattern: Some(
                        r"(?m)^---[ \t]+End of Context from:[ \t]+\S[^\r\n]*?[ \t]+---[ \t]*\r?\n?"
                            .to_string(),
                    ),
                    force_category: None,
                    force_badge: None,
                    harness: opt_str("qwen_code"),
                },
                PrefixAnchorTemplate {
                    name: "claude_skill_base_dir".to_string(),
                    scopes: Some(system_and_nested),
                    pattern: r"(?m)^Base directory for this skill:[ \t]+(\S[^\r\n]*?)[ \t]*\r?$"
                        .to_string(),
                    path_mode: PathExtractMode::Group1,
                    enclosed_body_pattern: None,
                    closing_line_pattern: None,
                    force_category: Some(ContextCategory::Skill),
                    force_badge: Some(badge::SKILLS.to_string()),
                    harness: opt_str("claude_code"),
                },
            ],
            stop_marker_patterns: prefix_stop_markers,
            default_badge: badge::CONTEXT.to_string(),
            default_subtitle: None,
            harness: None,
        })),
    ]
}

fn skill_and_context_xml_rules(labels: &Labels) -> Vec<HarnessRuleTemplate> {
    let all = vec![RuleScope::System, RuleScope::User, RuleScope::Nested];
    let user_and_nested = vec![RuleScope::User, RuleScope::Nested];
    let outer = vec![RuleScope::System, RuleScope::User];
    let system_only = vec![RuleScope::System];
    let user_only = vec![RuleScope::User];

    vec![
        // 6. XML skill catalogs
        HarnessRuleTemplate::XmlSectionBlock(Box::new(XmlSectionBlockTemplate {
            name: "xml_skill_catalog".to_string(),
            scopes: all.clone(),
            tags: str_vec(&["available_skills", "skills", "skills_instructions"]),
            category: ContextCategory::Skill,
            badge: badge::SKILLS.to_string(),
            default_title: Some(labels.harness_skills.to_string()),
            default_subtitle: Some("skills".to_string()),
            use_fallback_subtitle: false,
            include_outer_tags: true,
            title_attr_pattern: None,
            inner_title_pattern: None,
            absorb_lead_paragraph_pattern: Some(PI_SKILLS_LEAD_PAT.to_string()),
            absorb_heading_pattern: Some(
                r"(?i)^#{1,3}[ \t]+(?:available[ \t]+)?skills\b".to_string(),
            ),
            max_heading_distance: 1200,
            harness: None,
            tag_harnesses: BTreeMap::new(),
            lead_absorb_harness: opt_str("pi"),
            compaction_tags: Vec::new(),
        })),
        // 7. Claude Code skill bullet list
        HarnessRuleTemplate::LeadParagraphBlock(Box::new(LeadParagraphBlockTemplate {
            name: "claude_skill_bullet_list".to_string(),
            scopes: all,
            lead_pattern: CLAUDE_SKILLS_LIST_PAT.to_string(),
            category: ContextCategory::Skill,
            title: labels.harness_skills.to_string(),
            subtitle: Some("skills".to_string()),
            badge: badge::SKILLS.to_string(),
            skip_leading_blank: true,
            harness: opt_str("claude_code"),
        })),
        // 8. AgentScope & LangGraph Markdown skill sections
        HarnessRuleTemplate::MarkdownSectionBlock(Box::new(MarkdownSectionBlockTemplate {
            name: "markdown_skill_sections".to_string(),
            scopes: system_only,
            section_patterns: vec![
                (1, AGENTSCOPE_SKILL_PAT.to_string()),
                (2, LANGGRAPH_SKILL_PAT.to_string()),
            ],
            category: ContextCategory::Skill,
            title: Some(labels.harness_skills.to_string()),
            subtitle: Some("skills".to_string()),
            badge: badge::SKILLS.to_string(),
            harness: None,
            section_harnesses: vec![opt_str("agentscope"), opt_str("langgraph")],
        })),
        // 9. User-invoked <skill_content> / <skill> XML blocks
        HarnessRuleTemplate::XmlSectionBlock(Box::new(XmlSectionBlockTemplate {
            name: "user_invoked_skill_xml".to_string(),
            scopes: user_and_nested,
            tags: str_vec(&["skill_content", "skill"]),
            category: ContextCategory::Skill,
            badge: badge::SKILLS.to_string(),
            default_title: Some(labels.harness_skills.to_string()),
            default_subtitle: Some("skills".to_string()),
            use_fallback_subtitle: false,
            include_outer_tags: false,
            title_attr_pattern: Some(r#"(?i)name\s*=\s*(?:"([^"]+)"|'([^']+)')"#.to_string()),
            inner_title_pattern: Some(r"(?i)<name>([^<\r\n]+)</name>".to_string()),
            absorb_lead_paragraph_pattern: None,
            absorb_heading_pattern: None,
            max_heading_distance: 1200,
            harness: None,
            tag_harnesses: BTreeMap::new(),
            lead_absorb_harness: None,
            compaction_tags: Vec::new(),
        })),
        // 10. User harness context XML blocks (14 tags)
        HarnessRuleTemplate::XmlSectionBlock(Box::new(XmlSectionBlockTemplate {
            name: "user_harness_context_xml".to_string(),
            scopes: user_only,
            tags: str_vec(&[
                "environment_context",
                "environment_details",
                "turn_aborted",
                "subagent_notification",
                "subagent-notification",
                "user_shell_command",
                "in-app-browser-context",
                "external_codex_apps_open_page",
                "session-context",
                "task-notification",
                "plugin_reference",
                "agent_message_board_notification",
                "compaction_archives",
                "image_resize_notice",
            ]),
            category: ContextCategory::System,
            badge: badge::HARNESS.to_string(),
            default_title: None,
            default_subtitle: None,
            use_fallback_subtitle: true,
            include_outer_tags: true,
            title_attr_pattern: None,
            inner_title_pattern: None,
            absorb_lead_paragraph_pattern: None,
            absorb_heading_pattern: None,
            max_heading_distance: 1200,
            harness: None,
            tag_harnesses: tag_harness_map(&[
                ("environment_details", "cline"),
                ("environment_context", "codex"),
                ("turn_aborted", "codex"),
                ("user_shell_command", "codex"),
                ("external_codex_apps_open_page", "codex"),
            ]),
            lead_absorb_harness: None,
            compaction_tags: str_vec(&["compaction_archives"]),
        })),
        // 11. # MCP Server Instructions section
        HarnessRuleTemplate::MarkdownSectionBlock(Box::new(MarkdownSectionBlockTemplate {
            name: "mcp_server_instructions_section".to_string(),
            scopes: outer,
            section_patterns: vec![(
                1,
                r"(?i)^#[ \t]+MCP[ \t]+Server[ \t]+Instructions[ \t]*\r?$".to_string(),
            )],
            category: ContextCategory::System,
            title: Some(labels.harness_mcp_instructions.to_string()),
            subtitle: Some("MCP Instructions".to_string()),
            badge: badge::HARNESS.to_string(),
            harness: None,
            section_harnesses: Vec::new(),
        })),
    ]
}

fn notice_file_and_preamble_rules(labels: &Labels) -> Vec<HarnessRuleTemplate> {
    let all = vec![RuleScope::System, RuleScope::User, RuleScope::Nested];
    let user_only = vec![RuleScope::User];

    vec![
        // 12. Deferred tools notice
        HarnessRuleTemplate::LeadParagraphBlock(Box::new(LeadParagraphBlockTemplate {
            name: "deferred_tools_notice".to_string(),
            scopes: user_only.clone(),
            lead_pattern: r"(?m)^[ \t]*The following deferred tools are\b".to_string(),
            category: ContextCategory::System,
            title: labels.harness_deferred_tools.to_string(),
            subtitle: None,
            badge: badge::HARNESS.to_string(),
            skip_leading_blank: true,
            harness: opt_str("claude_code"),
        })),
        // 13. MCP servers notice
        HarnessRuleTemplate::LeadParagraphBlock(Box::new(LeadParagraphBlockTemplate {
            name: "mcp_servers_notice".to_string(),
            scopes: user_only.clone(),
            lead_pattern: r"(?m)^[ \t]*The following MCP servers\b".to_string(),
            category: ContextCategory::System,
            title: labels.harness_mcp_servers_notice.to_string(),
            subtitle: None,
            badge: badge::HARNESS.to_string(),
            skip_leading_blank: true,
            harness: opt_str("claude_code"),
        })),
        // 14. Subagent types notice
        HarnessRuleTemplate::LeadParagraphBlock(Box::new(LeadParagraphBlockTemplate {
            name: "agent_types_notice".to_string(),
            scopes: user_only.clone(),
            lead_pattern: concat!(
                r"(?m)^[ \t]*(?:Available|New) agent types ",
                r"(?:for the Agent tool|and the tools they have access to|",
                r"are now available for the Agent tool):"
            )
            .to_string(),
            category: ContextCategory::System,
            title: labels.harness_agent_types.to_string(),
            subtitle: None,
            badge: badge::HARNESS.to_string(),
            skip_leading_blank: true,
            harness: opt_str("claude_code"),
        })),
        // 15. Runtime state nudge
        HarnessRuleTemplate::LeadParagraphBlock(Box::new(LeadParagraphBlockTemplate {
            name: "runtime_state_nudge".to_string(),
            scopes: user_only.clone(),
            lead_pattern: concat!(
                r"(?m)^[ \t]*(?:The TodoWrite tool hasn't been used recently\.|",
                r"The task tools haven't been used recently\.|",
                r"Conversation rewind applied\.|Workspace rewind applied\.)[ \t]*\r?$"
            )
            .to_string(),
            category: ContextCategory::System,
            title: labels.harness_runtime_nudge.to_string(),
            subtitle: None,
            badge: badge::HARNESS.to_string(),
            skip_leading_blank: false,
            harness: opt_str("claude_code"),
        })),
        // 16. XML injected files (<file>, <attached_file>, <document>)
        HarnessRuleTemplate::XmlPathBlock(Box::new(XmlPathBlockTemplate {
            name: "xml_injected_files".to_string(),
            scopes: all,
            tags: str_vec(&["file", "attached_file", "document"]),
            path_attr_pattern:
                r#"(?i)(?:file_path|filepath|path|name)\s*=\s*(?:"([^"]+)"|'([^']+)')"#.to_string(),
            default_badge: badge::FILE.to_string(),
            default_subtitle: None,
            harness: None,
        })),
        // 17. Codex IDE request preamble
        HarnessRuleTemplate::PreambleBeforeMarker(Box::new(PreambleBeforeMarkerTemplate {
            name: "codex_ide_request_preamble".to_string(),
            scopes: user_only.clone(),
            delimiter_pattern: r"(?m)^##[ \t]+My request(?: for Codex)?:[ \t]*\r?\n?".to_string(),
            require_prefix_pattern: Some(
                concat!(
                    r"(?m)^#[ \t]+Context from my IDE setup:|",
                    r"^#[ \t]+Files pasted by the user:|",
                    r"<(?:in-app-browser-context|external_codex_apps_open_page)\b"
                )
                .to_string(),
            ),
            category: ContextCategory::System,
            title: labels.harness_ide_context.to_string(),
            subtitle: None,
            badge: badge::HARNESS.to_string(),
            use_fallback_subtitle: true,
            harness: opt_str("codex"),
        })),
        // 18. Alma turn context preamble
        HarnessRuleTemplate::PreambleBeforeMarker(Box::new(PreambleBeforeMarkerTemplate {
            name: "alma_turn_context_preamble".to_string(),
            scopes: user_only,
            delimiter_pattern: r"(?m)^\[Message sent-at:[^\r\n]+\][ \t]*\r?\n?".to_string(),
            require_prefix_pattern: Some(
                concat!(
                    r"(?m)^\[Context:[ \t]*<reminder>|",
                    r"^##[ \t]+Relevant[ \t]+Memories\b"
                )
                .to_string(),
            ),
            category: ContextCategory::System,
            title: labels.harness_runtime_context.to_string(),
            subtitle: None,
            badge: badge::HARNESS.to_string(),
            use_fallback_subtitle: true,
            harness: opt_str("alma"),
        })),
    ]
}

/// Builds the declarative 18-rule built-in [`HarnessPack`] localized for `locale`.
#[must_use]
pub fn builtin_harness_pack(locale: Locale) -> HarnessPack {
    let labels = locale.labels();
    let mut rules = Vec::with_capacity(18);
    rules.extend(container_and_file_header_rules(labels));
    rules.extend(skill_and_context_xml_rules(labels));
    rules.extend(notice_file_and_preamble_rules(labels));

    let dynamic_boundaries = vec![DynamicBoundaryTemplate {
        name: "openclaw_dynamic_context".to_string(),
        scopes: vec![RuleScope::System],
        level: 1,
        heading_pattern: DYNAMIC_PROJECT_CONTEXT_PAT.to_string(),
        title: labels.harness_dynamic_context.to_string(),
        subtitle: Some("Dynamic Context".to_string()),
        badge: badge::DYNAMIC.to_string(),
        harness: opt_str("openclaw"),
    }];

    HarnessPack {
        name: "spolia-builtin".to_string(),
        version: "1.0.0".to_string(),
        harness: None,
        disabled_rules: Vec::new(),
        rules,
        dynamic_boundaries,
    }
}

/// Returns the cached compiled built-in [`HarnessRegistry`] for `locale`.
#[must_use]
pub fn builtin_harness_registry(locale: Locale) -> HarnessRegistry {
    let slot = match locale {
        Locale::En => &BUILTIN_REGISTRY_EN,
        Locale::ZhCn => &BUILTIN_REGISTRY_ZH,
    };
    slot.get_or_init(|| {
        let pack = builtin_harness_pack(locale);
        HarnessRegistry::from_pack(&pack).unwrap_or_else(|_| HarnessRegistry::empty())
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_pack_compiles_all_18_rules_and_1_dynamic_boundary() {
        for locale in [Locale::En, Locale::ZhCn] {
            let pack = builtin_harness_pack(locale);
            assert_eq!(pack.rules.len(), 18);
            assert_eq!(pack.dynamic_boundaries.len(), 1);
            let reg = HarnessRegistry::from_pack(&pack).unwrap();
            assert_eq!(reg.rules().len(), 18);
            assert_eq!(reg.dynamic_boundaries().len(), 1);
        }
    }
}
