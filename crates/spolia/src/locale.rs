//! Localization support (`Locale::En` default and `Locale::ZhCn` parity).
//!
//! Isolates zero-allocation static English and Simplified Chinese display tables from domain logic.

use serde::{Deserialize, Serialize};

use crate::types::{CacheStatus, ContextCategory};

/// Output language for human-readable report labels, titles, and notices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Locale {
    /// International English labels (open-source default).
    #[default]
    #[serde(rename = "en")]
    En,
    /// Simplified Chinese labels matching the reference golden parity vectors.
    #[serde(rename = "zh-CN")]
    ZhCn,
}

/// Static zero-allocation label table for a [`Locale`].
#[derive(Debug, Clone, Copy)]
pub struct Labels {
    /// Label for [`ContextCategory::System`].
    pub category_system: &'static str,
    /// Label for [`ContextCategory::Tool`].
    pub category_tool: &'static str,
    /// Label for [`ContextCategory::Skill`].
    pub category_skill: &'static str,
    /// Label for [`ContextCategory::File`].
    pub category_file: &'static str,
    /// Label for [`ContextCategory::ToolCall`].
    pub category_tool_call: &'static str,
    /// Label for [`ContextCategory::ToolResult`].
    pub category_tool_result: &'static str,
    /// Label for [`ContextCategory::Message`].
    pub category_message: &'static str,
    /// Label for [`CacheStatus::Hit`].
    pub cache_hit: &'static str,
    /// Label for [`CacheStatus::Partial`].
    pub cache_partial: &'static str,
    /// Label for [`CacheStatus::Miss`].
    pub cache_miss: &'static str,
    /// Default reason when the request body lacks supported dialog messages.
    pub unsupported_non_dialog: &'static str,
    /// Title for the primary system prompt chunk.
    pub primary_system_title: &'static str,
    /// Title for an upstream/gateway injected overhead chunk.
    pub upstream_injection_title: &'static str,
    /// Subtitle for an upstream/gateway injected overhead chunk.
    pub upstream_injection_subtitle: &'static str,
    /// Title for a server-held history chunk.
    pub held_history_title: &'static str,
    /// Subtitle for grouped MCP toolsets.
    pub mcp_toolset_subtitle: &'static str,
    /// Subtitle for grouped tool namespaces.
    pub tool_namespace_subtitle: &'static str,
    /// Fallback title for a skill without an extracted folder or name.
    pub fallback_skill_title: &'static str,
    /// Title for standalone encrypted reasoning chunks.
    pub encrypted_reasoning_title: &'static str,
    /// Title for Responses compaction summary chunks.
    pub compaction_summary_title: &'static str,
    /// Title for Responses `item_reference` chunks.
    pub item_reference_title: &'static str,
    /// Built-in harness remainder title for `<system-reminder>`.
    pub harness_system_reminder: &'static str,
    /// Built-in harness title for skill catalogs.
    pub harness_skills: &'static str,
    /// Built-in harness title for `# MCP Server Instructions`.
    pub harness_mcp_instructions: &'static str,
    /// Built-in harness title for deferred tool notices.
    pub harness_deferred_tools: &'static str,
    /// Built-in harness title for MCP server status notices.
    pub harness_mcp_servers_notice: &'static str,
    /// Built-in harness title for subagent type lists.
    pub harness_agent_types: &'static str,
    /// Built-in harness title for runtime state nudges.
    pub harness_runtime_nudge: &'static str,
    /// Built-in harness title for IDE request preambles.
    pub harness_ide_context: &'static str,
    /// Built-in harness title for turn runtime preambles.
    pub harness_runtime_context: &'static str,
    /// Built-in harness title for dynamic runtime context boundaries.
    pub harness_dynamic_context: &'static str,
}

const LABELS_EN: Labels = Labels {
    category_system: "System Prompt",
    category_tool: "Tools",
    category_skill: "Skills",
    category_file: "Files",
    category_tool_call: "Tool Calls",
    category_tool_result: "Tool Results",
    category_message: "Messages",
    cache_hit: "Cache Hit",
    cache_partial: "Partial Hit",
    cache_miss: "Cache Miss",
    unsupported_non_dialog: "Request payload does not contain supported dialog messages",
    primary_system_title: "Agent Prompt",
    upstream_injection_title: "Upstream Injected Context",
    upstream_injection_subtitle: "Gateway rewrite or upstream overhead",
    held_history_title: "Server-Held History Context",
    mcp_toolset_subtitle: "MCP Toolset",
    tool_namespace_subtitle: "Tool Namespace",
    fallback_skill_title: "Skill",
    encrypted_reasoning_title: "Encrypted Reasoning",
    compaction_summary_title: "Context Compaction Summary",
    item_reference_title: "History Item Reference",
    harness_system_reminder: "System Reminder",
    harness_skills: "Skills",
    harness_mcp_instructions: "MCP Server Instructions",
    harness_deferred_tools: "Deferred Tools Notice",
    harness_mcp_servers_notice: "MCP Servers Notice",
    harness_agent_types: "Subagent Types Notice",
    harness_runtime_nudge: "Runtime State Reminder",
    harness_ide_context: "IDE Context",
    harness_runtime_context: "Runtime Context",
    harness_dynamic_context: "Dynamic Runtime Context",
};

const LABELS_ZH_CN: Labels = Labels {
    category_system: "系统提示词",
    category_tool: "工具",
    category_skill: "技能",
    category_file: "文件",
    category_tool_call: "工具调用",
    category_tool_result: "工具结果",
    category_message: "消息内容",
    cache_hit: "缓存命中",
    cache_partial: "部分命中",
    cache_miss: "新增输入",
    unsupported_non_dialog: "请求报文不包含受支持的对话消息，暂不支持上下文分析",
    primary_system_title: "agent 提示词",
    upstream_injection_title: "渠道/上游额外注入",
    upstream_injection_subtitle: "网关改写或上游附加开销",
    held_history_title: "服务端留存历史上下文",
    mcp_toolset_subtitle: "MCP 工具集",
    tool_namespace_subtitle: "工具命名空间",
    fallback_skill_title: "技能",
    encrypted_reasoning_title: "加密思考链",
    compaction_summary_title: "上下文压缩摘要",
    item_reference_title: "历史项引用",
    harness_system_reminder: "系统提醒",
    harness_skills: "技能",
    harness_mcp_instructions: "MCP 服务说明",
    harness_deferred_tools: "延迟加载工具清单",
    harness_mcp_servers_notice: "MCP 服务状态通知",
    harness_agent_types: "子智能体类型清单",
    harness_runtime_nudge: "运行时状态提醒",
    harness_ide_context: "IDE 上下文",
    harness_runtime_context: "运行时上下文",
    harness_dynamic_context: "动态运行时上下文",
};

impl Locale {
    /// Returns the canonical wire tag (`"en"` or `"zh-CN"`) for this locale.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::ZhCn => "zh-CN",
        }
    }

    /// Returns the static label table for this locale.
    #[must_use]
    pub const fn labels(self) -> &'static Labels {
        match self {
            Self::En => &LABELS_EN,
            Self::ZhCn => &LABELS_ZH_CN,
        }
    }

    /// Returns the localized display label for a [`ContextCategory`].
    #[must_use]
    pub const fn category_label(self, category: ContextCategory) -> &'static str {
        let labels = self.labels();
        match category {
            ContextCategory::System => labels.category_system,
            ContextCategory::Tool => labels.category_tool,
            ContextCategory::Skill => labels.category_skill,
            ContextCategory::File => labels.category_file,
            ContextCategory::ToolCall => labels.category_tool_call,
            ContextCategory::ToolResult => labels.category_tool_result,
            ContextCategory::Message => labels.category_message,
        }
    }

    /// Returns the localized display label for a [`CacheStatus`].
    #[must_use]
    pub const fn cache_status_label(self, status: CacheStatus) -> &'static str {
        let labels = self.labels();
        match status {
            CacheStatus::Hit => labels.cache_hit,
            CacheStatus::Partial => labels.cache_partial,
            CacheStatus::Miss => labels.cache_miss,
        }
    }

    /// Formats the reason string when a request capability is unsupported.
    #[must_use]
    pub fn format_unsupported_capability(self, capability: &str) -> String {
        match self {
            Self::En => format!("Capability '{capability}' is not supported for context analysis"),
            Self::ZhCn => format!("当前能力类型（{capability}）暂不支持上下文分析"),
        }
    }

    /// Formats the merged item subtitle spanning multiple distinct locators.
    #[must_use]
    pub fn format_merged_subtitle(self, first: &str, last: &str, count: usize) -> String {
        match self {
            Self::En => format!("{first} ~ {last} ({count} occurrences)"),
            Self::ZhCn => format!("{first} ~ {last}（共 {count} 处）"),
        }
    }

    /// Formats the explanatory note for an upstream/gateway injection chunk.
    #[must_use]
    pub fn format_upstream_injection_note(self, extra_tokens: u64) -> String {
        match self {
            Self::En => format!(
                "Upstream billed input exceeds inbound payload estimate (+{extra_tokens} tokens), \
                 attributed to gateway request rewriting or upstream-injected system/tool context."
            ),
            Self::ZhCn => format!(
                "上游实际计费输入超出入站报文估算（+{extra_tokens} tokens），\
                 来源为网关渠道请求改写（Request Rewrite）或上游服务侧附加的系统提示词/工具上下文。"
            ),
        }
    }

    /// Formats the explanatory note for a server-held history chunk.
    #[must_use]
    pub fn format_held_history_note(self, held_ref: &str, extra_tokens: u64) -> String {
        match self {
            Self::En => format!(
                "Request references server-held history ({held_ref}); inbound payload contains \
                 incremental input only, and the excess billed input (+{extra_tokens} tokens) \
                 belongs to server-replayed conversation history."
            ),
            Self::ZhCn => format!(
                "请求引用服务端留存历史（{held_ref}），本次入站报文仅含增量输入；\
                 上游实际计费超出部分（+{extra_tokens} tokens）归属服务端隐式回放的历史对话上下文。"
            ),
        }
    }

    /// Formats the title for a system prompt message at 1-based sequence `seq`.
    #[must_use]
    pub fn format_system_title(self, seq: usize) -> String {
        if seq == 1 {
            self.labels().primary_system_title.to_string()
        } else {
            match self {
                Self::En => format!("System Prompt #{seq}"),
                Self::ZhCn => format!("系统提示词 #{seq}"),
            }
        }
    }

    /// Formats the title for a dialog message turn.
    #[must_use]
    pub fn format_message_title(self, seq: usize, role: &str) -> String {
        match self {
            Self::En => format!("Message #{seq} · {role}"),
            Self::ZhCn => format!("消息 #{seq} · {role}"),
        }
    }

    /// Formats the title for a tool call chunk.
    #[must_use]
    pub fn format_tool_call_title(self, name: &str) -> String {
        match self {
            Self::En => format!("Tool Call · {name}"),
            Self::ZhCn => format!("工具调用 · {name}"),
        }
    }

    /// Formats the secondary file note when one shell command reads multiple files.
    #[must_use]
    pub fn format_multifile_secondary_note(self, primary_title: &str, locator: &str) -> String {
        match self {
            Self::En => format!(
                "[Read together with {primary_title} in the same command; see {primary_title} ({locator}) for full output]"
            ),
            Self::ZhCn => format!(
                "[与 {primary_title} 同次命令合并读取，完整输出见 {primary_title}（{locator}）]"
            ),
        }
    }

    /// Formats a synthetic image placeholder.
    #[must_use]
    pub fn format_image_placeholder(self, seq: usize) -> String {
        match self {
            Self::En => format!("[Image #{seq}]"),
            Self::ZhCn => format!("[图片 #{seq}]"),
        }
    }

    /// Formats a synthetic audio placeholder.
    #[must_use]
    pub fn format_audio_placeholder(self, seq: usize) -> String {
        match self {
            Self::En => format!("[Audio #{seq}]"),
            Self::ZhCn => format!("[音频 #{seq}]"),
        }
    }

    /// Formats a synthetic video placeholder with optional frame count.
    #[must_use]
    pub fn format_video_placeholder(self, seq: usize, frame_count: usize) -> String {
        match (self, frame_count > 0) {
            (Self::En, true) => format!("[Video #{seq} ({frame_count} frames)]"),
            (Self::En, false) => format!("[Video #{seq}]"),
            (Self::ZhCn, true) => format!("[视频 #{seq} ({frame_count} 帧)]"),
            (Self::ZhCn, false) => format!("[视频 #{seq}]"),
        }
    }

    /// Formats a synthetic document attachment placeholder.
    #[must_use]
    pub fn format_document_placeholder(
        self,
        seq: usize,
        label: &str,
        size_bytes: Option<usize>,
    ) -> String {
        match (self, size_bytes.filter(|&b| b > 0)) {
            (Self::En, Some(bytes)) => {
                format!(
                    "[File Attachment #{seq}: {label} ({:.1} KB)]",
                    bytes as f64 / 1024.0
                )
            }
            (Self::En, None) => format!("[File Attachment #{seq}: {label}]"),
            (Self::ZhCn, Some(bytes)) => {
                format!(
                    "[文件附件 #{seq}: {label} ({:.1} KB)]",
                    bytes as f64 / 1024.0
                )
            }
            (Self::ZhCn, None) => format!("[文件附件 #{seq}: {label}]"),
        }
    }

    /// Formats an assistant audio reply ID fallback placeholder.
    #[must_use]
    pub fn format_audio_reply_placeholder(self, audio_id: &str) -> String {
        match self {
            Self::En => format!("[Audio Reply: {audio_id}]"),
            Self::ZhCn => format!("[语音回复: {audio_id}]"),
        }
    }

    /// Formats a generated image character-count fallback placeholder.
    #[must_use]
    pub fn format_generated_image_fallback(self, char_len: usize) -> String {
        match self {
            Self::En => format!("[Generated Image Result: {char_len} chars]"),
            Self::ZhCn => format!("[生成图片结果: {char_len} chars]"),
        }
    }

    /// Formats a fallback misc Responses item title.
    #[must_use]
    pub fn format_misc_event_title(self, item_type: &str) -> String {
        match self {
            Self::En => format!("Event · {item_type}"),
            Self::ZhCn => format!("事件 · {item_type}"),
        }
    }
}
