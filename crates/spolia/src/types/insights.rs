//! Agent profiler diagnostic insight panels for `spolia` reports.
//!
//! Covers prefix-cache diagnostics, tool utilization and error streaks, context redundancy, and
//! multi-turn conversation dynamics.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::types::{CacheStatus, OriginRole};

/// Complete set of agent profiler diagnostic insight panels.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisInsights {
    /// Prefix-cache stability, headroom, and volatile prefix signal diagnostics.
    pub cache: CacheInsights,
    /// Tool declaration overhead, utilization, MCP breakdown, orphan calls, and error streaks.
    pub tools: ToolsInsights,
    /// Repeated file reads, exact duplicate blocks, stale reasoning, and low-efficiency items.
    pub redundancy: RedundancyInsights,
    /// Multi-turn conversation timeline, compaction count, and per-role token distribution.
    pub conversation: ConversationInsights,
}

/// Kind of volatile signal detected inside the leading cacheable prefix.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VolatileSignalKind {
    /// ISO-8601 date/time timestamp (`YYYY-MM-DDTHH:MM:SS...`).
    IsoTimestamp,
    /// Explicit current date/time header line (`Current date:` / `Current time:`).
    CurrentDateLine,
    /// Version-4 UUID literal.
    UuidV4,
    /// Harness-declared dynamic runtime context boundary block.
    DynamicContextBoundary,
}

/// Volatile signal discovered within a leading prefix item that may bust prompt caching.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolatilePrefixSignal {
    /// Aggregated [`crate::types::AnalysisItem::id`] containing the volatile signal.
    pub item_id: String,
    /// Classification of the volatile prefix signal.
    pub kind: VolatileSignalKind,
    /// Bounded sample excerpt (at most 64 Unicode characters) illustrating the signal.
    pub sample: String,
}

/// Explicit prompt-cache breakpoint marker declared on a prompt block (e.g. Anthropic `cache_control`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheBreakpoint {
    /// 1-based ordinal of this explicit cache breakpoint in prompt-prefix order.
    pub breakpoint_index: usize,
    /// Aggregated [`crate::types::AnalysisItem::id`] carrying the breakpoint marker.
    pub item_id: String,
    /// Prompt-prefix `order_index` of the constituent chunk carrying the breakpoint.
    pub order_index: usize,
    /// Cumulative calibrated prompt tokens covered through the end of this breakpoint.
    pub prefix_tokens: u64,
    /// Normalized cache control type (e.g. `"ephemeral"`).
    pub kind: String,
    /// Optional declared cache retention TTL (e.g. `"5m"`, `"1h"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl: Option<String>,
    /// Prefix-cache attribution status of the breakpoint chunk (`hit`, `partial`, or `miss`).
    pub status: CacheStatus,
}

/// Prefix-cache stability, headroom, break offset, and volatile signal diagnostics.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheInsights {
    /// Calibrated token total of contiguous non-synthetic leading prefix chunks.
    pub static_prefix_tokens: u64,
    /// Additional leading static prefix tokens beyond current `cache_read_tokens`.
    pub cacheable_headroom_tokens: u64,
    /// Token offset where prefix cache transitions from hit to miss (`0 < cache_read < prompt`).
    pub prefix_break_token_offset: Option<u64>,
    /// First aggregated item covering or immediately following [`Self::prefix_break_token_offset`].
    pub prefix_break_item_id: Option<String>,
    /// High-confidence volatile signals detected inside leading prefix chunks.
    pub volatile_prefix_signals: Vec<VolatilePrefixSignal>,
    /// Explicit prompt-cache breakpoints declared in prompt-prefix order (omitted when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub explicit_breakpoints: Vec<CacheBreakpoint>,
}

/// Token and call utilization statistics for a single MCP server namespace.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerStat {
    /// MCP server identifier (e.g. `"jira"` from `mcp__jira__*`).
    pub server: String,
    /// Number of declared tools belonging to this MCP server.
    pub tool_count: usize,
    /// Calibrated prompt tokens consumed by this MCP server's tool declarations.
    pub tokens: u64,
    /// Total observed tool invocations targeting this MCP server.
    pub call_count: usize,
}

/// Consecutive failing execution streak (`>= 2` errors) for the same tool.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolErrorStreak {
    /// Tool name that experienced consecutive failing calls.
    pub tool_name: String,
    /// Number of consecutive failing tool results in the streak (`>= 2`).
    pub streak_len: usize,
    /// Sum of calibrated tokens across all failing results in the streak.
    pub tokens: u64,
    /// Deduplicated aggregated item IDs containing the streak's failing tool results.
    pub item_ids: Vec<String>,
    /// Chronological chunk `order_index` values of the consecutive failing tool results.
    pub order_indices: Vec<usize>,
}

/// Tool declaration bloat, utilization, MCP server stats, orphan linkage, and error streaks.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolsInsights {
    /// Number of declared tools (excluding structured output `schema` chunks).
    pub declared_count: usize,
    /// Calibrated prompt tokens consumed by declared tools.
    pub declared_tokens: u64,
    /// Sorted declared tool names observed in at least one tool call.
    pub used_tools: Vec<String>,
    /// Sorted declared tool names never invoked in the request history.
    pub unused_tools: Vec<String>,
    /// Percentage of declared tools never invoked (`0.0` when `declared_count == 0`).
    pub unused_tool_ratio: f64,
    /// Per-MCP-server declaration and invocation metrics.
    pub mcp_servers: Vec<McpServerStat>,
    /// Total observed tool call invocations.
    pub call_count: usize,
    /// Total logical tool execution outputs (including promoted file/skill reads).
    pub result_count: usize,
    /// Number of tool outputs classified as errors.
    pub error_result_count: usize,
    /// Sum of calibrated tokens across failing tool outputs.
    pub error_result_tokens: u64,
    /// Registered tool call IDs never matched by any tool result.
    pub orphan_call_ids: Vec<String>,
    /// Explicit tool result call IDs that did not match any prior registered tool call.
    pub orphan_result_call_ids: Vec<String>,
    /// Consecutive same-tool failure streaks (`streak_len >= 2`).
    pub error_streaks: Vec<ToolErrorStreak>,
}

/// Kind of redundant context duplication detected across pre-merge chunks.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplicateKind {
    /// Same canonical workspace file with identical content hash read or injected multiple times.
    RepeatedFileRead,
    /// Identical text payload (`char_count >= 64`) repeated across multiple chunks.
    ExactContent,
}

/// Group of duplicate chunks representing avoidable prompt token waste.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateGroup {
    /// Duplication classification.
    pub kind: DuplicateKind,
    /// Canonical file path or locale-neutral duplicate group label.
    pub label: String,
    /// Number of duplicate chunk occurrences in this group (`>= 2`).
    pub count: usize,
    /// Wasted calibrated tokens beyond the single retained copy.
    pub wasted_tokens: u64,
    /// Deduplicated aggregated item IDs affected by this duplicate group.
    pub item_ids: Vec<String>,
    /// Chronological chunk `order_index` values of every occurrence in this duplicate group.
    pub order_indices: Vec<usize>,
}

/// High-ASCII item exhibiting abnormally low characters-per-token density (e.g. lockfiles/base64).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LowEfficiencyItem {
    /// Aggregated [`crate::types::AnalysisItem::id`].
    pub item_id: String,
    /// Display title of the low-efficiency item.
    pub title: String,
    /// Calibrated text-only tokens (`>= 200`).
    pub text_tokens: u64,
    /// Locale-neutral sum of constituent chunk character counts (excluding localized merged block separator headers).
    pub char_count: usize,
    /// Characters-per-token ratio rounded to 2 decimal places (`< 2.2`).
    pub chars_per_token: f64,
}

/// Context waste, duplicate reads/blocks, stale reasoning, and tokenization efficiency insights.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RedundancyInsights {
    /// Deduplicated sum of wasted tokens from duplicate chunks and stale reasoning (`<= prompt_tokens`).
    pub total_wasted_tokens: u64,
    /// Redundant file read and exact-content duplicate groups.
    pub duplicate_groups: Vec<DuplicateGroup>,
    /// Count of historical reasoning chunks appearing before the final user turn.
    pub stale_reasoning_count: usize,
    /// Calibrated tokens consumed by historical reasoning chunks before the final user turn.
    pub stale_reasoning_tokens: u64,
    /// High-ASCII items with abnormally dense tokenization (`chars_per_token < 2.2`).
    pub low_efficiency_items: Vec<LowEfficiencyItem>,
}

/// Per-role chunk count and calibrated token share.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RoleStat {
    /// Number of extracted chunks originating from this role.
    pub chunk_count: usize,
    /// Calibrated token total attributed to this role.
    pub tokens: u64,
}

/// Summary metrics for a single user-initiated conversation turn.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnSummary {
    /// 1-based conversation turn number.
    pub turn_index: usize,
    /// Earliest chunk `order_index` in this turn.
    pub start_order: usize,
    /// Latest chunk `order_index` in this turn.
    pub end_order: usize,
    /// Cumulative calibrated token offset at the start of this turn.
    pub token_offset: u64,
    /// Calibrated tokens belonging to this turn.
    pub tokens: u64,
    /// Cumulative prompt tokens through the end of this turn.
    pub cumulative_tokens: u64,
    /// Number of tool call chunks emitted within this turn.
    pub tool_call_count: usize,
    /// Calibrated tokens consumed by tool outputs within this turn.
    pub tool_result_tokens: u64,
    /// Number of failing tool outputs within this turn.
    pub error_count: usize,
}

/// Multi-turn timeline, compaction telemetry, and role-level token distribution.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationInsights {
    /// Total count of user-initiated turns (`turns.len()`).
    pub turn_count: usize,
    /// Number of compaction summary chunks (Anthropic or OpenAI Responses) observed in the prompt history.
    pub compaction_count: usize,
    /// Chunk count and calibrated tokens broken down by [`OriginRole`].
    pub role_stats: IndexMap<OriginRole, RoleStat>,
    /// Chronological per-turn growth and tool execution summaries.
    pub turns: Vec<TurnSummary>,
}
