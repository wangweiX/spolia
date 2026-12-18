//! Tool declaration bloat, usage ratio, MCP server attribution, orphan linkage, and error streaks.
//!
//! Correlates structured tool declarations with causal tool calls and chronological tool outputs.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use indexmap::IndexSet;
use rustc_hash::FxHashSet;

use crate::pipeline::report_helpers::round_2dp;
use crate::pipeline::telemetry::ChunkTelemetry;
use crate::tools::definitions::extract_mcp_server_name;
use crate::types::{
    ContextCategory, DeclaredToolGroup, McpServerStat, ToolErrorStreak, ToolsInsights,
};

struct ActiveStreak {
    tool_name: String,
    streak_len: usize,
    tokens: u64,
    item_ids: IndexSet<String>,
    order_indices: Vec<usize>,
}

impl ActiveStreak {
    fn flush_into(self, out: &mut Vec<ToolErrorStreak>) {
        if self.streak_len >= 2 {
            out.push(ToolErrorStreak {
                tool_name: self.tool_name,
                streak_len: self.streak_len,
                tokens: self.tokens,
                item_ids: self.item_ids.into_iter().collect(),
                order_indices: self.order_indices,
            });
        }
    }
}

/// Arguments for [`build_tools_insights`].
pub(crate) struct ToolsInsightsArgs<'a> {
    pub(crate) telemetry: &'a [ChunkTelemetry],
    pub(crate) declared_tools: &'a [DeclaredToolGroup],
    pub(crate) called_tool_names: &'a [String],
    pub(crate) orphan_call_ids: Vec<String>,
    pub(crate) orphan_result_call_ids: Vec<String>,
}

fn is_declared_tool_called(
    name: &str,
    server_opt: Option<&str>,
    called_set: &FxHashSet<&str>,
) -> bool {
    called_set.contains(name)
        || server_opt.is_some_and(|srv| {
            let slash_qualified = format!("{srv}/{name}");
            let mcp_qualified = format!("mcp__{srv}__{name}");
            called_set.contains(slash_qualified.as_str())
                || called_set.contains(mcp_qualified.as_str())
                || name
                    .strip_prefix(&format!("mcp__{srv}__"))
                    .is_some_and(|bare| {
                        called_set.contains(bare)
                            || called_set.contains(format!("{srv}/{bare}").as_str())
                    })
                || (name == srv
                    && called_set.iter().any(|&called| {
                        called.starts_with(&format!("{srv}/"))
                            || extract_mcp_server_name(called).as_deref() == Some(srv)
                    }))
        })
}

struct ToolExecutionStats {
    call_count: usize,
    result_count: usize,
    error_result_count: usize,
    error_result_tokens: u64,
    error_streaks: Vec<ToolErrorStreak>,
}

fn collect_tool_execution_streaks(telemetry: &[ChunkTelemetry]) -> ToolExecutionStats {
    let mut stats = ToolExecutionStats {
        call_count: 0,
        result_count: 0,
        error_result_count: 0,
        error_result_tokens: 0,
        error_streaks: Vec::new(),
    };
    let mut current_streak: Option<ActiveStreak> = None;

    for chunk in telemetry {
        if chunk.category == ContextCategory::ToolCall {
            stats.call_count += chunk.unit_count.max(1);
        }
        if !chunk.is_tool_result_origin {
            continue;
        }
        stats.result_count += 1;
        let tokens = chunk.calibrated.total;
        let tool_name = chunk.tool_name.as_deref().unwrap_or("unknown_tool");
        if chunk.is_error {
            stats.error_result_count += 1;
            stats.error_result_tokens = stats.error_result_tokens.saturating_add(tokens);
            match current_streak.as_mut() {
                Some(active) if active.tool_name == tool_name => {
                    active.streak_len += 1;
                    active.tokens = active.tokens.saturating_add(tokens);
                    if !chunk.item_id.is_empty() {
                        active.item_ids.insert(chunk.item_id.clone());
                    }
                    active.order_indices.push(chunk.order_index);
                }
                _ => {
                    if let Some(prev) = current_streak.take() {
                        prev.flush_into(&mut stats.error_streaks);
                    }
                    let mut item_ids = IndexSet::new();
                    if !chunk.item_id.is_empty() {
                        item_ids.insert(chunk.item_id.clone());
                    }
                    current_streak = Some(ActiveStreak {
                        tool_name: tool_name.to_string(),
                        streak_len: 1,
                        tokens,
                        item_ids,
                        order_indices: vec![chunk.order_index],
                    });
                }
            }
        } else if let Some(prev) = current_streak.take() {
            prev.flush_into(&mut stats.error_streaks);
        }
    }
    if let Some(prev) = current_streak.take() {
        prev.flush_into(&mut stats.error_streaks);
    }
    stats
}

/// Builds the [`ToolsInsights`] diagnostic panel.
pub(crate) fn build_tools_insights(args: ToolsInsightsArgs<'_>) -> ToolsInsights {
    let mut declared_names: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut declared_chunk_indices: FxHashSet<usize> = FxHashSet::default();
    let mut mcp_groups: BTreeMap<String, (BTreeSet<String>, FxHashSet<usize>)> = BTreeMap::new();

    for group in args.declared_tools {
        declared_chunk_indices.insert(group.chunk_idx);
        for name in &group.tool_names {
            declared_names
                .entry(name.clone())
                .or_insert_with(|| group.mcp_server.clone());
        }
        if let Some(ref server) = group.mcp_server {
            let entry = mcp_groups
                .entry(server.clone())
                .or_insert_with(|| (BTreeSet::new(), FxHashSet::default()));
            for name in &group.tool_names {
                entry.0.insert(name.clone());
            }
            entry.1.insert(group.chunk_idx);
        }
    }

    let declared_count = declared_names.len();
    let declared_tokens: u64 = declared_chunk_indices
        .iter()
        .filter_map(|&idx| args.telemetry.get(idx))
        .fold(0u64, |acc, chunk| {
            acc.saturating_add(chunk.calibrated.total)
        });

    let mut all_called: Vec<&str> = args.called_tool_names.iter().map(String::as_str).collect();
    if all_called.is_empty() {
        for chunk in args.telemetry {
            if chunk.category == ContextCategory::ToolCall
                && let Some(ref name) = chunk.tool_name
            {
                all_called.push(name.as_str());
            }
        }
    }
    let mut called_set: FxHashSet<&str> = all_called.iter().copied().collect();
    for chunk in args.telemetry {
        if chunk.category == ContextCategory::ToolCall
            && let Some(ref name) = chunk.tool_name
        {
            called_set.insert(name.as_str());
        }
    }

    let mut used_tools = Vec::new();
    let mut unused_tools = Vec::new();
    for (name, server_opt) in &declared_names {
        if is_declared_tool_called(name, server_opt.as_deref(), &called_set) {
            used_tools.push(name.clone());
        } else {
            unused_tools.push(name.clone());
        }
    }
    let unused_tool_ratio = if declared_count == 0 {
        0.0
    } else {
        round_2dp((unused_tools.len() as f64) / (declared_count as f64) * 100.0)
    };

    let mut mcp_servers: Vec<McpServerStat> = mcp_groups
        .into_iter()
        .map(|(server, (tool_names, chunk_idxs))| {
            let tokens: u64 = chunk_idxs
                .iter()
                .filter_map(|&idx| args.telemetry.get(idx))
                .fold(0u64, |acc, chunk| {
                    acc.saturating_add(chunk.calibrated.total)
                });
            let slash_prefix = format!("{server}/");
            let call_count = all_called
                .iter()
                .filter(|&&called| {
                    tool_names.contains(called)
                        || extract_mcp_server_name(called).as_deref() == Some(server.as_str())
                        || called.starts_with(&slash_prefix)
                })
                .count();
            McpServerStat {
                server,
                tool_count: tool_names.len(),
                tokens,
                call_count,
            }
        })
        .collect();
    mcp_servers.sort_by(|a, b| {
        Reverse(a.tokens)
            .cmp(&Reverse(b.tokens))
            .then(a.server.cmp(&b.server))
    });

    let exec = collect_tool_execution_streaks(args.telemetry);
    ToolsInsights {
        declared_count,
        declared_tokens,
        used_tools,
        unused_tools,
        unused_tool_ratio,
        mcp_servers,
        call_count: exec.call_count,
        result_count: exec.result_count,
        error_result_count: exec.error_result_count,
        error_result_tokens: exec.error_result_tokens,
        orphan_call_ids: args.orphan_call_ids,
        orphan_result_call_ids: args.orphan_result_call_ids,
        error_streaks: exec.error_streaks,
    }
}
