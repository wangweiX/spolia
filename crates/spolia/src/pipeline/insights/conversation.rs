//! Multi-turn conversation dynamics, compaction telemetry, and role-level token distribution.
//!
//! Aggregates chronological user-initiated turns and per-role chunk/token totals in O(N) time.

use indexmap::IndexMap;
use rustc_hash::FxHashMap;

use crate::pipeline::telemetry::ChunkTelemetry;
use crate::types::{ContextCategory, ConversationInsights, OriginRole, RoleStat, TurnSummary};

/// Builds the [`ConversationInsights`] diagnostic panel.
pub(crate) fn build_conversation_insights(telemetry: &[ChunkTelemetry]) -> ConversationInsights {
    let mut compaction_count = 0usize;
    let mut role_acc: FxHashMap<OriginRole, RoleStat> = FxHashMap::default();
    let mut turns: Vec<TurnSummary> = Vec::new();
    let mut active_turn: Option<TurnSummary> = None;

    for chunk in telemetry {
        let cal = chunk.calibrated;
        let slice = chunk.cache;

        if chunk.is_compaction {
            compaction_count += 1;
        }
        if let Some(role) = chunk.origin_role {
            let stat = role_acc.entry(role).or_default();
            stat.chunk_count += 1;
            stat.tokens = stat.tokens.saturating_add(cal.total);
        }

        if chunk.starts_user_turn {
            if let Some(prev) = active_turn.take() {
                turns.push(prev);
            }
            active_turn = Some(TurnSummary {
                turn_index: turns.len() + 1,
                start_order: chunk.order_index,
                end_order: chunk.order_index,
                token_offset: slice.token_offset,
                tokens: 0,
                cumulative_tokens: slice.token_offset,
                tool_call_count: 0,
                tool_result_tokens: 0,
                error_count: 0,
            });
        }

        if let Some(turn) = active_turn.as_mut() {
            turn.end_order = turn.end_order.max(chunk.order_index);
            turn.tokens = turn.tokens.saturating_add(cal.total);
            turn.cumulative_tokens = slice.token_offset.saturating_add(cal.total);
            if chunk.category == ContextCategory::ToolCall {
                turn.tool_call_count += chunk.unit_count.max(1);
            }
            let is_tool_output_tokens = chunk.category == ContextCategory::ToolResult
                || (chunk.tool_name.is_some()
                    && matches!(
                        chunk.category,
                        ContextCategory::File | ContextCategory::Skill
                    ));
            if is_tool_output_tokens {
                turn.tool_result_tokens = turn.tool_result_tokens.saturating_add(cal.total);
            }
            if chunk.is_tool_result_origin && chunk.is_error {
                turn.error_count += 1;
            }
        }
    }

    if let Some(last) = active_turn {
        turns.push(last);
    }

    let mut role_stats = IndexMap::new();
    for role in OriginRole::CANONICAL_ORDER {
        if let Some(&stat) = role_acc.get(&role)
            && stat.chunk_count > 0
        {
            role_stats.insert(role, stat);
        }
    }

    ConversationInsights {
        turn_count: turns.len(),
        compaction_count,
        role_stats,
        turns,
    }
}
