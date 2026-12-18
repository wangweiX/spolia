//! Stage-6 Agent Profiler diagnostic insights coordinator (`cache`, `tools`, `redundancy`, `conversation`).
//!
//! Operates strictly over compact pre-extracted metadata and calibrated token slices in linear time
//! without retaining large decoded message bodies.

mod cache;
mod conversation;
mod redundancy;
mod tools;

#[cfg(test)]
pub(crate) use cache::{CURRENT_DATE_LINE_RE, ISO_TIMESTAMP_RE, UUID_V4_RE};
pub(crate) use cache::{RawVolatileSignal, scan_leading_prefix_signals};

use crate::pipeline::aggregation::AggregatedItemsOutput;
use crate::pipeline::insights::cache::build_cache_insights;
use crate::pipeline::insights::conversation::build_conversation_insights;
use crate::pipeline::insights::redundancy::build_redundancy_insights;
use crate::pipeline::insights::tools::{ToolsInsightsArgs, build_tools_insights};
use crate::types::{AnalysisInsights, DeclaredToolGroup};

/// Bundled inputs for [`build_insights`].
pub(crate) struct InsightsInput<'a> {
    pub(crate) aggregated: &'a AggregatedItemsOutput,
    pub(crate) raw_volatile_signals: Vec<RawVolatileSignal>,
    pub(crate) declared_tools: &'a [DeclaredToolGroup],
    pub(crate) called_tool_names: &'a [String],
    pub(crate) orphan_call_ids: Vec<String>,
    pub(crate) orphan_result_call_ids: Vec<String>,
    pub(crate) prompt_tokens: u64,
    pub(crate) cache_read_tokens: u64,
}

/// Executes all four Agent Profiler diagnostic insight passes (`cache`, `tools`, `redundancy`, `conversation`).
pub(crate) fn build_insights(input: InsightsInput<'_>) -> AnalysisInsights {
    let telemetry = &input.aggregated.telemetry;
    let cache = build_cache_insights(
        telemetry,
        input.raw_volatile_signals,
        input.prompt_tokens,
        input.cache_read_tokens,
    );
    let tools = build_tools_insights(ToolsInsightsArgs {
        telemetry,
        declared_tools: input.declared_tools,
        called_tool_names: input.called_tool_names,
        orphan_call_ids: input.orphan_call_ids,
        orphan_result_call_ids: input.orphan_result_call_ids,
    });
    let redundancy = build_redundancy_insights(
        telemetry,
        &input.aggregated.items,
        &input.aggregated.item_body_ascii,
    );
    let conversation = build_conversation_insights(telemetry);
    AnalysisInsights {
        cache,
        tools,
        redundancy,
        conversation,
    }
}
