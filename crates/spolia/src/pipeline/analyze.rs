//! Core request analysis pipeline orchestration executed behind [`crate::Engine`].
//!
//! Coordinates Stage-0 ingress, protocol detection, `RequestConfig` extraction, calibration,
//! prefix-cache attribution, item aggregation, and optional agent profiler insights.

use indexmap::IndexSet;
use serde_json::Value;

use crate::json_ingress::precomputed::PrecomputedTextStats;
use crate::locale::Locale;
use crate::pipeline::aggregation::{AggregateOptions, aggregate_items_with_stats};
use crate::pipeline::calibration::calibrate_context_chunks;
use crate::pipeline::ingress::{BodyParseOptions, ParsedBody, RawBody, parse_and_validate_body};
use crate::pipeline::insights::{InsightsInput, build_insights, scan_leading_prefix_signals};
use crate::pipeline::report_helpers::{
    build_categories, build_degraded_analysis, build_summary, round_4dp, sanitize_context_window,
};
use crate::pipeline::stream_plan::ItemStreamPlan;
use crate::pipeline::telemetry::attribute_prefix_cache_slices;
use crate::pipeline::usage::normalize_builtin_usage;
use crate::registry::harness::HarnessRegistry;
use crate::registry::protocol::{
    DetectContext, ExtractContext, ExtractedProtocolPayload, ProtocolRegistry, ProtocolResolution,
};
use crate::registry::usage::{NormalizedUsage, UsageRegistry};
use crate::registry::vision::VisionRegistry;
use crate::tokenizer::token_cache::TokenizerCacheId;
use crate::tokenizer::{ParallelExecutor, TokenCache, TokenCounter};
use crate::types::{
    AnalysisDetail, AnalysisInput, AnalysisMeta, AnalysisReport, CalibratedChunkTokens,
    CountingMode, ExtractedChunk, MediaUrlPolicy, SCHEMA_VERSION,
};

/// Immutable engine services passed into [`run_analysis`].
pub(crate) struct AnalyzeEnv<'a> {
    pub(crate) locale: Locale,
    pub(crate) max_body_bytes: usize,
    pub(crate) max_dom_nodes: usize,
    pub(crate) bpe_max_threads: usize,
    pub(crate) fast_json_ingress: bool,
    pub(crate) uses_builtin_o200k: bool,
    pub(crate) include_insights: bool,
    pub(crate) max_content_chars: Option<usize>,
    pub(crate) media_url_policy: MediaUrlPolicy,
    pub(crate) max_media_url_chars: Option<usize>,
    pub(crate) parallel_executor: &'a dyn ParallelExecutor,
    pub(crate) tokenizer: &'a dyn TokenCounter,
    pub(crate) token_cache: Option<&'a TokenCache>,
    pub(crate) tokenizer_cache_id: TokenizerCacheId,
    pub(crate) protocols: &'a ProtocolRegistry,
    pub(crate) harness_registry: &'a HarnessRegistry,
    pub(crate) usage_registry: &'a UsageRegistry,
    pub(crate) vision_registry: &'a VisionRegistry,
}

fn collect_detected_harnesses(chunks: &[ExtractedChunk]) -> Vec<String> {
    let mut seen: IndexSet<String> = IndexSet::new();
    for chunk in chunks {
        for outer in chunk.outer_harnesses() {
            if !outer.is_empty() {
                seen.insert(outer.clone());
            }
        }
        if let Some(h) = chunk.harness()
            && !h.is_empty()
        {
            seen.insert(h.to_string());
        }
    }
    seen.into_iter().collect()
}

fn compute_calibration_factor(
    chunks: &[ExtractedChunk],
    calibrated: &[CalibratedChunkTokens],
    counting_mode: CountingMode,
) -> Option<f64> {
    if counting_mode != CountingMode::Calibrated {
        return None;
    }
    let mut raw_sum = 0u128;
    let mut cal_sum = 0u128;
    for (chunk, cal) in chunks.iter().zip(calibrated.iter()) {
        if chunk.is_synthetic() {
            continue;
        }
        raw_sum += u128::from(chunk.raw_tokens);
        cal_sum += u128::from(cal.total);
    }
    if raw_sum == 0 {
        return None;
    }
    Some(round_4dp((cal_sum as f64) / (raw_sum as f64)))
}

fn calibrate_or_estimate_chunks(
    extracted: &mut ExtractedProtocolPayload,
    usage_metrics: &NormalizedUsage,
    rewritten_extra_bytes: Option<i64>,
    locale: Locale,
) -> (
    Vec<ExtractedChunk>,
    Vec<CalibratedChunkTokens>,
    u64,
    CountingMode,
) {
    let raw_chunks = std::mem::take(&mut extracted.chunks);
    if let Some(upstream_prompt) = usage_metrics.upstream_prompt_tokens {
        let outcome = calibrate_context_chunks(
            raw_chunks,
            upstream_prompt,
            usage_metrics.multimodal_tokens.as_ref(),
            rewritten_extra_bytes,
            extracted.held_history_ref.as_deref(),
            locale,
        );
        if let Some(syn_idx) = outcome.inserted_synthetic_idx {
            for group in &mut extracted.declared_tools {
                if group.chunk_idx >= syn_idx {
                    group.chunk_idx += 1;
                }
            }
        }
        return (
            outcome.chunks,
            outcome.tokens,
            upstream_prompt,
            CountingMode::Calibrated,
        );
    }

    let est_tokens: Vec<CalibratedChunkTokens> = raw_chunks
        .iter()
        .map(|c| {
            let total = c.raw_tokens;
            let media = c.modality_weights.total().min(total);
            CalibratedChunkTokens { total, media }
        })
        .collect();
    let est_total: u64 = est_tokens
        .iter()
        .fold(0u64, |acc, c| acc.saturating_add(c.total));
    (raw_chunks, est_tokens, est_total, CountingMode::Estimated)
}

fn build_parse_options<'a>(
    env: &'a AnalyzeEnv<'a>,
    input: &'a AnalysisInput,
    detail: AnalysisDetail,
    stream_full_spans: bool,
) -> BodyParseOptions<'a> {
    BodyParseOptions {
        max_body_bytes: env.max_body_bytes,
        max_dom_nodes: env.max_dom_nodes,
        fast_json_ingress: env.fast_json_ingress,
        uses_builtin_o200k: env.uses_builtin_o200k,
        bpe_max_threads: env.bpe_max_threads,
        parallel_executor: env.parallel_executor,
        token_cache: env.token_cache,
        tokenizer_cache_id: env.tokenizer_cache_id,
        protocols: env.protocols,
        request_endpoint: input.request_endpoint.as_deref(),
        capability: input.capability.as_deref(),
        detail,
        stream_full_spans,
    }
}

fn build_aggregate_options<'a>(
    env: &'a AnalyzeEnv<'a>,
    detail: AnalysisDetail,
    stream_full_spans: bool,
    has_cache_hit: bool,
    precomputed_stats: &'a PrecomputedTextStats,
) -> AggregateOptions<'a> {
    let include_content = detail == AnalysisDetail::Full;
    AggregateOptions {
        has_cache_hit,
        locale: env.locale,
        precomputed: precomputed_stats.has_entries().then_some(precomputed_stats),
        include_content,
        stream_full_spans: include_content && stream_full_spans,
        collect_telemetry: env.include_insights,
        max_content_chars: include_content.then_some(env.max_content_chars).flatten(),
        media_url_policy: env.media_url_policy,
        max_media_url_chars: env.max_media_url_chars,
        bpe_max_threads: env.bpe_max_threads,
        parallel_executor: env.parallel_executor,
    }
}

/// Analysis output paired with lockstep zero-copy streaming plans and validated raw input bytes.
pub(crate) struct StreamableAnalysis<'a> {
    pub(crate) report: AnalysisReport,
    pub(crate) stream_plans: Vec<ItemStreamPlan>,
    pub(crate) raw_body_bytes: Option<&'a [u8]>,
}

impl StreamableAnalysis<'_> {
    fn plain(report: AnalysisReport) -> Self {
        Self {
            report,
            stream_plans: Vec::new(),
            raw_body_bytes: None,
        }
    }
}

/// Runs the complete zero-I/O `spolia` analysis pipeline for one request.
pub(crate) fn run_analysis(
    env: &AnalyzeEnv<'_>,
    input: &AnalysisInput,
    raw_body: RawBody<'_>,
    detail: AnalysisDetail,
) -> AnalysisReport {
    run_analysis_core(env, input, raw_body, detail, false).report
}

/// Runs analysis preserving zero-copy raw span ranges for direct streaming JSON output.
pub(crate) fn run_analysis_for_json_stream<'a>(
    env: &AnalyzeEnv<'_>,
    input: &AnalysisInput,
    raw_body: RawBody<'a>,
    detail: AnalysisDetail,
) -> StreamableAnalysis<'a> {
    let stream_full = detail == AnalysisDetail::Full && env.fast_json_ingress;
    run_analysis_core(env, input, raw_body, detail, stream_full)
}

fn run_analysis_core<'a>(
    env: &AnalyzeEnv<'_>,
    input: &AnalysisInput,
    raw_body: RawBody<'a>,
    detail: AnalysisDetail,
    stream_full_spans: bool,
) -> StreamableAnalysis<'a> {
    let tokenizer_name = env.tokenizer.name();
    let usage_metrics = env
        .usage_registry
        .normalize_with_fallback(input, normalize_builtin_usage);

    let unsupported = |reason: String| {
        StreamableAnalysis::plain(build_degraded_analysis(
            input,
            &usage_metrics,
            false,
            CountingMode::Unsupported,
            Some(reason),
            tokenizer_name,
            env.locale,
        ))
    };

    if !env
        .protocols
        .supports_capability(input.capability.as_deref())
    {
        let cap = input.capability.as_deref().unwrap_or("");
        return unsupported(env.locale.format_unsupported_capability(cap));
    }

    if let Some(forced) = input.forced_counting_mode
        && matches!(
            forced,
            CountingMode::PayloadMissing | CountingMode::Truncated | CountingMode::Oversized
        )
    {
        return StreamableAnalysis::plain(build_degraded_analysis(
            input,
            &usage_metrics,
            true,
            forced,
            None,
            tokenizer_name,
            env.locale,
        ));
    }

    let parse_opts = build_parse_options(env, input, detail, stream_full_spans);
    let ParsedBody {
        val: parsed_val,
        elide_scope,
        stats: precomputed_stats,
        validated_bytes,
    } = match parse_and_validate_body(raw_body, &parse_opts) {
        Ok(val) => val,
        Err(degraded) => {
            return StreamableAnalysis::plain(build_degraded_analysis(
                input,
                &usage_metrics,
                true,
                degraded.into_counting_mode(),
                None,
                tokenizer_name,
                env.locale,
            ));
        }
    };

    let Value::Object(root_obj) = parsed_val else {
        return unsupported(env.locale.labels().unsupported_non_dialog.to_string());
    };

    let protocol = match env.protocols.resolve(&DetectContext {
        payload: &root_obj,
        request_endpoint: input.request_endpoint.as_deref(),
        capability: input.capability.as_deref(),
    }) {
        ProtocolResolution::Matched(proto) => proto,
        ProtocolResolution::RejectedNonDialog { reason } => {
            let msg =
                reason.unwrap_or_else(|| env.locale.labels().unsupported_non_dialog.to_string());
            return unsupported(msg);
        }
        ProtocolResolution::Unmatched => {
            return unsupported(env.locale.labels().unsupported_non_dialog.to_string());
        }
    };

    // Extract normalized RequestConfig BEFORE extract_owned consumes ownership of root_obj.
    let request_config = protocol.extract_request_config(&root_obj);

    let extract_ctx = ExtractContext::new(
        &input.model_name,
        input.upstream_model_name.as_deref(),
        env.locale,
        env.tokenizer,
        env.harness_registry,
        env.vision_registry,
    )
    .with_detail(detail)
    .with_elide_scope(elide_scope.with_precomputed(&precomputed_stats));
    let mut extracted = protocol.extract_owned(root_obj, &extract_ctx);
    let (chunks, calibrated, effective_prompt_tokens, counting_mode) = calibrate_or_estimate_chunks(
        &mut extracted,
        &usage_metrics,
        input.rewritten_extra_bytes,
        env.locale,
    );

    let detected_harnesses = collect_detected_harnesses(&chunks);
    let calibration_factor = compute_calibration_factor(&chunks, &calibrated, counting_mode);
    let cache_read = usage_metrics.cache_read_tokens.min(effective_prompt_tokens);
    let cache_slices = attribute_prefix_cache_slices(&calibrated, cache_read);
    let raw_volatile_signals = if env.include_insights {
        scan_leading_prefix_signals(&chunks)
    } else {
        Vec::new()
    };
    let active_stream = stream_full_spans && validated_bytes.is_some();
    let aggregated = aggregate_items_with_stats(
        chunks,
        &calibrated,
        &cache_slices,
        build_aggregate_options(
            env,
            detail,
            active_stream,
            cache_read > 0,
            &precomputed_stats,
        ),
    );
    let insights = env.include_insights.then(|| {
        build_insights(InsightsInput {
            aggregated: &aggregated,
            raw_volatile_signals,
            declared_tools: &extracted.declared_tools,
            called_tool_names: &extracted.called_tool_names,
            orphan_call_ids: extracted.orphan_call_ids,
            orphan_result_call_ids: extracted.orphan_result_call_ids,
            prompt_tokens: effective_prompt_tokens,
            cache_read_tokens: cache_read,
        })
    });
    let categories = build_categories(&aggregated.items, effective_prompt_tokens, env.locale);
    let context_window = sanitize_context_window(input.context_window);

    StreamableAnalysis {
        report: AnalysisReport {
            schema_version: SCHEMA_VERSION,
            supported: true,
            unsupported_reason: None,
            meta: AnalysisMeta {
                request_id: input.request_id.clone(),
                scope: input.scope.clone(),
                tags: input.tags.clone(),
                model_name: input.model_name.clone(),
                context_window,
                counting_mode,
                protocol: Some(protocol.id().to_string()),
                detected_harnesses,
                tokenizer: tokenizer_name.to_string(),
                calibration_factor,
            },
            request_config,
            summary: build_summary(input, effective_prompt_tokens, &usage_metrics),
            categories,
            items: aggregated.items,
            insights,
        },
        stream_plans: aggregated.stream_plans,
        raw_body_bytes: active_stream.then_some(validated_bytes).flatten(),
    }
}
