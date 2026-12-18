//! Multi-provider LLM usage JSON parser and single-pass normalizer preventing zero-shadowing.
//!
//! Normalizes multi-provider usage payloads in one pass without zero-value shadowing.

use std::borrow::Cow;

use indexmap::IndexMap;
use serde_json::Value;

use crate::registry::protocol::JsonObject;
use crate::registry::usage::NormalizedUsage;
use crate::types::{AnalysisInput, MULTIMODAL_KEYS};

const PROMPT_KEYS: [&str; 5] = [
    "prompt_tokens",
    "input_tokens",
    "inputTokens",
    "promptTokenCount",
    "prompt_token_count",
];
const COMPLETION_KEYS: [&str; 5] = [
    "completion_tokens",
    "output_tokens",
    "outputTokens",
    "candidatesTokenCount",
    "candidates_token_count",
];
const TOTAL_KEYS: [&str; 4] = [
    "total_tokens",
    "totalTokens",
    "totalTokenCount",
    "total_token_count",
];
const DETAIL_CONTAINER_KEYS: [&str; 4] = [
    "prompt_tokens_details",
    "input_tokens_details",
    "promptTokensDetails",
    "inputTokensDetails",
];
const NESTED_CACHE_READ_KEYS: [&str; 5] = [
    "cached_tokens",
    "cache_read_tokens",
    "cache_read_input_tokens",
    "cacheReadInputTokens",
    "cacheReadTokens",
];
const NESTED_CACHE_WRITE_KEYS: [&str; 5] = [
    "cache_write_tokens",
    "cache_creation_input_tokens",
    "cacheWriteInputTokens",
    "cacheCreationInputTokens",
    "cacheWriteTokens",
];
const MAX_SAFE_TOKEN_COUNT: u64 = 1_000_000_000_000;

fn has_direct_usage_keys(map: &JsonObject) -> bool {
    PROMPT_KEYS.iter().any(|k| map.contains_key(*k))
        || COMPLETION_KEYS.iter().any(|k| map.contains_key(*k))
        || TOTAL_KEYS.iter().any(|k| map.contains_key(*k))
        || map.contains_key("prompt_cache_hit_tokens")
        || map.contains_key("cacheReadInputTokens")
        || map.contains_key("cacheWriteInputTokens")
        || map.contains_key("cachedContentTokenCount")
        || map.contains_key("cached_content_token_count")
}

fn unwrap_usage_ref(map: &JsonObject) -> &JsonObject {
    if !has_direct_usage_keys(map)
        && let Some(inner) = map
            .get("usageMetadata")
            .or_else(|| map.get("usage_metadata"))
            .and_then(Value::as_object)
    {
        return inner;
    }
    map
}

/// Parses a `usage` JSON value, borrowing [`Value::Object`] payloads without cloning.
#[must_use]
pub(crate) fn parse_usage_cow(raw: &Value) -> Option<Cow<'_, JsonObject>> {
    match raw {
        Value::Object(map) => Some(Cow::Borrowed(unwrap_usage_ref(map))),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            let Value::Object(mut map) = serde_json::from_str::<Value>(trimmed).ok()? else {
                return None;
            };
            if !has_direct_usage_keys(&map)
                && let Some(Value::Object(inner)) = map
                    .swap_remove("usageMetadata")
                    .or_else(|| map.swap_remove("usage_metadata"))
            {
                return Some(Cow::Owned(inner));
            }
            Some(Cow::Owned(map))
        }
        _ => None,
    }
}

fn as_non_negative_u64(value: Option<&Value>) -> Option<u64> {
    let val = value?;
    match val {
        Value::Number(n) => n
            .as_u64()
            .filter(|&u| u <= MAX_SAFE_TOKEN_COUNT)
            .or_else(|| {
                n.as_i64()
                    .filter(|i| (0..=MAX_SAFE_TOKEN_COUNT as i64).contains(i))
                    .map(|i| i as u64)
            })
            .or_else(|| {
                n.as_f64()
                    .filter(|&f| f.is_finite() && (0.0..=MAX_SAFE_TOKEN_COUNT as f64).contains(&f))
                    .map(|f| f as u64)
            }),
        Value::String(s) => s
            .trim()
            .parse::<i128>()
            .ok()
            .filter(|v| (0..=i128::from(MAX_SAFE_TOKEN_COUNT)).contains(v))
            .map(|v| v as u64),
        _ => None,
    }
}

fn as_non_negative_i64(value: Option<i64>) -> Option<u64> {
    let v = value?;
    (0..=MAX_SAFE_TOKEN_COUNT as i64)
        .contains(&v)
        .then_some(v as u64)
}

fn first_positive_u64(mapping: &JsonObject, keys: &[&str]) -> Option<u64> {
    for &key in keys {
        if let Some(val) = as_non_negative_u64(mapping.get(key))
            && val > 0
        {
            return Some(val);
        }
    }
    None
}

fn resolve_cache_read_tokens(data: &AnalysisInput, usage: Option<&JsonObject>) -> u64 {
    if let Some(direct) = as_non_negative_i64(data.cache_read_tokens)
        && direct > 0
    {
        return direct;
    }
    let Some(usage) = usage else { return 0 };
    for detail_key in DETAIL_CONTAINER_KEYS {
        if let Some(details) = usage.get(detail_key).and_then(Value::as_object)
            && let Some(found) = first_positive_u64(details, &NESTED_CACHE_READ_KEYS)
        {
            return found;
        }
    }
    if let Some(found) = first_positive_u64(
        usage,
        &[
            "prompt_cache_hit_tokens",
            "cached_tokens",
            "num_cached_tokens",
            "cache_read_input_tokens",
            "cache_read_tokens",
            "cacheReadInputTokens",
            "cacheReadTokens",
            "cachedContentTokenCount",
            "cached_content_token_count",
        ],
    ) {
        return found;
    }
    if let Some(arr) = usage
        .get("cacheTokensDetails")
        .or_else(|| usage.get("cache_tokens_details"))
        .and_then(Value::as_array)
    {
        let mut total_cached = 0u64;
        for entry in arr {
            if let Some(obj) = entry.as_object()
                && let Some(cnt) = first_positive_u64(obj, &["tokenCount", "token_count"])
            {
                total_cached = total_cached.saturating_add(cnt);
            }
        }
        if total_cached > 0 {
            return total_cached;
        }
    }
    0
}

fn resolve_cache_write_tokens(usage: Option<&JsonObject>) -> u64 {
    let Some(usage) = usage else { return 0 };
    for detail_key in DETAIL_CONTAINER_KEYS {
        if let Some(details) = usage.get(detail_key).and_then(Value::as_object)
            && let Some(found) = first_positive_u64(details, &NESTED_CACHE_WRITE_KEYS)
        {
            return found;
        }
    }
    if let Some(found) = first_positive_u64(usage, &NESTED_CACHE_WRITE_KEYS) {
        return found;
    }
    if let Some(cc) = usage.get("cache_creation").and_then(Value::as_object) {
        let total = as_non_negative_u64(cc.get("ephemeral_5m_input_tokens"))
            .unwrap_or(0)
            .saturating_add(as_non_negative_u64(cc.get("ephemeral_1h_input_tokens")).unwrap_or(0));
        if total > 0 {
            return total;
        }
    }
    0
}

fn resolve_reasoning_tokens(usage: Option<&JsonObject>) -> Option<u64> {
    let usage = usage?;
    let mut saw_zero = false;
    for detail_key in ["completion_tokens_details", "output_tokens_details"] {
        let Some(details) = usage.get(detail_key).and_then(Value::as_object) else {
            continue;
        };
        for key in ["reasoning_tokens", "thinking_tokens", "thought_tokens"] {
            if let Some(val) = as_non_negative_u64(details.get(key)) {
                if val > 0 {
                    return Some(val);
                }
                saw_zero = true;
            }
        }
    }
    for key in [
        "reasoning_tokens",
        "thinking_tokens",
        "thoughtsTokenCount",
        "thoughts_token_count",
    ] {
        if let Some(val) = as_non_negative_u64(usage.get(key)) {
            if val > 0 {
                return Some(val);
            }
            saw_zero = true;
        }
    }
    saw_zero.then_some(0)
}

fn resolve_separate_top_level_thoughts(usage: Option<&JsonObject>) -> u64 {
    let Some(usage) = usage else { return 0 };
    if usage
        .get("completion_tokens_details")
        .is_some_and(Value::is_object)
        || usage
            .get("output_tokens_details")
            .is_some_and(Value::is_object)
    {
        return 0;
    }
    first_positive_u64(usage, &["thoughtsTokenCount", "thoughts_token_count"]).unwrap_or(0)
}

fn resolve_gemini_tool_use_prompt_tokens(usage: Option<&JsonObject>) -> u64 {
    usage
        .and_then(|u| {
            first_positive_u64(
                u,
                &["toolUsePromptTokenCount", "tool_use_prompt_token_count"],
            )
        })
        .unwrap_or(0)
}

fn normalize_gemini_modality(raw: &str) -> Option<&'static str> {
    let upper = raw.trim().to_ascii_uppercase();
    let stripped = upper.strip_prefix("MEDIA_MODALITY_").unwrap_or(&upper);
    match stripped {
        "IMAGE" => Some("image"),
        "AUDIO" => Some("audio"),
        "VIDEO" => Some("video"),
        "DOCUMENT" => Some("document"),
        _ => None,
    }
}

fn resolve_multimodal_tokens(usage: Option<&JsonObject>) -> Option<IndexMap<String, u64>> {
    let usage = usage?;
    let mut containers: Vec<&JsonObject> = Vec::with_capacity(3);
    for detail_key in ["prompt_tokens_details", "input_tokens_details"] {
        if let Some(detail) = usage.get(detail_key).and_then(Value::as_object) {
            containers.push(detail);
        }
    }
    containers.push(usage);

    let mut result: IndexMap<String, u64> = IndexMap::new();
    for container in containers {
        if let Some(nested) = container
            .get("multimodal_tokens")
            .and_then(Value::as_object)
        {
            for modality in MULTIMODAL_KEYS {
                if result.contains_key(modality) {
                    continue;
                }
                let suffixed = format!("{modality}_tokens");
                if let Some(value) = first_positive_u64(nested, &[modality, &suffixed]) {
                    result.insert(modality.to_string(), value);
                }
            }
        }
        for modality in MULTIMODAL_KEYS {
            if result.contains_key(modality) {
                continue;
            }
            let suffixed = format!("{modality}_tokens");
            if let Some(value) = as_non_negative_u64(container.get(&suffixed))
                && value > 0
            {
                result.insert(modality.to_string(), value);
            }
        }
    }
    if let Some(details_arr) = usage
        .get("promptTokensDetails")
        .or_else(|| usage.get("prompt_tokens_details"))
        .and_then(Value::as_array)
    {
        let mut sums = [0u64; MULTIMODAL_KEYS.len()];
        for entry in details_arr {
            let Some(obj) = entry.as_object() else {
                continue;
            };
            let Some(modality_raw) = obj.get("modality").and_then(Value::as_str) else {
                continue;
            };
            let Some(modality) = normalize_gemini_modality(modality_raw) else {
                continue;
            };
            let Some(cnt) = first_positive_u64(obj, &["tokenCount", "token_count"]) else {
                continue;
            };
            if let Some(slot_idx) = MULTIMODAL_KEYS.iter().position(|&k| k == modality) {
                sums[slot_idx] = sums[slot_idx].saturating_add(cnt);
            }
        }
        for (modality, sum) in MULTIMODAL_KEYS.into_iter().zip(sums) {
            if sum > 0 && !result.contains_key(modality) {
                result.insert(modality.to_string(), sum);
            }
        }
    }
    (!result.is_empty()).then_some(result)
}

fn has_nested_cache_details(usage: &JsonObject) -> bool {
    DETAIL_CONTAINER_KEYS.iter().any(|key| {
        usage.get(*key).and_then(Value::as_object).is_some_and(|d| {
            first_positive_u64(d, &NESTED_CACHE_READ_KEYS).is_some()
                || first_positive_u64(d, &NESTED_CACHE_WRITE_KEYS).is_some()
        })
    })
}

fn has_anthropic_exclusive_cache_markers(
    raw_prompt: u64,
    cache_total: u64,
    usage: Option<&JsonObject>,
) -> bool {
    let Some(u) = usage else {
        return false;
    };
    if has_nested_cache_details(u) {
        return false;
    }
    let has_exclusive_top_cache = first_positive_u64(
        u,
        &[
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
            "cacheReadInputTokens",
            "cacheWriteInputTokens",
            "cacheCreationInputTokens",
        ],
    )
    .is_some()
        || u.get("cache_creation")
            .and_then(Value::as_object)
            .is_some_and(|cc| {
                first_positive_u64(
                    cc,
                    &["ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"],
                )
                .is_some()
            });
    if !has_exclusive_top_cache {
        return false;
    }
    let u_in = first_positive_u64(u, &["input_tokens", "inputTokens"]);
    if as_non_negative_u64(u.get("prompt_tokens")).is_some_and(|v| v > 0) && u_in.is_none() {
        return false;
    }
    if let Some(u_in) = u_in
        && raw_prompt == u_in.saturating_add(cache_total)
    {
        return false;
    }
    true
}

fn is_exclusive_prompt_count(
    raw_prompt: u64,
    cache_total: u64,
    total: Option<u64>,
    explicit_comp: Option<u64>,
    gemini_extra: u64,
    usage: Option<&JsonObject>,
) -> bool {
    if raw_prompt < cache_total {
        return true;
    }
    if let (Some(total_val), Some(comp_val)) = (total, explicit_comp) {
        if raw_prompt.saturating_add(comp_val) == total_val {
            return false;
        }
        if gemini_extra > 0
            && raw_prompt
                .saturating_add(comp_val)
                .saturating_add(gemini_extra)
                == total_val
        {
            return false;
        }
        if raw_prompt
            .saturating_add(cache_total)
            .saturating_add(comp_val)
            .saturating_add(gemini_extra)
            == total_val
        {
            return true;
        }
    }
    has_anthropic_exclusive_cache_markers(raw_prompt, cache_total, usage)
}

/// Normalizes prompt, completion, cache read/write, reasoning, and multimodal token counts in one pass.
#[must_use]
pub fn normalize_builtin_usage(data: &AnalysisInput) -> NormalizedUsage {
    let usage_cow = data.usage.as_ref().and_then(parse_usage_cow);
    let usage = usage_cow.as_deref();
    let cache_read = resolve_cache_read_tokens(data, usage);
    let cache_write = resolve_cache_write_tokens(usage);
    let cache_total = cache_read.saturating_add(cache_write);
    let total = usage.and_then(|u| first_positive_u64(u, &TOTAL_KEYS));

    let direct_comp = as_non_negative_i64(data.completion_tokens);
    let mut explicit_comp = direct_comp.filter(|&v| v > 0);
    let saw_column_comp_zero = direct_comp == Some(0);
    let mut saw_usage_comp_zero = false;
    let mut saw_non_gemini_comp_zero = false;
    let mut comp_from_gemini_candidates = false;
    if explicit_comp.is_none()
        && let Some(u) = usage
    {
        for key in ["completion_tokens", "output_tokens", "outputTokens"] {
            if let Some(val) = as_non_negative_u64(u.get(key)) {
                if val > 0 {
                    explicit_comp = Some(val);
                    break;
                }
                saw_usage_comp_zero = true;
                saw_non_gemini_comp_zero = true;
            }
        }
        if explicit_comp.is_none() {
            for key in ["candidatesTokenCount", "candidates_token_count"] {
                if let Some(val) = as_non_negative_u64(u.get(key)) {
                    comp_from_gemini_candidates = true;
                    if val > 0 {
                        explicit_comp = Some(val);
                        break;
                    }
                    saw_usage_comp_zero = true;
                }
            }
        }
    }

    let separate_top_thoughts = resolve_separate_top_level_thoughts(usage);
    let tool_use_prompt = resolve_gemini_tool_use_prompt_tokens(usage);
    let gemini_extra = separate_top_thoughts.saturating_add(tool_use_prompt);

    let direct_prompt = as_non_negative_i64(data.prompt_tokens);
    let mut raw_prompt = direct_prompt.filter(|&v| v > 0);
    let mut has_real_prompt_source = raw_prompt.is_some();
    let mut prompt_adjusted = false;
    let mut from_deepseek_hit_miss = false;

    if raw_prompt.is_none()
        && let Some(u) = usage
    {
        if let Some(found_prompt) = first_positive_u64(u, &PROMPT_KEYS) {
            raw_prompt = Some(found_prompt);
            has_real_prompt_source = true;
            prompt_adjusted = direct_prompt == Some(0);
        } else {
            let ds_hit = as_non_negative_u64(u.get("prompt_cache_hit_tokens")).unwrap_or(0);
            let ds_miss = as_non_negative_u64(u.get("prompt_cache_miss_tokens")).unwrap_or(0);
            let ds_sum = ds_hit.saturating_add(ds_miss);
            if ds_sum > 0 {
                raw_prompt = Some(ds_sum);
                has_real_prompt_source = true;
                prompt_adjusted = true;
                from_deepseek_hit_miss = true;
            } else if let (Some(total_val), Some(comp_val)) = (total, explicit_comp) {
                let non_prompt_top = comp_val.saturating_add(gemini_extra);
                if total_val > non_prompt_top {
                    raw_prompt = Some(total_val - non_prompt_top);
                    has_real_prompt_source = true;
                    prompt_adjusted = true;
                }
            }
        }
    }

    let upstream_prompt = match raw_prompt {
        None => {
            prompt_adjusted = cache_total > 0;
            (cache_total > 0).then_some(cache_total)
        }
        Some(rp) if from_deepseek_hit_miss || cache_total == 0 => Some(rp),
        Some(rp)
            if is_exclusive_prompt_count(
                rp,
                cache_total,
                total,
                explicit_comp,
                gemini_extra,
                usage,
            ) =>
        {
            prompt_adjusted = true;
            Some(rp.saturating_add(cache_total))
        }
        Some(rp) => Some(rp),
    };

    let completion_tokens = if let Some(comp) = explicit_comp {
        if comp_from_gemini_candidates {
            Some(comp.saturating_add(separate_top_thoughts))
        } else {
            Some(comp)
        }
    } else if comp_from_gemini_candidates {
        Some(separate_top_thoughts)
    } else if !saw_usage_comp_zero
        && let Some(total_val) = total
        && has_real_prompt_source
    {
        if let Some(up) = upstream_prompt
            && total_val > up.saturating_add(tool_use_prompt)
        {
            Some(total_val - up.saturating_add(tool_use_prompt))
        } else if let Some(rp) = raw_prompt
            && cache_total > 0
            && rp < cache_total
            && total_val > rp.saturating_add(tool_use_prompt)
        {
            Some(total_val - rp.saturating_add(tool_use_prompt))
        } else if !saw_non_gemini_comp_zero && separate_top_thoughts > 0 {
            Some(separate_top_thoughts)
        } else if saw_column_comp_zero {
            Some(0)
        } else {
            None
        }
    } else if !saw_non_gemini_comp_zero && separate_top_thoughts > 0 {
        Some(separate_top_thoughts)
    } else if saw_column_comp_zero || saw_usage_comp_zero {
        Some(0)
    } else {
        None
    };

    NormalizedUsage {
        upstream_prompt_tokens: upstream_prompt,
        completion_tokens,
        cache_read_tokens: cache_read,
        cache_write_tokens: cache_write,
        reasoning_tokens: resolve_reasoning_tokens(usage),
        multimodal_tokens: resolve_multimodal_tokens(usage),
        prompt_adjusted,
    }
}
