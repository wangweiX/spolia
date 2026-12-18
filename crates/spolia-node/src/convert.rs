//! JavaScript value conversion helpers for `spolia-node`.
//!
//! Translates `spolia` telemetry structs, dual-track outputs, media binary outcomes, and option
//! objects across the Node-API v8 boundary with camelCase JS ergonomics.

use std::ffi::CStr;
use std::ptr;

use spolia::types::CATEGORY_ORDER;
use spolia::{
    AnalysisDetail, CompressionOptions, DEFAULT_COMPRESSION_LEVEL, DualTrackOutput,
    MediaBinaryOutcome, ReportHotSummary, StreamCompression, TokenCacheStats,
};

use crate::napi_sys::{
    NAPI_BOOLEAN, NAPI_NULL, NAPI_NUMBER, NAPI_OBJECT, NAPI_STRING, NAPI_UNDEFINED, NapiApi,
    NapiEnv, NapiValue, check,
};
use crate::napi_val::{js_buffer_copy, js_null, js_str, js_typeof, read_utf8_string, set_prop};

#[expect(unsafe_code)]
unsafe fn js_f64(api: &NapiApi, env: NapiEnv, v: f64) -> Result<NapiValue, String> {
    let mut out = ptr::null_mut();
    check(
        unsafe { (api.create_double)(env, v, &raw mut out) },
        "napi_create_double",
    )?;
    Ok(out)
}

#[expect(unsafe_code)]
unsafe fn js_u64_num(api: &NapiApi, env: NapiEnv, v: u64) -> Result<NapiValue, String> {
    unsafe { js_f64(api, env, v as f64) }
}

#[expect(unsafe_code)]
unsafe fn js_opt_u64_num(api: &NapiApi, env: NapiEnv, v: Option<u64>) -> Result<NapiValue, String> {
    match v {
        Some(n) => unsafe { js_u64_num(api, env, n) },
        None => unsafe { js_null(api, env) },
    }
}

#[expect(unsafe_code)]
unsafe fn js_opt_f64(api: &NapiApi, env: NapiEnv, v: Option<f64>) -> Result<NapiValue, String> {
    match v {
        Some(n) => unsafe { js_f64(api, env, n) },
        None => unsafe { js_null(api, env) },
    }
}

#[expect(unsafe_code)]
unsafe fn js_opt_str(api: &NapiApi, env: NapiEnv, v: Option<&str>) -> Result<NapiValue, String> {
    match v {
        Some(s) => unsafe { js_str(api, env, s) },
        None => unsafe { js_null(api, env) },
    }
}

#[expect(unsafe_code)]
unsafe fn js_bool(api: &NapiApi, env: NapiEnv, v: bool) -> Result<NapiValue, String> {
    let mut out = ptr::null_mut();
    check(
        unsafe { (api.get_boolean)(env, v, &raw mut out) },
        "napi_get_boolean",
    )?;
    Ok(out)
}

#[expect(unsafe_code)]
unsafe fn js_u32(api: &NapiApi, env: NapiEnv, v: u32) -> Result<NapiValue, String> {
    let mut out = ptr::null_mut();
    check(
        unsafe { (api.create_uint32)(env, v, &raw mut out) },
        "napi_create_uint32",
    )?;
    Ok(out)
}

#[expect(unsafe_code)]
unsafe fn js_object(api: &NapiApi, env: NapiEnv) -> Result<NapiValue, String> {
    let mut out = ptr::null_mut();
    check(
        unsafe { (api.create_object)(env, &raw mut out) },
        "napi_create_object",
    )?;
    Ok(out)
}

#[expect(unsafe_code)]
pub(crate) unsafe fn build_token_cache_stats_js(
    api: &NapiApi,
    env: NapiEnv,
    stats: TokenCacheStats,
) -> Result<NapiValue, String> {
    let obj = unsafe { js_object(api, env) }?;
    unsafe {
        set_prop(api, env, obj, c"hits", js_u64_num(api, env, stats.hits)?)?;
        set_prop(
            api,
            env,
            obj,
            c"misses",
            js_u64_num(api, env, stats.misses)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"bypassed",
            js_u64_num(api, env, stats.bypassed)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"evictions",
            js_u64_num(api, env, stats.evictions)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"entries",
            js_u64_num(api, env, stats.entries as u64)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"capacity",
            js_u64_num(api, env, stats.capacity as u64)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"hitRate",
            js_f64(api, env, stats.hit_rate())?,
        )?;
    }
    Ok(obj)
}

#[expect(unsafe_code)]
unsafe fn build_hot_summary_arrays(
    api: &NapiApi,
    env: NapiEnv,
    src: &ReportHotSummary,
) -> Result<(NapiValue, NapiValue, NapiValue), String> {
    let mut harnesses_arr = ptr::null_mut();
    check(
        unsafe {
            (api.create_array_with_length)(
                env,
                src.detected_harnesses.len(),
                &raw mut harnesses_arr,
            )
        },
        "napi_create_array_with_length(harnesses)",
    )?;
    for (idx, h) in src.detected_harnesses.iter().enumerate() {
        let val = unsafe { js_str(api, env, h) }?;
        check(
            unsafe { (api.set_element)(env, harnesses_arr, idx as u32, val) },
            "napi_set_element(harnesses)",
        )?;
    }

    let mut cat_arr = ptr::null_mut();
    check(
        unsafe { (api.create_array_with_length)(env, src.category_tokens.len(), &raw mut cat_arr) },
        "napi_create_array_with_length(categories)",
    )?;
    let cat_map = unsafe { js_object(api, env) }?;
    let cat_keys: [&CStr; 7] = [
        c"system",
        c"tool",
        c"skill",
        c"file",
        c"tool_call",
        c"tool_result",
        c"message",
    ];
    debug_assert_eq!(cat_keys.len(), CATEGORY_ORDER.len());
    for (idx, (&key, &tokens)) in cat_keys.iter().zip(src.category_tokens.iter()).enumerate() {
        let num = unsafe { js_u64_num(api, env, tokens) }?;
        check(
            unsafe { (api.set_element)(env, cat_arr, idx as u32, num) },
            "napi_set_element(categories)",
        )?;
        unsafe { set_prop(api, env, cat_map, key, num) }?;
    }
    Ok((harnesses_arr, cat_arr, cat_map))
}

#[expect(unsafe_code)]
unsafe fn set_hot_summary_token_props(
    api: &NapiApi,
    env: NapiEnv,
    obj: NapiValue,
    src: &ReportHotSummary,
) -> Result<(), String> {
    unsafe {
        set_prop(
            api,
            env,
            obj,
            c"calibrationFactor",
            js_opt_f64(api, env, src.calibration_factor)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"contextWindow",
            js_opt_u64_num(api, env, src.context_window)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"promptTokens",
            js_u64_num(api, env, src.prompt_tokens)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"completionTokens",
            js_opt_u64_num(api, env, src.completion_tokens)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"remainingTokens",
            js_opt_u64_num(api, env, src.remaining_tokens)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"windowUsageRate",
            js_opt_f64(api, env, src.window_usage_rate)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"healthStatus",
            js_opt_str(
                api,
                env,
                src.health_status.map(spolia::HealthStatus::as_str),
            )?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"cacheReadTokens",
            js_u64_num(api, env, src.cache_read_tokens)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"cacheWriteTokens",
            js_u64_num(api, env, src.cache_write_tokens)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"newInputTokens",
            js_u64_num(api, env, src.new_input_tokens)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"cacheHitRate",
            js_opt_f64(api, env, src.cache_hit_rate)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"reasoningTokens",
            js_opt_u64_num(api, env, src.reasoning_tokens)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"itemCount",
            js_u64_num(api, env, src.item_count as u64)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"mediaCount",
            js_u64_num(api, env, src.media_count as u64)?,
        )?;
    }
    Ok(())
}

#[expect(unsafe_code)]
pub(crate) unsafe fn build_hot_summary_js(
    api: &NapiApi,
    env: NapiEnv,
    src: &ReportHotSummary,
) -> Result<NapiValue, String> {
    let obj = unsafe { js_object(api, env) }?;
    let (harnesses_arr, cat_arr, cat_map) = unsafe { build_hot_summary_arrays(api, env, src) }?;
    unsafe {
        set_prop(
            api,
            env,
            obj,
            c"schemaVersion",
            js_u32(api, env, src.schema_version)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"supported",
            js_bool(api, env, src.supported)?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"unsupportedReason",
            js_opt_str(api, env, src.unsupported_reason.as_deref())?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"countingMode",
            js_str(api, env, src.counting_mode.as_str())?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"protocol",
            js_opt_str(api, env, src.protocol.as_deref())?,
        )?;
        set_prop(
            api,
            env,
            obj,
            c"tokenizer",
            js_str(api, env, &src.tokenizer)?,
        )?;
        set_prop(api, env, obj, c"detectedHarnesses", harnesses_arr)?;
        set_prop(api, env, obj, c"categoryTokens", cat_arr)?;
        set_prop(api, env, obj, c"categoryMap", cat_map)?;
        set_hot_summary_token_props(api, env, obj, src)?;
    }
    Ok(obj)
}

#[expect(unsafe_code)]
pub(crate) unsafe fn build_dual_analysis_js(
    api: &NapiApi,
    env: NapiEnv,
    dual: &DualTrackOutput,
) -> Result<NapiValue, String> {
    let obj = unsafe { js_object(api, env) }?;
    let json_buf = unsafe { js_buffer_copy(api, env, &dual.json) }?;
    let summary_js = unsafe { build_hot_summary_js(api, env, &dual.summary) }?;
    unsafe {
        set_prop(api, env, obj, c"jsonBytes", json_buf)?;
        set_prop(api, env, obj, c"summary", summary_js)?;
    }
    Ok(obj)
}

#[expect(unsafe_code)]
pub(crate) unsafe fn build_media_outcome_js(
    api: &NapiApi,
    env: NapiEnv,
    outcome: &MediaBinaryOutcome,
) -> Result<NapiValue, String> {
    let obj = unsafe { js_object(api, env) }?;
    unsafe {
        set_prop(
            api,
            env,
            obj,
            c"status",
            js_str(api, env, outcome.status.as_str())?,
        )?;
    }
    match outcome.media {
        Some(ref media) => unsafe {
            set_prop(
                api,
                env,
                obj,
                c"slot",
                js_u64_num(api, env, media.slot as u64)?,
            )?;
            set_prop(
                api,
                env,
                obj,
                c"mediaType",
                js_str(api, env, media.media_type.as_str())?,
            )?;
            set_prop(
                api,
                env,
                obj,
                c"mimeType",
                js_str(api, env, &media.mime_type)?,
            )?;
            set_prop(
                api,
                env,
                obj,
                c"data",
                js_buffer_copy(api, env, &media.data)?,
            )?;
        },
        None => unsafe {
            let null_val = js_null(api, env)?;
            set_prop(api, env, obj, c"slot", null_val)?;
            set_prop(api, env, obj, c"mediaType", null_val)?;
            set_prop(api, env, obj, c"mimeType", null_val)?;
            set_prop(api, env, obj, c"data", null_val)?;
        },
    }
    Ok(obj)
}

#[derive(Clone, Copy)]
pub(crate) struct ParsedAnalyzeOptions {
    pub(crate) detail: Option<AnalysisDetail>,
    pub(crate) compact: bool,
    pub(crate) compression: CompressionOptions,
}

impl Default for ParsedAnalyzeOptions {
    fn default() -> Self {
        Self {
            detail: None,
            compact: true,
            compression: CompressionOptions::none(),
        }
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn parse_analyze_options(
    api: &NapiApi,
    env: NapiEnv,
    opt_val: NapiValue,
) -> Result<ParsedAnalyzeOptions, String> {
    if opt_val.is_null() {
        return Ok(ParsedAnalyzeOptions::default());
    }
    let ty = unsafe { js_typeof(api, env, opt_val) }?;
    if ty == NAPI_UNDEFINED || ty == NAPI_NULL {
        return Ok(ParsedAnalyzeOptions::default());
    }
    if ty != NAPI_OBJECT {
        return Err("analyze options must be an object or undefined".into());
    }
    let summary_only = unsafe { read_opt_bool_prop(api, env, opt_val, c"summaryOnly") }?;
    let compact = unsafe { read_opt_bool_prop(api, env, opt_val, c"compact") }?.unwrap_or(true);
    let codec_name = unsafe { read_opt_str_prop(api, env, opt_val, c"compression") }?;
    let codec = match codec_name {
        Some(ref name) => StreamCompression::parse_ascii(name).ok_or_else(|| {
            format!(
                "option `compression` must be 'none', 'gzip', 'zlib', or 'deflate' (got '{name}')"
            )
        })?,
        None => StreamCompression::None,
    };
    let level = unsafe { read_opt_u32_prop(api, env, opt_val, c"compressionLevel") }?
        .unwrap_or(DEFAULT_COMPRESSION_LEVEL);
    let compression = CompressionOptions::with_level(codec, level).map_err(|e| e.to_string())?;
    let detail = summary_only.map(|flag| {
        if flag {
            AnalysisDetail::SummaryOnly
        } else {
            AnalysisDetail::Full
        }
    });
    Ok(ParsedAnalyzeOptions {
        detail,
        compact,
        compression,
    })
}

#[expect(unsafe_code)]
unsafe fn read_opt_typed_prop(
    api: &NapiApi,
    env: NapiEnv,
    obj: NapiValue,
    key: &'static CStr,
    expected_ty: i32,
    expected_desc: &str,
) -> Result<Option<NapiValue>, String> {
    let mut prop = ptr::null_mut();
    check(
        unsafe { (api.get_named_property)(env, obj, key.as_ptr(), &raw mut prop) },
        "napi_get_named_property",
    )?;
    let ty = unsafe { js_typeof(api, env, prop) }?;
    if ty == NAPI_UNDEFINED || ty == NAPI_NULL {
        return Ok(None);
    }
    if ty != expected_ty {
        return Err(format!(
            "option `{}` must be {expected_desc}",
            key.to_string_lossy()
        ));
    }
    Ok(Some(prop))
}

#[expect(unsafe_code)]
unsafe fn read_opt_str_prop(
    api: &NapiApi,
    env: NapiEnv,
    obj: NapiValue,
    key: &'static CStr,
) -> Result<Option<String>, String> {
    let Some(prop) = (unsafe { read_opt_typed_prop(api, env, obj, key, NAPI_STRING, "a string") })?
    else {
        return Ok(None);
    };
    unsafe { read_utf8_string(api, env, prop) }.map(Some)
}

#[expect(unsafe_code)]
unsafe fn read_opt_u32_prop(
    api: &NapiApi,
    env: NapiEnv,
    obj: NapiValue,
    key: &'static CStr,
) -> Result<Option<u32>, String> {
    let Some(prop) = (unsafe {
        read_opt_typed_prop(
            api,
            env,
            obj,
            key,
            NAPI_NUMBER,
            "an integer between 0 and 9",
        )
    })?
    else {
        return Ok(None);
    };
    let mut raw = 0i64;
    check(
        unsafe { (api.get_value_int64)(env, prop, &raw mut raw) },
        "napi_get_value_int64",
    )?;
    u32::try_from(raw)
        .map(Some)
        .map_err(|_| format!("option `{}` must be >= 0", key.to_string_lossy()))
}

#[expect(unsafe_code)]
unsafe fn read_opt_bool_prop(
    api: &NapiApi,
    env: NapiEnv,
    obj: NapiValue,
    key: &'static CStr,
) -> Result<Option<bool>, String> {
    let Some(prop) =
        (unsafe { read_opt_typed_prop(api, env, obj, key, NAPI_BOOLEAN, "a boolean") })?
    else {
        return Ok(None);
    };
    let mut value = false;
    check(
        unsafe { (api.get_value_bool)(env, prop, &raw mut value) },
        "napi_get_value_bool",
    )?;
    Ok(Some(value))
}
