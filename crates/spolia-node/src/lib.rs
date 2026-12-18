//! Zero-external-macro Node-API v8 native addon for [`spolia`].
//!
//! Exposes type-tagged `TokenCache`, `BoundedParallelExecutor`, and `Engine` classes directly over
//! stable Node-API v8 (`NAPI_VERSION = 8`) for Node.js 18–26+, Bun, and Deno, supporting zero-copy
//! synchronous `Buffer`/`Uint8Array` analysis and UAF-immune `libuv` Promise offloading.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

mod async_stream;
mod async_stream_queue;
mod async_stream_wait;
mod async_work;
mod convert;
mod handles;
mod napi_sys;
mod napi_val;
mod stream_writer;

use std::ffi::CStr;
use std::ptr;
use std::sync::Arc;

use spolia::{AnalysisInput, EngineConfig, SCHEMA_VERSION};

use async_stream::{engine_analyze_dual_to_writer_async, engine_analyze_to_writer_async};
use async_work::{AsyncMode, enqueue_analyze_async};
use convert::{
    ParsedAnalyzeOptions, build_dual_analysis_js, build_hot_summary_js, build_media_outcome_js,
    parse_analyze_options,
};
use handles::{
    NativeEngine, ParsedEngineOptions, TAG_ENGINE, executor_active_workers, executor_ctor,
    executor_max_workers, get_args, napi_guard, parse_engine_options, token_cache_capacity,
    token_cache_clear, token_cache_ctor, token_cache_size, token_cache_stats, unwrap_tagged,
    with_tagged_this, wrap_tagged,
};
use napi_sys::{
    NAPI_AUTO_LENGTH, NAPI_NULL, NAPI_NUMBER, NAPI_STRING, NAPI_UNDEFINED, NapiApi,
    NapiCallbackInfo, NapiEnv, NapiPropertyDescriptor, NapiValue, check,
};
use napi_val::{
    JsBytes, extract_js_bytes, js_buffer_copy, js_str, js_typeof, read_utf8_string, set_prop,
};
use stream_writer::{engine_analyze_dual_to_writer, engine_analyze_to_writer};

/// Node-API ABI version advertised to the host runtime (`8`).
pub const NAPI_TARGET_VERSION: i32 = 8;

struct SyncAnalyzeArgs<'a> {
    engine: &'a NativeEngine,
    body: Option<JsBytes<'a>>,
    input: AnalysisInput,
    opts: ParsedAnalyzeOptions,
}

struct EngineCallFrame<'a> {
    engine: &'a NativeEngine,
    argc: usize,
    argv: [NapiValue; 3],
    body: Option<JsBytes<'a>>,
}

#[expect(unsafe_code)]
unsafe fn extract_engine_frame<'a>(
    api: &NapiApi,
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> Result<EngineCallFrame<'a>, (bool, String)> {
    let (argc, argv, this_arg) =
        unsafe { get_args::<3>(api, env, info) }.map_err(|e| (false, e))?;
    let engine =
        unsafe { unwrap_tagged::<NativeEngine>(api, env, this_arg, &TAG_ENGINE, "Engine") }?;
    let body = if argc >= 1 {
        unsafe { extract_js_bytes(api, env, argv[0]) }.map_err(|e| (true, e))?
    } else {
        None
    };
    Ok(EngineCallFrame {
        engine,
        argc,
        argv,
        body,
    })
}

#[expect(unsafe_code)]
unsafe fn parse_sync_analyze_args<'a>(
    api: &NapiApi,
    env: NapiEnv,
    info: NapiCallbackInfo,
    parse_opts: bool,
) -> Result<SyncAnalyzeArgs<'a>, (bool, String)> {
    let frame = unsafe { extract_engine_frame(api, env, info) }?;
    let env_bytes = if frame.argc >= 2 {
        unsafe { extract_js_bytes(api, env, frame.argv[1]) }.map_err(|e| (true, e))?
    } else {
        None
    };
    let opts = if parse_opts && frame.argc >= 3 {
        unsafe { parse_analyze_options(api, env, frame.argv[2]) }.map_err(|e| (true, e))?
    } else {
        ParsedAnalyzeOptions::default()
    };
    let input = AnalysisInput::from_envelope_json_bytes(env_bytes.as_ref().map(JsBytes::as_slice))
        .map_err(|e| (false, e.to_string()))?;
    Ok(SyncAnalyzeArgs {
        engine: frame.engine,
        body: frame.body,
        input,
        opts,
    })
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_ctor(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let (argc, argv, this_arg) =
            unsafe { get_args::<1>(api, env, info) }.map_err(|e| (false, e))?;
        let parsed = if argc >= 1 {
            unsafe { parse_engine_options(api, env, argv[0]) }?
        } else {
            ParsedEngineOptions {
                config: EngineConfig::new(),
                shared_cache: None,
                shared_exec: None,
            }
        };
        let engine = parsed
            .config
            .build_with_resources(parsed.shared_cache, parsed.shared_exec)
            .map_err(|e| (false, e.to_string()))?;
        unsafe {
            wrap_tagged(
                api,
                env,
                this_arg,
                NativeEngine(Arc::new(engine)),
                &TAG_ENGINE,
            )
        }
        .map_err(|e| (false, e))?;
        Ok(this_arg)
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_has_token_cache(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    unsafe {
        with_tagged_this::<NativeEngine, _>(env, info, &TAG_ENGINE, "Engine", |api, eng| {
            let mut out = ptr::null_mut();
            check(
                (api.get_boolean)(env, eng.0.token_cache().is_some(), &raw mut out),
                "napi_get_boolean",
            )
            .map_err(|e| (false, e))?;
            Ok(out)
        })
    }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_protocol_ids(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    unsafe {
        with_tagged_this::<NativeEngine, _>(env, info, &TAG_ENGINE, "Engine", |api, eng| {
            let ids = eng.0.protocol_ids();
            let mut arr = ptr::null_mut();
            check(
                (api.create_array_with_length)(env, ids.len(), &raw mut arr),
                "napi_create_array_with_length",
            )
            .map_err(|e| (false, e))?;
            for (idx, id) in ids.iter().enumerate() {
                let s = js_str(api, env, id).map_err(|e| (false, e))?;
                check(
                    (api.set_element)(env, arr, idx as u32, s),
                    "napi_set_element",
                )
                .map_err(|e| (false, e))?;
            }
            Ok(arr)
        })
    }
}

#[expect(unsafe_code)]
unsafe fn analyze_json_sync(env: NapiEnv, info: NapiCallbackInfo, as_string: bool) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let args = unsafe { parse_sync_analyze_args(api, env, info, true) }?;
        let json = args
            .engine
            .0
            .analyze_compressed_json_bytes(
                &args.input,
                args.body.as_ref().map(JsBytes::as_slice),
                args.opts.detail,
                args.opts.compact,
                args.opts.compression,
            )
            .map_err(|e| (false, e.to_string()))?;
        if as_string {
            let text = String::from_utf8(json).map_err(|e| (false, e.to_string()))?;
            unsafe { js_str(api, env, &text) }.map_err(|e| (false, e))
        } else {
            unsafe { js_buffer_copy(api, env, &json) }.map_err(|e| (false, e))
        }
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_analyze_dual(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let args = unsafe { parse_sync_analyze_args(api, env, info, true) }?;
        let dual = args
            .engine
            .0
            .analyze_dual_compressed_bytes(
                &args.input,
                args.body.as_ref().map(JsBytes::as_slice),
                args.opts.detail,
                args.opts.compact,
                args.opts.compression,
            )
            .map_err(|e| (false, e.to_string()))?;
        unsafe { build_dual_analysis_js(api, env, &dual) }.map_err(|e| (false, e))
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_analyze_json_bytes(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    unsafe { analyze_json_sync(env, info, false) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_analyze_json(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    unsafe { analyze_json_sync(env, info, true) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_analyze_hot_summary(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let args = unsafe { parse_sync_analyze_args(api, env, info, false) }?;
        let hot = args
            .engine
            .0
            .analyze_hot_summary_bytes(&args.input, args.body.as_ref().map(JsBytes::as_slice));
        unsafe { build_hot_summary_js(api, env, &hot) }.map_err(|e| (false, e))
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_extract_media(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let frame = unsafe { extract_engine_frame(api, env, info) }?;
        let slot = if frame.argc >= 2 {
            let ty = unsafe { js_typeof(api, env, frame.argv[1]) }.map_err(|e| (false, e))?;
            if ty == NAPI_UNDEFINED || ty == NAPI_NULL {
                0i64
            } else if ty == NAPI_NUMBER {
                let mut v = 0i64;
                check(
                    unsafe { (api.get_value_int64)(env, frame.argv[1], &raw mut v) },
                    "napi_get_value_int64",
                )
                .map_err(|e| (false, e))?;
                v
            } else {
                return Err((true, "`slot` must be an integer".into()));
            }
        } else {
            0i64
        };
        let endpoint = if frame.argc >= 3 {
            let ty = unsafe { js_typeof(api, env, frame.argv[2]) }.map_err(|e| (false, e))?;
            if ty == NAPI_UNDEFINED || ty == NAPI_NULL {
                None
            } else if ty == NAPI_STRING {
                Some(unsafe { read_utf8_string(api, env, frame.argv[2]) }.map_err(|e| (false, e))?)
            } else {
                return Err((true, "`endpoint` must be a string or undefined".into()));
            }
        } else {
            None
        };
        let outcome = frame.engine.0.extract_media_binary_bytes(
            frame.body.as_ref().map(JsBytes::as_slice),
            slot,
            endpoint.as_deref(),
        );
        unsafe { build_media_outcome_js(api, env, &outcome) }.map_err(|e| (false, e))
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
unsafe fn dispatch_async(env: NapiEnv, info: NapiCallbackInfo, kind: u8) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let frame = unsafe { extract_engine_frame(api, env, info) }?;
        let body = frame.body.map(JsBytes::into_owned);
        let env_bytes = if frame.argc >= 2 {
            unsafe { extract_js_bytes(api, env, frame.argv[1]) }
                .map_err(|e| (true, e))?
                .map(JsBytes::into_owned)
        } else {
            None
        };
        let mode = match kind {
            0 | 1 => {
                let opts = if frame.argc >= 3 {
                    unsafe { parse_analyze_options(api, env, frame.argv[2]) }
                        .map_err(|e| (true, e))?
                } else {
                    ParsedAnalyzeOptions::default()
                };
                if kind == 0 {
                    AsyncMode::Dual(opts)
                } else {
                    AsyncMode::JsonBytes(opts)
                }
            }
            _ => AsyncMode::HotSummary,
        };
        unsafe {
            enqueue_analyze_async(api, env, Arc::clone(&frame.engine.0), body, env_bytes, mode)
        }
        .map_err(|e| (false, e))
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_analyze_dual_async(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    unsafe { dispatch_async(env, info, 0) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_analyze_json_bytes_async(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe { dispatch_async(env, info, 1) }
}

#[expect(unsafe_code)]
unsafe extern "C" fn engine_analyze_hot_summary_async(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe { dispatch_async(env, info, 2) }
}

#[expect(unsafe_code)]
unsafe fn export_class(
    api: &NapiApi,
    env: NapiEnv,
    exports: NapiValue,
    name: &'static CStr,
    ctor: napi_sys::NapiCallback,
    methods: &[NapiPropertyDescriptor],
) -> Result<(), String> {
    let mut cls = ptr::null_mut();
    check(
        unsafe {
            (api.define_class)(
                env,
                name.as_ptr(),
                NAPI_AUTO_LENGTH,
                ctor,
                ptr::null_mut(),
                methods.len(),
                methods.as_ptr(),
                &raw mut cls,
            )
        },
        "napi_define_class",
    )?;
    unsafe { set_prop(api, env, exports, name, cls) }
}

/// Advertises Node-API ABI version `8` to Node.js, Bun, and Deno loaders.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub extern "C" fn node_api_module_get_api_version_v1() -> i32 {
    NAPI_TARGET_VERSION
}

/// Initializes and exports the `spolia-node` native module (`SCHEMA_VERSION`, `TokenCache`,
/// `BoundedParallelExecutor`, `Engine`).
///
/// # Safety
/// Must be invoked exclusively by a Node-API v8 compatible host runtime with valid `env`/`exports`.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn napi_register_module_v1(env: NapiEnv, exports: NapiValue) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let mut schema_val = ptr::null_mut();
        check(
            unsafe { (api.create_uint32)(env, SCHEMA_VERSION, &raw mut schema_val) },
            "SCHEMA_VERSION",
        )
        .map_err(|e| (false, e))?;
        unsafe { set_prop(api, env, exports, c"SCHEMA_VERSION", schema_val) }
            .map_err(|e| (false, e))?;

        unsafe {
            export_class(
                api,
                env,
                exports,
                c"TokenCache",
                token_cache_ctor,
                &[
                    NapiPropertyDescriptor::method(c"stats", token_cache_stats),
                    NapiPropertyDescriptor::method(c"clear", token_cache_clear),
                    NapiPropertyDescriptor::method(c"capacity", token_cache_capacity),
                    NapiPropertyDescriptor::method(c"size", token_cache_size),
                ],
            )
        }
        .map_err(|e| (false, e))?;

        unsafe {
            export_class(
                api,
                env,
                exports,
                c"BoundedParallelExecutor",
                executor_ctor,
                &[
                    NapiPropertyDescriptor::method(c"maxConcurrentWorkers", executor_max_workers),
                    NapiPropertyDescriptor::method(c"activeWorkers", executor_active_workers),
                ],
            )
        }
        .map_err(|e| (false, e))?;

        unsafe {
            export_class(
                api,
                env,
                exports,
                c"Engine",
                engine_ctor,
                &[
                    NapiPropertyDescriptor::method(c"hasTokenCache", engine_has_token_cache),
                    NapiPropertyDescriptor::method(c"protocolIds", engine_protocol_ids),
                    NapiPropertyDescriptor::method(c"analyzeDual", engine_analyze_dual),
                    NapiPropertyDescriptor::method(c"analyzeJsonBytes", engine_analyze_json_bytes),
                    NapiPropertyDescriptor::method(c"analyzeJson", engine_analyze_json),
                    NapiPropertyDescriptor::method(c"analyzeToWriter", engine_analyze_to_writer),
                    NapiPropertyDescriptor::method(
                        c"analyzeDualToWriter",
                        engine_analyze_dual_to_writer,
                    ),
                    NapiPropertyDescriptor::method(
                        c"analyzeToWriterAsync",
                        engine_analyze_to_writer_async,
                    ),
                    NapiPropertyDescriptor::method(
                        c"analyzeDualToWriterAsync",
                        engine_analyze_dual_to_writer_async,
                    ),
                    NapiPropertyDescriptor::method(
                        c"analyzeHotSummary",
                        engine_analyze_hot_summary,
                    ),
                    NapiPropertyDescriptor::method(c"extractMediaBinary", engine_extract_media),
                    NapiPropertyDescriptor::method(c"analyzeDualAsync", engine_analyze_dual_async),
                    NapiPropertyDescriptor::method(
                        c"analyzeJsonBytesAsync",
                        engine_analyze_json_bytes_async,
                    ),
                    NapiPropertyDescriptor::method(
                        c"analyzeHotSummaryAsync",
                        engine_analyze_hot_summary_async,
                    ),
                ],
            )
        }
        .map_err(|e| (false, e))?;

        Ok(exports)
    };
    unsafe { napi_guard(env, run) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advertises_node_api_v8() {
        assert_eq!(node_api_module_get_api_version_v1(), 8);
    }
}
