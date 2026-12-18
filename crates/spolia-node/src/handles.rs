//! Type-tagged native handle wrapping, callback guards, and resource classes for `spolia-node`.
//!
//! Encapsulates 128-bit Node-API v8 type-tag checks (`TAG_TOKEN_CACHE`, `TAG_EXECUTOR`,
//! `TAG_ENGINE`), panic-catching callback guards, and `TokenCache` / `BoundedParallelExecutor`
//! JS class implementations.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;

use spolia::{
    BoundedParallelExecutor, DEFAULT_TOKEN_CACHE_CAPACITY, Engine, EngineConfig, ParallelExecutor,
    TokenCache,
};

use crate::convert::build_token_cache_stats_js;
use crate::napi_sys::{
    NAPI_NULL, NAPI_NUMBER, NAPI_OBJECT, NAPI_OK, NAPI_STRING, NAPI_UNDEFINED, NapiApi,
    NapiCallbackInfo, NapiEnv, NapiTypeTag, NapiValue, check, napi_api,
};
use crate::napi_val::{
    extract_js_bytes, js_typeof, js_undefined, read_utf8_string, throw_js_error,
};

pub(crate) const TAG_TOKEN_CACHE: NapiTypeTag = NapiTypeTag {
    lower: 0x7370_6f6c_5f74_6b63,
    upper: 0x9b12_4e87_a301_0001,
};
pub(crate) const TAG_EXECUTOR: NapiTypeTag = NapiTypeTag {
    lower: 0x7370_6f6c_5f65_7865,
    upper: 0x9b12_4e87_a301_0002,
};
pub(crate) const TAG_ENGINE: NapiTypeTag = NapiTypeTag {
    lower: 0x7370_6f6c_5f65_6e67,
    upper: 0x9b12_4e87_a301_0003,
};

pub(crate) struct NativeTokenCache(pub(crate) Arc<TokenCache>);
pub(crate) struct NativeExecutor(pub(crate) Arc<BoundedParallelExecutor>);
pub(crate) struct NativeEngine(pub(crate) Arc<Engine>);

#[expect(unsafe_code)]
unsafe extern "C" fn finalize_boxed<T>(_env: NapiEnv, data: *mut c_void, _hint: *mut c_void) {
    if !data.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `data` originated from `Box::into_raw(Box::new(...))` in `wrap_tagged`.
            drop(unsafe { Box::from_raw(data.cast::<T>()) });
        }));
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn wrap_tagged<T>(
    api: &NapiApi,
    env: NapiEnv,
    this_obj: NapiValue,
    value: T,
    tag: &NapiTypeTag,
) -> Result<(), String> {
    let raw = Box::into_raw(Box::new(value));
    let st = unsafe {
        (api.wrap)(
            env,
            this_obj,
            raw.cast::<c_void>(),
            Some(finalize_boxed::<T>),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    if st != NAPI_OK {
        // SAFETY: Wrap failed before ownership transferred to V8 finalizer.
        drop(unsafe { Box::from_raw(raw) });
        return Err(format!("napi_wrap failed with status {st}"));
    }
    check(
        unsafe { (api.type_tag_object)(env, this_obj, tag) },
        "napi_type_tag_object",
    )
}

#[expect(unsafe_code)]
pub(crate) unsafe fn unwrap_tagged<'a, T>(
    api: &NapiApi,
    env: NapiEnv,
    obj: NapiValue,
    tag: &NapiTypeTag,
    label: &str,
) -> Result<&'a T, (bool, String)> {
    let mut matched = false;
    let tag_st = unsafe { (api.check_object_type_tag)(env, obj, tag, &raw mut matched) };
    if tag_st != NAPI_OK || !matched {
        return Err((true, format!("expected an instance of `{label}`")));
    }
    let mut raw = ptr::null_mut();
    check(
        unsafe { (api.unwrap)(env, obj, &raw mut raw) },
        "napi_unwrap",
    )
    .map_err(|msg| (false, msg))?;
    if raw.is_null() {
        return Err((true, format!("`{label}` native handle is empty")));
    }
    // SAFETY: Type tag matched `tag`, proving `raw` was wrapped as `Box<T>` by `wrap_tagged`.
    Ok(unsafe { &*raw.cast::<T>() })
}

#[expect(unsafe_code)]
pub(crate) unsafe fn get_args<const N: usize>(
    api: &NapiApi,
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> Result<(usize, [NapiValue; N], NapiValue), String> {
    let mut argc = N;
    let mut argv = [ptr::null_mut(); N];
    let mut this_arg = ptr::null_mut();
    check(
        unsafe {
            (api.get_cb_info)(
                env,
                info,
                &raw mut argc,
                argv.as_mut_ptr(),
                &raw mut this_arg,
                ptr::null_mut(),
            )
        },
        "napi_get_cb_info",
    )?;
    Ok((argc, argv, this_arg))
}

#[expect(unsafe_code)]
pub(crate) unsafe fn napi_guard<F>(env: NapiEnv, f: F) -> NapiValue
where
    F: FnOnce(&'static NapiApi) -> Result<NapiValue, (bool, String)>,
{
    let Ok(api) = napi_api() else {
        return ptr::null_mut();
    };
    match catch_unwind(AssertUnwindSafe(|| f(api))) {
        Ok(Ok(val)) => val,
        Ok(Err((is_type_err, msg))) => {
            let mut pending = false;
            let _ = unsafe { (api.is_exception_pending)(env, &raw mut pending) };
            if !pending {
                unsafe { throw_js_error(api, env, is_type_err, &msg) };
            }
            ptr::null_mut()
        }
        Err(_) => {
            unsafe { throw_js_error(api, env, false, "internal panic caught in spolia-node") };
            ptr::null_mut()
        }
    }
}

#[expect(unsafe_code)]
unsafe fn parse_non_neg_usize(
    api: &NapiApi,
    env: NapiEnv,
    val: NapiValue,
    default: usize,
    name: &str,
) -> Result<usize, (bool, String)> {
    if val.is_null() {
        return Ok(default);
    }
    let ty = unsafe { js_typeof(api, env, val) }.map_err(|e| (false, e))?;
    if ty == NAPI_UNDEFINED || ty == NAPI_NULL {
        return Ok(default);
    }
    if ty != NAPI_NUMBER {
        return Err((true, format!("`{name}` must be a non-negative integer")));
    }
    let mut raw = 0i64;
    check(
        unsafe { (api.get_value_int64)(env, val, &raw mut raw) },
        "napi_get_value_int64",
    )
    .map_err(|e| (false, e))?;
    usize::try_from(raw).map_err(|_| (true, format!("`{name}` must be >= 0")))
}

#[expect(unsafe_code)]
pub(crate) unsafe fn js_usize_num(
    api: &NapiApi,
    env: NapiEnv,
    value: usize,
) -> Result<NapiValue, (bool, String)> {
    let mut out = ptr::null_mut();
    check(
        unsafe { (api.create_double)(env, value as f64, &raw mut out) },
        "napi_create_double",
    )
    .map_err(|e| (false, e))?;
    Ok(out)
}

pub(crate) struct ParsedEngineOptions {
    pub(crate) config: EngineConfig,
    pub(crate) shared_cache: Option<Arc<TokenCache>>,
    pub(crate) shared_exec: Option<Arc<dyn ParallelExecutor>>,
}

#[expect(unsafe_code)]
pub(crate) unsafe fn parse_engine_options(
    api: &NapiApi,
    env: NapiEnv,
    arg0: NapiValue,
) -> Result<ParsedEngineOptions, (bool, String)> {
    let mut config = EngineConfig::new();
    let mut shared_cache: Option<Arc<TokenCache>> = None;
    let mut shared_exec: Option<Arc<dyn ParallelExecutor>> = None;
    let ty = unsafe { js_typeof(api, env, arg0) }.map_err(|e| (false, e))?;
    if ty == NAPI_UNDEFINED || ty == NAPI_NULL {
        return Ok(ParsedEngineOptions {
            config,
            shared_cache,
            shared_exec,
        });
    }
    if ty == NAPI_STRING {
        let s = unsafe { read_utf8_string(api, env, arg0) }.map_err(|e| (false, e))?;
        config = EngineConfig::from_json_str(&s).map_err(|e| (false, e.to_string()))?;
        return Ok(ParsedEngineOptions {
            config,
            shared_cache,
            shared_exec,
        });
    }
    if ty != NAPI_OBJECT {
        return Err((
            true,
            "Engine constructor expects options object, JSON string, or undefined".into(),
        ));
    }
    let mut is_buf = false;
    let _ = unsafe { (api.is_buffer)(env, arg0, &raw mut is_buf) };
    if is_buf {
        if let Some(bytes) = unsafe { extract_js_bytes(api, env, arg0) }.map_err(|e| (true, e))? {
            config = EngineConfig::from_json_bytes(bytes.as_slice())
                .map_err(|e| (false, e.to_string()))?;
        }
        return Ok(ParsedEngineOptions {
            config,
            shared_cache,
            shared_exec,
        });
    }

    let mut cfg_val = ptr::null_mut();
    check(
        unsafe { (api.get_named_property)(env, arg0, c"configJson".as_ptr(), &raw mut cfg_val) },
        "get configJson",
    )
    .map_err(|e| (false, e))?;
    if let Some(bytes) = unsafe { extract_js_bytes(api, env, cfg_val) }.map_err(|e| (true, e))? {
        config =
            EngineConfig::from_json_bytes(bytes.as_slice()).map_err(|e| (false, e.to_string()))?;
    }

    let mut cache_val = ptr::null_mut();
    check(
        unsafe { (api.get_named_property)(env, arg0, c"tokenCache".as_ptr(), &raw mut cache_val) },
        "get tokenCache",
    )
    .map_err(|e| (false, e))?;
    let cty = unsafe { js_typeof(api, env, cache_val) }.map_err(|e| (false, e))?;
    if cty != NAPI_UNDEFINED && cty != NAPI_NULL {
        let c = unsafe {
            unwrap_tagged::<NativeTokenCache>(api, env, cache_val, &TAG_TOKEN_CACHE, "TokenCache")
        }?;
        shared_cache = Some(Arc::clone(&c.0));
    }

    let mut exec_val = ptr::null_mut();
    check(
        unsafe {
            (api.get_named_property)(env, arg0, c"parallelExecutor".as_ptr(), &raw mut exec_val)
        },
        "get parallelExecutor",
    )
    .map_err(|e| (false, e))?;
    let ety = unsafe { js_typeof(api, env, exec_val) }.map_err(|e| (false, e))?;
    if ety != NAPI_UNDEFINED && ety != NAPI_NULL {
        let ex = unsafe {
            unwrap_tagged::<NativeExecutor>(
                api,
                env,
                exec_val,
                &TAG_EXECUTOR,
                "BoundedParallelExecutor",
            )
        }?;
        let cloned: Arc<BoundedParallelExecutor> = Arc::clone(&ex.0);
        shared_exec = Some(cloned);
    }
    Ok(ParsedEngineOptions {
        config,
        shared_cache,
        shared_exec,
    })
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn token_cache_ctor(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let (argc, argv, this_arg) =
            unsafe { get_args::<1>(api, env, info) }.map_err(|e| (false, e))?;
        let cap = if argc >= 1 {
            unsafe {
                parse_non_neg_usize(
                    api,
                    env,
                    argv[0],
                    DEFAULT_TOKEN_CACHE_CAPACITY,
                    "maxEntries",
                )
            }?
        } else {
            DEFAULT_TOKEN_CACHE_CAPACITY
        };
        unsafe {
            wrap_tagged(
                api,
                env,
                this_arg,
                NativeTokenCache(TokenCache::shared(cap)),
                &TAG_TOKEN_CACHE,
            )
        }
        .map_err(|e| (false, e))?;
        Ok(this_arg)
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn with_tagged_this<T, F>(
    env: NapiEnv,
    info: NapiCallbackInfo,
    tag: &NapiTypeTag,
    label: &str,
    action: F,
) -> NapiValue
where
    F: FnOnce(&'static NapiApi, &T) -> Result<NapiValue, (bool, String)>,
{
    let run = |api: &'static NapiApi| {
        let (_, _, this_arg) = unsafe { get_args::<0>(api, env, info) }.map_err(|e| (false, e))?;
        let handle = unsafe { unwrap_tagged::<T>(api, env, this_arg, tag, label) }?;
        action(api, handle)
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn token_cache_stats(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe {
        with_tagged_this::<NativeTokenCache, _>(
            env,
            info,
            &TAG_TOKEN_CACHE,
            "TokenCache",
            |api, cache| {
                build_token_cache_stats_js(api, env, cache.0.stats()).map_err(|e| (false, e))
            },
        )
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn token_cache_clear(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe {
        with_tagged_this::<NativeTokenCache, _>(
            env,
            info,
            &TAG_TOKEN_CACHE,
            "TokenCache",
            |api, cache| {
                cache.0.clear();
                js_undefined(api, env).map_err(|e| (false, e))
            },
        )
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn token_cache_capacity(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe {
        with_tagged_this::<NativeTokenCache, _>(
            env,
            info,
            &TAG_TOKEN_CACHE,
            "TokenCache",
            |api, cache| js_usize_num(api, env, cache.0.capacity()),
        )
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn token_cache_size(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe {
        with_tagged_this::<NativeTokenCache, _>(
            env,
            info,
            &TAG_TOKEN_CACHE,
            "TokenCache",
            |api, cache| js_usize_num(api, env, cache.0.len()),
        )
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn executor_ctor(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let (argc, argv, this_arg) =
            unsafe { get_args::<1>(api, env, info) }.map_err(|e| (false, e))?;
        let workers = if argc >= 1 {
            unsafe { parse_non_neg_usize(api, env, argv[0], 4, "maxConcurrentWorkers") }?
        } else {
            4
        };
        unsafe {
            wrap_tagged(
                api,
                env,
                this_arg,
                NativeExecutor(BoundedParallelExecutor::shared(workers)),
                &TAG_EXECUTOR,
            )
        }
        .map_err(|e| (false, e))?;
        Ok(this_arg)
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn executor_max_workers(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe {
        with_tagged_this::<NativeExecutor, _>(
            env,
            info,
            &TAG_EXECUTOR,
            "BoundedParallelExecutor",
            |api, exec| js_usize_num(api, env, exec.0.max_concurrent_workers()),
        )
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn executor_active_workers(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe {
        with_tagged_this::<NativeExecutor, _>(
            env,
            info,
            &TAG_EXECUTOR,
            "BoundedParallelExecutor",
            |api, exec| js_usize_num(api, env, exec.0.active_workers()),
        )
    }
}
