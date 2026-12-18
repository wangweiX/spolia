//! Libuv async worker-pool execution returning native JS `Promise`s for `spolia-node`.
//!
//! Copies input payload bytes on enqueue and holds an `Arc<spolia::Engine>`, guaranteeing immunity
//! against `ArrayBuffer.prototype.transfer()` detachment UAF and V8 GC reclamation mid-flight.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;

use spolia::{AnalysisInput, DualTrackOutput, Engine, ReportHotSummary};

use crate::convert::{ParsedAnalyzeOptions, build_dual_analysis_js, build_hot_summary_js};
use crate::napi_sys::{
    NAPI_OK, NapiApi, NapiAsyncWork, NapiDeferred, NapiEnv, NapiStatus, NapiValue, check, napi_api,
};
use crate::napi_val::{js_buffer_copy, js_str, reject_with_message};

pub(crate) enum AsyncMode {
    Dual(ParsedAnalyzeOptions),
    JsonBytes(ParsedAnalyzeOptions),
    HotSummary,
}

enum AsyncOutcome {
    Dual(DualTrackOutput),
    JsonBytes(Vec<u8>),
    HotSummary(ReportHotSummary),
}

struct AsyncTask {
    engine: Arc<Engine>,
    body: Option<Vec<u8>>,
    envelope: Option<Vec<u8>>,
    mode: AsyncMode,
    deferred: NapiDeferred,
    work: NapiAsyncWork,
    result: Option<Result<AsyncOutcome, String>>,
}

#[expect(unsafe_code)]
unsafe extern "C" fn execute_analyze_work(_env: NapiEnv, data: *mut c_void) {
    if data.is_null() {
        return;
    }
    // SAFETY: `data` points to an exclusive heap-allocated `AsyncTask` until `complete_analyze_work`.
    let task = unsafe { &mut *data.cast::<AsyncTask>() };
    let computed = catch_unwind(AssertUnwindSafe(|| -> Result<AsyncOutcome, String> {
        let input = AnalysisInput::from_envelope_json_bytes(task.envelope.as_deref())
            .map_err(|err| err.to_string())?;
        let raw_body = task.body.as_deref();
        match task.mode {
            AsyncMode::Dual(opts) => task
                .engine
                .analyze_dual_compressed_bytes(
                    &input,
                    raw_body,
                    opts.detail,
                    opts.compact,
                    opts.compression,
                )
                .map(AsyncOutcome::Dual)
                .map_err(|err| err.to_string()),
            AsyncMode::JsonBytes(opts) => task
                .engine
                .analyze_compressed_json_bytes(
                    &input,
                    raw_body,
                    opts.detail,
                    opts.compact,
                    opts.compression,
                )
                .map(AsyncOutcome::JsonBytes)
                .map_err(|err| err.to_string()),
            AsyncMode::HotSummary => Ok(AsyncOutcome::HotSummary(
                task.engine.analyze_hot_summary_bytes(&input, raw_body),
            )),
        }
    }));
    task.result = Some(
        computed.unwrap_or_else(|_| Err("internal panic caught on libuv worker thread".into())),
    );
}

#[expect(unsafe_code)]
unsafe extern "C" fn complete_analyze_work(env: NapiEnv, status: NapiStatus, data: *mut c_void) {
    if data.is_null() {
        return;
    }
    // SAFETY: `data` originated from `Box::into_raw` in `enqueue_analyze_async`.
    let task = unsafe { Box::from_raw(data.cast::<AsyncTask>()) };
    let Ok(api) = napi_api() else {
        return;
    };
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !task.work.is_null() {
            // SAFETY: `task.work` was created via `napi_create_async_work` and completes once.
            let _ = unsafe { (api.delete_async_work)(env, task.work) };
        }
        if status != NAPI_OK {
            unsafe {
                reject_with_message(
                    api,
                    env,
                    task.deferred,
                    &format!("async analysis cancelled or failed (napi_status={status})"),
                );
            }
            return;
        }
        let outcome = task
            .result
            .unwrap_or_else(|| Err("missing async analysis outcome".into()));
        let js_val = match outcome {
            Ok(AsyncOutcome::Dual(dual)) => unsafe { build_dual_analysis_js(api, env, &dual) },
            Ok(AsyncOutcome::JsonBytes(bytes)) => unsafe { js_buffer_copy(api, env, &bytes) },
            Ok(AsyncOutcome::HotSummary(sum)) => unsafe { build_hot_summary_js(api, env, &sum) },
            Err(msg) => Err(msg),
        };
        match js_val {
            Ok(val) => {
                // SAFETY: `task.deferred` is valid until resolved or rejected once here.
                let _ = unsafe { (api.resolve_deferred)(env, task.deferred, val) };
            }
            Err(msg) => unsafe { reject_with_message(api, env, task.deferred, &msg) },
        }
    }));
}

#[expect(unsafe_code)]
pub(crate) unsafe fn enqueue_analyze_async(
    api: &NapiApi,
    env: NapiEnv,
    engine: Arc<Engine>,
    body: Option<Vec<u8>>,
    envelope: Option<Vec<u8>>,
    mode: AsyncMode,
) -> Result<NapiValue, String> {
    let mut deferred = ptr::null_mut();
    let mut promise = ptr::null_mut();
    check(
        unsafe { (api.create_promise)(env, &raw mut deferred, &raw mut promise) },
        "napi_create_promise",
    )?;
    let resource_name = unsafe { js_str(api, env, "spolia_analyze_async") }?;
    let task_ptr = Box::into_raw(Box::new(AsyncTask {
        engine,
        body,
        envelope,
        mode,
        deferred,
        work: ptr::null_mut(),
        result: None,
    }));
    let mut work = ptr::null_mut();
    let create_st = unsafe {
        (api.create_async_work)(
            env,
            ptr::null_mut(),
            resource_name,
            execute_analyze_work,
            complete_analyze_work,
            task_ptr.cast::<c_void>(),
            &raw mut work,
        )
    };
    if create_st != NAPI_OK {
        // SAFETY: `task_ptr` has not been queued; reclaim immediately.
        drop(unsafe { Box::from_raw(task_ptr) });
        return Err(format!(
            "napi_create_async_work failed with status {create_st}"
        ));
    }
    // SAFETY: `task_ptr` is exclusively owned until `napi_queue_async_work` succeeds.
    unsafe { (*task_ptr).work = work };
    let queue_st = unsafe { (api.queue_async_work)(env, work) };
    if queue_st != NAPI_OK {
        // SAFETY: Work failed to queue; delete work handle and reclaim `AsyncTask`.
        let _ = unsafe { (api.delete_async_work)(env, work) };
        drop(unsafe { Box::from_raw(task_ptr) });
        return Err(format!(
            "napi_queue_async_work failed with status {queue_st}"
        ));
    }
    Ok(promise)
}
