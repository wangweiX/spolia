//! Non-blocking async streaming drain pump and Node-API v8 `Engine` entry points.
//!
//! Coordinates the JS event-loop side of `analyzeToWriterAsync` and `analyzeDualToWriterAsync`:
//! iterative handle-scoped chunk delivery, sequential Promise/Writable backpressure, exact JS
//! exception capture, and dual-owner TSFN teardown.

use std::cell::Cell;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use crate::async_stream_queue::{
    ProducerJob, StreamCompletion, StreamShared, on_env_cleanup, run_producer_thread,
};
use crate::async_stream_wait::{
    attach_promise_continuation, attach_writable_backpressure, find_method,
};
use crate::convert::build_hot_summary_js;
use crate::handles::{js_usize_num, napi_guard};
use crate::napi_sys::{
    NAPI_BOOLEAN, NAPI_OK, NAPI_TSFN_ABORT, NAPI_TSFN_RELEASE, NapiApi, NapiCallbackInfo,
    NapiDeferred, NapiEnv, NapiRef, NapiThreadsafeFunction, NapiValue, check,
};
use crate::napi_val::{
    JsBytes, js_buffer_copy, js_error_obj, js_str, js_typeof, js_undefined, reject_with_message,
};
use crate::stream_writer::{HandleScopeGuard, parse_writer_call_args};

pub(crate) struct JsStreamContext {
    pub(crate) api: &'static NapiApi,
    shared: Arc<StreamShared>,
    deferred: Cell<NapiDeferred>,
    recv_ref: Cell<NapiRef>,
    func_ref: Cell<NapiRef>,
    is_object_writer: bool,
    js_settled: Cell<bool>,
    tsfn_released_by_js: Cell<bool>,
}

impl JsStreamContext {
    #[expect(unsafe_code)]
    unsafe fn cleanup_env_resources(&self, env: NapiEnv) {
        let r = self.recv_ref.replace(ptr::null_mut());
        if !r.is_null() {
            let _ = unsafe { (self.api.delete_reference)(env, r) };
        }
        let f = self.func_ref.replace(ptr::null_mut());
        if !f.is_null() {
            let _ = unsafe { (self.api.delete_reference)(env, f) };
        }
        let hook_ptr = self
            .shared
            .env_hook_ptr
            .swap(ptr::null_mut(), Ordering::AcqRel);
        if !hook_ptr.is_null() {
            let _ = unsafe {
                (self.api.remove_env_cleanup_hook)(env, on_env_cleanup, hook_ptr.cast::<c_void>())
            };
            // SAFETY: Atomic swap guarantees single reclamation of the `Arc::into_raw` count.
            drop(unsafe { Arc::from_raw(hook_ptr) });
        }
    }

    #[expect(unsafe_code)]
    fn release_js_tsfn_once(&self) {
        if !self.tsfn_released_by_js.replace(true) {
            let tsfn = self.shared.tsfn.load(Ordering::Acquire);
            if !tsfn.is_null() {
                // SAFETY: Releases JS-side thread count acquired at TSFN creation (`2 -> 1/0`).
                let _ = unsafe { (self.api.release_threadsafe_function)(tsfn, NAPI_TSFN_RELEASE) };
            }
        }
    }

    #[expect(unsafe_code)]
    unsafe fn settle(&self, env: NapiEnv, outcome: Result<NapiValue, NapiValue>) {
        if self.js_settled.replace(true) {
            return;
        }
        let deferred = self.deferred.replace(ptr::null_mut());
        if !deferred.is_null() {
            match outcome {
                Ok(val) => {
                    let _ = unsafe { (self.api.resolve_deferred)(env, deferred, val) };
                }
                Err(err_val) => {
                    let _ = unsafe { (self.api.reject_deferred)(env, deferred, err_val) };
                }
            }
        }
        unsafe { self.cleanup_env_resources(env) };
        self.release_js_tsfn_once();
    }

    #[expect(unsafe_code)]
    pub(crate) unsafe fn fail_with_js_value(&self, env: NapiEnv, err_val: NapiValue) {
        self.shared.abort_producer();
        unsafe { self.settle(env, Err(err_val)) };
    }

    #[expect(unsafe_code)]
    pub(crate) unsafe fn fail_with_message(&self, env: NapiEnv, msg: &str) {
        self.shared.abort_producer();
        if let Some(err_val) = unsafe { js_error_obj(self.api, env, msg) } {
            unsafe { self.settle(env, Err(err_val)) };
        } else {
            self.js_settled.set(true);
            unsafe { self.cleanup_env_resources(env) };
            self.release_js_tsfn_once();
        }
    }
}

#[expect(unsafe_code)]
unsafe fn capture_pending_or_fail(ctx: &JsStreamContext, env: NapiEnv, fallback_msg: &str) {
    let mut pending = false;
    if unsafe { (ctx.api.is_exception_pending)(env, &raw mut pending) } == NAPI_OK && pending {
        let mut exc = ptr::null_mut();
        if unsafe { (ctx.api.get_and_clear_last_exception)(env, &raw mut exc) } == NAPI_OK
            && !exc.is_null()
        {
            unsafe { ctx.fail_with_js_value(env, exc) };
            return;
        }
    }
    unsafe { ctx.fail_with_message(env, fallback_msg) };
}

#[expect(unsafe_code)]
unsafe fn deliver_single_chunk(env: NapiEnv, ctx: &Rc<JsStreamContext>, chunk: &[u8]) -> bool {
    let api = ctx.api;
    let _scope = match unsafe { HandleScopeGuard::open(api, env) } {
        Ok(g) => g,
        Err(msg) => {
            unsafe { ctx.fail_with_message(env, &msg) };
            return false;
        }
    };
    let mut func = ptr::null_mut();
    let fref = ctx.func_ref.get();
    if fref.is_null()
        || unsafe { (api.get_reference_value)(env, fref, &raw mut func) } != NAPI_OK
        || func.is_null()
    {
        unsafe { ctx.fail_with_message(env, "JS writer function reference unavailable") };
        return false;
    }
    let recv = if ctx.is_object_writer {
        let mut obj = ptr::null_mut();
        let rref = ctx.recv_ref.get();
        if rref.is_null()
            || unsafe { (api.get_reference_value)(env, rref, &raw mut obj) } != NAPI_OK
            || obj.is_null()
        {
            unsafe { ctx.fail_with_message(env, "JS writer receiver reference unavailable") };
            return false;
        }
        obj
    } else {
        match unsafe { js_undefined(api, env) } {
            Ok(u) => u,
            Err(msg) => {
                unsafe { ctx.fail_with_message(env, &msg) };
                return false;
            }
        }
    };

    let js_buf = match unsafe { js_buffer_copy(api, env, chunk) } {
        Ok(b) => b,
        Err(msg) => {
            unsafe { ctx.fail_with_message(env, &msg) };
            return false;
        }
    };
    let mut ret = ptr::null_mut();
    if unsafe { (api.call_function)(env, recv, func, 1, &js_buf, &raw mut ret) } != NAPI_OK {
        unsafe { capture_pending_or_fail(ctx, env, "JS async writer threw an exception") };
        return false;
    }
    if ret.is_null() {
        return true;
    }

    let mut is_prom = false;
    if unsafe { (api.is_promise)(env, ret, &raw mut is_prom) } == NAPI_OK && is_prom {
        if let Err(msg) = unsafe { attach_promise_continuation(api, env, ret, ctx) } {
            unsafe { capture_pending_or_fail(ctx, env, &msg) };
        }
        return false;
    }

    if ctx.is_object_writer && unsafe { js_typeof(api, env, ret) }.ok() == Some(NAPI_BOOLEAN) {
        let mut keep_going = true;
        if unsafe { (api.get_value_bool)(env, ret, &raw mut keep_going) } == NAPI_OK
            && !keep_going
            && let Some(once_fn) = unsafe { find_method(api, env, recv, &[c"once"]) }
        {
            if let Err(msg) = unsafe { attach_writable_backpressure(api, env, recv, once_fn, ctx) }
            {
                unsafe { capture_pending_or_fail(ctx, env, &msg) };
            }
            return false;
        }
    }
    true
}

#[expect(unsafe_code)]
unsafe fn settle_stream_completion(
    env: NapiEnv,
    ctx: &JsStreamContext,
    outcome: Result<StreamCompletion, String>,
) {
    let _scope = match unsafe { HandleScopeGuard::open(ctx.api, env) } {
        Ok(g) => g,
        Err(msg) => {
            unsafe { ctx.fail_with_message(env, &msg) };
            return;
        }
    };
    match outcome {
        Ok(StreamCompletion::BytesWritten(n)) => match unsafe { js_usize_num(ctx.api, env, n) } {
            Ok(val) => unsafe { ctx.settle(env, Ok(val)) },
            Err((_, msg)) => unsafe { ctx.fail_with_message(env, &msg) },
        },
        Ok(StreamCompletion::Summary(sum)) => {
            match unsafe { build_hot_summary_js(ctx.api, env, &sum) } {
                Ok(val) => unsafe { ctx.settle(env, Ok(val)) },
                Err(msg) => unsafe { ctx.fail_with_message(env, &msg) },
            }
        }
        Err(msg) => unsafe { ctx.fail_with_message(env, &msg) },
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn pump_on_js_thread(env: NapiEnv, ctx: &Rc<JsStreamContext>) {
    loop {
        if ctx.js_settled.get() {
            return;
        }
        enum NextAction {
            Chunk(Vec<u8>),
            Done(Result<StreamCompletion, String>),
            Idle,
        }
        let action = {
            let mut st = ctx.shared.lock_state();
            if st.aborted {
                st.js_pumping = false;
                NextAction::Idle
            } else if let Some(chunk) = st.queue.pop_front() {
                drop(st);
                ctx.shared.space_cv.notify_one();
                NextAction::Chunk(chunk)
            } else if let Some(done) = st.producer_done.take() {
                st.js_pumping = false;
                NextAction::Done(done)
            } else {
                st.js_pumping = false;
                NextAction::Idle
            }
        };
        match action {
            NextAction::Chunk(chunk) => {
                if !unsafe { deliver_single_chunk(env, ctx, &chunk) } {
                    return;
                }
            }
            NextAction::Done(outcome) => {
                unsafe { settle_stream_completion(env, ctx, outcome) };
                return;
            }
            NextAction::Idle => return,
        }
    }
}

#[expect(unsafe_code)]
unsafe extern "C" fn tsfn_call_js(
    env: NapiEnv,
    js_callback: NapiValue,
    context: *mut c_void,
    _data: *mut c_void,
) {
    if context.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let raw = context.cast::<JsStreamContext>() as *const JsStreamContext;
        // SAFETY: `tsfn_finalize` holds an `Rc` clone until after all `tsfn_call_js` finish.
        let ctx_ref = unsafe { &*raw };
        if env.is_null() || js_callback.is_null() {
            ctx_ref.shared.abort_producer();
            return;
        }
        let ctx = unsafe {
            Rc::increment_strong_count(raw);
            Rc::from_raw(raw)
        };
        unsafe { pump_on_js_thread(env, &ctx) };
    }));
}

#[expect(unsafe_code)]
unsafe extern "C" fn tsfn_finalize(env: NapiEnv, finalize_data: *mut c_void, _hint: *mut c_void) {
    if finalize_data.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `finalize_data` owns the `Rc::into_raw` created in `run_analyze_to_writer_async`.
        let ctx = unsafe { Rc::from_raw(finalize_data.cast::<JsStreamContext>()) };
        ctx.shared.abort_producer();
        ctx.shared.tsfn.store(ptr::null_mut(), Ordering::Release);
        if !env.is_null() {
            unsafe { ctx.cleanup_env_resources(env) };
        }
    }));
}

#[expect(unsafe_code)]
unsafe fn launch_stream_worker(
    api: &'static NapiApi,
    env: NapiEnv,
    target_func: NapiValue,
    ctx: &Rc<JsStreamContext>,
    job: ProducerJob,
) {
    let res_name = match unsafe { js_str(api, env, "spolia_analyze_stream_async") } {
        Ok(s) => s,
        Err(e) => {
            unsafe { ctx.fail_with_message(env, &e) };
            return;
        }
    };
    let fin_raw = Rc::into_raw(Rc::clone(ctx)).cast_mut().cast::<c_void>();
    let ctx_raw = Rc::as_ptr(ctx).cast_mut().cast::<c_void>();
    let mut tsfn: NapiThreadsafeFunction = ptr::null_mut();
    let tsfn_st = unsafe {
        (api.create_threadsafe_function)(
            env,
            target_func,
            ptr::null_mut(),
            res_name,
            0,
            2,
            fin_raw,
            Some(tsfn_finalize),
            ctx_raw,
            Some(tsfn_call_js),
            &raw mut tsfn,
        )
    };
    if tsfn_st != NAPI_OK {
        drop(unsafe { Rc::from_raw(fin_raw.cast::<JsStreamContext>()) });
        unsafe {
            ctx.fail_with_message(
                env,
                &format!("napi_create_threadsafe_function failed with status {tsfn_st}"),
            );
        }
        return;
    }
    ctx.shared.tsfn.store(tsfn, Ordering::Release);

    if let Err(err) = thread::Builder::new()
        .name("spolia-stream".into())
        .spawn(move || run_producer_thread(job))
    {
        unsafe {
            ctx.fail_with_message(env, &format!("failed to spawn async stream thread: {err}"));
            let _ = (api.release_threadsafe_function)(tsfn, NAPI_TSFN_ABORT);
        }
    }
}

#[expect(unsafe_code)]
unsafe fn run_analyze_to_writer_async(
    env: NapiEnv,
    info: NapiCallbackInfo,
    want_summary: bool,
) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let args = unsafe { parse_writer_call_args(api, env, info) }?;
        let target = args.target;
        let engine = args.engine;
        let body = args.body.map(JsBytes::into_owned);
        let envelope = args.env_bytes.map(JsBytes::into_owned);
        let opts = args.opts;

        let mut deferred = ptr::null_mut();
        let mut promise = ptr::null_mut();
        check(
            unsafe { (api.create_promise)(env, &raw mut deferred, &raw mut promise) },
            "napi_create_promise",
        )
        .map_err(|e| (false, e))?;

        let mut func_ref = ptr::null_mut();
        if let Err(e) = check(
            unsafe { (api.create_reference)(env, target.func, 1, &raw mut func_ref) },
            "napi_create_reference(func)",
        ) {
            unsafe { reject_with_message(api, env, deferred, &e) };
            return Ok(promise);
        }
        let mut recv_ref = ptr::null_mut();
        if target.is_object_writer
            && let Err(e) = check(
                unsafe { (api.create_reference)(env, target.recv, 1, &raw mut recv_ref) },
                "napi_create_reference(recv)",
            )
        {
            let _ = unsafe { (api.delete_reference)(env, func_ref) };
            unsafe { reject_with_message(api, env, deferred, &e) };
            return Ok(promise);
        }

        let shared = Arc::new(StreamShared::new());
        let ctx = Rc::new(JsStreamContext {
            api,
            shared: Arc::clone(&shared),
            deferred: Cell::new(deferred),
            recv_ref: Cell::new(recv_ref),
            func_ref: Cell::new(func_ref),
            is_object_writer: target.is_object_writer,
            js_settled: Cell::new(false),
            tsfn_released_by_js: Cell::new(false),
        });
        let hook_raw = Arc::into_raw(Arc::clone(&shared)).cast_mut();
        if unsafe { (api.add_env_cleanup_hook)(env, on_env_cleanup, hook_raw.cast::<c_void>()) }
            == NAPI_OK
        {
            shared.env_hook_ptr.store(hook_raw, Ordering::Release);
        } else {
            drop(unsafe { Arc::from_raw(hook_raw) });
        }

        let job = ProducerJob {
            api,
            shared,
            engine: Arc::clone(&engine.0),
            body,
            envelope,
            opts,
            want_summary,
        };
        unsafe { launch_stream_worker(api, env, target.func, &ctx, job) };
        Ok(promise)
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn engine_analyze_to_writer_async(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe { run_analyze_to_writer_async(env, info, false) }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn engine_analyze_dual_to_writer_async(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe { run_analyze_to_writer_async(env, info, true) }
}
