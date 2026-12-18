//! JS-thread Promise `.then` and `stream.Writable` backpressure listener helpers.
//!
//! Pairs one-shot `Rc<AsyncWaitTicket>` ownership with `napi_add_finalizer` so late or duplicate
//! JS callbacks are strictly UAF-immune and never leak listeners on reused `Writable` instances.

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::rc::Rc;

use crate::async_stream::{JsStreamContext, pump_on_js_thread};
use crate::napi_sys::{
    NAPI_AUTO_LENGTH, NAPI_FUNCTION, NAPI_OK, NapiApi, NapiCallback, NapiCallbackInfo, NapiEnv,
    NapiRef, NapiValue, check, napi_api,
};
use crate::napi_val::{js_str, js_typeof};

struct WritableListeners {
    recv_ref: NapiRef,
    drain_ref: NapiRef,
    error_ref: NapiRef,
    close_ref: NapiRef,
}

impl WritableListeners {
    #[expect(unsafe_code)]
    unsafe fn delete_refs_only(self, api: &NapiApi, env: NapiEnv) {
        for r in [
            self.recv_ref,
            self.drain_ref,
            self.error_ref,
            self.close_ref,
        ] {
            if !r.is_null() {
                let _ = unsafe { (api.delete_reference)(env, r) };
            }
        }
    }

    #[expect(unsafe_code)]
    unsafe fn detach_and_delete(self, api: &NapiApi, env: NapiEnv) {
        let mut recv = ptr::null_mut();
        if !self.recv_ref.is_null()
            && unsafe { (api.get_reference_value)(env, self.recv_ref, &raw mut recv) } == NAPI_OK
            && !recv.is_null()
            && let Some(remove_fn) =
                unsafe { find_method(api, env, recv, &[c"removeListener", c"off"]) }
        {
            for (ev, lref) in [
                ("drain", self.drain_ref),
                ("error", self.error_ref),
                ("close", self.close_ref),
            ] {
                let mut fn_val = ptr::null_mut();
                if !lref.is_null()
                    && unsafe { (api.get_reference_value)(env, lref, &raw mut fn_val) } == NAPI_OK
                    && !fn_val.is_null()
                    && let Ok(ev_val) = unsafe { js_str(api, env, ev) }
                {
                    let args = [ev_val, fn_val];
                    let mut ignored = ptr::null_mut();
                    let _ = unsafe {
                        (api.call_function)(
                            env,
                            recv,
                            remove_fn,
                            2,
                            args.as_ptr(),
                            &raw mut ignored,
                        )
                    };
                }
            }
        }
        unsafe { self.delete_refs_only(api, env) };
    }
}

struct AsyncWaitTicket {
    ctx: Rc<JsStreamContext>,
    settled: Cell<bool>,
    listeners: RefCell<Option<WritableListeners>>,
}

impl AsyncWaitTicket {
    fn new(ctx: Rc<JsStreamContext>) -> Rc<Self> {
        Rc::new(Self {
            ctx,
            settled: Cell::new(false),
            listeners: RefCell::new(None),
        })
    }

    #[expect(unsafe_code)]
    unsafe fn claim(&self, env: NapiEnv) -> bool {
        if self.settled.replace(true) {
            return false;
        }
        if let Some(listeners) = self.listeners.borrow_mut().take() {
            unsafe { listeners.detach_and_delete(self.ctx.api, env) };
        }
        true
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn find_method(
    api: &NapiApi,
    env: NapiEnv,
    obj: NapiValue,
    names: &[&'static CStr],
) -> Option<NapiValue> {
    for name in names {
        let mut prop = ptr::null_mut();
        if unsafe { (api.get_named_property)(env, obj, name.as_ptr(), &raw mut prop) } == NAPI_OK
            && unsafe { js_typeof(api, env, prop) }.ok() == Some(NAPI_FUNCTION)
        {
            return Some(prop);
        }
    }
    None
}

#[expect(unsafe_code)]
unsafe extern "C" fn finalize_wait_ticket(env: NapiEnv, data: *mut c_void, _hint: *mut c_void) {
    if data.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `data` came from `Rc::into_raw` paired with `napi_add_finalizer`.
        let ticket = unsafe { Rc::from_raw(data.cast::<AsyncWaitTicket>()) };
        if Rc::strong_count(&ticket) == 1
            && !env.is_null()
            && let Some(listeners) = ticket.listeners.borrow_mut().take()
        {
            unsafe { listeners.delete_refs_only(ticket.ctx.api, env) };
        }
    }));
}

#[expect(unsafe_code)]
unsafe fn create_ticket_callback(
    api: &NapiApi,
    env: NapiEnv,
    name: &'static CStr,
    cb: NapiCallback,
    ticket: &Rc<AsyncWaitTicket>,
) -> Result<NapiValue, String> {
    let raw = Rc::into_raw(Rc::clone(ticket)).cast_mut().cast::<c_void>();
    let mut fn_val = ptr::null_mut();
    let create_st = unsafe {
        (api.create_function)(
            env,
            name.as_ptr(),
            NAPI_AUTO_LENGTH,
            cb,
            raw,
            &raw mut fn_val,
        )
    };
    if create_st != NAPI_OK {
        drop(unsafe { Rc::from_raw(raw.cast::<AsyncWaitTicket>()) });
        return Err(format!(
            "napi_create_function failed with status {create_st}"
        ));
    }
    let fin_st = unsafe {
        (api.add_finalizer)(
            env,
            fn_val,
            raw,
            Some(finalize_wait_ticket),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    if fin_st != NAPI_OK {
        drop(unsafe { Rc::from_raw(raw.cast::<AsyncWaitTicket>()) });
        return Err(format!("napi_add_finalizer failed with status {fin_st}"));
    }
    Ok(fn_val)
}

#[expect(unsafe_code)]
unsafe fn read_ticket_and_arg0(
    api: &NapiApi,
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> Option<(Rc<AsyncWaitTicket>, Option<NapiValue>)> {
    let mut argc = 1usize;
    let mut argv = [ptr::null_mut(); 1];
    let mut data = ptr::null_mut();
    if unsafe {
        (api.get_cb_info)(
            env,
            info,
            &raw mut argc,
            argv.as_mut_ptr(),
            ptr::null_mut(),
            &raw mut data,
        )
    } != NAPI_OK
        || data.is_null()
    {
        return None;
    }
    let raw = data.cast::<AsyncWaitTicket>() as *const AsyncWaitTicket;
    // SAFETY: Function is alive during invocation, so its finalizer has not dropped `raw`.
    let ticket = unsafe {
        Rc::increment_strong_count(raw);
        Rc::from_raw(raw)
    };
    Some((ticket, (argc >= 1).then_some(argv[0])))
}

#[expect(unsafe_code)]
unsafe extern "C" fn resume_pump_cb(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Ok(api) = napi_api() else {
            return;
        };
        if let Some((ticket, _)) = unsafe { read_ticket_and_arg0(api, env, info) }
            && unsafe { ticket.claim(env) }
        {
            unsafe { pump_on_js_thread(env, &ticket.ctx) };
        }
    }));
    ptr::null_mut()
}

#[expect(unsafe_code)]
unsafe extern "C" fn reject_pump_cb(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Ok(api) = napi_api() else {
            return;
        };
        if let Some((ticket, arg0)) = unsafe { read_ticket_and_arg0(api, env, info) }
            && unsafe { ticket.claim(env) }
        {
            if let Some(err_val) = arg0 {
                unsafe { ticket.ctx.fail_with_js_value(env, err_val) };
            } else {
                unsafe {
                    ticket
                        .ctx
                        .fail_with_message(env, "JS async writer rejected")
                };
            }
        }
    }));
    ptr::null_mut()
}

#[expect(unsafe_code)]
unsafe extern "C" fn close_pump_cb(env: NapiEnv, info: NapiCallbackInfo) -> NapiValue {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Ok(api) = napi_api() else {
            return;
        };
        if let Some((ticket, _)) = unsafe { read_ticket_and_arg0(api, env, info) }
            && unsafe { ticket.claim(env) }
        {
            unsafe {
                ticket
                    .ctx
                    .fail_with_message(env, "writable stream closed before drain")
            };
        }
    }));
    ptr::null_mut()
}

#[expect(unsafe_code)]
pub(crate) unsafe fn attach_promise_continuation(
    api: &NapiApi,
    env: NapiEnv,
    promise: NapiValue,
    ctx: &Rc<JsStreamContext>,
) -> Result<(), String> {
    let then_fn = unsafe { find_method(api, env, promise, &[c"then"]) }
        .ok_or_else(|| "returned Promise lacks callable `.then` method".to_string())?;
    let ticket = AsyncWaitTicket::new(Rc::clone(ctx));
    let on_res = unsafe {
        create_ticket_callback(api, env, c"spoliaStreamResolve", resume_pump_cb, &ticket)
    }?;
    let on_rej = unsafe {
        create_ticket_callback(api, env, c"spoliaStreamReject", reject_pump_cb, &ticket)
    }?;
    let args = [on_res, on_rej];
    let mut ignored = ptr::null_mut();
    check(
        unsafe { (api.call_function)(env, promise, then_fn, 2, args.as_ptr(), &raw mut ignored) },
        "promise.then",
    )
}

#[expect(unsafe_code)]
pub(crate) unsafe fn attach_writable_backpressure(
    api: &NapiApi,
    env: NapiEnv,
    recv: NapiValue,
    once_fn: NapiValue,
    ctx: &Rc<JsStreamContext>,
) -> Result<(), String> {
    let ticket = AsyncWaitTicket::new(Rc::clone(ctx));
    let on_drain =
        unsafe { create_ticket_callback(api, env, c"spoliaStreamDrain", resume_pump_cb, &ticket) }?;
    let on_error =
        unsafe { create_ticket_callback(api, env, c"spoliaStreamError", reject_pump_cb, &ticket) }?;
    let on_close =
        unsafe { create_ticket_callback(api, env, c"spoliaStreamClose", close_pump_cb, &ticket) }?;

    let mut recv_ref = ptr::null_mut();
    let mut drain_ref = ptr::null_mut();
    let mut error_ref = ptr::null_mut();
    let mut close_ref = ptr::null_mut();
    let refs_ok = unsafe { (api.create_reference)(env, recv, 1, &raw mut recv_ref) } == NAPI_OK
        && unsafe { (api.create_reference)(env, on_drain, 1, &raw mut drain_ref) } == NAPI_OK
        && unsafe { (api.create_reference)(env, on_error, 1, &raw mut error_ref) } == NAPI_OK
        && unsafe { (api.create_reference)(env, on_close, 1, &raw mut close_ref) } == NAPI_OK;
    let listeners = WritableListeners {
        recv_ref,
        drain_ref,
        error_ref,
        close_ref,
    };
    if !refs_ok {
        unsafe { listeners.delete_refs_only(api, env) };
        return Err("failed to pin writable backpressure listener references".into());
    }
    *ticket.listeners.borrow_mut() = Some(listeners);

    for (event, cb_val) in [
        ("drain", on_drain),
        ("error", on_error),
        ("close", on_close),
    ] {
        let ev_str = unsafe { js_str(api, env, event) }?;
        let args = [ev_str, cb_val];
        let mut ignored = ptr::null_mut();
        if let Err(err) = check(
            unsafe { (api.call_function)(env, recv, once_fn, 2, args.as_ptr(), &raw mut ignored) },
            "writable.once",
        ) {
            if let Some(l) = ticket.listeners.borrow_mut().take() {
                unsafe { l.detach_and_delete(api, env) };
            }
            return Err(err);
        }
    }
    Ok(())
}
