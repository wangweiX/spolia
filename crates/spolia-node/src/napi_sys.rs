//! Raw Node-API v8 C-ABI types and runtime dynamic symbol loader.
//!
//! Resolves `napi_*` host symbols dynamically from the active Node.js/Bun/Deno process via
//! `dlsym(RTLD_DEFAULT, ...)` (Unix) or `GetModuleHandleA`/`GetProcAddress` (Windows), eliminating
//! link-time host coupling and allowing `cargo test --workspace` to link cleanly on all platforms.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::OnceLock;

/// Opaque Node-API environment handle.
pub type NapiEnv = *mut c_void;
/// Opaque JavaScript value handle.
pub type NapiValue = *mut c_void;
/// Opaque Node-API reference handle.
pub type NapiRef = *mut c_void;
/// Opaque callback info handle.
pub type NapiCallbackInfo = *mut c_void;
/// Opaque promise deferred handle.
pub type NapiDeferred = *mut c_void;
/// Opaque libuv async work handle.
pub type NapiAsyncWork = *mut c_void;
/// Opaque Node-API handle scope for bounding temporary V8 handles.
pub type NapiHandleScope = *mut c_void;
/// Opaque Node-API threadsafe function handle (`NAPI_VERSION >= 4`).
pub type NapiThreadsafeFunction = *mut c_void;
/// Node-API status code (`0 == napi_ok`).
pub type NapiStatus = i32;

pub(crate) const NAPI_OK: NapiStatus = 0;
pub(crate) const NAPI_AUTO_LENGTH: usize = usize::MAX;
pub(crate) const NAPI_DEFAULT_METHOD: u32 = (1 << 0) | (1 << 2);

pub(crate) const NAPI_UNDEFINED: i32 = 0;
pub(crate) const NAPI_NULL: i32 = 1;
pub(crate) const NAPI_BOOLEAN: i32 = 2;
pub(crate) const NAPI_NUMBER: i32 = 3;
pub(crate) const NAPI_STRING: i32 = 4;
pub(crate) const NAPI_OBJECT: i32 = 6;
pub(crate) const NAPI_FUNCTION: i32 = 7;
pub(crate) const NAPI_UINT8_ARRAY: i32 = 1;

pub(crate) const NAPI_TSFN_RELEASE: i32 = 0;
pub(crate) const NAPI_TSFN_ABORT: i32 = 1;
pub(crate) const NAPI_TSFN_BLOCKING: i32 = 1;

pub(crate) type NapiCallback = unsafe extern "C" fn(NapiEnv, NapiCallbackInfo) -> NapiValue;
pub(crate) type NapiFinalize = unsafe extern "C" fn(NapiEnv, *mut c_void, *mut c_void);
pub(crate) type NapiCleanupHook = unsafe extern "C" fn(*mut c_void);
pub(crate) type NapiAsyncExecuteCallback = unsafe extern "C" fn(NapiEnv, *mut c_void);
pub(crate) type NapiAsyncCompleteCallback = unsafe extern "C" fn(NapiEnv, NapiStatus, *mut c_void);
pub(crate) type NapiTsfnCallJs = unsafe extern "C" fn(NapiEnv, NapiValue, *mut c_void, *mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NapiTypeTag {
    pub(crate) lower: u64,
    pub(crate) upper: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NapiPropertyDescriptor {
    pub(crate) utf8name: *const c_char,
    pub(crate) name: NapiValue,
    pub(crate) method: Option<NapiCallback>,
    pub(crate) getter: Option<NapiCallback>,
    pub(crate) setter: Option<NapiCallback>,
    pub(crate) value: NapiValue,
    pub(crate) attributes: u32,
    pub(crate) data: *mut c_void,
}

impl NapiPropertyDescriptor {
    pub(crate) const fn method(name: &'static CStr, cb: NapiCallback) -> Self {
        Self {
            utf8name: name.as_ptr(),
            name: ptr::null_mut(),
            method: Some(cb),
            getter: None,
            setter: None,
            value: ptr::null_mut(),
            attributes: NAPI_DEFAULT_METHOD,
            data: ptr::null_mut(),
        }
    }
}

pub(crate) struct NapiApi {
    pub(crate) get_undefined: unsafe extern "C" fn(NapiEnv, *mut NapiValue) -> NapiStatus,
    pub(crate) get_null: unsafe extern "C" fn(NapiEnv, *mut NapiValue) -> NapiStatus,
    pub(crate) get_boolean: unsafe extern "C" fn(NapiEnv, bool, *mut NapiValue) -> NapiStatus,
    pub(crate) create_object: unsafe extern "C" fn(NapiEnv, *mut NapiValue) -> NapiStatus,
    pub(crate) create_array_with_length:
        unsafe extern "C" fn(NapiEnv, usize, *mut NapiValue) -> NapiStatus,
    pub(crate) create_double: unsafe extern "C" fn(NapiEnv, f64, *mut NapiValue) -> NapiStatus,
    pub(crate) create_uint32: unsafe extern "C" fn(NapiEnv, u32, *mut NapiValue) -> NapiStatus,
    pub(crate) create_string_utf8:
        unsafe extern "C" fn(NapiEnv, *const c_char, usize, *mut NapiValue) -> NapiStatus,
    pub(crate) create_function: unsafe extern "C" fn(
        NapiEnv,
        *const c_char,
        usize,
        NapiCallback,
        *mut c_void,
        *mut NapiValue,
    ) -> NapiStatus,
    pub(crate) typeof_val: unsafe extern "C" fn(NapiEnv, NapiValue, *mut i32) -> NapiStatus,
    pub(crate) get_value_int64: unsafe extern "C" fn(NapiEnv, NapiValue, *mut i64) -> NapiStatus,
    pub(crate) get_value_bool: unsafe extern "C" fn(NapiEnv, NapiValue, *mut bool) -> NapiStatus,
    pub(crate) get_value_string_utf8:
        unsafe extern "C" fn(NapiEnv, NapiValue, *mut c_char, usize, *mut usize) -> NapiStatus,
    pub(crate) set_named_property:
        unsafe extern "C" fn(NapiEnv, NapiValue, *const c_char, NapiValue) -> NapiStatus,
    pub(crate) get_named_property:
        unsafe extern "C" fn(NapiEnv, NapiValue, *const c_char, *mut NapiValue) -> NapiStatus,
    pub(crate) set_element: unsafe extern "C" fn(NapiEnv, NapiValue, u32, NapiValue) -> NapiStatus,
    pub(crate) get_cb_info: unsafe extern "C" fn(
        NapiEnv,
        NapiCallbackInfo,
        *mut usize,
        *mut NapiValue,
        *mut NapiValue,
        *mut *mut c_void,
    ) -> NapiStatus,
    pub(crate) define_class: unsafe extern "C" fn(
        NapiEnv,
        *const c_char,
        usize,
        NapiCallback,
        *mut c_void,
        usize,
        *const NapiPropertyDescriptor,
        *mut NapiValue,
    ) -> NapiStatus,
    pub(crate) wrap: unsafe extern "C" fn(
        NapiEnv,
        NapiValue,
        *mut c_void,
        Option<NapiFinalize>,
        *mut c_void,
        *mut NapiRef,
    ) -> NapiStatus,
    pub(crate) unwrap: unsafe extern "C" fn(NapiEnv, NapiValue, *mut *mut c_void) -> NapiStatus,
    pub(crate) add_finalizer: unsafe extern "C" fn(
        NapiEnv,
        NapiValue,
        *mut c_void,
        Option<NapiFinalize>,
        *mut c_void,
        *mut NapiRef,
    ) -> NapiStatus,
    pub(crate) create_reference:
        unsafe extern "C" fn(NapiEnv, NapiValue, u32, *mut NapiRef) -> NapiStatus,
    pub(crate) delete_reference: unsafe extern "C" fn(NapiEnv, NapiRef) -> NapiStatus,
    pub(crate) get_reference_value:
        unsafe extern "C" fn(NapiEnv, NapiRef, *mut NapiValue) -> NapiStatus,
    pub(crate) type_tag_object:
        unsafe extern "C" fn(NapiEnv, NapiValue, *const NapiTypeTag) -> NapiStatus,
    pub(crate) check_object_type_tag:
        unsafe extern "C" fn(NapiEnv, NapiValue, *const NapiTypeTag, *mut bool) -> NapiStatus,
    pub(crate) create_error:
        unsafe extern "C" fn(NapiEnv, NapiValue, NapiValue, *mut NapiValue) -> NapiStatus,
    pub(crate) throw_error:
        unsafe extern "C" fn(NapiEnv, *const c_char, *const c_char) -> NapiStatus,
    pub(crate) throw_type_error:
        unsafe extern "C" fn(NapiEnv, *const c_char, *const c_char) -> NapiStatus,
    pub(crate) create_buffer_copy: unsafe extern "C" fn(
        NapiEnv,
        usize,
        *const c_void,
        *mut *mut c_void,
        *mut NapiValue,
    ) -> NapiStatus,
    pub(crate) is_buffer: unsafe extern "C" fn(NapiEnv, NapiValue, *mut bool) -> NapiStatus,
    pub(crate) get_buffer_info:
        unsafe extern "C" fn(NapiEnv, NapiValue, *mut *mut c_void, *mut usize) -> NapiStatus,
    pub(crate) is_typedarray: unsafe extern "C" fn(NapiEnv, NapiValue, *mut bool) -> NapiStatus,
    pub(crate) get_typedarray_info: unsafe extern "C" fn(
        NapiEnv,
        NapiValue,
        *mut i32,
        *mut usize,
        *mut *mut c_void,
        *mut NapiValue,
        *mut usize,
    ) -> NapiStatus,
    pub(crate) is_arraybuffer: unsafe extern "C" fn(NapiEnv, NapiValue, *mut bool) -> NapiStatus,
    pub(crate) get_arraybuffer_info:
        unsafe extern "C" fn(NapiEnv, NapiValue, *mut *mut c_void, *mut usize) -> NapiStatus,
    pub(crate) create_promise:
        unsafe extern "C" fn(NapiEnv, *mut NapiDeferred, *mut NapiValue) -> NapiStatus,
    pub(crate) resolve_deferred:
        unsafe extern "C" fn(NapiEnv, NapiDeferred, NapiValue) -> NapiStatus,
    pub(crate) reject_deferred:
        unsafe extern "C" fn(NapiEnv, NapiDeferred, NapiValue) -> NapiStatus,
    pub(crate) is_promise: unsafe extern "C" fn(NapiEnv, NapiValue, *mut bool) -> NapiStatus,
    pub(crate) create_async_work: unsafe extern "C" fn(
        NapiEnv,
        NapiValue,
        NapiValue,
        NapiAsyncExecuteCallback,
        NapiAsyncCompleteCallback,
        *mut c_void,
        *mut NapiAsyncWork,
    ) -> NapiStatus,
    pub(crate) queue_async_work: unsafe extern "C" fn(NapiEnv, NapiAsyncWork) -> NapiStatus,
    pub(crate) delete_async_work: unsafe extern "C" fn(NapiEnv, NapiAsyncWork) -> NapiStatus,
    pub(crate) call_function: unsafe extern "C" fn(
        NapiEnv,
        NapiValue,
        NapiValue,
        usize,
        *const NapiValue,
        *mut NapiValue,
    ) -> NapiStatus,
    pub(crate) open_handle_scope: unsafe extern "C" fn(NapiEnv, *mut NapiHandleScope) -> NapiStatus,
    pub(crate) close_handle_scope: unsafe extern "C" fn(NapiEnv, NapiHandleScope) -> NapiStatus,
    pub(crate) is_exception_pending: unsafe extern "C" fn(NapiEnv, *mut bool) -> NapiStatus,
    pub(crate) get_and_clear_last_exception:
        unsafe extern "C" fn(NapiEnv, *mut NapiValue) -> NapiStatus,
    pub(crate) add_env_cleanup_hook:
        unsafe extern "C" fn(NapiEnv, NapiCleanupHook, *mut c_void) -> NapiStatus,
    pub(crate) remove_env_cleanup_hook:
        unsafe extern "C" fn(NapiEnv, NapiCleanupHook, *mut c_void) -> NapiStatus,
    pub(crate) create_threadsafe_function: unsafe extern "C" fn(
        NapiEnv,
        NapiValue,
        NapiValue,
        NapiValue,
        usize,
        usize,
        *mut c_void,
        Option<NapiFinalize>,
        *mut c_void,
        Option<NapiTsfnCallJs>,
        *mut NapiThreadsafeFunction,
    ) -> NapiStatus,
    pub(crate) call_threadsafe_function:
        unsafe extern "C" fn(NapiThreadsafeFunction, *mut c_void, i32) -> NapiStatus,
    pub(crate) release_threadsafe_function:
        unsafe extern "C" fn(NapiThreadsafeFunction, i32) -> NapiStatus,
}

static NAPI_TABLE: OnceLock<Result<NapiApi, &'static str>> = OnceLock::new();

#[cfg(unix)]
#[expect(unsafe_code)]
fn lookup_symbol(name: &'static CStr) -> Option<*mut c_void> {
    // SAFETY: `RTLD_DEFAULT` and valid static NUL-terminated symbol name are safe for `dlsym`.
    let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    (!ptr.is_null()).then_some(ptr)
}

#[cfg(windows)]
#[expect(unsafe_code)]
fn lookup_symbol(name: &'static CStr) -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleA(module_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, proc_name: *const c_char) -> *mut c_void;
    }
    let modules = [ptr::null(), c"node.dll".as_ptr(), c"libnode.dll".as_ptr()];
    for module_name in modules {
        // SAFETY: Valid null or static NUL-terminated DLL name and symbol name.
        let handle = unsafe { GetModuleHandleA(module_name) };
        if !handle.is_null() {
            let sym = unsafe { GetProcAddress(handle, name.as_ptr()) };
            if !sym.is_null() {
                return Some(sym);
            }
        }
    }
    None
}

#[expect(unsafe_code)]
unsafe fn load_fn<T: Copy>(name: &'static CStr) -> Result<T, &'static str> {
    let raw = lookup_symbol(name).ok_or_else(|| name.to_str().unwrap_or("napi_symbol"))?;
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
    // SAFETY: Caller ensures `T` is a C function pointer matching Node-API v8 symbol `name`.
    Ok(unsafe { std::mem::transmute_copy(&raw) })
}

#[expect(unsafe_code)]
pub(crate) fn napi_api() -> Result<&'static NapiApi, &'static str> {
    NAPI_TABLE
        .get_or_init(|| {
            // SAFETY: Every signature matches `js_native_api.h` and `node_api.h` (NAPI_VERSION 8).
            unsafe {
                Ok(NapiApi {
                    get_undefined: load_fn(c"napi_get_undefined")?,
                    get_null: load_fn(c"napi_get_null")?,
                    get_boolean: load_fn(c"napi_get_boolean")?,
                    create_object: load_fn(c"napi_create_object")?,
                    create_array_with_length: load_fn(c"napi_create_array_with_length")?,
                    create_double: load_fn(c"napi_create_double")?,
                    create_uint32: load_fn(c"napi_create_uint32")?,
                    create_string_utf8: load_fn(c"napi_create_string_utf8")?,
                    create_function: load_fn(c"napi_create_function")?,
                    typeof_val: load_fn(c"napi_typeof")?,
                    get_value_int64: load_fn(c"napi_get_value_int64")?,
                    get_value_bool: load_fn(c"napi_get_value_bool")?,
                    get_value_string_utf8: load_fn(c"napi_get_value_string_utf8")?,
                    set_named_property: load_fn(c"napi_set_named_property")?,
                    get_named_property: load_fn(c"napi_get_named_property")?,
                    set_element: load_fn(c"napi_set_element")?,
                    get_cb_info: load_fn(c"napi_get_cb_info")?,
                    define_class: load_fn(c"napi_define_class")?,
                    wrap: load_fn(c"napi_wrap")?,
                    unwrap: load_fn(c"napi_unwrap")?,
                    add_finalizer: load_fn(c"napi_add_finalizer")?,
                    create_reference: load_fn(c"napi_create_reference")?,
                    delete_reference: load_fn(c"napi_delete_reference")?,
                    get_reference_value: load_fn(c"napi_get_reference_value")?,
                    type_tag_object: load_fn(c"napi_type_tag_object")?,
                    check_object_type_tag: load_fn(c"napi_check_object_type_tag")?,
                    create_error: load_fn(c"napi_create_error")?,
                    throw_error: load_fn(c"napi_throw_error")?,
                    throw_type_error: load_fn(c"napi_throw_type_error")?,
                    create_buffer_copy: load_fn(c"napi_create_buffer_copy")?,
                    is_buffer: load_fn(c"napi_is_buffer")?,
                    get_buffer_info: load_fn(c"napi_get_buffer_info")?,
                    is_typedarray: load_fn(c"napi_is_typedarray")?,
                    get_typedarray_info: load_fn(c"napi_get_typedarray_info")?,
                    is_arraybuffer: load_fn(c"napi_is_arraybuffer")?,
                    get_arraybuffer_info: load_fn(c"napi_get_arraybuffer_info")?,
                    create_promise: load_fn(c"napi_create_promise")?,
                    resolve_deferred: load_fn(c"napi_resolve_deferred")?,
                    reject_deferred: load_fn(c"napi_reject_deferred")?,
                    is_promise: load_fn(c"napi_is_promise")?,
                    create_async_work: load_fn(c"napi_create_async_work")?,
                    queue_async_work: load_fn(c"napi_queue_async_work")?,
                    delete_async_work: load_fn(c"napi_delete_async_work")?,
                    call_function: load_fn(c"napi_call_function")?,
                    open_handle_scope: load_fn(c"napi_open_handle_scope")?,
                    close_handle_scope: load_fn(c"napi_close_handle_scope")?,
                    is_exception_pending: load_fn(c"napi_is_exception_pending")?,
                    get_and_clear_last_exception: load_fn(c"napi_get_and_clear_last_exception")?,
                    add_env_cleanup_hook: load_fn(c"napi_add_env_cleanup_hook")?,
                    remove_env_cleanup_hook: load_fn(c"napi_remove_env_cleanup_hook")?,
                    create_threadsafe_function: load_fn(c"napi_create_threadsafe_function")?,
                    call_threadsafe_function: load_fn(c"napi_call_threadsafe_function")?,
                    release_threadsafe_function: load_fn(c"napi_release_threadsafe_function")?,
                })
            }
        })
        .as_ref()
        .map_err(|e| *e)
}

pub(crate) fn check(status: NapiStatus, ctx: &str) -> Result<(), String> {
    if status == NAPI_OK {
        Ok(())
    } else {
        Err(format!("Node-API call `{ctx}` failed with status {status}"))
    }
}
