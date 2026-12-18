//! Node-API v8 JavaScript value construction, error creation, and binary buffer extraction.
//!
//! Bridges UTF-8 strings, `Buffer`/`Uint8Array`/`ArrayBuffer` slices, and JS errors across the
//! raw `NapiApi` C-ABI table without external macro dependencies.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

use crate::napi_sys::{
    NAPI_NULL, NAPI_OK, NAPI_STRING, NAPI_UINT8_ARRAY, NAPI_UNDEFINED, NapiApi, NapiDeferred,
    NapiEnv, NapiValue, check,
};

#[expect(unsafe_code)]
pub(crate) unsafe fn throw_js_error(api: &NapiApi, env: NapiEnv, is_type_err: bool, msg: &str) {
    let sanitized = msg.replace('\0', " ");
    let c_msg = CString::new(sanitized).unwrap_or_else(|_| CString::from(c"spolia-node error"));
    // SAFETY: `env` is active on JS thread and `c_msg` is NUL-terminated.
    unsafe {
        if is_type_err {
            (api.throw_type_error)(env, ptr::null(), c_msg.as_ptr());
        } else {
            (api.throw_error)(env, ptr::null(), c_msg.as_ptr());
        }
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn js_error_obj(api: &NapiApi, env: NapiEnv, msg: &str) -> Option<NapiValue> {
    let msg_val = unsafe { js_str(api, env, msg) }.ok()?;
    let mut err_obj = ptr::null_mut();
    if unsafe { (api.create_error)(env, ptr::null_mut(), msg_val, &raw mut err_obj) } == NAPI_OK {
        Some(err_obj)
    } else {
        Some(msg_val)
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn reject_with_message(
    api: &NapiApi,
    env: NapiEnv,
    deferred: NapiDeferred,
    msg: &str,
) {
    if let Some(err_val) = unsafe { js_error_obj(api, env, msg) } {
        let _ = unsafe { (api.reject_deferred)(env, deferred, err_val) };
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn js_undefined(api: &NapiApi, env: NapiEnv) -> Result<NapiValue, String> {
    let mut out = ptr::null_mut();
    check(
        unsafe { (api.get_undefined)(env, &raw mut out) },
        "napi_get_undefined",
    )?;
    Ok(out)
}

#[expect(unsafe_code)]
pub(crate) unsafe fn js_null(api: &NapiApi, env: NapiEnv) -> Result<NapiValue, String> {
    let mut out = ptr::null_mut();
    check(
        unsafe { (api.get_null)(env, &raw mut out) },
        "napi_get_null",
    )?;
    Ok(out)
}

#[expect(unsafe_code)]
pub(crate) unsafe fn js_str(api: &NapiApi, env: NapiEnv, s: &str) -> Result<NapiValue, String> {
    let mut out = ptr::null_mut();
    check(
        unsafe {
            (api.create_string_utf8)(env, s.as_ptr().cast::<c_char>(), s.len(), &raw mut out)
        },
        "napi_create_string_utf8",
    )?;
    Ok(out)
}

#[expect(unsafe_code)]
pub(crate) unsafe fn js_buffer_copy(
    api: &NapiApi,
    env: NapiEnv,
    bytes: &[u8],
) -> Result<NapiValue, String> {
    let mut out = ptr::null_mut();
    let src_ptr = if bytes.is_empty() {
        ptr::NonNull::<u8>::dangling().as_ptr().cast::<c_void>()
    } else {
        bytes.as_ptr().cast::<c_void>()
    };
    check(
        unsafe {
            (api.create_buffer_copy)(env, bytes.len(), src_ptr, ptr::null_mut(), &raw mut out)
        },
        "napi_create_buffer_copy",
    )?;
    Ok(out)
}

#[expect(unsafe_code)]
pub(crate) unsafe fn set_prop(
    api: &NapiApi,
    env: NapiEnv,
    obj: NapiValue,
    name: &'static CStr,
    val: NapiValue,
) -> Result<(), String> {
    check(
        unsafe { (api.set_named_property)(env, obj, name.as_ptr(), val) },
        "napi_set_named_property",
    )
}

#[expect(unsafe_code)]
pub(crate) unsafe fn js_typeof(api: &NapiApi, env: NapiEnv, val: NapiValue) -> Result<i32, String> {
    let mut ty = 0i32;
    check(
        unsafe { (api.typeof_val)(env, val, &raw mut ty) },
        "napi_typeof",
    )?;
    Ok(ty)
}

#[expect(unsafe_code)]
pub(crate) unsafe fn read_utf8_string(
    api: &NapiApi,
    env: NapiEnv,
    val: NapiValue,
) -> Result<String, String> {
    let mut len = 0usize;
    check(
        unsafe { (api.get_value_string_utf8)(env, val, ptr::null_mut(), 0, &raw mut len) },
        "napi_get_value_string_utf8(len)",
    )?;
    let mut buf = vec![0u8; len + 1];
    let mut copied = 0usize;
    check(
        unsafe {
            (api.get_value_string_utf8)(
                env,
                val,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &raw mut copied,
            )
        },
        "napi_get_value_string_utf8(data)",
    )?;
    buf.truncate(copied);
    String::from_utf8(buf).map_err(|err| format!("invalid UTF-8 string from JS: {err}"))
}

/// Zero-copy borrowed slice from a JS `Buffer`/`Uint8Array`/`ArrayBuffer` or owned UTF-8 `string`.
pub(crate) enum JsBytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl JsBytes<'_> {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }

    pub(crate) fn into_owned(self) -> Vec<u8> {
        match self {
            Self::Borrowed(s) => s.to_vec(),
            Self::Owned(v) => v,
        }
    }
}

#[expect(unsafe_code)]
unsafe fn slice_non_empty<'a>(data: *mut c_void, len: usize) -> Result<&'a [u8], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() || len > isize::MAX as usize {
        return Err("JS binary buffer has null data pointer for non-zero length".into());
    }
    // SAFETY: Non-null data pointer verified; V8 backing store remains pinned for sync call.
    Ok(unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len) })
}

#[expect(unsafe_code)]
pub(crate) unsafe fn extract_js_bytes<'a>(
    api: &NapiApi,
    env: NapiEnv,
    val: NapiValue,
) -> Result<Option<JsBytes<'a>>, String> {
    if val.is_null() {
        return Ok(None);
    }
    let ty = unsafe { js_typeof(api, env, val) }?;
    if ty == NAPI_UNDEFINED || ty == NAPI_NULL {
        return Ok(None);
    }
    if ty == NAPI_STRING {
        return Ok(Some(JsBytes::Owned(
            unsafe { read_utf8_string(api, env, val) }?.into_bytes(),
        )));
    }
    let mut is_buf = false;
    check(
        unsafe { (api.is_buffer)(env, val, &raw mut is_buf) },
        "napi_is_buffer",
    )?;
    if is_buf {
        let mut data = ptr::null_mut();
        let mut len = 0usize;
        check(
            unsafe { (api.get_buffer_info)(env, val, &raw mut data, &raw mut len) },
            "napi_get_buffer_info",
        )?;
        return Ok(Some(JsBytes::Borrowed(unsafe {
            slice_non_empty(data, len)
        }?)));
    }
    let mut is_ta = false;
    check(
        unsafe { (api.is_typedarray)(env, val, &raw mut is_ta) },
        "napi_is_typedarray",
    )?;
    if is_ta {
        let mut ta_type = 0i32;
        let mut len = 0usize;
        let mut data = ptr::null_mut();
        check(
            unsafe {
                (api.get_typedarray_info)(
                    env,
                    val,
                    &raw mut ta_type,
                    &raw mut len,
                    &raw mut data,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            "napi_get_typedarray_info",
        )?;
        if ta_type != NAPI_UINT8_ARRAY {
            return Err("expected Buffer, Uint8Array, ArrayBuffer, string, or null".into());
        }
        return Ok(Some(JsBytes::Borrowed(unsafe {
            slice_non_empty(data, len)
        }?)));
    }
    let mut is_ab = false;
    check(
        unsafe { (api.is_arraybuffer)(env, val, &raw mut is_ab) },
        "napi_is_arraybuffer",
    )?;
    if is_ab {
        let mut data = ptr::null_mut();
        let mut len = 0usize;
        check(
            unsafe { (api.get_arraybuffer_info)(env, val, &raw mut data, &raw mut len) },
            "napi_get_arraybuffer_info",
        )?;
        return Ok(Some(JsBytes::Borrowed(unsafe {
            slice_non_empty(data, len)
        }?)));
    }
    Err("expected Buffer, Uint8Array, ArrayBuffer, string, or null".into())
}
