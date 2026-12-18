//! Bounded-chunk Node-API v8 streaming JSON writer adapter and shared writer helpers.
//!
//! Bridges `spolia::Engine::analyze_to_compressed_writer` and `analyze_dual_to_compressed_writer`
//! into either a JS callback `(chunk: Buffer) => void` or a writable object
//! `{ write(chunk: Buffer): unknown }`. Each chunk is bounded to `1 MiB` and wrapped in an explicit
//! `HandleScopeGuard` so V8 reclaims transient `Buffer` handles immediately.

use std::io::{self, Write};
use std::ptr;

use spolia::AnalysisInput;

use crate::convert::{ParsedAnalyzeOptions, build_hot_summary_js, parse_analyze_options};
use crate::handles::{NativeEngine, TAG_ENGINE, get_args, js_usize_num, napi_guard, unwrap_tagged};
use crate::napi_sys::{
    NAPI_FUNCTION, NAPI_OBJECT, NAPI_OK, NapiApi, NapiCallbackInfo, NapiEnv, NapiHandleScope,
    NapiValue, check,
};
use crate::napi_val::{JsBytes, extract_js_bytes, js_buffer_copy, js_typeof, js_undefined};

/// Upper bound for each transient `Buffer` chunk emitted to JS writers (`1 MiB`).
pub(crate) const NODE_STREAM_CHUNK_BYTES: usize = 1024 * 1024;

pub(crate) struct HandleScopeGuard<'a> {
    api: &'a NapiApi,
    env: NapiEnv,
    scope: NapiHandleScope,
}

impl<'a> HandleScopeGuard<'a> {
    #[expect(unsafe_code)]
    pub(crate) unsafe fn open(api: &'a NapiApi, env: NapiEnv) -> Result<Self, String> {
        let mut scope = ptr::null_mut();
        // SAFETY: Invoked on the active JS thread inside a Node-API callback or TSFN handler.
        let open_st = unsafe { (api.open_handle_scope)(env, &raw mut scope) };
        if open_st != NAPI_OK {
            return Err(format!(
                "napi_open_handle_scope failed with status {open_st}"
            ));
        }
        Ok(Self { api, env, scope })
    }
}

impl Drop for HandleScopeGuard<'_> {
    #[expect(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `scope` was opened by `napi_open_handle_scope` on the same active `env`.
        let _ = unsafe { (self.api.close_handle_scope)(self.env, self.scope) };
    }
}

pub(crate) struct ResolvedJsWriter {
    pub(crate) recv: NapiValue,
    pub(crate) func: NapiValue,
    pub(crate) is_object_writer: bool,
}

#[expect(unsafe_code)]
pub(crate) unsafe fn resolve_js_writer(
    api: &NapiApi,
    env: NapiEnv,
    arg: NapiValue,
) -> Result<ResolvedJsWriter, (bool, String)> {
    const WRITER_TYPE_ERR: &str =
        "writer must be a function `(chunk: Buffer) => void` or object with `.write(chunk)`";
    if arg.is_null() {
        return Err((true, WRITER_TYPE_ERR.into()));
    }
    let ty = unsafe { js_typeof(api, env, arg) }.map_err(|e| (false, e))?;
    if ty == NAPI_FUNCTION {
        let recv = unsafe { js_undefined(api, env) }.map_err(|e| (false, e))?;
        return Ok(ResolvedJsWriter {
            recv,
            func: arg,
            is_object_writer: false,
        });
    }
    if ty == NAPI_OBJECT {
        let mut prop = ptr::null_mut();
        check(
            unsafe { (api.get_named_property)(env, arg, c"write".as_ptr(), &raw mut prop) },
            "get writer.write",
        )
        .map_err(|e| (false, e))?;
        let prop_ty = unsafe { js_typeof(api, env, prop) }.map_err(|e| (false, e))?;
        if prop_ty == NAPI_FUNCTION {
            return Ok(ResolvedJsWriter {
                recv: arg,
                func: prop,
                is_object_writer: true,
            });
        }
    }
    Err((true, WRITER_TYPE_ERR.into()))
}

struct JsChunkWriter<'a> {
    api: &'a NapiApi,
    env: NapiEnv,
    recv: NapiValue,
    func: NapiValue,
    bytes_written: usize,
    error: Option<String>,
}

impl<'a> JsChunkWriter<'a> {
    const fn new(api: &'a NapiApi, env: NapiEnv, recv: NapiValue, func: NapiValue) -> Self {
        Self {
            api,
            env,
            recv,
            func,
            bytes_written: 0,
            error: None,
        }
    }

    #[expect(unsafe_code)]
    fn emit_chunk(&mut self, chunk: &[u8]) -> io::Result<()> {
        let _scope_guard = match unsafe { HandleScopeGuard::open(self.api, self.env) } {
            Ok(g) => g,
            Err(msg) => {
                self.error = Some(msg.clone());
                return Err(io::Error::other(msg));
            }
        };
        let js_buf = match unsafe { js_buffer_copy(self.api, self.env, chunk) } {
            Ok(buf) => buf,
            Err(msg) => {
                self.error = Some(msg.clone());
                return Err(io::Error::other(msg));
            }
        };
        let mut ret = ptr::null_mut();
        // SAFETY: `recv`, `func`, and `js_buf` are valid JS handles on the active `env`.
        let call_st = unsafe {
            (self.api.call_function)(self.env, self.recv, self.func, 1, &js_buf, &raw mut ret)
        };
        if call_st != NAPI_OK {
            let msg = format!("JS writer callback failed with status {call_st}");
            self.error = Some(msg.clone());
            return Err(io::Error::other(msg));
        }
        self.bytes_written = self.bytes_written.saturating_add(chunk.len());
        Ok(())
    }
}

impl Write for JsChunkWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        for chunk in buf.chunks(NODE_STREAM_CHUNK_BYTES) {
            self.emit_chunk(chunk)?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) struct WriterCallArgs<'a> {
    pub(crate) engine: &'a NativeEngine,
    pub(crate) target: ResolvedJsWriter,
    pub(crate) body: Option<JsBytes<'a>>,
    pub(crate) env_bytes: Option<JsBytes<'a>>,
    pub(crate) opts: ParsedAnalyzeOptions,
}

#[expect(unsafe_code)]
pub(crate) unsafe fn parse_writer_call_args<'a>(
    api: &NapiApi,
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> Result<WriterCallArgs<'a>, (bool, String)> {
    let (argc, argv, this_arg) =
        unsafe { get_args::<4>(api, env, info) }.map_err(|e| (false, e))?;
    let engine =
        unsafe { unwrap_tagged::<NativeEngine>(api, env, this_arg, &TAG_ENGINE, "Engine") }?;
    if argc < 1 {
        return Err((
            true,
            "writer callback or writable object is required as argument 0".into(),
        ));
    }
    let target = unsafe { resolve_js_writer(api, env, argv[0]) }?;
    let body = if argc >= 2 {
        unsafe { extract_js_bytes(api, env, argv[1]) }.map_err(|e| (true, e))?
    } else {
        None
    };
    let env_bytes = if argc >= 3 {
        unsafe { extract_js_bytes(api, env, argv[2]) }.map_err(|e| (true, e))?
    } else {
        None
    };
    let opts = if argc >= 4 {
        unsafe { parse_analyze_options(api, env, argv[3]) }.map_err(|e| (true, e))?
    } else {
        ParsedAnalyzeOptions::default()
    };
    Ok(WriterCallArgs {
        engine,
        target,
        body,
        env_bytes,
        opts,
    })
}

#[expect(unsafe_code)]
unsafe fn run_analyze_to_writer(
    env: NapiEnv,
    info: NapiCallbackInfo,
    want_summary: bool,
) -> NapiValue {
    let run = |api: &'static NapiApi| {
        let args = unsafe { parse_writer_call_args(api, env, info) }?;
        let input =
            AnalysisInput::from_envelope_json_bytes(args.env_bytes.as_ref().map(JsBytes::as_slice))
                .map_err(|e| (false, e.to_string()))?;

        let mut writer = JsChunkWriter::new(api, env, args.target.recv, args.target.func);
        if want_summary {
            let summary = args
                .engine
                .0
                .analyze_dual_to_compressed_writer(
                    &mut writer,
                    &input,
                    args.body.as_ref().map(JsBytes::as_slice),
                    args.opts.detail,
                    args.opts.compact,
                    args.opts.compression,
                )
                .map_err(|e| (false, writer.error.take().unwrap_or_else(|| e.to_string())))?;
            unsafe { build_hot_summary_js(api, env, &summary) }.map_err(|e| (false, e))
        } else {
            args.engine
                .0
                .analyze_to_compressed_writer(
                    &mut writer,
                    &input,
                    args.body.as_ref().map(JsBytes::as_slice),
                    args.opts.detail,
                    args.opts.compact,
                    args.opts.compression,
                )
                .map_err(|e| (false, writer.error.take().unwrap_or_else(|| e.to_string())))?;
            unsafe { js_usize_num(api, env, writer.bytes_written) }
        }
    };
    unsafe { napi_guard(env, run) }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn engine_analyze_to_writer(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe { run_analyze_to_writer(env, info, false) }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn engine_analyze_dual_to_writer(
    env: NapiEnv,
    info: NapiCallbackInfo,
) -> NapiValue {
    unsafe { run_analyze_to_writer(env, info, true) }
}
