//! Zero-dependency C-ABI and Go FFI bindings for [`spolia`].
//!
//! Isolates all `unsafe` FFI pointer conversions outside the `#![forbid(unsafe_code)]` core crate,
//! exposing thread-safe opaque handles (`SpoliaEngine`, `SpoliaTokenCache`, `SpoliaExecutor`), stateless
//! goroutine-safe out-parameter error reporting, and dual-track JSON + POD hot-summary analysis.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

mod types;
mod writer;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;

use spolia::{
    AnalysisDetail, AnalysisInput, BoundedParallelExecutor, Engine, EngineConfig, ParallelExecutor,
    SCHEMA_VERSION, TokenCache,
};

pub use types::{
    SpoliaByteBuf, SpoliaHotSummary, SpoliaMediaOutcome, SpoliaStatus, SpoliaTokenCacheStats,
};
pub use writer::{
    SpoliaWriteFn, spolia_engine_analyze_to_compressed_writer, spolia_engine_analyze_to_writer,
};

use types::{ffi_guard, map_spolia_error, slice_from_ffi};
use writer::{PreparedAnalyzeInputs, RawAnalyzeSliceArgs, parse_compression_options};

/// Stable C-ABI contract version exported by `spolia-ffi`.
pub const SPOLIA_FFI_ABI_VERSION: u32 = 1;

/// Opaque, thread-safe handle wrapping a shared cross-request [`TokenCache`].
#[derive(Debug)]
pub struct SpoliaTokenCache(Arc<TokenCache>);

/// Opaque, thread-safe handle wrapping a shared process-wide [`BoundedParallelExecutor`].
#[derive(Debug)]
pub struct SpoliaExecutor(Arc<BoundedParallelExecutor>);

/// Opaque, thread-safe handle wrapping a zero-I/O [`Engine`].
#[derive(Debug)]
pub struct SpoliaEngine(Engine);

/// Returns the C-ABI version (`1`) exported by `spolia-ffi`.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub extern "C" fn spolia_abi_version() -> u32 {
    SPOLIA_FFI_ABI_VERSION
}

/// Returns the `spolia` JSON report contract schema version (`1`).
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub extern "C" fn spolia_schema_version() -> u32 {
    SCHEMA_VERSION
}

/// Frees a [`SpoliaByteBuf`] allocated by `spolia-ffi` and resets it to empty (null-safe).
///
/// # Safety
/// `buf` must be null or point to a [`SpoliaByteBuf`] allocated by `spolia-ffi`.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_byte_buf_free(buf: *mut SpoliaByteBuf) {
    if buf.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `buf` points to a valid `SpoliaByteBuf` allocated by `spolia-ffi`.
        unsafe { (*buf).free_in_place() };
    }));
}

/// Frees heap memory owned by a [`SpoliaMediaOutcome`] (null-safe).
///
/// # Safety
/// `outcome` must be null or point to a [`SpoliaMediaOutcome`] populated by `spolia-ffi`.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_media_outcome_free(outcome: *mut SpoliaMediaOutcome) {
    if outcome.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `outcome` points to a valid `SpoliaMediaOutcome`.
        unsafe { (*outcome).data.free_in_place() };
    }));
}

/// Allocates a new shared cross-request [`SpoliaTokenCache`] bounded to `max_entries`.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub extern "C" fn spolia_token_cache_new(max_entries: usize) -> *mut SpoliaTokenCache {
    match catch_unwind(AssertUnwindSafe(|| {
        Box::into_raw(Box::new(SpoliaTokenCache(TokenCache::shared(max_entries))))
    })) {
        Ok(ptr) => ptr,
        Err(_) => ptr::null_mut(),
    }
}

/// Clones a [`SpoliaTokenCache`] handle by incrementing its shared `Arc` reference count.
///
/// # Safety
/// `cache` must be null or a valid live [`SpoliaTokenCache`] pointer.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_token_cache_clone(
    cache: *const SpoliaTokenCache,
) -> *mut SpoliaTokenCache {
    if cache.is_null() {
        return ptr::null_mut();
    }
    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `cache` points to a valid live `SpoliaTokenCache`.
        let handle = unsafe { &*cache };
        Box::into_raw(Box::new(SpoliaTokenCache(Arc::clone(&handle.0))))
    })) {
        Ok(ptr) => ptr,
        Err(_) => ptr::null_mut(),
    }
}

/// Writes a point-in-time [`SpoliaTokenCacheStats`] snapshot into `out_stats`.
///
/// # Safety
/// `cache` must be a valid [`SpoliaTokenCache`] pointer and `out_stats` must be valid for writes.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_token_cache_stats(
    cache: *const SpoliaTokenCache,
    out_stats: *mut SpoliaTokenCacheStats,
) -> SpoliaStatus {
    if cache.is_null() || out_stats.is_null() {
        return SpoliaStatus::NullPtr;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Non-null pointers validated above; caller guarantees valid live references.
        let stats = SpoliaTokenCacheStats::from(unsafe { &*cache }.0.stats());
        // SAFETY: `out_stats` is non-null and writable per caller contract.
        unsafe { out_stats.write(stats) };
    })) {
        Ok(()) => SpoliaStatus::Ok,
        Err(_) => SpoliaStatus::Panic,
    }
}

/// Evicts all entries from a [`SpoliaTokenCache`].
///
/// # Safety
/// `cache` must be a valid live [`SpoliaTokenCache`] pointer.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_token_cache_clear(cache: *const SpoliaTokenCache) -> SpoliaStatus {
    if cache.is_null() {
        return SpoliaStatus::NullPtr;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `cache` points to a valid live `SpoliaTokenCache`.
        unsafe { &*cache }.0.clear();
    })) {
        Ok(()) => SpoliaStatus::Ok,
        Err(_) => SpoliaStatus::Panic,
    }
}

/// Frees a [`SpoliaTokenCache`] handle (null-safe).
///
/// # Safety
/// `cache` must be null or a pointer returned by `spolia_token_cache_new`/`spolia_token_cache_clone`.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_token_cache_free(cache: *mut SpoliaTokenCache) {
    if cache.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Pointer originated from `Box::into_raw` in `spolia_token_cache_new`/`clone`.
        drop(unsafe { Box::from_raw(cache) });
    }));
}

/// Allocates a shared [`SpoliaExecutor`] bounding concurrent BPE/JSON helper threads.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub extern "C" fn spolia_executor_new(max_concurrent_workers: usize) -> *mut SpoliaExecutor {
    match catch_unwind(AssertUnwindSafe(|| {
        Box::into_raw(Box::new(SpoliaExecutor(BoundedParallelExecutor::shared(
            max_concurrent_workers,
        ))))
    })) {
        Ok(ptr) => ptr,
        Err(_) => ptr::null_mut(),
    }
}

/// Returns the configured maximum worker concurrency of `exec` (`0` when null).
///
/// # Safety
/// `exec` must be null or a valid live [`SpoliaExecutor`] pointer.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_executor_max_workers(exec: *const SpoliaExecutor) -> usize {
    if exec.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `exec` points to a live `SpoliaExecutor`.
    unsafe { &*exec }.0.max_concurrent_workers()
}

/// Returns the currently active worker thread count of `exec` (`0` when null).
///
/// # Safety
/// `exec` must be null or a valid live [`SpoliaExecutor`] pointer.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_executor_active_workers(exec: *const SpoliaExecutor) -> usize {
    if exec.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `exec` points to a live `SpoliaExecutor`.
    unsafe { &*exec }.0.active_workers()
}

/// Frees a [`SpoliaExecutor`] handle (null-safe).
///
/// # Safety
/// `exec` must be null or a pointer returned by `spolia_executor_new`.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_executor_free(exec: *mut SpoliaExecutor) {
    if exec.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Pointer originated from `Box::into_raw` in `spolia_executor_new`.
        drop(unsafe { Box::from_raw(exec) });
    }));
}

/// Constructs a default stateless [`SpoliaEngine`] (`Locale::En`, built-in protocols and rules).
///
/// # Safety
/// `out_engine` must be non-null and writable; `out_error` may be null or writable.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_engine_new_default(
    out_engine: *mut *mut SpoliaEngine,
    out_error: *mut SpoliaByteBuf,
) -> SpoliaStatus {
    let run = || {
        if out_engine.is_null() {
            return Err((SpoliaStatus::NullPtr, "out_engine must not be null".into()));
        }
        let engine = Engine::new().map_err(map_spolia_error)?;
        // SAFETY: `out_engine` is non-null and writable per caller contract.
        unsafe { out_engine.write(Box::into_raw(Box::new(SpoliaEngine(engine)))) };
        Ok(())
    };
    // SAFETY: `out_error` is nullable or valid for writes per contract.
    unsafe { ffi_guard(out_error, run) }
}

/// Constructs a [`SpoliaEngine`] from optional JSON configuration and optional shared handles.
///
/// `shared_cache` and `shared_executor` are borrowed (their internal `Arc`s are cloned) so the
/// caller retains ownership and may attach the same cache/executor to multiple engines.
///
/// # Safety
/// `out_engine` must be non-null and writable; byte slices and optional handles must be valid.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_engine_new_with_config(
    config_ptr: *const u8,
    config_len: usize,
    shared_cache: *const SpoliaTokenCache,
    shared_executor: *const SpoliaExecutor,
    out_engine: *mut *mut SpoliaEngine,
    out_error: *mut SpoliaByteBuf,
) -> SpoliaStatus {
    let run = || {
        if out_engine.is_null() {
            return Err((SpoliaStatus::NullPtr, "out_engine must not be null".into()));
        }
        // SAFETY: Caller guarantees `(config_ptr, config_len)` is valid when `config_len > 0`.
        let config_bytes = unsafe { slice_from_ffi(config_ptr, config_len) }
            .map_err(|status| (status, "invalid config_ptr/config_len".into()))?;
        let config = EngineConfig::from_json_bytes(config_bytes).map_err(map_spolia_error)?;
        let cache_arc = if shared_cache.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees `shared_cache` points to a live `SpoliaTokenCache`.
            Some(Arc::clone(&unsafe { &*shared_cache }.0))
        };
        let exec_arc: Option<Arc<dyn ParallelExecutor>> = if shared_executor.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees `shared_executor` points to a live `SpoliaExecutor`.
            let cloned: Arc<BoundedParallelExecutor> = Arc::clone(&unsafe { &*shared_executor }.0);
            Some(cloned)
        };
        let engine = config
            .build_with_resources(cache_arc, exec_arc)
            .map_err(map_spolia_error)?;
        // SAFETY: `out_engine` is non-null and writable per caller contract.
        unsafe { out_engine.write(Box::into_raw(Box::new(SpoliaEngine(engine)))) };
        Ok(())
    };
    // SAFETY: `out_error` is nullable or valid for writes per contract.
    unsafe { ffi_guard(out_error, run) }
}

/// Frees a [`SpoliaEngine`] handle (null-safe).
///
/// # Safety
/// `engine` must be null or a pointer returned by `spolia_engine_new_*`.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_engine_free(engine: *mut SpoliaEngine) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Pointer originated from `Box::into_raw` in `spolia_engine_new_*`.
        drop(unsafe { Box::from_raw(engine) });
    }));
}

fn parse_detail_mode(detail_mode: i32) -> Result<Option<AnalysisDetail>, (SpoliaStatus, String)> {
    match detail_mode {
        -1 => Ok(None),
        0 => Ok(Some(AnalysisDetail::Full)),
        1 => Ok(Some(AnalysisDetail::SummaryOnly)),
        other => Err((
            SpoliaStatus::InvalidConfig,
            format!(
                "invalid detail_mode {other}; expected -1 (default), 0 (full), or 1 (summary_only)"
            ),
        )),
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe fn prepare_analyze_inputs<'a>(
    args: RawAnalyzeSliceArgs,
) -> Result<PreparedAnalyzeInputs<'a>, (SpoliaStatus, String)> {
    if args.engine.is_null() {
        return Err((SpoliaStatus::NullPtr, "engine must not be null".into()));
    }
    let detail_override = parse_detail_mode(args.detail_mode)?;
    let compression = parse_compression_options(args.compression_codec, args.compression_level)?;
    // SAFETY: Caller guarantees `(envelope_ptr, envelope_len)` is valid when non-empty.
    let env_bytes = unsafe { slice_from_ffi(args.envelope_ptr, args.envelope_len) }
        .map_err(|status| (status, "invalid envelope_ptr/envelope_len".into()))?;
    let input =
        AnalysisInput::from_envelope_json_bytes((!env_bytes.is_empty()).then_some(env_bytes))
            .map_err(map_spolia_error)?;
    let raw_body = if args.has_body {
        // SAFETY: Caller guarantees `(body_ptr, body_len)` is valid when non-empty.
        Some(
            unsafe { slice_from_ffi(args.body_ptr, args.body_len) }
                .map_err(|status| (status, "invalid body_ptr/body_len".into()))?,
        )
    } else {
        None
    };
    // SAFETY: Non-null `engine` checked above; caller guarantees live handle for `'a`.
    let eng = &unsafe { &*args.engine }.0;
    Ok(PreparedAnalyzeInputs {
        eng,
        input,
        raw_body,
        detail_override,
        compact_json: args.compact_json,
        compression,
    })
}

/// Analyzes borrowed raw request bytes using the dual-track contract with optional pure-Rust
/// streaming compression (`SPOLIA_COMPRESS_NONE/GZIP/ZLIB/DEFLATE`, level `-1` default or `0..=9`).
///
/// # Safety
/// `engine` must be valid; non-empty input slices must be readable; non-null output pointers must
/// be writable.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_engine_analyze_compressed_bytes(
    engine: *const SpoliaEngine,
    envelope_ptr: *const u8,
    envelope_len: usize,
    body_ptr: *const u8,
    body_len: usize,
    has_body: bool,
    detail_mode: i32,
    compact_json: bool,
    compression_codec: i32,
    compression_level: i32,
    out_json: *mut SpoliaByteBuf,
    out_summary: *mut SpoliaHotSummary,
    out_error: *mut SpoliaByteBuf,
) -> SpoliaStatus {
    let run = || {
        if out_json.is_null() && out_summary.is_null() {
            return Err((
                SpoliaStatus::NullPtr,
                "at least one of out_json or out_summary must be non-null".into(),
            ));
        }
        // SAFETY: Caller guarantees valid live `engine` and readable input slices.
        let prepared = unsafe {
            prepare_analyze_inputs(RawAnalyzeSliceArgs {
                engine,
                envelope_ptr,
                envelope_len,
                body_ptr,
                body_len,
                has_body,
                detail_mode,
                compact_json,
                compression_codec,
                compression_level,
            })
        }?;

        if out_json.is_null() {
            let hot = prepared
                .eng
                .analyze_hot_summary_bytes(&prepared.input, prepared.raw_body);
            // SAFETY: `out_summary` is non-null (verified above) and writable.
            unsafe { out_summary.write(SpoliaHotSummary::from_hot_summary(&hot)) };
        } else if out_summary.is_null() {
            let json = prepared
                .eng
                .analyze_compressed_json_bytes(
                    &prepared.input,
                    prepared.raw_body,
                    prepared.detail_override,
                    prepared.compact_json,
                    prepared.compression,
                )
                .map_err(map_spolia_error)?;
            // SAFETY: `out_json` is non-null and writable.
            unsafe { out_json.write(SpoliaByteBuf::from_vec(json)) };
        } else {
            let dual = prepared
                .eng
                .analyze_dual_compressed_bytes(
                    &prepared.input,
                    prepared.raw_body,
                    prepared.detail_override,
                    prepared.compact_json,
                    prepared.compression,
                )
                .map_err(map_spolia_error)?;
            // SAFETY: Both `out_json` and `out_summary` are non-null and writable.
            unsafe {
                out_json.write(SpoliaByteBuf::from_vec(dual.json));
                out_summary.write(SpoliaHotSummary::from_hot_summary(&dual.summary));
            }
        }
        Ok(())
    };
    // SAFETY: `out_error` is nullable or valid for writes per contract.
    unsafe { ffi_guard(out_error, run) }
}

/// Analyzes borrowed raw request bytes using the dual-track contract (uncompressed JSON output).
///
/// - Pass `out_json != NULL && out_summary != NULL` for single-pass dual-track output.
/// - Pass `out_json == NULL && out_summary != NULL` for fast hot-path telemetry without JSON
///   serialization or Stage-6 insights allocation.
/// - Pass `out_json != NULL && out_summary == NULL` for Schema v1 JSON byte output only.
///
/// # Safety
/// `engine` must be valid; non-empty input slices must be readable; non-null output pointers must
/// be writable.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_engine_analyze_bytes(
    engine: *const SpoliaEngine,
    envelope_ptr: *const u8,
    envelope_len: usize,
    body_ptr: *const u8,
    body_len: usize,
    has_body: bool,
    detail_mode: i32,
    compact_json: bool,
    out_json: *mut SpoliaByteBuf,
    out_summary: *mut SpoliaHotSummary,
    out_error: *mut SpoliaByteBuf,
) -> SpoliaStatus {
    // SAFETY: Delegates directly with uncompressed defaults (`SPOLIA_COMPRESS_NONE`, `-1`).
    unsafe {
        spolia_engine_analyze_compressed_bytes(
            engine,
            envelope_ptr,
            envelope_len,
            body_ptr,
            body_len,
            has_body,
            detail_mode,
            compact_json,
            0,
            -1,
            out_json,
            out_summary,
            out_error,
        )
    }
}

/// Extracts and Base64-decodes the inline media attachment at 0-based `slot` from raw bytes.
///
/// # Safety
/// `engine` and `out_outcome` must be non-null; non-empty input slices must be readable.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_engine_extract_media_bytes(
    engine: *const SpoliaEngine,
    body_ptr: *const u8,
    body_len: usize,
    has_body: bool,
    slot: i64,
    endpoint_ptr: *const u8,
    endpoint_len: usize,
    out_outcome: *mut SpoliaMediaOutcome,
    out_error: *mut SpoliaByteBuf,
) -> SpoliaStatus {
    let run = || {
        if engine.is_null() || out_outcome.is_null() {
            return Err((
                SpoliaStatus::NullPtr,
                "engine and out_outcome must not be null".into(),
            ));
        }
        let raw_body = if has_body {
            // SAFETY: Caller guarantees `(body_ptr, body_len)` is valid when non-empty.
            Some(
                unsafe { slice_from_ffi(body_ptr, body_len) }
                    .map_err(|status| (status, "invalid body_ptr/body_len".into()))?,
            )
        } else {
            None
        };
        // SAFETY: Caller guarantees `(endpoint_ptr, endpoint_len)` is valid when non-empty.
        let endpoint_bytes = unsafe { slice_from_ffi(endpoint_ptr, endpoint_len) }
            .map_err(|status| (status, "invalid endpoint_ptr/endpoint_len".into()))?;
        let endpoint = if endpoint_bytes.is_empty() {
            None
        } else {
            Some(std::str::from_utf8(endpoint_bytes).map_err(|err| {
                (
                    SpoliaStatus::InvalidUtf8,
                    format!("invalid UTF-8 endpoint: {err}"),
                )
            })?)
        };
        // SAFETY: `engine` is non-null and valid per caller contract.
        let outcome = unsafe { &*engine }
            .0
            .extract_media_binary_bytes(raw_body, slot, endpoint);
        // SAFETY: `out_outcome` is non-null and writable per caller contract.
        unsafe { out_outcome.write(SpoliaMediaOutcome::from_outcome(outcome)) };
        Ok(())
    };
    // SAFETY: `out_error` is nullable or valid for writes per contract.
    unsafe { ffi_guard(out_error, run) }
}
