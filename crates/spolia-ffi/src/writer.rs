//! Streaming C-callback [`std::io::Write`] adapter and compression codec parsing for `spolia-ffi`.
//!
//! Bridges `spolia::Engine::analyze_to_compressed_writer` and `analyze_dual_to_compressed_writer`
//! directly into a caller `SpoliaWriteFn` callback without materializing intermediate full-report
//! byte buffers, and exposes `spolia_engine_analyze_to_writer` /
//! `spolia_engine_analyze_to_compressed_writer`.

use std::ffi::c_void;
use std::io::{self, Write};

use spolia::{
    AnalysisDetail, AnalysisInput, CompressionOptions, DEFAULT_COMPRESSION_LEVEL, Engine,
    StreamCompression,
};

use crate::types::{SpoliaByteBuf, SpoliaHotSummary, SpoliaStatus, ffi_guard, map_spolia_error};
use crate::{SpoliaEngine, prepare_analyze_inputs};

/// C-ABI chunk writer callback returning `0` on full consumption or any non-zero code to abort.
pub type SpoliaWriteFn = Option<
    unsafe extern "C" fn(chunk_ptr: *const u8, chunk_len: usize, user_data: *mut c_void) -> i32,
>;

type RawWriteFn =
    unsafe extern "C" fn(chunk_ptr: *const u8, chunk_len: usize, user_data: *mut c_void) -> i32;

struct CWriterAdapter {
    func: RawWriteFn,
    user_data: *mut c_void,
    abort_code: Option<i32>,
}

impl Write for CWriterAdapter {
    #[expect(unsafe_code)]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        // SAFETY: Caller guarantees `self.func` is a valid C callback that reads `buf.len()` bytes
        // from `buf.as_ptr()` synchronously without retaining the pointer and accepts `self.user_data`.
        let rc = unsafe { (self.func)(buf.as_ptr(), buf.len(), self.user_data) };
        if rc == 0 {
            Ok(buf.len())
        } else {
            self.abort_code = Some(rc);
            Err(io::Error::other(format!(
                "SpoliaWriteFn aborted streaming with code {rc}"
            )))
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Raw C-ABI slice and option bundle passed to [`prepare_analyze_inputs`].
pub(crate) struct RawAnalyzeSliceArgs {
    pub(crate) engine: *const SpoliaEngine,
    pub(crate) envelope_ptr: *const u8,
    pub(crate) envelope_len: usize,
    pub(crate) body_ptr: *const u8,
    pub(crate) body_len: usize,
    pub(crate) has_body: bool,
    pub(crate) detail_mode: i32,
    pub(crate) compact_json: bool,
    pub(crate) compression_codec: i32,
    pub(crate) compression_level: i32,
}

/// Validated, borrowed inputs shared by buffered and streaming C-FFI analysis entrypoints.
pub(crate) struct PreparedAnalyzeInputs<'a> {
    pub(crate) eng: &'a Engine,
    pub(crate) input: AnalysisInput,
    pub(crate) raw_body: Option<&'a [u8]>,
    pub(crate) detail_override: Option<AnalysisDetail>,
    pub(crate) compact_json: bool,
    pub(crate) compression: CompressionOptions,
}

/// Parses C-ABI `SPOLIA_COMPRESS_*` codec and level (`-1` default, or `0..=9`).
pub(crate) fn parse_compression_options(
    codec_raw: i32,
    level_raw: i32,
) -> Result<CompressionOptions, (SpoliaStatus, String)> {
    let codec = match codec_raw {
        0 => StreamCompression::None,
        1 => StreamCompression::Gzip,
        2 => StreamCompression::Zlib,
        3 => StreamCompression::Deflate,
        other => {
            return Err((
                SpoliaStatus::InvalidConfig,
                format!(
                    "invalid compression_codec {other}; expected 0 (none), 1 (gzip), 2 (zlib), or 3 (deflate)"
                ),
            ));
        }
    };
    let level = if level_raw == -1 {
        DEFAULT_COMPRESSION_LEVEL
    } else {
        u32::try_from(level_raw).map_err(|_| {
            (
                SpoliaStatus::InvalidConfig,
                format!("invalid compression_level {level_raw}; expected -1 (default) or 0..=9"),
            )
        })?
    };
    CompressionOptions::with_level(codec, level).map_err(map_spolia_error)
}

#[expect(unsafe_code)]
unsafe fn stream_engine_to_c_writer(
    prepared: &PreparedAnalyzeInputs<'_>,
    write_fn: SpoliaWriteFn,
    user_data: *mut c_void,
    out_summary: *mut SpoliaHotSummary,
) -> Result<(), (SpoliaStatus, String)> {
    let Some(func) = write_fn else {
        return Err((SpoliaStatus::NullPtr, "write_fn must not be null".into()));
    };
    let mut adapter = CWriterAdapter {
        func,
        user_data,
        abort_code: None,
    };
    if out_summary.is_null() {
        prepared
            .eng
            .analyze_to_compressed_writer(
                &mut adapter,
                &prepared.input,
                prepared.raw_body,
                prepared.detail_override,
                prepared.compact_json,
                prepared.compression,
            )
            .map_err(|err| (SpoliaStatus::Io, format!("streaming writer failed: {err}")))?;
    } else {
        let hot = prepared
            .eng
            .analyze_dual_to_compressed_writer(
                &mut adapter,
                &prepared.input,
                prepared.raw_body,
                prepared.detail_override,
                prepared.compact_json,
                prepared.compression,
            )
            .map_err(|err| (SpoliaStatus::Io, format!("streaming writer failed: {err}")))?;
        // SAFETY: `out_summary` was checked non-null above and caller guarantees writability.
        unsafe { out_summary.write(SpoliaHotSummary::from_hot_summary(&hot)) };
    }
    Ok(())
}

/// Analyzes borrowed raw request bytes and streams optionally compressed Schema v1 JSON directly
/// to `write_fn` (`SPOLIA_COMPRESS_NONE/GZIP/ZLIB/DEFLATE`, level `-1` default or `0..=9`).
///
/// Pass a non-null `out_summary` for single-pass dual-track streaming, or `NULL` for stream only.
///
/// # Safety
/// `engine` must be valid, `write_fn` must be non-null and synchronously callable with `user_data`,
/// non-empty input slices must be readable, and non-null output pointers must be writable.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_engine_analyze_to_compressed_writer(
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
    write_fn: SpoliaWriteFn,
    user_data: *mut c_void,
    out_summary: *mut SpoliaHotSummary,
    out_error: *mut SpoliaByteBuf,
) -> SpoliaStatus {
    let run = || {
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
        // SAFETY: Caller guarantees valid `write_fn`, `user_data`, and optional writable `out_summary`.
        unsafe { stream_engine_to_c_writer(&prepared, write_fn, user_data, out_summary) }
    };
    // SAFETY: `out_error` is nullable or valid for writes per contract.
    unsafe { ffi_guard(out_error, run) }
}

/// Analyzes borrowed raw request bytes and streams uncompressed Schema v1 UTF-8 JSON directly to
/// `write_fn` without allocating an intermediate full-report byte buffer.
///
/// # Safety
/// `engine` must be valid, `write_fn` must be non-null and synchronously callable with `user_data`,
/// non-empty input slices must be readable, and non-null output pointers must be writable.
#[unsafe(no_mangle)]
#[expect(unsafe_code)]
pub unsafe extern "C" fn spolia_engine_analyze_to_writer(
    engine: *const SpoliaEngine,
    envelope_ptr: *const u8,
    envelope_len: usize,
    body_ptr: *const u8,
    body_len: usize,
    has_body: bool,
    detail_mode: i32,
    compact_json: bool,
    write_fn: SpoliaWriteFn,
    user_data: *mut c_void,
    out_summary: *mut SpoliaHotSummary,
    out_error: *mut SpoliaByteBuf,
) -> SpoliaStatus {
    // SAFETY: Delegates directly with uncompressed defaults (`SPOLIA_COMPRESS_NONE`, `-1`).
    unsafe {
        spolia_engine_analyze_to_compressed_writer(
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
            write_fn,
            user_data,
            out_summary,
            out_error,
        )
    }
}
