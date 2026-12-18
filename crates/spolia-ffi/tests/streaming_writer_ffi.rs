//! Rust FFI and C11 (`clang -Werror`) streaming writer integration tests for `spolia-ffi`.
//!
//! Verifies byte-for-byte parity between `spolia_engine_analyze_to_writer` and
//! `spolia_engine_analyze_bytes` in compact and pretty modes, null callback rejection,
//! non-zero callback abort propagation (`SPOLIA_STATUS_IO`), and C11 header cleanliness.

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_void;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use spolia_ffi::{
    SpoliaByteBuf, SpoliaEngine, SpoliaHotSummary, SpoliaStatus, spolia_byte_buf_free,
    spolia_engine_analyze_bytes, spolia_engine_analyze_compressed_bytes,
    spolia_engine_analyze_to_compressed_writer, spolia_engine_analyze_to_writer,
    spolia_engine_free, spolia_engine_new_default,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create(tag: &str) -> TestResult<Self> {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spolia_ffi_stream_{tag}_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct VecSink {
    bytes: Vec<u8>,
    fail_after: Option<usize>,
}

#[expect(unsafe_code)]
unsafe extern "C" fn vec_sink_cb(ptr: *const u8, len: usize, user_data: *mut c_void) -> i32 {
    // SAFETY: Test passes a valid mutable `VecSink` pointer for the synchronous call duration.
    let sink = unsafe { &mut *user_data.cast::<VecSink>() };
    if let Some(limit) = sink.fail_after
        && sink.bytes.len().saturating_add(len) > limit
    {
        return 42;
    }
    if len > 0 && !ptr.is_null() {
        // SAFETY: `spolia-ffi` guarantees `ptr` is readable for `len` bytes during callback.
        sink.bytes
            .extend_from_slice(unsafe { std::slice::from_raw_parts(ptr, len) });
    }
    0
}

fn locate_shared_lib_dir() -> TestResult<PathBuf> {
    let exe = std::env::current_exe()?;
    for ancestor in exe.ancestors().skip(1) {
        if ancestor
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "build" || n == "deps")
            && let Some(parent) = ancestor.parent()
        {
            return Ok(parent.to_path_buf());
        }
    }
    Ok(exe
        .parent()
        .and_then(Path::parent)
        .ok_or("missing profile dir")?
        .to_path_buf())
}

#[test]
#[expect(unsafe_code)]
fn rust_ffi_streaming_writer_matches_buffered_bytes_and_handles_aborts() -> TestResult {
    let mut eng: *mut SpoliaEngine = ptr::null_mut();
    let mut err_buf = SpoliaByteBuf::empty();
    // SAFETY: Valid writable out pointers.
    unsafe {
        assert_eq!(
            spolia_engine_new_default(&raw mut eng, &raw mut err_buf),
            SpoliaStatus::Ok
        );
    }

    let large_span =
        r#"streaming line with \"quotes\", \/slashes\/, and \uD83D\uDE80\n"#.repeat(1400);
    let body = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"tool","tool_call_id":"c1","name":"grep","content":"{large_span}"}},{{"role":"user","content":"done"}}]}}"#
    );
    let env = br#"{"request_id":"ffi-stream","model_name":"gpt-4o","context_window":128000}"#;

    // SAFETY: `eng` and slices are valid for the duration of each synchronous call.
    unsafe {
        // Reject NULL write_fn cleanly.
        assert_eq!(
            spolia_engine_analyze_to_writer(
                eng,
                env.as_ptr(),
                env.len(),
                body.as_ptr(),
                body.len(),
                true,
                0,
                true,
                None,
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut err_buf,
            ),
            SpoliaStatus::NullPtr
        );
        spolia_byte_buf_free(&raw mut err_buf);

        for compact in [true, false] {
            let mut expected_json = SpoliaByteBuf::empty();
            let mut expected_sum = std::mem::zeroed::<SpoliaHotSummary>();
            assert_eq!(
                spolia_engine_analyze_bytes(
                    eng,
                    env.as_ptr(),
                    env.len(),
                    body.as_ptr(),
                    body.len(),
                    true,
                    0,
                    compact,
                    &raw mut expected_json,
                    &raw mut expected_sum,
                    &raw mut err_buf,
                ),
                SpoliaStatus::Ok
            );
            let expected_vec =
                std::slice::from_raw_parts(expected_json.ptr, expected_json.len).to_vec();
            spolia_byte_buf_free(&raw mut expected_json);

            let mut dual_sink = VecSink {
                bytes: Vec::new(),
                fail_after: None,
            };
            let mut stream_sum = std::mem::zeroed::<SpoliaHotSummary>();
            assert_eq!(
                spolia_engine_analyze_to_writer(
                    eng,
                    env.as_ptr(),
                    env.len(),
                    body.as_ptr(),
                    body.len(),
                    true,
                    0,
                    compact,
                    Some(vec_sink_cb),
                    (&raw mut dual_sink).cast::<c_void>(),
                    &raw mut stream_sum,
                    &raw mut err_buf,
                ),
                SpoliaStatus::Ok
            );
            assert_eq!(dual_sink.bytes, expected_vec);
            assert_eq!(stream_sum.prompt_tokens, expected_sum.prompt_tokens);
            assert_eq!(stream_sum.category_tokens, expected_sum.category_tokens);

            let mut json_only_sink = VecSink {
                bytes: Vec::new(),
                fail_after: None,
            };
            assert_eq!(
                spolia_engine_analyze_to_writer(
                    eng,
                    env.as_ptr(),
                    env.len(),
                    body.as_ptr(),
                    body.len(),
                    true,
                    0,
                    compact,
                    Some(vec_sink_cb),
                    (&raw mut json_only_sink).cast::<c_void>(),
                    ptr::null_mut(),
                    &raw mut err_buf,
                ),
                SpoliaStatus::Ok
            );
            assert_eq!(json_only_sink.bytes, expected_vec);
        }

        // Non-zero callback return aborts with SPOLIA_STATUS_IO.
        let mut abort_sink = VecSink {
            bytes: Vec::new(),
            fail_after: Some(16),
        };
        assert_eq!(
            spolia_engine_analyze_to_writer(
                eng,
                env.as_ptr(),
                env.len(),
                body.as_ptr(),
                body.len(),
                true,
                0,
                true,
                Some(vec_sink_cb),
                (&raw mut abort_sink).cast::<c_void>(),
                ptr::null_mut(),
                &raw mut err_buf,
            ),
            SpoliaStatus::Io
        );
        let msg = std::str::from_utf8(std::slice::from_raw_parts(err_buf.ptr, err_buf.len))?;
        assert!(msg.contains("42"), "expected abort code in error: {msg}");
        spolia_byte_buf_free(&raw mut err_buf);

        // Compressed streaming and buffered parity across gzip, zlib, deflate, and error bounds.
        let mut expected_json = SpoliaByteBuf::empty();
        assert_eq!(
            spolia_engine_analyze_bytes(
                eng,
                env.as_ptr(),
                env.len(),
                body.as_ptr(),
                body.len(),
                true,
                0,
                true,
                &raw mut expected_json,
                ptr::null_mut(),
                &raw mut err_buf,
            ),
            SpoliaStatus::Ok
        );
        let expected_vec =
            std::slice::from_raw_parts(expected_json.ptr, expected_json.len).to_vec();
        spolia_byte_buf_free(&raw mut expected_json);

        for (codec, level) in [(0, -1), (1, -1), (1, 0), (1, 9), (2, 1), (3, 6)] {
            let mut comp_sink = VecSink {
                bytes: Vec::new(),
                fail_after: None,
            };
            let mut comp_sum = std::mem::zeroed::<SpoliaHotSummary>();
            assert_eq!(
                spolia_engine_analyze_to_compressed_writer(
                    eng,
                    env.as_ptr(),
                    env.len(),
                    body.as_ptr(),
                    body.len(),
                    true,
                    0,
                    true,
                    codec,
                    level,
                    Some(vec_sink_cb),
                    (&raw mut comp_sink).cast::<c_void>(),
                    &raw mut comp_sum,
                    &raw mut err_buf,
                ),
                SpoliaStatus::Ok
            );
            let mut comp_buf = SpoliaByteBuf::empty();
            let mut buf_sum = std::mem::zeroed::<SpoliaHotSummary>();
            assert_eq!(
                spolia_engine_analyze_compressed_bytes(
                    eng,
                    env.as_ptr(),
                    env.len(),
                    body.as_ptr(),
                    body.len(),
                    true,
                    0,
                    true,
                    codec,
                    level,
                    &raw mut comp_buf,
                    &raw mut buf_sum,
                    &raw mut err_buf,
                ),
                SpoliaStatus::Ok
            );
            let buf_vec = std::slice::from_raw_parts(comp_buf.ptr, comp_buf.len).to_vec();
            spolia_byte_buf_free(&raw mut comp_buf);
            assert_eq!(comp_sum.prompt_tokens, buf_sum.prompt_tokens);

            for raw in [&comp_sink.bytes, &buf_vec] {
                let mut decoded = Vec::new();
                match codec {
                    0 => decoded.extend_from_slice(raw),
                    1 => {
                        assert!(raw.starts_with(&[0x1f, 0x8b]));
                        GzDecoder::new(raw.as_slice()).read_to_end(&mut decoded)?;
                    }
                    2 => {
                        ZlibDecoder::new(raw.as_slice()).read_to_end(&mut decoded)?;
                    }
                    3 => {
                        DeflateDecoder::new(raw.as_slice()).read_to_end(&mut decoded)?;
                    }
                    _ => unreachable!(),
                }
                assert_eq!(decoded, expected_vec);
            }
        }

        // Invalid codec and out-of-range level fail with SPOLIA_STATUS_INVALID_CONFIG.
        for (bad_codec, bad_level) in [(99, -1), (1, -2), (1, 10)] {
            let mut sink = VecSink {
                bytes: Vec::new(),
                fail_after: None,
            };
            assert_eq!(
                spolia_engine_analyze_to_compressed_writer(
                    eng,
                    env.as_ptr(),
                    env.len(),
                    body.as_ptr(),
                    body.len(),
                    true,
                    0,
                    true,
                    bad_codec,
                    bad_level,
                    Some(vec_sink_cb),
                    (&raw mut sink).cast::<c_void>(),
                    ptr::null_mut(),
                    &raw mut err_buf,
                ),
                SpoliaStatus::InvalidConfig
            );
            spolia_byte_buf_free(&raw mut err_buf);
        }

        spolia_engine_free(eng);
    }
    Ok(())
}

#[test]
fn c11_streaming_writer_compiles_with_werror_and_matches_buffered() -> TestResult {
    if Command::new("clang").arg("--version").output().is_err() {
        return Ok(());
    }
    let lib_dir = locate_shared_lib_dir()?;
    let include_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include");
    let scratch = ScratchDir::create("c11")?;
    let c_src = scratch.path().join("stream_smoke.c");
    let bin_path = scratch.path().join(if cfg!(windows) {
        "stream_smoke.exe"
    } else {
        "stream_smoke"
    });

    let source = r#"
#include "spolia.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
    int fail_now;
} BufAcc;

static int32_t acc_write(const uint8_t *ptr, size_t len, void *ud) {
    BufAcc *acc = (BufAcc *)ud;
    if (acc->fail_now) return 7;
    if (acc->len + len > acc->cap) {
        size_t next = acc->cap ? acc->cap * 2 : 1024;
        while (next < acc->len + len) next *= 2;
        uint8_t *p = (uint8_t *)realloc(acc->data, next);
        if (!p) return 9;
        acc->data = p;
        acc->cap = next;
    }
    memcpy(acc->data + acc->len, ptr, len);
    acc->len += len;
    return 0;
}

int main(void) {
    SpoliaEngine *eng = NULL;
    SpoliaByteBuf err = {0};
    if (spolia_engine_new_default(&eng, &err) != SPOLIA_STATUS_OK) return 1;
    const char *env = "{\"request_id\":\"c-stream\",\"model_name\":\"gpt-4o\"}";
    const char *body = "{\"messages\":[{\"role\":\"user\",\"content\":\"stream parity check\"}]}";

    SpoliaByteBuf expected = {0};
    SpoliaHotSummary sum_a = {0};
    if (spolia_engine_analyze_bytes(
            eng, (const uint8_t *)env, strlen(env), (const uint8_t *)body, strlen(body),
            true, SPOLIA_DETAIL_FULL, false, &expected, &sum_a, &err) != SPOLIA_STATUS_OK) {
        return 2;
    }

    BufAcc acc = {0};
    SpoliaHotSummary sum_b = {0};
    if (spolia_engine_analyze_to_writer(
            eng, (const uint8_t *)env, strlen(env), (const uint8_t *)body, strlen(body),
            true, SPOLIA_DETAIL_FULL, false, acc_write, &acc, &sum_b, &err) != SPOLIA_STATUS_OK) {
        return 3;
    }
    if (acc.len != expected.len || memcmp(acc.data, expected.ptr, acc.len) != 0) return 4;
    if (sum_a.prompt_tokens != sum_b.prompt_tokens) return 5;

    BufAcc gz_acc = {0};
    SpoliaHotSummary sum_gz = {0};
    if (spolia_engine_analyze_to_compressed_writer(
            eng, (const uint8_t *)env, strlen(env), (const uint8_t *)body, strlen(body),
            true, SPOLIA_DETAIL_FULL, true, SPOLIA_COMPRESS_GZIP, SPOLIA_COMPRESS_LEVEL_DEFAULT,
            acc_write, &gz_acc, &sum_gz, &err) != SPOLIA_STATUS_OK) {
        return 7;
    }
    if (gz_acc.len < 2 || gz_acc.data[0] != 0x1f || gz_acc.data[1] != 0x8b) return 8;
    if (sum_gz.prompt_tokens != sum_a.prompt_tokens) return 9;
    free(gz_acc.data);

    acc.fail_now = 1;
    if (spolia_engine_analyze_to_writer(
            eng, (const uint8_t *)env, strlen(env), (const uint8_t *)body, strlen(body),
            true, SPOLIA_DETAIL_FULL, true, acc_write, &acc, NULL, &err) != SPOLIA_STATUS_IO) {
        return 6;
    }
    spolia_byte_buf_free(&err);
    spolia_byte_buf_free(&expected);
    free(acc.data);
    spolia_engine_free(eng);
    return 0;
}
"#;
    fs::write(&c_src, source)?;
    let mut cc = Command::new("clang");
    cc.args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic"])
        .arg(format!("-I{}", include_dir.display()))
        .arg(&c_src);
    if cfg!(windows) {
        cc.arg(lib_dir.join("spolia_ffi.dll.lib"));
    } else {
        cc.arg(format!("-L{}", lib_dir.display()))
            .arg("-lspolia_ffi")
            .arg(format!("-Wl,-rpath,{}", lib_dir.display()));
    }
    let compile = cc.arg("-o").arg(&bin_path).output()?;
    assert!(
        compile.status.success(),
        "clang compile failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let mut run_cmd = Command::new(&bin_path);
    if cfg!(windows) {
        let mut p = lib_dir.as_os_str().to_os_string();
        p.push(";");
        p.push(std::env::var_os("PATH").unwrap_or_default());
        run_cmd.env("PATH", p);
    }
    let run = run_cmd.output()?;
    assert!(
        run.status.success(),
        "c11 stream smoke failed ({:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    Ok(())
}
