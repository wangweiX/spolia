//! End-to-end Rust FFI, C11 (`clang -Werror`), and Go (`cgo`) integration tests for `spolia-ffi`.
//!
//! Verifies ABI safety invariants, shared `SpoliaTokenCache` reuse across multiple engines and
//! concurrent Go goroutines, dual-track JSON + POD summary parity, and raw inline media decoding.

use std::ffi::CStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use spolia_ffi::{
    SpoliaByteBuf, SpoliaEngine, SpoliaHotSummary, SpoliaMediaOutcome, SpoliaStatus,
    SpoliaTokenCacheStats, spolia_abi_version, spolia_byte_buf_free, spolia_engine_analyze_bytes,
    spolia_engine_extract_media_bytes, spolia_engine_free, spolia_engine_new_default,
    spolia_engine_new_with_config, spolia_executor_active_workers, spolia_executor_free,
    spolia_executor_max_workers, spolia_executor_new, spolia_media_outcome_free,
    spolia_schema_version, spolia_token_cache_clear, spolia_token_cache_clone,
    spolia_token_cache_free, spolia_token_cache_new, spolia_token_cache_stats,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create(tag: &str) -> TestResult<Self> {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("spolia_ffi_{tag}_{}_{seq}", std::process::id()));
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

fn prepend_windows_path(cmd: &mut Command, dir: &Path) {
    if cfg!(windows) {
        let mut p = dir.as_os_str().to_os_string();
        p.push(";");
        p.push(std::env::var_os("PATH").unwrap_or_default());
        cmd.env("PATH", p);
    }
}

fn c_str_from_array(buf: &[u8]) -> TestResult<&str> {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Ok(CStr::from_bytes_with_nul(&buf[..=nul_pos.min(buf.len() - 1)])?.to_str()?)
}

fn large_chat_payload() -> String {
    let block =
        "Reusable multi-turn gateway system specification paragraph for Stage-0 token caching. "
            .repeat(900);
    format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"system","content":"{block}"}},{{"role":"user","content":"Summarize context budget."}}]}}"#
    )
}

fn inline_png_payload() -> String {
    // 1x1 valid PNG header + IHDR bytes encoded in standard Base64.
    let b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe";
    format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"text","text":"inspect"}},{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{b64}"}}}}]}}]}}"#
    )
}

fn profile_dir_from_exe() -> TestResult<PathBuf> {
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
    let fallback = exe
        .parent()
        .and_then(Path::parent)
        .ok_or("missing target profile directory")?;
    Ok(fallback.to_path_buf())
}

fn locate_shared_lib_dir() -> TestResult<PathBuf> {
    let profile_dir = profile_dir_from_exe()?;
    let (prefix, ext) = if cfg!(target_os = "macos") {
        ("lib", "dylib")
    } else if cfg!(target_os = "windows") {
        ("", "dll")
    } else {
        ("lib", "so")
    };
    let canonical = format!("{prefix}spolia_ffi.{ext}");
    if profile_dir.join(&canonical).is_file() {
        return Ok(profile_dir);
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(&manifest_dir);
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args(["build", "--offline", "--lib", "-p", "spolia-ffi"])
        .current_dir(workspace_root);
    if profile_dir.file_name().and_then(|n| n.to_str()) == Some("release") {
        cmd.arg("--release");
    }
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(format!(
            "cargo build --lib -p spolia-ffi failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    if profile_dir.join(&canonical).is_file() {
        return Ok(profile_dir);
    }
    Err(format!("could not locate {canonical} in {}", profile_dir.display()).into())
}

#[expect(unsafe_code)]
unsafe fn analyze_hot(
    eng: *const SpoliaEngine,
    env: &[u8],
    body: Option<&[u8]>,
    detail: i32,
    out_json: *mut SpoliaByteBuf,
    err: *mut SpoliaByteBuf,
) -> (SpoliaStatus, SpoliaHotSummary) {
    let (e_ptr, e_len) = if env.is_empty() {
        (ptr::null(), 0)
    } else {
        (env.as_ptr(), env.len())
    };
    let (b_ptr, b_len) = match body {
        Some(b) if !b.is_empty() => (b.as_ptr(), b.len()),
        _ => (ptr::null(), 0),
    };
    let mut sum = unsafe { std::mem::zeroed::<SpoliaHotSummary>() };
    let st = unsafe {
        spolia_engine_analyze_bytes(
            eng,
            e_ptr,
            e_len,
            b_ptr,
            b_len,
            true,
            detail,
            true,
            out_json,
            &raw mut sum,
            err,
        )
    };
    (st, sum)
}

#[test]
#[expect(unsafe_code)]
fn rust_ffi_handles_nulls_empty_slices_shared_cache_and_media() -> TestResult {
    assert_eq!(spolia_abi_version(), 1);
    assert_eq!(spolia_schema_version(), 1);

    let mut err_buf = SpoliaByteBuf::empty();
    let mut engine_ptr: *mut SpoliaEngine = ptr::null_mut();

    // SAFETY: Testing explicit null out_engine rejection and error buffer ownership.
    unsafe {
        assert_eq!(
            spolia_engine_new_default(ptr::null_mut(), &raw mut err_buf),
            SpoliaStatus::NullPtr
        );
        assert!(!err_buf.ptr.is_null() && err_buf.len > 0);
        spolia_byte_buf_free(&raw mut err_buf);
        spolia_byte_buf_free(&raw mut err_buf); // Idempotent double-free
        assert!(err_buf.ptr.is_null() && err_buf.len == 0);

        let bad_cfg = br#"{"unknown_knob": 42}"#;
        assert_eq!(
            spolia_engine_new_with_config(
                bad_cfg.as_ptr(),
                bad_cfg.len(),
                ptr::null(),
                ptr::null(),
                &raw mut engine_ptr,
                &raw mut err_buf,
            ),
            SpoliaStatus::InvalidConfig
        );
        assert!(!err_buf.ptr.is_null() && err_buf.len > 0);
        spolia_byte_buf_free(&raw mut err_buf);
    }

    let cache = spolia_token_cache_new(256);
    assert!(!cache.is_null());
    // SAFETY: `cache` is valid and non-null.
    let cache_clone = unsafe { spolia_token_cache_clone(cache) };
    assert!(!cache_clone.is_null());
    let exec = spolia_executor_new(4);
    assert!(!exec.is_null());

    // SAFETY: Handles are valid; checking executor inspection and multi-engine shared cache reuse.
    unsafe {
        assert_eq!(spolia_executor_max_workers(exec), 4);
        assert_eq!(spolia_executor_active_workers(exec), 0);

        let cfg_en = br#"{"locale":"en","bpe_max_threads":2}"#;
        let cfg_zh = br#"{"locale":"zh-CN","detail":"summary_only","bpe_max_threads":2}"#;
        let (mut eng_en, mut eng_zh) = (ptr::null_mut(), ptr::null_mut());
        assert_eq!(
            spolia_engine_new_with_config(
                cfg_en.as_ptr(),
                cfg_en.len(),
                cache,
                exec,
                &raw mut eng_en,
                &raw mut err_buf
            ),
            SpoliaStatus::Ok
        );
        assert_eq!(
            spolia_engine_new_with_config(
                cfg_zh.as_ptr(),
                cfg_zh.len(),
                cache_clone,
                exec,
                &raw mut eng_zh,
                &raw mut err_buf
            ),
            SpoliaStatus::Ok
        );

        // Empty (NULL, 0) slice must degrade cleanly to PayloadMissing without UB.
        let (st_empty, empty_summary) =
            analyze_hot(eng_en, &[], None, -1, ptr::null_mut(), &raw mut err_buf);
        assert_eq!(
            (st_empty, empty_summary.counting_mode),
            (SpoliaStatus::Ok, 2)
        );

        // Invalid UTF-8 bytes must degrade cleanly to Truncated.
        let (st_bad, bad_summary) = analyze_hot(
            eng_en,
            &[],
            Some(&[0xFFu8, 0xFE]),
            -1,
            ptr::null_mut(),
            &raw mut err_buf,
        );
        assert_eq!((st_bad, bad_summary.counting_mode), (SpoliaStatus::Ok, 3));

        // Dual-track warm + cross-engine Stage-0 cache hit verification.
        let env_json = br#"{"request_id":"ffi-1","model_name":"gpt-4o","context_window":128000}"#;
        let payload = large_chat_payload();
        let mut json_buf = SpoliaByteBuf::empty();
        let (st_dual, dual_summary) = analyze_hot(
            eng_en,
            env_json,
            Some(payload.as_bytes()),
            -1,
            &raw mut json_buf,
            &raw mut err_buf,
        );
        assert_eq!(st_dual, SpoliaStatus::Ok);
        let parsed: Value =
            serde_json::from_slice(std::slice::from_raw_parts(json_buf.ptr, json_buf.len))?;
        spolia_byte_buf_free(&raw mut json_buf);

        assert_eq!(dual_summary.schema_version, 1);
        assert_eq!(dual_summary.supported, 1);
        assert_eq!(
            parsed["summary"]["prompt_tokens"].as_u64(),
            Some(dual_summary.prompt_tokens)
        );
        assert_eq!(
            c_str_from_array(&dual_summary.protocol)?,
            "openai_chat_completions"
        );
        assert_eq!(c_str_from_array(&dual_summary.tokenizer)?, "o200k_base");

        let mut stats_after_warm = SpoliaTokenCacheStats::default();
        assert_eq!(
            spolia_token_cache_stats(cache, &raw mut stats_after_warm),
            SpoliaStatus::Ok
        );
        assert!(stats_after_warm.entries >= 1);

        // Hot-summary-only pass on second engine sharing the same TokenCache.
        let (st_hot, hot_summary) = analyze_hot(
            eng_zh,
            env_json,
            Some(payload.as_bytes()),
            1,
            ptr::null_mut(),
            &raw mut err_buf,
        );
        assert_eq!(st_hot, SpoliaStatus::Ok);
        assert_eq!(hot_summary.prompt_tokens, dual_summary.prompt_tokens);
        assert_eq!(hot_summary.category_tokens, dual_summary.category_tokens);

        let mut stats_after_hit = SpoliaTokenCacheStats::default();
        assert_eq!(
            spolia_token_cache_stats(cache, &raw mut stats_after_hit),
            SpoliaStatus::Ok
        );
        assert_eq!(stats_after_hit.misses, stats_after_warm.misses);
        assert!(stats_after_hit.hits > stats_after_warm.hits);
        assert_eq!(spolia_token_cache_clear(cache), SpoliaStatus::Ok);

        // Inline media binary extraction test.
        let media_body = inline_png_payload();
        let mut media_out = std::mem::zeroed::<SpoliaMediaOutcome>();
        assert_eq!(
            spolia_engine_extract_media_bytes(
                eng_en,
                media_body.as_ptr(),
                media_body.len(),
                true,
                0,
                ptr::null(),
                0,
                &raw mut media_out,
                &raw mut err_buf,
            ),
            SpoliaStatus::Ok
        );
        assert_eq!(media_out.status, 0);
        assert_eq!(media_out.has_media, 1);
        assert_eq!(media_out.media_type, 0);
        assert_eq!(c_str_from_array(&media_out.mime_type)?, "image/png");
        let png_bytes = std::slice::from_raw_parts(media_out.data.ptr, media_out.data.len);
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        spolia_media_outcome_free(&raw mut media_out);

        spolia_engine_free(eng_en);
        spolia_engine_free(eng_zh);
        spolia_executor_free(exec);
        spolia_token_cache_free(cache_clone);
        spolia_token_cache_free(cache);
    }
    Ok(())
}

#[test]
fn c11_header_compiles_with_werror_and_runs_dual_track() -> TestResult {
    let lib_dir = locate_shared_lib_dir()?;
    let static_name = if cfg!(target_os = "windows") {
        "spolia_ffi.lib"
    } else {
        "libspolia_ffi.a"
    };
    let profile_dir = lib_dir.parent().unwrap_or(&lib_dir);
    assert!(
        lib_dir.join(static_name).is_file() || profile_dir.join(static_name).is_file(),
        "expected staticlib {static_name} to be emitted alongside cdylib"
    );
    if Command::new("clang").arg("--version").output().is_err() {
        return Ok(());
    }
    let include_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include");
    let scratch = ScratchDir::create("c11")?;
    let c_src = scratch.path().join("smoke.c");
    let bin_path = scratch.path().join(if cfg!(windows) {
        "smoke_bin.exe"
    } else {
        "smoke_bin"
    });

    let source = r#"
#include "spolia.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    if (spolia_abi_version() != 1 || spolia_schema_version() != 1) return 1;
    SpoliaTokenCache *cache = spolia_token_cache_new(128);
    SpoliaExecutor *exec = spolia_executor_new(2);
    SpoliaEngine *eng = NULL;
    SpoliaByteBuf err = {0};
    const char *cfg = "{\"locale\":\"en\",\"bpe_max_threads\":2}";
    if (spolia_engine_new_with_config(
            (const uint8_t *)cfg, strlen(cfg), cache, exec, &eng, &err) != SPOLIA_STATUS_OK) {
        spolia_byte_buf_free(&err);
        return 2;
    }
    const char *env = "{\"request_id\":\"c11-1\",\"model_name\":\"gpt-4o\",\"context_window\":64000}";
    const char *body = "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a concise Rust gateway analyzer with stable prefix caching.\"},{\"role\":\"user\",\"content\":\"hello from c11\"}]}";
    SpoliaByteBuf json = {0};
    SpoliaHotSummary dual = {0};
    if (spolia_engine_analyze_bytes(
            eng, (const uint8_t *)env, strlen(env), (const uint8_t *)body, strlen(body),
            true, SPOLIA_DETAIL_ENGINE_DEFAULT, true, &json, &dual, &err) != SPOLIA_STATUS_OK) {
        spolia_byte_buf_free(&err);
        return 3;
    }
    if (dual.supported != 1 || dual.prompt_tokens == 0 || json.len == 0) return 4;
    if (strcmp(dual.protocol, "openai_chat_completions") != 0) return 5;
    SpoliaHotSummary hot = {0};
    if (spolia_engine_analyze_bytes(
            eng, (const uint8_t *)env, strlen(env), (const uint8_t *)body, strlen(body),
            true, SPOLIA_DETAIL_SUMMARY_ONLY, true, NULL, &hot, &err) != SPOLIA_STATUS_OK) {
        spolia_byte_buf_free(&err);
        return 6;
    }
    if (hot.prompt_tokens != dual.prompt_tokens) return 7;
    SpoliaTokenCacheStats stats = {0};
    if (spolia_token_cache_stats(cache, &stats) != SPOLIA_STATUS_OK) return 8;
    if (stats.hits < 1) return 9;
    spolia_byte_buf_free(&json);
    spolia_engine_free(eng);
    spolia_executor_free(exec);
    spolia_token_cache_free(cache);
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
        "clang C11 compile failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let mut run_cmd = Command::new(&bin_path);
    prepend_windows_path(&mut run_cmd, &lib_dir);
    let run = run_cmd.output()?;
    assert!(
        run.status.success(),
        "C11 smoke failed ({:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    Ok(())
}

#[test]
fn go_cgo_concurrent_goroutines_share_token_cache() -> TestResult {
    if Command::new("go").arg("version").output().is_err()
        || (cfg!(windows) && Command::new("gcc").arg("--version").output().is_err())
    {
        return Ok(());
    }
    let lib_dir = locate_shared_lib_dir()?;
    let include_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include");
    let scratch = ScratchDir::create("gocgo")?;
    let (gocache, gopath) = (
        scratch.path().join("gocache"),
        scratch.path().join("gopath"),
    );
    fs::create_dir_all(&gocache)?;
    fs::create_dir_all(&gopath)?;
    fs::write(
        scratch.path().join("go.mod"),
        "module spoliaffismoke\n\ngo 1.22\n",
    )?;
    let inc_s = include_dir.to_string_lossy().replace('\\', "/");
    let lib_s = lib_dir.to_string_lossy().replace('\\', "/");
    let ldflags = if cfg!(windows) {
        format!("-L{lib_s} -lspolia_ffi.dll")
    } else {
        format!("-L{lib_s} -lspolia_ffi -Wl,-rpath,{lib_s}")
    };
    let go_main_src = format!(
        r#"package main
/*
#cgo CFLAGS: -I{inc_s}
#cgo LDFLAGS: {ldflags}
#include "spolia.h"
*/
import "C"
import ("encoding/json"; "fmt"; "os"; "strings"; "sync"; "unsafe")
func main() {{
	cache := C.spolia_token_cache_new(256); defer C.spolia_token_cache_free(cache)
	exec := C.spolia_executor_new(4); defer C.spolia_executor_free(exec)
	cfg := []byte(`{{"locale":"en","bpe_max_threads":2}}`)
	var eng *C.SpoliaEngine; var errBuf C.SpoliaByteBuf
	if st := C.spolia_engine_new_with_config((*C.uint8_t)(unsafe.SliceData(cfg)), C.size_t(len(cfg)), cache, exec, &eng, &errBuf); st != C.SPOLIA_STATUS_OK {{
		C.spolia_byte_buf_free(&errBuf); fmt.Fprintf(os.Stderr, "init=%d\n", st); os.Exit(1)
	}}
	defer C.spolia_engine_free(eng)
	block := strings.Repeat("Shared Go gateway prompt prefix cached across goroutines. ", 1200)
	body := []byte(`{{"model":"gpt-4o","messages":[{{"role":"system","content":"` + block + `"}},{{"role":"user","content":"ping"}}]}}`)
	env := []byte(`{{"request_id":"go-1","model_name":"gpt-4o","context_window":128000}}`)
	var baseJson C.SpoliaByteBuf; var baseSummary C.SpoliaHotSummary
	if st := C.spolia_engine_analyze_bytes(eng, (*C.uint8_t)(unsafe.SliceData(env)), C.size_t(len(env)), (*C.uint8_t)(unsafe.SliceData(body)), C.size_t(len(body)), true, C.SPOLIA_DETAIL_ENGINE_DEFAULT, true, &baseJson, &baseSummary, &errBuf); st != C.SPOLIA_STATUS_OK {{
		fmt.Fprintf(os.Stderr, "warm=%d\n", st); os.Exit(2)
	}}
	jsonSlice := C.GoBytes(unsafe.Pointer(baseJson.ptr), C.int(baseJson.len)); C.spolia_byte_buf_free(&baseJson)
	var parsed struct {{ Summary struct {{ PromptTokens uint64 `json:"prompt_tokens"` }} `json:"summary"` }}
	if err := json.Unmarshal(jsonSlice, &parsed); err != nil || parsed.Summary.PromptTokens != uint64(baseSummary.prompt_tokens) || baseSummary.prompt_tokens == 0 {{
		fmt.Fprintf(os.Stderr, "mismatch json=%d pod=%d err=%v\n", parsed.Summary.PromptTokens, baseSummary.prompt_tokens, err); os.Exit(3)
	}}
	var wg sync.WaitGroup; errCh := make(chan string, 8)
	for i := 0; i < 8; i++ {{
		wg.Add(1)
		go func() {{
			defer wg.Done(); var hot C.SpoliaHotSummary; var localErr C.SpoliaByteBuf
			st := C.spolia_engine_analyze_bytes(eng, (*C.uint8_t)(unsafe.SliceData(env)), C.size_t(len(env)), (*C.uint8_t)(unsafe.SliceData(body)), C.size_t(len(body)), true, C.SPOLIA_DETAIL_SUMMARY_ONLY, true, nil, &hot, &localErr)
			if st != C.SPOLIA_STATUS_OK || uint64(hot.prompt_tokens) != uint64(baseSummary.prompt_tokens) {{
				C.spolia_byte_buf_free(&localErr); errCh <- "concurrent analyze mismatch"
			}}
		}}()
	}}
	wg.Wait(); close(errCh)
	for msg := range errCh {{ fmt.Fprintln(os.Stderr, msg); os.Exit(4) }}
	var stats C.SpoliaTokenCacheStats
	if st := C.spolia_token_cache_stats(cache, &stats); st != C.SPOLIA_STATUS_OK || stats.hits < 8 {{
		fmt.Fprintf(os.Stderr, "hits=%d st=%d\n", stats.hits, st); os.Exit(5)
	}}
}}"#
    );
    fs::write(scratch.path().join("main.go"), go_main_src)?;
    let mut go_cmd = Command::new("go");
    go_cmd
        .args(["run", "."])
        .current_dir(scratch.path())
        .env("GOCACHE", &gocache)
        .env("GOPATH", &gopath)
        .env("CGO_ENABLED", "1");
    prepend_windows_path(&mut go_cmd, &lib_dir);
    let out = go_cmd.output()?;
    assert!(
        out.status.success(),
        "go cgo test failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(())
}
