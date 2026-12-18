//! Embedded and subprocess Python 3 integration parity tests for `spolia-py`.
//!
//! Verifies `#![forbid(unsafe_code)]` PyO3 bindings, zero-copy `bytes`/`str`/`bytearray` input,
//! GIL-detached multithreaded execution, shared `TokenCache` reuse, and inline media decoding.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyString};
use serde_json::Value;
use spolia_py::{BoundedParallelExecutor, Engine, TokenCache};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create(tag: &str) -> TestResult<Self> {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("spolia_py_{tag}_{}_{seq}", std::process::id()));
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

fn locate_or_build_cdylib() -> TestResult<PathBuf> {
    let profile_dir = profile_dir_from_exe()?;
    let (prefix, ext) = if cfg!(target_os = "macos") {
        ("lib", "dylib")
    } else if cfg!(target_os = "windows") {
        ("", "dll")
    } else {
        ("lib", "so")
    };
    let artifact = profile_dir.join(format!("{prefix}spolia_py.{ext}"));
    if artifact.is_file() {
        return Ok(artifact);
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(&manifest_dir);
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args(["build", "--offline", "--lib", "-p", "spolia-py"])
        .current_dir(workspace_root);
    if profile_dir.file_name().and_then(|n| n.to_str()) == Some("release") {
        cmd.arg("--release");
    }
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(format!(
            "cargo build --lib -p spolia-py failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    if artifact.is_file() {
        return Ok(artifact);
    }
    Err(format!("missing cdylib {}", artifact.display()).into())
}

fn large_chat_payload() -> String {
    let prefix =
        "Shared Python gateway system instruction segment cached across requests. ".repeat(1000);
    format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"system","content":"{prefix}"}},{{"role":"user","content":"Check budget."}}]}}"#
    )
}

#[test]
fn embedded_python_zero_copy_dual_track_cache_and_media() -> TestResult {
    Python::initialize();
    Python::attach(|py| -> TestResult {
        let cache = TokenCache::new(128);
        let exec = BoundedParallelExecutor::new(4);
        assert_eq!(cache.capacity(), 128);
        assert!(cache.is_empty());
        assert_eq!(exec.max_concurrent_workers(), 4);

        let cfg_en = PyString::new(py, r#"{"locale":"en","bpe_max_threads":2}"#);
        let cfg_zh = PyString::new(
            py,
            r#"{"locale":"zh-CN","detail":"summary_only","bpe_max_threads":2}"#,
        );
        let eng_en = Engine::new(Some(cfg_en.as_any()), Some(&cache), Some(&exec))?;
        let eng_zh = Engine::new(Some(cfg_zh.as_any()), Some(&cache), Some(&exec))?;
        assert!(eng_en.has_token_cache());
        assert!(!eng_en.protocol_ids().is_empty());

        let env = PyBytes::new(
            py,
            br#"{"request_id":"py-1","model_name":"gpt-4o","context_window":128000}"#,
        );
        let payload = large_chat_payload();
        let body_bytes = PyBytes::new(py, payload.as_bytes());
        let dual = eng_en.analyze_dual(
            py,
            Some(body_bytes.as_any()),
            Some(env.as_any()),
            None,
            true,
            None,
            None,
        )?;
        let parsed: Value = serde_json::from_slice(dual.json_bytes(py).as_bytes())?;
        let summary = dual.summary(py);
        let sum_ref = summary.borrow();
        assert_eq!(sum_ref.schema_version, 1);
        assert!(sum_ref.supported);
        assert_eq!(
            parsed["summary"]["prompt_tokens"].as_u64(),
            Some(sum_ref.prompt_tokens)
        );
        assert!(sum_ref.category_map().get("system").copied().unwrap_or(0) > 0);
        let expected_tokens = sum_ref.prompt_tokens;
        drop(sum_ref);

        let warm_stats = cache.stats();
        assert!(warm_stats.entries >= 1);

        // Second engine sharing the same TokenCache with bytearray input must hit cache.
        let body_ba = PyByteArray::new(py, payload.as_bytes());
        let hot = eng_zh.analyze_hot_summary(py, Some(body_ba.as_any()), Some(env.as_any()))?;
        assert_eq!(hot.prompt_tokens, expected_tokens);
        let hit_stats = cache.stats();
        assert_eq!(hit_stats.misses, warm_stats.misses);
        assert!(hit_stats.hits > warm_stats.hits);

        // Invalid UTF-8 degrades cleanly to "truncated" without raising.
        let bad = PyBytes::new(py, &[0xFF, 0xFE]);
        let bad_sum = eng_en.analyze_hot_summary(py, Some(bad.as_any()), None)?;
        assert_eq!(bad_sum.counting_mode, "truncated");

        // Inline PNG extraction.
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe";
        let media_json = format!(
            r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{png_b64}"}}}}]}}]}}"#
        );
        let media_str = PyString::new(py, &media_json);
        let media = eng_en.extract_media_binary(py, Some(media_str.as_any()), 0, None)?;
        assert_eq!(media.status(), "ok");
        assert_eq!(media.media_type(), Some("image"));
        assert_eq!(media.mime_type(), Some("image/png"));
        let raw_png = media.data(py).ok_or("expected PNG data bytes")?;
        assert!(raw_png.as_bytes().starts_with(b"\x89PNG\r\n\x1a\n"));

        cache.clear();
        assert!(cache.is_empty());
        Ok(())
    })
}

#[test]
fn subprocess_python_imports_cdylib_and_runs_multithreaded_gil_release() -> TestResult {
    Python::initialize();
    let py_exe: PathBuf = if let Ok(explicit) = std::env::var("PYO3_PYTHON") {
        PathBuf::from(explicit)
    } else {
        let base_prefix: String = Python::attach(|py| -> PyResult<String> {
            py.import("sys")?.getattr("base_prefix")?.extract()
        })?;
        let candidate = if cfg!(windows) {
            PathBuf::from(&base_prefix).join("python.exe")
        } else {
            PathBuf::from(&base_prefix).join("bin/python3")
        };
        if candidate.is_file() {
            candidate
        } else if cfg!(windows) {
            PathBuf::from("python")
        } else {
            PathBuf::from("python3")
        }
    };
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cdylib = locate_or_build_cdylib()?;
    let scratch = ScratchDir::create("ext")?;
    let pkg_dir = scratch.path().join("spolia");
    fs::create_dir_all(&pkg_dir)?;
    for rel in ["__init__.py", "_async.py", "__init__.pyi", "py.typed"] {
        fs::copy(
            manifest_dir.join("python/spolia").join(rel),
            pkg_dir.join(rel),
        )?;
    }
    let ext_name = if cfg!(target_os = "windows") {
        "spolia_py.pyd"
    } else {
        "spolia_py.so"
    };
    fs::copy(&cdylib, pkg_dir.join(ext_name))?;

    let script = r#"
import concurrent.futures
import gzip
import io
import json
import os
import tempfile
import tomllib
import zlib
import spolia

with open(os.environ["SPOLIA_PYPROJECT"], "rb") as f:
    pyproject = tomllib.load(f)
assert pyproject["project"]["name"] == "spolia"
assert pyproject["tool"]["maturin"]["module-name"] == "spolia.spolia_py"
assert "wheel" in pyproject["tool"]["maturin"]["features"]

assert spolia.SCHEMA_VERSION == 1
assert spolia.Engine.__module__ == "spolia"
cache = spolia.TokenCache(64)
executor = spolia.BoundedParallelExecutor(4)
engine_full = spolia.Engine('{"locale":"en","bpe_max_threads":2}', token_cache=cache, parallel_executor=executor)
engine_sum = spolia.Engine('{"locale":"zh-CN","detail":"summary_only","bpe_max_threads":2}', token_cache=cache, parallel_executor=executor)

prefix = "Python gateway shared system prompt block for multithreaded GIL-detached caching. " * 950
body = json.dumps({
    "model": "gpt-4o",
    "messages": [
        {"role": "system", "content": prefix},
        {"role": "user", "content": "Inspect token breakdown"},
    ],
}).encode("utf-8")
env = b'{"request_id":"py-sub","model_name":"gpt-4o","context_window":128000}'

dual = engine_full.analyze_dual(body, env)
parsed = json.loads(dual.json_bytes)
assert parsed["summary"]["prompt_tokens"] == dual.summary.prompt_tokens > 0
assert dual.summary.protocol == "openai_chat_completions"
assert dual.summary.category_map()["system"] > 0

def worker(idx: int) -> int:
    eng = engine_sum if idx % 2 == 0 else engine_full
    hot = eng.analyze_hot_summary(body, env)
    assert hot.prompt_tokens == dual.summary.prompt_tokens
    return hot.prompt_tokens

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    results = list(pool.map(worker, range(12)))
assert all(t == dual.summary.prompt_tokens for t in results)
stats = cache.stats()
assert stats.hits >= 12, f"expected >= 12 hits, got {stats.hits}"
assert stats.entries <= 64

# Streaming writer parity across BytesIO, disk file, raw callable, partial RawWriter, and exceptions.
large_span = 'line \\"q\\" \\/s\\/ \\uD83D\\uDE80\\n' * 2400
stream_body = (
    '{"model":"gpt-4o","messages":[{"role":"tool","tool_call_id":"c1","name":"grep","content":"'
    + large_span
    + '"},{"role":"user","content":"done"}]}'
).encode("utf-8")

for compact in (True, False):
    expected = engine_full.analyze_dual(stream_body, env, summary_only=False, compact=compact)
    bio = io.BytesIO()
    stream_sum = engine_full.analyze_dual_to_writer(bio, stream_body, env, summary_only=False, compact=compact)
    assert bio.getvalue() == expected.json_bytes
    assert stream_sum.prompt_tokens == expected.summary.prompt_tokens
    assert stream_sum.category_tokens == expected.summary.category_tokens

    chunks = []
    written = engine_full.analyze_to_writer(chunks.append, stream_body, env, summary_only=False, compact=compact)
    assert written == len(expected.json_bytes)
    assert b"".join(chunks) == expected.json_bytes

with tempfile.TemporaryFile() as tmpf:
    w_sum = engine_full.analyze_dual_to_writer(tmpf, stream_body, env, summary_only=False, compact=True)
    tmpf.seek(0)
    assert tmpf.read() == engine_full.analyze_json_bytes(stream_body, env, summary_only=False, compact=True)
    assert w_sum.prompt_tokens > 0

class PartialWriter:
    def __init__(self):
        self.buf = bytearray()
    def write(self, data: bytes) -> int:
        take = max(1, len(data) // 2)
        self.buf.extend(data[:take])
        return take

pw = PartialWriter()
pw_bytes = engine_full.analyze_to_writer(pw, stream_body, env, summary_only=False, compact=True)
assert bytes(pw.buf) == engine_full.analyze_json_bytes(stream_body, env, summary_only=False, compact=True)
assert pw_bytes == len(pw.buf)

try:
    engine_full.analyze_to_writer(io.StringIO(), stream_body, env)
    raise AssertionError("StringIO must raise TypeError")
except TypeError:
    pass

class BrokenSink:
    def write(self, _data: bytes) -> int:
        raise BrokenPipeError("py pipe closed")

try:
    engine_full.analyze_dual_to_writer(BrokenSink(), stream_body, env)
    raise AssertionError("BrokenPipeError must propagate")
except BrokenPipeError as exc:
    assert "py pipe closed" in str(exc)

try:
    engine_full.analyze_to_writer(12345, stream_body, env)
    raise AssertionError("non-writer must raise TypeError")
except TypeError:
    pass

# Pure-Rust zero-copy streaming compression parity across gzip, zlib, and deflate.
plain_ref = engine_full.analyze_json_bytes(stream_body, env, summary_only=False, compact=True)
for codec, decompress in (
    ("gzip", gzip.decompress),
    ("zlib", zlib.decompress),
    ("deflate", lambda b: zlib.decompress(b, -zlib.MAX_WBITS)),
):
    bio = io.BytesIO()
    c_sum = engine_full.analyze_dual_to_writer(
        bio, stream_body, env, summary_only=False, compact=True, compression=codec, compression_level=6
    )
    comp_bytes = bio.getvalue()
    assert len(comp_bytes) * 5 < len(plain_ref), f"expected >= 5x compression for {codec}"
    assert decompress(comp_bytes) == plain_ref
    assert c_sum.prompt_tokens > 0

    bio2 = io.BytesIO()
    n_written = engine_full.analyze_to_writer(
        bio2, stream_body, env, summary_only=False, compact=True, compression=codec, compression_level=1
    )
    assert n_written == len(bio2.getvalue())
    assert decompress(bio2.getvalue()) == plain_ref

    raw_comp = engine_full.analyze_json_bytes(
        stream_body, env, summary_only=False, compact=True, compression=codec, compression_level=9
    )
    assert decompress(raw_comp) == plain_ref

    dual_comp = engine_full.analyze_dual(
        stream_body, env, summary_only=False, compact=True, compression=codec
    )
    assert dual_comp.summary.prompt_tokens == c_sum.prompt_tokens
    assert decompress(dual_comp.json_bytes) == plain_ref

for bad_kwargs in (
    {"compression": "lz4"},
    {"compression": "gzip", "compression_level": 12},
    {"compression": "gzip", "compression_level": -1},
):
    try:
        engine_full.analyze_to_writer(io.BytesIO(), stream_body, env, **bad_kwargs)
        raise AssertionError(f"invalid options {bad_kwargs} must raise ValueError")
    except ValueError:
        pass
"#;

    let out = Command::new(&py_exe)
        .args(["-B", "-c", script])
        .env("PYTHONPATH", scratch.path())
        .env("SPOLIA_PYPROJECT", manifest_dir.join("pyproject.toml"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()?;
    assert!(
        out.status.success(),
        "python3 subprocess test failed (exe={}):\nstdout: {}\nstderr: {}",
        py_exe.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}
