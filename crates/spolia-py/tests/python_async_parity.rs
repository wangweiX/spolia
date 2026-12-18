//! Subprocess Python 3 `asyncio` parity and bounded-backpressure streaming tests for `spolia-py`.
//!
//! Verifies native `*_async` methods, custom `async_executor` routing, mutable `bytearray`
//! snapshot immunity, non-blocking GIL release under `asyncio.gather`, `AnalyzeAsyncStream`
//! pre-loop construction, `<= 4 MiB` backpressure, cancellation/abort cleanup, and async writers.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::prelude::*;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

static ASYNC_SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchPkgDir(PathBuf);

impl ScratchPkgDir {
    fn create(tag: &str) -> TestResult<Self> {
        let seq = ASYNC_SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spolia_py_async_{tag}_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchPkgDir {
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

fn build_cdylib() -> TestResult<PathBuf> {
    let profile_dir = profile_dir_from_exe()?;
    let (prefix, ext) = if cfg!(target_os = "macos") {
        ("lib", "dylib")
    } else if cfg!(target_os = "windows") {
        ("", "dll")
    } else {
        ("lib", "so")
    };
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
    let artifact = profile_dir.join(format!("{prefix}spolia_py.{ext}"));
    if artifact.is_file() {
        return Ok(artifact);
    }
    Err(format!("missing cdylib {}", artifact.display()).into())
}

fn resolve_python_exe() -> TestResult<PathBuf> {
    if let Ok(explicit) = std::env::var("PYO3_PYTHON") {
        return Ok(PathBuf::from(explicit));
    }
    let base_prefix: String = Python::attach(|py| -> PyResult<String> {
        py.import("sys")?.getattr("base_prefix")?.extract()
    })?;
    let candidate = if cfg!(windows) {
        PathBuf::from(&base_prefix).join("python.exe")
    } else {
        PathBuf::from(&base_prefix).join("bin/python3")
    };
    if candidate.is_file() {
        Ok(candidate)
    } else if cfg!(windows) {
        Ok(PathBuf::from("python"))
    } else {
        Ok(PathBuf::from("python3"))
    }
}

#[test]
fn subprocess_python_asyncio_api_and_bounded_backpressure_streaming() -> TestResult {
    Python::initialize();
    let py_exe = resolve_python_exe()?;
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cdylib = build_cdylib()?;
    let scratch = ScratchPkgDir::create("pkg")?;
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
import asyncio
import concurrent.futures
import gzip
import io
import json
import zlib
import spolia

assert spolia.Engine.__module__ == "spolia"
assert spolia.AnalyzeAsyncStream.__module__ == "spolia"

class CountingExecutor(concurrent.futures.ThreadPoolExecutor):
    def __init__(self, max_workers: int, prefix: str):
        super().__init__(max_workers=max_workers, thread_name_prefix=prefix)
        self.submissions = 0

    def submit(self, fn, /, *args, **kwargs):
        self.submissions += 1
        return super().submit(fn, *args, **kwargs)

prefix = "Async Python gateway shared instruction block for parallel caching. " * 700
body = json.dumps({
    "model": "gpt-4o",
    "messages": [
        {"role": "system", "content": prefix},
        {"role": "user", "content": "Evaluate context budget"},
    ],
}).encode("utf-8")
env = b'{"request_id":"py-async-1","model_name":"gpt-4o","context_window":128000}'

# Construct a > 5.2 MiB Full report body to guarantee > 4 chunks (hitting the 4-slot <= 4 MiB backpressure queue).
large_line = "spolia async stream chunk line \\\"escaped\\\" \\n" * 120000
large_body = (
    '{"model":"gpt-4o","messages":[{"role":"tool","tool_call_id":"t1","name":"dump","content":"'
    + large_line
    + '"},{"role":"user","content":"summarize"}]}'
).encode("utf-8")

png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe"
media_body = (
    '{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,'
    + png_b64
    + '"}}]}]}'
).encode("utf-8")

cache = spolia.TokenCache(128)
bpe_exec = spolia.BoundedParallelExecutor(4)
default_pool = CountingExecutor(max_workers=2, prefix="spolia-default")
override_pool = CountingExecutor(max_workers=2, prefix="spolia-override")

# Invalid executor rejected eagerly.
for bad_exec in (12345, "not-an-executor", object()):
    try:
        spolia.Engine(async_executor=bad_exec)
        raise AssertionError("invalid async_executor must raise TypeError")
    except TypeError:
        pass

engine = spolia.Engine(
    '{"locale":"en","bpe_max_threads":2}',
    token_cache=cache,
    parallel_executor=bpe_exec,
    async_executor=default_pool,
)
assert engine.async_executor is default_pool

# Eager validation outside running event loop + pre-loop stream construction (sync FastAPI route pattern).
try:
    engine.analyze_stream_async(body, env, compression="lz4")
    raise AssertionError("invalid compression must raise ValueError eagerly")
except ValueError:
    pass

pre_loop_buf = bytearray(body)
pre_loop_stream = engine.analyze_stream_async(pre_loop_buf, env, summary_only=True, compact=True)
pre_loop_buf.clear()

async def run_all():
    sync_dual = engine.analyze_dual(body, env, summary_only=True)
    sync_full = engine.analyze_dual(large_body, env, summary_only=False, compact=True)
    assert len(sync_full.json_bytes) > 4_500_000, f"expected > 4.5 MiB report, got {len(sync_full.json_bytes)}"

    # 1. Pre-loop constructed AnalyzeAsyncStream consumed inside asyncio.run after bytearray.clear().
    pre_chunks = []
    async with pre_loop_stream as s:
        async for chunk in s:
            pre_chunks.append(chunk)
    assert b"".join(pre_chunks) == sync_dual.json_bytes
    assert pre_loop_stream.summary is not None
    assert pre_loop_stream.summary.prompt_tokens == sync_dual.summary.prompt_tokens
    assert pre_loop_stream.bytes_written == len(sync_dual.json_bytes)

    # 2. One-shot *_async parity + default vs override executor dispatch.
    d_async = await engine.analyze_dual_async(body, env, summary_only=True)
    assert default_pool.submissions == 1
    assert override_pool.submissions == 0
    assert d_async.json_bytes == sync_dual.json_bytes
    assert d_async.summary.prompt_tokens == sync_dual.summary.prompt_tokens

    jb_async = await engine.analyze_json_bytes_async(
        body, env, summary_only=True, compression="gzip", compression_level=6, executor=override_pool
    )
    assert override_pool.submissions == 1
    assert default_pool.submissions == 1
    assert gzip.decompress(jb_async) == sync_dual.json_bytes

    js_async = await engine.analyze_json_async(body, env, summary_only=True, compact=False)
    assert js_async == engine.analyze_json(body, env, summary_only=True, compact=False)

    hot_async = await engine.analyze_hot_summary_async(body, env)
    assert hot_async.prompt_tokens == sync_dual.summary.prompt_tokens

    media_async = await engine.extract_media_binary_async(media_body, slot=0)
    assert media_async.status == "ok"
    assert media_async.mime_type == "image/png"
    assert media_async.data is not None and media_async.data.startswith(b"\x89PNG\r\n\x1a\n")

    # 3. Mutable bytearray snapshot immunity before coroutine is awaited.
    mut_body = bytearray(body)
    mut_env = bytearray(env)
    pending_coro = engine.analyze_dual_async(mut_body, mut_env, summary_only=True)
    mut_body.clear()
    mut_env.clear()
    mut_dual = await pending_coro
    assert mut_dual.json_bytes == sync_dual.json_bytes
    assert mut_dual.summary.prompt_tokens == sync_dual.summary.prompt_tokens

    # 4. Concurrent asyncio.gather with GIL release + live event-loop heartbeat + TokenCache hits.
    ticks = 0
    stop_ticker = asyncio.Event()

    async def ticker():
        nonlocal ticks
        while not stop_ticker.is_set():
            ticks += 1
            await asyncio.sleep(0.002)

    tick_task = asyncio.create_task(ticker())
    gathered = await asyncio.gather(
        *[engine.analyze_dual_async(body, env, summary_only=True) for _ in range(16)]
    )
    stop_ticker.set()
    await tick_task
    assert all(r.summary.prompt_tokens == sync_dual.summary.prompt_tokens for r in gathered)
    assert cache.stats().hits >= 15
    assert ticks >= 1

    # 5. Multi-megabyte AnalyzeAsyncStream backpressure (> 4 chunks <= 1 MiB) + concurrent wait_summary().
    stream = engine.analyze_stream_async(large_body, env, summary_only=False, compact=True)
    waiter_task = asyncio.create_task(stream.wait_summary())
    out_chunks = []
    async with stream:
        async for chunk in stream:
            assert 0 < len(chunk) <= 1_048_576
            out_chunks.append(chunk)
            await asyncio.sleep(0.004)
    waited_summary = await waiter_task
    assert len(out_chunks) >= 5, f"expected >= 5 chunks, got {len(out_chunks)}"
    assert b"".join(out_chunks) == sync_full.json_bytes
    assert waited_summary.prompt_tokens == sync_full.summary.prompt_tokens
    assert stream.summary is not None and stream.summary.prompt_tokens == sync_full.summary.prompt_tokens
    assert stream.bytes_written == len(sync_full.json_bytes)

    # 6. Compressed async streams (gzip / zlib / deflate).
    for codec, decompress in (
        ("gzip", gzip.decompress),
        ("zlib", zlib.decompress),
        ("deflate", lambda b: zlib.decompress(b, -zlib.MAX_WBITS)),
    ):
        c_chunks = []
        async with engine.analyze_stream_async(
            large_body, env, summary_only=False, compact=True, compression=codec, compression_level=1
        ) as cs:
            async for part in cs:
                c_chunks.append(part)
            comp_raw = b"".join(c_chunks)
            assert decompress(comp_raw) == sync_full.json_bytes
            assert cs.summary is not None and cs.summary.prompt_tokens == sync_full.summary.prompt_tokens

    # 7. Early break & asyncio.CancelledError cleanly abort producer without hanging.
    async with engine.analyze_stream_async(large_body, env, summary_only=False, compact=True) as early:
        first_chunk = await early.__anext__()
        assert len(first_chunk) > 0
    assert early.closed
    try:
        await early.wait_summary()
        raise AssertionError("wait_summary on aborted stream must raise RuntimeError")
    except RuntimeError:
        pass

    cancel_stream = engine.analyze_stream_async(large_body, env, summary_only=False, compact=True)
    got_first = asyncio.Event()

    async def slow_reader():
        async with cancel_stream:
            async for _ in cancel_stream:
                got_first.set()
                await asyncio.sleep(5.0)

    cancel_task = asyncio.create_task(slow_reader())
    await got_first.wait()
    cancel_task.cancel()
    try:
        await cancel_task
        raise AssertionError("cancelled task must raise CancelledError")
    except asyncio.CancelledError:
        pass
    assert cancel_stream.closed

    # 8. analyze_to_writer_async & analyze_dual_to_writer_async across async callable, partial async writer, drainable writer, and TCP StreamWriter.
    cb_parts = []

    async def async_cb(chunk: bytes):
        await asyncio.sleep(0.001)
        cb_parts.append(chunk)

    cb_written = await engine.analyze_to_writer_async(
        async_cb, large_body, env, summary_only=False, compact=True
    )
    assert cb_written == len(sync_full.json_bytes)
    assert b"".join(cb_parts) == sync_full.json_bytes

    class AsyncPartialWriter:
        def __init__(self):
            self.buf = bytearray()
            self.calls = 0

        async def write(self, data: bytes) -> int:
            self.calls += 1
            await asyncio.sleep(0.001)
            take = max(1, len(data) // 3)
            self.buf.extend(data[:take])
            return take

    apw = AsyncPartialWriter()
    apw_sum = await engine.analyze_dual_to_writer_async(
        apw, body, env, summary_only=True, compact=True
    )
    assert bytes(apw.buf) == sync_dual.json_bytes
    assert apw_sum.prompt_tokens == sync_dual.summary.prompt_tokens
    assert apw.calls >= 2

    class DrainableSink:
        def __init__(self):
            self.buf = bytearray()
            self.drains = 0

        def write(self, data: bytes) -> None:
            self.buf.extend(data)

        async def drain(self) -> None:
            self.drains += 1
            await asyncio.sleep(0.001)

    ds = DrainableSink()
    ds_sum = await engine.analyze_dual_to_writer_async(
        ds, large_body, env, summary_only=False, compact=True, compression="gzip", compression_level=1
    )
    assert ds.drains >= 1
    assert gzip.decompress(bytes(ds.buf)) == sync_full.json_bytes
    assert ds_sum.prompt_tokens == sync_full.summary.prompt_tokens

    # Real loopback asyncio.StreamWriter test (skipped only if sandbox forbids socket bind).
    try:
        received = bytearray()
        done_evt = asyncio.Event()

        async def handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            try:
                while True:
                    block = await reader.read(65536)
                    if not block:
                        break
                    received.extend(block)
            finally:
                writer.close()
                await writer.wait_closed()
                done_evt.set()

        server = await asyncio.start_server(handle_conn, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            _r, tcp_w = await asyncio.open_connection("127.0.0.1", port)
            tcp_sum = await engine.analyze_dual_to_writer_async(
                tcp_w, large_body, env, summary_only=False, compact=True, compression="gzip", compression_level=1
            )
            tcp_w.close()
            await tcp_w.wait_closed()
            await done_evt.wait()
        assert gzip.decompress(bytes(received)) == sync_full.json_bytes
        assert tcp_sum.prompt_tokens == sync_full.summary.prompt_tokens
    except PermissionError:
        pass

    # 9. Error propagation parity.
    class AsyncBrokenSink:
        async def write(self, _data: bytes) -> int:
            await asyncio.sleep(0.001)
            raise BrokenPipeError("async py pipe closed")

    try:
        await engine.analyze_dual_to_writer_async(AsyncBrokenSink(), large_body, env)
        raise AssertionError("BrokenPipeError must propagate")
    except BrokenPipeError as exc:
        assert "async py pipe closed" in str(exc)

    for bad_sink in (None, 12345, io.StringIO()):
        try:
            await engine.analyze_to_writer_async(bad_sink, body, env)
            raise AssertionError(f"invalid sink {bad_sink!r} must raise TypeError")
        except TypeError:
            pass

    try:
        await engine.analyze_dual_async(body, b"{bad-json")
        raise AssertionError("malformed envelope_json must raise ValueError")
    except ValueError:
        pass

    try:
        async for _ in engine.analyze_stream_async(body, b"{bad-json"):
            pass
        raise AssertionError("stream malformed envelope_json must raise ValueError")
    except ValueError:
        pass

try:
    asyncio.run(run_all())
finally:
    default_pool.shutdown(wait=True)
    override_pool.shutdown(wait=True)
"#;

    let out = Command::new(&py_exe)
        .args(["-B", "-c", script])
        .env("PYTHONPATH", scratch.path())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()?;
    assert!(
        out.status.success(),
        "python3 async subprocess test failed (exe={}):\nstdout: {}\nstderr: {}",
        py_exe.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}
