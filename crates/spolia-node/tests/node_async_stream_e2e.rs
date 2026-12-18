//! End-to-end Node.js runtime verification for non-blocking async streaming, backpressure,
//! `AnalyzeReadable` (`node:stream`), and streaming compression (`gzip`/`zlib`/`deflate`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create(tag: &str) -> TestResult<Self> {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spolia_node_async_{tag}_{}_{seq}",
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

fn target_profile_dir() -> TestResult<PathBuf> {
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
        .ok_or("missing target profile directory")?
        .to_path_buf())
}

fn resolve_cdylib() -> TestResult<PathBuf> {
    let profile_dir = target_profile_dir()?;
    let (prefix, ext) = if cfg!(target_os = "macos") {
        ("lib", "dylib")
    } else if cfg!(target_os = "windows") {
        ("", "dll")
    } else {
        ("lib", "so")
    };
    let artifact = profile_dir.join(format!("{prefix}spolia_node.{ext}"));
    if artifact.is_file() {
        return Ok(artifact);
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(&manifest_dir);
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args(["build", "--offline", "--lib", "-p", "spolia-node"])
        .current_dir(workspace_root);
    if profile_dir.file_name().and_then(|n| n.to_str()) == Some("release") {
        cmd.arg("--release");
    }
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(format!(
            "cargo build --lib -p spolia-node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    if artifact.is_file() {
        return Ok(artifact);
    }
    Err(format!("missing cdylib {}", artifact.display()).into())
}

fn host_triple() -> &'static str {
    if cfg!(target_os = "macos") {
        if cfg!(target_arch = "aarch64") {
            "darwin-arm64"
        } else {
            "darwin-x64"
        }
    } else if cfg!(target_os = "windows") {
        if cfg!(target_arch = "aarch64") {
            "win32-arm64-msvc"
        } else {
            "win32-x64-msvc"
        }
    } else if cfg!(target_env = "musl") {
        if cfg!(target_arch = "aarch64") {
            "linux-arm64-musl"
        } else {
            "linux-x64-musl"
        }
    } else if cfg!(target_arch = "aarch64") {
        "linux-arm64-gnu"
    } else {
        "linux-x64-gnu"
    }
}

#[test]
fn node_runtime_verifies_async_backpressure_streams_readable_and_compression() -> TestResult {
    if Command::new("node").arg("--version").output().is_err() {
        return Ok(());
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cdylib = resolve_cdylib()?;
    let scratch = ScratchDir::create("pkg")?;
    fs::copy(
        manifest_dir.join("index.js"),
        scratch.path().join("index.js"),
    )?;
    fs::copy(
        manifest_dir.join("package.json"),
        scratch.path().join("package.json"),
    )?;
    let prebuild_dir = scratch.path().join("prebuilds").join(host_triple());
    fs::create_dir_all(&prebuild_dir)?;
    fs::copy(&cdylib, prebuild_dir.join("spolia_node.node"))?;
    let io_dir = ScratchDir::create("io")?;

    let script = r#"
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { Writable } = require('node:stream');
const { pipeline } = require('node:stream/promises');
const zlib = require('node:zlib');
const spolia = require(process.env.SPOLIA_NODE_PKG_DIR);

async function main() {
  const ioDir = process.env.SPOLIA_NODE_IO_DIR;
  const engine = new spolia.Engine({
    configJson: JSON.stringify({ locale: 'en', bpe_max_threads: 2 }),
  });

  // >3 MiB escape-rich payload yields >= 4 chunks at 1 MiB coalescing cap.
  const hugeBody = Buffer.from(JSON.stringify({
    model: 'gpt-4o',
    messages: [
      { role: 'system', content: 'Async backpressure system prompt '.repeat(200) },
      { role: 'user', content: 'quoted "line" \\\\ slash\n'.repeat(160000) },
    ],
  }), 'utf8');
  const envBuf = Buffer.from(JSON.stringify({
    request_id: 'node-async-stream',
    model_name: 'gpt-4o',
    context_window: 128000,
  }), 'utf8');
  const ref = engine.analyzeDual(hugeBody, envBuf, { summaryOnly: false, compact: true });
  assert.ok(ref.jsonBytes.length > 3 * 1024 * 1024);

  // 1. Sync callback over analyzeToWriterAsync: multi-chunk parity & <= 1 MiB bound.
  const syncChunks = [];
  let maxLen = 0;
  const written = await engine.analyzeToWriterAsync((chunk) => {
    assert.ok(Buffer.isBuffer(chunk));
    if (chunk.length > maxLen) maxLen = chunk.length;
    syncChunks.push(chunk);
  }, hugeBody, envBuf, { compact: true });
  assert.equal(written, ref.jsonBytes.length);
  assert.ok(syncChunks.length >= 4);
  assert.ok(maxLen <= 1024 * 1024);
  assert.ok(Buffer.concat(syncChunks).equals(ref.jsonBytes));

  // 2. Async Promise-returning callback: strict sequential non-overlap + event-loop liveness.
  let active = 0;
  let maxConcurrent = 0;
  let loopTicks = 0;
  const timer = setInterval(() => { loopTicks += 1; }, 2);
  const asyncChunks = [];
  const asyncSummary = await engine.analyzeDualToWriterAsync(async (chunk) => {
    active += 1;
    if (active > maxConcurrent) maxConcurrent = active;
    asyncChunks.push(chunk);
    await new Promise((r) => setTimeout(r, 4));
    active -= 1;
  }, hugeBody, envBuf, { compact: true });
  clearInterval(timer);
  assert.equal(maxConcurrent, 1, 'async chunk callbacks must execute strictly sequentially');
  assert.ok(loopTicks >= 1, `event loop should tick during async stream (got ${loopTicks})`);
  assert.equal(asyncSummary.promptTokens, ref.summary.promptTokens);
  assert.ok(Buffer.concat(asyncChunks).equals(ref.jsonBytes));

  // 3. Slow Node.js stream.Writable with low highWaterMark exercises 'drain' backpressure + zero listener leak.
  const writableChunks = [];
  const slowSink = new Writable({
    highWaterMark: 64 * 1024,
    write(chunk, _enc, cb) {
      writableChunks.push(chunk);
      setTimeout(cb, 3);
    },
  });
  const writableSummary = await engine.analyzeDualToWriterAsync(slowSink, hugeBody, envBuf, { compact: true });
  await new Promise((resolve, reject) => {
    slowSink.on('error', reject);
    slowSink.end(resolve);
  });
  assert.equal(writableSummary.promptTokens, ref.summary.promptTokens);
  assert.ok(Buffer.concat(writableChunks).equals(ref.jsonBytes));
  assert.equal(slowSink.listenerCount('drain'), 0);
  assert.equal(slowSink.listenerCount('close'), 0);

  // 4. Six concurrent fs.createWriteStream calls prove zero UV_THREADPOOL_SIZE=4 deadlock.
  const filePaths = Array.from({ length: 6 }, (_, i) => path.join(ioDir, `stream_${i}.json`));
  const fileSummaries = await Promise.all(filePaths.map(async (fp) => {
    const ws = fs.createWriteStream(fp, { highWaterMark: 64 * 1024 });
    const sum = await engine.analyzeDualToWriterAsync(ws, hugeBody, envBuf, { compact: true });
    await new Promise((resolve, reject) => {
      ws.on('error', reject);
      ws.end(resolve);
    });
    return sum;
  }));
  for (let i = 0; i < filePaths.length; i += 1) {
    assert.equal(fileSummaries[i].promptTokens, ref.summary.promptTokens);
    assert.ok(fs.readFileSync(filePaths[i]).equals(ref.jsonBytes));
  }

  // 5. Sync throw, async rejection, and backpressured Writable 'error' / 'close' abort cleanly.
  let syncErrCalls = 0;
  await assert.rejects(
    engine.analyzeToWriterAsync(() => {
      syncErrCalls += 1;
      throw new TypeError('sync-stream-abort');
    }, hugeBody, envBuf),
    (err) => err instanceof TypeError && err.message === 'sync-stream-abort',
  );
  assert.equal(syncErrCalls, 1);

  let asyncErrCalls = 0;
  await assert.rejects(
    engine.analyzeDualToWriterAsync(async () => {
      asyncErrCalls += 1;
      throw new RangeError('async-stream-abort');
    }, hugeBody, envBuf),
    (err) => err instanceof RangeError && err.message === 'async-stream-abort',
  );
  assert.equal(asyncErrCalls, 1);

  const failingSink = new Writable({
    highWaterMark: 16 * 1024,
    write(_chunk, _enc, cb) {
      setTimeout(() => cb(new Error('epipe-while-backpressured')), 3);
    },
  });
  await assert.rejects(
    engine.analyzeDualToWriterAsync(failingSink, hugeBody, envBuf),
    (err) => err instanceof Error && err.message === 'epipe-while-backpressured',
  );

  const closingSink = new Writable({
    highWaterMark: 16 * 1024,
    write(_chunk, _enc, _cb) {
      setTimeout(() => closingSink.destroy(), 3);
    },
  });
  await assert.rejects(
    engine.analyzeToWriterAsync(closingSink, hugeBody, envBuf),
    /closed before drain/i,
  );

  // 6. ArrayBuffer.prototype.transfer() detachment immunity on analyzeDualToWriterAsync.
  const detachable = hugeBody.buffer.slice(hugeBody.byteOffset, hugeBody.byteOffset + hugeBody.byteLength);
  const detachView = new Uint8Array(detachable);
  const detachChunks = [];
  const detachPromise = engine.analyzeDualToWriterAsync((c) => detachChunks.push(c), detachView, envBuf);
  if (typeof detachable.transfer === 'function') {
    detachable.transfer();
    assert.equal(detachable.byteLength, 0);
  }
  const detachSummary = await detachPromise;
  assert.equal(detachSummary.promptTokens, ref.summary.promptTokens);
  assert.ok(Buffer.concat(detachChunks).equals(ref.jsonBytes));

  // 7. First-class Readable (`engine.analyzeStream`) + gzip/zlib/deflate streaming compression.
  for (const [codec, createDecompressor] of [
    ['gzip', () => zlib.createGunzip()],
    ['zlib', () => zlib.createInflate()],
    ['deflate', () => zlib.createInflateRaw()],
  ]) {
    const readable = engine.analyzeStream(hugeBody, envBuf, {
      compact: true,
      compression: codec,
      compressionLevel: 6,
    });
    assert.ok(readable instanceof spolia.AnalyzeReadable);
    let compressedBytes = 0;
    const outChunks = [];
    const collect = new Writable({
      write(chunk, _enc, cb) {
        outChunks.push(chunk);
        cb();
      },
    });
    readable.on('data', (c) => { compressedBytes += c.length; });
    await pipeline(readable, createDecompressor(), collect);
    const sum = await readable.summaryPromise;
    assert.equal(sum.promptTokens, ref.summary.promptTokens);
    assert.equal(readable.summary.promptTokens, ref.summary.promptTokens);
    assert.ok(compressedBytes * 10 < ref.jsonBytes.length, `expected >= 10x compression for ${codec}`);
    assert.ok(Buffer.concat(outChunks).equals(ref.jsonBytes));
  }

  // 8. Early consumer cancellation via `for await (...) { break; }` and spoofed receiver guards.
  let seenEarly = 0;
  const earlyStream = engine.analyzeStream(hugeBody, envBuf, { compact: true });
  for await (const chunk of earlyStream) {
    assert.ok(chunk.length > 0);
    seenEarly += 1;
    break;
  }
  assert.equal(seenEarly, 1);
  assert.equal(earlyStream.destroyed, true);

  assert.throws(() => spolia.Engine.prototype.analyzeStream.call({}), TypeError);
  assert.throws(() => spolia.Engine.prototype.analyzeToWriterAsync.call({}, () => {}), TypeError);
  assert.throws(() => engine.analyzeToWriterAsync(null, hugeBody), TypeError);
  assert.throws(() => engine.analyzeToWriterAsync(() => {}, hugeBody, envBuf, { compression: 'lz4' }), TypeError);
  assert.throws(() => engine.analyzeToWriterAsync(() => {}, hugeBody, envBuf, { compression: 'gzip', compressionLevel: 12 }), TypeError);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
"#;

    let out = Command::new("node")
        .args(["-e", script])
        .env_remove("SPOLIA_NODE_ADDON_PATH")
        .env("SPOLIA_NODE_PKG_DIR", scratch.path())
        .env("SPOLIA_NODE_IO_DIR", io_dir.path())
        .output()?;
    assert!(
        out.status.success(),
        "node async stream e2e test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}
