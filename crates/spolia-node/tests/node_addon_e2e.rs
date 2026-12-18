//! End-to-end Node.js runtime verification tests for the `spolia-node` Node-API v8 native addon.
//!
//! Loads the compiled `cdylib` directly inside `node` via `require()`, exercising zero-copy
//! `Buffer`/`Uint8Array`/`ArrayBuffer` inputs, concurrent `libuv` Promise offloading, adversarial
//! `ArrayBuffer.prototype.transfer()` detachment immunity, shared `TokenCache`, and receiver tagging.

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
        let dir =
            std::env::temp_dir().join(format!("spolia_node_{tag}_{}_{seq}", std::process::id()));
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

#[test]
fn node_runtime_verifies_sync_async_transfer_cache_media_and_type_tags() -> TestResult {
    if Command::new("node").arg("--version").output().is_err() {
        return Ok(());
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cdylib = locate_or_build_cdylib()?;
    let scratch = ScratchDir::create("addon")?;
    fs::copy(
        manifest_dir.join("index.js"),
        scratch.path().join("index.js"),
    )?;
    fs::copy(
        manifest_dir.join("package.json"),
        scratch.path().join("package.json"),
    )?;
    let triple = if cfg!(target_os = "macos") {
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
    };
    let prebuild_dir = scratch.path().join("prebuilds").join(triple);
    fs::create_dir_all(&prebuild_dir)?;
    fs::copy(&cdylib, prebuild_dir.join("spolia_node.node"))?;

    let script = r#"
'use strict';
const assert = require('node:assert/strict');
const spolia = require(process.env.SPOLIA_NODE_PKG_DIR);

async function main() {
  assert.equal(spolia.SCHEMA_VERSION, 1);

  const cache = new spolia.TokenCache(48);
  const exec = new spolia.BoundedParallelExecutor(4);
  assert.equal(cache.capacity(), 48);
  assert.equal(exec.maxConcurrentWorkers(), 4);

  const engFull = new spolia.Engine({
    configJson: JSON.stringify({ locale: 'en', bpe_max_threads: 2 }),
    tokenCache: cache,
    parallelExecutor: exec,
  });
  const engZh = new spolia.Engine({
    configJson: JSON.stringify({ locale: 'zh-CN', detail: 'summary_only', bpe_max_threads: 2 }),
    tokenCache: cache,
    parallelExecutor: exec,
  });
  assert.equal(engFull.hasTokenCache(), true);
  assert.ok(engFull.protocolIds().includes('openai_chat_completions'));

  // Empty buffer and invalid UTF-8 safety checks.
  assert.equal(engFull.analyzeHotSummary(Buffer.alloc(0)).countingMode, 'payload_missing');
  assert.equal(engFull.analyzeHotSummary(new Uint8Array(0)).countingMode, 'payload_missing');
  assert.equal(engFull.analyzeHotSummary(Buffer.from([0xff, 0xfe])).countingMode, 'truncated');

  // Spoofed receiver must be rejected by Node-API v8 type tag check.
  assert.throws(() => spolia.Engine.prototype.analyzeHotSummary.call({}), TypeError);
  assert.throws(() => spolia.TokenCache.prototype.stats.call({}), TypeError);

  const prefix = 'Shared Node-API v8 gateway system prompt cached across libuv workers. '.repeat(1100);
  const bodyStr = JSON.stringify({
    model: 'gpt-4o',
    messages: [
      { role: 'system', content: prefix },
      { role: 'user', content: 'Audit context tokens' },
    ],
  });
  const bodyBuf = Buffer.from(bodyStr, 'utf8');
  const envBuf = Buffer.from(JSON.stringify({
    request_id: 'node-1',
    model_name: 'gpt-4o',
    context_window: 128000,
  }), 'utf8');

  // Sync dual-track parity with Buffer, sub-sliced Uint8Array, ArrayBuffer, and string.
  const dual = engFull.analyzeDual(bodyBuf, envBuf);
  const parsed = JSON.parse(dual.jsonBytes.toString('utf8'));
  assert.equal(dual.summary.schemaVersion, 1);
  assert.equal(dual.summary.supported, true);
  assert.equal(dual.summary.promptTokens, parsed.summary.prompt_tokens);
  assert.ok(dual.summary.promptTokens > 0);
  assert.ok(dual.summary.categoryMap.system > 0);
  assert.equal(dual.summary.protocol, 'openai_chat_completions');

  const padded = new Uint8Array(bodyBuf.length + 16);
  padded.set(bodyBuf, 8);
  const subView = padded.subarray(8, 8 + bodyBuf.length);
  const subHot = engZh.analyzeHotSummary(subView, envBuf);
  assert.equal(subHot.promptTokens, dual.summary.promptTokens);

  const abCopy = bodyBuf.buffer.slice(bodyBuf.byteOffset, bodyBuf.byteOffset + bodyBuf.byteLength);
  const abHot = engZh.analyzeHotSummary(abCopy, envBuf);
  assert.equal(abHot.promptTokens, dual.summary.promptTokens);

  const strJson = engFull.analyzeJson(bodyStr, envBuf, { summaryOnly: true, compact: true });
  assert.equal(JSON.parse(strJson).summary.prompt_tokens, dual.summary.promptTokens);

  // Zero-copy streaming JSON writer parity (callback + writable object, compact + pretty + >1MiB chunks).
  const cbChunks = [];
  const written = engFull.analyzeToWriter((chunk) => cbChunks.push(chunk), bodyBuf, envBuf, { compact: true });
  const cbBytes = Buffer.concat(cbChunks);
  assert.equal(written, dual.jsonBytes.length);
  assert.ok(cbBytes.equals(dual.jsonBytes));

  const prettyRef = engFull.analyzeJsonBytes(bodyBuf, envBuf, { compact: false });
  const sinkObj = {
    chunks: [],
    write(chunk) {
      assert.ok(Buffer.isBuffer(chunk));
      assert.ok(chunk.length <= 1024 * 1024);
      this.chunks.push(chunk);
    },
  };
  const dualStreamSummary = engFull.analyzeDualToWriter(sinkObj, bodyBuf, envBuf, { compact: false });
  assert.equal(dualStreamSummary.promptTokens, dual.summary.promptTokens);
  assert.ok(Buffer.concat(sinkObj.chunks).equals(prettyRef));

  // Large (>1.5 MiB) escape-rich payload exercises 1 MiB chunking and handle-scope recycling.
  const hugeBody = Buffer.from(JSON.stringify({
    model: 'gpt-4o',
    messages: [{ role: 'user', content: 'quoted "line" \\\\ slash\n'.repeat(80000) }],
  }), 'utf8');
  const hugeRef = engFull.analyzeDual(hugeBody, envBuf, { summaryOnly: false, compact: true });
  const hugeChunks = [];
  let maxChunkLen = 0;
  const hugeSummary = engFull.analyzeDualToWriter((chunk) => {
    if (chunk.length > maxChunkLen) maxChunkLen = chunk.length;
    hugeChunks.push(chunk);
  }, hugeBody, envBuf, { summaryOnly: false, compact: true });
  assert.equal(hugeSummary.promptTokens, hugeRef.summary.promptTokens);
  assert.ok(hugeChunks.length >= 2, `expected multi-chunk stream, got ${hugeChunks.length}`);
  assert.ok(maxChunkLen <= 1024 * 1024);
  assert.ok(Buffer.concat(hugeChunks).equals(hugeRef.jsonBytes));

  // Writer validation, receiver tagging, and exact JS exception preservation.
  assert.throws(() => engFull.analyzeToWriter(null, bodyBuf), TypeError);
  assert.throws(() => engFull.analyzeToWriter(123, bodyBuf), TypeError);
  assert.throws(() => engFull.analyzeToWriter({}, bodyBuf), TypeError);
  assert.throws(() => spolia.Engine.prototype.analyzeToWriter.call({}, () => {}), TypeError);
  let abortCalls = 0;
  assert.throws(
    () => engFull.analyzeDualToWriter(() => {
      abortCalls += 1;
      throw new RangeError('node-sink-aborted');
    }, hugeBody, envBuf),
    (err) => err instanceof RangeError && err.message === 'node-sink-aborted',
  );
  assert.equal(abortCalls, 1);

  // Concurrent libuv Promise offloading + adversarial ArrayBuffer.prototype.transfer() detach test.
  const detachable = bodyBuf.buffer.slice(bodyBuf.byteOffset, bodyBuf.byteOffset + bodyBuf.byteLength);
  const detachView = new Uint8Array(detachable);
  const detachPromise = engFull.analyzeDualAsync(detachView, envBuf);
  if (typeof detachable.transfer === 'function') {
    const moved = detachable.transfer();
    assert.equal(detachable.byteLength, 0);
    assert.equal(moved.byteLength, bodyBuf.length);
  }
  const detachRes = await detachPromise;
  assert.equal(detachRes.summary.promptTokens, dual.summary.promptTokens);

  const batch = [];
  for (let i = 0; i < 16; i += 1) {
    const eng = i % 2 === 0 ? engFull : engZh;
    batch.push(i % 3 === 0
      ? eng.analyzeDualAsync(bodyBuf, envBuf, { summaryOnly: true })
      : eng.analyzeHotSummaryAsync(bodyBuf, envBuf));
  }
  const results = await Promise.all(batch);
  for (const res of results) {
    const tokens = res.summary ? res.summary.promptTokens : res.promptTokens;
    assert.equal(tokens, dual.summary.promptTokens);
  }

  const stats = cache.stats();
  assert.ok(stats.hits >= 16, `expected >= 16 cache hits, got ${stats.hits}`);
  assert.ok(stats.entries <= 48);

  // Raw inline PNG binary extraction.
  const pngB64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe';
  const mediaBody = Buffer.from(JSON.stringify({
    model: 'gpt-4o',
    messages: [{
      role: 'user',
      content: [{ type: 'image_url', image_url: { url: `data:image/png;base64,${pngB64}` } }],
    }],
  }), 'utf8');
  const media = engFull.extractMediaBinary(mediaBody, 0);
  assert.equal(media.status, 'ok');
  assert.equal(media.mediaType, 'image');
  assert.equal(media.mimeType, 'image/png');
  assert.ok(Buffer.isBuffer(media.data));
  assert.equal(media.data[0], 0x89);
  assert.equal(media.data[1], 0x50);
  assert.equal(media.data[2], 0x4e);
  assert.equal(media.data[3], 0x47);

  cache.clear();
  assert.equal(cache.size(), 0);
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
        .output()?;
    assert!(
        out.status.success(),
        "node e2e test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}
