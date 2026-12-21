# spolia

English | [简体中文](README.zh-CN.md)

`spolia` is a zero-I/O, deterministic Rust engine, CLI, and multi-language native binding suite (`schema_version = 1`) for dissecting LLM API requests into exact token attribution, prefix-cache auditing, multimodal pricing, causal tool-call linkage, declarative agent-harness decomposition, and actionable Agent Profiler diagnostics.

> [!IMPORTANT]
> `crates/spolia` is `#![forbid(unsafe_code)]`, performs zero network or filesystem I/O at runtime, embeds a SHA-256-verified `o200k_base` BPE vocabulary (opt-out via `default-features = false`), and guarantees $O(N)$ linear-time bounds on adversarial inputs up to `256 MiB`.

``` shell
./spolia analyze -i docs/demo/multimodal_request.json --locale zh-CN -o report.html
```

**[Live Interactive Multimodal Demo & Offline JSON Viewer](https://wangweix.github.io/spolia/zh.html)**

<a href="https://wangweix.github.io/spolia/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wangweiX/spolia/main/docs/assets/heatmap-en-dark.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/wangweiX/spolia/main/docs/assets/heatmap-en-light.png"><img alt="spolia Interactive Multimodal Block-Heatmap Workbench" src="https://raw.githubusercontent.com/wangweiX/spolia/main/docs/assets/heatmap-en-dark.png"></picture></a>

## Key Capabilities

| Capability | What `spolia` Delivers |
| :--- | :--- |
| **Multi-Protocol Wire Coverage** | Native zero-DOM / streaming support for OpenAI Chat Completions, OpenAI Responses (`/v1/responses`), Anthropic Messages (`/v1/messages` + `cache_control` breakpoints), and Google Gemini (`generateContent` / `countTokens`), plus DeepSeek/Qwen extensions. |
| **Declarative Agent-Harness Attribution** | 18 built-in rules across 8 composable templates decompose system instructions, skills, workspace files, memory blocks, and causal 1:1 tool call/result chains across Claude Code, Codex, OpenCode, Cline, Qwen Code, OpenClaw, LangGraph, and custom JSON packs. |
| **Mathematical Token Conservation** | `u128` Hamilton largest-remainder calibration guarantees `sum(items) == sum(categories) == prompt_tokens` and `sum(cached_tokens) == min(cache_read_tokens, prompt_tokens)`, alongside OpenAI/Claude/Gemini/Qwen-VL/DeepSeek multimodal pricing. |
| **Cross-Request `TokenCache`** | Opt-in 32-shard Second-Chance Clock cache keyed by `(tokenizer_id, byte_len, sha256_128)` accelerates repeated system prompts, tool catalogs, and multi-turn histories across Stage-0 JSON ingress and Stage-1 tokenization. |
| **Agent Profiler `insights`** | Four diagnostic panels (`cache`, `tools`, `redundancy`, `conversation`) detect volatile prefix timestamps/UUIDs, unused MCP tools, consecutive tool error streaks, duplicate file reads, and stale reasoning blocks. |
| **Interactive HTML Block Heatmap** | Zero-network, XSS-safe single-file HTML report (`--format html` / `OutputFormat::Html`) streamed straight from Schema v1 JSON with squarified region treemap, chronological prefix-cache wafer, causal tool-call inspector, and clickable `insights` cross-highlighting. |
| **Dual-Track Multi-Language Bindings** | Single-pass zero-copy streaming JSON emitter (`schema_version = 1`, bit-for-bit `serde_json` parity) paired with zero-`JSON.parse` native `HotSummary` structs across Rust, Python (`abi3` wheel), Node.js (`Node-API v8`), Go (`cgo` static SDK), and C11 (`spolia.h`). |

## Architecture & Execution Modes

```mermaid
flowchart LR
    A["Raw Wire Bytes (<= 256 MiB)"] --> B["Stage 0: Streaming JSON Ingress & Media Elision"]
    B --> C["Protocol Detection & Extraction"]
    C --> D["Harness Rules & Causal Tool Linkage"]
    D --> E["Batched BPE + Sharded TokenCache"]
    E --> F["Hamilton u128 Calibration & Cache Attribution"]
    F --> G["HotSummary (Zero-Parse)"]
    F --> H["Schema v1 JSON + Insights"]
    B --> I["Slot-Indexed Media Binary Decode"]
```

Choose the execution mode that matches your gateway latency and memory budget:

| Mode | API Entry | Retained Bodies | Stage-6 `insights` | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`HotSummary`** | `analyze_hot_summary*` | None | Skipped | Real-time gateway billing, quota checks, Prometheus metrics (`~29 ms` on 256 MiB) |
| **`SummaryOnly`** | `detail = "summary_only"` | None (exact `content_hash` & `spans[]` kept) | Full 4 panels | Production observability & async audit logs (`< +3 MiB` RSS overhead on 256 MiB) |
| **`Full` (Streaming)** | `analyze_to_writer` / `analyze_dual_to_writer` *(Rust, Python, Node, Go, C)* | Streamed zero-copy directly from raw request bytes | Full 4 panels | Exporting full `256 MiB` reports directly to files/sockets/streams (`+1.8–10.6 MiB` RSS overhead) |
| **`Full` (In-Memory)** | `detail = "full"` (`analyze_bytes` / `analyze_dual_bytes`) | Full text (or `max_content_chars` excerpt) + `<= 2 MiB` media previews | Full 4 panels | Interactive context inspector UIs and deep debugging (`analyze_dual_bytes` pre-sizes 1x output buffer) |

> [!TIP]
> On `256 MiB` multimodal payloads carrying dozens of `<= 2 MiB` inline Base64 images, run **`SummaryOnly`** or **`HotSummary`** on the request hot path to stay below `+3 MiB` engine RSS delta, and decode individual attachments on demand via `extract_media_binary(body, slot)` using their 0-based `slot` index.

## Installation & Quickstart

> [!NOTE]
> Prebuilt artifacts published by [`.github/workflows/release.yml`](.github/workflows/release.yml) require **zero Rust compilation** on target machines: Python wheels target PEP 384 **`cp310-abi3`** (Python 3.10+), Node packages target **`Node-API v8`** (Node.js 18+, Bun, Deno), and Go bundles ship static **`libspolia_ffi.a`** archives for Go 1.22+.

### Rust (`crates/spolia`)

```bash
cargo add spolia
```

```rust
use std::sync::Arc;
use spolia::{AnalysisInput, BoundedParallelExecutor, Engine, Locale, TokenCache};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::builder()
        .locale(Locale::En)
        .bpe_max_threads(4)
        .parallel_executor(BoundedParallelExecutor::shared(8))
        .token_cache(TokenCache::shared(16_384))
        .build()?;

    let meta = AnalysisInput {
        request_id: "req-demo".into(),
        model_name: "gpt-4o".into(),
        request_endpoint: Some("/v1/chat/completions".into()),
        context_window: Some(128_000),
        prompt_tokens: Some(120),
        cache_read_tokens: Some(60),
        ..AnalysisInput::default()
    };
    let body = br#"{"model":"gpt-4o","messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}]}"#;

    // Zero-copy Full streaming directly to any std::io::Write (or `analyze_dual_to_compressed_writer` with `CompressionOptions::gzip()`)
    let summary = engine.analyze_dual_to_writer(std::io::stdout().lock(), &meta, Some(body), None, false)?;
    eprintln!("prompt_tokens={}", summary.prompt_tokens);
    Ok(())
}
```

Inside async runtimes such as Tokio, offload payloads `>= 64 KiB` via `tokio::task::spawn_blocking` and share a single `BoundedParallelExecutor` across tenants to prevent CPU-bound BPE work from starving reactor threads.

### CLI (`crates/spolia-cli`)

Install via `cargo install spolia-cli` or download a prebuilt binary archive from GitHub Releases:

```bash
# Analyze a request payload with SummaryOnly zero-content telemetry
spolia analyze \
  --input request.json \
  --model gpt-4o \
  --endpoint /v1/chat/completions \
  --prompt-tokens 1200 \
  --cache-read-tokens 600 \
  --summary-only \
  --compact

# Stream gzip-compressed Full JSON directly to disk (auto-detected from .gz, or pass --compress gzip|zlib|deflate --compress-level 0..9)
spolia analyze --input request.json --model gpt-4o --compact --output report.json.gz

# Render a self-contained offline interactive HTML block-heatmap report (auto-detected from .html/.htm/.html.gz, or pass -f/--format html)
spolia analyze --input request.json --model gpt-4o --format html --output report.html

# Extract inline media attachment at 0-based slot 0 directly to disk
spolia media --input request.json --slot 0 --output attachment.png
```

### Python (`crates/spolia-py`)

Install prebuilt `abi3` wheels from PyPI or GitHub Releases (PEP 561 typed, full GIL release via `Python::detach`):

```bash
pip install spolia
# or offline from GitHub Releases: pip install spolia-*.whl
```

```python
import json
import spolia

cache = spolia.TokenCache(16_384)
executor = spolia.BoundedParallelExecutor(8)
engine = spolia.Engine(
    '{"locale":"en","bpe_max_threads":4}',
    token_cache=cache,
    parallel_executor=executor,
)

raw_body = b'{"model":"gpt-4o","messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}]}'
envelope = b'{"request_id":"req-1","model_name":"gpt-4o","context_window":128000}'

dual = engine.analyze_dual(raw_body, envelope, summary_only=True)
print(dual.summary.prompt_tokens, dual.summary.category_map())
report = json.loads(dual.json_bytes)

# Stream a Full 256 MiB report directly into any binary file object / callable (+10.6 MiB RSS vs +519 MiB in-memory; supports `compression="gzip"|"zlib"|"deflate"`)
with open("report.json.gz", "wb") as sink:
    stream_summary = engine.analyze_dual_to_writer(sink, raw_body, envelope, summary_only=False, compression="gzip")

# Async (inside any FastAPI / asyncio coroutine)
dual = await engine.analyze_dual_async(raw_body, envelope, summary_only=True)
print(dual.summary.prompt_tokens, dual.summary.category_map())
report = json.loads(dual.json_bytes)

# Bounded-backpressure async streaming (<= 4 MiB buffer; also supports `analyze_dual_to_writer_async` for aiofiles / asyncio.StreamWriter)
async for chunk in engine.analyze_stream_async(raw_body, envelope, summary_only=False, compression="gzip"):
    ...

# Decode a specific inline image/audio/video/PDF attachment on demand
media = engine.extract_media_binary(raw_body, slot=0)
```

### Node.js / TypeScript (`crates/spolia-node`)

Install from npm or the universal zero-compile tarball from GitHub Releases (auto-resolves `prebuilds/<platform>-<arch>[-<libc>]/spolia_node.node`, zero `node-gyp`, zero `postinstall` scripts):

```bash
npm install spolia-node
# or offline from GitHub Releases: npm install ./spolia-node-0.1.0-universal.tgz
```

```ts
import { BoundedParallelExecutor, Engine, TokenCache } from 'spolia-node';

const cache = new TokenCache(16_384);
const executor = new BoundedParallelExecutor(8);
const engine = new Engine({
  configJson: JSON.stringify({ locale: 'en', bpe_max_threads: 4 }),
  tokenCache: cache,
  parallelExecutor: executor,
});

const body = Buffer.from('{"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}]}');
const envelope = JSON.stringify({ request_id: 'req-1', model_name: 'gpt-4o', context_window: 128000 });

// Offload CPU work onto libuv worker pool (immune to ArrayBuffer.prototype.transfer())
const { summary, jsonBytes } = await engine.analyzeDualAsync(body, envelope, { summaryOnly: true });
console.log(summary.promptTokens, summary.categoryMap, jsonBytes.length);

// Stream Full JSON in <= 1 MiB handle-scoped Buffer chunks synchronously or asynchronously with backpressure
const streamed = await engine.analyzeDualToWriterAsync(process.stdout, body, envelope, { summaryOnly: false });
console.error(streamed.promptTokens);

// Or pipe a first-class Node.js Readable with native pure-Rust gzip streaming compression
import { pipeline } from 'node:stream/promises';
import { createWriteStream } from 'node:fs';
const readable = engine.analyzeStream(body, envelope, { compact: true, compression: 'gzip' });
await pipeline(readable, createWriteStream('report.json.gz'));
const streamSummary = await readable.summaryPromise;
```

### Go (`bindings/go`)

Install directly via `go get` using the prebuilt module tag `bindings/go/v<ver>` (bundles static `libspolia_ffi.a` for `darwin_arm64`, `darwin_amd64`, `linux_amd64`, `linux_arm64`, `windows_amd64`; or unpack `spolia-go-cgo-<ver>.tar.gz` from GitHub Releases; pass `-tags spolia_system_lib` to link a system `-lspolia_ffi` instead):

```bash
go get github.com/wangweiX/spolia/bindings/go@v0.1.0
```

```go
package main

import (
	"fmt"
	"os"
	spolia "github.com/wangweiX/spolia/bindings/go"
)

func main() {
	cache := spolia.NewTokenCache(16384)
	defer cache.Close()
	exec := spolia.NewExecutor(8)
	defer exec.Close()

	eng, err := spolia.NewEngineWithConfig([]byte(`{"locale":"en","bpe_max_threads":4}`), cache, exec)
	if err != nil {
		panic(err)
	}
	defer eng.Close()

	dual, err := eng.AnalyzeDual(rawBody, envelope, true, spolia.DetailSummaryOnly, true)
	if err != nil {
		panic(err)
	}
	fmt.Println(dual.Summary.PromptTokens, dual.Summary.CategoryMap(), len(dual.JSONBytes))

	// Or stream Full JSON (optionally gzip/zlib/deflate compressed) directly into any Go io.Writer
	streamSummary, err := eng.AnalyzeDualToCompressedWriter(os.Stdout, rawBody, envelope, true, spolia.DetailFull, true, spolia.GzipCompression())
	if err != nil {
		panic(err)
	}
	fmt.Fprintln(os.Stderr, streamSummary.PromptTokens)
}
```

### C / C++ (`crates/spolia-ffi`)

Unpack `spolia-c-ffi-<version>-<target>.{tar.gz,zip}` containing [`include/spolia.h`](crates/spolia-ffi/include/spolia.h) (`spolia_engine_analyze_bytes`, `spolia_engine_analyze_compressed_bytes`, `spolia_engine_analyze_to_writer`, `spolia_engine_analyze_to_compressed_writer`, `spolia_engine_extract_media_binary`), static/shared libraries, and `lib/pkgconfig/spolia-ffi.pc`:

```bash
PKG_CONFIG_PATH=./spolia-c-ffi-0.1.0-x86_64-unknown-linux-gnu/lib/pkgconfig \
  cc -std=c11 main.c $(pkg-config --cflags --libs spolia-ffi)
```

## Input & Output Contracts (`schema_version = 1`)

### `EngineConfig` JSON (Shared Across Bindings)

| Field | Default | Description |
| :--- | :--- | :--- |
| `locale` | `"en"` | Output language (`"en"` or `"zh-CN"`). |
| `detail` | `"full"` | Default analysis detail (`"full"` or `"summary_only"`). |
| `include_insights` | `true` | Enable Stage-6 Agent Profiler diagnostic panels. |
| `max_content_chars` | `null` | Optional Unicode char truncation cap for `items[].content` in `Full` mode. |
| `media_url_policy` | `"preserve"` | External HTTP(S) media URL handling (`"preserve"`, `"strip_query"`, `"redact"`). |
| `max_body_bytes` | `268435456` | Hard body limit (`256 MiB`); larger payloads degrade in $O(1)$ to `counting_mode = "oversized"`. |
| `bpe_max_threads` | `8` | Per-request BPE worker thread cap (`1` = single-threaded). |
| `bpe_global_budget` | `null` | Process-wide helper thread cap when no external `BoundedParallelExecutor` is injected. |
| `token_cache_capacity` | `0` | Internal `TokenCache` capacity when no shared `TokenCache` handle is injected. |
| `without_builtin_harness` | `false` | Disable the 18 built-in harness rules when supplying purely custom `harness_packs`. |

### `AnalysisInput` Envelope & `AnalysisReport` Top-Level Sections

- **Input Envelope (`envelope_json`)**: Accepts `request_id`, `model_name`, `upstream_model_name`, `request_endpoint`, `capability`, `scope`, `context_window`, `prompt_tokens`, `completion_tokens`, `cache_read_tokens`, `cache_rate`, and raw vendor `usage` JSON. Raw `body` bytes are passed separately to avoid double JSON escaping.
- **Output Report (`schema_version = 1`)**:
  - `meta`: `request_id`, `model_name`, `counting_mode`, `protocol`, `tokenizer`, `detected_harnesses`, `calibration_factor`.
  - `request_config`: Cross-protocol normalized generation, thinking/reasoning, tool choice, and prompt-cache parameters.
  - `summary`: `prompt_tokens`, `completion_tokens`, `remaining_tokens`, `window_usage_rate`, `health_status`, `cache_read_tokens`, `cache_write_tokens`, `new_input_tokens`, `cache_hit_rate`, `reasoning_tokens`.
  - `categories`: Fixed 7-bucket breakdown (`system`, `tool`, `skill`, `file`, `tool_call`, `tool_result`, `message`).
  - `items`: Ordered context items with `token_offset`, `text_tokens`/`media_tokens`, `cached_tokens`, 16-hex `content_hash`, `rule_id`, `harness`, `origin_role`, `is_error`, `media[]`, and sub-chunk `spans[]`.
  - `insights`: Diagnostic `cache`, `tools`, `redundancy`, and `conversation` panels (`null` when disabled or degraded).

## Performance & Memory (256 MiB Workloads)

Measured in `--release` on a 16-thread macOS host (`rustc 1.100.1`, `o200k_base`):

| Workload | Payload | Mode / Threads | Latency | Throughput | Engine RSS Delta |
| :--- | ---: | :--- | ---: | ---: | ---: |
| Rust Pure BPE (`o200k_base`) | 255.17 MiB | 1 / 4 / 8 threads | 789.4 / 235.7 / **142.9 ms** | **1,786 MiB/s** | — |
| Rust Text/Code SummaryOnly (`analyze_summary_bytes`) | 255.17 MiB | 1 / 4 / 8 threads | 1451.7 / 415.9 / **223.6 ms** | **1,141 MiB/s** | **`+3.9 MiB`** |
| Rust Text/Code Full Anatomy (`analyze_bytes`) | 255.17 MiB | 1 / 4 / 8 threads | 1558.9 / 495.7 / **297.9 ms** | **857 MiB/s** | `+256.2 MiB` (retained body) |
| Rust Text/Code Full Streaming (`analyze_to_writer`) | 255.17 MiB | 8 threads (`compact`) | **289.4 ms** *(2.1× vs `serde_json`)* | **882 MiB/s** | **`+1.8 MiB`** |
| Rust Multimodal Anatomy (64×4 MiB media) | 255.48 MiB | 8 threads | **28.8 ms** | **8,858 MiB/s** | — |
| Rust Multimodal SummaryOnly (134×1.4 MiB `<= 2 MiB`) | 255.60 MiB | 8 threads | **28.9 ms** | **8,845 MiB/s** | **`+0.3 MiB`** |
| Rust Multimodal Full Streaming (134×1.4 MiB `<= 2 MiB`) | 255.60 MiB | `analyze_to_writer` / `analyze_dual_bytes` | **43.6 / 106.8 ms** *(10.6× / 4.3×)* | **2,394–5,857 MiB/s** | **`+6.7 MiB`** / `+263.3 MiB` |
| Python `abi3` Multimodal (64×4 MiB `> 2 MiB`) | 255.48 MiB | `HotSummary` / `SummaryOnly` / `Full` / `Full Stream` | **33.4 / 34.3 / 33.9 / 33.7 ms** | **7,448–7,643 MiB/s** | **`<= +2.1 MiB`** |
| Python `abi3` Multimodal (134×1.4 MiB `<= 2 MiB`) | 255.60 MiB | `HotSummary` / `SummaryOnly` / `Full` | **31.8 / 31.3 / 168.5 ms** | **1,517–8,166 MiB/s** | **`<= +3.0 MiB`** / `+519.1 MiB` |
| Python `abi3` Multimodal Full Stream (134×1.4 MiB) | 255.60 MiB | `analyze_dual_to_writer` (`1 MiB` chunks) | **68.8 ms** *(2.45× vs `analyze_dual`)* | **3,715 MiB/s** | **`+10.6 MiB`** *(−98.0% RSS)* |
| Python `abi3` Slot Extract (`slot = 0` / `63`) | 255.48 MiB | Early-stop streaming | **62.7 / 154.8 ms** | **1,651–4,077 MiB/s** | Bounded |

## Cross-Platform Release Matrix & Development

Releases are strictly **SemVer-tag driven and immutable** via [`.github/workflows/release.yml`](.github/workflows/release.yml) and distributed automatically across registries via [`.github/workflows/publish.yml`](.github/workflows/publish.yml): `preflight-release` rejects any tag that disagrees with workspace manifests or targets an already-published release, `publish-release` audits all 35 cross-platform packages plus self-verified `SHA256SUMS.txt` (`overwrite_files: false`), and `publish.yml` re-verifies those exact SHA-256 digests before publishing via OIDC Trusted Publishing to PyPI, npm (`--provenance`), crates.io (`spolia` + `spolia-cli`), and Go (`bindings/go/vX.Y.Z` prebuilt tag):

```bash
# 1. Atomically bump Cargo.toml, sub-crate deps, pyproject.toml, and package.json
python3 scripts/release_version.py --set 0.1.0

# 2. Verify workspace parity & commit, then push an annotated SemVer tag
python3 scripts/release_version.py --check v0.1.0
git tag -a v0.1.0 -m "spolia v0.1.0"
git push origin main v0.1.0
```

Artifacts produced across Linux (`x86_64`/`aarch64`, `glibc 2.28` & `musl`), macOS (`arm64`/`x86_64`), and Windows (`x86_64`/`arm64`):

- **Python**: 8 `spolia-*-cp310-abi3-*.whl` wheels + `sdist` (clean-venv smoke tested)
- **Node.js**: `spolia-node-<ver>-universal.tgz` + 8 per-platform tarballs (clean `npm install` smoke tested)
- **Go**: `spolia-go-cgo-<ver>.tar.gz` with 5 prebuilt static archives (Rust-free `go test` smoke tested on Linux/macOS/Windows)
- **C / C++ & CLI**: 8 `spolia-c-ffi-<ver>-<target>.{tar.gz,zip}` and 8 `spolia-cli-<ver>-<target>.{tar.gz,zip}` archives + `SHA256SUMS.txt`

### Local Verification

Requires Rust stable (`rust-toolchain.toml`, Edition 2024, `rust-version = "1.100.1"`):

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy -p spolia --lib --no-default-features -- -D warnings
cargo test -p spolia --lib --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
cargo build --workspace --lib && cargo test --workspace

# Run release throughput & 256 MiB thread-scaling benchmark
cargo run --release -p spolia --example bench_throughput --offline
```

## Contributing, Security & License

- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for workspace invariants, polyglot sync rules, community standards, and required local verification gates.
- **Security**: Report suspected memory-safety, FFI/N-API soundness, or algorithmic DoS vulnerabilities privately per [SECURITY.md](SECURITY.md).
- **License**: Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option; see [NOTICE](NOTICE) for third-party attributions.
