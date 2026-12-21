# spolia

[English](README.md) | 简体中文

`spolia` 是一款零 I/O、确定性的 Rust 核心引擎、命令行工具与多语言原生绑定套件（`schema_version = 1`），用于将 LLM API 请求报文拆解为精确的 Token 归因、前缀缓存审计、多模态计费估算、工具调用因果链路、声明式 Agent Harness 切分以及可落地的 Agent Profiler 诊断洞察。

> [!IMPORTANT]
> `crates/spolia` 强制 `#![forbid(unsafe_code)]`，运行时零网络与零磁盘 I/O，内置经 SHA-256 校验的 `o200k_base` BPE 词表（可通过 `default-features = false` 裁剪并回退至 `FallbackTokenizer`），对高达 `256 MiB` 的对抗性报文保持严格 $O(N)$ 线性时间上界。

``` shell
./spolia analyze -i docs/demo/multimodal_request.json --locale zh-CN -o report.html
```

**[在线交互式多模态热力图示例（支持本地拖入 JSON 离线检视）](https://wangweix.github.io/spolia/zh.html)**

<a href="https://wangweix.github.io/spolia/zh.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wangweiX/spolia/main/docs/assets/heatmap-zh-dark.png"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/wangweiX/spolia/main/docs/assets/heatmap-zh-light.png"><img alt="spolia 交互式多模态方块热力图工作台" src="https://raw.githubusercontent.com/wangweiX/spolia/main/docs/assets/heatmap-zh-dark.png"></picture></a>

## 核心能力

| 能力维度 | `spolia` 提供的工程保障 |
| :--- | :--- |
| **多协议线格式原生支持** | 内置免 DOM / 流式解析，原生支持 OpenAI Chat Completions、OpenAI Responses（`/v1/responses`）、Anthropic Messages（`/v1/messages` 与 `cache_control` 断点）、Google Gemini（`generateContent` / `countTokens`）以及 DeepSeek/Qwen 扩展。 |
| **声明式 Agent Harness 拆解** | 内置 8 类可组合模板共 18 条规则与 1:1 工具调用因果链路，自动归因 Claude Code、Codex、OpenCode、Cline、Qwen Code、OpenClaw、LangGraph 等框架的系统提示、技能块、工作区文件与记忆区，支持 JSON 热插拔规则包。 |
| **严格数学守恒与多模态计费** | 采用 `u128` Hamilton 最大余数校准，严格保证 `sum(items) == sum(categories) == prompt_tokens` 与 `sum(cached_tokens) == min(cache_read_tokens, prompt_tokens)`，内置 OpenAI/Claude/Gemini/Qwen-VL/DeepSeek 多模态视觉、音频、视频与 PDF 计费策略。 |
| **跨请求分片 `TokenCache`** | 可选 32 分片 Second-Chance Clock 缓存，按 `(tokenizer_id, byte_len, sha256_128)` 隔离键在 Stage-0 JSON 入口与 Stage-1 分词层共享命中，大幅加速多轮对话固定前缀与重复工具声明。 |
| **Agent Profiler 诊断洞察** | 四大 `insights` 面板（`cache`、`tools`、`redundancy`、`conversation`），精准捕获前缀易变时间戳/UUID、未用 MCP 工具、连续报错工具链、重复读文件与过期思考链。 |
| **交互式 HTML 方块热力图报告** | 零外链、防脚本逃逸的单文件 HTML 报告（`--format html` / `OutputFormat::Html`），由 Schema v1 JSON 流式直出，支持分区面积热力方块图、前缀缓存顺序砖墙、工具因果链路联动检视与 `insights` 点击高亮。 |
| **双轨多语言原生绑定** | 单遍零拷贝流式 JSON 输出器（`schema_version = 1`，与 `serde_json` 逐字节一致）搭配免 `JSON.parse` 的原生 `HotSummary` 摘要，覆盖 Rust、Python（`abi3` wheel）、Node.js（`Node-API v8`）、Go（`cgo` 静态 SDK）与 C11（`spolia.h`）。 |

## 架构管线与执行模式

```mermaid
flowchart LR
    A["原始请求字节 (<= 256 MiB)"] --> B["Stage 0: 流式 JSON 入口与媒体折叠"]
    B --> C["协议探测与零拷贝提取"]
    C --> D["Harness 规则切分与工具因果链路"]
    D --> E["批量并行 BPE + 分片 TokenCache"]
    E --> F["Hamilton u128 校准与缓存归因"]
    F --> G["HotSummary (免解析热路径)"]
    F --> H["Schema v1 JSON + 诊断洞察"]
    B --> I["按 0-based slot 按需解码媒体二进制"]
```

可根据网关延迟与内存预算灵活选择执行模式：

| 模式 | 调用入口 | 保留正文内容 | Stage-6 `insights` | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **`HotSummary`** | `analyze_hot_summary*` | 不保留 | 跳过 | 实时网关计费、配额熔断、Prometheus 指标采集（256 MiB 约 `29 ms`） |
| **`SummaryOnly`** | `detail = "summary_only"` | 不保留（完整保留 `content_hash` 与 `spans[]`） | 完整 4 面板 | 生产可观测流水线与异步审计落库（256 MiB 增量 RSS `< +3 MiB`） |
| **`Full`（流式直出）** | `analyze_to_writer` / `analyze_dual_to_writer` *（Rust / Python / Node / Go / C 全语言）* | 原始请求字节零拷贝直写目标流 | 完整 4 面板 | 向文件/套接字/流对象导出完整 `256 MiB` 报告（增量 RSS 仅 `+1.8–10.6 MiB`） |
| **`Full`（内存驻留）** | `detail = "full"`（`analyze_bytes` / `analyze_dual_bytes`） | 保留正文（可选 `max_content_chars` 截断）与 `<= 2 MiB` 媒体预览 | 完整 4 面板 | 交互式上下文透视面板与深度排障（`analyze_dual_bytes` 单次精确预分配输出缓冲） |

> [!TIP]
> 面对包含上百张 `<= 2 MiB` 内联 Base64 图片的 `256 MiB` 多模态请求，建议网关热路径使用 **`SummaryOnly`** 或 **`HotSummary`** 将引擎增量内存压在 `+3 MiB` 以内；需预览附件原图时，再按 0-based `slot` 调用 `extract_media_binary(body, slot)` 按需流式解码。

## 零编译安装与快速上手

> [!NOTE]
> [`.github/workflows/release.yml`](.github/workflows/release.yml) 产出的预编译发行包在目标机器上**无需安装 Rust 工具链**：Python 轮子面向 PEP 384 **`cp310-abi3`**（通吃 Python 3.10+），Node 包面向 **`Node-API v8`**（通吃 Node.js 18+、Bun、Deno），Go 发行包内嵌跨平台静态库 **`libspolia_ffi.a`**（兼容 Go 1.22+）。

### Rust（`crates/spolia`）

```bash
cargo add spolia
```

```rust
use spolia::{AnalysisInput, BoundedParallelExecutor, Engine, Locale, TokenCache};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::builder()
        .locale(Locale::ZhCn)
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
    let body = br#"{"model":"gpt-4o","messages":[{"role":"system","content":"回答简洁。"},{"role":"user","content":"你好"}]}"#;

    // 单遍零拷贝流式直出完整报告至任意 std::io::Write（亦可用 `analyze_dual_to_compressed_writer` 配合 `CompressionOptions::gzip()` 边流式输出边压缩）
    let summary = engine.analyze_dual_to_writer(std::io::stdout().lock(), &meta, Some(body), None, false)?;
    eprintln!("prompt_tokens={}", summary.prompt_tokens);
    Ok(())
}
```

在 Tokio 等异步运行时中，建议将 `>= 64 KiB` 的报文卸载至 `tokio::task::spawn_blocking`，并通过共享 `BoundedParallelExecutor` 限制进程级并行 BPE 线程数，防止阻塞异步 I/O 事件循环。

### CLI（`crates/spolia-cli`）

可通过 `cargo install spolia-cli` 安装，或直接从 GitHub Releases 下载预编译单二进制压缩包：

```bash
# 以 SummaryOnly 零正文模式分析请求报文并输出紧凑 JSON
spolia analyze \
  --input request.json \
  --model gpt-4o \
  --endpoint /v1/chat/completions \
  --prompt-tokens 1200 \
  --cache-read-tokens 600 \
  --locale zh-CN \
  --summary-only \
  --compact

# 零中间缓冲直接流式输出 gzip 压缩报告落盘（按 .gz 后缀自动识别，或显式指定 --compress gzip|zlib|deflate --compress-level 0..9）
spolia analyze --input request.json --model gpt-4o --compact --output report.json.gz

# 输出离线交互式 HTML 方块热力图报告（按 .html/.htm/.html.gz 自动识别，或显式指定 -f/--format html）
spolia analyze --input request.json --model gpt-4o --locale zh-CN --format html --output report.html

# 按 0-based 槽位提取并解码内联媒体二进制落盘
spolia media --input request.json --slot 0 --output attachment.png
```

### Python（`crates/spolia-py`）

通过 PyPI 或 GitHub Releases 安装 `abi3` 预编译轮子（内置 PEP 561 类型提示，每次分析全程通过 `Python::detach` 释放 GIL）：

```bash
pip install spolia
# 或离线安装 GitHub Releases 产物：pip install spolia-*.whl
```

```python
import json
import spolia

cache = spolia.TokenCache(16_384)
executor = spolia.BoundedParallelExecutor(8)
engine = spolia.Engine(
    '{"locale":"zh-CN","bpe_max_threads":4}',
    token_cache=cache,
    parallel_executor=executor,
)

raw_body = b'{"model":"gpt-4o","messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}]}'
envelope = b'{"request_id":"req-1","model_name":"gpt-4o","context_window":128000}'

dual = engine.analyze_dual(raw_body, envelope, summary_only=True)
print(dual.summary.prompt_tokens, dual.summary.category_map())
report = json.loads(dual.json_bytes)

# 将 256 MiB Full 报告按 <= 1 MiB 块流式直写至二进制文件对象或回调（增量 RSS 从 +519 MiB 降至 +10.6 MiB；可选 `compression="gzip"|"zlib"|"deflate"`）
with open("report.json.gz", "wb") as sink:
    stream_summary = engine.analyze_dual_to_writer(sink, raw_body, envelope, summary_only=False, compression="gzip")

# 原生 asyncio 异步调用（在 FastAPI / 任意 async 函数内直接 await）
dual = await engine.analyze_dual_async(raw_body, envelope, summary_only=True)
print(dual.summary.prompt_tokens, dual.summary.category_map())
report = json.loads(dual.json_bytes)

# 有界背压异步流式直出（<= 4 MiB 缓冲；另提供 `analyze_dual_to_writer_async` 直连 aiofiles 与 asyncio.StreamWriter）
async for chunk in engine.analyze_stream_async(raw_body, envelope, summary_only=False, compression="gzip"):
    ...

# 按槽位按需解码单张图片/音频/视频/PDF 原始字节
media = engine.extract_media_binary(raw_body, slot=0)
```

### Node.js / TypeScript（`crates/spolia-node`）

通过 npm 或 GitHub Releases 通用预编译包安装（自动匹配 `prebuilds/<platform>-<arch>[-<libc>]/spolia_node.node`，零 `node-gyp` 编译、零 `postinstall` 脚本）：

```bash
npm install spolia-node
# 或离线安装 GitHub Releases 产物：npm install ./spolia-node-0.1.0-universal.tgz
```

```ts
import { BoundedParallelExecutor, Engine, TokenCache } from 'spolia-node';

const cache = new TokenCache(16_384);
const executor = new BoundedParallelExecutor(8);
const engine = new Engine({
  configJson: JSON.stringify({ locale: 'zh-CN', bpe_max_threads: 4 }),
  tokenCache: cache,
  parallelExecutor: executor,
});

const body = Buffer.from('{"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}]}');
const envelope = JSON.stringify({ request_id: 'req-1', model_name: 'gpt-4o', context_window: 128000 });

// 通过 libuv 线程池异步卸载 CPU 计算（免疫 ArrayBuffer.prototype.transfer() 悬垂）
const { summary, jsonBytes } = await engine.analyzeDualAsync(body, envelope, { summaryOnly: true });
console.log(summary.promptTokens, summary.categoryMap, jsonBytes.length);

// 非阻塞有界背压异步流式直写（支持 async 回调与 Writable 'drain' 背压，不阻塞事件循环）
const streamed = await engine.analyzeDualToWriterAsync(process.stdout, body, envelope, { summaryOnly: false });
console.error(streamed.promptTokens);

// 或直接获取原生 Node.js Readable 流并启用纯 Rust 流式 gzip 压缩直连 pipeline
import { pipeline } from 'node:stream/promises';
import { createWriteStream } from 'node:fs';
const readable = engine.analyzeStream(body, envelope, { compact: true, compression: 'gzip' });
await pipeline(readable, createWriteStream('report.json.gz'));
const streamSummary = await readable.summaryPromise;
```

### Go（`bindings/go`）

直接通过 `go get` 拉取预编译模块标签 `bindings/go/v<ver>`（内含 `darwin_arm64`、`darwin_amd64`、`linux_amd64`、`linux_arm64`、`windows_amd64` 静态库 `libspolia_ffi.a`，零 Rust 依赖；亦可离线解压 GitHub Releases 中的 `spolia-go-cgo-<ver>.tar.gz`；如需改链系统库，构建时传入 `-tags spolia_system_lib`）：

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

	eng, err := spolia.NewEngineWithConfig([]byte(`{"locale":"zh-CN","bpe_max_threads":4}`), cache, exec)
	if err != nil {
		panic(err)
	}
	defer eng.Close()

	dual, err := eng.AnalyzeDual(rawBody, envelope, true, spolia.DetailSummaryOnly, true)
	if err != nil {
		panic(err)
	}
	fmt.Println(dual.Summary.PromptTokens, dual.Summary.CategoryMap(), len(dual.JSONBytes))

	// 或将 Full JSON（可选原生 gzip/zlib/deflate 压缩）零拷贝流式直写任意 Go io.Writer
	streamSummary, err := eng.AnalyzeDualToCompressedWriter(os.Stdout, rawBody, envelope, true, spolia.DetailFull, true, spolia.GzipCompression())
	if err != nil {
		panic(err)
	}
	fmt.Fprintln(os.Stderr, streamSummary.PromptTokens)
}
```

### C / C++（`crates/spolia-ffi`）

解压 `spolia-c-ffi-<version>-<target>.{tar.gz,zip}`（含 [`include/spolia.h`](crates/spolia-ffi/include/spolia.h) 的 `spolia_engine_analyze_bytes`、`spolia_engine_analyze_compressed_bytes`、`spolia_engine_analyze_to_writer`、`spolia_engine_analyze_to_compressed_writer` 与 `spolia_engine_extract_media_binary`、静态/动态库与 `lib/pkgconfig/spolia-ffi.pc`）：

```bash
PKG_CONFIG_PATH=./spolia-c-ffi-0.1.0-x86_64-unknown-linux-gnu/lib/pkgconfig \
  cc -std=c11 main.c $(pkg-config --cflags --libs spolia-ffi)
```

## 输入与输出契约（`schema_version = 1`）

### `EngineConfig` JSON 配置项（多语言共享）

| 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `locale` | `"en"` | 报告标题与分类文案语言（`"en"` 或 `"zh-CN"`）。 |
| `detail` | `"full"` | 默认解析粒度（`"full"` 或 `"summary_only"`）。 |
| `include_insights` | `true` | 是否启用 Stage-6 Agent Profiler 四大诊断面板。 |
| `max_content_chars` | `null` | `Full` 模式下 `items[].content` 的可选 Unicode 字符截断上限。 |
| `media_url_policy` | `"preserve"` | 外部 HTTP(S) 媒体链接策略（`"preserve"`、`"strip_query"`、`"redact"`）。 |
| `max_body_bytes` | `268435456` | 请求体字节硬上限（`256 MiB`），超限以 $O(1)$ 降级为 `counting_mode = "oversized"`。 |
| `bpe_max_threads` | `8` | 单请求并行 BPE 最大线程数（`1` 表示强制单线程）。 |
| `bpe_global_budget` | `null` | 未注入外部 `BoundedParallelExecutor` 时的进程级并发上限。 |
| `token_cache_capacity` | `0` | 未注入外部 `TokenCache` 时的内置缓存槽位上限。 |
| `without_builtin_harness` | `false` | 停用 18 条内置规则，仅执行外部传入的自定义 `harness_packs`。 |

### 请求信封 `AnalysisInput` 与输出报告 `AnalysisReport`

- **输入信封（`envelope_json`）**：承载 `request_id`、`model_name`、`upstream_model_name`、`request_endpoint`、`capability`、`scope`、`context_window`、`prompt_tokens`、`completion_tokens`、`cache_read_tokens`、`cache_rate` 与厂商原始 `usage` JSON；原始请求体 `body` 字节单独传入，避免二次 JSON 转义。
- **输出报告（`schema_version = 1`）**：
  - `meta`：`request_id`、`model_name`、`counting_mode`、`protocol`、`tokenizer`、`detected_harnesses`、`calibration_factor`。
  - `request_config`：跨协议归一化的采样参数、思考预算、工具选择与提示词缓存控制字段。
  - `summary`：`prompt_tokens`、`completion_tokens`、`remaining_tokens`、`window_usage_rate`、`health_status`、`cache_read_tokens`、`cache_write_tokens`、`new_input_tokens`、`cache_hit_rate`、`reasoning_tokens`。
  - `categories`：固定 7 分类聚合桶（`system`、`tool`、`skill`、`file`、`tool_call`、`tool_result`、`message`）。
  - `items`：按序排列的上下文条目，含 `token_offset`、`text_tokens`/`media_tokens`、`cached_tokens`、16 位十六进制 `content_hash`、`rule_id`、`harness`、`origin_role`、`is_error`、`media[]` 与子块 `spans[]`。
  - `insights`：`cache`、`tools`、`redundancy`、`conversation` 四大诊断面板（停用或降级时为 `null`）。

## 256 MiB 性能与内存基准

在 16 线程 macOS 主机上以 `--release` 实测（`rustc 1.100.1`，`o200k_base` 词表）：

| 基准负载 | 报文体积 | 模式 / 线程 | 耗时 | 吞吐 | 引擎增量 RSS |
| :--- | ---: | :--- | ---: | ---: | ---: |
| Rust 纯 BPE 分词（`o200k_base`） | 255.17 MiB | 1 / 4 / 8 线程 | 789.4 / 235.7 / **142.9 ms** | **1,786 MiB/s** | — |
| Rust 文本/代码摘要解剖（`analyze_summary_bytes`） | 255.17 MiB | 1 / 4 / 8 线程 | 1451.7 / 415.9 / **223.6 ms** | **1,141 MiB/s** | **`+3.9 MiB`** |
| Rust 文本/代码全解剖（`analyze_bytes`） | 255.17 MiB | 1 / 4 / 8 线程 | 1558.9 / 495.7 / **297.9 ms** | **857 MiB/s** | `+256.2 MiB`（保留正文） |
| Rust 文本/代码全量流式输出（`analyze_to_writer`） | 255.17 MiB | 8 线程（`compact`） | **289.4 ms** *(较 `serde_json` 提速 2.1×)* | **882 MiB/s** | **`+1.8 MiB`** |
| Rust 多模态全解剖（64×4 MiB 附件） | 255.48 MiB | 8 线程 | **28.8 ms** | **8,858 MiB/s** | — |
| Rust 多模态摘要解剖（134×1.4 MiB，`<= 2 MiB`） | 255.60 MiB | 8 线程 | **28.9 ms** | **8,845 MiB/s** | **`+0.3 MiB`** |
| Rust 多模态全量流式输出（134×1.4 MiB，`<= 2 MiB`） | 255.60 MiB | `analyze_to_writer` / `analyze_dual_bytes` | **43.6 / 106.8 ms** *(10.6× / 4.3×)* | **2,394–5,857 MiB/s** | **`+6.7 MiB`** / `+263.3 MiB` |
| Python `abi3` 多模态（64×4 MiB，单张 `> 2 MiB`） | 255.48 MiB | `HotSummary` / `SummaryOnly` / `Full` / `Full Stream` | **33.4 / 34.3 / 33.9 / 33.7 ms** | **7,448–7,643 MiB/s** | **`<= +2.1 MiB`** |
| Python `abi3` 多模态（134×1.4 MiB，单张 `<= 2 MiB`） | 255.60 MiB | `HotSummary` / `SummaryOnly` / `Full` | **31.8 / 31.3 / 168.5 ms** | **1,517–8,166 MiB/s** | **`<= +3.0 MiB`** / `+519.1 MiB` |
| Python `abi3` 多模态全量流式输出（134×1.4 MiB） | 255.60 MiB | `analyze_dual_to_writer`（`1 MiB` 分块） | **68.8 ms** *(较 `analyze_dual` 提速 2.45×)* | **3,715 MiB/s** | **`+10.6 MiB`** *(峰值 RSS 降 98.0%)* |
| Python `abi3` 单槽位解码（`slot = 0` / `63`） | 255.48 MiB | 流式早停扫描 | **62.7 / 154.8 ms** | **1,651–4,077 MiB/s** | 有界常量 |

## 跨平台不可变发布矩阵与本地开发

发布流程采用严格**语义化标签驱动与不可变校验**（[`.github/workflows/release.yml`](.github/workflows/release.yml)），并由 [`.github/workflows/publish.yml`](.github/workflows/publish.yml) 自动分发至多语言官方仓库：`preflight-release` 在编译前校验 `vX.Y.Z` 标签与全仓清单一致并拦截对已发布版本的二次覆盖，`publish-release` 审计全部 35 个产物并自检 `SHA256SUMS.txt`（`overwrite_files: false`），随后 `publish.yml` 复验同一份 `SHA256SUMS.txt` 并通过 OIDC Trusted Publishing 无密钥发布至 PyPI、npm（含 `--provenance`）、crates.io（`spolia` 与 `spolia-cli`）及 Go 预编译模块标签（`bindings/go/vX.Y.Z`）：

```bash
# 1. 原子同步 Cargo.toml、子 crate 依赖、pyproject.toml 与 package.json 版本号
python3 scripts/release_version.py --set 0.1.0

# 2. 校验版本与标签一致，提交后推送带注释的语义化标签触发发布
python3 scripts/release_version.py --check v0.1.0
git tag -a v0.1.0 -m "spolia v0.1.0"
git push origin main v0.1.0
```

面向 Linux（`x86_64`/`aarch64`，`glibc 2.28` 与 `musl`）、macOS（`arm64`/`x86_64`）与 Windows（`x86_64`/`arm64`）产出的零编译发行包：

- **Python**：8 平台 `spolia-*-cp310-abi3-*.whl` 与源码包 `sdist`（干净 venv 实装冒烟验证）
- **Node.js**：通用包 `spolia-node-<ver>-universal.tgz` 与 8 平台预编译包（独立目录 `npm install` 冒烟验证）
- **Go**：`spolia-go-cgo-<ver>.tar.gz` 含 5 平台静态库（三 OS 无 Rust 环境实跑 `go test` 验证）
- **C / C++ 与 CLI**：8 平台 `spolia-c-ffi-<ver>-<target>.{tar.gz,zip}`、8 平台 `spolia-cli-<ver>-<target>.{tar.gz,zip}` 与 `SHA256SUMS.txt`

### 本地构建与验证

依赖 Rust 稳定版工具链（见 `rust-toolchain.toml`，Edition 2024，`rust-version = "1.100.1"`）：

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy -p spolia --lib --no-default-features -- -D warnings
cargo test -p spolia --lib --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
cargo build --workspace --lib && cargo test --workspace

# 运行 Release 吞吐与 256 MiB 多线程缩放基准
cargo run --release -p spolia --example bench_throughput --offline
```

## 参与贡献、安全披露与开源许可

- **参与贡献**：请参阅 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) 了解架构不变量、社区行为准则、多语言同步规范与本地 7 项验证门禁。
- **安全披露**：如发现内存安全、FFI/N-API 健全性或算法复杂度 DoS 漏洞，请按 [SECURITY.md](SECURITY.md) 通过私密通道披露。
- **开源许可**：采用 [MIT](LICENSE-MIT) 与 [Apache-2.0](LICENSE-APACHE) 双许可协议，第三方声明见 [NOTICE](NOTICE)。
