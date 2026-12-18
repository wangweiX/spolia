# spolia (Python)

Zero-I/O, GIL-detached LLM request context anatomy, token calibration, prefix-cache attribution, multimodal pricing, and Agent Profiler diagnostics engine (`schema_version = 1`), built as a `#![forbid(unsafe_code)]` PyO3 `abi3-py310` native extension.

## Installation

Install prebuilt `abi3` wheels from PyPI or GitHub Releases (Python 3.10+, zero Rust compiler required):

```bash
pip install spolia
# or offline from GitHub Releases: pip install spolia-*.whl
```

## Quickstart

```python
import json
import spolia

cache = spolia.TokenCache(16_384)
executor = spolia.BoundedParallelExecutor(8)
engine = spolia.Engine(
    '{"locale":"en","bpe_max_threads":2}',
    token_cache=cache,
    parallel_executor=executor,
)

raw_body = b'{"model":"gpt-4o","messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}]}'
envelope = b'{"request_id":"req-1","model_name":"gpt-4o","context_window":128000}'

# Synchronous GIL-detached analysis
dual = engine.analyze_dual(raw_body, envelope, summary_only=True)
print(dual.summary.prompt_tokens, dual.summary.category_map())
report = json.loads(dual.json_bytes)

# Async (inside any FastAPI / asyncio coroutine)
dual = await engine.analyze_dual_async(raw_body, envelope, summary_only=True)
print(dual.summary.prompt_tokens, dual.summary.category_map())
report = json.loads(dual.json_bytes)

# Stream large Full reports directly into any binary file object or callable (`<= 1 MiB` chunks, optional `compression="gzip"|"zlib"|"deflate"`)
with open("report.json.gz", "wb") as sink:
    summary = engine.analyze_dual_to_writer(sink, raw_body, envelope, summary_only=False, compression="gzip")

# Bounded-backpressure async streaming (<= 4 MiB buffer; plug into FastAPI StreamingResponse, or use `analyze_dual_to_writer_async` for aiofiles / asyncio.StreamWriter)
async for chunk in engine.analyze_stream_async(raw_body, envelope, summary_only=False, compression="gzip"):
    ...
```
