# spolia-node (Node.js / TypeScript)

Zero-I/O LLM request context anatomy, token calibration, prefix-cache attribution, multimodal pricing, and Agent Profiler diagnostics engine (`schema_version = 1`), shipped as a zero-dependency Node-API v8 (`Node 18+`, Bun, Deno) prebuilt native addon.

## Installation

Install from npm or the universal zero-compile prebuild tarball from GitHub Releases (no Rust compiler, no `node-gyp`, no `postinstall` script):

```bash
npm install spolia-node
# or offline from GitHub Releases: npm install ./spolia-node-0.1.0-universal.tgz
```

## Quickstart

```js
const { Engine, TokenCache, BoundedParallelExecutor } = require('spolia-node');

const cache = new TokenCache(16_384);
const executor = new BoundedParallelExecutor(8);
const engine = new Engine({
  configJson: JSON.stringify({ locale: 'en', bpe_max_threads: 2 }),
  tokenCache: cache,
  parallelExecutor: executor,
});

const rawBody = Buffer.from(JSON.stringify({
  model: 'gpt-4o',
  messages: [{ role: 'user', content: 'Hello from Node' }],
}));
const envelope = JSON.stringify({ request_id: 'req-1', model_name: 'gpt-4o' });

const { summary, jsonBytes } = await engine.analyzeDualAsync(rawBody, envelope, { summaryOnly: true });
console.log(summary.promptTokens, summary.categoryMap, jsonBytes.length);

// Non-blocking bounded-backpressure async streaming (supports async callbacks & Writable 'drain')
const streamed = await engine.analyzeDualToWriterAsync(process.stdout, rawBody, envelope, { summaryOnly: false });
console.error(streamed.promptTokens);

// Or pipe a first-class Node.js Readable with native pure-Rust gzip streaming compression
const fs = require('node:fs');
const { pipeline } = require('node:stream/promises');
const readable = engine.analyzeStream(rawBody, envelope, { compact: true, compression: 'gzip' });
await pipeline(readable, fs.createWriteStream('report.json.gz'));
const streamSummary = await readable.summaryPromise;
```
