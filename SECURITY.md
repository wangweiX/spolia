# Security Policy

## Supported Versions

`spolia` follows SemVer (`vX.Y.Z`) with immutable tag-driven releases. Security fixes are released on the latest minor version line:

| Version | Supported | Distribution Integrity |
| :--- | :--- | :--- |
| `0.1.x` | Yes | `SHA256SUMS.txt` on GitHub Releases, PyPI PEP 740 attestations, npm SLSA provenance |
| `< 0.1.0` | No | — |

## Security Scope & Threat Model

`crates/spolia` is `#![forbid(unsafe_code)]`, performs zero network or filesystem I/O at runtime, and is designed to parse untrusted LLM API wire payloads up to `256 MiB` in bounded memory and $O(N)$ linear time.

The following classes of issues are explicitly **in scope**:

- **Memory Safety & FFI/ABI Soundness**: Undefined behavior, use-after-free, buffer over-reads/over-writes, handle-table leaks, or panics crossing FFI/N-API boundaries in `crates/spolia-ffi` (C11/C++17), `bindings/go` (`cgo`), `crates/spolia-node` (Node-API v8), or `crates/spolia-py` (PyO3 `abi3`).
- **Algorithmic Complexity & Resource Exhaustion (DoS)**: Crafted JSON, Base64, Unicode, or agent-harness inputs that trigger super-linear CPU time (ReDoS, quadratic scanning) or unbounded memory growth exceeding the `<= 256 MiB` / bounded-streaming guarantees.
- **Accounting & Attribution Integrity**: Adversarial wire payloads that violate `spolia`'s mathematical conservation invariants (`sum(items) == sum(categories) == prompt_tokens`, `sum(cached_tokens) == min(cache_read_tokens, prompt_tokens)`).
- **Supply Chain & Release Integrity**: Weaknesses in `.github/workflows/release.yml`, `.github/workflows/publish.yml`, prebuilt binary resolution, or checksum verification.

## Reporting a Vulnerability

Please **do not** open a public GitHub Issue, Pull Request, or Discussion for suspected security or DoS vulnerabilities.

Report privately through **GitHub Private Vulnerability Reporting**:

- https://github.com/wangweiX/spolia/security/advisories/new

To speed up triage, please include:

1. Affected crate or language binding (`spolia`, `spolia-cli`, `spolia-ffi`, `spolia-py`, `spolia-node`, `bindings/go`) and exact version.
2. Operating system, CPU architecture, and runtime version (Rust, Python, Node.js, or Go).
3. A minimal, **scrubbed** reproduction payload or test case (remove all API keys, `Authorization` headers, and proprietary prompts).
4. Impact summary and any suggested mitigation.

## Response & Disclosure Timeline

- **Acknowledgment**: Within **48 hours** of submission.
- **Initial Triage & Severity Assessment**: Within **5 business days**.
- **Fix & Coordinated Disclosure**: Patches are developed in a private security advisory fork, validated across all workspace safety shackles, and published alongside a GitHub Security Advisory and patched SemVer release.
