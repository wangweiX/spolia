# Contributing to `spolia`

Thank you for your interest in contributing to `spolia`. This guide outlines the workspace layout, mechanically enforced architectural invariants, and verification gates required for every pull request.

## Prerequisites

- **Rust**: Stable toolchain pinned by `rust-toolchain.toml` (Edition 2024, MSRV `1.100.1`, with `rustfmt` and `clippy`).
- **Polyglot Runtimes** *(required when changing or testing language bindings)*:
  - Python `>= 3.10` (`3.13` in CI) for `crates/spolia-py` (`cp310-abi3`)
  - Node.js `>= 18` (`LTS` in CI) for `crates/spolia-node` (`Node-API v8`)
  - Go `>= 1.24` with `CGO_ENABLED=1` and a C compiler for `bindings/go`

## Workspace Layout

| Path | Role |
| :--- | :--- |
| `crates/spolia` | Core zero-I/O deterministic Rust analysis engine (`#![forbid(unsafe_code)]`) |
| `crates/spolia-cli` | Thin `spolia` CLI binary (`analyze` and `media` subcommands) |
| `crates/spolia-ffi` | Zero-dependency C11/C++17 FFI (`cdylib` + `staticlib` + `include/spolia.h`) |
| `crates/spolia-py` | Pure-safe PyO3 `abi3-py310` Python native extension (`spolia` on PyPI) |
| `crates/spolia-node` | Zero-external-macro Node-API v8 native addon (`spolia-node` on npm) |
| `bindings/go` | Go `cgo` SDK (`github.com/wangweiX/spolia/bindings/go`) |

## Architectural Invariants

All invariants below are **mechanically enforced** by `cargo test --workspace` (see `crates/spolia/tests/complexity_and_shackles.rs`, `shackle_module_dag.rs`, `shackle_no_dup_code.rs`, `shackle_workspace_packaging.rs`, and `shackle_workflow_scripts.rs`):

1. **Zero-I/O & `unsafe` Isolation**:
   - `crates/spolia`, `crates/spolia-cli`, and `crates/spolia-py` must retain `#![forbid(unsafe_code)]`. `crates/spolia` performs zero network or filesystem I/O at runtime.
   - `crates/spolia-ffi` and `crates/spolia-node` must declare `#![deny(unsafe_code)]` and `#![deny(unsafe_op_in_unsafe_fn)]`; every `unsafe` block requires a narrow `#[expect(unsafe_code)]` and an explicit `// SAFETY:` proof.
   - Never introduce `.unwrap()`, `.expect()`, `panic!()`, `#[allow(...)]`, or `thread_local!` in production code under `crates/spolia/src`.
2. **Strict Acyclic Module DAG (`crates/spolia/src`)**:
   - Module dependency ranks must stay strictly monotonic:
     `error` | `types` (0) -> `locale` | `tokenizer` (1) -> `registry` (2) -> `media` | `harness` (3) -> `tools` (4) -> `protocols` (5) -> `json_ingress` (6) -> `pipeline` (7) -> `engine` (8).
   - Sibling modules within subtrees must remain acyclic with zero non-`mod.rs` `pub use` trampolines.
3. **Complexity, Documentation & Naming Ceilings**:
   - Every `.rs` file starts with a `//!` module doc comment on line 1.
   - `src/*.rs`: `< 600` production lines, `< 600` inline `#[cfg(test)]` lines, `< 800` total lines, `< 180` lines per production function, and zero exact token clones `>= 80` tokens across `crates/*/src`.
   - `tests/*.rs` and `examples/*.rs`: `< 600` total lines.
   - Use domain terminology only in filenames and function names (no ticket or iteration prefixes).
   - Register any new static `LazyLock<Regex>` in `crates/spolia/src/lib.rs` and update the static regex count guard.
4. **Cross-Crate & Bilingual Sync**:
   - Keep `bindings/go/include/spolia.h` byte-identical to `crates/spolia-ffi/include/spolia.h`.
   - Keep `LICENSE-MIT`, `LICENSE-APACHE`, and `NOTICE` byte-identical between workspace root and all 5 crates.
   - Keep `README.md` (English) and `README.zh-CN.md` (Simplified Chinese) synchronized whenever user-facing APIs, CLI flags, or installation workflows change.
   - Keep manifest versions synchronized via `python3 scripts/release_version.py --check`.

## Required Verification Gates

Run all 7 gates locally before opening a pull request:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy -p spolia --lib --no-default-features -- -D warnings
cargo test -p spolia --lib --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
cargo build --workspace --lib && cargo test --workspace
cargo package -p spolia --offline
```

## Pull Request & Commit Conventions

- Use **Conventional Commits** (`feat:`, `fix:`, `perf:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`).
- Keep changes focused and add regression or property tests for every protocol, harness, or binding behavior change.
- Never commit local absolute machine paths or real API credentials; scrub all test fixtures.

## Licensing

By contributing to `spolia`, you agree that your contributions will be dual-licensed under the [MIT License](LICENSE-MIT) and the [Apache License, Version 2.0](LICENSE-APACHE), at the user's option.
