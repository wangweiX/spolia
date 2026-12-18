# AGENTS.md

`spolia` is a zero-I/O, deterministic Rust library, CLI, and multi-language binding workspace (`schema_version = 1`, Rust Edition 2024, `rust-version = "1.100.1"`) for LLM request context anatomy, token calibration, prefix-cache attribution, multimodal pricing, declarative agent-harness decomposition, and Agent Profiler diagnostics.

## Workspace Layout

- `crates/spolia`: Core zero-I/O Rust library (`#![forbid(unsafe_code)]`, embedded SHA-256-verified `o200k_base` BPE vocabulary with `default-features = false` opt-out).
- `crates/spolia-cli`: Thin CLI binary (`spolia`) exposing `analyze` and `media`.
- `crates/spolia-ffi`: Zero-dependency C11/C++17 FFI (`cdylib` + `staticlib` + `include/spolia.h`).
- `crates/spolia-py`: Pure-safe PyO3 `abi3-py310` Python extension (`maturin`, PEP 561 `python/spolia/`).
- `crates/spolia-node`: Zero-external-macro Node-API v8 native addon with `prebuilds/` loader.
- `bindings/go`: Zero-compile Go `cgo` SDK linking `prebuilt/<goos>_<goarch>/libspolia_ffi.a` (or `-tags spolia_system_lib`).

## Documentation Policy

- Code and idiomatic rustdoc (`//!` / `///`) are the primary documentation.
- Do **not** create `CLAUDE.md` files, nested `AGENTS.md` files, or file-by-file inventory maps anywhere in this repository (enforced mechanically by `shackle_workspace_packaging`).
- Keep `README.md` (English) and `README.zh-CN.md` (Simplified Chinese) synchronized when user-facing APIs, CLI flags, or packaging workflows change.

## Architectural & Safety Invariants

All invariants below are mechanically enforced by `cargo test --workspace`:

1. **Zero-I/O & `unsafe` Isolation**:
   - `crates/spolia`, `crates/spolia-cli`, and `crates/spolia-py` retain `#![forbid(unsafe_code)]`. `crates/spolia` performs zero network or filesystem I/O at runtime.
   - `crates/spolia-ffi` and `crates/spolia-node` declare `#![deny(unsafe_code)]` and `#![deny(unsafe_op_in_unsafe_fn)]`; use narrow `#[expect(unsafe_code)]` blocks with `// SAFETY:` proofs (never `#[allow(unsafe_code)]`).
   - Never use `#[allow(...)]` or `thread_local!` in `crates/spolia/src`.
2. **Strict Acyclic Module DAG (`crates/spolia/src`)**:
   - Top-level module ranks must remain strictly monotonic: `error` | `types` (0) -> `locale` | `tokenizer` (1) -> `registry` (2) -> `media` | `harness` (3) -> `tools` (4) -> `protocols` (5) -> `json_ingress` (6) -> `pipeline` (7) -> `engine` (8).
   - Sibling modules within `media`, `json_ingress`, `harness`, `pipeline`, `types`, and `engine` must stay acyclic, with zero non-`mod.rs` `pub use` trampolines.
3. **Complexity, Naming & Clone Ceilings**:
   - Every `.rs` file starts with a `//!` module doc comment on line 1.
   - `src/*.rs`: `< 600` production lines, `< 600` inline `#[cfg(test)]` lines, `< 800` total lines, `< 180` lines per production function, and zero exact token clones `>= 80` tokens across `crates/*/src`.
   - `tests/*.rs` and `examples/*.rs`: `< 600` total lines.
   - Use domain terminology only in filenames and functions (no iteration/ticket tokens such as `wave`, `phase`, `sprint`, `hotfix`, `wip`, `tmp`, `todo`, `patch`, `ticket`, or `issue`).
   - Register any new static `LazyLock<Regex>` in `crates/spolia/src/lib.rs` and update the static regex count check.
4. **Cross-Crate & Polyglot Sync**:
   - `LICENSE-MIT`, `LICENSE-APACHE`, and `NOTICE` in all 5 `crates/spolia*` directories must stay byte-identical to workspace root.
   - `bindings/go/include/spolia.h` must stay byte-identical to `crates/spolia-ffi/include/spolia.h`.
   - Package versions in root `Cargo.toml`, internal `crates/spolia-*/Cargo.toml` `spolia` path deps, `crates/spolia-py/pyproject.toml`, and `crates/spolia-node/package.json` must match (`python3 scripts/release_version.py --set X.Y.Z` / `--check vX.Y.Z`).
   - Releases are immutable and SemVer-tag driven (`vX.Y.Z` -> `.github/workflows/release.yml` preflight + 35-asset inventory check + `overwrite_files: false`).

## Verification Gates

Run all 7 gates before committing changes:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy -p spolia --lib --no-default-features -- -D warnings
cargo test -p spolia --lib --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
cargo build --workspace --lib && cargo test --workspace
cargo package -p spolia --offline
```
