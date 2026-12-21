## Summary

<!-- Briefly describe what this PR changes and why. -->

## Affected Crates & Bindings

- [ ] `crates/spolia` (Rust core)
- [ ] `crates/spolia-cli`
- [ ] `crates/spolia-ffi` / `bindings/go`
- [ ] `crates/spolia-py`
- [ ] `crates/spolia-node`
- [ ] Docs / CI / Packaging

## Verification Checklist

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- [ ] `cargo clippy -p spolia --lib --no-default-features -- -D warnings`
- [ ] `cargo test -p spolia --lib --no-default-features`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace`
- [ ] `cargo build --workspace --lib && cargo test --workspace`
- [ ] `cargo package -p spolia --offline`

## Safety & Sync Checks

- [ ] Zero new `unsafe` in `spolia`, `spolia-cli`, or `spolia-py` (and explicit `// SAFETY:` proofs for any `#[expect(unsafe_code)]` in `spolia-ffi` / `spolia-node`).
- [ ] `bindings/go/include/spolia.h` matches `crates/spolia-ffi/include/spolia.h` (if C-ABI changed).
- [ ] `README.md` and `README.zh-CN.md` updated in sync (if user-facing APIs, CLI flags, or install commands changed).
