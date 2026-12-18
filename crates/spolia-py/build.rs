//! Build script configuring Python extension-module dynamic linker flags for `spolia-py`.
//!
//! Emits platform-specific `cdylib` link arguments via `pyo3-build-config` without altering
//! standalone `cargo test` linking behavior.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    pyo3_build_config::add_extension_module_link_args();
}
