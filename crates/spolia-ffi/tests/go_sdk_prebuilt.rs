//! Integration test verifying the zero-compile prebuilt staticlib contract of `bindings/go`.
//!
//! Copies `bindings/go` into a scratch directory, stages the compiled `libspolia_ffi.a` at
//! `prebuilt/<goos>_<goarch>/libspolia_ffi.a`, and runs `go test -v ./...` with zero build tags.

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
            std::env::temp_dir().join(format!("spolia_go_sdk_{tag}_{}_{seq}", std::process::id()));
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

fn host_go_platform() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Some("darwin_arm64"),
        ("macos", "x86_64") => Some("darwin_amd64"),
        ("linux", "x86_64") => Some("linux_amd64"),
        ("linux", "aarch64") => Some("linux_arm64"),
        ("windows", "x86_64") => Some("windows_amd64"),
        _ => None,
    }
}

fn locate_or_build_staticlib(workspace_root: &Path) -> TestResult<Option<PathBuf>> {
    let profile_dir = profile_dir_from_exe()?;
    let archive = profile_dir.join("libspolia_ffi.a");
    if cfg!(all(target_os = "windows", target_env = "msvc")) {
        // MSVC target emits `spolia_ffi.lib`; MinGW `libspolia_ffi.a` is built in release matrix.
        return Ok(None);
    }
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args(["build", "--offline", "--lib", "-p", "spolia-ffi"])
        .current_dir(workspace_root);
    if profile_dir.file_name().and_then(|n| n.to_str()) == Some("release") {
        cmd.arg("--release");
    }
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(format!(
            "cargo build --lib -p spolia-ffi failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    Ok(archive.is_file().then_some(archive))
}

#[test]
fn go_sdk_links_prebuilt_staticlib_and_passes_go_test() -> TestResult {
    if Command::new("go").arg("version").output().is_err() {
        return Ok(());
    }
    let Some(go_platform) = host_go_platform() else {
        return Ok(());
    };
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or("missing workspace root")?;
    let go_src_dir = workspace_root.join("bindings/go");
    if !go_src_dir.join("go.mod").is_file() {
        return Ok(());
    }
    let Some(staticlib) = locate_or_build_staticlib(workspace_root)? else {
        return Ok(());
    };

    let scratch = ScratchDir::create("prebuilt")?;
    let pkg_dir = scratch.path().join("pkg");
    let inc_dir = pkg_dir.join("include");
    let prebuilt_dir = pkg_dir.join("prebuilt").join(go_platform);
    let gocache = scratch.path().join("gocache");
    let gopath = scratch.path().join("gopath");
    fs::create_dir_all(&inc_dir)?;
    fs::create_dir_all(&prebuilt_dir)?;
    fs::create_dir_all(&gocache)?;
    fs::create_dir_all(&gopath)?;

    fs::copy(go_src_dir.join("go.mod"), pkg_dir.join("go.mod"))?;
    for entry in fs::read_dir(&go_src_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("go")
            && let Some(name) = path.file_name()
        {
            fs::copy(&path, pkg_dir.join(name))?;
        }
    }
    fs::copy(
        go_src_dir.join("include/spolia.h"),
        inc_dir.join("spolia.h"),
    )?;
    fs::copy(&staticlib, prebuilt_dir.join("libspolia_ffi.a"))?;

    let out = Command::new("go")
        .args(["test", "-v", "./..."])
        .current_dir(&pkg_dir)
        .env("GOCACHE", &gocache)
        .env("GOPATH", &gopath)
        .env("CGO_ENABLED", "1")
        .output()?;
    assert!(
        out.status.success(),
        "bindings/go prebuilt staticlib test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}
