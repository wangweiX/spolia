//! End-to-end CLI integration tests for `--output`, `--compress`, and `--compress-level`.
//!
//! Invokes the compiled `spolia` binary to verify extension-based gzip auto-detection, explicit
//! `zlib`/`deflate`/`none` overrides, zero trailing framing garbage, and invalid level rejection.

#![forbid(unsafe_code)]

use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use serde_json::Value;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

static SCRATCH_ID: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TestResult<Self> {
        let id = SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("spolia_cli_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn spolia_bin() -> &'static str {
    env!("CARGO_BIN_EXE_spolia")
}

fn path_str(path: &std::path::Path) -> TestResult<&str> {
    path.to_str()
        .ok_or_else(|| format!("non-utf8 path {}", path.display()).into())
}

#[test]
fn cli_streams_gzip_zlib_deflate_and_respects_explicit_override_and_bounds() -> TestResult {
    let dir = TempDir::new("compress")?;
    let req_path = dir.join("req.json");
    let gz_path = dir.join("report.json.gz");
    let deflate_path = dir.join("report.deflate");
    let plain_gz_path = dir.join("plain.gz");

    let payload = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"system","content":"{}"}},{{"role":"user","content":"Audit tokens"}}]}}"#,
        "Shared context line for CLI compression verification. ".repeat(400)
    );
    fs::write(&req_path, &payload)?;

    // 1. Baseline uncompressed compact stdout JSON.
    let plain_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--compact",
        ])
        .output()?;
    assert!(plain_out.status.success());
    let plain_json_trimmed = String::from_utf8(plain_out.stdout)?
        .trim_end_matches('\n')
        .to_string();
    let plain_val: Value = serde_json::from_str(&plain_json_trimmed)?;
    assert_eq!(plain_val["supported"], true);

    // 2. `--output report.json.gz` auto-detects RFC 1952 gzip with zero trailing garbage.
    let gz_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--compact",
            "--output",
            path_str(&gz_path)?,
        ])
        .output()?;
    assert!(
        gz_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&gz_out.stderr)
    );
    assert!(gz_out.stdout.is_empty(), "--output must not emit to stdout");
    let gz_bytes = fs::read(&gz_path)?;
    assert!(gz_bytes.starts_with(&[0x1f, 0x8b]));
    assert!(gz_bytes.len() < plain_json_trimmed.len() / 5);
    let mut gz_decoded = String::new();
    GzDecoder::new(&gz_bytes[..]).read_to_string(&mut gz_decoded)?;
    assert_eq!(gz_decoded, plain_json_trimmed);

    // 3. `--compress zlib --compress-level 1` streams zlib directly to stdout.
    let zlib_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--compact",
            "--compress",
            "zlib",
            "--compress-level",
            "1",
        ])
        .output()?;
    assert!(zlib_out.status.success());
    let mut zlib_decoded = String::new();
    ZlibDecoder::new(&zlib_out.stdout[..]).read_to_string(&mut zlib_decoded)?;
    assert_eq!(zlib_decoded, plain_json_trimmed);

    // 4. `--compress deflate --output report.deflate` streams raw deflate to disk.
    let def_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--compact",
            "--compress",
            "deflate",
            "--output",
            path_str(&deflate_path)?,
        ])
        .output()?;
    assert!(def_out.status.success());
    let def_bytes = fs::read(&deflate_path)?;
    let mut def_decoded = String::new();
    DeflateDecoder::new(&def_bytes[..]).read_to_string(&mut def_decoded)?;
    assert_eq!(def_decoded, plain_json_trimmed);

    // 5. Explicit `--compress none` overrides `.gz` extension on `--output`.
    let override_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--compact",
            "--compress",
            "none",
            "--output",
            path_str(&plain_gz_path)?,
        ])
        .output()?;
    assert!(override_out.status.success());
    let override_text = fs::read_to_string(&plain_gz_path)?;
    assert_eq!(override_text.trim_end_matches('\n'), plain_json_trimmed);

    // 6. Out-of-range `--compress-level 12` is rejected cleanly by clap.
    let bad_level = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--compress",
            "gzip",
            "--compress-level",
            "12",
        ])
        .output()?;
    assert!(!bad_level.status.success());
    Ok(())
}
