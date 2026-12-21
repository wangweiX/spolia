//! End-to-end CLI integration tests for `--format` / `-f` (`json` and `html`) and extension inference.
//!
//! Invokes the compiled `spolia` binary to verify explicit `-f html` / `--format html`,
//! automatic `.html`/`.htm`/`.html.gz` detection, explicit `--format json` override, and zh-CN locale.

#![forbid(unsafe_code)]

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use flate2::read::GzDecoder;
use serde_json::Value;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

static SCRATCH_ID: AtomicUsize = AtomicUsize::new(0);

const DATA_SCRIPT_OPEN: &str = r#"<script id="spolia-report-data" type="application/json">"#;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TestResult<Self> {
        let id = SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("spolia_cli_html_{tag}_{}_{id}", std::process::id()));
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

fn path_str(path: &Path) -> TestResult<&str> {
    path.to_str()
        .ok_or_else(|| format!("non-utf8 path {}", path.display()).into())
}

fn extract_embedded_json_value(html: &str) -> TestResult<Value> {
    let start = html
        .find(DATA_SCRIPT_OPEN)
        .ok_or("missing embedded spolia-report-data JSON")?
        + DATA_SCRIPT_OPEN.len();
    let rest = &html[start..];
    let end = rest
        .find("</script>")
        .ok_or("missing closing </script> after embedded JSON")?;
    Ok(serde_json::from_str(&rest[..end])?)
}

#[test]
fn cli_format_html_flag_auto_detect_and_gzip_composition() -> TestResult {
    let dir = TempDir::new("format")?;
    let req_path = dir.join("req.json");
    let auto_html_path = dir.join("report.html");
    let auto_htm_path = dir.join("report.htm");
    let auto_html_gz_path = dir.join("report.html.gz");
    let forced_json_path = dir.join("raw.html");

    let payload = r#"{
      "model": "gpt-4o",
      "messages": [
        {"role": "system", "content": "Be concise. Guard against </script> payloads."},
        {"role": "user", "content": "Render block heatmap"}
      ]
    }"#;
    fs::write(&req_path, payload)?;

    // 1. Baseline canonical JSON output.
    let json_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--prompt-tokens",
            "120",
            "--cache-read-tokens",
            "60",
            "--compact",
        ])
        .output()?;
    assert!(
        json_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let baseline: Value = serde_json::from_slice(&json_out.stdout)?;
    assert_eq!(baseline["supported"], true);

    // 2. Explicit `-f html` writes standalone HTML directly to stdout without double trailing newline.
    let html_stdout = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--prompt-tokens",
            "120",
            "--cache-read-tokens",
            "60",
            "-f",
            "html",
        ])
        .output()?;
    assert!(
        html_stdout.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&html_stdout.stderr)
    );
    let html_text = String::from_utf8(html_stdout.stdout)?;
    assert!(html_text.starts_with("<!DOCTYPE html>\n<html lang=\"en\">"));
    assert!(html_text.ends_with("</html>\n"));
    assert!(!html_text.ends_with("</html>\n\n"));
    assert_eq!(extract_embedded_json_value(&html_text)?, baseline);

    // 3. `--output report.html` and `--output report.htm` auto-select HTML format without `--format`.
    for out_path in [&auto_html_path, &auto_htm_path] {
        let out = Command::new(spolia_bin())
            .args([
                "analyze",
                "--input",
                path_str(&req_path)?,
                "--model",
                "gpt-4o",
                "--prompt-tokens",
                "120",
                "--cache-read-tokens",
                "60",
                "--output",
                path_str(out_path)?,
            ])
            .output()?;
        assert!(out.status.success());
        assert!(out.stdout.is_empty());
        let on_disk = fs::read_to_string(out_path)?;
        assert_eq!(on_disk, html_text);
    }

    // 4. `--output report.html.gz` auto-selects BOTH HTML format and RFC 1952 gzip compression.
    let gz_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--prompt-tokens",
            "120",
            "--cache-read-tokens",
            "60",
            "--output",
            path_str(&auto_html_gz_path)?,
        ])
        .output()?;
    assert!(gz_out.status.success());
    let gz_bytes = fs::read(&auto_html_gz_path)?;
    assert!(gz_bytes.starts_with(&[0x1f, 0x8b]));
    let mut decoded = String::new();
    GzDecoder::new(&gz_bytes[..]).read_to_string(&mut decoded)?;
    assert_eq!(decoded, html_text);

    // 5. Explicit `--format json` overrides `.html` extension on `--output`.
    let override_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--prompt-tokens",
            "120",
            "--cache-read-tokens",
            "60",
            "--format",
            "json",
            "--compact",
            "--output",
            path_str(&forced_json_path)?,
        ])
        .output()?;
    assert!(override_out.status.success());
    let forced_val: Value = serde_json::from_str(&fs::read_to_string(&forced_json_path)?)?;
    assert_eq!(forced_val, baseline);

    // 6. `--locale zh-CN --format html` emits `<html lang="zh-CN">` with localized labels.
    let zh_out = Command::new(spolia_bin())
        .args([
            "analyze",
            "--input",
            path_str(&req_path)?,
            "--model",
            "gpt-4o",
            "--locale",
            "zh-CN",
            "--format",
            "html",
        ])
        .output()?;
    assert!(zh_out.status.success());
    let zh_html = String::from_utf8(zh_out.stdout)?;
    assert!(zh_html.starts_with("<!DOCTYPE html>\n<html lang=\"zh-CN\">"));
    let zh_val = extract_embedded_json_value(&zh_html)?;
    assert_eq!(zh_val["categories"][0]["label"], "系统提示词");

    Ok(())
}
