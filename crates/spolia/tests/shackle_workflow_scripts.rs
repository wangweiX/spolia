//! GitHub Actions workflow embedded-script syntax shackles (bash, Python AST, Node.js VM).
//!
//! Mechanically verifies every `run:` shell block and every embedded Python/Node snippet across
//! `.github/workflows/*.yml` so syntax regressions fail fast during local `cargo test` and CI preflight.

#![forbid(unsafe_code)]

mod common;

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use common::{is_workspace_checkout, workspace_root};

fn extract_workflow_run_scripts(yaml: &str) -> Vec<String> {
    let lines: Vec<&str> = yaml.lines().collect();
    let (mut scripts, mut idx) = (Vec::new(), 0usize);
    while idx < lines.len() {
        let indent = lines[idx].len() - lines[idx].trim_start_matches(' ').len();
        let trimmed = lines[idx].trim_start();
        let Some(rest) = trimmed
            .strip_prefix("run:")
            .or_else(|| trimmed.strip_prefix("- run:"))
        else {
            idx += 1;
            continue;
        };
        let spec = rest.trim();
        if matches!(spec, "|" | "|-" | "|+") {
            idx += 1;
            let mut raw_block = Vec::new();
            while idx < lines.len() {
                let body_line = lines[idx];
                if !body_line.trim().is_empty()
                    && body_line.len() - body_line.trim_start_matches(' ').len() <= indent
                {
                    break;
                }
                raw_block.push(body_line);
                idx += 1;
            }
            let base = raw_block
                .iter()
                .find(|l| !l.trim().is_empty())
                .map_or(0, |l| l.len() - l.trim_start_matches(' ').len());
            let dedented: Vec<&str> = raw_block
                .into_iter()
                .map(|l| if l.len() >= base { &l[base..] } else { "" })
                .collect();
            scripts.push(dedented.join("\n"));
        } else {
            if !spec.is_empty() {
                scripts.push(spec.to_string());
            }
            idx += 1;
        }
    }
    scripts
}

fn sanitize_gh_expressions(script: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(script.len()), script);
    while let Some(start) = rest.find("${{") {
        out.push_str(&rest[..start]);
        match rest[start + 3..].find("}}") {
            Some(end) => {
                out.push_str("GH_EXPR");
                rest = &rest[start + 3 + end + 2..];
            }
            None => {
                out.push_str(&rest[start..]);
                return out;
            }
        }
    }
    out.push_str(rest);
    out
}

fn extract_heredoc_blocks(script: &str, marker: &str) -> Vec<String> {
    let opener = format!("<<'{marker}'");
    let lines: Vec<&str> = script.lines().collect();
    let (mut blocks, mut idx) = (Vec::new(), 0usize);
    while idx < lines.len() {
        if lines[idx].contains(&opener) {
            idx += 1;
            let start = idx;
            while idx < lines.len() && lines[idx].trim() != marker {
                idx += 1;
            }
            assert!(idx < lines.len(), "unterminated heredoc {opener}");
            blocks.push(lines[start..idx].join("\n"));
        }
        idx += 1;
    }
    blocks
}

fn extract_inline_flag_snippets(script: &str, prefixes: &[&str]) -> Vec<String> {
    let mut snippets = Vec::new();
    for prefix in prefixes {
        let mut rest = script;
        while let Some(pos) = rest.find(prefix) {
            let after = &rest[pos + prefix.len()..];
            let Some(end) = after.find('\'') else { break };
            snippets.push(after[..end].to_string());
            rest = &after[end + 1..];
        }
    }
    snippets
}

fn command_available(program: &str, args: &[&str]) -> bool {
    Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn find_python_binary() -> Option<String> {
    let probe = ["-c", "import sys; assert sys.version_info.major >= 3"];
    std::env::var("PYO3_PYTHON")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .into_iter()
        .chain(["python3".to_string(), "python".to_string()])
        .find(|bin| command_available(bin, &probe))
}

fn validate_stdin_with_cmd(
    program: &str,
    args: &[&str],
    body: &str,
    label: &str,
) -> Result<(), String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn `{program}` for {label}: {e}"))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| format!("missing piped stdin for `{program}` ({label})"))?;
    stdin
        .write_all(body.as_bytes())
        .map_err(|e| format!("failed to write stdin for {label}: {e}"))?;
    drop(stdin);
    let out = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on `{program}` for {label}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "syntax validation failed for {label} via `{program}`:\n{body}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

#[test]
fn shackle_workflow_embedded_scripts_have_valid_syntax() {
    let root = workspace_root();
    if !is_workspace_checkout(&root) {
        return;
    }
    let has_bash = command_available("bash", &["--version"]);
    assert!(!cfg!(unix) || has_bash, "Unix CI requires `bash`");
    let py_bin = find_python_binary();
    let has_node = command_available("node", &["--version"]);
    let (mut bash_n, mut py_n, mut js_n) = (0usize, 0usize, 0usize);
    let py_ast = ["-c", "import ast, sys; ast.parse(sys.stdin.read())"];
    let js_vm = [
        "-e",
        "new (require('node:vm').Script)(require('node:fs').readFileSync(0, 'utf8'))",
    ];
    for wf in [
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
        ".github/workflows/publish.yml",
        ".github/workflows/pages.yml",
    ] {
        let content = fs::read_to_string(root.join(wf)).expect("read workflow yaml");
        for (idx, script) in extract_workflow_run_scripts(&content)
            .into_iter()
            .enumerate()
        {
            let label = format!("{wf}#run[{idx}]");
            if has_bash {
                let res = validate_stdin_with_cmd(
                    "bash",
                    &["-n"],
                    &sanitize_gh_expressions(&script),
                    &label,
                );
                assert!(res.is_ok(), "{}", res.err().unwrap_or_default());
                bash_n += 1;
            }
            let inline_py = extract_inline_flag_snippets(
                &script,
                &["python -c '", "python3 -c '", "\"$VENV_PY\" -c '"],
            );
            for s in &inline_py {
                assert!(
                    !s.contains("; async def ") && !s.contains("; def "),
                    "{label}: compound Python def in single-line -c is forbidden; use <<'PY'"
                );
            }
            if let Some(ref py) = py_bin {
                for s in inline_py
                    .into_iter()
                    .chain(extract_heredoc_blocks(&script, "PY"))
                {
                    let res = validate_stdin_with_cmd(py, &py_ast, &s, &format!("{label}[python]"));
                    assert!(res.is_ok(), "{}", res.err().unwrap_or_default());
                    py_n += 1;
                }
            }
            if has_node {
                let inline_js = extract_inline_flag_snippets(&script, &["node -e '"]);
                for s in inline_js
                    .into_iter()
                    .chain(extract_heredoc_blocks(&script, "JS"))
                {
                    let res =
                        validate_stdin_with_cmd("node", &js_vm, &s, &format!("{label}[node]"));
                    assert!(res.is_ok(), "{}", res.err().unwrap_or_default());
                    js_n += 1;
                }
            }
        }
    }
    assert!(
        !cfg!(unix) || bash_n >= 20,
        "expected >= 20 bash checks, got {bash_n}"
    );
    assert!(
        py_bin.is_none() || py_n >= 2,
        "expected >= 2 Python checks, got {py_n}"
    );
    assert!(
        !has_node || js_n >= 1,
        "expected >= 1 Node checks, got {js_n}"
    );
}
