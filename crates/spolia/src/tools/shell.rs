//! Pure read-only shell command file extraction, POSIX shlex tokenizer, and JS exec call parsing.
//!
//! Identifies pure read-only shell and JS commands to promote tool outputs into file or skill context items.

use std::sync::LazyLock;

use regex::Regex;
use rustc_hash::FxHashSet;

use crate::harness::paths::posix_basename;
use crate::types::json_util::compile_static_regex;

const SHELL_WRAPPERS: [&str; 3] = ["bash", "sh", "zsh"];
const SHELL_EXEC_FLAGS: [&str; 3] = ["-c", "-lc", "-cl"];
const READ_COMMANDS: [&str; 7] = ["cat", "head", "tail", "nl", "bat", "less", "more"];
const SLICE_PIPE_COMMANDS: [&str; 2] = ["head", "tail"];
const HEAD_TAIL_VALUE_FLAGS: [&str; 4] = ["-n", "-c", "--lines", "--bytes"];
const TAIL_FOLLOW_FLAGS: [&str; 3] = ["-f", "-F", "--follow"];

const TAIL_VALUE_FLAGS: [&str; 7] = [
    "-n",
    "-c",
    "--lines",
    "--bytes",
    "-s",
    "--sleep-interval",
    "--pid",
];

const NL_VALUE_FLAGS: [&str; 20] = [
    "-b",
    "-d",
    "-f",
    "-h",
    "-i",
    "-l",
    "-n",
    "-s",
    "-v",
    "-w",
    "--body-numbering",
    "--section-delimiter",
    "--footer-numbering",
    "--header-numbering",
    "--line-increment",
    "--join-blank-lines",
    "--number-format",
    "--number-separator",
    "--starting-line-number",
    "--number-width",
];

const BAT_VALUE_FLAGS: [&str; 17] = [
    "-l",
    "--language",
    "-r",
    "--line-range",
    "-H",
    "--highlight-line",
    "--theme",
    "--style",
    "--color",
    "--paging",
    "--pager",
    "--wrap",
    "--tabs",
    "--terminal-width",
    "-m",
    "--map-syntax",
    "--ignored-suffix",
];

const BAT_EXTRA_VALUE_FLAG: &str = "--file-name";

const LESS_VALUE_FLAGS: [&str; 14] = [
    "-p",
    "--pattern",
    "-P",
    "--prompt",
    "-x",
    "--tabs",
    "-y",
    "--max-forw-scroll",
    "-z",
    "--window",
    "-j",
    "--jump-target",
    "-#",
    "--shift",
];

const MORE_VALUE_FLAGS: [&str; 3] = ["-n", "--lines", "-p"];

pub(crate) static STDERR_DEVNULL_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"(?:^|[ \t])2>[ \t]*/dev/null([ \t]|\||$)"));
pub(crate) static SED_PRINT_SCRIPT_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\A(?:[0-9]+|\$)(?:,(?:[0-9]+|\$|\+[0-9]+))?p\z"));
pub(crate) static INT_LITERAL_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\A[+-]?[0-9]+\z"));
pub(crate) static SHORT_NUM_FLAG_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\A-[0-9]+\z"));
pub(crate) static CODEX_TOOL_JS_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\btools\.([0-9A-Za-z_]+)\s*\("));
pub(crate) static CODEX_CMD_JS_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r#"\bcmd\s*:\s*"((?:[^"\\]|\\.)*)""#));

/// Splits a shell command string using POSIX `shlex.split` quoting/escaping rules.
#[must_use]
pub fn shlex_split(text: &str) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut has_token = false;
    let mut chars = text.chars().peekable();
    let mut quote: Option<char> = None;

    while let Some(ch) = chars.next() {
        match quote {
            None => {
                if matches!(ch, ' ' | '\t' | '\r' | '\n') {
                    if has_token {
                        tokens.push(std::mem::take(&mut current));
                        has_token = false;
                    }
                } else if ch == '\'' || ch == '"' {
                    quote = Some(ch);
                    has_token = true;
                } else if ch == '\\' {
                    let escaped = chars.next()?;
                    current.push(escaped);
                    has_token = true;
                } else {
                    current.push(ch);
                    has_token = true;
                }
            }
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    current.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' {
                    let next_ch = chars.next()?;
                    if next_ch == '"' || next_ch == '\\' {
                        current.push(next_ch);
                    } else {
                        current.push('\\');
                        current.push(next_ch);
                    }
                } else {
                    current.push(ch);
                }
            }
            Some(_) => {}
        }
    }

    if quote.is_some() {
        return None;
    }
    if has_token {
        tokens.push(current);
    }
    Some(tokens)
}

fn shlex_quote(arg: &str) -> String {
    if arg.is_empty() {
        return "''".to_string();
    }
    let is_safe = arg.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'%' | b'+' | b',' | b'-' | b'.' | b'/' | b':' | b'=' | b'@' | b'_'
            )
    });
    if is_safe {
        return arg.to_string();
    }
    let escaped = arg.replace('\'', "'\"'\"'");
    format!("'{escaped}'")
}

/// Joins shell arguments into a safely quoted POSIX command string.
#[must_use]
pub fn shlex_join(parts: &[&str]) -> String {
    parts
        .iter()
        .map(|part| shlex_quote(part))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Normalizes a POSIX path (`a/b/../c` -> `a/c`), matching Python `posixpath.normpath`.
#[must_use]
pub fn posix_normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".to_string();
    }
    let initial_slashes = if path.starts_with('/') {
        if path.starts_with("//") && !path.starts_with("///") {
            2
        } else {
            1
        }
    } else {
        0
    };
    let mut stack: Vec<&str> = Vec::new();
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp != ".."
            || (initial_slashes == 0 && stack.is_empty())
            || stack.last().is_some_and(|&top| top == "..")
        {
            stack.push(comp);
        } else if !stack.is_empty() {
            stack.pop();
        }
    }
    let mut result = String::new();
    for _ in 0..initial_slashes {
        result.push('/');
    }
    result.push_str(&stack.join("/"));
    if result.is_empty() {
        ".".to_string()
    } else {
        result
    }
}

fn posix_join(base: &str, child: &str) -> String {
    if child.starts_with('/') {
        child.to_string()
    } else if base.is_empty() || base.ends_with('/') {
        format!("{base}{child}")
    } else {
        format!("{base}/{child}")
    }
}

fn unwrap_shell_wrapper(cmd: &str) -> String {
    if let Some(tokens) = shlex_split(cmd)
        && tokens.len() == 3
        && SHELL_WRAPPERS.contains(&posix_basename(&tokens[0]))
        && SHELL_EXEC_FLAGS.contains(&tokens[1].as_str())
    {
        return tokens[2].trim().to_string();
    }
    cmd.to_string()
}

fn resolve_workdir(base_workdir: Option<&str>, target_dir: &str) -> String {
    let cleaned = target_dir.trim();
    if cleaned.is_empty() {
        return base_workdir.unwrap_or("").to_string();
    }
    if cleaned.starts_with('/') || cleaned.starts_with('~') {
        return posix_normpath(cleaned);
    }
    match base_workdir {
        Some(base) if !base.is_empty() => posix_normpath(&posix_join(base, cleaned)),
        _ => posix_normpath(cleaned),
    }
}

fn is_int_literal(s: &str) -> bool {
    INT_LITERAL_RE.is_match(s)
}

fn is_pure_slice_pipe(stage: &str) -> bool {
    let Some(tokens) = shlex_split(stage) else {
        return false;
    };
    let Some(first) = tokens.first() else {
        return false;
    };
    let prog = posix_basename(first);
    if !SLICE_PIPE_COMMANDS.contains(&prog) {
        return false;
    }
    let mut idx = 1usize;
    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if HEAD_TAIL_VALUE_FLAGS.contains(&tok) {
            if idx + 1 >= tokens.len() || !is_int_literal(&tokens[idx + 1]) {
                return false;
            }
            idx += 2;
            continue;
        }
        if SHORT_NUM_FLAG_RE.is_match(tok)
            || tok.starts_with("--lines=")
            || tok.starts_with("--bytes=")
        {
            idx += 1;
            continue;
        }
        if (tok.starts_with("-n") || tok.starts_with("-c"))
            && tok.len() > 2
            && is_int_literal(&tok[2..])
        {
            idx += 1;
            continue;
        }
        return false;
    }
    true
}

fn extract_sed_files(tokens: &[String]) -> Option<Vec<String>> {
    let mut has_quiet = false;
    let mut scripts: Vec<&str> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    let mut idx = 1usize;

    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if tok == "--" {
            files.extend(tokens[idx + 1..].iter().cloned());
            break;
        }
        if tok == "--in-place" || tok.starts_with("--in-place=") {
            return None;
        }
        if matches!(tok, "-n" | "--quiet" | "--silent") {
            has_quiet = true;
            idx += 1;
            continue;
        }
        if matches!(tok, "-e" | "--expression") {
            if idx + 1 >= tokens.len() {
                return None;
            }
            scripts.push(tokens[idx + 1].as_str());
            idx += 2;
            continue;
        }
        if matches!(tok, "-f" | "--file") || tok.starts_with("--file=") || tok.starts_with("-f") {
            return None;
        }
        if tok.starts_with('-') && tok.len() > 1 {
            if !tok.starts_with("--") {
                let flags = &tok[1..];
                if flags.contains('i') {
                    return None;
                }
                if flags.contains('n') {
                    has_quiet = true;
                }
                if flags.ends_with('e') {
                    if idx + 1 >= tokens.len() {
                        return None;
                    }
                    scripts.push(tokens[idx + 1].as_str());
                    idx += 2;
                    continue;
                }
            }
            idx += 1;
            continue;
        }
        if scripts.is_empty() {
            scripts.push(tok);
        } else {
            files.push(tok.to_string());
        }
        idx += 1;
    }

    if !has_quiet || scripts.is_empty() || files.is_empty() {
        return None;
    }
    if !scripts
        .iter()
        .all(|s| SED_PRINT_SCRIPT_RE.is_match(s.trim()))
    {
        return None;
    }
    Some(files)
}

fn is_tail_follow_flag(tok: &str) -> bool {
    if TAIL_FOLLOW_FLAGS.contains(&tok) || tok.starts_with("--follow=") {
        return true;
    }
    tok.starts_with('-')
        && !tok.starts_with("--")
        && (tok[1..].contains('f') || tok[1..].contains('F'))
}

fn is_command_value_flag(prog: &str, tok: &str) -> bool {
    match prog {
        "head" => HEAD_TAIL_VALUE_FLAGS.contains(&tok),
        "tail" => TAIL_VALUE_FLAGS.contains(&tok),
        "nl" => NL_VALUE_FLAGS.contains(&tok),
        "bat" => BAT_VALUE_FLAGS.contains(&tok) || tok == BAT_EXTRA_VALUE_FLAG,
        "less" => LESS_VALUE_FLAGS.contains(&tok),
        "more" => MORE_VALUE_FLAGS.contains(&tok),
        _ => false,
    }
}

fn extract_standard_read_files(prog: &str, tokens: &[String]) -> Option<Vec<String>> {
    let mut files = Vec::new();
    let mut idx = 1usize;
    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if tok == "--" {
            files.extend(tokens[idx + 1..].iter().cloned());
            break;
        }
        if tok == "-" {
            return None;
        }
        if prog == "tail" && is_tail_follow_flag(tok) {
            return None;
        }
        if tok.starts_with('-') {
            if is_command_value_flag(prog, tok) {
                if idx + 1 >= tokens.len() {
                    return None;
                }
                idx += 2;
                continue;
            }
            idx += 1;
            continue;
        }
        files.push(tok.to_string());
        idx += 1;
    }
    Some(files)
}

/// Extracts target file paths read by a pure read-only shell command, resolving `workdir` and `cd`.
#[must_use]
pub fn files_of_command(cmd: &str, workdir: Option<&str>) -> Vec<String> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut cleaned = unwrap_shell_wrapper(trimmed);
    if cleaned.is_empty() {
        return Vec::new();
    }

    if ["\n", "\r", ";", "||", "`", "$(", "<"]
        .iter()
        .any(|marker| cleaned.contains(marker))
    {
        return Vec::new();
    }

    cleaned = STDERR_DEVNULL_RE
        .replace_all(&cleaned, " $1")
        .trim()
        .to_string();
    if cleaned.contains('>') {
        return Vec::new();
    }

    let mut effective_workdir = workdir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    if cleaned.contains("&&") {
        let and_parts: Vec<&str> = cleaned.split("&&").collect();
        if and_parts.len() != 2 {
            return Vec::new();
        }
        let Some(cd_tokens) = shlex_split(and_parts[0].trim()) else {
            return Vec::new();
        };
        if cd_tokens.len() != 2 || cd_tokens[0] != "cd" {
            return Vec::new();
        }
        effective_workdir = Some(resolve_workdir(effective_workdir.as_deref(), &cd_tokens[1]));
        cleaned = and_parts[1].trim().to_string();
    }

    if cleaned.contains('&') {
        return Vec::new();
    }

    let stages: Vec<&str> = cleaned.split('|').collect();
    if stages.len() > 2 {
        return Vec::new();
    }
    if stages.len() == 2 && !is_pure_slice_pipe(stages[1].trim()) {
        return Vec::new();
    }

    let Some(read_tokens) = shlex_split(stages[0].trim()) else {
        return Vec::new();
    };
    if read_tokens.len() < 2 {
        return Vec::new();
    }

    let prog = posix_basename(&read_tokens[0]);
    let raw_files = if prog == "sed" {
        extract_sed_files(&read_tokens)
    } else if READ_COMMANDS.contains(&prog) {
        extract_standard_read_files(prog, &read_tokens)
    } else {
        return Vec::new();
    };
    let Some(raw_files) = raw_files else {
        return Vec::new();
    };
    if raw_files.is_empty() {
        return Vec::new();
    }

    let mut resolved = Vec::new();
    let mut seen: FxHashSet<String> = FxHashSet::default();
    for raw_file in raw_files {
        let candidate = raw_file.trim();
        if candidate.is_empty()
            || matches!(candidate, "-" | "/dev/null")
            || candidate.contains('*')
            || candidate.contains('?')
            || candidate.contains('[')
        {
            return Vec::new();
        }
        let full_path = if let Some(ref wd) = effective_workdir
            && !candidate.starts_with('/')
            && !candidate.starts_with('~')
        {
            posix_normpath(&posix_join(wd, candidate))
        } else {
            candidate.to_string()
        };
        if seen.insert(full_path.clone()) {
            resolved.push(full_path);
        }
    }
    resolved
}

/// Extracts `(tool_name, cmd)` from a JS tool expression such as `tools.exec_command({cmd: "..."})`.
#[must_use]
pub fn extract_codex_js_call(raw_args: &str) -> (Option<String>, Option<String>) {
    let tool_name = CODEX_TOOL_JS_RE
        .captures(raw_args)
        .and_then(|caps| caps.get(1))
        .map(|m| m.as_str().to_string());
    let cmd = CODEX_CMD_JS_RE
        .captures(raw_args)
        .and_then(|caps| caps.get(1))
        .and_then(|m| {
            let quoted = format!("\"{}\"", m.as_str());
            serde_json::from_str::<String>(&quoted).ok()
        });
    (tool_name, cmd)
}
