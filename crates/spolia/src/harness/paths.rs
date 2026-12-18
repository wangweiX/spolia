//! Workspace file-path splitting, skill path classification, and Markdown heading path validation.
//!
//! Classifies workspace file paths, skill paths, and Markdown headings for harness rules and tool promotion.

use std::sync::LazyLock;

use regex::Regex;

use crate::locale::Locale;
use crate::types::json_util::compile_static_regex;

const KNOWN_WORKSPACE_FILES: [&str; 15] = [
    "soul.md",
    "agents.md",
    "user.md",
    "tools.md",
    "identity.md",
    "heartbeat.md",
    "memory.md",
    "bootstrap.md",
    "claude.md",
    "gemini.md",
    "qwen.md",
    "cursorrules",
    ".cursorrules",
    "makefile",
    "dockerfile",
];

pub(crate) static WINDOWS_DRIVE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\A[A-Za-z]:/"));
pub(crate) static EXPLICIT_BASENAME_EXT_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\A[^\s/]+\.[A-Za-z0-9]{1,12}\z"));
pub(crate) static DOTFILE_BASENAME_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_static_regex(r"\A\.[A-Za-z][A-Za-z0-9._-]{0,63}\z"));
pub(crate) static RELATIVE_BASENAME_EXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"\A[A-Za-z0-9._-]+\.(?:[A-Za-z][A-Za-z0-9]{0,11}|[0-9]+[A-Za-z][A-Za-z0-9]{0,10})\z",
    )
});

/// POSIX `basename` equivalent (`a/b/c` -> `c`, `a/b/` -> `""`).
#[must_use]
pub fn posix_basename(path: &str) -> &str {
    match path.rfind('/') {
        Some(idx) => &path[idx + 1..],
        None => path,
    }
}

/// POSIX `split` equivalent returning `(head, tail)`.
#[must_use]
pub fn posix_split(path: &str) -> (&str, &str) {
    let split_at = path.rfind('/').map_or(0, |idx| idx + 1);
    let (mut head, tail) = path.split_at(split_at);
    if !head.is_empty() && !head.bytes().all(|b| b == b'/') {
        head = head.trim_end_matches('/');
    }
    (head, tail)
}

/// Splits a workspace file path into `(filename, Option<directory>)` with forward slashes.
#[must_use]
pub fn split_file_path(raw_path: &str) -> (String, Option<String>) {
    let normalized = raw_path.trim().replace('\\', "/");
    if normalized.is_empty() {
        return (String::new(), None);
    }
    let trimmed = normalized.trim_end_matches('/');
    if trimmed.is_empty() {
        return (normalized, None);
    }
    let (directory, filename) = posix_split(trimmed);
    let title = if filename.is_empty() {
        trimmed.to_string()
    } else {
        filename.to_string()
    };
    let dir = if directory.is_empty() {
        None
    } else {
        Some(directory.to_string())
    };
    (title, dir)
}

/// Normalizes a workspace file path into a canonical forward-slash path for deduplication.
#[must_use]
pub fn canonicalize_file_path(raw_path: &str) -> Option<String> {
    let cleaned = raw_path.trim().trim_matches('`').trim();
    if cleaned.is_empty() {
        return None;
    }
    let normalized = cleaned.replace('\\', "/");
    let stripped = normalized.trim_start_matches("./").trim_end_matches('/');
    if stripped.is_empty() {
        return Some(normalized);
    }
    Some(stripped.to_string())
}

/// Returns true when `raw_path` refers to a `SKILL.md` or Markdown file under `skills/`.
#[must_use]
pub fn is_skill_file_path(raw_path: &str) -> bool {
    let normalized = raw_path.trim().replace('\\', "/").to_ascii_lowercase();
    if normalized.is_empty() {
        return false;
    }
    let basename = posix_basename(normalized.trim_end_matches('/'));
    if basename == "skill.md" {
        return true;
    }
    (normalized.contains("/skills/") || normalized.starts_with("skills/"))
        && basename.ends_with(".md")
}

/// Extracts `(skill_title, Option<directory>)` from a skill file path using `locale` fallback.
#[must_use]
pub fn skill_title_from_path(raw_path: &str, locale: Locale) -> (String, Option<String>) {
    let (filename, directory) = split_file_path(raw_path);
    if filename.eq_ignore_ascii_case("skill.md")
        && let Some(ref dir) = directory
    {
        let folder = posix_basename(dir.trim_end_matches('/'));
        if !folder.is_empty() {
            return (folder.to_string(), directory);
        }
    }
    let title = if filename.is_empty() {
        locale.labels().fallback_skill_title.to_string()
    } else {
        filename
    };
    (title, directory)
}

/// Returns true when a Markdown heading text looks like an injected workspace file path.
#[must_use]
pub fn looks_like_file_heading(title: &str) -> bool {
    let cleaned = title.trim().trim_matches('`').trim();
    if cleaned.is_empty() || cleaned.contains('\n') || cleaned.contains('\r') {
        return false;
    }
    if KNOWN_WORKSPACE_FILES
        .iter()
        .any(|k| cleaned.eq_ignore_ascii_case(k))
    {
        return true;
    }

    let normalized_owned = cleaned.replace('\\', "/");
    let normalized = normalized_owned.trim_end_matches('/');
    if normalized.is_empty() || normalized.contains("://") {
        return false;
    }
    let basename = posix_basename(normalized);
    if basename.is_empty() {
        return false;
    }

    let has_explicit_root = normalized.starts_with('/')
        || normalized.starts_with("~/")
        || normalized.starts_with("./")
        || normalized.starts_with("../")
        || WINDOWS_DRIVE_RE.is_match(normalized);

    if has_explicit_root {
        if basename.chars().any(char::is_whitespace) {
            return false;
        }
        if KNOWN_WORKSPACE_FILES
            .iter()
            .any(|k| basename.eq_ignore_ascii_case(k))
        {
            return true;
        }
        if basename.starts_with('.') && basename.len() > 1 {
            return true;
        }
        return EXPLICIT_BASENAME_EXT_RE.is_match(basename);
    }

    if normalized.chars().any(char::is_whitespace) {
        return false;
    }
    if KNOWN_WORKSPACE_FILES
        .iter()
        .any(|k| basename.eq_ignore_ascii_case(k))
    {
        return true;
    }
    if DOTFILE_BASENAME_RE.is_match(basename) {
        return true;
    }
    RELATIVE_BASENAME_EXT_RE.is_match(basename)
}
