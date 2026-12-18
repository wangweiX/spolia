//! Shared integration test fixtures, differential parity helpers, and comment/string-safe Rust lexical utilities.
//!
//! Centralizes sentinel protocol adapters, synthetic inline media generators, `Full`/`SummaryOnly`
//! report normalizers, and lexical stripping/line-budget counters reused across integration suites.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use spolia::protocols::extensions::has_data_uri_prefix;
use spolia::{
    AnalysisReport, DetectContext, Engine, ExtractContext, ExtractedProtocolPayload, JsonObject,
    ProtocolDetection, SpoliaError, ValidatedMediaSource, WireProtocol,
};

/// No-op lowest-priority protocol adapter used to force DOM fallback while keeping built-in protocols intact.
#[derive(Debug)]
pub struct DomForceSentinelProtocol;

impl WireProtocol for DomForceSentinelProtocol {
    fn id(&self) -> &'static str {
        "test_dom_force_sentinel"
    }

    fn priority(&self) -> i32 {
        -10_000
    }

    fn supports_capability(&self, _: &str) -> bool {
        false
    }

    fn detect(&self, _: &DetectContext<'_>) -> ProtocolDetection {
        ProtocolDetection::NoMatch
    }

    fn extract(&self, _: &JsonObject, _: &ExtractContext<'_>) -> ExtractedProtocolPayload {
        ExtractedProtocolPayload::default()
    }

    fn iter_inline_media<'a>(&self, _: &'a JsonObject) -> Vec<ValidatedMediaSource<'a>> {
        Vec::new()
    }
}

/// Builds an [`Engine`] with [`DomForceSentinelProtocol`] registered (disabling built-in-only streaming media).
pub fn dom_forced_engine() -> Result<Engine, SpoliaError> {
    Engine::builder()
        .with_protocol(Arc::new(DomForceSentinelProtocol))
        .build()
}

/// Builds an [`Engine`] forcing full `serde_json::Value` DOM ingress with [`DomForceSentinelProtocol`].
pub fn dom_forced_engine_no_fast_ingress() -> Result<Engine, SpoliaError> {
    Engine::builder()
        .fast_json_ingress(false)
        .with_protocol(Arc::new(DomForceSentinelProtocol))
        .build()
}

/// Builds a DOM-forced [`Engine`] capped to `max_dom_nodes`.
pub fn dom_forced_engine_with_max_nodes(max_dom_nodes: usize) -> Result<Engine, SpoliaError> {
    Engine::builder()
        .max_dom_nodes(max_dom_nodes)
        .fast_json_ingress(false)
        .with_protocol(Arc::new(DomForceSentinelProtocol))
        .build()
}

/// Builds a matched `(streaming_default, dom_forced)` pair of engines for differential parity tests.
pub fn streaming_and_dom_engines() -> Result<(Engine, Engine), SpoliaError> {
    Ok((Engine::new()?, dom_forced_engine()?))
}

/// Encodes raw bytes as standard Base64.
pub fn b64_tag(tag: &[u8]) -> String {
    BASE64_STANDARD.encode(tag)
}

/// Builds a Base64-encoded synthetic 1x1 PNG header tagged with `tag`.
pub fn png_b64(tag: u8) -> String {
    png_b64_dims(1, 1, tag)
}

/// Builds a Base64-encoded synthetic `width x height` PNG header tagged with `tag`.
pub fn png_b64_dims(width: u32, height: u32, tag: u8) -> String {
    let mut raw = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR".to_vec();
    raw.extend_from_slice(&width.to_be_bytes());
    raw.extend_from_slice(&height.to_be_bytes());
    raw.extend_from_slice(&[8, 2, 0, 0, 0, tag]);
    BASE64_STANDARD.encode(raw)
}

/// Builds a Base64-encoded synthetic `width x height` PNG header padded with `extra_bytes` of `fill`.
pub fn png_b64_padded(width: u32, height: u32, extra_bytes: usize, fill: u8) -> String {
    let mut raw = Vec::with_capacity(32 + extra_bytes);
    raw.extend_from_slice(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR");
    raw.extend_from_slice(&width.to_be_bytes());
    raw.extend_from_slice(&height.to_be_bytes());
    raw.extend_from_slice(&[8, 2, 0, 0, 0]);
    raw.resize(raw.len() + extra_bytes, fill);
    BASE64_STANDARD.encode(raw)
}

/// Builds a Base64-encoded synthetic RIFF/WAVE header tagged with `tag`.
pub fn wav_b64_tag(tag: u32) -> String {
    let mut raw = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
    raw.extend_from_slice(&tag.to_le_bytes());
    BASE64_STANDARD.encode(raw)
}

/// Deterministically shuffles JSON object `fields` by `seed` and renders `{...}`.
pub fn perm_obj(fields: &[(&str, &str)], seed: usize) -> String {
    let mut items: Vec<(&str, &str)> = fields.to_vec();
    for i in (1..items.len()).rev() {
        let j = (i.wrapping_add(seed.wrapping_mul(131)).wrapping_add(17)) % (i + 1);
        items.swap(i, j);
    }
    let body: Vec<String> = items
        .into_iter()
        .map(|(k, v)| format!(r#""{k}":{v}"#))
        .collect();
    format!("{{{}}}", body.join(","))
}

/// Projects a `Full` [`AnalysisReport`] onto the exact wire representation expected from `SummaryOnly`.
pub fn normalize_full_to_summary(mut full: AnalysisReport) -> AnalysisReport {
    for item in &mut full.items {
        item.content = String::new();
        item.content_truncated = false;
        for media in &mut item.media {
            if media.slot.is_some() || media.url.as_deref().is_some_and(has_data_uri_prefix) {
                media.url = None;
            }
        }
    }
    full
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Strips line/nested-block comments, standard/byte/C/raw string literals, and char/byte-char literals
/// while preserving all `\n` characters so 1-based line numbers remain 1:1 with `src`.
pub fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        // Line comment
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        // Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        let prev_is_ident = i > 0 && is_ident_char(bytes[i - 1]);
        let raw_start = if !prev_is_ident && bytes[i] == b'r' {
            Some(i + 1)
        } else if !prev_is_ident
            && i + 1 < len
            && matches!(bytes[i], b'b' | b'c')
            && bytes[i + 1] == b'r'
        {
            Some(i + 2)
        } else {
            None
        };
        if let Some(mut j) = raw_start {
            let mut hashes = 0usize;
            while j < len && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < len && bytes[j] == b'"' {
                i = j + 1;
                while i < len {
                    if bytes[i] == b'"' {
                        let mut close_hashes = 0usize;
                        while i + 1 + close_hashes < len
                            && close_hashes < hashes
                            && bytes[i + 1 + close_hashes] == b'#'
                        {
                            close_hashes += 1;
                        }
                        if close_hashes == hashes {
                            i += 1 + hashes;
                            break;
                        }
                    }
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
                out.push(' ');
                continue;
            }
        }
        // Standard, byte, or C string literal: "...", b"...", c"..."
        let str_quote = if bytes[i] == b'"' {
            Some(i)
        } else if !prev_is_ident
            && matches!(bytes[i], b'b' | b'c')
            && bytes.get(i + 1) == Some(&b'"')
        {
            Some(i + 1)
        } else {
            None
        };
        if let Some(q) = str_quote {
            i = q + 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        out.push('\n');
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        // Char or byte-char literal ('x', '\n', '🚀', b'{') while preserving lifetimes ('a, 'de, '_)
        let char_quote = if bytes[i] == b'\'' {
            Some(i)
        } else if !prev_is_ident && bytes[i] == b'b' && bytes.get(i + 1) == Some(&b'\'') {
            Some(i + 1)
        } else {
            None
        };
        if let Some(q) = char_quote {
            if bytes.get(q + 1) == Some(&b'\\') {
                let mut j = q + 3;
                while j < len && bytes[j] != b'\'' && bytes[j] != b'\n' && j - q <= 12 {
                    j += 1;
                }
                if bytes.get(j) == Some(&b'\'') {
                    i = j + 1;
                    out.push(' ');
                    continue;
                }
            } else if let Some(rest) = src.get(q + 1..)
                && let Some(ch) = rest.chars().next()
                && ch != '\''
                && ch != '\n'
                && bytes.get(q + 1 + ch.len_utf8()) == Some(&b'\'')
            {
                i = q + 1 + ch.len_utf8() + 1;
                out.push(' ');
                continue;
            }
        }
        let Some(ch) = src[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn lex_stripped_tokens(stripped: &str) -> Vec<(String, usize)> {
    let bytes = stripped.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::new();
    while i < len {
        let c = bytes[i];
        if c == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if is_ident_char(c) {
            let start = i;
            i += 1;
            while i < len && is_ident_char(bytes[i]) {
                i += 1;
            }
            out.push((stripped[start..i].to_string(), line));
            continue;
        }
        let ch_len = stripped[i..].chars().next().map_or(1, char::len_utf8);
        out.push((stripped[i..i + ch_len].to_string(), line));
        i += ch_len;
    }
    out
}

fn tok_seq(toks: &[(String, usize)], i: usize, pat: &[&str]) -> bool {
    toks.get(i..i + pat.len())
        .is_some_and(|w| w.iter().zip(pat).all(|((t, _), p)| t == p))
}

fn cfg_test_attr_len(toks: &[(String, usize)], i: usize) -> Option<usize> {
    if tok_seq(toks, i, &["#", "[", "cfg", "(", "test", ")", "]"]) {
        return Some(7);
    }
    if tok_seq(toks, i, &["#", "[", "cfg", "(", "all", "("]) {
        let (mut b, mut p, mut has_test, mut j) = (1usize, 0usize, false, i + 2);
        while j < toks.len() && b > 0 {
            match toks[j].0.as_str() {
                "[" => b += 1,
                "]" => b -= 1,
                "(" => p += 1,
                ")" => p = p.saturating_sub(1),
                "test" if p == 2 => has_test = true,
                _ => {}
            }
            j += 1;
        }
        if has_test {
            return Some(j - i);
        }
    }
    None
}

fn is_semicolon_terminated_item(toks: &[(String, usize)], mut i: usize) -> bool {
    let n = toks.len();
    if toks.get(i).is_some_and(|(t, _)| t == "pub") {
        i += 1;
        if toks.get(i).is_some_and(|(t, _)| t == "(") {
            let mut p = 1usize;
            i += 1;
            while i < n && p > 0 {
                match toks[i].0.as_str() {
                    "(" => p += 1,
                    ")" => p -= 1,
                    _ => {}
                }
                i += 1;
            }
        }
    }
    if toks.get(i).is_some_and(|(t, _)| t == "unsafe") {
        i += 1;
    }
    if toks.get(i).is_some_and(|(t, _)| t == "const") {
        return !toks
            .get(i + 1)
            .is_some_and(|(t, _)| matches!(t.as_str(), "fn" | "unsafe" | "extern"));
    }
    toks.get(i)
        .is_some_and(|(t, _)| matches!(t.as_str(), "use" | "type" | "static"))
}

/// Splits `src` line count into `(prod_lines, cfg_test_lines)` using comment/string-aware lexing.
pub fn count_prod_and_cfg_test_lines(src: &str) -> (usize, usize) {
    let raw_lines: Vec<&str> = src.lines().collect();
    let total = raw_lines.len();
    if total == 0 {
        return (0, 0);
    }
    let stripped = strip_comments_and_strings(src);
    let toks = lex_stripped_tokens(&stripped);
    let n = toks.len();

    let mut head = 0usize;
    while head + 2 < n && toks[head].0 == "#" && toks[head + 1].0 == "!" && toks[head + 2].0 == "["
    {
        if tok_seq(&toks, head, &["#", "!", "[", "cfg", "(", "test", ")", "]"]) {
            return (0, total);
        }
        let mut b = 1usize;
        head += 3;
        while head < n && b > 0 {
            match toks[head].0.as_str() {
                "[" => b += 1,
                "]" => b -= 1,
                _ => {}
            }
            head += 1;
        }
    }

    let mut is_test_line = vec![false; total];
    let mut i = 0usize;
    while i < n {
        if let Some(attr_len) = cfg_test_attr_len(&toks, i) {
            let mut start_line = toks[i].1;
            while start_line > 1 && raw_lines[start_line - 2].trim_start().starts_with("///") {
                start_line -= 1;
            }
            i += attr_len;
            while i + 1 < n && toks[i].0 == "#" && toks[i + 1].0 == "[" {
                let mut b = 1usize;
                i += 2;
                while i < n && b > 0 {
                    match toks[i].0.as_str() {
                        "[" => b += 1,
                        "]" => b -= 1,
                        _ => {}
                    }
                    i += 1;
                }
            }
            let semi_only = is_semicolon_terminated_item(&toks, i);
            let (mut brace, mut paren, mut bracket) = (0usize, 0usize, 0usize);
            let mut end_line = start_line;
            while i < n {
                end_line = toks[i].1;
                match toks[i].0.as_str() {
                    "(" => paren += 1,
                    ")" => paren = paren.saturating_sub(1),
                    "[" => bracket += 1,
                    "]" => bracket = bracket.saturating_sub(1),
                    "{" => brace += 1,
                    "}" => {
                        brace = brace.saturating_sub(1);
                        if !semi_only && brace == 0 && paren == 0 && bracket == 0 {
                            i += 1;
                            break;
                        }
                    }
                    ";" if brace == 0 && paren == 0 && bracket == 0 => {
                        i += 1;
                        break;
                    }
                    _ => {}
                }
                i += 1;
            }
            for slot in is_test_line
                .iter_mut()
                .take(end_line.min(total))
                .skip(start_line.saturating_sub(1))
            {
                *slot = true;
            }
            continue;
        }
        i += 1;
    }

    let test_lines = is_test_line.into_iter().filter(|&b| b).count();
    (total.saturating_sub(test_lines), test_lines)
}

/// Returns the `spolia` crate manifest directory.
pub fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Returns the workspace root directory when running inside a full workspace checkout.
pub fn workspace_root() -> PathBuf {
    manifest_dir()
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

/// Returns true when `root` is a full workspace checkout rather than a standalone packaged crate.
pub fn is_workspace_checkout(root: &Path) -> bool {
    root.join("crates/spolia/Cargo.toml").is_file()
        && root.join("crates/spolia-cli/Cargo.toml").is_file()
        && root.join(".gitignore").is_file()
}

/// Returns the `crates/spolia` directory in a workspace checkout, or `CARGO_MANIFEST_DIR` standalone.
pub fn spolia_crate_root() -> PathBuf {
    let root = workspace_root();
    if is_workspace_checkout(&root) {
        root.join("crates/spolia")
    } else {
        manifest_dir()
    }
}

/// Returns all crate source roots to inspect for `.rs` shackles.
pub fn all_crate_rs_roots() -> Vec<PathBuf> {
    let root = workspace_root();
    if is_workspace_checkout(&root) {
        vec![root.join("crates")]
    } else {
        vec![manifest_dir()]
    }
}

/// Recursively collects files matching `ext`, skipping `target`, `.git`, `.idea`, and `fixtures`.
pub fn collect_files_with_ext(root: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(name_str.as_ref(), "target" | ".git" | ".idea" | "fixtures") {
                continue;
            }
            collect_files_with_ext(&path, ext, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some(ext) {
            out.push(path);
        }
    }
}
