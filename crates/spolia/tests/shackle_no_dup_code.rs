//! Mechanical lexical shackles guarding core source code against exact clones and mega-functions.
//!
//! Lexes all non-test Rust source files under `crates/spolia/src` and `crates/spolia-cli/src`, rejecting
//! exact token clones of length `>= 80` and any production function spanning `>= 180` source lines.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_EXACT_CLONE_TOKENS: usize = 80;
const MAX_PROD_FN_LINES: usize = 180;

fn tok_seq(toks: &[(String, usize)], i: usize, pat: &[&str]) -> bool {
    toks.get(i..i + pat.len())
        .is_some_and(|w| w.iter().zip(pat).all(|((t, _), p)| t == p))
}

fn collect_rs_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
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
                if toks[i].0 == "(" {
                    p += 1;
                } else if toks[i].0 == ")" {
                    p -= 1;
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

fn is_inner_cfg_test_attr(toks: &[(String, usize)], i: usize) -> bool {
    tok_seq(toks, i, &["#", "!", "[", "cfg", "(", "test", ")", "]"])
}

fn strip_cfg_test_items(toks: Vec<(String, usize)>) -> Vec<(String, usize)> {
    let n = toks.len();
    for idx in 0..n {
        if is_inner_cfg_test_attr(&toks, idx) {
            return Vec::new();
        }
        if toks[idx].0 != "#" && toks[idx].0 != "!" && toks[idx].0 != "[" {
            break;
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if let Some(attr_len) = cfg_test_attr_len(&toks, i) {
            i += attr_len;
            while i + 1 < n && toks[i].0 == "#" && toks[i + 1].0 == "[" {
                let mut b = 1usize;
                i += 2;
                while i < n && b > 0 {
                    if toks[i].0 == "[" {
                        b += 1;
                    } else if toks[i].0 == "]" {
                        b -= 1;
                    }
                    i += 1;
                }
            }
            let semi_only = is_semicolon_terminated_item(&toks, i);
            let mut brace = 0usize;
            let mut paren = 0usize;
            let mut bracket = 0usize;
            while i < n {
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
            continue;
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}

fn lex_rust_tokens(src: &str) -> Vec<(String, usize)> {
    let b = src.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::new();

    while i < n {
        let c = b[i];
        if c == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut depth = 1usize;
            i += 2;
            while i < n && depth > 0 {
                if b[i] == b'\n' {
                    line += 1;
                }
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Raw strings: r"...", r#"..."#, br"...", br#"..."#
        let raw_prefix = if c == b'r' {
            Some(1usize)
        } else if c == b'b' && b.get(i + 1) == Some(&b'r') {
            Some(2usize)
        } else {
            None
        };
        if let Some(plen) = raw_prefix {
            let mut j = i + plen;
            let mut hashes = 0usize;
            while b.get(j) == Some(&b'#') {
                hashes += 1;
                j += 1;
            }
            if b.get(j) == Some(&b'"') {
                let start = i;
                let start_line = line;
                j += 1;
                while j < n {
                    if b[j] == b'\n' {
                        line += 1;
                    }
                    if b[j] == b'"'
                        && b[j + 1..].iter().take(hashes).all(|&x| x == b'#')
                        && j + 1 + hashes <= n
                    {
                        j += 1 + hashes;
                        break;
                    }
                    j += 1;
                }
                out.push((src[start..j].to_string(), start_line));
                i = j;
                continue;
            }
        }

        // Byte or standard string literals: "..." / b"..."
        if c == b'"' || (c == b'b' && b.get(i + 1) == Some(&b'"')) {
            let start = i;
            let start_line = line;
            i += if c == b'b' { 2 } else { 1 };
            while i < n {
                if b[i] == b'\\' {
                    if b.get(i + 1) == Some(&b'\n') {
                        line += 1;
                    }
                    i = (i + 2).min(n);
                    continue;
                }
                if b[i] == b'\n' {
                    line += 1;
                }
                let done = b[i] == b'"';
                i += 1;
                if done {
                    break;
                }
            }
            out.push((src[start..i].to_string(), start_line));
            continue;
        }

        // Byte/char literals ('a', b'a', '\n') vs lifetimes ('a, 'de, '_)
        if c == b'\'' || (c == b'b' && b.get(i + 1) == Some(&b'\'')) {
            let start = i;
            let start_line = line;
            let q = if c == b'b' { i + 1 } else { i };
            if b.get(q + 1) == Some(&b'\\') {
                let mut j = q + 2;
                while j < n && b[j] != b'\'' && b[j] != b'\n' {
                    j += 1;
                }
                if b.get(j) == Some(&b'\'') {
                    out.push((src[start..=j].to_string(), start_line));
                    i = j + 1;
                    continue;
                }
            } else if let Some(rest) = src.get(q + 1..)
                && let Some(ch) = rest.chars().next()
                && b.get(q + 1 + ch.len_utf8()) == Some(&b'\'')
            {
                let end = q + 1 + ch.len_utf8() + 1;
                out.push((src[start..end].to_string(), start_line));
                i = end;
                continue;
            }
        }

        if c.is_ascii_alphanumeric() || c == b'_' {
            let start = i;
            i += 1;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push((src[start..i].to_string(), line));
            continue;
        }

        const TWO_CHAR_OPS: &[&[u8]] = &[
            b"==", b"!=", b"<=", b">=", b"&&", b"||", b"->", b"=>", b"::", b"..", b"<<", b">>",
            b"+=", b"-=", b"*=", b"/=", b"%=", b"&=", b"|=", b"^=",
        ];
        if b.get(i..i + 2)
            .is_some_and(|two| TWO_CHAR_OPS.contains(&two))
        {
            out.push((src[i..i + 2].to_string(), line));
            i += 2;
            continue;
        }

        let ch_len = src[i..].chars().next().map_or(1, char::len_utf8);
        out.push((src[i..i + ch_len].to_string(), line));
        i += ch_len;
    }

    out
}

fn hash_token_window(window: &[(String, usize)]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for (tok, _) in window {
        for &byte in tok.as_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
        h = (h ^ 0xFF).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn collect_core_src_paths() -> (PathBuf, Vec<PathBuf>) {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let in_workspace = root.join("crates/spolia/Cargo.toml").is_file()
        && root.join("crates/spolia-cli/Cargo.toml").is_file()
        && root.join(".gitignore").is_file();
    let base_root = if in_workspace { root.clone() } else { manifest };
    let mut paths = Vec::new();
    if in_workspace {
        for name in [
            "spolia",
            "spolia-cli",
            "spolia-ffi",
            "spolia-py",
            "spolia-node",
        ] {
            collect_rs_files(&root.join("crates").join(name).join("src"), &mut paths);
        }
    } else {
        collect_rs_files(&base_root.join("src"), &mut paths);
    }
    paths.sort();
    assert!(!paths.is_empty());
    (base_root, paths)
}

fn has_preceding_test_attr(toks: &[(String, usize)], mut idx: usize) -> bool {
    while idx > 0 {
        let prev = toks[idx - 1].0.as_str();
        if matches!(prev, "pub" | "async" | "unsafe" | "const" | "extern") || prev.starts_with('"')
        {
            idx -= 1;
            continue;
        }
        if prev == ")" {
            let mut p = 1usize;
            idx -= 1;
            while idx > 0 && p > 0 {
                idx -= 1;
                if toks[idx].0 == ")" {
                    p += 1;
                } else if toks[idx].0 == "(" {
                    p -= 1;
                }
            }
            continue;
        }
        if prev == "]" {
            let close = idx - 1;
            let mut b = 1usize;
            idx -= 1;
            while idx > 0 && b > 0 {
                idx -= 1;
                if toks[idx].0 == "]" {
                    b += 1;
                } else if toks[idx].0 == "[" {
                    b -= 1;
                }
            }
            if idx > 0 && toks[idx - 1].0 == "#" {
                if close > idx && toks[close - 1].0 == "test" {
                    return true;
                }
                idx -= 1;
                continue;
            }
        }
        break;
    }
    false
}

#[test]
fn shackle_zero_large_exact_token_clones_in_core_src() {
    let (base_root, paths) = collect_core_src_paths();

    let files: Vec<(String, Vec<(String, usize)>)> = paths
        .into_iter()
        .filter_map(|p| {
            let rel = p
                .strip_prefix(&base_root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            if rel == "crates/spolia-cli/src/tests.rs" {
                return None;
            }
            let raw = fs::read_to_string(&p).expect("read src file");
            let toks = strip_cfg_test_items(lex_rust_tokens(&raw));
            Some((rel, toks))
        })
        .collect();

    let mut seen: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
    for (file_idx, (rel, toks)) in files.iter().enumerate() {
        if toks.len() < MAX_EXACT_CLONE_TOKENS {
            continue;
        }
        for start in 0..=toks.len() - MAX_EXACT_CLONE_TOKENS {
            let win = &toks[start..start + MAX_EXACT_CLONE_TOKENS];
            let h = hash_token_window(win);
            let bucket = seen.entry(h).or_default();
            for &(prev_file, prev_start) in bucket.iter() {
                if prev_file == file_idx && start.abs_diff(prev_start) < MAX_EXACT_CLONE_TOKENS {
                    continue;
                }
                let prev_toks = &files[prev_file].1;
                let prev_win = &prev_toks[prev_start..prev_start + MAX_EXACT_CLONE_TOKENS];
                if win.iter().zip(prev_win).all(|(a, b)| a.0 == b.0) {
                    let preview: String = win
                        .iter()
                        .take(18)
                        .map(|(t, _)| t.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    panic!(
                        "duplicate code fragment (>= {MAX_EXACT_CLONE_TOKENS} exact tokens) detected:\n  A: {}:{}-{}\n  B: {}:{}-{}\n  preview: {preview} ...",
                        files[prev_file].0,
                        prev_win[0].1,
                        prev_win[MAX_EXACT_CLONE_TOKENS - 1].1,
                        rel,
                        win[0].1,
                        win[MAX_EXACT_CLONE_TOKENS - 1].1,
                    );
                }
            }
            bucket.push((file_idx, start));
        }
    }
}

#[test]
fn shackle_production_functions_stay_below_180_lines() {
    let (base_root, paths) = collect_core_src_paths();
    let mut violations = Vec::new();
    for p in paths {
        let rel = p
            .strip_prefix(&base_root)
            .unwrap_or(&p)
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "crates/spolia-cli/src/tests.rs" || rel.ends_with("/whitebox_tests.rs") {
            continue;
        }
        let raw = fs::read_to_string(&p).expect("read src file");
        let toks = strip_cfg_test_items(lex_rust_tokens(&raw));
        let n = toks.len();
        for i in 0..n {
            if toks[i].0 != "fn" {
                continue;
            }
            let Some((fn_name, _)) = toks.get(i + 1) else {
                continue;
            };
            if !fn_name
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                || has_preceding_test_attr(&toks, i)
            {
                continue;
            }
            let mut paren = 0usize;
            let mut bracket = 0usize;
            let mut j = i + 2;
            while j < n {
                match toks[j].0.as_str() {
                    "(" => paren += 1,
                    ")" => paren = paren.saturating_sub(1),
                    "[" => bracket += 1,
                    "]" => bracket = bracket.saturating_sub(1),
                    ";" if paren == 0 && bracket == 0 => break,
                    "{" if paren == 0 && bracket == 0 => {
                        let mut brace = 1usize;
                        let mut k = j + 1;
                        while k < n && brace > 0 {
                            match toks[k].0.as_str() {
                                "{" => brace += 1,
                                "}" => brace -= 1,
                                _ => {}
                            }
                            k += 1;
                        }
                        let close_idx = k.saturating_sub(1);
                        let span = toks[close_idx].1.saturating_sub(toks[i].1) + 1;
                        if span >= MAX_PROD_FN_LINES {
                            violations.push(format!(
                                "{rel}:{} fn {fn_name} spans {span} lines (limit < {MAX_PROD_FN_LINES})",
                                toks[i].1
                            ));
                        }
                        break;
                    }
                    _ => {}
                }
                j += 1;
            }
        }
    }
    assert!(
        violations.is_empty(),
        "production functions reaching >= {MAX_PROD_FN_LINES} lines detected:\n  {}",
        violations.join("\n  ")
    );
}

#[test]
fn strip_cfg_test_items_preserves_code_after_inline_test_attrs() {
    let sample = r#"
        #[cfg(test)]
        pub(crate) use foo::bar;
        pub fn prod_alpha() -> u8 { 1 }
        #[cfg(test)]
        const FIXTURE: S = S { a: 1 };
        #[cfg(all(test, feature = "embedded-o200k"))]
        fn gated_test_helper() -> u8 { 9 }
        #[cfg(test)]
        #[expect(dead_code)]
        fn test_helper() -> [u8; 4] { let x = 0; [x; 4] }
        pub fn prod_beta() -> u8 { 2 }
        #[cfg(test)]
        mod tests;
        pub fn prod_gamma() -> u8 { 3 }
        #[cfg(test)]
        mod inline_tests {
            fn inner() { let _ = 1; }
        }
        pub fn prod_delta() -> u8 { 4 }
    "#;
    let stripped: Vec<String> = strip_cfg_test_items(lex_rust_tokens(sample))
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    assert!(stripped.iter().any(|t| t == "prod_alpha"));
    assert!(stripped.iter().any(|t| t == "prod_beta"));
    assert!(stripped.iter().any(|t| t == "prod_gamma"));
    assert!(stripped.iter().any(|t| t == "prod_delta"));
    assert!(!stripped.iter().any(|t| t == "FIXTURE"));
    assert!(!stripped.iter().any(|t| t == "gated_test_helper"));
    assert!(!stripped.iter().any(|t| t == "test_helper"));
    assert!(!stripped.iter().any(|t| t == "inline_tests"));
    assert!(!stripped.iter().any(|t| t == "inner"));
    assert!(!stripped.iter().any(|t| t == "bar"));
}
