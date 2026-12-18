//! Mechanical architectural shackles enforcing a strictly acyclic top-level and intra-module DAG.
//!
//! Guards top-level module rank monotonicity (`error`|`types` -> `locale`|`tokenizer` -> `registry`
//! -> `media`|`harness` -> `tools` -> `protocols` -> `json_ingress` -> `pipeline` -> `engine`),
//! sibling acyclicity across `media`, `json_ingress`, `harness`, `pipeline`, and `types`,
//! unidirectional protocol helper boundaries, and zero non-`mod.rs` trampolines.

#![forbid(unsafe_code)]

mod common;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use common::strip_comments_and_strings;

fn spolia_src_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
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

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn read_ident(bytes: &[u8], start: usize) -> (&str, usize) {
    let mut end = start;
    while end < bytes.len() && is_ident_char(bytes[end]) {
        end += 1;
    }
    (std::str::from_utf8(&bytes[start..end]).unwrap_or(""), end)
}

/// Extracts all top-level module identifiers referenced via `crate::<mod>` (including `crate::{a, b}`).
fn extract_crate_targets(stripped: &str) -> BTreeSet<String> {
    let mut targets = BTreeSet::new();
    let bytes = stripped.as_bytes();
    let needle = b"crate::";
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            if prev_ok {
                let mut j = i + needle.len();
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'{' {
                    j += 1;
                    let mut depth = 1usize;
                    while j < bytes.len() && depth > 0 {
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if depth == 1 && j < bytes.len() && is_ident_char(bytes[j]) {
                            let (id, next) = read_ident(bytes, j);
                            targets.insert(id.to_string());
                            j = next;
                            continue;
                        }
                        if j < bytes.len() {
                            match bytes[j] {
                                b'{' => depth += 1,
                                b'}' => depth -= 1,
                                _ => {}
                            }
                            j += 1;
                        }
                    }
                    i = j;
                    continue;
                }
                let (id, next) = read_ident(bytes, j);
                if !id.is_empty() {
                    targets.insert(id.to_string());
                }
                i = next;
                continue;
            }
        }
        i += 1;
    }
    targets
}

/// Extracts sibling module names referenced via `super::<sib>` or `crate::<parent>::<sib>`.
fn extract_sibling_targets(
    stripped: &str,
    parent_mod: &str,
    siblings: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut targets = BTreeSet::new();
    let bytes = stripped.as_bytes();
    let prefixes = [format!("crate::{parent_mod}::"), "super::".to_string()];

    for prefix in &prefixes {
        let pbytes = prefix.as_bytes();
        let mut i = 0usize;
        while i + pbytes.len() <= bytes.len() {
            if &bytes[i..i + pbytes.len()] == pbytes {
                let prev_ok = i == 0 || !is_ident_char(bytes[i - 1]);
                if prev_ok {
                    let mut j = i + pbytes.len();
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    let (id, next) = read_ident(bytes, j);
                    if siblings.contains(id) {
                        targets.insert(id.to_string());
                    }
                    i = next;
                    continue;
                }
            }
            i += 1;
        }
    }
    targets
}

fn top_level_rank(module_name: &str) -> Option<u8> {
    match module_name {
        "error" | "types" => Some(0),
        "locale" | "tokenizer" => Some(1),
        "registry" => Some(2),
        "media" | "harness" => Some(3),
        "tools" => Some(4),
        "protocols" => Some(5),
        "json_ingress" => Some(6),
        "pipeline" => Some(7),
        "engine" => Some(8),
        _ => None,
    }
}

#[test]
fn shackle_top_level_module_graph_is_strictly_ranked_dag() {
    let src_root = spolia_src_root();
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    assert!(!files.is_empty());

    let mut violations = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(&src_root)
            .expect("strip src prefix")
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "lib.rs" {
            continue;
        }
        let own_mod = rel
            .split('/')
            .next()
            .expect("top-level segment")
            .trim_end_matches(".rs");
        let own_rank = top_level_rank(own_mod)
            .unwrap_or_else(|| panic!("unranked top-level module `{own_mod}` in {rel}"));
        let raw = fs::read_to_string(&path).expect("read src file");
        let stripped = strip_comments_and_strings(&raw);
        for target in extract_crate_targets(&stripped) {
            if target == own_mod {
                continue;
            }
            if let Some(target_rank) = top_level_rank(&target)
                && target_rank >= own_rank
            {
                violations.push(format!(
                    "{rel} (rank {own_rank}: {own_mod}) -> crate::{target} (rank {target_rank})"
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "top-level DAG rank violations detected:\n  {}",
        violations.join("\n  ")
    );
}

fn check_submodule_dir_is_acyclic(subdir: &str) -> Result<(), String> {
    let dir = spolia_src_root().join(subdir);
    let mut entries = Vec::new();
    collect_rs_files(&dir, &mut entries);
    let mut siblings = BTreeSet::new();
    let mut file_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    for path in entries {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if stem == "mod" {
            continue;
        }
        siblings.insert(stem.to_string());
        file_map.insert(stem.to_string(), path);
    }
    if siblings.is_empty() {
        return Err(format!("expected sibling files in src/{subdir}/"));
    }

    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut indegree: BTreeMap<String, usize> =
        siblings.iter().map(|s| (s.clone(), 0usize)).collect();
    for (node, path) in &file_map {
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let stripped = strip_comments_and_strings(&raw);
        let deps = extract_sibling_targets(&stripped, subdir, &siblings);
        for dep in deps {
            if dep == *node {
                continue;
            }
            if adj.entry(dep).or_default().insert(node.clone()) {
                *indegree.entry(node.clone()).or_default() += 1;
            }
        }
    }

    let mut queue: VecDeque<String> = indegree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut visited = 0usize;
    while let Some(u) = queue.pop_front() {
        visited += 1;
        if let Some(nexts) = adj.get(&u) {
            for v in nexts {
                if let Some(deg) = indegree.get_mut(v) {
                    *deg -= 1;
                    if *deg == 0 {
                        queue.push_back(v.clone());
                    }
                }
            }
        }
    }
    if visited != siblings.len() {
        let cyclic: Vec<String> = indegree
            .into_iter()
            .filter(|&(_, deg)| deg > 0)
            .map(|(k, _)| k)
            .collect();
        return Err(format!(
            "intra-module dependency cycle detected in src/{subdir}/ involving: {}",
            cyclic.join(", ")
        ));
    }
    Ok(())
}

#[test]
fn shackle_media_and_json_ingress_sibling_graphs_are_acyclic() {
    check_submodule_dir_is_acyclic("media").expect("src/media/ must be acyclic");
    check_submodule_dir_is_acyclic("json_ingress").expect("src/json_ingress/ must be acyclic");
    check_submodule_dir_is_acyclic("harness").expect("src/harness/ must be acyclic");
    check_submodule_dir_is_acyclic("pipeline").expect("src/pipeline/ must be acyclic");
    check_submodule_dir_is_acyclic("types").expect("src/types/ must be acyclic");
    check_submodule_dir_is_acyclic("engine").expect("src/engine/ must be acyclic");
}

#[test]
fn shackle_decoupled_protocol_helpers_stay_unidirectional() {
    let protocols_dir = spolia_src_root().join("protocols");
    let siblings: BTreeSet<String> = ["responses_preextract", "stream_media_anthropic"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let cases = [
        ("responses_preextract_item.rs", "responses_preextract"),
        ("stream_media_anthropic_blocks.rs", "stream_media_anthropic"),
        ("stream_media_gemini.rs", "stream_media_anthropic"),
    ];
    for (file, disallowed) in cases {
        let raw = fs::read_to_string(protocols_dir.join(file)).expect("read protocol helper");
        let stripped = strip_comments_and_strings(&raw);
        let deps = extract_sibling_targets(&stripped, "protocols", &siblings);
        assert!(
            !deps.contains(disallowed),
            "protocols/{file} must not reference sibling `{disallowed}` (found: {deps:?})"
        );
    }
}

#[test]
fn shackle_zero_non_mod_reexport_trampolines_in_core_src() {
    let src_root = spolia_src_root();
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);

    let mut violations = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(&src_root)
            .expect("strip src prefix")
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "lib.rs" || rel.ends_with("/mod.rs") || rel == "protocols/extensions.rs" {
            continue;
        }
        let raw = fs::read_to_string(&path).expect("read src file");
        let stripped = strip_comments_and_strings(&raw);
        let lines: Vec<&str> = stripped.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim_start();
            let is_reexport = trimmed.starts_with("pub use ")
                || trimmed.starts_with("pub(crate) use ")
                || trimmed.starts_with("pub(super) use ");
            if !is_reexport {
                continue;
            }
            // Collect full statement through `;` so multi-line `pub use` imports are inspected whole.
            let mut stmt = String::new();
            for l in &lines[idx..(idx + 12).min(lines.len())] {
                stmt.push_str(l.trim());
                stmt.push(' ');
                if l.contains(';') {
                    break;
                }
            }
            // Allow single-identifier same-file `macro_rules!` visibility export (`pub(crate) use impl_*;`).
            if stmt.contains("::") {
                violations.push(format!("{rel}:{}: {}", idx + 1, stmt.trim()));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "non-mod.rs re-export trampolines detected (import directly from canonical module or facade mod.rs):\n  {}",
        violations.join("\n  ")
    );
}
