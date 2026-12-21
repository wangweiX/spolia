//! Repository-wide mechanical architectural shackles and code-hygiene guards.
//!
//! Enforces line-count ceilings, idiomatic module docs, zero legacy headers, framework isolation,
//! static regex accounting, facade encapsulation, and domain-pure naming.

#![forbid(unsafe_code)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{
    all_crate_rs_roots, collect_files_with_ext, count_prod_and_cfg_test_lines,
    is_workspace_checkout, manifest_dir, spolia_crate_root, strip_comments_and_strings,
    workspace_root,
};

fn core_src_rs_files() -> Vec<PathBuf> {
    let mut rs_files = Vec::new();
    collect_files_with_ext(&spolia_crate_root().join("src"), "rs", &mut rs_files);
    rs_files
}

fn collect_all_repo_text_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(name_str.as_ref(), "target" | ".git" | ".idea") {
                continue;
            }
            collect_all_repo_text_files(&path, out);
        } else {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if name_str == ".DS_Store"
                || matches!(ext, "gz" | "png" | "webp" | "jpg" | "jpeg" | "gif" | "ico")
            {
                continue;
            }
            out.push(path);
        }
    }
}

#[test]
fn shackle_all_rust_files_within_600_lines_and_have_idiomatic_module_docs() {
    let root = workspace_root();
    let in_workspace = is_workspace_checkout(&root);
    let crate_root = spolia_crate_root();
    let mut rs_files = Vec::new();
    for dir in all_crate_rs_roots() {
        collect_files_with_ext(&dir, "rs", &mut rs_files);
    }
    assert!(!rs_files.is_empty());

    let base_root = if in_workspace {
        root.clone()
    } else {
        crate_root.clone()
    };
    for path in rs_files {
        let content = fs::read_to_string(&path).expect("read rs file");
        let lines: Vec<&str> = content.lines().collect();
        let rel = path
            .strip_prefix(&base_root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let is_test_or_example = rel.starts_with("tests/")
            || rel.contains("/tests/")
            || rel.starts_with("examples/")
            || rel.contains("/examples/")
            || rel.ends_with("/whitebox_tests.rs")
            || rel.ends_with("spolia-cli/src/tests.rs");
        if is_test_or_example {
            assert!(
                lines.len() < 600,
                "{} must stay strictly below 600 lines ({} lines)",
                path.display(),
                lines.len()
            );
        } else {
            let (prod_lines, test_lines) = count_prod_and_cfg_test_lines(&content);
            assert!(
                prod_lines < 600,
                "{} production lines must stay strictly below 600 ({prod_lines} prod, {test_lines} cfg(test))",
                path.display(),
            );
            assert!(
                test_lines < 600,
                "{} inline #[cfg(test)] lines must stay strictly below 600 ({test_lines} lines)",
                path.display(),
            );
            assert!(
                lines.len() < 800,
                "{} total lines must stay strictly below 800 ({} total: {prod_lines} prod + {test_lines} cfg(test))",
                path.display(),
                lines.len()
            );
        }
        assert!(
            lines.first().is_some_and(|line| line.starts_with("//!")),
            "{} must begin with idiomatic Rust //! module-level documentation",
            path.display()
        );
    }

    let check_dirs: Vec<PathBuf> = if in_workspace {
        vec![
            root.join("crates/spolia/src"),
            root.join("crates/spolia-cli/src"),
            root.join("crates/spolia/tests"),
            root.join("crates/spolia/examples"),
        ]
    } else {
        vec![
            crate_root.join("src"),
            crate_root.join("tests"),
            crate_root.join("examples"),
        ]
    };
    for dir in check_dirs {
        let mut dir_files = Vec::new();
        collect_files_with_ext(&dir, "rs", &mut dir_files);
        assert!(
            !dir_files.is_empty(),
            "{} must contain Rust files",
            dir.display()
        );
    }

    for rel in [
        "src/media/part_resolvers.rs",
        "src/media/part_resolvers_av.rs",
    ] {
        let content = fs::read_to_string(crate_root.join(rel)).expect("read modality resolver");
        let (prod_lines, _) = count_prod_and_cfg_test_lines(&content);
        assert!(
            prod_lines < 450,
            "{rel} production lines must stay strictly below 450 after modality split ({prod_lines} lines)"
        );
    }
}

#[test]
fn shackle_repo_has_zero_legacy_header_markers_and_ignores_idea() {
    let root = workspace_root();
    let in_workspace = is_workspace_checkout(&root);
    let scan_root = if in_workspace {
        root.clone()
    } else {
        manifest_dir()
    };
    let forbidden_markers: Vec<String> = ["INPUT", "OUTPUT", "POS", "PROTOCOL"]
        .into_iter()
        .map(|tag| format!("[{tag}]:"))
        .collect();

    let mut files = Vec::new();
    collect_all_repo_text_files(&scan_root, &mut files);
    assert!(!files.is_empty());

    for path in files {
        let content = fs::read_to_string(&path).expect("read repository text file");
        for marker in &forbidden_markers {
            assert!(
                !content.contains(marker),
                "{} must not contain legacy header marker '{marker}'",
                path.display()
            );
        }
    }

    if in_workspace {
        let gitignore = fs::read_to_string(root.join(".gitignore")).expect("read .gitignore");
        assert!(
            gitignore.lines().any(|line| line.trim() == ".idea/"),
            ".gitignore must ignore .idea/"
        );
    }
}

#[test]
fn shackle_generic_harness_engine_has_zero_framework_literals() {
    let crate_root = spolia_crate_root();
    let forbidden = "openclaw claude codex cursorrules cursor_ide windsurf roocode cline aider copilot qwen deepseek gemini magpie alma opencode";
    for rel in [
        "src/harness/fence_scanner.rs",
        "src/harness/span_tracker.rs",
        "src/harness/rule_exec.rs",
        "src/harness/rule_exec_xml.rs",
        "src/harness/splitter.rs",
    ] {
        let body_lower = fs::read_to_string(crate_root.join(rel))
            .expect("read harness engine file")
            .to_ascii_lowercase();
        for kw in forbidden.split_whitespace() {
            assert!(
                !body_lower.contains(kw),
                "{rel} must not contain hardcoded framework literal '{kw}'"
            );
        }
    }
}

#[test]
fn shackle_fence_state_machine_lives_only_in_fence_scanner() {
    for path in core_src_rs_files() {
        if path.file_name().and_then(|n| n.to_str()) == Some("fence_scanner.rs") {
            continue;
        }
        let content = fs::read_to_string(&path).expect("read src file");
        for state_var in ["fence_char", "fence_len"] {
            assert!(
                !content.contains(state_var),
                "{} must reuse harness::fence_scanner instead of duplicating '{state_var}'",
                path.display()
            );
        }
    }
}

#[test]
fn shackle_all_static_lazylock_regexes_are_accounted_for() {
    let mut total_static_regexes = 0usize;
    for path in core_src_rs_files() {
        let content = fs::read_to_string(&path).expect("read src file");
        let stripped = strip_comments_and_strings(&content);
        for line in stripped.lines() {
            let t = line.trim_start();
            if t.starts_with("static ")
                || t.starts_with("pub(crate) static ")
                || t.starts_with("pub static ")
            {
                assert!(
                    !t.contains(": LazyLock<Option<Regex>>"),
                    "{}",
                    path.display()
                );
                total_static_regexes += usize::from(t.contains(": LazyLock<Regex>"));
            }
        }
    }
    assert_eq!(
        total_static_regexes, 56,
        "register all LazyLock<Regex> statics in lib.rs"
    );
}

#[test]
fn shackle_zero_allow_attributes_and_zero_thread_locals_in_core_src() {
    for path in core_src_rs_files() {
        let content = fs::read_to_string(&path).expect("read src file");
        let stripped = strip_comments_and_strings(&content);
        assert!(
            !stripped.contains("#[allow("),
            "{} must not use #[allow(...)] suppressions in core src",
            path.display()
        );
        assert!(
            !stripped.contains("thread_local!"),
            "{} must not use thread_local! state in core src",
            path.display()
        );
    }
}

#[test]
fn shackle_deep_module_facades_do_not_leak_leaf_pub_mods() {
    let crate_root = spolia_crate_root();
    let lib_rs = strip_comments_and_strings(
        &fs::read_to_string(crate_root.join("src/lib.rs")).expect("read lib.rs"),
    );
    for m in "engine error locale harness json_ingress media pipeline tools".split_whitespace() {
        let forbidden = format!("pub mod {m};");
        assert!(
            !lib_rs.lines().any(|l| l.trim() == forbidden),
            "lib.rs must keep internal modules private rather than exposing `{forbidden}`"
        );
    }

    for sub in "engine harness json_ingress media pipeline tokenizer tools".split_whitespace() {
        let rel = format!("src/{sub}/mod.rs");
        let content = strip_comments_and_strings(
            &fs::read_to_string(crate_root.join(&rel)).expect("read facade mod.rs"),
        );
        for line in content.lines() {
            assert!(
                !line.trim_start().starts_with("pub mod "),
                "{rel} must not leak leaf `pub mod`: {line}"
            );
        }
    }

    let proto_mod = strip_comments_and_strings(
        &fs::read_to_string(crate_root.join("src/protocols/mod.rs"))
            .expect("read protocols/mod.rs"),
    );
    for line in proto_mod.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("pub mod ") {
            assert_eq!(
                trimmed, "pub mod extensions;",
                "protocols/mod.rs may only expose `pub mod extensions;`, found: {line}"
            );
        }
    }
}

fn visitor_member_rank(trimmed: &str) -> Option<(u8, &'static str)> {
    const TABLE: &[(&str, u8, &str)] = &[
        ("type Value", 0, "type Value"),
        ("fn expecting", 1, "fn expecting"),
        ("impl_ignore_numbers_bool!", 2, "visit_bool"),
        ("fn visit_bool", 2, "visit_bool"),
        ("fn visit_i64", 3, "visit_i64"),
        ("fn visit_u64", 4, "visit_u64"),
        ("fn visit_f64", 5, "visit_f64"),
        ("fn visit_string", 8, "visit_string"),
        ("impl_ignore_str!", 6, "visit_str"),
        ("fn visit_str", 6, "visit_str"),
        ("fn visit_borrowed_str", 7, "visit_borrowed_str"),
        ("impl_ignore_unit!", 9, "visit_unit"),
        ("fn visit_unit", 9, "visit_unit"),
        ("impl_ignore_seq!", 10, "visit_seq"),
        ("fn visit_seq", 10, "visit_seq"),
        ("impl_ignore_map!", 11, "visit_map"),
        ("fn visit_map", 11, "visit_map"),
    ];
    TABLE
        .iter()
        .find(|&&(prefix, _, _)| trimmed.starts_with(prefix))
        .map(|&(_, rank, label)| (rank, label))
}

#[test]
fn shackle_serde_visitor_member_order_and_zero_where_fn_lifetime_smells() {
    let mut rs_files = Vec::new();
    for dir in all_crate_rs_roots() {
        collect_files_with_ext(&dir, "rs", &mut rs_files);
    }

    let mut visitor_impls_checked = 0usize;
    for path in &rs_files {
        let content = fs::read_to_string(path).expect("read rs file");
        let stripped = strip_comments_and_strings(&content);
        let lines: Vec<&str> = stripped.lines().collect();

        // 1. Enforce canonical serde::de::Visitor member order across every Visitor impl.
        let mut idx = 0usize;
        while idx < lines.len() {
            let trimmed = lines[idx].trim();
            if trimmed.starts_with("impl") {
                let impl_line = idx + 1;
                let mut header = String::new();
                let mut end_hdr = idx;
                while end_hdr < (idx + 8).min(lines.len()) {
                    header.push_str(lines[end_hdr].trim());
                    header.push(' ');
                    if lines[end_hdr].contains('{') || lines[end_hdr].contains(';') {
                        break;
                    }
                    end_hdr += 1;
                }
                if header.contains('{')
                    && (header.contains("Visitor<'de>") || header.contains("Visitor<'_>"))
                {
                    visitor_impls_checked += 1;
                    let mut depth = 0usize;
                    for l in &lines[idx..=end_hdr] {
                        depth += l.bytes().filter(|&b| b == b'{').count();
                        depth = depth.saturating_sub(l.bytes().filter(|&b| b == b'}').count());
                    }
                    let mut prev: Option<(u8, &'static str, usize)> = None;
                    idx = end_hdr + 1;
                    while idx < lines.len() && depth > 0 {
                        let line = lines[idx];
                        let t = line.trim();
                        if depth == 1
                            && let Some((rank, label)) = visitor_member_rank(t)
                        {
                            if let Some((prev_rank, prev_label, prev_line)) = prev {
                                assert!(
                                    rank > prev_rank,
                                    "{}:{} Visitor member `{label}` appears after `{prev_label}` (line {prev_line}); impl started at line {impl_line}",
                                    path.display(),
                                    idx + 1
                                );
                            }
                            prev = Some((rank, label, idx + 1));
                        }
                        depth += line.bytes().filter(|&b| b == b'{').count();
                        depth = depth.saturating_sub(line.bytes().filter(|&b| b == b'}').count());
                        idx += 1;
                    }
                    continue;
                }
            }
            idx += 1;
        }

        // 2. Reject single-param `fn foo<'a, ..., F>(...) where F: Fn*(&'a ...)` when return type
        //    has no `'a` (preventing IntelliJ RustRover needless-lifetime inspection regressions).
        for (line_idx, line) in lines.iter().enumerate() {
            let t = line.trim();
            if !(t.starts_with("fn ") || t.starts_with("pub ") && t.contains(" fn "))
                || !t.contains("<'")
            {
                continue;
            }
            let mut sig = String::new();
            for l in &lines[line_idx..(line_idx + 10).min(lines.len())] {
                sig.push_str(l.trim());
                sig.push(' ');
                if l.contains('{') || l.contains(';') {
                    break;
                }
            }
            if let Some((head, where_part)) = sig.split_once(" where ")
                && (where_part.contains("Fn(&'")
                    || where_part.contains("FnMut(&'")
                    || where_part.contains("FnOnce(&'"))
            {
                let ret_has_lt = head
                    .split_once("->")
                    .is_some_and(|(_, ret)| ret.contains('\''));
                assert!(
                    ret_has_lt,
                    "{}:{} function binds closure lifetime in `where` clause without returning that lifetime; use HRTB or an Iterator: {sig}",
                    path.display(),
                    line_idx + 1
                );
            }
        }
    }
    assert!(
        visitor_impls_checked >= 18,
        "expected >= 18 Visitor impls checked, got {visitor_impls_checked}"
    );
}

#[test]
fn shackle_zero_iteration_or_ticket_naming_in_files_and_functions() {
    let mut rs_files = Vec::new();
    for dir in all_crate_rs_roots() {
        collect_files_with_ext(&dir, "rs", &mut rs_files);
    }

    let forbidden_file_tokens = [
        "wave", "phase", "sprint", "hotfix", "wip", "tmp", "temp", "todo", "fixme", "patch",
        "ticket", "issue",
    ];
    let numbered_file_prefixes = ["wave", "phase", "step", "sprint"];
    let forbidden_fn_prefixes = [
        "wave", "new0", "schema0", "perf0", "sec0", "arch0", "cq0", "ext0", "cfg0", "idiom0",
    ];

    for path in &rs_files {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        for seg in stem.split(['_', '-']) {
            assert!(
                !forbidden_file_tokens.contains(&seg),
                "{} filename must use domain terminology instead of process/iteration token '{seg}'",
                path.display()
            );
            for pfx in numbered_file_prefixes {
                if let Some(rest) = seg.strip_prefix(pfx) {
                    assert!(
                        rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()),
                        "{} filename must not use numbered iteration label '{seg}'",
                        path.display()
                    );
                }
            }
        }

        let content = fs::read_to_string(path).expect("read rs file");
        let stripped = strip_comments_and_strings(&content);
        for (line_idx, line) in stripped.lines().enumerate() {
            let trimmed = line.trim_start();
            let after_fn = trimmed
                .strip_prefix("fn ")
                .or_else(|| trimmed.strip_prefix("pub fn "))
                .or_else(|| trimmed.strip_prefix("pub(crate) fn "));
            if let Some(rest) = after_fn {
                let ident_lower = rest
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .next()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                for pfx in forbidden_fn_prefixes {
                    assert!(
                        !ident_lower.starts_with(pfx),
                        "{}:{} function `{ident_lower}` must use domain naming instead of ticket prefix '{pfx}'",
                        path.display(),
                        line_idx + 1
                    );
                }
            }
        }
    }
}

#[test]
fn lexer_ignores_comment_and_string_braces_and_splits_cfg_test_budget() {
    let sample = concat!(
        "//! Doc\n",
        "impl<'de> Visitor<'de> for Demo {\n",
        "    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {\n",
        "        let _a = \"expected { or }\"; // trailing { comment\n",
        "        let _b = r#\"{ raw }\"#; /* nested { /* } */ } */\n",
        "        let _c = (b'{', '\\'', '🚀', \"#[cfg(test)]\\nfn fake() {}\");\n",
        "        f.write_str(\"ok\")\n",
        "    }\n",
        "}\n",
        "#[cfg(test)]\n",
        "use std::fmt;\n",
        "/// helper doc\n",
        "#[cfg(all(test, feature = \"embedded-o200k\"))]\n",
        "fn helper() {\n",
        "    let _ = 1;\n",
        "}\n",
        "#[cfg(test)]\n",
        "mod tests {\n",
        "    #[test]\n",
        "    fn t() {}\n",
        "}\n",
    );
    let stripped = strip_comments_and_strings(sample);
    assert_eq!(stripped.lines().count(), sample.lines().count());
    assert!(stripped.contains("Visitor<'de>"));
    assert!(stripped.contains("Formatter<'_>"));
    let open_braces: usize = stripped.bytes().filter(|&b| b == b'{').count();
    let close_braces: usize = stripped.bytes().filter(|&b| b == b'}').count();
    assert_eq!(open_braces, close_braces);
    assert_eq!(open_braces, 5);

    let (prod_lines, test_lines) = count_prod_and_cfg_test_lines(sample);
    assert_eq!(prod_lines, 9);
    assert_eq!(test_lines, 12);
    assert_eq!(prod_lines + test_lines, sample.lines().count());

    let inner_test = "//! wb\n#![forbid(unsafe_code)]\n#![cfg(test)]\nfn only_test() {}\n";
    assert_eq!(count_prod_and_cfg_test_lines(inner_test), (0, 4));
}
