//! Repository-wide documentation policy, secret/path hygiene, and polyglot packaging shackles.
//!
//! Enforces a single root `AGENTS.md` with zero `CLAUDE.md` files, byte-identical legal files
//! and C/Go headers, FFI `unsafe` isolation, packaging version parity, and zero local paths or keys.

#![forbid(unsafe_code)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{
    collect_files_with_ext, is_workspace_checkout, manifest_dir, strip_comments_and_strings,
    workspace_root,
};

const WORKSPACE_CRATES: [&str; 5] = [
    "crates/spolia",
    "crates/spolia-cli",
    "crates/spolia-ffi",
    "crates/spolia-py",
    "crates/spolia-node",
];

fn collect_repo_text_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(
                name_str.as_ref(),
                "target" | ".git" | ".idea" | "dist" | "prebuilt" | "prebuilds"
            ) {
                continue;
            }
            collect_repo_text_files(&path, out);
        } else {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if name_str == ".DS_Store"
                || matches!(
                    ext,
                    "gz" | "png"
                        | "webp"
                        | "jpg"
                        | "jpeg"
                        | "gif"
                        | "ico"
                        | "node"
                        | "so"
                        | "dylib"
                        | "dll"
                        | "a"
                        | "lib"
                        | "whl"
                        | "tgz"
                        | "zip"
                )
            {
                continue;
            }
            out.push(path);
        }
    }
}

#[test]
fn shackle_single_root_agents_md_and_zero_claude_md_files() {
    let root = workspace_root();
    if !is_workspace_checkout(&root) {
        return;
    }

    for required in [
        "AGENTS.md",
        "README.md",
        "README.zh-CN.md",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
        ".github/dependabot.yml",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/release.yml",
        ".github/workflows/pages.yml",
        ".github/ISSUE_TEMPLATE/config.yml",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
        "docs/demo/multimodal_request.json",
    ] {
        let content = fs::read_to_string(root.join(required)).unwrap_or_else(|e| {
            panic!("workspace missing required doc/governance file {required}: {e}")
        });
        assert!(
            !content.trim().is_empty(),
            "workspace file {required} must be non-empty"
        );
    }

    let advisory_url = "https://github.com/wangweiX/spolia/security/advisories/new";
    for security_doc in ["SECURITY.md", ".github/ISSUE_TEMPLATE/config.yml"] {
        let content = fs::read_to_string(root.join(security_doc))
            .unwrap_or_else(|e| panic!("failed to read {security_doc}: {e}"));
        assert!(
            content.contains(advisory_url),
            "{security_doc} must link GitHub Private Vulnerability Reporting ({advisory_url})"
        );
    }

    let dependabot = fs::read_to_string(root.join(".github/dependabot.yml"))
        .expect("read .github/dependabot.yml");
    assert!(
        dependabot.contains("package-ecosystem: \"cargo\"")
            && dependabot.contains("package-ecosystem: \"github-actions\""),
        ".github/dependabot.yml must monitor both cargo and github-actions ecosystems"
    );

    let mut files = Vec::new();
    collect_repo_text_files(&root, &mut files);
    assert!(!files.is_empty());

    let root_agents = root.join("AGENTS.md");
    for path in files {
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        assert_ne!(
            file_name,
            "claude.md",
            "CLAUDE.md files are disallowed; remove {}",
            path.display()
        );
        if matches!(file_name.as_str(), "agents.md" | "agent.md") {
            assert_eq!(
                path,
                root_agents,
                "only a single root AGENTS.md is allowed; remove {}",
                path.display()
            );
        }
    }
}

#[test]
fn shackle_subcrate_legal_files_match_workspace_root() {
    let legal_files = ["LICENSE-MIT", "LICENSE-APACHE", "NOTICE"];
    let root = workspace_root();
    if !is_workspace_checkout(&root) {
        let local = manifest_dir();
        for name in legal_files {
            let content = fs::read_to_string(local.join(name))
                .unwrap_or_else(|e| panic!("standalone crate missing {name}: {e}"));
            assert!(!content.trim().is_empty(), "{name} must be non-empty");
        }
        return;
    }

    for name in legal_files {
        let root_bytes =
            fs::read(root.join(name)).unwrap_or_else(|e| panic!("missing root {name}: {e}"));
        assert!(!root_bytes.is_empty(), "root {name} must be non-empty");
        if name == "LICENSE-APACHE" {
            let text = std::str::from_utf8(&root_bytes).expect("LICENSE-APACHE utf8");
            assert!(
                text.contains("APPENDIX: How to apply the Apache License to your work."),
                "LICENSE-APACHE must retain canonical verbatim Apache-2.0 text"
            );
        }
        for crate_rel in WORKSPACE_CRATES {
            let sub_path = root.join(crate_rel).join(name);
            let sub_bytes =
                fs::read(&sub_path).unwrap_or_else(|e| panic!("missing {crate_rel}/{name}: {e}"));
            assert_eq!(
                sub_bytes, root_bytes,
                "{crate_rel}/{name} must stay byte-identical to workspace root {name}"
            );
        }
    }
}

#[test]
fn shackle_workspace_ffi_unsafe_boundaries_are_isolated() {
    let root = workspace_root();
    if !is_workspace_checkout(&root) {
        return;
    }

    for crate_rel in WORKSPACE_CRATES {
        let mut src_files = Vec::new();
        collect_files_with_ext(&root.join(crate_rel).join("src"), "rs", &mut src_files);
        assert!(
            !src_files.is_empty(),
            "{crate_rel}/src must contain Rust source files"
        );
    }

    for safe_entry in [
        "crates/spolia/src/lib.rs",
        "crates/spolia-cli/src/main.rs",
        "crates/spolia-py/src/lib.rs",
    ] {
        let content = fs::read_to_string(root.join(safe_entry)).expect("read safe crate entry");
        let stripped = strip_comments_and_strings(&content);
        assert!(
            stripped.contains("#![forbid(unsafe_code)]"),
            "{safe_entry} must retain #![forbid(unsafe_code)]"
        );
    }

    for ffi_crate in ["crates/spolia-ffi", "crates/spolia-node"] {
        let entry = root.join(ffi_crate).join("src/lib.rs");
        let entry_stripped =
            strip_comments_and_strings(&fs::read_to_string(&entry).expect("read ffi entry"));
        assert!(
            entry_stripped.contains("#![deny(unsafe_code)]")
                && entry_stripped.contains("#![deny(unsafe_op_in_unsafe_fn)]"),
            "{} must declare #![deny(unsafe_code)] and #![deny(unsafe_op_in_unsafe_fn)]",
            entry.display()
        );
        let mut src_files = Vec::new();
        collect_files_with_ext(&root.join(ffi_crate).join("src"), "rs", &mut src_files);
        for file in src_files {
            let stripped =
                strip_comments_and_strings(&fs::read_to_string(&file).expect("read ffi src"));
            assert!(
                !stripped.contains("allow(unsafe_code)"),
                "{} must use narrow #[expect(unsafe_code)] rather than allow(unsafe_code)",
                file.display()
            );
        }
    }
}

#[test]
fn shackle_repo_has_zero_local_paths_or_embedded_credentials() {
    let root = workspace_root();
    if !is_workspace_checkout(&root) {
        return;
    }
    let forbidden_needles: Vec<String> = [
        ("/", "Users/"),
        ("C:\\", "Users\\"),
        ("-----BEGIN ", "PRIVATE KEY-----"),
        ("-----BEGIN RSA ", "PRIVATE KEY-----"),
        ("-----BEGIN OPENSSH ", "PRIVATE KEY-----"),
        ("ghp", "_"),
        ("github_pat", "_"),
    ]
    .into_iter()
    .map(|(a, b)| format!("{a}{b}"))
    .collect();

    let mut files = Vec::new();
    collect_repo_text_files(&root, &mut files);
    assert!(!files.is_empty());

    for path in files {
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        for needle in &forbidden_needles {
            assert!(
                !content.contains(needle),
                "disallowed local path or embedded credential prefix `{needle}` detected in {}",
                path.display()
            );
        }
    }
}

#[test]
fn shackle_polyglot_packaging_manifests_and_headers_stay_synced() {
    let root = workspace_root();
    if !is_workspace_checkout(&root) {
        return;
    }

    let ffi_header =
        fs::read(root.join("crates/spolia-ffi/include/spolia.h")).expect("read spolia-ffi header");
    let go_header =
        fs::read(root.join("bindings/go/include/spolia.h")).expect("read bindings/go header");
    assert_eq!(
        go_header, ffi_header,
        "bindings/go/include/spolia.h must stay byte-identical to crates/spolia-ffi/include/spolia.h"
    );

    let ws_cargo = fs::read_to_string(root.join("Cargo.toml")).expect("read root Cargo.toml");
    let rust_version = ws_cargo
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("rust-version = \"")
                .and_then(|rest| rest.strip_suffix('"'))
        })
        .expect("workspace rust-version");
    let mut rv_parts = rust_version.split('.');
    let rv_major: u32 = rv_parts
        .next()
        .and_then(|s| s.parse().ok())
        .expect("rust-version major");
    let rv_minor: u32 = rv_parts
        .next()
        .and_then(|s| s.parse().ok())
        .expect("rust-version minor");
    assert!(
        rv_major > 1 || (rv_major == 1 && rv_minor >= 100),
        "workspace rust-version must stay on modern Rust >= 1.100, found {rust_version}"
    );
    let version = ws_cargo
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("version = \"")
                .and_then(|rest| rest.strip_suffix('"'))
        })
        .expect("workspace package version");

    let pyproject = fs::read_to_string(root.join("crates/spolia-py/pyproject.toml"))
        .expect("read pyproject.toml");
    assert!(
        pyproject.contains(&format!("version = \"{version}\"")),
        "crates/spolia-py/pyproject.toml version must match workspace version {version}"
    );
    for rel in [
        "crates/spolia-py/python/spolia/__init__.py",
        "crates/spolia-py/python/spolia/_async.py",
        "crates/spolia-py/python/spolia/__init__.pyi",
        "crates/spolia-py/python/spolia/py.typed",
    ] {
        assert!(
            root.join(rel).is_file(),
            "Python PEP 561 package file missing: {rel}"
        );
    }

    let pkg_json = fs::read_to_string(root.join("crates/spolia-node/package.json"))
        .expect("read crates/spolia-node/package.json");
    assert!(
        pkg_json.contains("\"name\": \"spolia-node\""),
        "crates/spolia-node/package.json must declare top-level name spolia-node"
    );
    assert!(
        pkg_json.contains(&format!("\"version\": \"{version}\"")),
        "crates/spolia-node/package.json version must match workspace version {version}"
    );
    let node_index = fs::read_to_string(root.join("crates/spolia-node/index.js"))
        .expect("read crates/spolia-node/index.js");
    assert!(
        !node_index.contains("@spolia/"),
        "crates/spolia-node/index.js must not probe third-party @spolia/ scope"
    );
    assert!(root.join("crates/spolia-node/index.d.ts").is_file());

    let dep_needle = format!("spolia = {{ version = \"{version}\", path = \"../spolia\" }}");
    for sub_manifest in [
        "crates/spolia-cli/Cargo.toml",
        "crates/spolia-ffi/Cargo.toml",
        "crates/spolia-py/Cargo.toml",
        "crates/spolia-node/Cargo.toml",
    ] {
        let manifest =
            fs::read_to_string(root.join(sub_manifest)).expect("read sub-crate Cargo.toml");
        assert!(
            manifest.contains(&dep_needle),
            "{sub_manifest} must pin `{dep_needle}` matching workspace version {version}"
        );
    }

    let release_script = fs::read_to_string(root.join("scripts/release_version.py"))
        .expect("read scripts/release_version.py");
    assert!(!release_script.trim().is_empty());

    let deprecated_actions = [
        "actions/checkout@v4",
        "actions/setup-python@v5",
        "actions/setup-node@v4",
        "actions/setup-go@v5",
        "actions/upload-artifact@v4",
        "actions/download-artifact@v4",
        "actions/configure-pages@v5",
        "actions/upload-pages-artifact@v4",
        "actions/deploy-pages@v4",
        "mlugg/setup-zig@v2",
    ];
    for wf in [
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
        ".github/workflows/publish.yml",
        ".github/workflows/pages.yml",
    ] {
        let body =
            fs::read_to_string(root.join(wf)).unwrap_or_else(|e| panic!("missing {wf}: {e}"));
        assert!(!body.trim().is_empty(), "{wf} must be non-empty");
        for old_action in deprecated_actions {
            assert!(
                !body.contains(old_action),
                "{wf} must not use deprecated Node-20 action `{old_action}`"
            );
        }
    }

    let publish_wf = fs::read_to_string(root.join(".github/workflows/publish.yml"))
        .unwrap_or_else(|e| panic!("missing .github/workflows/publish.yml: {e}"));
    for required_guard in [
        "workflow_run:",
        "id-token: write",
        "sha256sum -c",
        "--provenance",
        "pypa/gh-action-pypi-publish",
        "rust-lang/crates-io-auth-action",
        "refs/tags/bindings/go/v",
    ] {
        assert!(
            publish_wf.contains(required_guard),
            ".github/workflows/publish.yml must enforce OIDC/provenance guard `{required_guard}`"
        );
    }

    for crate_rel in WORKSPACE_CRATES {
        if root.join(crate_rel).join("README.md").is_file() {
            let manifest = fs::read_to_string(root.join(crate_rel).join("Cargo.toml"))
                .expect("read crate Cargo.toml");
            assert!(
                manifest.contains("readme = \"README.md\"")
                    && !manifest.contains("readme.workspace = true"),
                "{crate_rel}/Cargo.toml must reference local readme = \"README.md\""
            );
        }
    }

    let go_cgo_prebuilt =
        fs::read_to_string(root.join("bindings/go/cgo_prebuilt.go")).expect("read cgo_prebuilt.go");
    assert!(
        go_cgo_prebuilt.contains("-lsynchronization"),
        "bindings/go/cgo_prebuilt.go must link -lsynchronization for Windows Rust futex symbols"
    );

    let release_wf = fs::read_to_string(root.join(".github/workflows/release.yml"))
        .expect("read release workflow");
    for required_guard in [
        "preflight-release:",
        "scripts/release_version.py --check",
        "overwrite_files: false",
        "SHA256SUMS.txt",
        "-lsynchronization",
    ] {
        assert!(
            release_wf.contains(required_guard),
            ".github/workflows/release.yml must enforce immutable release guard `{required_guard}`"
        );
    }

    let sdist_pos = release_wf
        .find("command: sdist")
        .expect("release sdist step");
    let build_pos = release_wf
        .find("command: build")
        .expect("release wheel build step");
    assert!(
        sdist_pos < build_pos,
        ".github/workflows/release.yml must run host sdist before root-owned manylinux Docker wheel build"
    );
    assert!(
        !release_wf.contains("cargo zigbuild --version"),
        ".github/workflows/release.yml must not pass unsupported `--version` to `cargo zigbuild`"
    );
}
