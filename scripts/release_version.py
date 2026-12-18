#!/usr/bin/env python3
"""Synchronize and validate SemVer versions across all spolia workspace manifests."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

SEMVER_RE = re.compile(
    r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z.-]+)?$"
)
SUBCRATE_CARGO_TOMLS = (
    "crates/spolia-cli/Cargo.toml",
    "crates/spolia-ffi/Cargo.toml",
    "crates/spolia-py/Cargo.toml",
    "crates/spolia-node/Cargo.toml",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_semver(raw: str, *, allow_v_prefix: bool) -> str:
    candidate = raw[1:] if allow_v_prefix and raw.startswith("v") else raw
    if not SEMVER_RE.fullmatch(candidate):
        raise SystemExit(
            f"error: '{raw}' is not a valid SemVer version (expected X.Y.Z or X.Y.Z-pre)"
        )
    return candidate


def read_versions(root: Path) -> dict[str, str]:
    versions: dict[str, str] = {}

    ws_cargo = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    versions["Cargo.toml"] = ws_cargo["workspace"]["package"]["version"]

    for rel in SUBCRATE_CARGO_TOMLS:
        data = tomllib.loads((root / rel).read_text(encoding="utf-8"))
        dep = data["dependencies"]["spolia"]
        if not isinstance(dep, dict) or "version" not in dep:
            raise SystemExit(f"error: {rel} missing inline spolia dependency version")
        versions[rel] = dep["version"]

    pyproject = tomllib.loads(
        (root / "crates/spolia-py/pyproject.toml").read_text(encoding="utf-8")
    )
    versions["crates/spolia-py/pyproject.toml"] = pyproject["project"]["version"]

    pkg_json = json.loads(
        (root / "crates/spolia-node/package.json").read_text(encoding="utf-8")
    )
    versions["crates/spolia-node/package.json"] = pkg_json["version"]

    return versions


def check_versions(root: Path, expected_raw: str | None) -> str:
    versions = read_versions(root)
    canonical = parse_semver(versions["Cargo.toml"], allow_v_prefix=False)
    mismatches = [
        f"  {path}: {ver} (expected {canonical})"
        for path, ver in versions.items()
        if ver != canonical
    ]
    if mismatches:
        raise SystemExit(
            "error: manifest version drift detected:\n" + "\n".join(mismatches)
        )
    if expected_raw is not None:
        expected = parse_semver(expected_raw, allow_v_prefix=True)
        if canonical != expected:
            raise SystemExit(
                f"error: tag/version '{expected_raw}' ({expected}) does not match workspace manifests ({canonical})"
            )
    return canonical


def replace_once(path: Path, pattern: str, replacement: str) -> None:
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"error: failed to update version in {path}")
    path.write_text(updated, encoding="utf-8")


def set_versions(root: Path, raw_version: str) -> str:
    version = parse_semver(raw_version, allow_v_prefix=True)

    replace_once(
        root / "Cargo.toml",
        r'^(\[workspace\.package\]\nversion = ")[^"]+(")$',
        rf"\g<1>{version}\g<2>",
    )
    for rel in SUBCRATE_CARGO_TOMLS:
        replace_once(
            root / rel,
            r'^(spolia = \{ version = ")[^"]+(", path = "\.\./spolia" \})$',
            rf"\g<1>{version}\g<2>",
        )
    replace_once(
        root / "crates/spolia-py/pyproject.toml",
        r'^(name = "spolia"\nversion = ")[^"]+(")$',
        rf"\g<1>{version}\g<2>",
    )
    pkg_path = root / "crates/spolia-node/package.json"
    pkg_data = json.loads(pkg_path.read_text(encoding="utf-8"))
    pkg_data["version"] = version
    pkg_path.write_text(json.dumps(pkg_data, indent=2) + "\n", encoding="utf-8")

    return check_versions(root, version)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check or atomically update SemVer versions across spolia workspace manifests."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--check",
        nargs="?",
        const="",
        metavar="TAG_OR_VERSION",
        help="Verify all workspace manifests share one SemVer version (and optionally match TAG_OR_VERSION).",
    )
    group.add_argument(
        "--set",
        metavar="VERSION",
        help="Atomically set SemVer version (X.Y.Z or vX.Y.Z) across all workspace manifests.",
    )
    args = parser.parse_args()
    root = repo_root()

    if args.set is not None:
        version = set_versions(root, args.set)
    else:
        expected = args.check if args.check else None
        version = check_versions(root, expected)

    prerelease = "true" if "-" in version else "false"
    print(f"version={version}")
    print(f"prerelease={prerelease}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
