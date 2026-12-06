"""Verify frozen release assets locally and check public registry state at publication."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/release/v0.5.0-publish.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def registry_files(project: str, version: str, *, allow_missing: bool = False) -> dict[str, str]:
    url = f"https://pypi.org/pypi/{project}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            record = json.load(response)
    except urllib.error.HTTPError as error:
        if allow_missing and error.code == 404:
            return {}
        raise SystemExit(f"{url}: HTTP {error.code}") from error
    if (record["info"]["name"], record["info"]["version"]) != (project, version):
        raise SystemExit(f"Unexpected registry identity for {project} {version}")
    if not record["urls"] or any(row["yanked"] for row in record["urls"]):
        raise SystemExit(f"Missing or yanked files for {project} {version}")
    return {row["filename"]: row["digests"]["sha256"] for row in record["urls"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--tag", action="store_true", help="require the release tag to resolve to the source")
    parser.add_argument("--registry", choices=("before", "after"))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    source = manifest["source_commit"]
    if git("rev-parse", source + "^{tree}") != manifest["source_tree"]:
        raise SystemExit("Source tree mismatch")
    git("merge-base", "--is-ancestor", source, "HEAD")
    tag = "v" + manifest["version"]
    if args.tag and git("rev-parse", f"refs/tags/{tag}^{{commit}}") != source:
        raise SystemExit("Release tag does not identify the qualified source")
    expected = manifest["files"]
    paths = list(args.assets.iterdir())
    if {p.name for p in paths} != set(expected):
        raise SystemExit("Unexpected distribution inventory")
    for path in paths:
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]:
            raise SystemExit(f"Distribution digest mismatch: {path.name}")
    if args.registry:
        for required in manifest["prerequisites"]:
            actual = registry_files(required["project"], required["version"])
            if "files" in required and not required["files"].items() <= actual.items():
                raise SystemExit(f"Prerequisite digest mismatch: {required['project']}")
        before = args.registry == "before"
        actual = registry_files(manifest["project"], manifest["version"], allow_missing=before)
        if not actual.items() <= expected.items() or (not before and actual != expected):
            raise SystemExit("Registry files differ from the selected release")
    print(json.dumps({"project": manifest["project"], "version": manifest["version"],
                      "source_commit": source, "files": expected, "registry": args.registry}))


if __name__ == "__main__":
    main()
