"""Verify frozen release assets locally and check public registry state at publication."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VERSION_PATTERN = re.compile(
    r"^[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?$"
)
RETRYABLE_HTTP_CODES = frozenset({404, 429, 500, 502, 503, 504})
DEFAULT_AFTER_RETRIES = 8
DEFAULT_AFTER_RETRY_DELAY_SECONDS = 5.0
MAX_AFTER_RETRY_DELAY_SECONDS = 30.0


class TransientRegistryError(RuntimeError):
    """Retryable CDN/transport propagation condition during post-publish verification."""


def validate_version(version: str) -> str:
    candidate = version.strip()
    if not VERSION_PATTERN.fullmatch(candidate):
        raise SystemExit(f"Invalid release version: {version!r}")
    return candidate


def resolve_manifest_path(manifest: Path | None, version: str | None) -> Path:
    if manifest is not None:
        return manifest
    if version is not None:
        return ROOT / "docs" / "release" / f"v{validate_version(version)}-publish.json"
    raise SystemExit("Specify --manifest and/or --version")


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def build_registry_request(project: str, version: str) -> urllib.request.Request:
    url = f"https://pypi.org/pypi/{project}/{version}/json"
    return urllib.request.Request(
        url,
        headers={
            "User-Agent": f"synth-containers-release-verifier/1.0 ({project}=={version})",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
            "Accept": "application/json",
        },
    )


def _default_fetch_json(request: urllib.request.Request, timeout: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise SystemExit(f"{request.full_url}: expected JSON object")
    return payload


def _parse_registry_record(
    record: Mapping[str, Any],
    project: str,
    version: str,
    *,
    allow_empty_urls: bool = False,
) -> dict[str, str]:
    info = record.get("info")
    urls = record.get("urls")
    if not isinstance(info, Mapping) or not isinstance(urls, list):
        raise SystemExit(f"Malformed registry payload for {project} {version}")
    if (info.get("name"), info.get("version")) != (project, version):
        raise SystemExit(f"Unexpected registry identity for {project} {version}")
    if not urls:
        if allow_empty_urls:
            raise TransientRegistryError(f"Empty file list for {project} {version}")
        raise SystemExit(f"Missing files for {project} {version}")
    files: dict[str, str] = {}
    for row in urls:
        if not isinstance(row, Mapping):
            raise SystemExit(f"Malformed file entry for {project} {version}")
        if row.get("yanked"):
            raise SystemExit(f"Yanked file for {project} {version}: {row.get('filename')}")
        filename = row.get("filename")
        digests = row.get("digests")
        sha256 = digests.get("sha256") if isinstance(digests, Mapping) else None
        if not isinstance(filename, str) or not isinstance(sha256, str):
            raise SystemExit(f"Malformed digest entry for {project} {version}")
        if filename in files and files[filename] != sha256:
            raise SystemExit(f"Conflicting registry digests for {filename}")
        files[filename] = sha256
    return files


def registry_files(
    project: str,
    version: str,
    *,
    allow_missing: bool = False,
    retryable_propagation: bool = False,
    fetch_json: Callable[[urllib.request.Request], dict[str, Any]] = _default_fetch_json,
) -> dict[str, str]:
    request = build_registry_request(project, version)
    try:
        record = fetch_json(request)
    except urllib.error.HTTPError as error:
        if allow_missing and error.code == 404:
            return {}
        if retryable_propagation and error.code in RETRYABLE_HTTP_CODES:
            raise TransientRegistryError(f"{request.full_url}: HTTP {error.code}") from error
        raise SystemExit(f"{request.full_url}: HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        if retryable_propagation:
            raise TransientRegistryError(f"{request.full_url}: {error}") from error
        raise SystemExit(f"{request.full_url}: {error}") from error
    return _parse_registry_record(
        record, project, version, allow_empty_urls=retryable_propagation
    )


def _assert_no_integrity_mismatch(
    actual: Mapping[str, str], expected: Mapping[str, str]
) -> None:
    unexpected = sorted(set(actual) - set(expected))
    if unexpected:
        raise SystemExit(f"Unexpected registry file(s): {', '.join(unexpected)}")
    for filename in sorted(actual):
        if actual[filename] != expected[filename]:
            raise SystemExit(
                f"Registry digest mismatch for {filename}: "
                f"expected {expected[filename]}, got {actual[filename]}"
            )


def verify_registry_after(
    project: str,
    version: str,
    expected: Mapping[str, str],
    *,
    retries: int = DEFAULT_AFTER_RETRIES,
    retry_delay: float = DEFAULT_AFTER_RETRY_DELAY_SECONDS,
    max_retry_delay: float = MAX_AFTER_RETRY_DELAY_SECONDS,
    fetch_json: Callable[[urllib.request.Request], dict[str, Any]] = _default_fetch_json,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, str]:
    """Wait for Fastly CDN propagation on missing/partial lists; fail immediately on mismatch."""
    if retries < 0:
        raise SystemExit("--after-retries must be nonnegative")
    if retry_delay < 0 or max_retry_delay < 0:
        raise SystemExit("--after-retry-delay must be nonnegative")
    last_reason = "unknown propagation error"
    for attempt in range(retries + 1):
        try:
            actual = registry_files(
                project,
                version,
                retryable_propagation=True,
                fetch_json=fetch_json,
            )
            _assert_no_integrity_mismatch(actual, expected)
            if actual == expected:
                return actual
            missing = sorted(set(expected) - set(actual))
            last_reason = f"partial registry listing; missing {', '.join(missing)}"
        except TransientRegistryError as error:
            last_reason = str(error)
        if attempt < retries:
            delay = min(retry_delay * (2**attempt), max_retry_delay)
            sleep(delay)
    raise SystemExit(
        f"Registry verification timed out after {retries + 1} attempt(s) for "
        f"{project} {version}: {last_reason}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="path to reviewed docs/release/v<version>-publish.json manifest",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="expected release version (e.g. 0.5.1); also resolves default manifest path",
    )
    parser.add_argument(
        "--tag",
        action="store_true",
        help="require the release tag to resolve to the source",
    )
    parser.add_argument("--registry", choices=("before", "after"))
    parser.add_argument(
        "--after-retries",
        type=int,
        default=DEFAULT_AFTER_RETRIES,
        help="number of retry attempts on --registry after for CDN 404/5xx/partial lists",
    )
    parser.add_argument(
        "--after-retry-delay",
        type=float,
        default=DEFAULT_AFTER_RETRY_DELAY_SECONDS,
        help="initial exponential backoff delay in seconds on --registry after",
    )
    args = parser.parse_args(argv)
    expected_version = validate_version(args.version) if args.version is not None else None
    manifest_path = resolve_manifest_path(args.manifest, expected_version)
    if not manifest_path.is_file():
        raise SystemExit(f"Publish manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_version = validate_version(str(manifest["version"]))
    if expected_version is not None and manifest_version != expected_version:
        raise SystemExit(
            f"Manifest version mismatch: expected {expected_version}, got {manifest_version}"
        )
    source = manifest["source_commit"]
    if git("rev-parse", source + "^{tree}") != manifest["source_tree"]:
        raise SystemExit("Source tree mismatch")
    git("merge-base", "--is-ancestor", source, "HEAD")
    tag = "v" + manifest_version
    if args.tag and git("rev-parse", f"refs/tags/{tag}^{{commit}}") != source:
        raise SystemExit("Release tag does not identify the qualified source")
    expected = manifest["files"]
    paths = list(args.assets.iterdir())
    if {p.name for p in paths} != set(expected):
        raise SystemExit("Unexpected distribution inventory")
    for path in paths:
        if (
            path.is_symlink()
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]
        ):
            raise SystemExit(f"Distribution digest mismatch: {path.name}")
    if args.registry:
        for required in manifest["prerequisites"]:
            actual = registry_files(required["project"], required["version"])
            if "files" in required and not required["files"].items() <= actual.items():
                raise SystemExit(f"Prerequisite digest mismatch: {required['project']}")
        if args.registry == "before":
            actual = registry_files(manifest["project"], manifest_version, allow_missing=True)
            _assert_no_integrity_mismatch(actual, expected)
        else:
            verify_registry_after(
                manifest["project"],
                manifest_version,
                expected,
                retries=args.after_retries,
                retry_delay=args.after_retry_delay,
            )
    print(
        json.dumps(
            {
                "project": manifest["project"],
                "version": manifest_version,
                "source_commit": source,
                "files": expected,
                "registry": args.registry,
                "manifest": str(manifest_path),
            }
        )
    )


if __name__ == "__main__":
    main()
