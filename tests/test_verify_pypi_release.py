"""Unit tests for parameterized scripts/verify_pypi_release.py and publish-pypi.yml (SYN-6603)."""

from __future__ import annotations

import importlib.util
import io
import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts/verify_pypi_release.py"
WORKFLOW_PATH = ROOT / ".github/workflows/publish-pypi.yml"

_SPEC = importlib.util.spec_from_file_location("verify_pypi_release", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
verifier = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verifier)

EXPECTED = {
    "synth_containers-0.5.1-py3-none-any.whl": "a" * 64,
    "synth_containers-0.5.1.tar.gz": "b" * 64,
}


def _http_error(code: int, url: str = "https://pypi.org/pypi/synth-containers/0.5.1/json") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, f"HTTP {code}", Message(), io.BytesIO(b""))


def _record(
    files: dict[str, str],
    *,
    name: str = "synth-containers",
    version: str = "0.5.1",
    yanked: set[str] | None = None,
) -> dict:
    yanked_set = yanked or set()
    return {
        "info": {"name": name, "version": version},
        "urls": [
            {
                "filename": fname,
                "yanked": fname in yanked_set,
                "digests": {"sha256": digest},
            }
            for fname, digest in files.items()
        ],
    }


def test_request_includes_user_agent_and_no_cache_headers() -> None:
    req = verifier.build_registry_request("synth-containers", "0.5.1")
    assert req.full_url == "https://pypi.org/pypi/synth-containers/0.5.1/json"
    headers = {k.lower(): v for k, v in req.header_items()}
    assert "synth-containers-release-verifier" in headers["user-agent"]
    assert headers["cache-control"] == "no-cache"
    assert headers["pragma"] == "no-cache"


@pytest.mark.parametrize("bad", ["", "../0.5.0", "0.5.0;rm -rf /", "v0.5.0", "0.5", "0.5.0/x"])
def test_validate_version_rejects_unsafe_strings(bad: str) -> None:
    with pytest.raises(SystemExit, match="Invalid release version"):
        verifier.validate_version(bad)


def test_resolve_manifest_path_requires_manifest_or_version() -> None:
    with pytest.raises(SystemExit, match="Specify --manifest and/or --version"):
        verifier.resolve_manifest_path(None, None)
    assert verifier.resolve_manifest_path(None, "0.5.1") == (
        ROOT / "docs/release/v0.5.1-publish.json"
    )
    custom = Path("/tmp/custom.json")
    assert verifier.resolve_manifest_path(custom, "0.5.1") == custom


def test_after_retries_404_503_empty_and_partial_before_success() -> None:
    responses: list[object] = [
        _http_error(404),
        _http_error(503),
        _record({}),
        _record({"synth_containers-0.5.1-py3-none-any.whl": "a" * 64}),
        _record(EXPECTED),
    ]
    seen_headers: list[dict[str, str]] = []
    sleeps: list[float] = []

    def fake_fetch(req: urllib.request.Request) -> dict:
        seen_headers.append({k.lower(): v for k, v in req.header_items()})
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[return-value]

    result = verifier.verify_registry_after(
        "synth-containers",
        "0.5.1",
        EXPECTED,
        retries=5,
        retry_delay=2.0,
        max_retry_delay=10.0,
        fetch_json=fake_fetch,
        sleep=sleeps.append,
    )
    assert result == EXPECTED
    assert sleeps == [2.0, 4.0, 8.0, 10.0]
    assert len(seen_headers) == 5
    assert all(h["cache-control"] == "no-cache" for h in seen_headers)


def test_after_fails_immediately_on_digest_mismatch_without_retry() -> None:
    sleeps: list[float] = []
    calls = 0

    def fake_fetch(_req: urllib.request.Request) -> dict:
        nonlocal calls
        calls += 1
        return _record(
            {
                "synth_containers-0.5.1-py3-none-any.whl": "f" * 64,
                "synth_containers-0.5.1.tar.gz": "b" * 64,
            }
        )

    with pytest.raises(SystemExit, match="Registry digest mismatch"):
        verifier.verify_registry_after(
            "synth-containers",
            "0.5.1",
            EXPECTED,
            retries=5,
            retry_delay=1.0,
            fetch_json=fake_fetch,
            sleep=sleeps.append,
        )
    assert calls == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("outcome", "match"),
    [
        (_record({**EXPECTED, "extra.whl": "c" * 64}), "Unexpected registry file"),
        (_record(EXPECTED, yanked={"synth_containers-0.5.1.tar.gz"}), "Yanked file"),
        (_record(EXPECTED, version="0.5.0"), "Unexpected registry identity"),
        (_http_error(403), "HTTP 403"),
    ],
)
def test_after_fails_immediately_on_non_retryable_integrity_errors(
    outcome: object, match: str
) -> None:
    sleeps: list[float] = []
    calls = 0

    def fake_fetch(_req: urllib.request.Request) -> dict:
        nonlocal calls
        calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[return-value]

    with pytest.raises(SystemExit, match=match):
        verifier.verify_registry_after(
            "synth-containers",
            "0.5.1",
            EXPECTED,
            retries=4,
            retry_delay=1.0,
            fetch_json=fake_fetch,
            sleep=sleeps.append,
        )
    assert calls == 1
    assert sleeps == []


def test_after_times_out_when_partial_listing_never_converges() -> None:
    sleeps: list[float] = []

    def fake_fetch(_req: urllib.request.Request) -> dict:
        return _record({"synth_containers-0.5.1-py3-none-any.whl": "a" * 64})

    with pytest.raises(SystemExit, match="partial registry listing; missing synth_containers-0.5.1.tar.gz"):
        verifier.verify_registry_after(
            "synth-containers",
            "0.5.1",
            EXPECTED,
            retries=2,
            retry_delay=0.5,
            fetch_json=fake_fetch,
            sleep=sleeps.append,
        )
    assert sleeps == [0.5, 1.0]


def test_before_allows_404_and_matching_partial_but_rejects_mismatch() -> None:
    assert (
        verifier.registry_files(
            "synth-containers",
            "0.5.1",
            allow_missing=True,
            fetch_json=lambda _req: (_ for _ in ()).throw(_http_error(404)),
        )
        == {}
    )
    partial = verifier.registry_files(
        "synth-containers",
        "0.5.1",
        allow_missing=True,
        fetch_json=lambda _req: _record({"synth_containers-0.5.1-py3-none-any.whl": "a" * 64}),
    )
    verifier._assert_no_integrity_mismatch(partial, EXPECTED)
    with pytest.raises(SystemExit, match="Registry digest mismatch"):
        verifier._assert_no_integrity_mismatch(
            {"synth_containers-0.5.1-py3-none-any.whl": "0" * 64}, EXPECTED
        )


def test_main_rejects_manifest_version_mismatch(tmp_path: Path) -> None:
    manifest = tmp_path / "v0.5.0-publish.json"
    manifest.write_text(json.dumps({"project": "synth-containers", "version": "0.5.0"}), encoding="utf-8")
    assets = tmp_path / "dist"
    assets.mkdir()
    with pytest.raises(SystemExit, match="Manifest version mismatch"):
        verifier.main([str(assets), "--manifest", str(manifest), "--version", "0.5.1"])


def test_publish_workflow_is_parameterized_without_hardcoded_v050() -> None:
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "0.5.0" not in raw
    parsed = yaml.safe_load(raw)
    # PyYAML parses unquoted `on:` as boolean True under YAML 1.1.
    triggers = parsed.get("on") or parsed.get(True)
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"version", "manifest_sha256"}
    assert inputs["version"]["required"] is True
    assert inputs["manifest_sha256"]["required"] is True
    steps = parsed["jobs"]["publish"]["steps"]
    for step in steps:
        run_block = step.get("run") or ""
        assert "${{ inputs." not in run_block
