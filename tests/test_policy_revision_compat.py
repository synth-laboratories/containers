"""Tests for runtime_identity image_digest normalization and opt-in synth.policy-revision.v1 shim."""

from __future__ import annotations

import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from synth_containers import serve
from synth_containers.platform import create_compat_app
from synth_containers.platform.state import (
    NEXT_ROLLOUT_UPDATE_PROFILE,
    POLICY_REVISION_SCHEMA,
)

_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9_-]+$")
_LOWER_DIGEST = "sha256:" + ("ab12cd34" * 8)
_MIXED_DIGEST = f"  SHA256:{'Ab12Cd34' * 8}  "
_LOWER_REV = "ef56" * 10
_MIXED_REV = f"  Ef56{'eF56' * 9}  "
_HILLCLIMB_CLI_SRC = Path(
    "/Users/joshuapurtell/GitHub/worktrees/hc-heldout-closeout-fix/hillclimb-cli/src"
)


def _manifest(
    *,
    prompt: str = "echo back accurately",
    config: dict[str, Any] | None = None,
    harness: str = "gym_loop",
    policy_revision_id: str | None = None,
) -> dict[str, Any]:
    components: dict[str, Any] = {
        "prompt_fields": {"system": prompt},
        "config": (
            config
            if config is not None
            else {"policy": {"provider": "openai", "model": "gpt-4o-mini"}}
        ),
    }
    body: dict[str, Any] = {
        "schema_version": POLICY_REVISION_SCHEMA,
        "namespace": "hillclimb_test",
        "name": "hillclimb",
        "harness": harness,
        "components": components,
    }
    if policy_revision_id is not None:
        body["policy_revision_id"] = policy_revision_id
    return body


def test_mixed_case_image_digest_normalized_across_metadata_info_and_health(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SYNTH_CONTAINER_IMAGE_DIGEST", _MIXED_DIGEST)
    monkeypatch.setenv("SYNTH_CONTAINER_PRODUCER_SOURCE_REVISION", _MIXED_REV)
    client = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))

    for route in ("/metadata", "/info"):
        payload = client.get(route).json()
        assert payload["imageDigest"] == _LOWER_DIGEST
        assert payload["runtime_identity"]["image_digest"] == _LOWER_DIGEST
        assert payload["producerSourceRevision"] == _LOWER_REV
        assert payload["runtime_identity"]["producer_source_revision"] == _LOWER_REV

    health = client.get("/health").json()
    assert health["runtime_identity"]["image_digest"] == _LOWER_DIGEST
    assert health["runtime_identity"]["producer_source_revision"] == _LOWER_REV


def test_policy_revision_shim_disabled_by_default(tmp_path: Path) -> None:
    client = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))

    metadata = client.get("/metadata").json()
    assert "policy_revision" not in metadata

    publish = client.post("/policy-revisions", json=_manifest())
    assert publish.status_code == 404

    prepare = client.post(
        "/policy-revisions/polrev_missing/prepare",
        json={"profile": NEXT_ROLLOUT_UPDATE_PROFILE},
    )
    assert prepare.status_code == 404


def test_policy_revision_full_lifecycle_and_fail_closed_guards(tmp_path: Path) -> None:
    app = create_compat_app(
        "openenv_echo", storage_root=tmp_path, enable_policy_revision=True
    )
    platform = app.state.platform
    client = TestClient(app)

    metadata = client.get("/metadata").json()
    assert metadata["policy_revision"] == {
        "schema": POLICY_REVISION_SCHEMA,
        "profiles": [NEXT_ROLLOUT_UPDATE_PROFILE],
    }

    # Publish deterministically with safe URL segment ID and idempotent retry.
    first = client.post("/policy-revisions", json=_manifest(policy_revision_id="rev_alpha-1"))
    assert first.status_code == 200, first.text
    first_body = first.json()
    assert first_body["policy_revision_id"] == "rev_alpha-1"
    assert _SAFE_SEGMENT.fullmatch(first_body["policy_revision_id"])
    assert first_body["schema_version"] == POLICY_REVISION_SCHEMA
    assert first_body["state"] == "published"
    assert first_body["idempotent"] is False

    repeat = client.post("/policy-revisions", json=_manifest(policy_revision_id="rev_alpha-1"))
    assert repeat.status_code == 200, repeat.text
    assert repeat.json()["policy_revision_id"] == "rev_alpha-1"
    assert repeat.json()["idempotent"] is True

    # Mismatched duplicate explicit ID fails closed with 409.
    conflict = client.post(
        "/policy-revisions",
        json=_manifest(prompt="mutated prompt", policy_revision_id="rev_alpha-1"),
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"] == "policy_revision_conflict"

    # Auto-generated deterministic ID passes container_wire::validate_segment.
    auto_a = client.post("/policy-revisions", json=_manifest(prompt="auto-v1")).json()
    auto_b = client.post("/policy-revisions", json=_manifest(prompt="auto-v1")).json()
    assert auto_a["policy_revision_id"] == auto_b["policy_revision_id"]
    assert _SAFE_SEGMENT.fullmatch(auto_a["policy_revision_id"])
    assert auto_b["idempotent"] is True

    # Unknown and unprepared revisions are rejected fail-closed without leaking logs.
    unknown_prep = client.post(
        "/policy-revisions/rev_does_not_exist/prepare",
        json={"profile": NEXT_ROLLOUT_UPDATE_PROFILE},
    )
    assert unknown_prep.status_code == 404
    assert unknown_prep.json()["error"] == "policy_revision_unknown"

    unknown_rollout = client.post(
        "/rollout",
        json={"rollout_id": "roll_unknown_rev", "policy_revision_id": "rev_does_not_exist", "seed": 7},
    )
    assert unknown_rollout.status_code == 404
    assert unknown_rollout.json()["error"] == "policy_revision_unknown"
    assert "roll_unknown_rev" not in platform.logs

    unprepared_rollout = client.post(
        "/rollout",
        json={"rollout_id": "roll_unprepared_rev", "policy_revision_id": "rev_alpha-1", "seed": 7},
    )
    assert unprepared_rollout.status_code == 409
    assert unprepared_rollout.json()["error"] == "policy_revision_not_prepared"
    assert "roll_unprepared_rev" not in platform.logs

    unprepared_prepare = client.post(
        "/rollouts/prepare",
        json={
            "rollout_id": "roll_prep_unprepared",
            "policy_revision_id": "rev_alpha-1",
            "telemetry": {"enabled": True, "transport": "poll"},
        },
    )
    assert unprepared_prepare.status_code == 409
    assert unprepared_prepare.json()["error"] == "policy_revision_not_prepared"

    # Unsupported prepare profile fails closed with 422.
    bad_profile = client.post(
        "/policy-revisions/rev_alpha-1/prepare",
        json={
            "operation_id": "hillclimb-bad-rev_alpha-1",
            "profile": "checkpoint_fork_with_policy.v1",
            "timeout_s": 10,
        },
    )
    assert bad_profile.status_code == 422
    assert bad_profile.json()["error"] == "policy_revision_profile_unsupported"

    # Valid prepare marks revision ready with actual_binding.
    prepared = client.post(
        "/policy-revisions/rev_alpha-1/prepare",
        json={
            "operation_id": "hillclimb-next_rollout_update.v1-rev_alpha-1",
            "profile": NEXT_ROLLOUT_UPDATE_PROFILE,
            "timeout_s": 10,
        },
    )
    assert prepared.status_code == 200, prepared.text
    prepared_body = prepared.json()
    assert prepared_body["policy_revision_id"] == "rev_alpha-1"
    assert prepared_body["state"] == "ready"
    assert prepared_body["profile"] == NEXT_ROLLOUT_UPDATE_PROFILE
    assert prepared_body["actual_binding"]["policy_revision_id"] == "rev_alpha-1"
    assert prepared_body["actual_binding"]["resume_from_checkpoint_id"] is None

    # Prepare with empty body defaults to next_rollout_update.v1.
    prepared_default = client.post(f"/policy-revisions/{auto_a['policy_revision_id']}/prepare")
    assert prepared_default.status_code == 200, prepared_default.text
    assert prepared_default.json()["state"] == "ready"

    # container.rs-shaped POST /rollout (no policy_ref) binds and echoes policy_revision_id.
    rollout = client.post(
        "/rollout",
        json={
            "policy_revision_id": "rev_alpha-1",
            "seed": 7,
            "split": "train",
            "task_id": "echo-task",
            "task": {"seed": 7},
            "submission_mode": "sync",
        },
    )
    assert rollout.status_code == 200, rollout.text
    rollout_body = rollout.json()
    rollout_id = rollout_body["rollout_id"]
    assert _SAFE_SEGMENT.fullmatch(rollout_id)
    assert rollout_body["policy_revision_id"] == "rev_alpha-1"
    assert rollout_body["status"] == "completed"

    # Idempotent replay without policy_ref succeeds; conflicting revision returns 409.
    replay = client.post(
        "/rollouts",
        json={
            "rollout_id": rollout_id,
            "policy_revision_id": "rev_alpha-1",
            "seed": 7,
            "task": {"seed": 7},
            "submission_mode": "sync",
        },
    )
    assert replay.status_code == 200, replay.text
    assert replay.json()["replayed"] is True

    replay_conflict = client.post(
        "/rollouts",
        json={
            "rollout_id": rollout_id,
            "policy_revision_id": auto_a["policy_revision_id"],
            "seed": 7,
            "task": {"seed": 7},
            "submission_mode": "sync",
        },
    )
    assert replay_conflict.status_code == 409
    assert replay_conflict.json()["error"] == "rollout_identity_conflict"

    # GET /rollouts/{id} echoes policy_revision_id.
    readback = client.get(f"/rollouts/{rollout_id}")
    assert readback.status_code == 200, readback.text
    assert readback.json()["policy_revision_id"] == "rev_alpha-1"

    # GET /rollouts/{id}/trace is closed on terminal rollout and includes event_type.
    trace = client.get(f"/rollouts/{rollout_id}/trace")
    assert trace.status_code == 200, trace.text
    trace_body = trace.json()
    assert trace_body["rollout_id"] == rollout_id
    assert trace_body["closed"] is True
    assert trace_body["events"]
    assert all(isinstance(row.get("event_type"), str) and row["event_type"] for row in trace_body["events"])

    # GET /rollouts/{id}/reward returns computed numeric reward.
    reward = client.get(f"/rollouts/{rollout_id}/reward")
    assert reward.status_code == 200, reward.text
    assert reward.json()["rollout_id"] == rollout_id
    assert reward.json()["status"] == "scored"
    assert reward.json()["reward"] == 1.0


def test_policy_revision_config_validation_bound_and_binding(tmp_path: Path) -> None:
    app = create_compat_app(
        "openenv_echo", storage_root=tmp_path, enable_policy_revision=True
    )
    client = TestClient(app)

    assert client.post("/policy-revisions", json={**_manifest(), "schema_version": "bad"}).status_code == 422
    assert client.post("/policy-revisions", json={**_manifest(), "components": "nope"}).status_code == 422
    assert client.post("/policy-revisions", json=_manifest(policy_revision_id="bad.segment")).status_code == 422
    assert (
        client.post(
            "/policy-revisions",
            json=_manifest(config={"api_key": "must-reject"}),
        ).status_code
        == 422
    )
    with_harness_files = _manifest()
    with_harness_files["components"]["harness_files"] = {"a.py": "print(1)"}
    assert client.post("/policy-revisions", json=with_harness_files).status_code == 422

    # Bound components.config reaches OpenEnvRuntime execution.
    forced = client.post(
        "/policy-revisions",
        json=_manifest(policy_revision_id="rev_forced", config={"forced_action": "mismatch"}),
    )
    assert forced.status_code == 200, forced.text
    assert client.post("/policy-revisions/rev_forced/prepare", json={}).status_code == 200
    rolled = client.post(
        "/rollout",
        json={"policy_revision_id": "rev_forced", "seed": 3, "submission_mode": "sync"},
    )
    assert rolled.status_code == 200, rolled.text
    assert client.get(f"/rollouts/{rolled.json()['rollout_id']}/reward").json()["reward"] == 0.0

    # Capacity cap fails closed with 429 instead of silently evicting revisions.
    app.state.platform.MAX_POLICY_REVISIONS = len(app.state.platform.policy_revisions)
    capped = client.post("/policy-revisions", json=_manifest(prompt="overflow"))
    assert capped.status_code == 429
    assert capped.json()["error"] == "policy_revision_limit_exceeded"


def test_trace_closed_while_running_mirrors_kind_and_reward_never_fabricates_zero(
    tmp_path: Path,
) -> None:
    app = create_compat_app(
        "openenv_echo", storage_root=tmp_path, enable_policy_revision=True
    )
    client = TestClient(app)
    rev_id = client.post("/policy-revisions", json=_manifest()).json()["policy_revision_id"]
    assert client.post(f"/policy-revisions/{rev_id}/prepare", json={}).status_code == 200

    started = client.post(
        "/rollout",
        json={
            "rollout_id": "roll_async_trace",
            "policy_revision_id": rev_id,
            "seed": 2,
            "submission_mode": "async",
            "omit_reward": True,
        },
    )
    assert started.status_code == 200, started.text
    assert started.json()["policy_revision_id"] == rev_id

    live_trace = client.get("/rollouts/roll_async_trace/trace")
    assert live_trace.status_code == 200, live_trace.text
    live_body = live_trace.json()
    assert live_body["closed"] is False
    assert live_body["events"]
    for row in live_body["events"]:
        assert row["event_type"] == row["kind"]

    running_reward = client.get("/rollouts/roll_async_trace/reward").json()
    assert running_reward["status"] == "absent"
    assert running_reward["reward"] is None

    done = client.post("/rollouts/roll_async_trace/complete")
    assert done.status_code == 200, done.text
    assert done.json()["policy_revision_id"] == rev_id

    # Absent terminal reward stays None (never fabricated as 0.0).
    absent_reward = client.get("/rollouts/roll_async_trace/reward").json()
    assert absent_reward["status"] == "absent"
    assert absent_reward["reward"] is None

    # Unknown rollout reward stays None (never fabricated as 0.0).
    unknown_reward = client.get("/rollouts/roll_unknown/reward").json()
    assert unknown_reward["status"] == "absent"
    assert unknown_reward["reward"] is None

    # Legacy kind-only seal events mirror kind -> event_type without dropping kind or mutating stored seal.
    stored = app.state.platform.seals["roll_async_trace"]
    stored["events"] = [{"kind": "target.visual", "payload": {"ok": True}}]
    stored["closed"] = False
    projected = client.get("/rollouts/roll_async_trace/trace").json()
    assert projected["closed"] is True
    assert projected["events"] == [
        {"kind": "target.visual", "event_type": "target.visual", "payload": {"ok": True}}
    ]
    assert "event_type" not in app.state.platform.seals["roll_async_trace"]["events"][0]
    assert app.state.platform.seals["roll_async_trace"]["closed"] is False


def test_serve_cli_forwards_enable_policy_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[bool] = []
    monkeypatch.delenv("SYNTH_CONTAINER_ENABLE_POLICY_REVISION", raising=False)

    def fake_create(target: str, *, storage_root: Path | None = None, enable_policy_revision: bool = False) -> object:
        captured.append(enable_policy_revision)
        return object()

    monkeypatch.setattr(serve, "create_compat_app", fake_create)
    monkeypatch.setattr(serve.uvicorn, "run", lambda *args, **kwargs: None)

    assert serve.main(["--target", "openenv_echo"]) == 0
    assert serve.main(["--target", "openenv_echo", "--enable-policy-revision"]) == 0
    assert captured == [False, True]


def test_hillclimb_cross_contract_admission_and_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if not _HILLCLIMB_CLI_SRC.is_dir():
        pytest.skip("hillclimb-cli sibling worktree not present")
    monkeypatch.syspath_prepend(str(_HILLCLIMB_CLI_SRC))
    for name in list(sys.modules):
        if name == "hillclimb" or name.startswith("hillclimb."):
            monkeypatch.delitem(sys.modules, name, raising=False)

    from hillclimb import target_admission, target_identity
    from hillclimb.client import LaunchRefusal

    monkeypatch.setenv("SYNTH_CONTAINER_IMAGE_DIGEST", _MIXED_DIGEST)
    monkeypatch.setenv("SYNTH_CONTAINER_PRODUCER_SOURCE_REVISION", _MIXED_REV)

    campaign = {
        "runtime": {"container": {"target": {"base_url": "http://testserver"}}}
    }

    @contextmanager
    def _bind_client(app: Any) -> Iterator[TestClient]:
        test_client = TestClient(app)

        class _ProxyClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> TestClient:
                return test_client

            def __exit__(self, *args: Any) -> None:
                return None

        with monkeypatch.context() as scoped:
            scoped.setattr(target_admission.httpx, "Client", _ProxyClient)
            yield test_client

    default_app = create_compat_app("openenv_echo", storage_root=tmp_path / "default")
    with _bind_client(default_app):
        with pytest.raises(LaunchRefusal) as exc_info:
            target_admission.require_container_target_capabilities(campaign)
        assert exc_info.value.code == "target_capability_missing"

    compat_app = create_compat_app(
        "openenv_echo", storage_root=tmp_path / "compat", enable_policy_revision=True
    )
    with _bind_client(compat_app) as client:
        target_admission.require_container_target_capabilities(campaign)
        metadata = client.get("/metadata").json()

    resolved = target_identity.resolve_container_identity(metadata, task_id="openenv_echo")
    assert resolved.image_digest == _LOWER_DIGEST
    assert resolved.evaluator_digest is not None
    assert resolved.evaluator_digest.startswith("sha256:")


def test_publish_policy_revision_rejects_unadvertised_harness(tmp_path: Path) -> None:
    app = create_compat_app(
        "openenv_echo", storage_root=tmp_path / "compat", enable_policy_revision=True
    )
    with TestClient(app) as client:
        resp = client.post(
            "/policy-revisions",
            json={
                "schema_version": "synth.policy-revision.v1",
                "namespace": "eval",
                "name": "bad-harness",
                "harness": "unadvertised_harness",
                "components": {"config": {}},
            },
        )
        assert resp.status_code == 422
        payload = resp.json()
        assert payload["error"] == "policy_harness_unsupported"
        assert payload["harness"] == "unadvertised_harness"
        assert "gym_loop" in payload["allowed_harnesses"]
