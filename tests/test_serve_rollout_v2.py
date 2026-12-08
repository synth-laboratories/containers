"""Regression tests for `synth-containers serve` (`create_compat_app`) rollout-v2 contract (SYN-6603 / L8)."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
import yaml
from fastapi.testclient import TestClient

from synth_containers.compat.rollout_result import (
    declares_outcome,
    outcome_reward,
    outcome_success,
)
from synth_containers.platform import create_compat_app
from synth_containers.platform.state import _success_status_for_rollout_status

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = yaml.safe_load((ROOT / "openapi/container-contract-v2.yaml").read_text())
VALIDATOR = jsonschema.Draft202012Validator(
    {"components": CONTRACT["components"], "$ref": "#/components/schemas/RolloutResponse"}
)

ECHO_POLICY = {"harness": "gym_loop", "config": "echo"}
DIGBENCH_POLICY = {"harness": "react_legal_actions", "config": "react_legal_actions"}


def _assert_valid_v2(payload: dict) -> None:
    errors = list(VALIDATOR.iter_errors(payload))
    assert not errors, [f"{list(e.path)} {e.validator}: {e.message}" for e in errors]


def test_sync_rollout_and_alias_conform_to_openapi_v2(tmp_path: Path) -> None:
    client = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))

    explicit = client.post(
        "/rollouts",
        json={
            "rollout_id": "roll-v2-explicit",
            "trace_correlation_id": "trace-v2-explicit",
            "seed": 0,
            "policy_ref": ECHO_POLICY,
        },
    )
    assert explicit.status_code == 200, explicit.text
    body = explicit.json()
    _assert_valid_v2(body)
    assert body["rollout_id"] == "roll-v2-explicit"
    assert body["trace_correlation_id"] == "trace-v2-explicit"
    assert body["status"] == "completed"
    assert body["success_status"] == "success"
    assert declares_outcome(body) is True
    assert outcome_success(body) is True
    assert outcome_reward(body) == body["reward"] == 1.0

    # Default trace_correlation_id falls back deterministically to rollout_id.
    defaulted = client.post(
        "/rollout",
        json={
            "rollout_id": "roll-v2-default",
            "seed": 1,
            "policy_ref": ECHO_POLICY,
        },
    )
    assert defaulted.status_code == 200, defaulted.text
    default_body = defaulted.json()
    _assert_valid_v2(default_body)
    assert default_body["trace_correlation_id"] == "roll-v2-default"
    assert default_body["success_status"] == "success"

    # GET /rollouts/{id} also matches the v2 response schema.
    polled = client.get("/rollouts/roll-v2-explicit")
    assert polled.status_code == 200
    polled_body = polled.json()
    _assert_valid_v2(polled_body)
    assert polled_body["trace_correlation_id"] == "trace-v2-explicit"
    assert polled_body["success_status"] == "success"


@pytest.mark.parametrize("missing_field", ["success_status", "trace_correlation_id"])
def test_negative_control_missing_required_field_rejected(
    tmp_path: Path, missing_field: str
) -> None:
    client = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))
    body = client.post(
        "/rollouts",
        json={"rollout_id": "roll-neg", "seed": 0, "policy_ref": ECHO_POLICY},
    ).json()
    del body[missing_field]
    errors = list(VALIDATOR.iter_errors(body))
    assert len(errors) == 1
    assert errors[0].validator == "required"
    assert missing_field in errors[0].message


def test_prepared_and_async_rollouts_conform_to_openapi_v2(tmp_path: Path) -> None:
    client = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))

    prep = client.post(
        "/rollouts/prepare",
        json={
            "rollout_id": "roll-prep-v2",
            "trace_correlation_id": "trace-prep-v2",
            "seed": 3,
            "telemetry": {"enabled": True, "transport": "poll"},
        },
    )
    assert prep.status_code == 200, prep.text

    # Replaying prepare with a different correlation id conflicts.
    prep_conflict = client.post(
        "/rollouts/prepare",
        json={
            "rollout_id": "roll-prep-v2",
            "trace_correlation_id": "trace-other",
            "seed": 3,
            "telemetry": {"enabled": True, "transport": "poll"},
        },
    )
    assert prep_conflict.status_code == 409

    prepared_status = client.get("/rollouts/roll-prep-v2").json()
    _assert_valid_v2(prepared_status)
    assert prepared_status["status"] == "prepared"
    assert prepared_status["success_status"] == "pending"
    assert prepared_status["trace_correlation_id"] == "trace-prep-v2"
    assert prepared_status["reward_info"] == {"outcome_reward": None}
    assert prepared_status.get("trace") is None
    assert prepared_status.get("usage") is None

    # Conflicting trace_correlation_id on start fails closed with 409.
    bad_start = client.post(
        "/rollouts",
        json={
            "rollout_id": "roll-prep-v2",
            "trace_correlation_id": "trace-wrong",
            "seed": 3,
            "telemetry": {"enabled": True, "transport": "poll"},
            "policy_ref": ECHO_POLICY,
        },
    )
    assert bad_start.status_code == 409

    # Starting async without repeating trace_correlation_id inherits prepared id.
    started = client.post(
        "/rollouts",
        json={
            "rollout_id": "roll-prep-v2",
            "seed": 3,
            "submission_mode": "async",
            "telemetry": {"enabled": True, "transport": "poll"},
            "policy_ref": ECHO_POLICY,
        },
    )
    assert started.status_code == 200, started.text
    running = started.json()
    _assert_valid_v2(running)
    assert running["status"] == "running"
    assert running["success_status"] == "running"
    assert running["trace_correlation_id"] == "trace-prep-v2"
    assert running["reward_info"] == {"outcome_reward": None}
    assert outcome_success(running) is None

    # Idempotent replay without trace_correlation_id matches inherited prepared id.
    replay = client.post(
        "/rollouts",
        json={
            "rollout_id": "roll-prep-v2",
            "seed": 3,
            "submission_mode": "async",
            "telemetry": {"enabled": True, "transport": "poll"},
            "policy_ref": ECHO_POLICY,
        },
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["trace_correlation_id"] == "trace-prep-v2"

    # Completing produces terminal scored v2 record.
    done = client.post("/rollouts/roll-prep-v2/complete")
    assert done.status_code == 200, done.text
    done_body = done.json()
    _assert_valid_v2(done_body)
    assert done_body["status"] == "completed"
    assert done_body["success_status"] == "success"
    assert done_body["trace_correlation_id"] == "trace-prep-v2"
    assert done_body["reward_info"] == {"outcome_reward": 1.0}


def test_start_replay_conflicts_on_changed_or_dropped_trace_correlation_id(
    tmp_path: Path,
) -> None:
    client = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))
    base = {
        "rollout_id": "roll-replay-id",
        "trace_correlation_id": "trace-orig",
        "seed": 0,
        "policy_ref": ECHO_POLICY,
    }
    assert client.post("/rollouts", json=base).status_code == 200
    same = client.post("/rollouts", json=base)
    assert same.status_code == 200 and same.json()["replayed"] is True

    changed = client.post("/rollouts", json={**base, "trace_correlation_id": "trace-new"})
    assert changed.status_code == 409

    dropped = client.post(
        "/rollouts",
        json={"rollout_id": "roll-replay-id", "seed": 0, "policy_ref": ECHO_POLICY},
    )
    assert dropped.status_code == 409


@pytest.mark.parametrize(
    ("raw_outcome", "expected_success_status", "expected_bool"),
    [
        ("completed", "success", True),
        ("failed", "failed", False),
        ("truncated", "failed", False),
        ("cancelled", "cancelled", None),
        ("game_over", "failed", False),
    ],
)
def test_terminal_outcome_maps_honestly_and_preserves_unscored_null(
    tmp_path: Path,
    raw_outcome: str,
    expected_success_status: str,
    expected_bool: bool | None,
) -> None:
    client = TestClient(create_compat_app("digbench_mock", storage_root=tmp_path))
    resp = client.post(
        "/rollouts",
        json={
            "rollout_id": f"roll-{raw_outcome}",
            "trace_correlation_id": f"trace-{raw_outcome}",
            "seed": 0,
            "outcome": raw_outcome,
            "omit_reward": raw_outcome != "completed",
            "policy_ref": DIGBENCH_POLICY,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    _assert_valid_v2(body)
    assert body["status"] == raw_outcome
    assert body["success_status"] == expected_success_status
    assert outcome_success(body) is expected_bool
    if raw_outcome != "completed":
        assert body["reward_info"] == {"outcome_reward": None}
        assert outcome_reward(body) is None


def test_measured_zero_reward_preserved_distinct_from_null(tmp_path: Path) -> None:
    client = TestClient(create_compat_app("digbench_mock", storage_root=tmp_path))
    resp = client.post(
        "/rollouts",
        json={
            "rollout_id": "roll-measured-zero",
            "trace_correlation_id": "trace-measured-zero",
            "seed": 0,
            "outcome": "game_over",
            "omit_reward": False,
            "policy_ref": DIGBENCH_POLICY,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    _assert_valid_v2(body)
    assert body["status"] == "game_over"
    assert body["success_status"] == "failed"
    assert outcome_success(body) is False
    # Before terminal scoring is materialized on a non-completed digbench episode, outcome_reward is null.
    assert body["reward_info"] == {"outcome_reward": None}
    assert outcome_reward(body) is None

    scored = client.post("/reward", json={"rollout_id": "roll-measured-zero"})
    assert scored.status_code in (200, 202), scored.text
    after = client.get("/rollouts/roll-measured-zero").json()
    _assert_valid_v2(after)
    assert after["reward_info"]["outcome_reward"] == 0.0
    assert outcome_reward(after) == 0.0
    assert outcome_reward(after) is not None


def test_unknown_status_fails_closed_to_unknown() -> None:
    assert _success_status_for_rollout_status("in_doubt") == "unknown"
    assert _success_status_for_rollout_status("mystery_state") == "unknown"
    assert _success_status_for_rollout_status("") == "unknown"


@pytest.mark.parametrize("bad_trace_id", ["   ", 123, True, ["x"]])
def test_invalid_trace_correlation_id_returns_422(tmp_path: Path, bad_trace_id: object) -> None:
    client = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))
    resp = client.post(
        "/rollouts",
        json={
            "rollout_id": "roll-bad-trace",
            "trace_correlation_id": bad_trace_id,
            "seed": 0,
            "policy_ref": ECHO_POLICY,
        },
    )
    assert resp.status_code == 422


def test_recovery_preserves_and_backfills_trace_correlation_id(tmp_path: Path) -> None:
    client = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))
    resp = client.post(
        "/rollouts",
        json={
            "rollout_id": "roll-recover-1",
            "trace_correlation_id": "trace-recover-1",
            "seed": 5,
            "policy_ref": ECHO_POLICY,
        },
    )
    assert resp.status_code == 200, resp.text

    # Reopen from durable storage: explicit correlation id survives.
    reopened = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))
    recovered = reopened.get("/rollouts/roll-recover-1").json()
    _assert_valid_v2(recovered)
    assert recovered["trace_correlation_id"] == "trace-recover-1"
    assert recovered["success_status"] == "success"

    # Legacy 0.5.0 manifest without trace_correlation_id recovers deterministically to rollout_id.
    manifest_path = next((tmp_path / "run_manifests").glob("*.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["pin"].pop("trace_correlation_id", None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    legacy = TestClient(create_compat_app("openenv_echo", storage_root=tmp_path))
    legacy_body = legacy.get("/rollouts/roll-recover-1").json()
    _assert_valid_v2(legacy_body)
    assert legacy_body["trace_correlation_id"] == "roll-recover-1"
    assert legacy_body["success_status"] == "success"
