"""GoldRuntime must return server-side rollout capacity on every terminal path."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import synth_containers.gold_runtime as gold_runtime_module
from synth_containers.event_log import RolloutEventLog
from synth_containers.gold_runtime import GoldRuntime
from synth_containers.platform import create_compat_app
from synth_containers.platform.reward_nodes import reward_nodes
from synth_containers.platform.state import PolicyConfig, RolloutPin
from synth_containers.platform.targets import OPENENV_ECHO


class FakeWorld:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakePlanner:
    def __init__(self, *, close_error: Exception | None = None) -> None:
        self.closed = False
        self.close_error = close_error

    def usage(self) -> dict[str, int]:
        return {"calls": 1}

    def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def _pin() -> RolloutPin:
    return RolloutPin(
        rollout_id="rollout-cleanup",
        world_ref="world",
        environment_ref="craftax",
        policy_ref={"harness": "test", "config": "policy"},
        evaluation_plan_ref="plan",
        task_instance_id="task:0",
        stream_id="stream",
        engine_generation=1,
        policy_revision_id=None,
        seed=0,
    )


def _platform() -> Any:
    return SimpleNamespace(
        spec=SimpleNamespace(environment_ref="craftax", max_episode_steps=1),
        policy_configs={
            "policy": PolicyConfig(config_id="policy", harness="test", config={})
        },
        checkpoints={},
        step_calls=0,
    )


def _runtime_with(
    monkeypatch: pytest.MonkeyPatch, world: FakeWorld, planner: FakePlanner
) -> GoldRuntime:
    runtime = GoldRuntime(environment_ref="craftax", task_payload=lambda seed, steps: {})
    monkeypatch.setattr(GoldRuntime, "_world_for", lambda *_args, **_kwargs: world)
    monkeypatch.setattr(gold_runtime_module, "build_planner", lambda *_args, **_kwargs: planner)
    return runtime


def _crash_after_one_step(**kwargs: Any) -> dict[str, Any]:
    kwargs["log"].append("reward_signal", {"step": 1, "value": 1.0, "authority": "environment"})
    raise RuntimeError("policy failed")


def test_policy_failure_closes_world_and_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    world = FakeWorld()
    planner = FakePlanner()
    runtime = _runtime_with(monkeypatch, world, planner)
    monkeypatch.setattr(
        gold_runtime_module,
        "run_episode",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("policy failed")),
    )
    pin = _pin()
    log = RolloutEventLog(pin.rollout_id, pin.stream_id)

    runtime.simulate(_platform(), pin, log)

    assert world.closed is True
    assert planner.closed is True
    assert pin.status == "failed"
    assert pin.terminal_reason == "policy_error"
    assert log.closed is True


def test_policy_failure_leaves_reward_absent_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _runtime_with(monkeypatch, FakeWorld(), FakePlanner())
    monkeypatch.setattr(
        gold_runtime_module,
        "run_episode",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("policy failed")),
    )
    pin = _pin()

    runtime.simulate(_platform(), pin, RolloutEventLog(pin.rollout_id, pin.stream_id))

    outcome = reward_nodes(pin, script_node="reward.txt")
    assert outcome.status == "absent"
    assert outcome.reward is None
    assert outcome.reason == "missing_reward_signal"


def test_failed_gold_rollout_record_reports_reward_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime = _runtime_with(monkeypatch, FakeWorld(), FakePlanner())
    monkeypatch.setattr(gold_runtime_module, "run_episode", _crash_after_one_step)
    spec = replace(OPENENV_ECHO, environment_ref="craftax", runtime=runtime, max_episode_steps=1)
    client = TestClient(create_compat_app(spec, storage_root=tmp_path))

    response = client.post(
        "/rollouts",
        json={
            "task_instance_id": "seed:4",
            "policy_ref": {"harness": "gym_loop", "config": "echo"},
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "failed"
    assert body["steps"] == 1
    assert body["reward"] is None
    assert body["reward_status"] == "absent"
    assert body["reward_info"] == {"outcome_reward": None}
    assert body["reward_signals"] == [None]
    receipt = client.get(f"/rollouts/{body['rollout_id']}/reward").json()
    assert receipt["status"] == "absent"
    assert receipt["reward"] is None
    assert receipt["reasons"] == ["missing_reward_signal"]


def test_world_closes_even_when_planner_close_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    world = FakeWorld()
    planner = FakePlanner(close_error=RuntimeError("planner close failed"))
    runtime = _runtime_with(monkeypatch, world, planner)
    monkeypatch.setattr(
        gold_runtime_module,
        "run_episode",
        lambda **_kwargs: {
            "steps": 0,
            "reward_signals": [],
            "usage": {"calls": 0},
            "frame_digest": "digest",
            "frames": [],
        },
    )

    with pytest.raises(RuntimeError, match="planner close failed"):
        runtime.simulate(
            _platform(),
            _pin(),
            RolloutEventLog("rollout-cleanup", "stream"),
        )

    assert world.closed is True
    assert planner.closed is True


def test_gold_terminal_reason_is_retained(monkeypatch):
    world, planner = FakeWorld(), FakePlanner()
    runtime = _runtime_with(monkeypatch, world, planner)
    monkeypatch.setattr(gold_runtime_module, "run_episode", lambda **kwargs: {
        "steps": 0, "reward_signals": [], "usage": {"calls": 8},
        "frame_digest": "digest", "frames": [],
        "status": "failed", "stopped_on": "policy_no_progress",
    })
    monkeypatch.setattr(gold_runtime_module, "_frames_from_log", lambda *a, **kw: [])
    pin = _pin()
    runtime.simulate(_platform(), pin, RolloutEventLog(pin.rollout_id, pin.stream_id))
    assert pin.status == "failed"
    assert pin.terminal_reason == "policy_no_progress"
