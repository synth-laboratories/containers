"""Consumer vectors for scored, unscored, and incomplete rollout responses."""
import json
from pathlib import Path

import jsonschema
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WIRE = json.loads((ROOT / "contracts/fixtures/rollout-v2/wire.json").read_text())
CONTRACT = yaml.safe_load((ROOT / "openapi/container-contract-v2.yaml").read_text())


def validator(name):
    return jsonschema.Draft202012Validator(
        {"components": CONTRACT["components"], "$ref": "#/components/schemas/" + name}
    )


def test_request_and_measured_and_unavailable_results():
    validator("RolloutRequest").validate(WIRE["request"])
    for key in ("scored", "unscored"):
        validator("RolloutResponse").validate(WIRE[key])


@pytest.mark.parametrize("key", ["status", "success_status", "outcome_reward"])
def test_legacy_response_cannot_supply_missing_evidence_by_default(key):
    row = {**WIRE["scored"], "reward_info": WIRE["scored"]["reward_info"].copy()}
    del (row["reward_info"] if key == "outcome_reward" else row)[key]
    errors = list(validator("RolloutResponse").iter_errors(row))
    assert len(errors) == 1
    assert errors[0].validator == "required"
    assert key in errors[0].message


@pytest.mark.parametrize("key,expected", [("scored", 0.0), ("unscored", None)])
def test_compat_consumer_uses_the_declared_reward_even_with_stale_metrics(key, expected):
    from synth_containers.compat.base import _extract_reward
    from synth_containers.compat.service_http import normalize_service_rollout_result

    row = dict(WIRE[key], score=9, metrics={"outcome_reward": 9}, success=True)
    assert _extract_reward(row) == expected
    normalized = normalize_service_rollout_result(result=row, rollout_id="retry", trace_correlation_id=None)
    assert normalized["score"] == normalized["metrics"]["outcome_reward"] == expected
    assert normalized["success"] is (key == "scored")


@pytest.mark.parametrize("invalid", [True, "0", float("nan"), float("inf")])
def test_compat_refuses_invalid_declared_reward(invalid):
    from synth_containers.compat.service_http import derive_service_rollout_score

    with pytest.raises(ValueError, match="invalid_rollout_outcome_reward"):
        derive_service_rollout_score(dict(WIRE["scored"], reward_info={"outcome_reward": invalid}))
    assert derive_service_rollout_score({"score": 2}) == 2


def test_paged_consumer_vectors_match_the_producer():
    from synth_containers.event_log import RolloutEventLog, poll_payload

    log = RolloutEventLog(rollout_id="roll-2", stream_id="sse")
    for step in (1, 2):
        log.append("env.step", {"step": step})
    log.mark_closed()
    after = 0
    for expected in WIRE["event_pages"]:
        validator("RolloutEventsPage").validate(expected)
        actual = poll_payload(log, after=after, limit=1)
        assert actual["cursor"] == expected["cursor"]
        generated_event, = actual["events"]
        recorded_event, = expected["events"]
        assert generated_event | {"ts": recorded_event["ts"]} == recorded_event
        after = actual["cursor"]["next"]
    assert after == 2
    assert not actual["cursor"]["has_more"]


def test_shared_v1_negative_has_a_typed_rejection():
    error, = validator("RolloutResponse").iter_errors(WIRE["v1_missing_success_status"])
    assert error.validator == "required"
    assert "success_status" in error.message
