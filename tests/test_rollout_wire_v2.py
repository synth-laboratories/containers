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
