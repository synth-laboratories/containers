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
