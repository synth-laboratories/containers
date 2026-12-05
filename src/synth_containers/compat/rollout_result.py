"""Read the declared rollout result without substituting secondary metrics."""

from collections.abc import Mapping
import math
from typing import Any


def declares_outcome(result: Mapping[str, Any]) -> bool:
    reward_info = result.get("reward_info")
    return (
        "status" in result
        and "success_status" in result
        and isinstance(reward_info, Mapping)
        and "outcome_reward" in reward_info
    )


def outcome_reward(result: Mapping[str, Any]) -> float | None:
    value = result["reward_info"]["outcome_reward"]
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("invalid_rollout_outcome_reward")
    return float(value)


def outcome_success(result: Mapping[str, Any]) -> bool | None:
    return {"success": True, "failed": False}.get(result["success_status"])
