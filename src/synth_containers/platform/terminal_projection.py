"""Truthful terminal facts projected from a rollout's durable journal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..wire import RolloutState, lifecycle_projection

if TYPE_CHECKING:
    from ..event_log import RolloutEventLog
    from .state_records import RolloutPin

_COMPAT_SUCCESS_STATUS: dict[str, str] = {
    "prepared": lifecycle_projection(RolloutState.QUEUED)["success_status"],
    "queued": lifecycle_projection(RolloutState.QUEUED)["success_status"],
    "pending": lifecycle_projection(RolloutState.QUEUED)["success_status"],
    "running": lifecycle_projection(RolloutState.RUNNING)["success_status"],
    "in_progress": lifecycle_projection(RolloutState.RUNNING)["success_status"],
    "cancelling": lifecycle_projection(RolloutState.RUNNING)["success_status"],
    "paused": lifecycle_projection(RolloutState.PAUSED)["success_status"],
    "completed": lifecycle_projection(RolloutState.COMPLETED)["success_status"],
    "failed": lifecycle_projection(RolloutState.FAILED)["success_status"],
    "error": lifecycle_projection(RolloutState.FAILED)["success_status"],
    "truncated": lifecycle_projection(RolloutState.FAILED)["success_status"],
    "game_over": lifecycle_projection(RolloutState.FAILED)["success_status"],
    "cancelled": lifecycle_projection(RolloutState.CANCELLED)["success_status"],
    "canceled": lifecycle_projection(RolloutState.CANCELLED)["success_status"],
    "terminated": lifecycle_projection(RolloutState.CANCELLED)["success_status"],
    "stopped": lifecycle_projection(RolloutState.CANCELLED)["success_status"],
    "in_doubt": "unknown",
}

_FAILED_TERMINAL_STATUSES = frozenset({
    "failed",
    "truncated",
    "cancelled",
    "terminated",
    "stopped",
})


def success_status_for_rollout_status(status: str) -> str:
    """Map compat rollout status to rollout-v2 success_status; fail closed on unknown."""
    normalized = str(status or "").strip().lower()
    return _COMPAT_SUCCESS_STATUS.get(normalized, "unknown")


_TERMINAL_STATUSES = {
    "completed",
    "failed",
    "truncated",
    "cancelled",
    "terminated",
    "stopped",
    "game_over",
}
_STEP_KINDS = {
    "action",
    "action_applied",
    "env.episode.closed",
    "frame",
    "observation",
    "reward_signal",
    "span.step.closed",
    "state_transition",
    "status",
    "terminal",
}


def terminal_journal_facts(log: RolloutEventLog | None) -> dict[str, Any]:
    """Return lifecycle facts without confusing sequence with env steps."""

    if log is None:
        return {}
    facts: dict[str, Any] = {}
    steps: int | None = None
    for envelope in log.after(0):
        payload = envelope.payload
        if envelope.kind in _STEP_KINDS:
            for key in ("steps", "step"):
                value = payload.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    steps = value if steps is None else max(steps, value)
        if envelope.kind not in {"env.episode.closed", "status", "terminal"}:
            continue
        status = str(payload.get("status") or "").strip().lower()
        if status not in _TERMINAL_STATUSES:
            continue
        facts["status"] = status
        for key in ("reason", "detail", "error"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                facts[key] = value.strip()
    if steps is not None:
        facts["steps"] = steps
    return facts


def build_rollout_response(
    pin: RolloutPin,
    descriptor: dict[str, Any],
    *,
    reward: dict[str, Any] | None,
    log: RolloutEventLog | None,
    trace_ref: dict[str, Any] | None,
) -> dict[str, Any]:
    """Project authoritative compat pin, journal facts and reward into rollout-v2 payload."""
    terminal = terminal_journal_facts(log)
    failed_terminal = pin.terminal and pin.status in _FAILED_TERMINAL_STATUSES
    reason = terminal.get("reason") or pin.terminal_reason
    detail = terminal.get("detail") or terminal.get("error")
    if failed_terminal:
        reason = reason or "producer_failure"
        detail = detail or f"producer terminated rollout with status {pin.status}"
    reward_value = reward.get("reward") if reward is not None else None
    payload: dict[str, Any] = {
        "rollout_id": pin.rollout_id,
        "trace_correlation_id": pin.trace_correlation_id or pin.rollout_id,
        "status": pin.status,
        "success_status": success_status_for_rollout_status(pin.status),
        "world_ref": pin.world_ref,
        "environment_ref": pin.environment_ref,
        "policy_ref": pin.policy_ref,
        "evaluation_plan_ref": pin.evaluation_plan_ref,
        "task_instance_id": pin.task_instance_id,
        "replicate_index": pin.replicate_index,
        "attempt_index": pin.attempt_index,
        "retry_of": pin.retry_of,
        "policy_version": pin.policy_version,
        "stream": descriptor,
        # A zero is a scored outcome, not an absent reward. Harbor
        # finalizes its verifier result as part of its terminal runtime,
        # so expose the materialized receipt on the authoritative rollout
        # record as well as on the dedicated reward route.
        "reward": reward_value,
        "reward_status": reward.get("status") if reward is not None else None,
        "reward_info": {"outcome_reward": reward_value},
        "steps": terminal.get("steps"),
        "reason": reason,
        "detail": detail,
        "research_context": {
            "schemaVersion": "synth.eval-research-context.v1",
            "environmentVersion": pin.environment_version,
        },
        # Same pin fields the completed-rollout.v1 manifest already
        # persists. Omitting them here made annotation receipts look
        # unscored: they copied `reward_signals` from GET /rollouts, which
        # never carried the field.
        "reward_signals": list(pin.reward_signals),
        "native_script_reward": pin.native_script_reward,
        "child_rollout_id": pin.child_rollout_id,
        "child_resource_ref": pin.child_resource_ref,
        "engine_generation": pin.engine_generation,
        "policy_revision_id": pin.policy_revision_id,
        "terminated": pin.terminal,
        "truncated": pin.status == "truncated",
        "resume_from_checkpoint_id": pin.resume_from_checkpoint_id,
        "scheduled_checkpoints": pin.scheduled_checkpoints,
        "annotation_protocol_revision_id": pin.annotation_protocol_revision_id,
    }
    if pin.seed is not None:
        payload["seed"] = pin.seed
    if pin.usage is not None:
        payload["usage"] = pin.usage
    if trace_ref is not None:
        payload["trace"] = trace_ref
    return payload
