"""In-process containers-compat façade: pins, leases, policies, logs, /reward."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time as time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..event_log import (
    CONTROL_SUBSCRIBED,
    RolloutEventLog,
    stream_descriptor,
    validate_rollout_id,
)
from ..metadata import (
    LIVE_EVAL_PROTOCOL,
    RuntimeReadiness,
    compose_metadata_payload,
    runtime_provenance_from_environment,
)
from ..live_annotation.service import LiveAnnotationService, annotation_channel
from ..wire import RolloutState, lifecycle_projection
from .affordances import bind_recipe
from .journal_retention import journal_retention, retention_ttl_seconds
from .journal_pages import journal_events_payload
from .http_requests import CreateRolloutRequest, ISOLATED_POLICY_HARNESS, NANOHORIZON_HARNESS
from .policy_process import DEFAULT_HEURISTIC, IsolatedPolicyProcess
from .reward_nodes import reward_nodes
from .reward_plan import PlanOutcome, classify_plan_outcome
from .runtime import runtime_for
from .seal import seal_rollout_log, validate_rollout_seal
from .terminal_projection import terminal_journal_facts
from .targets import (
    PolicyInstallStatus,
    RewardKind,
    TargetRuntimeKind,
    TargetSpec,
    TaskInstanceStatus,
    advertised_reward_authority,
    advertised_reward_calculator,
)
from .reward import reward_api_catalog
from .trace_bundle import (
    HarborTraceBundleRef,
    inspect_harbor_trace_bundle,
    materialize_harbor_trace_bundle,
)


from .state_records import (
    load_materialized_task_instances,
    persist_materialized_task_instances,
    PolicyConfig as PolicyConfig,
    PolicyRevision as PolicyRevision,
    RewardNode as RewardNode,
    RolloutPin as RolloutPin,
    _digest as _digest,
    _checkpoint_digest as _checkpoint_digest,
    _seed_from_task_instance_id as _seed_from_task_instance_id,
    _atomic_json as _atomic_json,
)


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


POLICY_REVISION_SCHEMA = "synth.policy-revision.v1"
NEXT_ROLLOUT_UPDATE_PROFILE = "next_rollout_update.v1"
MAX_POLICY_REVISIONS = 1024
_POLICY_REVISION_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SECRET_KEY_SUFFIXES = ("apikey", "secret", "token", "password")


def _contains_secret_key(value: Any) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).replace("_", "").replace("-", "").lower()
            if normalized == "credential" or normalized.endswith(_SECRET_KEY_SUFFIXES):
                return True
            if _contains_secret_key(child):
                return True
        return False
    if isinstance(value, list):
        return any(_contains_secret_key(child) for child in value)
    return False


def _policy_config_from_components(components: dict[str, Any]) -> dict[str, Any]:
    raw_config = components.get("config")
    config = deepcopy(raw_config) if isinstance(raw_config, dict) else {}
    if "prompt_fields" in components and "prompt_fields" not in config:
        config["prompt_fields"] = deepcopy(components["prompt_fields"])
    return config


def _success_status_for_rollout_status(status: str) -> str:
    """Map compat rollout status to rollout-v2 success_status; fail closed on unknown."""
    normalized = str(status or "").strip().lower()
    return _COMPAT_SUCCESS_STATUS.get(normalized, "unknown")


class CompatPlatform:
    MAX_POLICY_REVISIONS = MAX_POLICY_REVISIONS

    def __init__(
        self,
        spec: TargetSpec,
        *,
        storage_root: str | Path | None = None,
        runtime_config: dict[str, Any] | None = None,
        enable_policy_revision: bool = False,
    ) -> None:
        self.spec = spec
        self.enable_policy_revision = bool(enable_policy_revision)
        # Process-local runtime extensions (for example a private, pinned
        # Harbor/Dock task bundle) are deliberately not part of target
        # metadata or the trace envelope.  Runtimes may read this immutable
        # construction input, but callers cannot mutate it through HTTP.
        self.runtime_config = dict(runtime_config or {})
        self.storage_root = (
            Path(storage_root)
            if storage_root is not None
            else Path(tempfile.mkdtemp(prefix="synth-containers-events-"))
        )
        self.engine_generation = 1
        self.policy_generation = 1
        self.active_leases = 0
        self.logs: dict[str, RolloutEventLog] = {}
        self.stream_bindings: dict[str, tuple[str, str]] = {}
        self.pins: dict[str, RolloutPin] = {}
        self._prepared_trace_ids: dict[str, str] = {}
        self.materialized_task_instances: dict[str, dict[str, Any]] = (
            load_materialized_task_instances(self.storage_root)
        )
        self.policy_configs: dict[str, PolicyConfig] = {}
        self.policy_revisions: dict[str, PolicyRevision] = {}
        self._prepared_policy_revisions: dict[str, dict[str, Any]] = {}
        self.current_policy_revision_id: str | None = None
        self.reward_executions: dict[str, dict[str, Any]] = {}
        self.reward_by_execution_id: dict[str, dict[str, Any]] = {}
        self.evaluations: dict[str, dict[str, Any]] = {}
        self.evaluation_logs: dict[str, list[dict[str, Any]]] = {}
        self.artifacts: dict[str, dict[str, Any]] = {}
        self.seals: dict[str, dict[str, Any]] = {}
        self.trace_bundles: dict[str, HarborTraceBundleRef] = {}
        self.trace_bundle_errors: dict[str, str] = {}
        self.checkpoints: dict[str, dict[str, Any]] = {}
        self.stopped_worlds: set[str] = set()
        self.step_calls = 0
        self.start_session_calls = 0
        self.policy_code: bytes | None = None
        self.policy_process: IsolatedPolicyProcess | None = None
        self.live_annotation = LiveAnnotationService(self.storage_root)
        self._state_lock = threading.RLock()
        # Policy startup may wait on candidate code. Keep mutation ordering
        # independent of the lock used by status and rollout readers.
        self._policy_mutation_lock = threading.RLock()
        self._seed_default_policies()
        self._recover_checkpoints()
        self._recover_completed_rollouts()

    def _durable_key(self, rollout_id: str) -> str:
        return hashlib.sha256(rollout_id.encode("utf-8")).hexdigest()

    def _manifest_path(self, rollout_id: str) -> Path:
        return self.storage_root / "run_manifests" / f"{self._durable_key(rollout_id)}.json"

    def _reward_path(self, rollout_id: str) -> Path:
        return self.storage_root / "reward_receipts" / f"{self._durable_key(rollout_id)}.json"

    def _checkpoint_path(self, checkpoint_id: str) -> Path:
        return self.storage_root / "checkpoints" / f"{self._durable_key(checkpoint_id)}.json"

    def _recover_checkpoints(self) -> None:
        root = self.storage_root / "checkpoints"
        if not root.is_dir():
            return
        for path in sorted(root.glob("*.json")):
            record = self._read_checkpoint_record(path)
            if record is not None:
                self.checkpoints[str(record["checkpoint_id"])] = record

    def _read_checkpoint_record(self, path: Path) -> dict[str, Any] | None:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("schema_version") != "synth.containers.checkpoint.v1":
            raise ValueError(f"checkpoint_schema:{path.name}")
        checkpoint_id = str(record.get("checkpoint_id") or "")
        if not checkpoint_id or path.name != f"{self._durable_key(checkpoint_id)}.json":
            raise ValueError(f"checkpoint_identity:{path.name}")
        if record.get("target_id") != self.spec.target_id:
            return None
        expected_digest = _checkpoint_digest(
            {key: value for key, value in record.items() if key != "content_digest"}
        )
        if record.get("content_digest") != expected_digest:
            raise ValueError(f"checkpoint_digest:{checkpoint_id}")
        return record

    @staticmethod
    def _confirm_checkpoint_directory(path: Path) -> None:
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def record_checkpoint(self, record: dict[str, Any]) -> dict[str, Any]:
        """Freeze native JSON facts before acknowledging durable checkpoint bytes.

        See docs/specs/native-checkpoint-custody-v1.md. This process owns the
        target/schema/digest. It is not a portable checkpoint import interface.
        """
        checkpoint_id = record.get("checkpoint_id")
        if (
            not isinstance(checkpoint_id, str) or not checkpoint_id
            or checkpoint_id != checkpoint_id.strip() or len(checkpoint_id.encode()) > 1024
        ):
            raise ValueError("checkpoint_id_requires_bounded_canonical_string")
        if {"schema_version", "target_id", "content_digest"} & record.keys():
            raise ValueError("checkpoint_reserved_authority_fields")
        try:
            # Use the existing v1 JSON codec, but freeze its actual file value
            # once. Caller aliases and tuple/list differences cannot change the
            # retained in-memory value or make restart produce another cut.
            captured = json.loads(json.dumps(
                record, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
            ))
        except (ValueError, TypeError, RecursionError) as error:
            raise ValueError("checkpoint_payload_invalid_json") from error
        durable = {
            **captured,
            "schema_version": "synth.containers.checkpoint.v1",
            "target_id": self.spec.target_id,
        }
        durable["content_digest"] = _checkpoint_digest(durable)
        path = self._checkpoint_path(checkpoint_id)
        with self._state_lock:
            cached = self.checkpoints.get(checkpoint_id)
            if cached is not None and cached != durable:
                raise ValueError(f"checkpoint_identity_conflict:{checkpoint_id}")
            try:
                existing = self._read_checkpoint_record(path)
            except FileNotFoundError:
                self._atomic_json(path, durable)
            else:
                if existing != durable:
                    raise ValueError(f"checkpoint_identity_conflict:{checkpoint_id}")
                # A previous replace may have committed before its ack or
                # directory barrier failed. Confirm the original; never rewrite.
                self._confirm_checkpoint_directory(path)
            self.checkpoints[checkpoint_id] = durable
            return deepcopy(durable)

    def drop_checkpoint(self, checkpoint_id: str) -> None:
        """Forget a checkpoint. Idempotent if the id or file is already gone."""

        with self._state_lock:
            if self.checkpoint_is_retained(checkpoint_id):
                raise RuntimeError("checkpoint_has_retention_roots")
            path = self._checkpoint_path(checkpoint_id)
            try:
                existing = self._read_checkpoint_record(path)
            except FileNotFoundError:
                if checkpoint_id not in self.checkpoints:
                    return
            else:
                if existing is None or (
                    checkpoint_id in self.checkpoints and self.checkpoints[checkpoint_id] != existing
                ):
                    raise ValueError(f"checkpoint_identity_conflict:{checkpoint_id}")
                path.unlink()
            # Keep memory and original identity when unlink or the durability
            # barrier fails. An absent file on retry still needs this barrier.
            self._confirm_checkpoint_directory(path)
            self.checkpoints.pop(checkpoint_id, None)

    def retain_checkpoint(self, checkpoint_id: str, *, owner_kind: str, owner_id: str) -> str:
        """Owning runtime registers active continuation/fork/archive custody."""
        from ..checkpoint_retention import retain_checkpoint
        with self._state_lock:
            if checkpoint_id not in self.checkpoints:
                raise ValueError("checkpoint_retention_subject_missing")
            try:
                retained = self._read_checkpoint_record(self._checkpoint_path(checkpoint_id))
            except FileNotFoundError as error:
                raise ValueError("checkpoint_retention_subject_missing") from error
            if retained != self.checkpoints[checkpoint_id]:
                raise ValueError(f"checkpoint_identity_conflict:{checkpoint_id}")
            self._confirm_checkpoint_directory(self._checkpoint_path(checkpoint_id))
            return retain_checkpoint(self.storage_root, checkpoint_id, owner_kind=owner_kind, owner_id=owner_id)

    def release_checkpoint_root(self, checkpoint_id: str, *, owner_kind: str, owner_id: str) -> None:
        from ..checkpoint_retention import release_checkpoint_root
        with self._state_lock:
            release_checkpoint_root(self.storage_root, checkpoint_id, owner_kind=owner_kind, owner_id=owner_id)

    def checkpoint_is_retained(self, checkpoint_id: str) -> bool:
        from ..checkpoint_retention import checkpoint_is_retained
        with self._state_lock:
            return checkpoint_is_retained(self.storage_root, checkpoint_id)

    @staticmethod
    def _receipt_digest(value: dict[str, Any]) -> str:
        blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()

    _atomic_json = staticmethod(_atomic_json)

    def _persist_completed_rollout(self, pin: RolloutPin) -> None:
        manifest = {
            "schema": "synth.containers.completed-rollout.v1",
            "target_id": self.spec.target_id,
            "rollout_id": pin.rollout_id,
            "stream_id": pin.stream_id,
            "stream_binding": list(self.stream_bindings[pin.rollout_id]),
            "pin": {
                "world_ref": pin.world_ref,
                "environment_ref": pin.environment_ref,
                "policy_ref": {key: value for key, value in pin.policy_ref.items() if key != "code"},
                "evaluation_plan_ref": pin.evaluation_plan_ref,
                "task_instance_id": pin.task_instance_id,
                "engine_generation": pin.engine_generation,
                "policy_revision_id": pin.policy_revision_id,
                "replicate_index": pin.replicate_index,
                "attempt_index": pin.attempt_index,
                "retry_of": pin.retry_of,
                "policy_version": pin.policy_version,
                "trace_correlation_id": pin.trace_correlation_id,
                "seed": pin.seed,
                "environment_version": pin.environment_version,
                "max_steps": pin.max_steps,
                "max_calls": pin.max_calls,
                "child_rollout_id": pin.child_rollout_id,
                "child_resource_ref": pin.child_resource_ref,
                "usage": pin.usage,
                "status": pin.status,
                "terminal_reason": pin.terminal_reason,
                "reward_signals": pin.reward_signals,
                "native_script_reward": pin.native_script_reward,
                "hillclimb_nodes": [node.to_dict() for node in (pin.hillclimb_nodes or ())],
                "env_generation": pin.env_generation,
                "omit_reward": pin.omit_reward,
                "outcome": pin.outcome,
                "session_dropped": pin.session_dropped,
                "reward_kind": pin.reward_kind,
                "checkpoint_schedule": pin.checkpoint_schedule,
                "resume_from_checkpoint_id": pin.resume_from_checkpoint_id,
                "scheduled_checkpoints": pin.scheduled_checkpoints,
                "annotation_protocol_revision_id": pin.annotation_protocol_revision_id,
            },
        }
        self._atomic_json(self._manifest_path(pin.rollout_id), manifest)

    def _recover_completed_rollouts(self) -> None:
        root = self.storage_root / "run_manifests"
        if not root.is_dir():
            return
        for path in sorted(root.glob("*.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("schema") != "synth.containers.completed-rollout.v1":
                raise ValueError(f"completed_rollout_manifest_schema:{path.name}")
            if manifest.get("target_id") != self.spec.target_id:
                continue
            rollout_id = str(manifest.get("rollout_id") or "")
            validate_rollout_id(rollout_id)
            expected_name = f"{self._durable_key(rollout_id)}.json"
            if path.name != expected_name:
                raise ValueError(f"completed_rollout_manifest_identity:{path.name}")
            stream_id = str(manifest.get("stream_id") or "")
            if stream_id != f"stream:{rollout_id}":
                raise ValueError(f"completed_rollout_stream_identity:{rollout_id}")
            journal = self.storage_root / "event_logs" / expected_name.replace(".json", ".jsonl")
            log = RolloutEventLog.recover(
                rollout_id=rollout_id,
                stream_id=stream_id,
                journal_path=journal,
            )
            seal_path = self.storage_root / "seals" / f"{rollout_id}.trace-v5.json"
            seal = json.loads(seal_path.read_text(encoding="utf-8"))
            validate_rollout_seal(seal)
            if seal.get("rollout_id") != rollout_id or seal.get("high_water") != log.high_water:
                raise ValueError(f"completed_rollout_seal_identity:{rollout_id}")
            expected_seal = seal_rollout_log(
                log,
                pin=seal.get("pin") if isinstance(seal.get("pin"), dict) else None,
            )
            if expected_seal["content_digest"] != seal["content_digest"]:
                raise ValueError(f"completed_rollout_seal_log_mismatch:{rollout_id}")
            binding = manifest.get("stream_binding")
            if not isinstance(binding, list) or len(binding) != 2:
                raise ValueError(f"completed_rollout_stream_binding:{rollout_id}")
            raw_pin = manifest.get("pin")
            if not isinstance(raw_pin, dict):
                raise ValueError(f"completed_rollout_pin:{rollout_id}")
            nodes = tuple(
                RewardNode(
                    node_id=str(row["node_id"]),
                    kind=str(row["kind"]),
                    authority=str(row["authority"]),
                    status=str(row["status"]),
                    value=row.get("value"),
                )
                for row in (raw_pin.get("hillclimb_nodes") or [])
            )
            pin = RolloutPin(
                rollout_id=rollout_id,
                world_ref=str(raw_pin["world_ref"]),
                environment_ref=str(raw_pin["environment_ref"]),
                policy_ref=dict(raw_pin["policy_ref"]),
                evaluation_plan_ref=str(raw_pin["evaluation_plan_ref"]),
                task_instance_id=str(raw_pin["task_instance_id"]),
                stream_id=stream_id,
                engine_generation=int(raw_pin["engine_generation"]),
                policy_revision_id=raw_pin.get("policy_revision_id"),
                replicate_index=raw_pin.get("replicate_index"),
                attempt_index=raw_pin.get("attempt_index"),
                retry_of=raw_pin.get("retry_of"),
                policy_version=raw_pin.get("policy_version"),
                trace_correlation_id=raw_pin.get("trace_correlation_id") or rollout_id,
                seed=raw_pin.get("seed"),
                environment_version=raw_pin.get("environment_version"),
                max_steps=raw_pin.get("max_steps"),
                max_calls=raw_pin.get("max_calls"),
                child_rollout_id=raw_pin.get("child_rollout_id"),
                child_resource_ref=raw_pin.get("child_resource_ref"),
                usage=raw_pin.get("usage"),
                terminal=True,
                status=str(raw_pin["status"]),
                terminal_reason=raw_pin.get("terminal_reason"),
                started=True,
                reward_signals=list(raw_pin.get("reward_signals") or []),
                native_script_reward=raw_pin.get("native_script_reward"),
                hillclimb_nodes=nodes or None,
                env_generation=int(raw_pin.get("env_generation") or 1),
                omit_reward=bool(raw_pin.get("omit_reward")),
                outcome=raw_pin.get("outcome"),
                session_dropped=bool(raw_pin.get("session_dropped")),
                reward_kind=str(raw_pin.get("reward_kind") or self.spec.reward_kind),
                checkpoint_schedule=raw_pin.get("checkpoint_schedule"),
                resume_from_checkpoint_id=raw_pin.get("resume_from_checkpoint_id"),
                scheduled_checkpoints=list(raw_pin.get("scheduled_checkpoints") or []),
                annotation_protocol_revision_id=raw_pin.get("annotation_protocol_revision_id"),
            )
            self.logs[rollout_id] = log
            self.stream_bindings[rollout_id] = (str(binding[0]), str(binding[1]))
            self.pins[rollout_id] = pin
            self.seals[rollout_id] = seal
            self._ensure_harbor_trace_bundle(pin=pin, log=log, seal=seal)
            reward_path = self._reward_path(rollout_id)
            if reward_path.is_file():
                wrapper = json.loads(reward_path.read_text(encoding="utf-8"))
                reward = wrapper.get("receipt") if isinstance(wrapper, dict) else None
                if (
                    wrapper.get("schema") != "synth.containers.reward-receipt.v1"
                    or not isinstance(reward, dict)
                    or wrapper.get("content_digest") != self._receipt_digest(reward)
                ):
                    raise ValueError(f"reward_receipt_digest:{rollout_id}")
                if reward.get("rollout_id") != rollout_id:
                    raise ValueError(f"reward_receipt_identity:{rollout_id}")
                self.reward_executions[rollout_id] = reward
                execution_id = reward.get("execution_id")
                if execution_id:
                    self.reward_by_execution_id[str(execution_id)] = reward

    def _seed_default_policies(self) -> None:
        for seed in self.spec.policy_seeds:
            self.policy_configs[seed.config_id] = PolicyConfig(
                config_id=seed.config_id,
                harness=seed.harness,
                config=dict(seed.config),
            )
        if self.spec.default_policy_harness in {ISOLATED_POLICY_HARNESS, NANOHORIZON_HARNESS}:
            return
        self.policy_configs.setdefault(
            "luna_med",
            PolicyConfig(
                config_id="luna_med",
                harness=self.spec.default_policy_harness,
                config={"model": "gpt-5.6-luna", "effort": "medium", "compact_every": 16},
            ),
        )
        self.policy_configs.setdefault(
            "sol_med",
            PolicyConfig(
                config_id="sol_med",
                harness=self.spec.default_policy_harness,
                config={"model": "gpt-5.6-sol", "effort": "medium"},
            ),
        )

    def _advertised_policy_refs(self) -> list[dict[str, Any]]:
        """Pins Desktop can bind before start. Harbor = two configs; dig.bench = two harnesses."""
        if self.spec.policy_seeds:
            refs = []
            for seed in self.spec.policy_seeds:
                ref = {"harness": seed.harness, "config": seed.config_id, "code": None}
                # Policy identity is useful to admission and the UI, but the
                # sampler configuration may also contain credential selectors
                # and transport details. Project only the public identity.
                for key in ("model", "provider", "api"):
                    value = seed.config.get(key)
                    if isinstance(value, str) and value.strip():
                        ref[key] = value.strip()
                refs.append(ref)
            return refs
        if self.spec.default_policy_harness == ISOLATED_POLICY_HARNESS:
            return [{"harness": ISOLATED_POLICY_HARNESS, "config": None, "code": None}]
        if self.spec.default_policy_harness == NANOHORIZON_HARNESS:
            return [{"harness": NANOHORIZON_HARNESS, "config": None, "code": None}]
        return [
            {
                "harness": self.spec.default_policy_harness,
                "config": "luna_med",
                "code": None,
            },
            {
                "harness": self.spec.default_policy_harness,
                "config": "sol_med",
                "code": None,
            },
        ]

    def _task_identity(self) -> tuple[str, str]:
        if self.spec.task_id and self.spec.task_family:
            return self.spec.task_id, self.spec.task_family
        identity_haystack = " ".join(
            (
                self.spec.target_id,
                self.spec.world_ref,
                self.spec.environment_ref,
                self.spec.evaluation_plan_ref,
            )
        ).lower()
        inferred_family = "craftax" if "craftax" in identity_haystack else self.spec.target_id
        return self.spec.task_id or inferred_family, self.spec.task_family or inferred_family

    def _task_definition_locked(self) -> dict[str, Any]:
        task_id, family = self._task_identity()
        return {
            "id": task_id,
            "family": family,
            "world_ref": self.spec.world_ref,
            "environment_ref": self.spec.environment_ref,
            "evaluation_plan_ref": self.spec.evaluation_plan_ref,
            "max_episode_steps": self.spec.max_episode_steps,
        }

    def _catalog_policy_ref_locked(self, pin: RolloutPin) -> dict[str, Any]:
        """Project policy identity without executable code or secret-bearing config."""
        harness = pin.policy_ref.get("harness")
        config_id = pin.policy_ref.get("config")
        result: dict[str, Any] = {"harness": harness, "config": config_id}
        config = self.policy_configs.get(str(config_id or ""))
        if config is not None:
            for key in ("model", "provider"):
                value = config.config.get(key)
                if isinstance(value, str) and value.strip():
                    result[key] = value.strip()
        return result

    @staticmethod
    def _catalog_status(pin: RolloutPin) -> TaskInstanceStatus:
        if not pin.started:
            return TaskInstanceStatus.PREPARED
        if not pin.terminal:
            return TaskInstanceStatus.RUNNING
        try:
            return TaskInstanceStatus(pin.status)
        except ValueError:
            return TaskInstanceStatus.TERMINAL

    def _task_instance_locked(self, pin: RolloutPin, task_id: str) -> dict[str, Any]:
        reward = self.reward_executions.get(pin.rollout_id)
        return {
            "id": pin.rollout_id,
            "task_id": task_id,
            "task_instance_id": pin.task_instance_id,
            "rollout_id": pin.rollout_id,
            "seed": pin.seed,
            "status": self._catalog_status(pin),
            "terminal": pin.terminal,
            "started": pin.started,
            "reward": reward.get("reward") if reward is not None else None,
            "policy_ref": self._catalog_policy_ref_locked(pin),
            "policy_revision_id": pin.policy_revision_id,
        }

    def materialize_task_instances(self, task_id: str, seeds: list[int]) -> list[dict[str, Any]]:
        """Idempotently declare deterministic, non-spending task instances."""
        with self._state_lock:
            declared_task = str(self._task_definition_locked()["id"])
            if task_id != declared_task:
                raise ValueError(f"unknown_task:{task_id}")
            rows: list[dict[str, Any]] = []
            for seed in seeds:
                instance_id = f"{task_id}:seed:{seed}"
                row = self.materialized_task_instances.setdefault(
                    instance_id,
                    {
                        "id": instance_id,
                        "task_id": task_id,
                        "task_instance_id": instance_id,
                        "seed": seed,
                        "status": "planned",
                        "terminal": False,
                        "started": False,
                        "rollout_id": None,
                        "reward": None,
                        "policy_ref": None,
                        "policy_revision_id": None,
                    },
                )
                rows.append(dict(row))
            persist_materialized_task_instances(self.storage_root, self.materialized_task_instances)
            return rows

    def task_catalog_payload(self) -> dict[str, Any]:
        """Snapshot definitions and RolloutPin-backed instances atomically."""
        with self._state_lock:
            task = self._task_definition_locked()
            by_instance = {
                key: dict(value) for key, value in self.materialized_task_instances.items()
            }
            for pin in self.pins.values():
                row = self._task_instance_locked(pin, str(task["id"]))
                row["id"] = pin.task_instance_id
                by_instance[pin.task_instance_id] = row
            instances = list(by_instance.values())
            return {
                "schema_version": "synth.container.task-catalog.v1",
                "tasks": [task],
                "instances": instances,
            }

    def task_info_payload(self) -> dict[str, Any]:
        with self._state_lock:
            return self._task_definition_locked()

    def metadata_payload(self) -> dict[str, Any]:
        services = {
            "world": self.spec.world_ref,
            "environment": self.spec.environment_ref,
            "policy": f"policy:{self.spec.default_policy_harness}",
            "evaluator": self.spec.evaluation_plan_ref,
            "relay": "relay:event_log",
        }
        advertised = self.spec.affordances.advertised()
        booleans = {
            role: {name: level != "unsupported" for name, level in items.items()}
            for role, items in advertised.items()
        }
        policy_refs = self._advertised_policy_refs()
        payload = {
            "world_ref": self.spec.world_ref,
            "environment_ref": self.spec.environment_ref,
            "policy_ref": policy_refs[0],
            "policy_refs": policy_refs,
            "evaluation_plan_ref": self.spec.evaluation_plan_ref,
            "task_instance_id": None,
            "adapter_chain": list(self.spec.adapter_chain),
            "affordances": advertised,
            "affordance_booleans": booleans,
            "scale_leases": self.spec.scale_leases,
            "active_leases": self.active_leases,
            "retention": self.spec.retention,
            "logical_service_ids": services,
            "reward_authority": advertised_reward_authority(self.spec),
            "reward_calculator": advertised_reward_calculator(self.spec).value,
            "live_reward": self.spec.live_reward,
            "live_frames": self.spec.live_frames,
            "true_checkpoint": self.spec.true_checkpoint,
            "blocking_trial": self.spec.blocking_trial,
            "mcp_bind": self.spec.mcp_bind,
            "reconnect": self.spec.reconnect,
            "event_kinds": list(self.spec.event_kinds),
            "target_id": self.spec.target_id,
            "runtime_family": self.spec.runtime_family.value,
            "max_episode_steps": self.spec.max_episode_steps,
            "reward_api": reward_api_catalog(
                calculator=advertised_reward_calculator(self.spec),
                authority=advertised_reward_authority(self.spec),
                aggregation=str(self.spec.reward_kind),
                live=bool(self.spec.live_reward),
            ),
            # This facade owns the complete prepare → start → reconcile →
            # reward workflow and seals its durable event log on terminal
            # rollout.  Advertise that contract explicitly so Workshop can
            # register it as a first-class live environment rather than
            # inferring compatibility from a healthy HTTP endpoint or SSE.
            "capabilities": {
                "protocol": "synth.container.live-eval.v1",
                "operations": {
                    "rollouts.prepare": True,
                    "rollouts.start_prepared": True,
                    "rollouts.get": True,
                    "rollouts.poll": True,
                    "reward.get": True,
                    "trace_v5.capture": True,
                    # Observe-only live annotation: a digest-pinned protocol
                    # tails the rollout stream and publishes provisional
                    # findings on a sibling stream declared by the descriptor.
                    "annotation.live": True,
                    "annotation.protocol.put": True,
                },
                "policy_refs": policy_refs,
            },
            "live_annotation": self.live_annotation.advertisement(),
        }
        if self.enable_policy_revision:
            payload["policy_revision"] = {
                "schema": POLICY_REVISION_SCHEMA,
                "profiles": [NEXT_ROLLOUT_UPDATE_PROFILE],
            }
        optimizer_contracts = None
        if contract := self._gepa_v2_contract():
            optimizer_contracts = {"gepa": contract}
        return compose_metadata_payload(
            base=payload,
            protocol=LIVE_EVAL_PROTOCOL,
            live_frames=self.spec.live_frames,
            readiness=RuntimeReadiness(
                policy_ready=any(ref.get("config") for ref in policy_refs),
                program_ready=False,
            ),
            optimizer_contracts=optimizer_contracts,
            scale_leases=self.spec.scale_leases,
        )

    def _gepa_v2_contract(self) -> dict[str, Any] | None:
        contract = self.spec.optimizer_contracts
        return dict(contract) if isinstance(contract, dict) else None

    def bind(self, recipe: dict[str, Any] | None) -> dict[str, Any] | None:
        return bind_recipe(self.spec.affordances, recipe)

    def _refuse_transport(self, transport: str) -> dict[str, Any] | None:
        if transport == "auto":
            return {
                "error": "transport_refused",
                "status_code": 422,
                "detail": "telemetry.transport=auto is refused on authoritative / visual-attached runs",
            }
        if transport == "sse" and self.spec.affordances.level("sse") == "unsupported":
            return {
                "error": "transport_refused",
                "status_code": 422,
                "detail": "sse not advertised",
            }
        if transport == "websocket" and self.spec.affordances.level("websocket") == "unsupported":
            return {
                "error": "transport_refused",
                "status_code": 422,
                "detail": "websocket not advertised",
            }
        return None

    def prepare(
        self,
        rollout_id: str,
        transport: str,
        retention: str,
        request: CreateRolloutRequest | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            return self._prepare_locked(rollout_id, transport, retention, request=request)

    def _prepare_locked(
        self,
        rollout_id: str,
        transport: str,
        retention: str,
        *,
        request: CreateRolloutRequest | None = None,
    ) -> dict[str, Any]:
        stream_id = f"stream:{rollout_id}"
        # rollout_id is caller-controlled; never use it as a path component.
        journal_name = hashlib.sha256(rollout_id.encode("utf-8")).hexdigest()
        journal_path = self.storage_root / "event_logs" / f"{journal_name}.jsonl"
        try:
            log = RolloutEventLog.recover(
                rollout_id=rollout_id,
                stream_id=stream_id,
                journal_path=journal_path,
            )
        except ValueError as exc:
            raise RuntimeError(f"event_log_unrecoverable:{exc}") from exc
        if log.closed:
            raise RuntimeError(f"event_log_sealed:{rollout_id}")
        log.append_control(CONTROL_SUBSCRIBED, log.subscribed_payload())
        self.logs[rollout_id] = log
        self._release_stale_logs()
        self.stream_bindings[rollout_id] = (transport, retention or self.spec.retention)
        if rollout_id not in self.pins:
            task_instance_id = request.task_instance_id if request is not None else None
            seed = request.resolved_seed() if request is not None else _seed_from_task_instance_id(task_instance_id)
            policy_ref = request.policy_ref if request is not None else None
            prepared_trace_id = (
                request.trace_correlation_id if request is not None else None
            )
            if prepared_trace_id is not None:
                self._prepared_trace_ids[rollout_id] = prepared_trace_id
            self.pins[rollout_id] = RolloutPin(
                rollout_id=rollout_id,
                world_ref=str(
                    (request.world_ref if request is not None else None) or self.spec.world_ref
                ),
                environment_ref=self.spec.environment_ref,
                environment_version=self.spec.environment_version,
                policy_ref={
                    "harness": policy_ref.harness if policy_ref is not None else None,
                    "config": policy_ref.config if policy_ref is not None else None,
                    "code": policy_ref.code if policy_ref is not None else None,
                },
                evaluation_plan_ref=str(
                    (request.evaluation_plan_ref if request is not None else None)
                    or self.spec.evaluation_plan_ref
                ),
                task_instance_id=task_instance_id or f"seed:{seed}",
                stream_id=stream_id,
                engine_generation=self.engine_generation,
                # Prepare is an identity reservation as well as a stream
                # reservation. Preserve the caller's immutable revision when
                # supplied; falling back to the mutable current pointer is
                # retained only for legacy callers that prepare without a
                # policy pin.
                policy_revision_id=(
                    request.policy_revision_id
                    if request is not None and request.policy_revision_id
                    else self.current_policy_revision_id
                ),
                replicate_index=request.replicate_index if request is not None else None,
                attempt_index=request.attempt_index if request is not None else None,
                retry_of=request.retry_of if request is not None else None,
                policy_version=request.policy_version if request is not None else None,
                trace_correlation_id=prepared_trace_id,
                seed=seed,
                annotation_protocol_revision_id=(
                    request.annotation_protocol_revision_id if request is not None else None
                ),
            )
        if request is not None and request.annotation_protocol_revision_id:
            # Subscribe-before-start holds for the annotation channel too: the
            # declared stream exists, durably, from the moment it is declared.
            self.live_annotation.open_stream(rollout_id, stream_id)
        return self.stream_descriptor_for(rollout_id)

    def occupy_or_busy(self) -> dict[str, Any] | None:
        if self.active_leases >= self.spec.scale_leases:
            return {
                "status": "busy",
                "affordance": "scale_leases",
                "scale_leases": self.spec.scale_leases,
                "active_leases": self.active_leases,
            }
        return None

    def start_rollout(self, request: CreateRolloutRequest) -> dict[str, Any]:
        with self._state_lock:
            result = self._start_rollout_locked(request, defer_sync=True)
            rollout_id = str(result.get("rollout_id") or request.rollout_id or "")
            pin = self.pins.get(rollout_id)
            log = self.logs.get(rollout_id)
            should_run = (
                request.submission_mode != "async"
                and pin is not None
                and log is not None
                and pin.status == "running"
                and not bool(result.get("replayed"))
            )
        if not should_run or pin is None or log is None:
            return result
        try:
            # Policy and evaluator calls can take minutes. They are isolated by
            # rollout identity and must not hold the platform-wide admission
            # lock, otherwise one synchronous rollout makes advertised leases
            # fictitious and blocks prepare/start for every other rollout.
            # Keep the same fail-closed terminalization contract as the
            # locked synchronous path. Moving execution outside the admission
            # lock must not turn runtime exceptions into permanently running
            # pins that block later policy registration or replay.
            self._simulate_or_fail(pin, log)
        finally:
            with self._state_lock:
                self.active_leases = max(0, self.active_leases - 1)
                result = self._rollout_response(
                    pin, self.stream_descriptor_for(rollout_id)
                )
        return result

    def _start_rollout_locked(
        self, request: CreateRolloutRequest, *, defer_sync: bool = False
    ) -> dict[str, Any]:
        slot = request.slot
        if slot in {"live", "jobs"}:
            return {
                "error": "slot_refused",
                "status_code": 400,
                "detail": f"slot {slot!r} is not bindable; use declared stream.id",
            }
        refusal = self.bind(request.recipe)
        if refusal:
            return {"error": "bind_refused", "status_code": 403, **refusal}

        telemetry = request.telemetry
        transport = telemetry.transport
        if telemetry.enabled:
            bad = self._refuse_transport(transport)
            if bad:
                return bad

        effective_harness = (request.policy_ref.harness or "").strip()
        effective_config = request.policy_ref.config
        if self.enable_policy_revision and request.policy_revision_id is not None:
            revision_error = self._check_prepared_policy_revision_locked(
                request.policy_revision_id
            )
            if revision_error is not None:
                return revision_error
            bound_revision = self.policy_revisions[request.policy_revision_id]
            if not effective_harness and not (effective_config or "").strip():
                effective_harness = bound_revision.harness
                effective_config = bound_revision.config_id

        rollout_id = str(request.rollout_id or f"roll_{uuid.uuid4().hex[:12]}")
        existing_pin = self.pins.get(rollout_id)
        if existing_pin is not None and existing_pin.started:
            requested_harness = effective_harness
            requested_config = effective_config
            requested_seed = request.resolved_seed()
            requested_task = request.task_instance_id or f"seed:{requested_seed}"
            requested_retention = (
                telemetry.retention
                if telemetry.retention is not None
                else self.spec.retention
            )
            bound_transport, bound_retention = self.stream_bindings.get(
                rollout_id,
                (transport, requested_retention),
            )
            requested_trace_id = (
                request.trace_correlation_id
                or self._prepared_trace_ids.get(rollout_id)
                or rollout_id
            )
            same_identity = (
                existing_pin.policy_ref.get("harness") == requested_harness
                and existing_pin.policy_ref.get("config") == requested_config
                and existing_pin.policy_ref.get("code") == request.policy_ref.code
                and existing_pin.policy_revision_id == request.policy_revision_id
                and existing_pin.replicate_index == request.replicate_index
                and existing_pin.attempt_index == request.attempt_index
                and existing_pin.retry_of == request.retry_of
                and existing_pin.policy_version == request.policy_version
                and (existing_pin.trace_correlation_id or rollout_id) == requested_trace_id
                and existing_pin.seed == requested_seed
                and existing_pin.task_instance_id == requested_task
                and existing_pin.world_ref == str(request.world_ref or self.spec.world_ref)
                and existing_pin.evaluation_plan_ref
                == str(request.evaluation_plan_ref or self.spec.evaluation_plan_ref)
                and existing_pin.omit_reward == request.omit_reward
                and bound_transport == transport
                and bound_retention == requested_retention
                and existing_pin.resume_from_checkpoint_id
                == request.resume_from_checkpoint_id
                and existing_pin.annotation_protocol_revision_id
                == request.annotation_protocol_revision_id
            )
            if not same_identity:
                return {
                    "error": "rollout_identity_conflict",
                    "status_code": 409,
                    "rollout_id": rollout_id,
                }
            replay = self._rollout_response(
                existing_pin, self.stream_descriptor_for(rollout_id)
            )
            replay["replayed"] = True
            return replay

        prepared_trace_id = (
            existing_pin.trace_correlation_id
            if existing_pin is not None and existing_pin.trace_correlation_id is not None
            else self._prepared_trace_ids.get(rollout_id)
        )
        if (
            prepared_trace_id is not None
            and request.trace_correlation_id is not None
            and request.trace_correlation_id != prepared_trace_id
        ):
            return {
                "error": "rollout_identity_conflict",
                "status_code": 409,
                "rollout_id": rollout_id,
            }
        resolved_trace_correlation_id = (
            request.trace_correlation_id or prepared_trace_id or rollout_id
        )

        busy = self.occupy_or_busy()
        if busy:
            return {"error": "occupancy", "status_code": 429, **busy}
        retention = telemetry.retention if telemetry.retention is not None else self.spec.retention
        if rollout_id not in self.logs:
            descriptor = self.prepare(rollout_id, transport, retention)
        else:
            bound_transport, bound_retention = self.stream_bindings.get(
                rollout_id,
                (transport, retention),
            )
            if telemetry.enabled and (
                transport != bound_transport or retention != bound_retention
            ):
                return {
                    "error": "stream_binding_mismatch",
                    "status_code": 409,
                    "detail": "start must use the transport and retention declared by prepare",
                    "prepared": {
                        "transport": bound_transport,
                        "retention": bound_retention,
                    },
                    "requested": {"transport": transport, "retention": retention},
                }
            descriptor = self.stream_descriptor_for(rollout_id)

        policy_ref = request.policy_ref
        harness = effective_harness
        config_id = effective_config
        if not harness:
            return {
                "error": "policy_ref_required",
                "status_code": 422,
                "detail": "POST /rollouts requires policy_ref.harness; the platform does not pick a recipe",
            }
        # An advertised empty seed names the already installed code policy; it
        # does not request configuration binding. Accept that exact immutable
        # declaration, while continuing to refuse arbitrary isolated configs.
        declared_isolated_seed = any(
            seed.config_id == config_id
            and seed.harness == ISOLATED_POLICY_HARNESS
            and not seed.config
            and (registered := self.policy_configs.get(seed.config_id)) is not None
            and registered.harness == seed.harness
            and not registered.config
            for seed in self.spec.policy_seeds
        )
        if harness == ISOLATED_POLICY_HARNESS and config_id and not declared_isolated_seed:
            return {
                "error": "bind_refused",
                "status_code": 403,
                "affordance": "bind_policy_config",
                "advertised": "unsupported",
            }
        if harness != ISOLATED_POLICY_HARNESS and not (config_id or "").strip():
            return {
                "error": "policy_ref_config_required",
                "status_code": 422,
                "detail": "POST /rollouts requires policy_ref.config; the platform does not default luna_med",
            }
        if config_id and config_id not in self.policy_configs and harness != ISOLATED_POLICY_HARNESS:
            return {"error": "unknown_policy_config", "status_code": 404, "config_id": config_id}
        registered_config = self.policy_configs.get(str(config_id or ""))
        if registered_config is not None and registered_config.harness != harness:
            return {
                "error": "policy_configuration_mismatch",
                "status_code": 409,
                "requested_policy_ref": {"harness": harness, "config": config_id},
                "registered_policy_config": {
                    "harness": registered_config.harness,
                    "config": registered_config.config_id,
                },
            }
        if harness == NANOHORIZON_HARNESS and not self.policy_revisions:
            return {
                "error": "policy_not_installed",
                "status_code": 409,
                "detail": "harness nanohorizon requires PUT /policy before POST /rollouts",
            }
        requested_revision = request.policy_revision_id
        if requested_revision:
            revision = self.policy_revisions.get(requested_revision)
            if revision is None or (harness == NANOHORIZON_HARNESS and not revision.code):
                return {
                    "error": "policy_revision_unknown",
                    "status_code": 404,
                    "policy_revision_id": requested_revision,
                    "detail": "the requested immutable policy revision is not installed",
                }
            if revision.harness != harness:
                return {
                    "error": "policy_harness_mismatch",
                    "status_code": 409,
                    "policy_revision_id": requested_revision,
                    "requested_harness": harness,
                    "installed_harness": revision.harness,
                }
        if harness == NANOHORIZON_HARNESS:
            if not requested_revision:
                return {
                    "error": "policy_revision_required",
                    "status_code": 422,
                    "detail": "POST /rollouts requires policy_revision_id for harness nanohorizon",
                }
            # PUT advances GET /policy's default pointer; older immutable
            # revisions remain explicitly selectable by concurrent rollouts.
            # Only the harness is an identity claim about the revision. The
            # revision deliberately does not own a config id -- PUT stores
            # config_id=None -- because a policy is installed once while sampler
            # configs are bound per episode: nanohorizon's binder uses
            # nh-<session_id> so the sampler base_url can carry the session. The
            # hot_swap flow happens to pass the same string for both, which is
            # what made comparing revision.name to config_id look correct; it is
            # a category error, and it 409s every rollout for any caller that
            # binds config per episode. config_id is already validated above
            # against self.policy_configs (404 unknown_policy_config).

        if request.annotation_protocol_revision_id:
            if self.live_annotation.revision_for(request.annotation_protocol_revision_id) is None:
                return {
                    "error": "annotation_protocol_unknown",
                    "status_code": 404,
                    "annotation_protocol_revision_id": request.annotation_protocol_revision_id,
                    "detail": "the requested live annotation protocol revision is not installed",
                }

        if self.spec.admission is not None:
            refusal = self.spec.admission(self, request)
            if isinstance(refusal, dict) and refusal:
                return refusal

        if request.resume_from_checkpoint_id:
            if self.spec.affordances.level("restore") != "native" or self.spec.affordances.level(
                "fork"
            ) != "native":
                return {
                    "error": "checkpoint_resume_unsupported",
                    "status_code": 409,
                    "checkpoint_id": request.resume_from_checkpoint_id,
                }
            checkpoint = self.checkpoints.get(request.resume_from_checkpoint_id)
            if checkpoint is None:
                return {
                    "error": "unknown_checkpoint",
                    "status_code": 404,
                    "checkpoint_id": request.resume_from_checkpoint_id,
                }
            if checkpoint.get("environment_ref") != self.spec.environment_ref:
                return {
                    "error": "checkpoint_environment_mismatch",
                    "status_code": 409,
                    "checkpoint_id": request.resume_from_checkpoint_id,
                }

        seed_i = request.resolved_seed()
        task_instance_id = request.task_instance_id or f"seed:{seed_i}"
        async_mode = request.submission_mode == "async"
        pin = RolloutPin(
            rollout_id=rollout_id,
            world_ref=str(request.world_ref or self.spec.world_ref),
            environment_ref=self.spec.environment_ref,
            environment_version=self.spec.environment_version,
            policy_ref={"harness": harness, "config": config_id, "code": policy_ref.code},
            evaluation_plan_ref=str(request.evaluation_plan_ref or self.spec.evaluation_plan_ref),
            task_instance_id=task_instance_id,
            stream_id=descriptor["id"],
            engine_generation=self.engine_generation,
            policy_revision_id=request.policy_revision_id,
            replicate_index=request.replicate_index,
            attempt_index=request.attempt_index,
            retry_of=request.retry_of,
            policy_version=request.policy_version,
            trace_correlation_id=resolved_trace_correlation_id,
            seed=seed_i,
            max_steps=request.max_steps,
            max_calls=request.max_calls,
            usage=None,
            omit_reward=request.omit_reward,
            outcome=request.outcome,
            reward_kind=self.spec.reward_kind,
            checkpoint_schedule=request.checkpoint_schedule,
            resume_from_checkpoint_id=request.resume_from_checkpoint_id,
            annotation_protocol_revision_id=request.annotation_protocol_revision_id,
        )
        self.pins[rollout_id] = pin
        self.active_leases += 1
        log = self.logs[rollout_id]
        if pin.annotation_protocol_revision_id:
            self.live_annotation.open_stream(rollout_id, log.stream_id)
        if not any(item.kind == "trace.opened" for item in log.after(0)):
            # Immutable, secret-free lane identity belongs in the durable trace.
            # In particular, Workshop must be able to distinguish two harnesses
            # without guessing from rollout ids or from MCP-shaped events.
            log.append(
                "trace.opened",
                {
                    "rollout_id": rollout_id,
                    "stream.id": log.stream_id,
                    "world_ref": pin.world_ref,
                    "environment_ref": pin.environment_ref,
                    "task_instance_id": pin.task_instance_id,
                    "policy_ref": {
                        "harness": harness,
                        "config": config_id,
                    },
                    "policy_revision_id": pin.policy_revision_id,
                },
            )
        pin.started = True
        pin.status = "running"
        if async_mode or defer_sync:
            return self._rollout_response(pin, descriptor)
        try:
            self._simulate_or_fail(pin, log)
        finally:
            self.active_leases = max(0, self.active_leases - 1)
        return self._rollout_response(pin, descriptor)

    def complete_rollout(self, rollout_id: str) -> dict[str, Any]:
        with self._state_lock:
            pin = self.pins.get(rollout_id)
            log = self.logs.get(rollout_id)
            if pin is None or log is None:
                return {"error": "unknown_rollout", "status_code": 404}
            if pin.terminal:
                return self._rollout_response(pin, self.stream_descriptor_for(rollout_id))
        try:
            # Async submissions are admitted and pinned by POST /rollouts, then
            # executed here. Model waits must not hold the platform-wide state
            # lock or distinct leases silently serialize behind one another.
            self._simulate_or_fail(pin, log)
        finally:
            with self._state_lock:
                self.active_leases = max(0, self.active_leases - 1)
                result = self._rollout_response(
                    pin, self.stream_descriptor_for(rollout_id)
                )
        return result

    def _complete_rollout_locked(self, rollout_id: str) -> dict[str, Any]:
        pin = self.pins.get(rollout_id)
        log = self.logs.get(rollout_id)
        if pin is None or log is None:
            return {"error": "unknown_rollout", "status_code": 404}
        if pin.terminal:
            return self._rollout_response(pin, self.stream_descriptor_for(rollout_id))
        try:
            self._simulate_or_fail(pin, log)
        finally:
            self.active_leases = max(0, self.active_leases - 1)
        return self._rollout_response(pin, self.stream_descriptor_for(rollout_id))

    def rollout_status(self, rollout_id: str) -> dict[str, Any]:
        pin = self.pins.get(rollout_id)
        if pin is None:
            if rollout_id in self.logs:
                return {
                    "rollout_id": rollout_id,
                    "trace_correlation_id": self._prepared_trace_ids.get(rollout_id) or rollout_id,
                    "status": "prepared",
                    "success_status": _success_status_for_rollout_status("prepared"),
                    "reward_info": {"outcome_reward": None},
                    "started": False,
                    "terminated": False,
                    "stream": self.stream_descriptor_for(rollout_id),
                }
            return {"error": "unknown_rollout", "status_code": 404}
        return {
            **self._rollout_response(pin, self.stream_descriptor_for(rollout_id)),
            "started": pin.started,
        }

    def stream_descriptor_for(self, rollout_id: str) -> dict[str, Any]:
        log = self.logs[rollout_id]
        transport, retention = self.stream_bindings.get(
            rollout_id,
            ("poll", self.spec.retention),
        )
        descriptor = stream_descriptor(
            rollout_id=rollout_id,
            stream_id=log.stream_id,
            bound_transport=transport,
            retention=retention,
        )
        pin = self.pins.get(rollout_id)
        # The annotation stream is a declared sibling channel, never a guessed
        # route. Absent means no protocol is bound to this rollout.
        descriptor["annotation"] = (
            annotation_channel(rollout_id, bound_transport=transport)
            if pin is not None and pin.annotation_protocol_revision_id
            else None
        )
        return descriptor

    def transport_is_bound(self, rollout_id: str, transport: str) -> bool:
        binding = self.stream_bindings.get(rollout_id)
        if binding is None:
            return False
        bound, _ = binding
        if transport == "poll":
            return True
        if transport == "sse":
            return bound in {"sse", "websocket"}
        if transport == "websocket":
            return bound == "websocket"
        return False

    def _rollout_response(self, pin: RolloutPin, descriptor: dict[str, Any]) -> dict[str, Any]:
        reward = self.reward_executions.get(pin.rollout_id)
        terminal = terminal_journal_facts(self.logs.get(pin.rollout_id))
        failed_terminal = pin.terminal and pin.status in {
            "failed",
            "truncated",
            "cancelled",
            "terminated",
            "stopped",
        }
        reason = terminal.get("reason") or pin.terminal_reason
        detail = terminal.get("detail") or terminal.get("error")
        if failed_terminal:
            reason = reason or "producer_failure"
            detail = detail or f"producer terminated rollout with status {pin.status}"
        reward_value = reward.get("reward") if reward is not None else None
        trace_ref = self._sealed_trace_reference(pin.rollout_id)
        payload: dict[str, Any] = {
            "rollout_id": pin.rollout_id,
            "trace_correlation_id": pin.trace_correlation_id or pin.rollout_id,
            "status": pin.status,
            "success_status": _success_status_for_rollout_status(pin.status),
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
            "research_context": {"schemaVersion": "synth.eval-research-context.v1",
                                 "environmentVersion": pin.environment_version},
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

    def _sealed_trace_reference(self, rollout_id: str) -> dict[str, Any] | None:
        """Announce the sealed trace on the authoritative terminal record.

        A seal that only exists at ``/rollouts/{id}/trace`` is a seal the
        consumer has to already know about. Workshop read terminal rollout
        records, saw no trace at all, and its own index stayed empty while this
        process held a complete sealed trace on disk — split authority with no
        edge between the halves. The terminal record now carries the identity
        and where to fetch it; the seal itself stays behind its own route.
        """
        seal = self.seals.get(rollout_id)
        if seal is None:
            return None
        reference = {
            "schema_version": seal.get("schema_version"),
            "trace_id": seal.get("trace_id"),
            "content_digest": seal.get("content_digest"),
            "event_count": len(seal.get("events") or []),
            "high_water": seal.get("high_water"),
            "closed": seal.get("closed"),
            "url": f"/rollouts/{rollout_id}/trace",
        }
        bundle = self.trace_bundles.get(rollout_id)
        if bundle is not None:
            reference.update(
                {
                    "bundle_url": f"/rollouts/{rollout_id}/trace/bundle",
                    "kind": "trace_v5_bundle",
                    "inspectable": True,
                    "bundle_digest": bundle.bundle_digest,
                    "bundle_archive_digest": bundle.archive_digest,
                    "bundle_trace_id": bundle.trace_id,
                    "bundle_trace_digest": bundle.trace_digest,
                    "bundle_byte_size": bundle.byte_size,
                }
            )
        if rollout_id in self.trace_bundle_errors:
            reference["bundle_error"] = self.trace_bundle_errors[rollout_id]
        return reference

    @staticmethod
    def _mirror_trace_event_type(event: Any) -> Any:
        if isinstance(event, dict) and event.get("event_type") is None and "kind" in event:
            return {**event, "event_type": event["kind"]}
        return event

    def trace_payload(self, rollout_id: str) -> dict[str, Any] | None:
        """Return the rollout trace seal, or an unsealed live trace while running when opt-in compat is active."""
        with self._state_lock:
            seal = self.seals.get(rollout_id)
            pin = self.pins.get(rollout_id)
            if seal is None:
                if (
                    not self.enable_policy_revision
                    or pin is None
                    or not pin.started
                    or pin.terminal
                ):
                    return None
                log = self.logs.get(rollout_id)
                if log is None:
                    return None
                return {
                    "schema_version": "synth.trace.v5",
                    "trace_id": rollout_id,
                    "rollout_id": rollout_id,
                    "stream.id": log.stream_id,
                    "high_water": log.high_water,
                    "closed": False,
                    "events": [
                        self._mirror_trace_event_type(item.to_dict())
                        for item in log.after(0)
                        if not item.control
                    ],
                }
            raw_events = seal.get("events")
            normalized_events: list[Any] | None = None
            events_changed = False
            if isinstance(raw_events, list):
                normalized_events = [self._mirror_trace_event_type(row) for row in raw_events]
                events_changed = any(
                    new is not old for new, old in zip(normalized_events, raw_events)
                )
            expected_closed = bool(pin.terminal) if pin is not None else seal.get("closed")
            closed_changed = pin is not None and seal.get("closed") is not expected_closed
            if not events_changed and not closed_changed:
                return seal
            payload = dict(seal)
            if closed_changed:
                payload["closed"] = expected_closed
            if events_changed and normalized_events is not None:
                payload["events"] = normalized_events
            return payload

    def trace_bundle_archive(self, rollout_id: str) -> Path | None:
        """Return only a verified self-contained Harbor archive for HTTP serving."""
        bundle = self.trace_bundles.get(rollout_id)
        if bundle is None or not bundle.archive_path.is_file():
            return None
        return bundle.archive_path

    def _trace_bundle_path(self, rollout_id: str) -> Path:
        return self.storage_root / "trace_bundles" / f"{self._durable_key(rollout_id)}.zip"

    def _ensure_harbor_trace_bundle(
        self,
        *,
        pin: RolloutPin,
        log: RolloutEventLog,
        seal: dict[str, Any],
    ) -> None:
        """Derive an inspectable archive without making raw evidence disposable.

        The durable compatibility-layer journal exists for every runtime
        family.  In particular, NanoHorizon targets use the external runtime,
        so restricting promotion to Harbor silently left their sealed traces
        without a downloadable Trace V5 bundle.
        """
        archive_path = self._trace_bundle_path(pin.rollout_id)
        try:
            if archive_path.is_file():
                try:
                    self.trace_bundles[pin.rollout_id] = inspect_harbor_trace_bundle(archive_path)
                    self.trace_bundle_errors.pop(pin.rollout_id, None)
                    return
                except Exception:
                    # The journal and lite seal are the durable authorities.
                    # A derived archive may be regenerated without discarding
                    # either of them, including after a partial host write.
                    pass
            runtime_provenance = runtime_provenance_from_environment()
            terminal = reward_nodes(pin, script_node=str(self.spec.script_node))
            self.trace_bundles[pin.rollout_id] = materialize_harbor_trace_bundle(
                output_path=archive_path,
                spec=self.spec,
                log=log,
                seal=seal,
                pin={
                    "world_ref": pin.world_ref,
                    "environment_ref": pin.environment_ref,
                    "policy_ref": pin.policy_ref,
                    "evaluation_plan_ref": pin.evaluation_plan_ref,
                    "task_instance_id": pin.task_instance_id,
                    "environment_version": pin.environment_version,
                    "terminal_reward": {
                        "value": terminal.reward,
                        "status": terminal.status,
                    } if self.spec.reward_definition is not None else None,
                },
                status=pin.status,
                producer_commit=runtime_provenance.producer_source_revision,
                container_image_digest=runtime_provenance.image_digest,
            )
            self.trace_bundle_errors.pop(pin.rollout_id, None)
        except Exception as exc:  # Raw journal + lite seal remain the fallback evidence.
            self.trace_bundles.pop(pin.rollout_id, None)
            self.trace_bundle_errors[pin.rollout_id] = str(exc)

    def _simulate_or_fail(self, pin: RolloutPin, log: RolloutEventLog) -> None:
        """Run the rollout, terminalizing the pin even when it raises.

        `register_policy_config` refuses while any pin is started and not
        terminal. A rollout that raised before its runtime could record an
        outcome — a malformed policy config, say — left its pin pinned forever,
        so every later bind returned 409 and the container had to be restarted
        to accept work again. The error still propagates; it just no longer
        takes the container down with it.
        """
        try:
            self._simulate(pin, log)
        except BaseException:
            pin.status = "failed"
            pin.terminal = True
            raise

    def _simulate(self, pin: RolloutPin, log: RolloutEventLog) -> None:
        pin.env_generation += 1
        # The observer attaches before the first semantic event and tails the
        # same durable log a remote consumer would. It has no handle on the
        # runtime, the world, or the policy; detach only tells it the source
        # will not grow further when the runtime returned without sealing.
        if pin.annotation_protocol_revision_id:
            self.live_annotation.attach(
                rollout_id=pin.rollout_id,
                source=log,
                revision_id=pin.annotation_protocol_revision_id,
            )
        try:
            runtime_for(self.spec).simulate(self, pin, log)
        finally:
            if pin.annotation_protocol_revision_id:
                self.live_annotation.detach(pin.rollout_id)
        # Persist terminal scoring as part of the producer transaction instead
        # of requiring a separate caller-authored POST after the run closes.
        # Gold/external environments already hold their authoritative signals,
        # just as Harbor holds its verifier result; reward.get must therefore
        # be complete for every successfully terminal runtime.
        if pin.terminal and (
            pin.status == "completed"
            or self.spec.runtime_family == TargetRuntimeKind.HARBOR
            or self.spec.reward_kind == RewardKind.ENV_SUM
        ):
            self.compute_reward(
                rollout_id=pin.rollout_id,
                evidence=None,
                mode="terminal",
                rescore=False,
                plan_ref=pin.evaluation_plan_ref,
            )
        self.seals[pin.rollout_id] = seal_rollout_log(
            log,
            pin={
                "world_ref": pin.world_ref,
                "environment_ref": pin.environment_ref,
                "policy_ref": pin.policy_ref,
                "evaluation_plan_ref": pin.evaluation_plan_ref,
                "task_instance_id": pin.task_instance_id,
            },
        )
        seal_path = self.storage_root / "seals" / f"{pin.rollout_id}.trace-v5.json"
        seal_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = seal_path.with_name(
            f".{seal_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        encoded = json.dumps(
            self.seals[pin.rollout_id],
            sort_keys=True,
            separators=(",", ":"),
        )
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, seal_path)
        directory_fd = os.open(seal_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        self._ensure_harbor_trace_bundle(
            pin=pin,
            log=log,
            seal=self.seals[pin.rollout_id],
        )
        self._persist_completed_rollout(pin)

    def _ensure_policy_process(self) -> IsolatedPolicyProcess:
        if self.policy_process is not None and self.policy_process._proc.poll() is None:
            return self.policy_process
        code = self.policy_code or DEFAULT_HEURISTIC.encode("utf-8")
        self.policy_process = IsolatedPolicyProcess(code)
        return self.policy_process

    def _close_policy_process(self) -> None:
        process = self.policy_process
        self.policy_process = None
        if process is not None:
            process.close()

    def check_prepared_policy_revision(self, revision_id: Any) -> dict[str, Any] | None:
        with self._state_lock:
            return self._check_prepared_policy_revision_locked(revision_id)

    def _check_prepared_policy_revision_locked(
        self, revision_id: Any
    ) -> dict[str, Any] | None:
        if not isinstance(revision_id, str) or _POLICY_REVISION_ID.fullmatch(revision_id) is None:
            return {
                "error": "policy_revision_id_invalid",
                "status_code": 422,
                "detail": "policy_revision_id must be 1-128 ASCII alphanumeric, '-' or '_' characters",
            }
        if revision_id not in self.policy_revisions:
            return {
                "error": "policy_revision_unknown",
                "status_code": 404,
                "policy_revision_id": revision_id,
                "detail": "the requested immutable policy revision is not installed",
            }
        if revision_id not in self._prepared_policy_revisions:
            return {
                "error": "policy_revision_not_prepared",
                "status_code": 409,
                "policy_revision_id": revision_id,
                "detail": "policy revision must be prepared before rollout admission",
            }
        return None

    def _published_policy_revision_payload_locked(
        self, revision: PolicyRevision, *, idempotent: bool
    ) -> dict[str, Any]:
        state = (
            "ready" if revision.revision_id in self._prepared_policy_revisions else "published"
        )
        return {
            "schema_version": POLICY_REVISION_SCHEMA,
            "policy_revision_id": revision.revision_id,
            "digest": f"sha256:{revision.digest}",
            "namespace": revision.namespace,
            "name": revision.name,
            "harness": revision.harness,
            "config_id": revision.config_id,
            "configuration_digest": revision.configuration_digest,
            "model_digest": revision.model_digest,
            "source_revision": revision.source_revision,
            "installed_at": revision.installed_at,
            "state": state,
            "idempotent": idempotent,
        }

    def publish_policy_revision(self, body: dict[str, Any]) -> dict[str, Any]:
        """Validate and store an immutable ``synth.policy-revision.v1`` manifest."""
        if not self.enable_policy_revision:
            return {"error": "policy_revision_unsupported", "status_code": 404}
        if body.get("schema_version") != POLICY_REVISION_SCHEMA:
            return {
                "error": "policy_revision_schema_unsupported",
                "status_code": 422,
                "detail": f"schema_version must equal {POLICY_REVISION_SCHEMA!r}",
            }
        required_fields: dict[str, str] = {}
        for field_name in ("namespace", "name", "harness"):
            raw_value = body.get(field_name)
            if not isinstance(raw_value, str) or not raw_value.strip():
                return {
                    "error": "policy_revision_field_invalid",
                    "status_code": 422,
                    "detail": f"{field_name} must be a non-empty string",
                }
            required_fields[field_name] = raw_value.strip()
        allowed_harnesses = {
            ref["harness"].strip()
            for ref in self._advertised_policy_refs()
            if isinstance(ref.get("harness"), str) and ref["harness"].strip()
        }
        if allowed_harnesses and required_fields["harness"] not in allowed_harnesses:
            return {
                "error": "policy_harness_unsupported",
                "status_code": 422,
                "harness": required_fields["harness"],
                "allowed_harnesses": sorted(allowed_harnesses),
                "detail": (
                    f"harness {required_fields['harness']!r} is not advertised by this target "
                    f"(expected one of {sorted(allowed_harnesses)!r})"
                ),
            }
        components = body.get("components")
        if not isinstance(components, dict):
            return {
                "error": "policy_revision_components_required",
                "status_code": 422,
                "detail": "components must be a JSON object",
            }
        harness_files = components.get("harness_files")
        if harness_files is not None and (not isinstance(harness_files, dict) or bool(harness_files)):
            return {
                "error": "harness_files_unsupported",
                "status_code": 422,
                "detail": "harness_files overlays are not advertised by this compat target",
            }
        raw_config = components.get("config")
        if raw_config is not None and not isinstance(raw_config, dict):
            return {
                "error": "policy_revision_field_invalid",
                "status_code": 422,
                "detail": "components.config must be a JSON object",
            }
        raw_model = components.get("model")
        if raw_model is not None and not isinstance(raw_model, dict):
            return {
                "error": "policy_revision_field_invalid",
                "status_code": 422,
                "detail": "components.model must be a JSON object",
            }
        configuration = raw_config or {}
        model = raw_model if raw_model is not None else (
            configuration["policy"] if isinstance(configuration.get("policy"), dict) else {}
        )
        if _contains_secret_key(configuration) or _contains_secret_key(model):
            return {
                "error": "policy_credential_forbidden",
                "status_code": 422,
                "detail": "POST /policy-revisions accepts identity and configuration, never credentials",
            }
        source_revision = body.get("source_revision")
        if source_revision is not None and not isinstance(source_revision, str):
            return {
                "error": "policy_revision_field_invalid",
                "status_code": 422,
                "detail": "source_revision must be a string",
            }
        supplied_id = body.get("policy_revision_id")
        if supplied_id is not None and (
            not isinstance(supplied_id, str) or _POLICY_REVISION_ID.fullmatch(supplied_id) is None
        ):
            return {
                "error": "policy_revision_id_invalid",
                "status_code": 422,
                "detail": "policy_revision_id must be 1-128 ASCII alphanumeric, '-' or '_' characters",
            }
        manifest_body = {key: value for key, value in body.items() if key != "policy_revision_id"}
        try:
            canonical = json.dumps(
                manifest_body, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            configuration_digest = "sha256:" + hashlib.sha256(
                json.dumps(configuration, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
            model_digest = "sha256:" + hashlib.sha256(
                json.dumps(model, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
        except (TypeError, ValueError, RecursionError):
            return {
                "error": "policy_revision_payload_invalid_json",
                "status_code": 422,
                "detail": "policy revision manifest must contain finite JSON values",
            }
        digest = hashlib.sha256(canonical).hexdigest()
        revision_id = supplied_id if supplied_id is not None else f"polrev_{digest[:16]}"
        harness = required_fields["harness"]
        config_id = None if harness == ISOLATED_POLICY_HARNESS else f"polrev_cfg_{digest[:16]}"
        with self._policy_mutation_lock, self._state_lock:
            existing = self.policy_revisions.get(revision_id)
            if existing is not None:
                if existing.digest != digest or existing.schema_version != POLICY_REVISION_SCHEMA:
                    return {
                        "error": "policy_revision_conflict",
                        "status_code": 409,
                        "policy_revision_id": revision_id,
                    }
                return self._published_policy_revision_payload_locked(existing, idempotent=True)
            if len(self.policy_revisions) >= self.MAX_POLICY_REVISIONS:
                return {
                    "error": "policy_revision_limit_exceeded",
                    "status_code": 429,
                    "limit": self.MAX_POLICY_REVISIONS,
                }
            revision = PolicyRevision(
                revision_id=revision_id,
                digest=digest,
                harness=harness,
                config_id=config_id,
                code=None,
                isolation_receipt={"sandbox": harness, "digest": digest},
                namespace=required_fields["namespace"],
                name=required_fields["name"],
                configuration_digest=configuration_digest,
                model_digest=model_digest,
                source_revision=source_revision,
                installed_at=datetime.now(timezone.utc).isoformat(),
                schema_version=POLICY_REVISION_SCHEMA,
                components=deepcopy(components),
            )
            self.policy_revisions[revision_id] = revision
            return self._published_policy_revision_payload_locked(revision, idempotent=False)

    def prepare_policy_revision(
        self, policy_revision_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Prepare a registered revision for the ``next_rollout_update.v1`` profile."""
        if not self.enable_policy_revision:
            return {"error": "policy_revision_unsupported", "status_code": 404}
        operation_id = body.get("operation_id")
        if operation_id is not None and (
            not isinstance(operation_id, str) or not operation_id.strip()
        ):
            return {
                "error": "policy_revision_field_invalid",
                "status_code": 422,
                "detail": "operation_id must be a non-empty string",
            }
        timeout_s = body.get("timeout_s")
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            return {
                "error": "policy_revision_field_invalid",
                "status_code": 422,
                "detail": "timeout_s must be a positive finite number",
            }
        profile = body.get("profile")
        with self._policy_mutation_lock, self._state_lock:
            revision = self.policy_revisions.get(policy_revision_id)
            if revision is None:
                return {
                    "error": "policy_revision_unknown",
                    "status_code": 404,
                    "policy_revision_id": policy_revision_id,
                }
            if profile is not None and (
                not isinstance(profile, str) or profile != NEXT_ROLLOUT_UPDATE_PROFILE
            ):
                return {
                    "error": "policy_revision_profile_unsupported",
                    "status_code": 422,
                    "policy_revision_id": policy_revision_id,
                    "profile": profile,
                    "supported_profiles": [NEXT_ROLLOUT_UPDATE_PROFILE],
                }
            if revision.harness == NANOHORIZON_HARNESS and not revision.code:
                return {
                    "error": "policy_source_required",
                    "status_code": 422,
                    "detail": "harness nanohorizon requires non-empty source via PUT /policy",
                }
            if (
                revision.schema_version == POLICY_REVISION_SCHEMA
                and revision.config_id is not None
            ):
                bound_config = _policy_config_from_components(revision.components or {})
                existing_cfg = self.policy_configs.get(revision.config_id)
                if existing_cfg is not None and (
                    existing_cfg.harness != revision.harness or existing_cfg.config != bound_config
                ):
                    return {
                        "error": "policy_config_conflict",
                        "status_code": 409,
                        "config_id": revision.config_id,
                    }
                if existing_cfg is None:
                    self.policy_configs[revision.config_id] = PolicyConfig(
                        config_id=revision.config_id,
                        harness=revision.harness,
                        config=bound_config,
                    )
            entry = self._prepared_policy_revisions.setdefault(
                policy_revision_id,
                {
                    "profile": NEXT_ROLLOUT_UPDATE_PROFILE,
                    "prepared_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            return {
                "schema_version": POLICY_REVISION_SCHEMA,
                "operation_id": operation_id,
                "policy_revision_id": revision.revision_id,
                "profile": entry["profile"],
                "state": "ready",
                "reason": None,
                "prepared_at": entry["prepared_at"],
                "actual_binding": {
                    "policy_revision_id": revision.revision_id,
                    "harness": revision.harness,
                    "config_id": revision.config_id,
                    "resume_from_checkpoint_id": None,
                },
            }

    def put_policy(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._policy_mutation_lock:
            return self._put_policy(body)

    def _put_policy(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.spec.affordances.level("update_policy_code") == "unsupported":
            return {"error": "bind_refused", "status_code": 403, "affordance": "update_policy_code"}
        code = body.get("code")
        harness = str(body.get("harness") or self.spec.default_policy_harness)
        namespace = str(body.get("namespace") or harness).strip()
        name = str(body.get("name") or "").strip()
        configuration = body.get("configuration") or {}
        model = body.get("model") or {}
        source_revision = body.get("source_revision")
        if not namespace or not name:
            return {
                "error": "policy_identity_required",
                "status_code": 422,
                "detail": "PUT /policy requires namespace and name",
            }
        if _contains_secret_key(configuration) or _contains_secret_key(model):
            return {
                "error": "policy_credential_forbidden",
                "status_code": 422,
                "detail": "PUT /policy accepts identity and configuration, never credentials",
            }
        raw = code if isinstance(code, (bytes, bytearray)) else str(code or "").encode("utf-8")
        if harness == NANOHORIZON_HARNESS and not raw:
            return {
                "error": "policy_source_required",
                "status_code": 422,
                "detail": "PUT /policy requires non-empty source for harness nanohorizon",
            }
        canonical = json.dumps(
            {
                "code_sha256": hashlib.sha256(raw).hexdigest(),
                "harness": harness,
                "namespace": namespace,
                "name": name,
                "configuration": configuration,
                "model": model,
                "source_revision": source_revision,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        revision_id = f"polrev_{digest[:16]}"
        existing = self.policy_revisions.get(revision_id)
        if existing is not None:
            if self.current_policy_revision_id == revision_id:
                return {**self.policy_state_payload(), "idempotent": True}
            receipt = self._activate_policy_revision(existing)
            return {**self.policy_state_payload(), "idempotent": True, "isolation_receipt": receipt}
        configuration_digest = "sha256:" + hashlib.sha256(
            json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        model_digest = "sha256:" + hashlib.sha256(
            json.dumps(model, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        installed_at = datetime.now(timezone.utc).isoformat()
        revision = PolicyRevision(
            revision_id=revision_id,
            digest=digest,
            harness=harness,
            config_id=None,
            code=bytes(raw),
            isolation_receipt={"sandbox": harness, "digest": digest},
            namespace=namespace,
            name=name,
            configuration_digest=configuration_digest,
            model_digest=model_digest,
            source_revision=str(source_revision) if source_revision is not None else None,
            installed_at=installed_at,
        )
        self.policy_revisions[revision_id] = revision
        receipt = self._activate_policy_revision(revision)
        return {**self.policy_state_payload(), "idempotent": False, "isolation_receipt": receipt}

    def _policy_process_required(self, harness: str) -> bool:
        return harness == ISOLATED_POLICY_HARNESS or (
            self.spec.default_policy_harness == ISOLATED_POLICY_HARNESS
            and harness != NANOHORIZON_HARNESS
        )

    def _activate_policy_revision(self, revision: PolicyRevision) -> dict[str, Any]:
        """Select immutable source and restart only the façade's policy child."""
        self.current_policy_revision_id = revision.revision_id
        self.policy_generation += 1
        self.policy_code = revision.code
        self._close_policy_process()
        receipt = dict(revision.isolation_receipt)
        if self._policy_process_required(revision.harness):
            try:
                process = self._ensure_policy_process()
                receipt.update(process.isolation_receipt)
                revision.isolation_receipt = receipt
            except Exception as exc:
                receipt["spawn_error"] = str(exc)
        else:
            receipt["spawned"] = False
        return receipt

    def policy_state_payload(self) -> dict[str, Any]:
        """Return the installed policy identity without source or credentials."""
        with self._state_lock:
            revision = self.policy_revisions.get(str(self.current_policy_revision_id or ""))
            if revision is None:
                return {
                    "schema_version": "synth.container-policy.v1",
                    "status": PolicyInstallStatus.NOT_INSTALLED,
                    "policy_ref": None,
                    "policy_revision_id": None,
                    "source_revision": None,
                    "configuration_digest": None,
                    "model_digest": None,
                    "installed_at": None,
                    "compatible_operations": ["rollout"],
                    "credential_state": "not_exposed",
                }
            return {
                "schema_version": "synth.container-policy.v1",
                "status": PolicyInstallStatus.INSTALLED,
                "policy_ref": {"namespace": revision.namespace, "name": revision.name},
                "policy_revision_id": revision.revision_id,
                "source_revision": revision.source_revision,
                "configuration_digest": revision.configuration_digest,
                "model_digest": revision.model_digest,
                "installed_at": revision.installed_at,
                "compatible_operations": ["rollout"],
                "credential_state": "not_exposed",
            }

    def restart_policy(self) -> dict[str, Any]:
        with self._policy_mutation_lock:
            return self._restart_policy()

    def _restart_policy(self) -> dict[str, Any]:
        self._close_policy_process()
        revision = self.policy_revisions.get(str(self.current_policy_revision_id or ""))
        if revision is not None:
            self.policy_code = revision.code
        harness = revision.harness if revision else self.spec.default_policy_harness
        if self._policy_process_required(harness):
            self._ensure_policy_process()
        self.policy_generation += 1
        return {
            "restarted": True,
            "engine_generation": self.engine_generation,
            "policy_generation": self.policy_generation,
            "policy_revision_id": self.current_policy_revision_id,
            "durable_logs": list(self.logs),
            "active_leases": self.active_leases,
            "isolation_receipt": (
                self.policy_process.isolation_receipt if self.policy_process else None
            ),
        }

    def register_policy_config(self, config_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._policy_mutation_lock:
            return self._register_policy_config(config_id, body)

    def _register_policy_config(self, config_id: str, body: dict[str, Any]) -> dict[str, Any]:
        if self.spec.affordances.level("bind_policy_config") == "unsupported":
            return {"error": "bind_refused", "status_code": 403, "affordance": "bind_policy_config"}
        # Policy configs are immutable, named inputs. Registering a new config
        # does not mutate the config already pinned by an in-flight rollout, so
        # concurrent optimizer runs may safely add checkpoint configs while
        # other rollouts are active. The rollout's policy_ref remains the
        # authority for selecting its config.
        cfg = PolicyConfig(
            config_id=config_id,
            harness=str(body.get("harness") or self.spec.default_policy_harness),
            config=deepcopy(body.get("config", body)),
        )
        existing = self.policy_configs.get(config_id)
        if existing is not None:
            if existing.harness != cfg.harness or existing.config != cfg.config:
                return {
                    "error": "policy_config_conflict",
                    "status_code": 409,
                    "config_id": config_id,
                }
            return {"config_id": config_id, "harness": existing.harness,
                    "engine_generation": self.engine_generation}
        self.policy_configs[config_id] = cfg
        return {"config_id": config_id, "harness": cfg.harness, "engine_generation": self.engine_generation}

    def world_stop(self) -> dict[str, Any]:
        self.stopped_worlds.add(self.spec.world_ref)
        return {
            "stopped": True,
            "world_ref": self.spec.world_ref,
            "retention": self.spec.retention,
            "environment_restart": self.spec.true_checkpoint,
        }

    def restart_world(self) -> dict[str, Any]:
        """Restart only when the target advertises a proven environment checkpoint."""
        if self.spec.true_checkpoint == "unsupported":
            return {
                "error": "environment_restart_unsupported",
                "status_code": 409,
                "affordance": "true_checkpoint",
                "world_ref": self.spec.world_ref,
                "policy_generation": self.policy_generation,
            }
        return {
            "error": "environment_restart_not_implemented",
            "status_code": 501,
            "affordance": "true_checkpoint",
            "world_ref": self.spec.world_ref,
            "policy_generation": self.policy_generation,
        }

    def artifact(self, artifact_id: str) -> dict[str, Any] | None:
        row = self.artifacts.get(artifact_id)
        if row is None:
            return None
        copied = self.spec.world_ref in self.stopped_worlds and self.spec.retention == "run"
        return {**row, "available": True, "retention": self.spec.retention, "copied": copied}

    def drop_session(self, rollout_id: str) -> dict[str, Any]:
        pin = self.pins.get(rollout_id)
        if pin is None:
            return {"error": "unknown_rollout", "status_code": 404}
        pin.session_dropped = True
        return {"dropped": True, "rollout_id": rollout_id}

    def compute_reward(
        self,
        *,
        rollout_id: str | None,
        evidence: dict[str, Any] | None,
        mode: str,
        rescore: bool,
        plan_ref: str | None,
        after_sequence: int | None = None,
    ) -> dict[str, Any]:
        if (rollout_id is None) == (evidence is None):
            return {"error": "xor", "status_code": 422, "detail": "rollout_id XOR evidence"}
        if evidence is not None:
            value = evidence.get("reward")
            if value is None and isinstance(evidence.get("reward.txt"), (int, float)):
                value = float(evidence["reward.txt"])
            record = {
                "execution_id": f"eval_evidence_{_digest(evidence)}",
                "rollout_id": None,
                "status": "scored" if value is not None else "absent",
                "reward": value,
                "evaluation_plan_ref": plan_ref or self.spec.evaluation_plan_ref,
                "node_results": [
                    {
                        "node_id": "provided",
                        "kind": "script" if self.spec.reward_kind == "script" else "env_reward",
                        "authority": (
                            "trusted_scorer" if self.spec.reward_kind == "script" else "environment"
                        ),
                        "status": "scored" if value is not None else "skipped",
                        "value": value,
                    }
                ],
            }
            self.reward_by_execution_id[record["execution_id"]] = record
            return record
        pin = self.pins.get(str(rollout_id))
        if pin is None:
            return {"error": "unknown_rollout", "status_code": 404}
        env_generation_before = pin.env_generation
        step_before = self.step_calls
        start_before = self.start_session_calls
        if mode == "provisional" and not self.spec.live_reward:
            return {
                "error": "live_reward_unsupported",
                "status_code": 409,
                "status": "refused",
                "reward": None,
                "reasons": ["live_reward_unsupported"],
            }
        if mode == "terminal" and not pin.terminal:
            return {
                "error": "incomplete",
                "status_code": 409,
                "status": "incomplete",
                "missing_evidence": ["terminal_status"],
                "reward": None,
            }
        plan = plan_ref or pin.evaluation_plan_ref
        plan_outcome = classify_plan_outcome(plan)
        if plan_outcome is PlanOutcome.GATED:
            record = {
                "execution_id": f"eval_{pin.rollout_id}_gated",
                "rollout_id": pin.rollout_id,
                "status": "gated",
                "reward": None,
                "evaluation_plan_ref": plan,
                "reasons": ["gate_failed"],
                "node_results": [
                    {
                        "node_id": "gate",
                        "kind": "gate",
                        "authority": "trusted_scorer",
                        "status": "gated",
                        "value": None,
                    }
                ],
            }
            self.reward_by_execution_id[record["execution_id"]] = record
            self.reward_executions[pin.rollout_id] = record
            return record
        if plan_outcome is PlanOutcome.REFUSED:
            record = {
                "execution_id": f"eval_{pin.rollout_id}_refused",
                "rollout_id": pin.rollout_id,
                "status": "refused",
                "reward": None,
                "evaluation_plan_ref": plan,
                "reasons": ["scorer_refused"],
                "node_results": [],
            }
            self.reward_by_execution_id[record["execution_id"]] = record
            self.reward_executions[pin.rollout_id] = record
            return record

        if mode == "provisional":
            signals = self._signals_up_to(pin, after_sequence)
            if any(item is None for item in signals):
                reward = None
                status = "absent"
            else:
                reward = float(sum(float(item) for item in signals if item is not None))
                status = "scored"
            record = {
                "execution_id": f"eval_{pin.rollout_id}_prov_{after_sequence or pin.rollout_id}",
                "rollout_id": pin.rollout_id,
                "status": status,
                "reward": reward,
                "evaluation_plan_ref": plan,
                "mode": "provisional",
                "node_results": [
                    {
                        "node_id": "env_sum",
                        "kind": "env_reward",
                        "authority": "environment",
                        "status": status,
                        "value": reward,
                    }
                ],
            }
            return record

        evidence_digest = _digest(
            {
                "rollout": pin.rollout_id,
                "signals": pin.reward_signals,
                "script": pin.native_script_reward,
                "hillclimb": [node.to_dict() for node in (pin.hillclimb_nodes or ())],
            }
        )
        if not rescore:
            existing = self.reward_executions.get(pin.rollout_id)
            if (
                existing
                and existing.get("evidence_digest") == evidence_digest
                and existing.get("evaluation_plan_ref") == plan
            ):
                return existing
        reward, nodes, status, reason = reward_nodes(pin, script_node=str(self.spec.script_node))
        record = {
            "execution_id": f"eval_{pin.rollout_id}_{_digest((plan, evidence_digest, rescore, uuid.uuid4().hex if rescore else 'once'))}",
            "rollout_id": pin.rollout_id,
            "status": status,
            "reward": reward,
            "evaluation_plan_ref": plan,
            "evidence_digest": evidence_digest,
            "reasons": [reason] if reason else [],
            "node_results": nodes,
            "child_rollout_id": pin.child_rollout_id,
            "env_generation": pin.env_generation,
            "step_calls_delta": self.step_calls - step_before,
            "start_session_delta": self.start_session_calls - start_before,
            "env_mutated": pin.env_generation != env_generation_before,
        }
        if pin.reward_kind == "script" and self.spec.blocking_trial == "native":
            evaluation_id = record["execution_id"]
            record["evaluation_id"] = evaluation_id
            record["http_status"] = 202
            self.evaluations[evaluation_id] = record
            self.evaluation_logs[evaluation_id] = [
                {"kind": "evaluation.started", "evaluation_id": evaluation_id},
                {"kind": "evaluation.completed", "evaluation_id": evaluation_id, "status": status},
            ]
        self.reward_by_execution_id[record["execution_id"]] = record
        self.reward_executions[pin.rollout_id] = record
        self._atomic_json(
            self._reward_path(pin.rollout_id),
            {
                "schema": "synth.containers.reward-receipt.v1",
                "receipt": record,
                "content_digest": self._receipt_digest(record),
            },
        )
        return record

    def _signals_up_to(self, pin: RolloutPin, after_sequence: int | None) -> list[float | None]:
        log = self.logs.get(pin.rollout_id)
        if log is None:
            return list(pin.reward_signals)
        values: list[float | None] = []
        for item in log.after(0):
            if item.control or item.kind != "reward_signal":
                continue
            if after_sequence is not None and item.sequence is not None and item.sequence > after_sequence:
                break
            values.append(item.payload.get("value"))
        return values

    def get_reward(self, rollout_id: str) -> dict[str, Any]:
        existing = self.reward_executions.get(rollout_id)
        if existing is None:
            return {"status": "absent", "reward": None, "rollout_id": rollout_id}
        return existing

    # How many closed rollout logs stay resident. Their envelopes are already
    # fsynced to the journal and `RolloutEventLog.recover` replays them failing
    # closed, so anything evicted is one transparent disk read away.
    HOT_CLOSED_LOGS = 8

    def _release_stale_logs(self) -> None:
        """Bound resident memory to the most recent closed rollouts.

        `self.logs` was never evicted -- no pop, clear, del or prune anywhere --
        so gold's memory tracked *total rollouts processed* rather than
        concurrent ones. RSS sat above 2 GiB after the producing runs had been
        killed, and a wide run exhausted the 25 GB Docker VM and was SIGKILLed
        (exit 137). Capping resident closed logs makes the footprint a function
        of concurrency, which is what the width formula assumes.
        """

        closed = [rid for rid, log in self.logs.items() if log.closed and not log._released]
        cold = closed[: max(0, len(closed) - self.HOT_CLOSED_LOGS)]
        for rollout_id in cold:
            # Compact rather than release: errors and terminal records stay
            # answerable without a disk read, which is what anyone retaining an
            # old rollout log actually wants. The bulk -- per-step frames,
            # actions, entity transitions -- becomes a counted summary.
            self.logs[rollout_id].compact()
        # Anything older than twice the hot window is unlikely to be read at
        # all, so drop even the kept envelopes. Disk remains authoritative.
        for rollout_id in closed[: max(0, len(closed) - 2 * self.HOT_CLOSED_LOGS)]:
            self.logs[rollout_id].release()

    def events_payload(
        self,
        rollout_id: str,
        after: int,
        limit: int = 1000,
        kinds: list[str] | tuple[str, ...] | None = None,
        *,
        ack: int | None = None,
        cursor: str | None = None,
        scoped: bool = False,
    ) -> dict[str, Any]:
        return journal_events_payload(
            self.logs, self._journal_retention, rollout_id, after, limit, kinds,
            ack=ack, cursor=cursor, scoped=scoped,
        )

    def _retention_ttl_seconds(self) -> int:
        return retention_ttl_seconds(self.runtime_config)

    def _journal_retention(
        self, log: RolloutEventLog, *, now: float | None = None
    ) -> dict[str, Any]:
        return journal_retention(log, ttl_seconds=self._retention_ttl_seconds(), now=now)

    def release_retained_journals(
        self,
        *,
        now: float | None = None,
        remove: Any = None,
    ) -> list[dict[str, Any]]:
        released_rows: list[dict[str, Any]] = []
        for rollout_id, log in list(self.logs.items()):
            state = self._journal_retention(log, now=now)
            if not state["released"]:
                continue
            paths: list[Path] = []
            if log.journal_path is not None:
                paths.append(log.journal_path)
                rollout_key = hashlib.sha256(rollout_id.encode("utf-8")).hexdigest()
                paths.append(self.storage_root / "frame_assets" / rollout_key)
            row = {
                "rollout_id": rollout_id,
                "reason": state["released_reason"],
                "paths": [str(item) for item in paths],
            }
            released_rows.append(row)
            if callable(remove):
                remove(rollout_id, [str(item) for item in paths])
        return released_rows
