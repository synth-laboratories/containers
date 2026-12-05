"""Export a settled Harbor 0.26 Docker trial from its retained job files."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from .event_log import RolloutEventLog
from .tracing.models.selectors import TraceSelectorV1
from .tracing.models.standards import RewardRecordV1


def _source(path: Path, sources: dict[str, str], name: str) -> bytes:
    # Harbor configs and results may contain credentials or full agent transcripts.
    # Only their byte identities and explicitly projected fields leave this reader.
    with path.open("rb") as stream:
        raw = stream.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("harbor_journal_source_limit")
    sources[name] = "sha256:" + hashlib.sha256(raw).hexdigest()
    return raw


def _document(path: Path, sources: dict[str, str], name: str) -> dict:
    body = json.loads(_source(path, sources, name))
    if not isinstance(body, dict):
        raise ValueError("harbor_journal_invalid_document")
    return body


def _identity(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("harbor_journal_invalid_identity")
    identity = UUID(value)
    if identity.int == 0 or str(identity) != value:
        raise ValueError("harbor_journal_invalid_identity")
    return value


def _load(trial_dir: Path) -> tuple[dict, str, str, float | None]:
    job_dir = trial_dir.parent
    sources: dict[str, str] = {}
    job = _document(job_dir / "result.json", sources, "job/result.json")
    lock = _document(job_dir / "lock.json", sources, "job/lock.json")
    trial = _document(trial_dir / "result.json", sources, "trial/result.json")
    trial_lock = _document(trial_dir / "lock.json", sources, "trial/lock.json")
    config = trial.get("config") or {}
    if (
        job.get("schema_version") != 1
        or trial.get("schema_version") != 1
        or lock.get("schema_version") != 3
        or trial_lock.get("schema_version") != 2
        or (lock.get("harbor") or {}).get("version") != "0.26.0"
    ):
        raise ValueError("harbor_journal_unsupported_version")
    job_id, trial_id = _identity(job.get("id")), _identity(trial.get("id"))
    if (
        config.get("job_id") != job_id
        or trial_id == job_id
        or trial.get("trial_name") != trial_dir.name
        or config.get("trial_name") != trial_dir.name
        or trial_lock not in lock.get("trials", [])
    ):
        raise ValueError("harbor_journal_trial_job_mismatch")
    if any((doc.get("environment") or {}).get("type") != "docker" for doc in (config, trial_lock)):
        raise ValueError("harbor_journal_expected_docker")
    if not all(
        isinstance(doc.get("finished_at"), str) and doc["finished_at"] for doc in (job, trial)
    ):
        raise ValueError("harbor_journal_unsettled")
    state = "failed" if trial.get("exception_info") is not None else "completed"
    value = None
    if trial.get("reward_valid") is True:
        rewards = (trial.get("verifier_result") or {}).get("rewards")
        if not isinstance(rewards, dict) or set(rewards) != {"reward"}:
            raise ValueError("harbor_journal_expected_scalar_reward")
        value = rewards["reward"]
        reward_file = _source(
            trial_dir / "verifier/reward.txt", sources, "trial/verifier/reward.txt"
        )
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or float(reward_file) != value
        ):
            raise ValueError("harbor_journal_reward_mismatch")
    elif trial.get("reward_valid") is not False:
        raise ValueError("harbor_journal_missing_reward_validity")
    opening = {
        "harbor_job_id": job_id,
        "harbor_trial_id": trial_id,
        "source_digests": sources,
        "harbor_version": "0.26.0",
    }
    return opening, state, trial["finished_at"], value


def export_trial(trial_dir: Path, destination: Path) -> dict:
    """Publish one complete journal atomically. Identical retries reuse its original bytes."""
    opening, state, finished_at, reward = _load(trial_dir)
    trial_id = opening["harbor_trial_id"]
    identity = {"rollout_id": trial_id, "stream_id": "harbor:" + trial_id}
    if not destination.exists():
        with TemporaryDirectory(dir=destination.parent) as staging:
            temporary = Path(staging) / "journal"
            log = RolloutEventLog(**identity, journal_path=temporary)
            log.append("harbor.trial.opened", opening)
            log.append("status", {"status": state, "harbor_finished_at": finished_at})
            log.mark_closed()
            if reward is not None:
                verifier = opening["source_digests"]["trial/lock.json"]
                reward_file = opening["source_digests"]["trial/verifier/reward.txt"]
                result = opening["source_digests"]["trial/result.json"]
                log.record_judgment(
                    RewardRecordV1(
                        reward_record_id="harbor-reward:" + trial_id,
                        reward_id="harbor.verifier.reward",
                        reward_version="1",
                        reward_digest=verifier,
                        subject=TraceSelectorV1(trial_id, result, "trace"),
                        value=reward,
                        provenance="harbor.verifier",
                        produced_at=finished_at,
                        source_result_ids=(result, reward_file),
                    ).sealed(),
                    unit="harbor_reward",
                )
            try:
                os.link(temporary, destination)
            except FileExistsError:
                pass  # A concurrent writer won. Verify its binding below.
            directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    retained = RolloutEventLog.recover(**identity, journal_path=destination)
    events = retained.after(0)
    if not (
        retained.closed
        and len(events) == 2
        and events[0].kind == "harbor.trial.opened"
        # Earlier candidate journals also carried the verified Docker backend here.
        and events[0].payload in (opening, {**opening, "environment": "docker"})
        and events[1].kind == "status"
        and events[1].payload == {"status": state, "harbor_finished_at": finished_at}
    ):
        raise ValueError("harbor_journal_source_conflict")
    # Recovery verifies event, reward and chain identities. Also verify the expected
    # post-close judgment exists, since an unscored journal legitimately ends at close.
    lines = destination.read_bytes()
    judgments = [
        r["body"] for line in lines.splitlines() if (r := json.loads(line))["kind"] == "judgment"
    ]
    if len(judgments) != int(reward is not None) or any(
        j["value"] != {"kind": "measured", "value": reward, "unit": "harbor_reward"}
        or j["judge_digest"] != opening["source_digests"]["trial/lock.json"]
        for j in judgments
    ):
        raise ValueError("harbor_journal_judgment_conflict")
    return {
        **opening,
        "environment": "docker",
        "status": state,
        "reward": reward,
        "journal_sha256": hashlib.sha256(lines).hexdigest(),
    }
