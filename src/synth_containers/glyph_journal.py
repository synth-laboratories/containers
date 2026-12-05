"""Glyph v2 storage envelopes for the Containers rollout journal."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5


SCHEMA = "synth.trace-stream-event.v2"


@dataclass
class JournalProducer:
    run_id: UUID
    producer_id: UUID
    epoch: UUID = field(default_factory=uuid4)
    seq: int = 0
    attempt_open: bool = False
    attempt_declared: bool = False
    judgments: dict[str, str] = field(default_factory=dict)
    latest_judgment: str | None = None

    @classmethod
    def for_stream(cls, rollout_id: str, stream_id: str) -> JournalProducer:
        run = uuid5(NAMESPACE_URL, "synth-containers/rollout/" + rollout_id)
        return cls(run, uuid5(run, "journal/" + stream_id))

    def _event_fields(
        self,
        seq: int,
        kind: str,
        subject: UUID,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "run_id": str(self.run_id),
            "producer_id": str(self.producer_id),
            "epoch": str(self.epoch),
            "seq": seq,
            "event_id": str(uuid5(self.epoch, str(seq))),
            "subject": str(subject),
            "kind": kind,
            "body": body,
        }

    def event_fields(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        envelope = record.get("envelope") or {}
        if not isinstance(envelope, dict):
            raise ValueError("event_log_glyph_source_envelope_invalid")
        kind = envelope.get("kind")
        payload = envelope.get("payload") or {}
        if not isinstance(payload, dict):
            raise ValueError("event_log_glyph_source_payload_invalid")
        request = uuid5(self.run_id, "request")
        attempt = uuid5(self.run_id, "attempt")
        events: list[dict[str, Any]] = []
        state = payload.get("status") or payload.get("state")
        run_body = {"workload": "containers"}
        if kind == "harbor.trial.opened":
            try:
                job_id = str(UUID(payload["harbor_job_id"]))
                trial_id = str(UUID(payload["harbor_trial_id"]))
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError("event_log_harbor_trial_identity_invalid") from exc
            expected = uuid5(NAMESPACE_URL, "synth-containers/rollout/" + trial_id)
            if self.run_id != expected or self.producer_id != uuid5(expected, "journal/harbor:" + trial_id):
                raise ValueError("event_log_harbor_trial_identity_mismatch")
            run_body["harbor_job_id"] = job_id
        observed = kind in ("trace.opened", "eval.run.terminal", "harbor.trial.opened") or (
            kind == "snapshot" and state == "running"
        )
        if observed and not self.attempt_declared:
            events = [
                self._event_fields(self.seq, "run", self.run_id, run_body),
                self._event_fields(self.seq + 1, "request", request, {"operation": "expand"}),
                self._event_fields(self.seq + 2, "attempt", attempt, {"request": str(request)}),
            ]
        elif record.get("record") == "reward_judgment":
            reward_id = record.get("reward_record_id")
            digest = record.get("content_digest")
            predecessor = record.get("supersedes_id")
            if (
                not self.attempt_declared
                or not isinstance(reward_id, str)
                or not reward_id
                or not isinstance(digest, str)
                or not digest
                or reward_id in self.judgments
                or predecessor != self.latest_judgment
            ):
                raise ValueError("event_log_reward_identity_conflict")
            value = record["value"]
            unit = record.get("unit")
            if not isinstance(unit, str) or not unit:
                raise ValueError("event_log_invalid_reward_unit")
            if value is None or record.get("validity") != "valid":
                reason = "missing_reward" if value is None else "invalid_reward"
                quantity = {"kind": "unavailable", "reason": reason, "blame": "grader"}
            elif type(value) in (float, int) and math.isfinite(value):
                quantity = {"kind": "measured", "value": value, "unit": unit}
            else:
                raise ValueError("event_log_invalid_reward_value")
            body = {
                "attempt": str(attempt),
                "value": quantity,
                "judge_digest": record["reward_digest"],
                "reward_record_id": reward_id,
                "content_digest": digest,
            }
            if predecessor is not None:
                body["supersedes"] = str(uuid5(self.run_id, "reward/" + predecessor))
            events.append(
                self._event_fields(self.seq, "judgment", uuid5(self.run_id, "reward/" + reward_id), body)
            )
        if kind in ("status", "eval.run.terminal") and (self.attempt_open or events):
            terminal = {
                "completed": "completed",
                "failed": "error",
                "cancelled": "cancelled",
                "terminated": "cancelled",
                "stopped": "cancelled",
            }
            termination = terminal.get(state) if isinstance(state, str) else None
            if termination:
                events.append(
                    self._event_fields(
                        self.seq + len(events), "finish", attempt, {"termination": termination}
                    )
                )
        journal_kind = "containers:rollout" if events else "containers:journal"
        events.append(self._event_fields(self.seq + len(events), journal_kind, self.run_id, record))
        return events

    def advance(self, events: list[dict[str, Any]]) -> None:
        for event in events:
            if event["kind"] == "attempt":
                self.attempt_declared = self.attempt_open = True
            elif event["kind"] == "judgment":
                body = event["body"]
                self.latest_judgment = body["reward_record_id"]
                self.judgments[self.latest_judgment] = body["content_digest"]
            elif event["kind"] == "finish":
                self.attempt_open = False
        self.seq += len(events)

    def recover_group(
        self,
        rows: list[dict[str, Any]],
        epochs: dict[UUID, int],
    ) -> dict[str, Any]:
        """Check the source record and its derived Glyph lifecycle facts together."""
        try:
            epoch = UUID(rows[-1]["epoch"])
            record = rows[-1]["body"]
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError("event_log_glyph_envelope_invalid") from error
        if not isinstance(record, dict) or any(type(row.get("seq")) is not int for row in rows):
            raise ValueError("event_log_glyph_sequence_or_body_invalid")
        if self.attempt_open and epoch != self.epoch:
            raise ValueError("event_log_glyph_attempt_epoch_changed")
        self.epoch = epoch
        self.seq = epochs.get(epoch, 0)
        if len(rows) == 1 and rows[0].get("kind") == "containers:journal":
            expected = [self._event_fields(self.seq, "containers:journal", self.run_id, record)]
        else:
            expected = self.event_fields(record)
        # Recovery verifies the stored envelope without applying new-write policy
        # to old rows (including the early Harbor backend descriptor).
        stored_fields = {"schema": SCHEMA, "cause": None, "delivery": "authoritative"}
        if rows != [fields | stored_fields for fields in expected]:
            raise ValueError("event_log_glyph_identity_mismatch")
        self.advance(rows)
        epochs[epoch] = self.seq
        return record
