"""Glyph v2 storage envelopes for the Containers rollout journal."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5


SCHEMA = "synth.trace-stream-event.v2"


@dataclass
class JournalProducer:
    run_id: UUID
    producer_id: UUID
    epoch: UUID = field(default_factory=uuid4)
    seq: int = 0

    @classmethod
    def for_stream(cls, rollout_id: str, stream_id: str) -> JournalProducer:
        run = uuid5(NAMESPACE_URL, "synth-containers/rollout/" + rollout_id)
        return cls(run, uuid5(run, "journal/" + stream_id))

    def envelope(self, record: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "run_id": str(self.run_id),
            "producer_id": str(self.producer_id),
            "epoch": str(self.epoch),
            "seq": self.seq,
            "event_id": str(uuid5(self.epoch, str(self.seq))),
            "subject": str(self.run_id),
            "kind": "containers:journal",
            "cause": None,
            "delivery": "authoritative",
            "body": record,
        }

    def recover_record(self, row: dict[str, Any], epochs: dict[UUID, int]) -> dict[str, Any]:
        """Verify physical order and stream identity independently of the client cursor."""
        try:
            epoch = UUID(row["epoch"])
            seq = row["seq"]
            body = row["body"]
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError("event_log_glyph_envelope_invalid") from error
        if type(seq) is not int or seq != epochs.get(epoch, 0) or not isinstance(body, dict):
            raise ValueError("event_log_glyph_sequence_or_body_invalid")
        expected = JournalProducer(self.run_id, self.producer_id, epoch, seq).envelope(body)
        if row != expected:
            raise ValueError("event_log_glyph_identity_mismatch")
        epochs[epoch] = seq + 1
        return body
