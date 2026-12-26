"""Versioned append-only events used for replayable state updates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict
from uuid import uuid4


@dataclass
class LearningEvent:
    event_type: str
    learner_id: str
    payload: Dict[str, Any]
    event_id: str = field(default_factory=lambda: str(uuid4()))
    schema_version: int = 1
    occurred_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "LearningEvent":
        return cls(
            event_type=str(raw["event_type"]),
            learner_id=str(raw["learner_id"]),
            payload=dict(raw.get("payload") or {}),
            event_id=str(raw.get("event_id") or uuid4()),
            schema_version=int(raw.get("schema_version") or 1),
            occurred_at=str(raw.get("occurred_at") or datetime.now(timezone.utc).isoformat()),
        )
