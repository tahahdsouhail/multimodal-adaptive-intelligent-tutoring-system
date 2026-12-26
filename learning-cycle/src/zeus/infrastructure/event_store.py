"""Append-only JSONL event store with deterministic replay access."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from ..domain.events import LearningEvent


class EventStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: LearningEvent) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")

    def append_many(self, events: Iterable[LearningEvent]) -> None:
        for event in events:
            self.append(event)

    def read(self) -> Iterator[LearningEvent]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    yield LearningEvent.from_dict(json.loads(line))
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue

    def for_learner(self, learner_id: str) -> Iterator[LearningEvent]:
        return (event for event in self.read() if event.learner_id == learner_id)
