"""Deterministic spaced-repetition scheduler."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List


@dataclass
class ReviewItem:
    item_id: str
    concept_id: str
    due_at: str
    interval_days: float = 1.0
    ease: float = 2.5
    repetitions: int = 0
    last_grade: int = 0


class SpacedRepetitionScheduler:
    def __init__(self, items: Dict[str, ReviewItem] | None = None):
        self.items = items or {}

    def add(self, item_id: str, concept_id: str, *, due_at: str | None = None) -> ReviewItem:
        item = self.items.get(item_id)
        if item is None:
            item = ReviewItem(item_id=item_id, concept_id=concept_id, due_at=due_at or self._now())
            self.items[item_id] = item
        return item

    def review(self, item_id: str, grade: int, *, now: datetime | None = None) -> ReviewItem:
        if item_id not in self.items:
            raise KeyError(item_id)
        item = self.items[item_id]
        grade = max(0, min(5, int(grade)))
        now = now or datetime.now(timezone.utc)
        item.last_grade = grade
        if grade < 3:
            item.repetitions = 0
            item.interval_days = 1.0
            item.ease = max(1.3, item.ease - 0.2)
        else:
            item.repetitions += 1
            if item.repetitions == 1:
                item.interval_days = 1.0
            elif item.repetitions == 2:
                item.interval_days = 6.0
            else:
                item.interval_days *= item.ease
            item.ease = max(1.3, item.ease + 0.1 - (5 - grade) * 0.08)
        item.due_at = (now + timedelta(days=item.interval_days)).isoformat()
        return item

    def due(self, *, now: datetime | None = None) -> List[ReviewItem]:
        now = now or datetime.now(timezone.utc)
        output = []
        for item in self.items.values():
            try:
                due_at = datetime.fromisoformat(item.due_at)
                if due_at.tzinfo is None:
                    due_at = due_at.replace(tzinfo=timezone.utc)
                if due_at <= now:
                    output.append(item)
            except ValueError:
                output.append(item)
        return sorted(output, key=lambda item: item.due_at)

    def snapshot(self) -> Dict[str, Dict[str, object]]:
        return {key: asdict(item) for key, item in self.items.items()}

    @classmethod
    def from_snapshot(cls, raw: Dict[str, Dict[str, object]]) -> "SpacedRepetitionScheduler":
        return cls({key: ReviewItem(**dict(value)) for key, value in (raw or {}).items()})

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
