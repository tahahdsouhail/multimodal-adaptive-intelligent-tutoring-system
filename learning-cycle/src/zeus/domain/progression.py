"""Progression and review records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class ConceptProgress:
    concept_id: str
    mastery: float = 0.0
    uncertainty: float = 1.0
    current_bloom: int = 0
    exposures: int = 0
    assessments: int = 0
    last_score: float = 0.0
    next_review_at: str | None = None
    intervention_lifts: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProgressionPlan:
    target_id: str
    ordered_concept_ids: List[str]
    current_index: int = 0
    due_review_concept_ids: List[str] = field(default_factory=list)
    rationale: List[str] = field(default_factory=list)

    @property
    def current_concept_id(self) -> str | None:
        if 0 <= self.current_index < len(self.ordered_concept_ids):
            return self.ordered_concept_ids[self.current_index]
        return None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
