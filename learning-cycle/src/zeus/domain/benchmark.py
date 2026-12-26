"""Baseline benchmark records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from .assessment import AssessmentItem, AssessmentResult


@dataclass
class BenchmarkResult:
    target_id: str
    item_results: List[AssessmentResult] = field(default_factory=list)
    objective_scores: Dict[str, float] = field(default_factory=dict)
    concept_scores: Dict[str, float] = field(default_factory=dict)
    misconceptions: Dict[str, List[str]] = field(default_factory=dict)
    completed_at: str = ""

    def score_for_objective(self, objective_id: str) -> float:
        return float(self.objective_scores.get(objective_id, 0.0))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkReport:
    target_id: str
    items: List[AssessmentItem]
    result: BenchmarkResult | None = None
    instructions: str = "Answer each item without external help."

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_id": self.target_id,
            "items": [item.to_dict() for item in self.items],
            "result": self.result.to_dict() if self.result else None,
            "instructions": self.instructions,
        }
