"""Learning-target contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class LearningObjective:
    objective_id: str
    description: str
    concept_ids: List[str] = field(default_factory=list)
    target_bloom: int = 1
    success_threshold: float = 0.75
    priority: float = 1.0

    def __post_init__(self) -> None:
        self.target_bloom = max(0, min(5, int(self.target_bloom)))
        self.success_threshold = max(0.0, min(1.0, float(self.success_threshold)))
        self.priority = max(0.0, float(self.priority))


@dataclass
class LearningTarget:
    target_id: str
    title: str
    domain: str
    objectives: List[LearningObjective] = field(default_factory=list)
    material_ids: List[str] = field(default_factory=list)
    desired_formats: List[str] = field(default_factory=lambda: ["text"])
    pace: str = "standard"
    deadline: str | None = None
    success_criteria: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def objective(self, objective_id: str) -> LearningObjective:
        for item in self.objectives:
            if item.objective_id == objective_id:
                return item
        raise KeyError(objective_id)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "LearningTarget":
        objectives = [LearningObjective(**dict(row)) for row in raw.get("objectives") or []]
        values = dict(raw)
        values["objectives"] = objectives
        return cls(**values)
