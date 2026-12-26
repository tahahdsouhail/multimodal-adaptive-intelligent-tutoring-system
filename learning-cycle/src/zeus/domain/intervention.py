"""Teaching-intervention contracts and measured outcomes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class Intervention:
    intervention_id: str
    technique: str
    target_gap_id: str
    concept_id: str
    objective_id: str
    target_bloom: int
    difficulty: float
    explanation: str
    content_strategy: str
    required_evidence: List[str] = field(default_factory=list)
    expected_duration_seconds: int = 300
    candidate_post_item_id: str = ""
    eligibility_reasons: List[str] = field(default_factory=list)
    historical_effectiveness: float = 0.0
    effectiveness_confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.target_bloom = max(0, min(5, int(self.target_bloom)))
        self.difficulty = max(0.0, min(1.0, float(self.difficulty)))
        self.historical_effectiveness = max(-1.0, min(1.0, float(self.historical_effectiveness)))
        self.effectiveness_confidence = max(0.0, min(1.0, float(self.effectiveness_confidence)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InterventionOutcome:
    intervention_id: str
    gap_id: str
    concept_id: str
    pre_result_id: str
    post_result_id: str
    pre_score: float
    post_score: float
    adjusted_lift: float
    confidence: float
    duration_seconds: float = 0.0
    learner_feedback: float | None = None
    behavioral_signal_summary: Dict[str, float] = field(default_factory=dict)
    evidence_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
