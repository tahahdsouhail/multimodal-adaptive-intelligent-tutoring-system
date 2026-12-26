"""Assessment and rubric records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List


class AssessmentPurpose(str, Enum):
    BENCHMARK = "benchmark"
    PRACTICE = "practice"
    POST_INTERVENTION = "post_intervention"
    REVIEW = "review"


@dataclass
class AssessmentItem:
    item_id: str
    objective_id: str
    concept_id: str
    prompt: str
    expected_answer: str
    difficulty: float
    bloom_level: int
    purpose: AssessmentPurpose
    rubric_points: List[str] = field(default_factory=list)
    alternative_answers: List[str] = field(default_factory=list)
    source_ids: List[str] = field(default_factory=list)
    pairing_key: str = ""

    def __post_init__(self) -> None:
        self.difficulty = max(0.0, min(1.0, float(self.difficulty)))
        self.bloom_level = max(0, min(5, int(self.bloom_level)))

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["purpose"] = self.purpose.value
        return value


@dataclass
class AssessmentResult:
    item_id: str
    objective_id: str
    concept_id: str
    score: float
    passed: bool
    confidence: float
    matched_points: List[str] = field(default_factory=list)
    missing_points: List[str] = field(default_factory=list)
    misconceptions: List[str] = field(default_factory=list)
    response_text: str = ""
    duration_seconds: float = 0.0
    evidence_id: str = ""

    def __post_init__(self) -> None:
        self.score = max(0.0, min(1.0, float(self.score)))
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.duration_seconds = max(0.0, float(self.duration_seconds))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
