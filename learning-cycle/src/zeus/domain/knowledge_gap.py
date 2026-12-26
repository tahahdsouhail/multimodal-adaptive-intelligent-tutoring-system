"""Explicit knowledge-gap records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List


class GapType(str, Enum):
    MISSING_FOUNDATION = "missing_foundation"
    MISCONCEPTION = "misconception"
    FLUENCY = "fluency"
    TRANSFER = "transfer"
    RETENTION = "retention"


@dataclass
class KnowledgeGap:
    gap_id: str
    objective_id: str
    concept_id: str
    gap_type: GapType
    severity: float
    confidence: float
    evidence_ids: List[str] = field(default_factory=list)
    blocking_prerequisites: List[str] = field(default_factory=list)
    recommended_intervention_types: List[str] = field(default_factory=list)
    explanation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.severity = max(0.0, min(1.0, float(self.severity)))
        self.confidence = max(0.0, min(1.0, float(self.confidence)))

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["gap_type"] = self.gap_type.value
        return value
