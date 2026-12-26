"""Learner-profile contracts with explicit provenance and Barnum-effect protection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass
class PerceivedProfile:
    """Self-reported information; never treated as demonstrated ability."""

    interests: List[str] = field(default_factory=list)
    motivations: List[str] = field(default_factory=list)
    preferred_subjects: List[str] = field(default_factory=list)
    preferred_formats: List[str] = field(default_factory=lambda: ["text"])
    self_described_strengths: List[str] = field(default_factory=list)
    self_described_weaknesses: List[str] = field(default_factory=list)
    learning_preferences: List[str] = field(default_factory=list)
    self_report_confidence: float = 0.5


@dataclass
class CognitiveProfile:
    """Demonstrated or explicitly hypothesized cognitive characteristics."""

    strengths: Dict[str, float] = field(default_factory=dict)
    weaknesses: Dict[str, float] = field(default_factory=dict)
    preferences: Dict[str, float] = field(default_factory=dict)
    evidence_ids: List[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class DemonstratedProfile:
    """Performance-derived state kept separate from self-description."""

    mastery_by_concept: Dict[str, float] = field(default_factory=dict)
    uncertainty_by_concept: Dict[str, float] = field(default_factory=dict)
    demonstrated_strengths: Dict[str, float] = field(default_factory=dict)
    demonstrated_weaknesses: Dict[str, float] = field(default_factory=dict)
    assessment_count: int = 0
    evidence_ids: List[str] = field(default_factory=list)


@dataclass
class LearnerProfile:
    learner_id: str
    perceived: PerceivedProfile = field(default_factory=PerceivedProfile)
    cognitive: CognitiveProfile = field(default_factory=CognitiveProfile)
    demonstrated: DemonstratedProfile = field(default_factory=DemonstratedProfile)
    active_target_id: str | None = None
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    schema_version: int = 1

    def touch(self) -> None:
        self.updated_at = utc_now()

    def update_perceived(self, **values: Any) -> None:
        for key, value in values.items():
            if not hasattr(self.perceived, key):
                raise ValueError(f"Unknown perceived-profile field: {key}")
            setattr(self.perceived, key, value)
        self.perceived.self_report_confidence = clamp01(self.perceived.self_report_confidence)
        self.touch()

    def update_demonstrated(self, concept_id: str, mastery: float, uncertainty: float, evidence_id: str) -> None:
        self.demonstrated.mastery_by_concept[concept_id] = clamp01(mastery)
        self.demonstrated.uncertainty_by_concept[concept_id] = clamp01(uncertainty)
        if evidence_id and evidence_id not in self.demonstrated.evidence_ids:
            self.demonstrated.evidence_ids.append(evidence_id)
        self.demonstrated.assessment_count += 1
        self.touch()

    def perceived_ability_hypotheses(self) -> Dict[str, Any]:
        """Return self-perceptions as hypotheses, never as facts."""
        return {
            "strengths": list(self.perceived.self_described_strengths),
            "weaknesses": list(self.perceived.self_described_weaknesses),
            "confidence": clamp01(self.perceived.self_report_confidence),
            "interpretation": "self_report_hypothesis",
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "LearnerProfile":
        perceived = PerceivedProfile(**dict(raw.get("perceived") or {}))
        cognitive = CognitiveProfile(**dict(raw.get("cognitive") or {}))
        demonstrated = DemonstratedProfile(**dict(raw.get("demonstrated") or {}))
        return cls(
            learner_id=str(raw.get("learner_id") or "anonymous"),
            perceived=perceived,
            cognitive=cognitive,
            demonstrated=demonstrated,
            active_target_id=raw.get("active_target_id"),
            created_at=str(raw.get("created_at") or utc_now()),
            updated_at=str(raw.get("updated_at") or utc_now()),
            schema_version=int(raw.get("schema_version") or 1),
        )
