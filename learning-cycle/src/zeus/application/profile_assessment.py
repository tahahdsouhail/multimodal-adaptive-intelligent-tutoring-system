"""Structured self-report onboarding assessment."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List


@dataclass
class ProfileAssessment:
    assessment_id: str
    questions: List[str]
    answers: Dict[str, Any]
    completion: float
    interpretation: str = "self_report_hypothesis_only"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ProfileAssessmentService:
    QUESTIONS = [
        "Which subjects or topics interest you?",
        "What motivates you to learn this target?",
        "Which formats help you stay engaged?",
        "Which strengths do you believe you can use?",
        "Which areas feel difficult to you?",
    ]

    def assess(self, answers: Dict[str, Any], assessment_id: str = "profile_initial") -> ProfileAssessment:
        normalized = {str(key): value for key, value in (answers or {}).items()}
        known = {"interests", "motivations", "preferred_formats", "self_described_strengths", "self_described_weaknesses"}
        completion = sum(1 for key in known if normalized.get(key)) / len(known)
        return ProfileAssessment(assessment_id, list(self.QUESTIONS), normalized, completion)
