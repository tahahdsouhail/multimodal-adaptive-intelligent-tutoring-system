"""Learner onboarding and profile interpretation."""

from __future__ import annotations

from typing import Any, Dict

from ..domain.learner_profile import LearnerProfile, PerceivedProfile
from .profile_assessment import ProfileAssessmentService


class OnboardingService:
    def __init__(self, assessment_service: ProfileAssessmentService | None = None):
        self.assessment_service = assessment_service or ProfileAssessmentService()

    def create_profile(self, learner_id: str, answers: Dict[str, Any] | None = None) -> LearnerProfile:
        answers = dict(answers or {})
        self.assessment_service.assess(answers)
        perceived = PerceivedProfile(
            interests=self._strings(answers.get("interests")),
            motivations=self._strings(answers.get("motivations")),
            preferred_subjects=self._strings(answers.get("preferred_subjects")),
            preferred_formats=self._strings(answers.get("preferred_formats")) or ["text"],
            self_described_strengths=self._strings(answers.get("self_described_strengths")),
            self_described_weaknesses=self._strings(answers.get("self_described_weaknesses")),
            learning_preferences=self._strings(answers.get("learning_preferences")),
            self_report_confidence=float(answers.get("self_report_confidence", 0.5)),
        )
        profile = LearnerProfile(learner_id=learner_id, perceived=perceived)
        profile.cognitive.preferences = {str(key): float(value) for key, value in dict(answers.get("cognitive_preferences") or {}).items()}
        return profile

    def interpret_self_report(self, profile: LearnerProfile) -> Dict[str, Any]:
        return {
            "hypotheses": profile.perceived_ability_hypotheses(),
            "barnum_effect_guard": "self-described abilities require demonstrated evidence before affecting mastery",
            "preferred_formats": list(profile.perceived.preferred_formats),
            "interests": list(profile.perceived.interests),
        }

    @staticmethod
    def _strings(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return [str(item).strip() for item in value if str(item).strip()]
