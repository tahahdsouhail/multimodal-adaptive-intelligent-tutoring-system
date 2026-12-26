"""Profile updates driven by explicit evidence events."""

from __future__ import annotations

from ..domain.assessment import AssessmentResult
from ..domain.intervention import InterventionOutcome
from ..domain.learner_profile import LearnerProfile
from ..application.progression_service import ProgressionService


class ProfileUpdateService:
    def apply_assessment(self, profile: LearnerProfile, result: AssessmentResult, progression: ProgressionService) -> None:
        progress = progression.apply_assessment(result)
        profile.update_demonstrated(result.concept_id, progress.mastery, progress.uncertainty, result.evidence_id)
        if result.score >= 0.80:
            profile.demonstrated.demonstrated_strengths[result.concept_id] = result.score
        elif result.score < 0.50:
            profile.demonstrated.demonstrated_weaknesses[result.concept_id] = 1.0 - result.score

    def apply_intervention_outcome(self, profile: LearnerProfile, outcome: InterventionOutcome) -> None:
        profile.touch()
