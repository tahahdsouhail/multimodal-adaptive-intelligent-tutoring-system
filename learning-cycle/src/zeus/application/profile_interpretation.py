"""Barnum-effect-aware interpretation of self-report data."""

from __future__ import annotations

from typing import Any, Dict

from ..domain.learner_profile import LearnerProfile


class ProfileInterpretationService:
    def interpret(self, profile: LearnerProfile) -> Dict[str, Any]:
        return {
            "self_report": profile.perceived_ability_hypotheses(),
            "demonstrated": {
                "strengths": dict(profile.demonstrated.demonstrated_strengths),
                "weaknesses": dict(profile.demonstrated.demonstrated_weaknesses),
                "mastery": dict(profile.demonstrated.mastery_by_concept),
            },
            "warnings": [
                "Self-descriptions are preferences or hypotheses, not evidence of ability.",
                "Broad personality or intelligence conclusions require repeated, task-specific evidence.",
            ],
        }
