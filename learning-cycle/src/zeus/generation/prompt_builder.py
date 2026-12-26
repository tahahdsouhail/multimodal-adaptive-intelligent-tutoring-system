"""Prompt construction from explicit learning-cycle inputs."""

from __future__ import annotations

from typing import Any, Dict

from ..domain.intervention import Intervention
from ..domain.learner_profile import LearnerProfile
from ..knowledge.grounding import GroundingContext


class PromptBuilder:
    def teaching_prompt(self, profile: LearnerProfile, intervention: Intervention, grounding: GroundingContext) -> str:
        preferences = ", ".join(profile.perceived.preferred_formats) or "text"
        evidence = "\n".join(f"- {row.get('text', '')}" for row in grounding.evidence[:5])
        examples = "\n".join(f"- {item}" for item in grounding.examples[:3])
        media = ", ".join(grounding.media_ids) or "none"
        return (
            f"You are teaching objective {intervention.objective_id}.\n"
            f"Technique: {intervention.technique}. Bloom target: {intervention.target_bloom}.\n"
            f"Learner format preferences: {preferences}.\n"
            f"Concept definition: {grounding.definition}\n"
            f"Key claims: {'; '.join(grounding.claims)}\n"
            f"Examples:\n{examples}\nMedia assets available: {media}\nEvidence:\n{evidence}\n"
            f"Use the intervention strategy: {intervention.content_strategy}."
        )

    def assessment_prompt(self, item: Dict[str, Any]) -> str:
        return (
            "Evaluate the learner answer against the assessment item. "
            "Return a score from 0 to 1, matched points, missing points, misconceptions, and a short rationale.\n"
            f"Prompt: {item.get('prompt', '')}\nExpected answer: {item.get('expected_answer', '')}"
        )
