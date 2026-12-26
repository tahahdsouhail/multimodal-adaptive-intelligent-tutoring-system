"""Deterministic renderer used when no external LLM is configured."""

from __future__ import annotations

from ..domain.intervention import Intervention
from ..knowledge.grounding import GroundingContext


class FallbackRenderer:
    def render_teaching(self, intervention: Intervention, grounding: GroundingContext) -> str:
        lines = [f"Let's work on {grounding.concept_id} using {intervention.technique}."]
        if grounding.definition:
            lines.append(f"Core idea: {grounding.definition}")
        if grounding.claims:
            lines.append("Key points: " + " ".join(grounding.claims[:3]))
        if grounding.examples:
            lines.append(f"Example: {grounding.examples[0]}")
        if grounding.equations:
            lines.append(f"Useful equation: {grounding.equations[0]}")
        if grounding.media_ids:
            lines.append("A related visual asset is available: " + ", ".join(grounding.media_ids[:3]))
        lines.append("Now explain the idea in your own words, then we will check it with a similar problem.")
        return "\n".join(lines)

    def render_clarification(self, question: str) -> str:
        return f"Before we continue, please clarify: {question}"
