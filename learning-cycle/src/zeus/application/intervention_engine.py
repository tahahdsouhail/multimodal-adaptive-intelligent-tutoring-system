"""Inspectable intervention catalog and deterministic selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List
from uuid import uuid4

from ..domain.intervention import Intervention
from ..domain.knowledge_gap import KnowledgeGap
from ..domain.learner_profile import LearnerProfile
from ..domain.learning_target import LearningTarget
from ..learning.intervention_effectiveness import EffectivenessModel
from .intervention_catalog import InterventionCatalog


@dataclass
class CandidateScore:
    intervention: Intervention
    score: float
    reasons: List[str]


class InterventionEngine:
    TECHNIQUES = {
        "simple_explanation": ("explanation", "start from the definition and connect it to one prior idea"),
        "prerequisite_refresher": ("prerequisite_refresher", "repair the most important missing prerequisite first"),
        "contrastive_explanation": ("contrastive_explanation", "compare the correct idea with the likely misconception"),
        "worked_example": ("worked_example", "show a complete example and annotate each decision"),
        "retrieval_practice": ("retrieval_practice", "ask the learner to retrieve the idea before showing the answer"),
        "faded_example": ("faded_example", "show a partial solution and let the learner complete the next step"),
        "guided_practice": ("guided_practice", "solve a similar problem with progressively fewer hints"),
        "teach_back": ("teach_back", "ask the learner to teach the concept back in their own words"),
        "analogy": ("analogy", "connect the concept to a familiar learner-selected interest"),
        "varied_application": ("varied_application", "apply the same principle in a new context"),
        "comparison": ("comparison", "compare two cases and identify the governing difference"),
        "spaced_recall": ("spaced_recall", "retrieve a previously learned concept after a delay"),
        "interest_link": ("interest_link", "connect the concept to a relevant learner interest"),
    }

    def __init__(self, effectiveness: EffectivenessModel | None = None, catalog: InterventionCatalog | None = None):
        self.effectiveness = effectiveness or EffectivenessModel()
        self.catalog = catalog or InterventionCatalog()

    def candidates(self, gap: KnowledgeGap, target: LearningTarget, profile: LearnerProfile) -> List[CandidateScore]:
        objective = target.objective(gap.objective_id)
        rows: List[CandidateScore] = []
        for technique in gap.recommended_intervention_types or ["simple_explanation"]:
            definition = self.catalog.get(technique)
            name, strategy = definition.label, definition.strategy
            historical, confidence = self.effectiveness.estimate(technique)
            score = historical * (0.35 + confidence * 0.35)
            reasons = [f"recommended for {gap.gap_type.value}"]
            if technique in profile.perceived.learning_preferences:
                score += 0.15
                reasons.append("matches stated learning preference")
            if technique == "interest_link" and profile.perceived.interests:
                score += 0.10
                reasons.append("uses learner interest")
            if gap.severity > 0.6 and technique in {"simple_explanation", "prerequisite_refresher", "worked_example"}:
                score += 0.15
                reasons.append("appropriate for a high-severity gap")
            intervention = Intervention(
                intervention_id=f"intervention_{uuid4().hex[:12]}",
                technique=name,
                target_gap_id=gap.gap_id,
                concept_id=gap.concept_id,
                objective_id=gap.objective_id,
                target_bloom=objective.target_bloom,
                difficulty=max(0.1, min(0.9, 0.35 + objective.target_bloom * 0.10)),
                explanation=gap.explanation,
                content_strategy=strategy,
                required_evidence=list(gap.evidence_ids),
                historical_effectiveness=historical,
                effectiveness_confidence=confidence,
                eligibility_reasons=reasons,
            )
            rows.append(CandidateScore(intervention, score, reasons))
        rows.sort(key=lambda row: row.score, reverse=True)
        return rows

    def select(self, gap: KnowledgeGap, target: LearningTarget, profile: LearnerProfile) -> Intervention:
        rows = self.candidates(gap, target, profile)
        if not rows:
            raise ValueError(f"No intervention candidates for gap {gap.gap_id}")
        selected = rows[0].intervention
        selected.metadata["candidate_scores"] = [
            {"technique": row.intervention.technique, "score": row.score, "reasons": row.reasons} for row in rows
        ]
        return selected
