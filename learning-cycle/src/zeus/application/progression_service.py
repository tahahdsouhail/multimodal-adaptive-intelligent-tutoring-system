"""Progression, mastery, review, and Bloom updates."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

from ..domain.assessment import AssessmentResult
from ..domain.intervention import InterventionOutcome
from ..domain.progression import ConceptProgress, ProgressionPlan
from ..domain.learning_target import LearningTarget
from ..learning.knowledge_tracing import BayesianKnowledgeTracer
from ..learning.spaced_repetition import SpacedRepetitionScheduler


class ProgressionService:
    def __init__(self, tracer: BayesianKnowledgeTracer | None = None, scheduler: SpacedRepetitionScheduler | None = None):
        self.tracer = tracer or BayesianKnowledgeTracer()
        self.scheduler = scheduler or SpacedRepetitionScheduler()
        self.progress: Dict[str, ConceptProgress] = {}

    def apply_assessment(self, result: AssessmentResult) -> ConceptProgress:
        state = self.tracer.observe(result.concept_id, result.score, confidence=result.confidence)
        progress = self.progress.setdefault(result.concept_id, ConceptProgress(result.concept_id))
        progress.mastery = state.p_mastery
        progress.uncertainty = state.uncertainty
        progress.assessments += 1
        progress.exposures = state.exposures
        progress.last_score = result.score
        progress.current_bloom = max(progress.current_bloom, min(5, int(round(result.score * 5))))
        self.scheduler.add(f"review:{result.concept_id}", result.concept_id)
        return progress

    def apply_intervention_outcome(self, outcome: InterventionOutcome) -> ConceptProgress:
        concept_id = outcome.concept_id or outcome.gap_id
        progress = self.progress.setdefault(concept_id, ConceptProgress(concept_id))
        progress.intervention_lifts.append(outcome.adjusted_lift)
        return progress

    def plan(self, target: LearningTarget) -> ProgressionPlan:
        concept_ids = []
        for objective in target.objectives:
            concept_ids.extend(objective.concept_ids)
        unique = list(dict.fromkeys(concept_ids))
        due = [item.concept_id for item in self.scheduler.due()]
        rationale = ["prerequisites and target objective order"]
        if due:
            rationale.append("due spaced reviews are prioritized")
        ordered = list(dict.fromkeys(due + unique))
        return ProgressionPlan(target.target_id, ordered, 0, due, rationale)
