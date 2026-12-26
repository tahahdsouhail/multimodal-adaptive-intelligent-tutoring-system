"""Transforms baseline evidence into explicit, ranked knowledge gaps."""

from __future__ import annotations

from typing import Dict, List
from uuid import uuid4

from ..domain.benchmark import BenchmarkResult
from ..domain.concept_graph import ConceptGraph
from ..domain.knowledge_gap import GapType, KnowledgeGap
from ..domain.learning_target import LearningTarget
from ..domain.learner_profile import LearnerProfile


class GapAnalysisService:
    def analyze(self, target: LearningTarget, benchmark: BenchmarkResult, graph: ConceptGraph, profile: LearnerProfile) -> List[KnowledgeGap]:
        gaps: List[KnowledgeGap] = []
        objective_by_id = {item.objective_id: item for item in target.objectives}
        for objective_id, objective in objective_by_id.items():
            score = benchmark.objective_scores.get(objective_id, 0.0)
            concept_ids = objective.concept_ids or [key for key in benchmark.concept_scores if key]
            for concept_id in concept_ids:
                concept_score = benchmark.concept_scores.get(concept_id, score)
                concept = graph.get(concept_id)
                prerequisites = list(concept.prerequisites if concept else [])
                missing_prereqs = [item for item in prerequisites if benchmark.concept_scores.get(item, profile.demonstrated.mastery_by_concept.get(item, 0.0)) < objective.success_threshold]
                misconception = bool(benchmark.misconceptions.get(concept_id))
                if misconception:
                    gap_type = GapType.MISCONCEPTION
                elif missing_prereqs:
                    gap_type = GapType.MISSING_FOUNDATION
                elif concept_score < objective.success_threshold:
                    gap_type = GapType.FLUENCY if concept_score >= 0.45 else GapType.MISSING_FOUNDATION
                else:
                    continue
                severity = max(0.0, min(1.0, objective.success_threshold - concept_score + 0.35 * len(missing_prereqs)))
                recommendations = self._recommendations(gap_type, profile, concept_score)
                gaps.append(
                    KnowledgeGap(
                        gap_id=f"gap_{uuid4().hex[:12]}",
                        objective_id=objective_id,
                        concept_id=concept_id,
                        gap_type=gap_type,
                        severity=severity,
                        confidence=0.75 if benchmark.item_results else 0.35,
                        evidence_ids=[row.evidence_id for row in benchmark.item_results if row.concept_id == concept_id],
                        blocking_prerequisites=missing_prereqs,
                        recommended_intervention_types=recommendations,
                        explanation=f"Baseline evidence for {concept_id} is {concept_score:.2f}; target threshold is {objective.success_threshold:.2f}.",
                    )
                )
        gaps.sort(key=lambda item: (item.severity, item.confidence), reverse=True)
        return gaps

    @staticmethod
    def _recommendations(gap_type: GapType, profile: LearnerProfile, score: float) -> List[str]:
        recommendations = {
            GapType.MISCONCEPTION: ["contrastive_explanation", "worked_example", "teach_back"],
            GapType.MISSING_FOUNDATION: ["prerequisite_refresher", "simple_explanation", "worked_example"],
            GapType.FLUENCY: ["retrieval_practice", "faded_example", "guided_practice"],
            GapType.TRANSFER: ["analogy", "varied_application", "comparison"],
            GapType.RETENTION: ["spaced_recall", "retrieval_practice"],
        }[gap_type]
        interests = {item.lower() for item in profile.perceived.interests}
        if interests and score < 0.5:
            recommendations = ["interest_link"] + recommendations
        return recommendations
