"""Question generation separated from benchmark orchestration."""

from __future__ import annotations

from typing import List

from ..domain.assessment import AssessmentItem, AssessmentPurpose
from ..domain.concept_graph import ConceptGraph
from ..domain.learning_target import LearningObjective
from .benchmark_service import BenchmarkService


class BenchmarkQuestionBank:
    def __init__(self, benchmark_service: BenchmarkService | None = None):
        self.benchmark_service = benchmark_service or BenchmarkService()

    def questions_for(self, objective: LearningObjective, graph: ConceptGraph, count: int = 2) -> List[AssessmentItem]:
        concept_ids = objective.concept_ids or list(graph.concepts)[:1]
        items: List[AssessmentItem] = []
        for index in range(max(1, count)):
            concept_id = concept_ids[index % len(concept_ids)] if concept_ids else objective.objective_id
            concept = graph.get(concept_id)
            title = concept.title if concept else objective.description
            expected = concept.description if concept else objective.description
            items.append(self.benchmark_service._item(objective, concept_id, f"Explain one important idea about {title} and why it matters.", expected, 0.35 + index * 0.08, AssessmentPurpose.BENCHMARK, index))
        return items
