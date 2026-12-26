"""Baseline and matched post-intervention assessment service."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Dict, Iterable, List
from uuid import uuid4

from ..domain.assessment import AssessmentItem, AssessmentPurpose, AssessmentResult
from ..domain.benchmark import BenchmarkReport, BenchmarkResult
from ..domain.concept_graph import ConceptGraph
from ..domain.learning_target import LearningObjective, LearningTarget
from ..learning.difficulty_matching import difficulty_from_score


class BenchmarkService:
    def __init__(self, pass_threshold: float = 0.70):
        self.pass_threshold = max(0.0, min(1.0, float(pass_threshold)))

    def build_baseline(self, target: LearningTarget, graph: ConceptGraph, items_per_objective: int = 2) -> BenchmarkReport:
        items: List[AssessmentItem] = []
        for objective in target.objectives:
            concept_ids = objective.concept_ids or self._fallback_concepts(graph, target)
            for index in range(max(1, int(items_per_objective))):
                concept_id = concept_ids[index % len(concept_ids)] if concept_ids else f"objective:{objective.objective_id}"
                concept = graph.get(concept_id)
                title = concept.title if concept else objective.description
                expected = concept.description if concept and concept.description else objective.description
                prompt = f"Explain one important idea about {title} and why it matters."
                items.append(self._item(objective, concept_id, prompt, expected, 0.35 + index * 0.08, AssessmentPurpose.BENCHMARK, index))
        return BenchmarkReport(target_id=target.target_id, items=items)

    def build_matched_post_item(self, pre_item: AssessmentItem, *, intervention_id: str, target_bloom: int | None = None) -> AssessmentItem:
        return AssessmentItem(
            item_id=f"post_{uuid4().hex[:12]}",
            objective_id=pre_item.objective_id,
            concept_id=pre_item.concept_id,
            prompt=f"Using a different example, explain the central idea tested by: {pre_item.prompt}",
            expected_answer=pre_item.expected_answer,
            difficulty=pre_item.difficulty,
            bloom_level=pre_item.bloom_level if target_bloom is None else target_bloom,
            purpose=AssessmentPurpose.POST_INTERVENTION,
            rubric_points=list(pre_item.rubric_points),
            alternative_answers=list(pre_item.alternative_answers),
            source_ids=list(pre_item.source_ids),
            pairing_key=f"{pre_item.item_id}:{intervention_id}",
        )

    def grade(self, item: AssessmentItem, response: str, *, duration_seconds: float = 0.0) -> AssessmentResult:
        response = " ".join(str(response or "").split()).strip()
        expected_tokens = self._tokens(item.expected_answer)
        response_tokens = self._tokens(response)
        overlap = len(expected_tokens & response_tokens) / max(1, len(expected_tokens))
        exact = response.lower() == item.expected_answer.lower().strip()
        score = 1.0 if exact else min(1.0, overlap + (0.20 if len(response_tokens) >= 8 else 0.0))
        matched = [point for point in item.rubric_points if self._tokens(point) & response_tokens]
        missing = [point for point in item.rubric_points if point not in matched]
        passed = score >= self.pass_threshold
        misconceptions = [] if score >= 0.5 else ["response does not yet demonstrate the required concept"]
        evidence_id = f"assessment_{uuid4().hex[:12]}"
        return AssessmentResult(
            item_id=item.item_id,
            objective_id=item.objective_id,
            concept_id=item.concept_id,
            score=score,
            passed=passed,
            confidence=min(1.0, 0.55 + len(response_tokens) / 40.0),
            matched_points=matched,
            missing_points=missing,
            misconceptions=misconceptions,
            response_text=response,
            duration_seconds=duration_seconds,
            evidence_id=evidence_id,
        )

    def summarize_baseline(self, target: LearningTarget, items: Iterable[AssessmentItem], results: Iterable[AssessmentResult]) -> BenchmarkResult:
        result_rows = list(results)
        by_objective: Dict[str, List[float]] = {}
        by_concept: Dict[str, List[float]] = {}
        misconceptions: Dict[str, List[str]] = {}
        for result in result_rows:
            by_objective.setdefault(result.objective_id, []).append(result.score)
            by_concept.setdefault(result.concept_id, []).append(result.score)
            if result.misconceptions:
                misconceptions.setdefault(result.concept_id, []).extend(result.misconceptions)
        return BenchmarkResult(
            target_id=target.target_id,
            item_results=result_rows,
            objective_scores={key: sum(values) / len(values) for key, values in by_objective.items()},
            concept_scores={key: sum(values) / len(values) for key, values in by_concept.items()},
            misconceptions=misconceptions,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _item(objective: LearningObjective, concept_id: str, prompt: str, expected: str, difficulty: float, purpose: AssessmentPurpose, index: int) -> AssessmentItem:
        return AssessmentItem(
            item_id=f"{purpose.value}_{objective.objective_id}_{index}",
            objective_id=objective.objective_id,
            concept_id=concept_id,
            prompt=prompt,
            expected_answer=expected,
            difficulty=difficulty,
            bloom_level=objective.target_bloom,
            purpose=purpose,
            rubric_points=["defines or identifies the central idea", "explains why the idea matters"],
            pairing_key=f"{objective.objective_id}:{concept_id}:{index}",
        )

    @staticmethod
    def _fallback_concepts(graph: ConceptGraph, target: LearningTarget) -> List[str]:
        return list(graph.concepts)[: max(1, len(target.objectives))]

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {item for item in re.findall(r"[a-z0-9]{3,}", text.lower()) if item not in {"the", "and", "about", "what", "this", "that"}}
