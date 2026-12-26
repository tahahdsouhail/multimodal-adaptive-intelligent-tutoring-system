"""Evidence-backed cognitive-profile estimation."""

from __future__ import annotations

from typing import Dict, Iterable

from ..domain.assessment import AssessmentResult
from ..domain.learner_profile import LearnerProfile


class CognitiveProfileEstimator:
    """Estimates narrow task behaviors, never global intelligence labels."""

    def update_from_results(self, profile: LearnerProfile, results: Iterable[AssessmentResult]) -> Dict[str, float]:
        rows = list(results)
        if not rows:
            return {}
        mean = sum(row.score for row in rows) / len(rows)
        consistency = 1.0 - min(1.0, self._variance([row.score for row in rows]) * 4.0)
        profile.cognitive.preferences["observed_consistency"] = consistency
        profile.cognitive.confidence = min(1.0, profile.cognitive.confidence * 0.7 + 0.3 * min(1.0, len(rows) / 5.0))
        concept_scores: Dict[str, list[float]] = {}
        for row in rows:
            concept_scores.setdefault(row.concept_id, []).append(row.score)
        for concept_id, scores in concept_scores.items():
            score = sum(scores) / len(scores)
            if score >= 0.8:
                profile.cognitive.strengths[concept_id] = score
            elif score < 0.5:
                profile.cognitive.weaknesses[concept_id] = 1.0 - score
            profile.cognitive.evidence_ids.extend(item.evidence_id for item in rows if item.concept_id == concept_id and item.evidence_id not in profile.cognitive.evidence_ids)
        profile.touch()
        return {"mean_score": mean, "consistency": consistency, "confidence": profile.cognitive.confidence}

    @staticmethod
    def _variance(values: list[float]) -> float:
        mean = sum(values) / max(1, len(values))
        return sum((value - mean) ** 2 for value in values) / max(1, len(values))
