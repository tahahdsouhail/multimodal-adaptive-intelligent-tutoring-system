"""Conservative misconception extraction from assessment evidence."""

from __future__ import annotations

from typing import Dict, Iterable, List

from ..domain.assessment import AssessmentResult


class MisconceptionDetector:
    def detect(self, results: Iterable[AssessmentResult]) -> Dict[str, List[str]]:
        output: Dict[str, List[str]] = {}
        for result in results:
            if result.score < 0.5 or result.misconceptions:
                output.setdefault(result.concept_id, []).extend(result.misconceptions or ["low demonstrated performance"])
        return output
