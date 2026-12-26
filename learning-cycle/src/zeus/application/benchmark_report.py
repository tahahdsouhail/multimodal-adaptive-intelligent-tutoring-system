"""Human-readable benchmark report generation."""

from __future__ import annotations

from typing import Any, Dict

from ..domain.benchmark import BenchmarkResult


class BenchmarkReportBuilder:
    def build(self, result: BenchmarkResult) -> Dict[str, Any]:
        return {
            "target_id": result.target_id,
            "objective_scores": dict(result.objective_scores),
            "concept_scores": dict(result.concept_scores),
            "misconceptions": dict(result.misconceptions),
            "assessment_count": len(result.item_results),
            "overall_score": (sum(row.score for row in result.item_results) / len(result.item_results)) if result.item_results else 0.0,
            "status": "complete" if result.item_results else "empty",
        }
