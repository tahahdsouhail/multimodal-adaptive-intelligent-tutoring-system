"""Typed conversion helpers around benchmark assessment records."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict

from ..domain.assessment import AssessmentItem, AssessmentPurpose
from ..domain.benchmark import BenchmarkResult


class AssessmentService:
    def __init__(self, benchmark_service: Any):
        self.benchmark_service = benchmark_service

    def item_from_dict(self, raw: Dict[str, Any]) -> AssessmentItem:
        values = dict(raw)
        purpose = values.get("purpose", AssessmentPurpose.PRACTICE)
        if not isinstance(purpose, AssessmentPurpose):
            purpose = AssessmentPurpose(str(purpose))
        values["purpose"] = purpose
        return AssessmentItem(**values)

    def result_from_dict(self, raw: Dict[str, Any]) -> BenchmarkResult:
        values = dict(raw)
        from ..domain.assessment import AssessmentResult

        values["item_results"] = [AssessmentResult(**dict(row)) for row in values.get("item_results") or []]
        return BenchmarkResult(**values)
