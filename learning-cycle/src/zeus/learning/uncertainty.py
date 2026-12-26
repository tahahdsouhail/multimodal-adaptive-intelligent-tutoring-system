"""Small utilities for combining evidence uncertainty."""

from __future__ import annotations

from typing import Iterable


def combine_uncertainty(values: Iterable[float], *, evidence_count: int = 0) -> float:
    rows = [max(0.0, min(1.0, float(value))) for value in values]
    if not rows:
        return 1.0
    base = sum(rows) / len(rows)
    evidence_bonus = min(0.35, max(0, int(evidence_count)) * 0.035)
    return max(0.0, min(1.0, base - evidence_bonus))


def confidence_from_count(count: int, variance: float = 0.0) -> float:
    return max(0.0, min(1.0, (1.0 - min(1.0, float(variance))) * min(1.0, int(count) / 10.0)))
