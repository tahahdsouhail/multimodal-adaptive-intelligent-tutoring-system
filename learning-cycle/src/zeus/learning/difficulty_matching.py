"""Difficulty matching for comparable pre/post assessment items."""

from __future__ import annotations


def difficulty_distance(left: float, right: float) -> float:
    return abs(max(0.0, min(1.0, float(left))) - max(0.0, min(1.0, float(right))))


def match_difficulty(pre_difficulty: float, candidate_difficulty: float, tolerance: float = 0.12) -> bool:
    return difficulty_distance(pre_difficulty, candidate_difficulty) <= max(0.0, float(tolerance))


def difficulty_from_score(score: float, bloom_level: int) -> float:
    """Estimate an item difficulty for synthetic items when no calibration exists."""
    score = max(0.0, min(1.0, float(score)))
    bloom = max(0, min(5, int(bloom_level))) / 5.0
    return max(0.0, min(1.0, 0.65 * (1.0 - score) + 0.35 * bloom))
