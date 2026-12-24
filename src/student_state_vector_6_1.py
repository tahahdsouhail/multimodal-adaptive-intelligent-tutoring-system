"""
student_state_vector_6_1.py
Builds a compact state vector from available 6.1 runtime signals.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from contracts_6_1 import BloomLevel


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _bloom_to_float(bloom: Any) -> float:
    if isinstance(bloom, BloomLevel):
        return float(list(BloomLevel).index(bloom)) / max(1, len(BloomLevel) - 1)
    if isinstance(bloom, str):
        try:
            return float(list(BloomLevel).index(BloomLevel(bloom))) / max(1, len(BloomLevel) - 1)
        except Exception:
            return 0.0
    return 0.0


def build_state_vector(controller: Any, concept_id: str) -> Tuple[List[float], Dict[str, float]]:
    env = getattr(controller, "env", None)
    profile = getattr(controller, "profile", None)
    mastery = 0.0
    stuck = 0.0
    if env is not None:
        try:
            mastery = float(getattr(env, "mastery_snapshot", {}).get(concept_id, 0.0))
        except Exception:
            mastery = 0.0
        try:
            stuck = float((getattr(env, "last_reward_components", {}) or {}).get("stuck", 0.0))
        except Exception:
            stuck = 0.0
    focus_score = 1.0
    need_break = 0.0
    if hasattr(controller, "last_focus_report"):
        fr = controller.last_focus_report or {}
        try:
            focus_score = float(fr.get("focus_score", 1.0))
        except Exception:
            focus_score = 1.0
        need_break = 1.0 if fr.get("need_break") else 0.0
    rubric = 0.0
    if getattr(controller, "last_rubric_score", None) is not None:
        rubric = float(controller.last_rubric_score or 0.0)
    reward_ema = float(getattr(controller, "_reward_ema", 0.0) or 0.0)
    reward_trend = 0.0
    if getattr(controller, "_last_reward_total", None) is not None:
        reward_trend = float(getattr(controller, "_last_reward_total") or 0.0)
    bloom_level = 0.0
    try:
        st = controller._bloom_state(concept_id)
        bloom_level = _bloom_to_float(getattr(st, "current", None))
    except Exception:
        bloom_level = 0.0
    prereq_count = 0.0
    evidence_count = 0.0
    concept_depth = 0.0
    try:
        kg_ctx = controller.kg_provider.get_context(
            concept_id=concept_id,
            bloom_target=None,
            student_profile=profile,
            last_student_text="",
            k_evidence=5,
            k_prereqs=5,
            k_neighbors=5,
        )
        prereq_count = float(len(getattr(kg_ctx, "prereqs", []) or []))
        evidence_count = float(len(getattr(kg_ctx, "evidence", []) or []))
        concept_depth = float(len(getattr(kg_ctx, "neighbors", []) or []))
    except Exception:
        pass
    vec = [
        _clamp01(mastery),
        _clamp01(stuck),
        _clamp01(1.0 - focus_score),
        _clamp01(need_break),
        _clamp01(rubric),
        _clamp01(reward_ema),
        _clamp01(reward_trend),
        _clamp01(bloom_level),
        _clamp01(prereq_count / 10.0),
        _clamp01(evidence_count / 10.0),
        _clamp01(concept_depth / 10.0),
    ]
    meta = {
        "mastery": _clamp01(mastery),
        "stuck": _clamp01(stuck),
        "focus": _clamp01(focus_score),
        "need_break": _clamp01(need_break),
        "rubric": _clamp01(rubric),
        "reward_ema": _clamp01(reward_ema),
        "reward_trend": _clamp01(reward_trend),
        "bloom_level": _clamp01(bloom_level),
        "prereq_count": prereq_count,
        "evidence_count": evidence_count,
        "concept_depth": concept_depth,
    }
    return vec, meta
