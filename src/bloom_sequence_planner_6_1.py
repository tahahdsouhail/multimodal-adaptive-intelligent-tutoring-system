"""
Bloom sequence planner/executor for Zeus 6.1.

This module turns the existing one-turn Bloom selector into an optional
trajectory layer: compute a personalized Bloom path, follow its current step,
advance after evidence, and replan when the path stops matching the learner.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from contracts_6_1 import BloomLevel


_BLOOM_VALUES = {level.value for level in BloomLevel}


def _coerce_bloom(value: Any) -> Optional[BloomLevel]:
    if isinstance(value, BloomLevel):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _BLOOM_VALUES:
            return BloomLevel(v)
    return None


@dataclass
class BloomSequencePlan:
    student_id: str
    concept_id: str
    sequence: List[str]
    cursor: int
    expected_gain: float
    confidence: float
    support: int
    created_ts: float
    updated_ts: float
    source: str
    start_mastery: float
    start_uncertainty: float
    start_focus: float
    failures: int = 0
    advances: int = 0
    replans: int = 0
    completed: bool = False

    def current_level(self) -> Optional[BloomLevel]:
        if self.completed or not self.sequence:
            return None
        idx = max(0, min(int(self.cursor), len(self.sequence) - 1))
        return _coerce_bloom(self.sequence[idx])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Optional["BloomSequencePlan"]:
        try:
            seq = [
                str(x).strip().lower()
                for x in list(data.get("sequence") or [])
                if _coerce_bloom(x) is not None
            ]
            if not seq:
                return None
            return cls(
                student_id=str(data.get("student_id") or "default"),
                concept_id=str(data.get("concept_id") or ""),
                sequence=seq,
                cursor=int(data.get("cursor") or 0),
                expected_gain=float(data.get("expected_gain") or 0.0),
                confidence=float(data.get("confidence") or 0.0),
                support=int(data.get("support") or 0),
                created_ts=float(data.get("created_ts") or time.time()),
                updated_ts=float(data.get("updated_ts") or time.time()),
                source=str(data.get("source") or "unknown"),
                start_mastery=float(data.get("start_mastery") or 0.0),
                start_uncertainty=float(data.get("start_uncertainty") or 0.5),
                start_focus=float(data.get("start_focus") or 0.5),
                failures=int(data.get("failures") or 0),
                advances=int(data.get("advances") or 0),
                replans=int(data.get("replans") or 0),
                completed=bool(data.get("completed") or False),
            )
        except Exception:
            return None


class BloomSequencePlanner61:
    """
    Computes a full personalized Bloom path for the current student/concept.

    The primary source is the existing BanditBloomPolicy.extract_paths method.
    If that is unavailable or too weak, a conservative mastery-based fallback is
    used so sequence mode still has deterministic behavior at cold start.
    """

    def __init__(
        self,
        *,
        horizon: int = 6,
        top_k: int = 5,
        beam: int = 16,
        min_confidence: float = 0.35,
        min_support: int = 0,
    ):
        self.horizon = max(2, min(10, int(horizon)))
        self.top_k = max(1, min(20, int(top_k)))
        self.beam = max(self.top_k, min(64, int(beam)))
        self.min_confidence = float(min_confidence)
        self.min_support = int(min_support)

    def compute_plan(
        self,
        *,
        student_id: str,
        concept_id: str,
        bloom_policy: Any,
        bloom_state: Any,
        student_profile: Any,
        mastery: float,
        uncertainty: float,
        focus: float,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> BloomSequencePlan:
        start_level = _coerce_bloom(getattr(bloom_state, "current", None)) or BloomLevel.REMEMBER
        stuck = int(getattr(bloom_state, "stuck", 0) or 0)

        paths = []
        if bloom_policy is not None and hasattr(bloom_policy, "extract_paths"):
            try:
                paths = bloom_policy.extract_paths(
                    mastery=float(mastery),
                    stuck=int(stuck),
                    start_level=start_level,
                    horizon=int(self.horizon),
                    k=int(self.top_k),
                    beam=int(self.beam),
                    concept_id=str(concept_id),
                    student_profile=student_profile,
                    concept_state=dict(concept_state or {}),
                )
            except TypeError:
                try:
                    paths = bloom_policy.extract_paths(
                        mastery=float(mastery),
                        stuck=int(stuck),
                        start_level=start_level,
                        horizon=int(self.horizon),
                        k=int(self.top_k),
                        beam=int(self.beam),
                    )
                except Exception:
                    paths = []
            except Exception:
                paths = []

        if paths:
            best = paths[0]
            seq = []
            for raw_level in list(getattr(best, "levels", []) or []):
                level = _coerce_bloom(raw_level)
                if level is not None:
                    seq.append(level.value)
            conf = float(getattr(best, "confidence", 0.0) or 0.0)
            support = int(getattr(best, "support", 0) or 0)
            gain = float(getattr(best, "expected_gain", 0.0) or 0.0)
            if seq and (conf >= self.min_confidence or support >= self.min_support):
                now = time.time()
                return BloomSequencePlan(
                    student_id=str(student_id or "default"),
                    concept_id=str(concept_id),
                    sequence=seq,
                    cursor=0,
                    expected_gain=float(gain),
                    confidence=float(conf),
                    support=int(support),
                    created_ts=now,
                    updated_ts=now,
                    source="extract_paths",
                    start_mastery=float(mastery),
                    start_uncertainty=float(uncertainty),
                    start_focus=float(focus),
                )

        seq = self._fallback_sequence(
            start_level=start_level,
            mastery=float(mastery),
            uncertainty=float(uncertainty),
            focus=float(focus),
        )
        now = time.time()
        return BloomSequencePlan(
            student_id=str(student_id or "default"),
            concept_id=str(concept_id),
            sequence=[lv.value for lv in seq],
            cursor=0,
            expected_gain=0.0,
            confidence=0.20,
            support=0,
            created_ts=now,
            updated_ts=now,
            source="fallback",
            start_mastery=float(mastery),
            start_uncertainty=float(uncertainty),
            start_focus=float(focus),
        )

    def _fallback_sequence(
        self,
        *,
        start_level: BloomLevel,
        mastery: float,
        uncertainty: float,
        focus: float,
    ) -> List[BloomLevel]:
        if focus < 0.35 or uncertainty > 0.75:
            base = [
                BloomLevel.REMEMBER,
                BloomLevel.UNDERSTAND,
                BloomLevel.APPLY,
                BloomLevel.UNDERSTAND,
                BloomLevel.APPLY,
                BloomLevel.ANALYZE,
            ]
        elif mastery < 0.35:
            base = [
                BloomLevel.REMEMBER,
                BloomLevel.UNDERSTAND,
                BloomLevel.APPLY,
                BloomLevel.APPLY,
                BloomLevel.ANALYZE,
                BloomLevel.EVALUATE,
            ]
        elif mastery < 0.70:
            base = [
                BloomLevel.UNDERSTAND,
                BloomLevel.APPLY,
                BloomLevel.APPLY,
                BloomLevel.ANALYZE,
                BloomLevel.EVALUATE,
                BloomLevel.CREATE,
            ]
        else:
            base = [
                BloomLevel.APPLY,
                BloomLevel.ANALYZE,
                BloomLevel.EVALUATE,
                BloomLevel.CREATE,
                BloomLevel.EVALUATE,
                BloomLevel.CREATE,
            ]

        if start_level in base:
            idx = base.index(start_level)
            seq = base[idx:] + base[:idx]
        else:
            seq = [start_level] + base
        return seq[: self.horizon]


class BloomSequenceExecutor61:
    """
    Advances or replans a BloomSequencePlan from observed learning evidence.
    """

    def __init__(
        self,
        *,
        pass_score: float = 0.40,
        weak_score: float = 0.20,
        max_failures: int = 2,
        max_uncertainty: float = 0.90,
    ):
        self.pass_score = float(pass_score)
        self.weak_score = float(weak_score)
        self.max_failures = int(max_failures)
        self.max_uncertainty = float(max_uncertainty)

    def should_replan(
        self,
        plan: BloomSequencePlan,
        *,
        concept_id: str,
        mastery: float,
        uncertainty: float,
        force_explain: bool,
        missing_prereq: Optional[str] = None,
    ) -> bool:
        if plan.completed:
            return True
        if str(plan.concept_id) != str(concept_id):
            return True
        if bool(force_explain):
            return False
        if missing_prereq:
            return True
        if float(uncertainty) >= float(self.max_uncertainty) and float(uncertainty) > float(plan.start_uncertainty) + 0.40:
            return True
        if int(plan.failures) >= int(self.max_failures):
            return True
        if float(plan.start_mastery) - float(mastery) >= 0.18:
            return True
        return False

    def observe_turn(
        self,
        plan: BloomSequencePlan,
        *,
        rubric_score: Optional[float],
        mastery_delta: float,
        uncertainty: float,
        missing_prereq: Optional[str] = None,
        is_assessment: bool = False,
    ) -> BloomSequencePlan:
        plan.updated_ts = time.time()

        if missing_prereq:
            plan.failures += 1
            return plan

        score = None
        if rubric_score is not None:
            try:
                score = float(rubric_score)
            except Exception:
                score = None

        strong_success = bool(score is not None and score >= self.pass_score and float(uncertainty) < 0.65)
        weak_failure = bool(score is not None and score <= self.weak_score)

        if strong_success or (is_assessment and float(mastery_delta) > 0.04):
            plan.cursor += 1
            plan.advances += 1
            plan.failures = 0
            if plan.cursor >= len(plan.sequence):
                plan.cursor = max(0, len(plan.sequence) - 1)
                plan.completed = True
            return plan

        if weak_failure or (score is None and float(mastery_delta) < -0.03):
            plan.failures += 1

        return plan
