"""
reward_6_1.py
RewardComputer61: compute bounded reward only on checkpoint events.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


class RewardComputer61:
    def __init__(self, checkpoint_every: int = 4):
        self.checkpoint_every = int(checkpoint_every)
        self._last_rubric_score: Optional[float] = None
        self._last_mastery: Optional[float] = None
        self._last_correct_ts: Optional[float] = None
        self._last_action_name: str = ""
        self._repeat_action_streak: int = 0
        self._explain_streak: int = 0
        self.checkpoint_pass_threshold = max(
            0.50,
            min(0.95, float(0.80)),
        )
        self.repeat_penalty_unit = 0.03
        self.explain_penalty_unit = 0.025

    def is_checkpoint(
        self,
        *,
        step_in_episode: int,
        pending_assessment: bool,
        rubric_result: Optional[Dict[str, Any]],
    ) -> bool:
        if rubric_result is not None:
            return True
        if pending_assessment:
            return False
        return (int(step_in_episode) + 1) % max(1, self.checkpoint_every) == 0

    def compute(
        self,
        *,
        step_in_episode: int,
        mastery: float,
        rubric_score: Optional[float],
        stuck_score: float,
        time_elapsed_sec: float,
        difficulty: Dict[str, Any],
        checkpoint_type: str,
        action_name: str = "",
        human_feedback: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        action = str(action_name or "").strip().upper()
        if action:
            if action == self._last_action_name:
                self._repeat_action_streak += 1
            else:
                self._repeat_action_streak = 1
            self._last_action_name = action
        else:
            self._repeat_action_streak = 0
        if action in {"EXPLAIN_SIMPLE", "EXPLAIN_ANALOGY", "SUMMARIZE_KEYPOINTS"}:
            self._explain_streak += 1
        else:
            self._explain_streak = 0

        delta_rubric = 0.0
        if rubric_score is not None:
            prev = self._last_rubric_score if self._last_rubric_score is not None else rubric_score
            delta_rubric = float(rubric_score - prev)
            self._last_rubric_score = rubric_score

        delta_mastery = 0.0
        if self._last_mastery is not None:
            delta_mastery = float(mastery - self._last_mastery)
        self._last_mastery = float(mastery)

        stuck_penalty = max(0.0, min(1.0, float(stuck_score)))

        if rubric_score is not None and rubric_score >= 0.5:
            self._last_correct_ts = now
        if self._last_correct_ts is None:
            ttc_penalty = 0.5
        else:
            ttc_penalty = max(0.0, min(1.0, (now - self._last_correct_ts) / 600.0))

        is_assessment = str(checkpoint_type or "").strip().lower() == "assessment"
        passed_checkpoint = bool(
            rubric_score is not None and float(rubric_score) >= float(self.checkpoint_pass_threshold)
        )
        checkpoint_bonus = 0.0
        if is_assessment and rubric_score is not None:
            if passed_checkpoint:
                checkpoint_bonus = 0.30
            elif float(rubric_score) >= 0.50:
                checkpoint_bonus = 0.15

        repeat_penalty = float(self.repeat_penalty_unit) * float(max(0, self._repeat_action_streak - 2))
        repeat_penalty = max(0.0, min(0.16, repeat_penalty))
        explain_penalty = float(self.explain_penalty_unit) * float(max(0, self._explain_streak - 3))
        explain_penalty = max(0.0, min(0.14, explain_penalty))

        r_total = _clamp(
            0.30 * _clamp(delta_rubric)
            + 0.45 * _clamp(delta_mastery)
            + float(checkpoint_bonus)
            - 0.10 * stuck_penalty
            - 0.08 * ttc_penalty
            - float(repeat_penalty)
            - float(explain_penalty),
            -1.0,
            1.0,
        )
        reward_human = 0.0
        if human_feedback is not None:
            hf = float(human_feedback)
            if 0.0 <= hf <= 1.0:
                reward_human = max(-0.5, min(0.5, hf - 0.5))
            else:
                reward_human = max(-0.5, min(0.5, hf))
            r_total = _clamp(r_total + reward_human, -1.0, 1.0)

        return {
            "r_total": r_total,
            "delta_rubric": _clamp(delta_rubric),
            "delta_mastery": _clamp(delta_mastery),
            "stuck_penalty": float(stuck_penalty),
            "ttc_penalty": float(ttc_penalty),
            "checkpoint_bonus": float(checkpoint_bonus),
            "checkpoint_passed": bool(passed_checkpoint),
            "checkpoint_pass_threshold": float(self.checkpoint_pass_threshold),
            "repeat_penalty": float(repeat_penalty),
            "repeat_streak": int(self._repeat_action_streak),
            "explain_penalty": float(explain_penalty),
            "explain_streak": int(self._explain_streak),
            "action_name": str(action),
            "reward_human": reward_human,
            "difficulty_proxies": {
                "prereq_count": difficulty.get("prereq_count", 0.0),
                "evidence_count": difficulty.get("evidence_count", 0.0),
                "concept_depth": difficulty.get("concept_depth", 0.0),
            },
            "checkpoint_type": str(checkpoint_type),
            "timestamp": float(time_elapsed_sec),
        }
