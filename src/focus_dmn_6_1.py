"""
My DMN "rest mode" helper  




uses only signals already present in the runtime
"""

from __future__ import annotations

import time
import os
from typing import Any, Dict


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


class FocusDMN61:
    def __init__(
        self,
        *,
        work_block_sec: int | None = None,
        ultradian_sec: int | None = None,
        session_limit_sec: int | None = None,
        min_break_sec: int | None = None,
        max_break_sec: int | None = None,
    ):
        try:
            work_block_default = int(os.environ.get("THRONGLET_DMN_WORK_BLOCK_SEC", str(60 * 60)))
        except Exception:
            work_block_default = 60 * 60
        try:
            ultradian_default = int(os.environ.get("THRONGLET_DMN_ULTRADIAN_SEC", str(60 * 60)))
        except Exception:
            ultradian_default = 60 * 60
        try:
            session_limit_default = int(os.environ.get("THRONGLET_DMN_SESSION_LIMIT_SEC", str(3 * 60 * 60)))
        except Exception:
            session_limit_default = 3 * 60 * 60
        try:
            min_break_default = int(os.environ.get("THRONGLET_DMN_MIN_BREAK_SEC", str(3 * 60)))
        except Exception:
            min_break_default = 3 * 60
        try:
            max_break_default = int(os.environ.get("THRONGLET_DMN_MAX_BREAK_SEC", str(10 * 60)))
        except Exception:
            max_break_default = 10 * 60

        now = time.time()
        self.session_start_ts = now
        self.last_break_ts = now
        self.last_update_ts = now
        self.focus_score_ema = 1.0
        self.fatigue_ema = 0.0
        self.last_user_latency_ema = 1.5
        self.last_stuck_ema = 0.0

        self.work_block_sec = int(work_block_sec if work_block_sec is not None else work_block_default)
        self.ultradian_sec = int(ultradian_sec if ultradian_sec is not None else ultradian_default)
        self.session_limit_sec = int(session_limit_sec if session_limit_sec is not None else session_limit_default)
        self.min_break_sec = int(min_break_sec if min_break_sec is not None else min_break_default)
        self.max_break_sec = int(max_break_sec if max_break_sec is not None else max_break_default)

    def _ema(self, prev: float, new: float, decay: float = 0.85) -> float:
        return decay * float(prev) + (1.0 - decay) * float(new)

    def update(self, context: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        idle_time = now - getattr(self, "last_update_ts", now)
        self.last_update_ts = now
        if idle_time > max(600, self.min_break_sec):
            self.last_break_ts = now
            self.fatigue_ema = 0.0
            self.focus_score_ema = 1.0

        time_elapsed = float(context.get("time_elapsed_sec", 0.0) or 0.0)
        work_elapsed = max(0.0, now - float(self.last_break_ts))
        latency_ema = context.get("latency_ema")
        latency_sec = context.get("latency_sec")
        if latency_ema is None:
            latency_ema = latency_sec
        if latency_ema is None:
            latency_ema = self.last_user_latency_ema
        try:
            latency_ema = float(latency_ema)
        except Exception:
            latency_ema = self.last_user_latency_ema

        stuck_score = context.get("stuck_score")
        if stuck_score is None:
            last_reward = context.get("last_reward_components") or {}
            stuck_score = last_reward.get("stuck", 0.0)
        try:
            stuck_score = float(stuck_score or 0.0)
        except Exception:
            stuck_score = 0.0

        reward_trend = context.get("reward_trend", 0.0) or 0.0
        try:
            reward_trend = float(reward_trend)
        except Exception:
            reward_trend = 0.0

        fatigue_time = _clamp01(work_elapsed / max(1.0, float(self.work_block_sec)))
        if work_elapsed > self.ultradian_sec:
            fatigue_time = _clamp01(fatigue_time + 0.15)

        fatigue_latency = _clamp01(latency_ema / 5.0)
        fatigue_stuck = _clamp01(stuck_score)
        fatigue_trend = _clamp01(max(0.0, -reward_trend))

        fatigue = _clamp01(
            0.38 * fatigue_time
            + 0.22 * fatigue_latency
            + 0.22 * fatigue_stuck
            + 0.18 * fatigue_trend
        )
        focus_score = _clamp01(1.0 - fatigue)

        self.last_user_latency_ema = self._ema(self.last_user_latency_ema, latency_ema)
        self.last_stuck_ema = self._ema(self.last_stuck_ema, fatigue_stuck)
        self.fatigue_ema = self._ema(self.fatigue_ema, fatigue)
        self.focus_score_ema = self._ema(self.focus_score_ema, focus_score)

        since_break = now - float(self.last_break_ts)
        need_break = False
        reason = "ok"
        if since_break >= self.min_break_sec:
            if self.fatigue_ema >= 0.58 or self.focus_score_ema < 0.35:
                need_break = True
                reason = "tired"

        session_max_reached = bool(work_elapsed >= max(1, int(self.session_limit_sec)))
        if session_max_reached:
            reason = "session_cap"

        suggested = int(max(self.min_break_sec, min(self.max_break_sec, 5 * 60)))
        phase = "PAUSED" if session_max_reached else ("REST" if need_break else "WORK")

        return {
            "focus_score": float(self.focus_score_ema),
            "fatigue_score": float(self.fatigue_ema),
            "need_break": bool(need_break),
            "session_max_reached": bool(session_max_reached),
            "suggested_break_sec": int(suggested),
            "reason": str(reason),
            "work_elapsed_sec": float(work_elapsed),
            "time_elapsed_sec": float(time_elapsed),
            "session_limit_sec": int(self.session_limit_sec),
            "phase": phase,
        }
