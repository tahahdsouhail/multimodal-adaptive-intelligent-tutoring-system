from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _safe_id(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return "default"
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:64]


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _ema(prev: float, x: float, alpha: float = 0.18) -> float:
    return float(prev) * (1.0 - float(alpha)) + float(alpha) * float(x)


@dataclass
class GoalState:
    goal_id: str
    description: str
    priority: float = 0.5
    target_metric: str = ""
    target_value: float = 0.0
    current_value: float = 0.0
    status: str = "active"
    conflicts: List[str] = field(default_factory=list)
    updated_ts: float = field(default_factory=time.time)


@dataclass
class CalibrationState:
    n: int = 0
    mae_sum: float = 0.0
    brier_sum: float = 0.0
    last_confidence: float = 0.5
    last_outcome: float = 0.5


@dataclass
class AutonomyDecision:
    ts: float
    turn_id: int
    mode: str
    policy: str
    action: str
    utility: float
    uncertainty: float
    rationale: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)


class AutonomyCore61:
    """
    Persistent autonomy layer:
    - goal system (priorities, utility, conflict signals)
    - uncertainty calibration tracker
    - online decision policy updates from turn outcomes
    """

    def __init__(self, *, base_dir: str = "profiles", profile_id: str = "default"):
        self.base_dir = base_dir
        self.profile_id = _safe_id(profile_id)
        self.turn_id = 0
        self.goals: Dict[str, GoalState] = {}
        self.calibration = CalibrationState()
        self.policy_weights: Dict[str, float] = {
            "reasoning": 1.0,
            "memory": 1.0,
            "retrieval": 1.0,
            "tooling": 1.0,
            "clarify": 1.0,
        }
        self.last_decision: Optional[AutonomyDecision] = None
        self.history: List[AutonomyDecision] = []
        self._dirty_ops = 0
        self._last_save_ts = time.time()
        try:
            self._save_every_ops = max(1, int(os.environ.get("ZEUS_AUTONOMY_SAVE_EVERY_OPS", "6")))
        except Exception:
            self._save_every_ops = 6
        try:
            self._save_every_sec = max(1.0, float(os.environ.get("ZEUS_AUTONOMY_SAVE_EVERY_SEC", "8")))
        except Exception:
            self._save_every_sec = 8.0
        self._load()
        self._ensure_defaults()

    def _path(self) -> str:
        os.makedirs(self.base_dir, exist_ok=True)
        return os.path.join(self.base_dir, f"{self.profile_id}.autonomy.json")

    def _ensure_defaults(self) -> None:
        defaults = [
            GoalState("accuracy", "Maximize answer correctness", priority=0.95, target_metric="quality", target_value=0.85),
            GoalState("coherence", "Maintain coherent multi-turn reasoning", priority=0.82, target_metric="focus", target_value=0.65),
            GoalState("efficiency", "Keep response effort proportional", priority=0.55, target_metric="latency", target_value=2.5),
            GoalState("learning", "Improve policy from outcomes", priority=0.72, target_metric="reward", target_value=0.30),
        ]
        for g in defaults:
            if g.goal_id not in self.goals:
                self.goals[g.goal_id] = g

    def set_profile_id(self, profile_id: str) -> None:
        self.profile_id = _safe_id(profile_id)
        self.turn_id = 0
        self.goals = {}
        self.calibration = CalibrationState()
        self.policy_weights = {
            "reasoning": 1.0,
            "memory": 1.0,
            "retrieval": 1.0,
            "tooling": 1.0,
            "clarify": 1.0,
        }
        self.last_decision = None
        self.history = []
        self._dirty_ops = 0
        self._last_save_ts = time.time()
        self._load()
        self._ensure_defaults()

    def _mark_dirty(self, *, force: bool = False) -> None:
        self._dirty_ops += 1
        now = time.time()
        if (not force) and self._dirty_ops < self._save_every_ops and (now - self._last_save_ts) < self._save_every_sec:
            return
        try:
            self._save()
        except Exception:
            return
        self._dirty_ops = 0
        self._last_save_ts = now

    def flush(self) -> None:
        self._mark_dirty(force=True)

    def _load(self) -> None:
        p = self._path()
        if not os.path.exists(p):
            return
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.turn_id = int(data.get("turn_id") or 0)
            self.policy_weights = dict(data.get("policy_weights") or self.policy_weights)
            c = dict(data.get("calibration") or {})
            self.calibration = CalibrationState(
                n=int(c.get("n") or 0),
                mae_sum=float(c.get("mae_sum") or 0.0),
                brier_sum=float(c.get("brier_sum") or 0.0),
                last_confidence=float(c.get("last_confidence") or 0.5),
                last_outcome=float(c.get("last_outcome") or 0.5),
            )
            goals: Dict[str, GoalState] = {}
            for row in (data.get("goals") or []):
                if not isinstance(row, dict):
                    continue
                gid = str(row.get("goal_id") or "").strip()
                if not gid:
                    continue
                goals[gid] = GoalState(
                    goal_id=gid,
                    description=str(row.get("description") or ""),
                    priority=float(row.get("priority") or 0.5),
                    target_metric=str(row.get("target_metric") or ""),
                    target_value=float(row.get("target_value") or 0.0),
                    current_value=float(row.get("current_value") or 0.0),
                    status=str(row.get("status") or "active"),
                    conflicts=list(row.get("conflicts") or []),
                    updated_ts=float(row.get("updated_ts") or time.time()),
                )
            self.goals = goals
            hist: List[AutonomyDecision] = []
            for row in (data.get("history") or []):
                if not isinstance(row, dict):
                    continue
                hist.append(
                    AutonomyDecision(
                        ts=float(row.get("ts") or time.time()),
                        turn_id=int(row.get("turn_id") or 0),
                        mode=str(row.get("mode") or "chat"),
                        policy=str(row.get("policy") or "reasoning"),
                        action=str(row.get("action") or "respond"),
                        utility=float(row.get("utility") or 0.0),
                        uncertainty=float(row.get("uncertainty") or 0.5),
                        rationale=list(row.get("rationale") or []),
                        evidence=dict(row.get("evidence") or {}),
                    )
                )
            self.history = hist[-120:]
            if self.history:
                self.last_decision = self.history[-1]
            self._last_save_ts = time.time()
        except Exception:
            self._last_save_ts = time.time()

    def _save(self) -> None:
        payload = {
            "profile_id": self.profile_id,
            "turn_id": self.turn_id,
            "updated_at": time.time(),
            "goals": [asdict(g) for g in self.goals.values()],
            "policy_weights": dict(self.policy_weights),
            "calibration": asdict(self.calibration),
            "history": [asdict(h) for h in self.history[-120:]],
        }
        with open(self._path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _detect_conflicts(self, metrics: Dict[str, float]) -> List[str]:
        out: List[str] = []
        latency = float(metrics.get("latency_sec", 0.0) or 0.0)
        quality = float(metrics.get("quality", 0.0) or 0.0)
        reward = float(metrics.get("reward", 0.0) or 0.0)
        if latency > 6.0 and quality < 0.55:
            out.append("efficiency_vs_accuracy")
        if reward < -0.15:
            out.append("learning_underperforming")
        return out

    def _goal_utility(self, metrics: Dict[str, float], conflicts: List[str]) -> float:
        score = 0.0
        norm = 0.0
        for g in self.goals.values():
            if g.status != "active":
                continue
            p = _clamp(g.priority, 0.05, 1.0)
            val = float(metrics.get(g.target_metric, g.current_value) or 0.0)
            if g.target_metric == "latency":
                # lower latency is better; normalize around target
                gl = 1.0 - _clamp(val / max(0.2, float(g.target_value or 2.5)), 0.0, 2.0) / 2.0
                score += p * gl
                g.current_value = _ema(g.current_value, val)
            else:
                score += p * _clamp(val)
                g.current_value = _ema(g.current_value, val)
            g.conflicts = list(conflicts)
            g.updated_ts = time.time()
            norm += p
        util = score / max(0.05, norm)
        if conflicts:
            util = max(0.0, util - 0.08 * float(len(conflicts)))
        return _clamp(util)

    def update_calibration(self, *, predicted_confidence: float, observed_outcome: float) -> None:
        p = _clamp(predicted_confidence)
        y = _clamp(observed_outcome)
        self.calibration.n += 1
        self.calibration.mae_sum += abs(p - y)
        self.calibration.brier_sum += (p - y) ** 2
        self.calibration.last_confidence = p
        self.calibration.last_outcome = y

    def current_calibration(self) -> Dict[str, float]:
        n = max(1, int(self.calibration.n))
        return {
            "n": float(self.calibration.n),
            "mae": float(self.calibration.mae_sum / n),
            "brier": float(self.calibration.brier_sum / n),
            "last_confidence": float(self.calibration.last_confidence),
            "last_outcome": float(self.calibration.last_outcome),
        }

    def decide(
        self,
        *,
        mode: str,
        user_text: str,
        metrics: Dict[str, Any],
        controls: Optional[Dict[str, Any]] = None,
    ) -> AutonomyDecision:
        self.turn_id += 1
        m = {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float))}
        conflicts = self._detect_conflicts(m)
        utility = self._goal_utility(m, conflicts)

        reasoning_score = self.policy_weights["reasoning"] * (
            0.45 * m.get("reasoning_confidence", 0.0) + 0.25 * m.get("quality", 0.0)
        )
        memory_score = self.policy_weights["memory"] * (0.60 * m.get("belief_confidence", 0.0))
        retrieval_score = self.policy_weights["retrieval"] * (
            0.55 * m.get("rag_score", 0.0) + 0.15 * (1.0 if "source" in (user_text or "").lower() else 0.0)
        )
        tool_score = self.policy_weights["tooling"] * (0.40 * (1.0 - _clamp(m.get("tool_error_rate", 0.0))))
        uncertainty = _clamp(m.get("uncertainty", 0.5))

        best = max(
            [
                ("reasoning", reasoning_score),
                ("memory", memory_score),
                ("retrieval", retrieval_score),
                ("tooling", tool_score),
            ],
            key=lambda x: float(x[1]),
        )[0]
        action = "respond"
        rationale: List[str] = []
        if uncertainty >= 0.78 or bool((controls or {}).get("ask_clarify")):
            action = "ask_clarify"
            best = "clarify"
            rationale.append("uncertainty_high_or_control_requests_clarification")
        elif m.get("tool_error_rate", 0.0) > 0.0:
            action = "ask_clarify"
            rationale.append("tool_error_detected")
        else:
            rationale.append(f"selected_policy={best}")
        if conflicts:
            rationale.append("goal_conflict_detected")

        dec = AutonomyDecision(
            ts=time.time(),
            turn_id=self.turn_id,
            mode=str(mode),
            policy=str(best),
            action=str(action),
            utility=float(utility),
            uncertainty=float(uncertainty),
            rationale=rationale[:8],
            evidence={
                "reasoning_score": float(reasoning_score),
                "memory_score": float(memory_score),
                "retrieval_score": float(retrieval_score),
                "tool_score": float(tool_score),
                "conflicts": list(conflicts),
            },
        )
        self.last_decision = dec
        self.history.append(dec)
        self.history = self.history[-120:]
        self._mark_dirty()
        return dec

    def learn_from_outcome(self, *, reward: float, quality: float, chosen_policy: str) -> None:
        r = _clamp(0.5 + 0.5 * float(reward), 0.0, 1.0)
        q = _clamp(quality)
        target = 0.65 * q + 0.35 * r
        pid = str(chosen_policy or "")
        if pid in self.policy_weights:
            prev = float(self.policy_weights[pid])
            self.policy_weights[pid] = _clamp(_ema(prev, target, alpha=0.10), 0.25, 2.5)
        self._mark_dirty()

    def payload(self) -> Dict[str, Any]:
        d = self.last_decision
        return {
            "turn_id": int(self.turn_id),
            "decision": (
                {
                    "policy": d.policy,
                    "action": d.action,
                    "utility": d.utility,
                    "uncertainty": d.uncertainty,
                    "rationale": list(d.rationale),
                    "evidence": dict(d.evidence or {}),
                }
                if d is not None
                else {}
            ),
            "policy_weights": dict(self.policy_weights),
            "calibration": self.current_calibration(),
            "goals": {
                gid: {
                    "priority": float(g.priority),
                    "metric": g.target_metric,
                    "target": float(g.target_value),
                    "current": float(g.current_value),
                    "status": g.status,
                    "conflicts": list(g.conflicts),
                }
                for gid, g in self.goals.items()
            },
        }

    def render_context(self, *, max_chars: int = 900) -> str:
        rows = ["AUTONOMY_STATE:"]
        d = self.last_decision
        if d is not None:
            rows.append(
                f"decision policy={d.policy} action={d.action} utility={d.utility:.3f} uncertainty={d.uncertainty:.3f}"
            )
            if d.rationale:
                rows.append("rationale: " + ", ".join(d.rationale[:6]))
        c = self.current_calibration()
        rows.append(f"calibration n={int(c['n'])} mae={c['mae']:.3f} brier={c['brier']:.3f}")
        for gid, g in list(self.goals.items())[:6]:
            rows.append(
                f"- goal {gid}: p={g.priority:.2f} metric={g.target_metric} target={g.target_value:.2f} current={g.current_value:.2f}"
            )
        out = "\n".join(rows)
        return out[: max(200, int(max_chars))]



