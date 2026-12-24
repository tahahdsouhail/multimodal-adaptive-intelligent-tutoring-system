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


def _clean(s: str, n: int = 240) -> str:
    return " ".join((s or "").strip().split())[:n]


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v) > 0.0
    s = str(v or "").strip().lower()
    return s in {"1", "true", "yes", "y", "on"}


def _sanitize(v: Any, *, depth: int = 0, max_depth: int = 4) -> Any:
    if depth >= max_depth:
        if isinstance(v, (dict, list, tuple)):
            return "..."
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, str):
        return _clean(v, 800)
    if isinstance(v, dict):
        out: Dict[str, Any] = {}
        for k, val in list(v.items())[:48]:
            out[str(k)[:64]] = _sanitize(val, depth=depth + 1, max_depth=max_depth)
        return out
    if isinstance(v, (list, tuple)):
        return [_sanitize(x, depth=depth + 1, max_depth=max_depth) for x in list(v)[:48]]
    return _clean(str(v), 240)


@dataclass
class CognitiveTurnState:
    ts: float
    turn_id: int
    mode: str
    user_text: str
    goal: str = ""
    intent: str = ""
    confidence: float = 0.5
    uncertainty: float = 0.5
    module_outputs: Dict[str, str] = field(default_factory=dict)
    module_structured: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    audit_trail: List[Dict[str, Any]] = field(default_factory=list)
    controls: Dict[str, Any] = field(default_factory=dict)


class CognitiveHub61:
    """
    Single central reasoning state + control loop.
    All modules can write signals each turn; the hub emits a unified context and controls.
    """

    def __init__(self, *, base_dir: str = "profiles", profile_id: str = "default", max_history: int = 80):
        self.base_dir = base_dir
        self.profile_id = _safe_id(profile_id)
        self.max_history = int(max_history)
        self.replan_contradiction_score_gate = _clamp(
            float(os.environ.get("ZEUS_COG_HUB_REPLAN_CONTRADICTION_SCORE", "0.45"))
        )
        self.replan_uncertainty_gate = _clamp(
            float(os.environ.get("ZEUS_COG_HUB_REPLAN_UNCERTAINTY_GATE", "0.72"))
        )
        self.turn_id = 0
        self.history: List[CognitiveTurnState] = []
        self.last_controls: Dict[str, Any] = {}
        self._dirty_ops = 0
        self._last_save_ts = time.time()
        try:
            self._save_every_ops = max(1, int(os.environ.get("ZEUS_COG_HUB_SAVE_EVERY_OPS", "6")))
        except Exception:
            self._save_every_ops = 6
        try:
            self._save_every_sec = max(1.0, float(os.environ.get("ZEUS_COG_HUB_SAVE_EVERY_SEC", "8")))
        except Exception:
            self._save_every_sec = 8.0
        self._load()

    def _path(self) -> str:
        os.makedirs(self.base_dir, exist_ok=True)
        return os.path.join(self.base_dir, f"{self.profile_id}.cognitive_hub.json")

    def set_profile_id(self, profile_id: str) -> None:
        self.profile_id = _safe_id(profile_id)
        self.turn_id = 0
        self.history = []
        self.last_controls = {}
        self._dirty_ops = 0
        self._last_save_ts = time.time()
        self._load()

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

    def _save(self) -> None:
        rows = [asdict(s) for s in self.history[-self.max_history :]]
        payload = {
            "profile_id": self.profile_id,
            "turn_id": self.turn_id,
            "updated_at": time.time(),
            "history": rows,
            "last_controls": self.last_controls,
        }
        with open(self._path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _load(self) -> None:
        path = self._path()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.turn_id = int(data.get("turn_id") or 0)
            self.last_controls = dict(data.get("last_controls") or {})
            arr = data.get("history") or []
            out: List[CognitiveTurnState] = []
            for r in arr:
                if not isinstance(r, dict):
                    continue
                out.append(
                    CognitiveTurnState(
                        ts=float(r.get("ts") or time.time()),
                        turn_id=int(r.get("turn_id") or 0),
                        mode=str(r.get("mode") or "chat"),
                        user_text=str(r.get("user_text") or ""),
                        goal=str(r.get("goal") or ""),
                        intent=str(r.get("intent") or ""),
                        confidence=float(r.get("confidence") or 0.5),
                        uncertainty=float(r.get("uncertainty") or 0.5),
                        module_outputs=dict(r.get("module_outputs") or {}),
                        module_structured=dict(r.get("module_structured") or {}),
                        audit_trail=list(r.get("audit_trail") or []),
                        controls=dict(r.get("controls") or {}),
                    )
                )
            self.history = out[-self.max_history :]
            self._last_save_ts = time.time()
        except Exception:
            self.turn_id = 0
            self.history = []
            self.last_controls = {}
            self._last_save_ts = time.time()

    def begin_turn(self, *, mode: str, user_text: str, intent: str = "", goal: str = "") -> CognitiveTurnState:
        self.turn_id += 1
        st = CognitiveTurnState(
            ts=time.time(),
            turn_id=self.turn_id,
            mode=str(mode),
            user_text=_clean(user_text, 400),
            intent=_clean(intent, 80),
            goal=_clean(goal, 120),
        )
        self.history.append(st)
        self.history = self.history[-self.max_history :]
        self._mark_dirty()
        return st

    def write_module(self, state: CognitiveTurnState, module: str, text: str) -> None:
        if state is None:
            return
        state.module_outputs[str(module)] = _clean(text, 1400)

    def write_module_structured(
        self,
        state: CognitiveTurnState,
        module: str,
        payload: Dict[str, Any],
        *,
        summary: Optional[str] = None,
    ) -> None:
        if state is None:
            return
        key = str(module)
        state.module_structured[key] = dict(_sanitize(payload) or {})
        if summary:
            self.write_module(state, key, summary)

    def append_audit(
        self,
        state: CognitiveTurnState,
        event: str,
        *,
        data: Optional[Dict[str, Any]] = None,
        level: str = "info",
    ) -> None:
        if state is None:
            return
        state.audit_trail.append(
            {
                "ts": float(time.time()),
                "event": _clean(event, 120),
                "level": _clean(level, 24),
                "data": dict(_sanitize(data or {}) or {}),
            }
        )
        state.audit_trail = state.audit_trail[-40:]

    def update_signal(self, state: CognitiveTurnState, *, confidence: Optional[float] = None, uncertainty: Optional[float] = None) -> None:
        if state is None:
            return
        if confidence is not None:
            state.confidence = max(0.0, min(1.0, float(confidence)))
        if uncertainty is not None:
            state.uncertainty = max(0.0, min(1.0, float(uncertainty)))

    def _contradiction_metrics(self, belief: Dict[str, Any], reasoning: Dict[str, Any]) -> Dict[str, Any]:
        c_total = int(
            max(
                int(belief.get("contradictions_total") or belief.get("contradictions") or 0),
                int(reasoning.get("contradictions_total") or reasoning.get("contradiction_count") or 0),
            )
        )
        c_max = _clamp(
            max(
                float(belief.get("contradictions_max_severity") or belief.get("contradiction_severity") or 0.0),
                float(reasoning.get("contradictions_max_severity") or reasoning.get("contradiction_severity") or 0.0),
            )
        )
        c_avg = _clamp(
            max(
                float(belief.get("contradictions_avg_severity") or 0.0),
                float(reasoning.get("contradictions_avg_severity") or 0.0),
            )
        )
        contradiction_score = _clamp(
            0.55 * c_max
            + 0.30 * c_avg
            + 0.15 * min(1.0, float(max(0, c_total)) / 3.0)
        )
        has_contradiction = bool(
            _as_bool(belief.get("belief_has_contradiction"))
            or _as_bool(reasoning.get("has_contradiction"))
            or c_total > 0
            or c_max > 0.0
        )
        keys = []
        keys.extend([str(x).strip() for x in list(belief.get("contradiction_keys") or []) if str(x).strip()])
        keys.extend([str(x).strip() for x in list(reasoning.get("contradiction_keys") or []) if str(x).strip()])
        dedup = []
        seen = set()
        for k in keys:
            kk = k.lower()
            if kk in seen:
                continue
            seen.add(kk)
            dedup.append(k[:160])
        return {
            "contradictions_total": int(max(0, c_total)),
            "contradictions_max_severity": float(c_max),
            "contradictions_avg_severity": float(c_avg),
            "contradiction_score": float(contradiction_score),
            "has_contradiction": bool(has_contradiction),
            "contradiction_keys": dedup[:10],
        }

    def run_control_loop(self, state: CognitiveTurnState) -> Dict[str, Any]:
        if state is None:
            return {}
        structured = dict(state.module_structured or {})
        belief = dict(structured.get("belief") or {})
        reasoning = dict(structured.get("reasoning") or {})
        rag = dict(structured.get("rag") or {})
        tools = dict(structured.get("tools") or {})
        focus = dict(structured.get("focus") or {})

        top_conf = float(belief.get("top_confidence") or 0.0)
        reasoning_conf = float(
            reasoning.get("answer_confidence")
            or reasoning.get("avg_rule_confidence")
            or 0.0
        )
        rag_hits = int(rag.get("hit_count") or 0)
        rag_top = float(rag.get("top_final_score") or 0.0)
        focus_score = float(focus.get("focus_score") or 0.0)
        tool_errors = int(tools.get("error_count") or 0)
        contradiction = self._contradiction_metrics(belief, reasoning)

        controls = {
            "ask_clarify": False,
            "prefer_reasoning": False,
            "prefer_memory": False,
            "prefer_retrieval": False,
            "trigger_replan": False,
            "replan_reason": "",
            "response_detail": "normal",
            "rationale": [],
            "evidence": {
                "belief_top_confidence": round(top_conf, 3),
                "reasoning_confidence": round(reasoning_conf, 3),
                "rag_hits": rag_hits,
                "rag_top_score": round(rag_top, 3),
                "focus_score": round(focus_score, 3),
                "tool_errors": tool_errors,
                "uncertainty": round(float(state.uncertainty), 3),
                "contradictions_total": int(contradiction.get("contradictions_total") or 0),
                "contradictions_max_severity": round(float(contradiction.get("contradictions_max_severity") or 0.0), 3),
                "contradictions_avg_severity": round(float(contradiction.get("contradictions_avg_severity") or 0.0), 3),
                "contradiction_score": round(float(contradiction.get("contradiction_score") or 0.0), 3),
            },
        }
        text = state.user_text.lower()
        if any(k in text for k in ["why", "how", "derive", "imply", "reason", "prove"]):
            controls["prefer_reasoning"] = True
            controls["rationale"].append("query_requests_reasoning")
        if any(k in text for k in ["who am i", "my name", "remember", "you said"]):
            controls["prefer_memory"] = True
            controls["rationale"].append("query_requests_memory")
        if any(k in text for k in ["paper", "pdf", "book", "chapter", "source"]):
            controls["prefer_retrieval"] = True
            controls["rationale"].append("query_requests_sources")
        if reasoning_conf >= 0.62:
            controls["prefer_reasoning"] = True
            controls["rationale"].append("reasoning_confident")
        if top_conf >= 0.62:
            controls["prefer_memory"] = True
            controls["rationale"].append("belief_confident")
        if rag_hits > 0 and rag_top >= 0.02:
            controls["prefer_retrieval"] = True
            controls["rationale"].append("rag_has_hits")
        if len(text) < 6:
            controls["ask_clarify"] = True
            controls["rationale"].append("query_too_short")
        if "detail" in text or "full" in text or "step by step" in text:
            controls["response_detail"] = "long"
            controls["rationale"].append("query_requests_detail")
        if state.uncertainty >= 0.75:
            controls["ask_clarify"] = True
            controls["rationale"].append("high_uncertainty")
        if focus_score > 0.0 and focus_score < 0.35:
            controls["response_detail"] = "short"
            controls["rationale"].append("low_focus_shorten")
        if tool_errors > 0:
            controls["ask_clarify"] = True
            controls["rationale"].append("tool_errors_detected")
        contradiction_score = float(contradiction.get("contradiction_score") or 0.0)
        has_contradiction = bool(contradiction.get("has_contradiction"))
        replan_trigger = bool(
            contradiction_score >= float(self.replan_contradiction_score_gate)
            or (has_contradiction and float(state.uncertainty) >= float(self.replan_uncertainty_gate))
        )
        if replan_trigger:
            controls["trigger_replan"] = True
            controls["prefer_reasoning"] = True
            controls["ask_clarify"] = True
            controls["replan_reason"] = (
                f"contradiction_score={contradiction_score:.2f} "
                f"(gate={float(self.replan_contradiction_score_gate):.2f})"
            )
            controls["rationale"].append("contradiction_replan_triggered")
            self.append_audit(
                state,
                "replan_triggered",
                level="warn",
                data={
                    "contradiction": contradiction,
                    "uncertainty": float(state.uncertainty),
                    "score_gate": float(self.replan_contradiction_score_gate),
                    "uncertainty_gate": float(self.replan_uncertainty_gate),
                },
            )
        controls["rationale"] = controls["rationale"][:10]
        state.controls = controls
        self.last_controls = controls
        self.append_audit(state, "control_loop_ran", data={"controls": controls})
        self._mark_dirty()
        return controls

    def render_context(self, *, max_chars: int = 1200) -> str:
        if not self.history:
            return ""
        s = self.history[-1]
        lines = [
            f"Turn: {s.turn_id} mode={s.mode}",
            f"Goal: {s.goal or 'answer user request accurately'}",
            f"Intent: {s.intent or 'chat'}",
            f"Confidence: {s.confidence:.2f} Uncertainty: {s.uncertainty:.2f}",
            "Controls: " + ", ".join([f"{k}={v}" for k, v in (s.controls or {}).items()]),
        ]
        for k, v in (s.module_outputs or {}).items():
            if v:
                lines.append(f"{k.upper()}:\n{v}")
        for k, v in (s.module_structured or {}).items():
            if not v:
                continue
            try:
                blob = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                blob = str(v)
            if len(blob) > 520:
                blob = blob[:520].rstrip() + "..."
            lines.append(f"{k.upper()}_STRUCT: {blob}")
        if s.audit_trail:
            lines.append("AUDIT_TRAIL:")
            for row in s.audit_trail[-8:]:
                try:
                    ev = str(row.get("event") or "")
                    lvl = str(row.get("level") or "info")
                    data = row.get("data") or {}
                    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                    if len(blob) > 220:
                        blob = blob[:220].rstrip() + "..."
                    lines.append(f"- {lvl}:{ev} {blob}")
                except Exception:
                    continue
        out = "COGNITIVE_HUB_STATE:\n" + "\n".join(lines)
        return out[: max(200, int(max_chars))]

    def stats(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "turn_id": self.turn_id,
            "history": len(self.history),
            "last_controls": dict(self.last_controls or {}),
        }






