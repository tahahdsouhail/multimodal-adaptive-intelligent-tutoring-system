from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from contracts_6_1 import BloomLevel


def _safe_id(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return "default"
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s)[:64]


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _avg(xs: List[float], default: float = 0.0) -> float:
    if not xs:
        return float(default)
    return float(sum(float(v) for v in xs) / max(1, len(xs)))


def _delta_to_unit(d: Optional[float], scale: float) -> float:
    if d is None:
        return 0.5
    s = max(1e-6, float(scale))
    return _clamp(0.5 + float(d) / (2.0 * s))


@dataclass
class StrategyDecision:
    ts: float
    mode: str
    selected: str
    confidence: float
    rationale: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)


class TutorStrategyCore61:
    APPROACH_ACTIONS: Dict[str, List[str]] = {
        "socratic": ["SOCRATIC_QUESTION", "ASK_STUDENT_TO_TEACH_BACK"],
        "scaffold": ["GIVE_HINT", "REVIEW_PREREQ", "EXPLAIN_ANALOGY"],
        "direct_instruction": ["EXPLAIN_SIMPLE", "SUMMARIZE_KEYPOINTS"],
        "retrieval": ["GIVE_EXAMPLE", "SPACED_RECALL"],
        "assessment": ["ASK_CHECKPOINT_QUIZ"],
    }
    TECHNIQUE_PRIOR: Dict[str, float] = {
        "retrieval_practice": 1.00,
        "distributed_practice": 0.96,
        "elaborative_interrogation": 0.66,
        "self_explanation": 0.64,
        "interleaved_practice": 0.60,
        "summarization": 0.24,
        "highlight_to_questions": 0.20,
        "keyword_mnemonic": 0.16,
        "imagery_plus_retrieval": 0.20,
        "rereading_replacement": 0.22,
    }
    TECHNIQUE_ACTIONS: Dict[str, List[str]] = {
        "retrieval_practice": ["ASK_CHECKPOINT_QUIZ", "SPACED_RECALL", "ASK_STUDENT_TO_TEACH_BACK"],
        "distributed_practice": ["SPACED_RECALL", "ASK_CHECKPOINT_QUIZ", "REVIEW_PREREQ"],
        "elaborative_interrogation": ["SOCRATIC_QUESTION", "ASK_STUDENT_TO_TEACH_BACK"],
        "self_explanation": ["ASK_STUDENT_TO_TEACH_BACK", "SOCRATIC_QUESTION"],
        "interleaved_practice": ["GIVE_EXAMPLE", "REVIEW_PREREQ", "ASK_CHECKPOINT_QUIZ"],
        "summarization": ["SUMMARIZE_KEYPOINTS"],
        "highlight_to_questions": ["SOCRATIC_QUESTION", "ASK_CHECKPOINT_QUIZ"],
        "keyword_mnemonic": ["EXPLAIN_ANALOGY", "GIVE_HINT"],
        "imagery_plus_retrieval": ["EXPLAIN_ANALOGY", "GIVE_EXAMPLE", "ASK_CHECKPOINT_QUIZ"],
        "rereading_replacement": ["SOCRATIC_QUESTION", "ASK_CHECKPOINT_QUIZ", "GIVE_HINT"],
    }
    TECHNIQUE_HINTS: Dict[str, str] = {
        "retrieval_practice": "ask learner to retrieve first, then feedback",
        "distributed_practice": "run quick spaced review and schedule next review",
        "elaborative_interrogation": "use focused why/how questions",
        "self_explanation": "ask learner to explain in own words",
        "interleaved_practice": "mix nearby problem types after basic mastery",
        "summarization": "short summary only; not primary method",
        "highlight_to_questions": "convert highlights into retrieval questions",
        "keyword_mnemonic": "use mnemonic only on explicit need",
        "imagery_plus_retrieval": "visual analogy, then immediate retrieval",
        "rereading_replacement": "replace reread with retrieval + feedback",
    }
    TECHNIQUE_PRIMARY_APPROACH: Dict[str, str] = {
        "retrieval_practice": "assessment",
        "distributed_practice": "retrieval",
        "elaborative_interrogation": "socratic",
        "self_explanation": "socratic",
        "interleaved_practice": "retrieval",
        "summarization": "direct_instruction",
        "highlight_to_questions": "socratic",
        "keyword_mnemonic": "scaffold",
        "imagery_plus_retrieval": "retrieval",
        "rereading_replacement": "retrieval",
    }
    RETRIEVAL_FAMILY = {
        "retrieval_practice",
        "distributed_practice",
        "interleaved_practice",
        "highlight_to_questions",
        "imagery_plus_retrieval",
        "rereading_replacement",
    }
    SPRINT_RETRIEVAL_ACTIONS = {
        "ASK_CHECKPOINT_QUIZ",
        "SPACED_RECALL",
        "ASK_STUDENT_TO_TEACH_BACK",
        "SOCRATIC_QUESTION",
    }
    SPRINT_WORKED_ACTIONS = {
        "GIVE_EXAMPLE",
        "EXPLAIN_ANALOGY",
    }
    SPRINT_EXPLAIN_ACTIONS = {
        "EXPLAIN_SIMPLE",
        "SUMMARIZE_KEYPOINTS",
        "REVIEW_PREREQ",
        "GIVE_HINT",
        "CHANGE_DIFFICULTY_DOWN",
        "CHANGE_DIFFICULTY_UP",
    }

    def __init__(self, *, base_dir: str = "profiles", profile_id: str = "default"):
        self.base_dir = base_dir
        self.profile_id = _safe_id(profile_id)
        self.enabled = os.environ.get("THRONGLET_TUTOR_STRATEGY_ENABLED", "1") == "1"
        self.ucb_beta = float(os.environ.get("THRONGLET_TUTOR_STRATEGY_UCB", "0.22"))
        self.min_count_to_override = int(os.environ.get("THRONGLET_TUTOR_STRATEGY_MIN_OVERRIDE", "6"))
        self.warmup_turns = int(os.environ.get("THRONGLET_TUTOR_STRATEGY_WARMUP", "12"))
        self.approach_stats: Dict[str, Dict[str, float]] = {}
        self.action_stats: Dict[str, Dict[str, float]] = {}
        self.bloom_stats: Dict[str, Dict[str, float]] = {}
        self.transition_stats: Dict[str, Dict[str, float]] = {}
        self.technique_stats: Dict[str, Dict[str, float]] = {}
        self.domain_stats: Dict[str, Dict[str, Any]] = {}
        self.spacing_schedule: Dict[str, Dict[str, float]] = {}
        self.last_decision: Optional[StrategyDecision] = None
        self.history: List[StrategyDecision] = []
        self.last_bloom: str = ""
        self.last_technique: str = ""
        self.total_updates: int = 0
        self.learn_state: Dict[str, float] = {
            "updates": 0.0,
            "quality_ema": 0.5,
            "reward_ema": 0.0,
            "rubric_delta_ema": 0.0,
            "retention_delta_ema": 0.0,
        }
        self.domain_blend_global_max = _clamp(float(os.environ.get("THRONGLET_STRATEGY_GLOBAL_WEIGHT_MAX", "0.85")))
        self.domain_blend_global_min = _clamp(float(os.environ.get("THRONGLET_STRATEGY_GLOBAL_WEIGHT_MIN", "0.20")))
        if self.domain_blend_global_min > self.domain_blend_global_max:
            self.domain_blend_global_min = self.domain_blend_global_max
        self.domain_warmup = max(1.0, float(os.environ.get("THRONGLET_STRATEGY_DOMAIN_WARMUP", "24")))
        self.max_domains = max(16, int(os.environ.get("THRONGLET_STRATEGY_MAX_DOMAINS", "96")))
        self.transfer_guard_enabled = os.environ.get("THRONGLET_STRATEGY_TRANSFER_GUARD", "1") == "1"
        self.transfer_guard_neg_threshold = float(os.environ.get("THRONGLET_STRATEGY_TRANSFER_NEG_THRESH", "-0.015"))
        self.transfer_guard_pos_threshold = float(os.environ.get("THRONGLET_STRATEGY_TRANSFER_POS_THRESH", "0.010"))
        self.transfer_guard_trigger = max(1, int(os.environ.get("THRONGLET_STRATEGY_TRANSFER_TRIGGER", "2")))
        self.transfer_guard_recover = max(1, int(os.environ.get("THRONGLET_STRATEGY_TRANSFER_RECOVER", "3")))
        self.transfer_guard_up = _clamp(float(os.environ.get("THRONGLET_STRATEGY_TRANSFER_UP", "0.22")), 0.01, 1.0)
        self.transfer_guard_down = _clamp(float(os.environ.get("THRONGLET_STRATEGY_TRANSFER_DOWN", "0.10")), 0.01, 1.0)
        self.transfer_guard_max_penalty = _clamp(float(os.environ.get("THRONGLET_STRATEGY_TRANSFER_MAX_PENALTY", "0.90")), 0.0, 1.0)
        self.transfer_local_explore_bonus = _clamp(float(os.environ.get("THRONGLET_STRATEGY_LOCAL_EXPLORE_BONUS", "0.22")), 0.0, 1.0)
        self.mandatory_assessment_interval_low = 4
        self.mandatory_assessment_interval_high = 3
        self.assessment_pass_threshold = 0.80
        self.assessment_pass_streak_required = 2
        self._load()

    def _path(self) -> str:
        os.makedirs(self.base_dir, exist_ok=True)
        return os.path.join(self.base_dir, f"{self.profile_id}.tutor_strategy_6_1.json")

    def set_profile_id(self, profile_id: str) -> None:
        self.profile_id = _safe_id(profile_id)
        self.approach_stats = {}
        self.action_stats = {}
        self.bloom_stats = {}
        self.transition_stats = {}
        self.technique_stats = {}
        self.domain_stats = {}
        self.spacing_schedule = {}
        self.last_decision = None
        self.history = []
        self.last_bloom = ""
        self.last_technique = ""
        self.total_updates = 0
        self.learn_state = {
            "updates": 0.0,
            "quality_ema": 0.5,
            "reward_ema": 0.0,
            "rubric_delta_ema": 0.0,
            "retention_delta_ema": 0.0,
        }
        self._load()

    def _load(self) -> None:
        p = self._path()
        if not os.path.exists(p):
            return
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.approach_stats = dict(data.get("approach_stats") or {})
            self.action_stats = dict(data.get("action_stats") or {})
            self.bloom_stats = dict(data.get("bloom_stats") or {})
            self.transition_stats = dict(data.get("transition_stats") or {})
            self.technique_stats = dict(data.get("technique_stats") or {})
            self.domain_stats = dict(data.get("domain_stats") or {})
            self.spacing_schedule = dict(data.get("spacing_schedule") or {})
            self.last_bloom = str(data.get("last_bloom") or "")
            self.last_technique = str(data.get("last_technique") or "")
            self.total_updates = int(data.get("total_updates") or 0)
            ls = dict(data.get("learn_state") or {})
            self.learn_state = {
                "updates": float(ls.get("updates") or self.total_updates or 0.0),
                "quality_ema": float(ls.get("quality_ema") or 0.5),
                "reward_ema": float(ls.get("reward_ema") or 0.0),
                "rubric_delta_ema": float(ls.get("rubric_delta_ema") or 0.0),
                "retention_delta_ema": float(ls.get("retention_delta_ema") or 0.0),
            }
            out: List[StrategyDecision] = []
            for row in list(data.get("history") or [])[-220:]:
                if not isinstance(row, dict):
                    continue
                out.append(
                    StrategyDecision(
                        ts=float(row.get("ts") or time.time()),
                        mode=str(row.get("mode") or "unknown"),
                        selected=str(row.get("selected") or ""),
                        confidence=float(row.get("confidence") or 0.5),
                        rationale=list(row.get("rationale") or []),
                        evidence=dict(row.get("evidence") or {}),
                    )
                )
            self.history = out
            self.last_decision = self.history[-1] if self.history else None
        except Exception:
            pass

    def _save(self) -> None:
        payload = {
            "profile_id": self.profile_id,
            "updated_at": time.time(),
            "enabled": bool(self.enabled),
            "ucb_beta": float(self.ucb_beta),
            "min_count_to_override": int(self.min_count_to_override),
            "warmup_turns": int(self.warmup_turns),
            "total_updates": int(self.total_updates),
            "last_bloom": str(self.last_bloom or ""),
            "last_technique": str(self.last_technique or ""),
            "approach_stats": dict(self.approach_stats),
            "action_stats": dict(self.action_stats),
            "bloom_stats": dict(self.bloom_stats),
            "transition_stats": dict(self.transition_stats),
            "technique_stats": dict(self.technique_stats),
            "domain_stats": dict(self.domain_stats),
            "spacing_schedule": dict(self.spacing_schedule),
            "learn_state": dict(self.learn_state),
            "last_decision": (asdict(self.last_decision) if self.last_decision is not None else None),
            "history": [asdict(x) for x in self.history[-220:]],
        }
        with open(self._path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _record(self, d: StrategyDecision) -> StrategyDecision:
        self.last_decision = d
        self.history.append(d)
        self.history = self.history[-220:]
        self._save()
        return d

    @staticmethod
    def action_to_approach(action_name: str) -> str:
        a = str(action_name or "").strip().upper()
        for k, names in TutorStrategyCore61.APPROACH_ACTIONS.items():
            if a in set(str(x).strip().upper() for x in names):
                return k
        return "direct_instruction"

    @staticmethod
    def action_to_technique(action_name: str, fallback: str = "retrieval_practice") -> str:
        a = str(action_name or "").strip().upper()
        m = {
            "ASK_CHECKPOINT_QUIZ": "retrieval_practice",
            "SPACED_RECALL": "distributed_practice",
            "SOCRATIC_QUESTION": "elaborative_interrogation",
            "ASK_STUDENT_TO_TEACH_BACK": "self_explanation",
            "GIVE_EXAMPLE": "interleaved_practice",
            "REVIEW_PREREQ": "interleaved_practice",
            "SUMMARIZE_KEYPOINTS": "summarization",
            "EXPLAIN_ANALOGY": "imagery_plus_retrieval",
            "GIVE_HINT": "rereading_replacement",
            "EXPLAIN_SIMPLE": "rereading_replacement",
        }
        if a in m:
            return m[a]
        return fallback if fallback in TutorStrategyCore61.TECHNIQUE_PRIOR else "retrieval_practice"

    @staticmethod
    def _update_stat(stats: Dict[str, Dict[str, float]], key: str, q: float, r: float) -> None:
        row = dict(stats.get(key) or {"n": 0.0, "mean_q": 0.5, "mean_r": 0.0})
        n = float(row.get("n") or 0.0) + 1.0
        mean_q = float(row.get("mean_q") or 0.5) + (float(q) - float(row.get("mean_q") or 0.5)) / n
        mean_r = float(row.get("mean_r") or 0.0) + (float(r) - float(row.get("mean_r") or 0.0)) / n
        stats[key] = {"n": n, "mean_q": mean_q, "mean_r": mean_r}

    def _ucb_score(self, row: Dict[str, float], total: float, bias: float = 0.0) -> float:
        n = float(row.get("n") or 0.0)
        m = float(row.get("mean_q") or 0.5)
        exp = float(self.ucb_beta) * math.sqrt(max(0.0, math.log(max(2.0, total + 1.0)) / (n + 1.0)))
        return float(m + exp + float(bias))

    @staticmethod
    def _stage(mastery: float) -> str:
        m = float(mastery)
        if m < 0.30:
            return "beginner"
        if m < 0.55:
            return "early"
        if m < 0.78:
            return "intermediate"
        return "advanced"

    def _spacing_row(self, concept_id: str) -> Dict[str, float]:
        cid = str(concept_id or "__global__").strip().lower() or "__global__"
        row = dict(self.spacing_schedule.get(cid) or {"interval": 3.0, "due_step": 0.0, "last_step": -1.0, "last_q": 0.5, "streak": 0.0})
        self.spacing_schedule[cid] = row
        return row

    def _domain_key(self, domain_id: str = "", domain_features: Optional[Dict[str, Any]] = None) -> str:
        raw = str(domain_id or "").strip().lower()
        if not raw and isinstance(domain_features, dict):
            raw = str(
                domain_features.get("domain")
                or domain_features.get("subject")
                or domain_features.get("source_group")
                or ""
            ).strip().lower()
        if not raw:
            return "__global__"
        return re.sub(r"[^a-z0-9._-]+", "_", raw)[:64] or "__global__"

    def _domain_bucket(self, key: str, create: bool = True) -> Dict[str, Any]:
        k = self._domain_key(key)
        row = self.domain_stats.get(k)
        if row is None and create:
            row = {
                "n": 0.0,
                "last_ts": 0.0,
                "approach_stats": {},
                "action_stats": {},
                "bloom_stats": {},
                "transition_stats": {},
                "technique_stats": {},
                "guard": {"level": 0.0, "bad_streak": 0.0, "good_streak": 0.0, "last_signal": 0.0},
                "features": {},
            }
            self.domain_stats[k] = row
        return row or {}

    def _global_weight(self, domain_n: float) -> float:
        n = max(0.0, float(domain_n))
        p = min(1.0, n / max(1.0, float(self.domain_warmup)))
        return float(self.domain_blend_global_max - (self.domain_blend_global_max - self.domain_blend_global_min) * p)

    def _guard_level(self, row: Optional[Dict[str, Any]]) -> float:
        g = dict((row or {}).get("guard") or {})
        return _clamp(float(g.get("level") or 0.0))

    def _effective_global_weight(self, domain_n: float, guard_level: float) -> float:
        base = float(self._global_weight(domain_n))
        if not bool(self.transfer_guard_enabled):
            return base
        penalty = 1.0 - float(self.transfer_guard_max_penalty) * _clamp(float(guard_level))
        return _clamp(base * penalty, lo=0.02, hi=base)

    @staticmethod
    def _blend_row(global_row: Dict[str, float], domain_row: Dict[str, float], global_weight: float, default_q: float = 0.5) -> Dict[str, float]:
        g = dict(global_row or {"n": 0.0, "mean_q": default_q, "mean_r": 0.0})
        d = dict(domain_row or {"n": 0.0, "mean_q": default_q, "mean_r": 0.0})
        ng = float(g.get("n") or 0.0)
        nd = float(d.get("n") or 0.0)
        if nd <= 0.0:
            return {"n": ng, "mean_q": float(g.get("mean_q") or default_q), "mean_r": float(g.get("mean_r") or 0.0)}
        if ng <= 0.0:
            return {"n": nd, "mean_q": float(d.get("mean_q") or default_q), "mean_r": float(d.get("mean_r") or 0.0)}
        a = _clamp(float(global_weight))
        return {
            "n": float(a * ng + (1.0 - a) * nd),
            "mean_q": float(a * float(g.get("mean_q") or default_q) + (1.0 - a) * float(d.get("mean_q") or default_q)),
            "mean_r": float(a * float(g.get("mean_r") or 0.0) + (1.0 - a) * float(d.get("mean_r") or 0.0)),
        }

    @staticmethod
    def _stats_total(stats: Dict[str, Dict[str, float]], keys: List[str]) -> float:
        return sum(float((stats.get(k) or {}).get("n") or 0.0) for k in keys)

    def _prune_domains(self) -> None:
        if len(self.domain_stats) <= int(self.max_domains):
            return
        items = []
        for k, row in list(self.domain_stats.items()):
            n = float((row or {}).get("n") or 0.0)
            ts = float((row or {}).get("last_ts") or 0.0)
            items.append((n, ts, k))
        items.sort(key=lambda x: (x[0], x[1]))
        drop = max(0, len(items) - int(self.max_domains))
        for _n, _ts, k in items[:drop]:
            self.domain_stats.pop(k, None)

    def _top_domains(self, limit: int = 6) -> List[Dict[str, Any]]:
        rows = []
        for k, row in list(self.domain_stats.items()):
            rr = dict(row or {})
            tstats = dict(rr.get("technique_stats") or {})
            top_tech = ""
            top_q = 0.0
            if tstats:
                k2, v2 = max(tstats.items(), key=lambda kv: float((kv[1] or {}).get("mean_q", 0.0)))
                top_tech = str(k2)
                top_q = float((v2 or {}).get("mean_q", 0.0))
            rows.append(
                {
                    "domain": str(k),
                    "n": float(rr.get("n") or 0.0),
                    "last_ts": float(rr.get("last_ts") or 0.0),
                    "top_technique": top_tech,
                    "top_technique_q": top_q,
                    "guard_level": float(self._guard_level(rr)),
                    "global_weight": float(self._effective_global_weight(float(rr.get("n") or 0.0), self._guard_level(rr))),
                }
            )
        rows.sort(key=lambda r: (float(r.get("n", 0.0)), float(r.get("last_ts", 0.0))), reverse=True)
        return rows[: max(1, int(limit))]

    @classmethod
    def action_bucket(cls, action_name: str) -> str:
        a = str(action_name or "").strip().upper()
        if a in cls.SPRINT_RETRIEVAL_ACTIONS:
            return "retrieval"
        if a in cls.SPRINT_WORKED_ACTIONS:
            return "worked"
        return "explain"

    @staticmethod
    def sprint_mix_targets(mode: str = "golden") -> Dict[str, float]:
        m = str(mode or "").strip().lower()
        if m in {"fixed", "50_25_25", "balanced"}:
            return {"retrieval": 0.50, "worked": 0.25, "explain": 0.25}
        # golden-ratio weighted split: phi^2 : phi : 1
        phi = 1.61803398875
        a = phi * phi
        b = phi
        c = 1.0
        s = a + b + c
        return {"retrieval": a / s, "worked": b / s, "explain": c / s}

    def _technique_bias(self, technique: str, *, stage: str, bloom: str, pending: bool, force_explain: bool, spacing_due: bool, focus: float, uncertainty: float, student_text: str) -> float:
        b = 0.2 * (float(self.TECHNIQUE_PRIOR.get(technique, 0.5)) - 0.5)
        if technique == "retrieval_practice":
            b += 0.28
        if technique == "distributed_practice":
            b += 0.24 + (0.34 if spacing_due else 0.0)
        if stage == "beginner":
            if technique in {"retrieval_practice", "distributed_practice"}:
                b += 0.12
            if technique == "interleaved_practice":
                b -= 0.03
        if stage in {"intermediate", "advanced"} and technique in {"interleaved_practice", "elaborative_interrogation", "self_explanation"}:
            b += 0.10
        if bloom in {"analyze", "evaluate", "create"} and technique in {"elaborative_interrogation", "self_explanation", "interleaved_practice"}:
            b += 0.12
        if bloom in {"remember", "understand"} and technique in {"retrieval_practice", "distributed_practice"}:
            b += 0.08
        if pending and technique in {"retrieval_practice", "distributed_practice"}:
            b += 0.12
        if force_explain and technique in {"self_explanation", "elaborative_interrogation"}:
            b += 0.08
        if focus < 0.40 and technique == "interleaved_practice":
            b -= 0.05
        if uncertainty >= 0.75 and technique == "elaborative_interrogation":
            b += 0.07
        t = str(student_text or "").lower()
        if ("why" in t or "how" in t) and technique == "elaborative_interrogation":
            b += 0.14
        if ("highlight" in t or "underline" in t) and technique == "highlight_to_questions":
            b += 0.24
        if ("mnemonic" in t or "acronym" in t) and technique == "keyword_mnemonic":
            b += 0.24
        if ("visual" in t or "diagram" in t or "draw" in t or "image" in t) and technique == "imagery_plus_retrieval":
            b += 0.22
        if ("reread" in t or "read again" in t) and technique == "rereading_replacement":
            b += 0.26
        return float(b)

    def decide_bloom_target(
        self,
        *,
        base_bloom: str,
        mastery: float,
        focus: float,
        pending_assessment: bool,
        force_explain: bool,
        recent_scores: Optional[List[float]] = None,
        uncertainty: float = 0.5,
        domain_id: str = "",
        domain_features: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base = str(base_bloom or "").strip().lower()
        if base not in {x.value for x in BloomLevel}:
            base = BloomLevel.UNDERSTAND.value
        if not self.enabled:
            return {"selected_bloom": base, "base_bloom": base, "overrode": False, "confidence": 0.5, "scores": {}}
        recent = list(recent_scores or [])
        bias = {x.value: 0.0 for x in BloomLevel}
        bias[base] += 0.08
        if mastery < 0.3:
            bias["remember"] += 0.14
            bias["understand"] += 0.10
        if mastery > 0.75:
            bias["analyze"] += 0.09
            bias["evaluate"] += 0.10
            bias["create"] += 0.10
        if focus < 0.40:
            bias["remember"] += 0.06
        if float(uncertainty) >= 0.72:
            bias["remember"] += 0.07
            bias["understand"] += 0.05
            bias["analyze"] -= 0.04
            bias["evaluate"] -= 0.05
            bias["create"] -= 0.06
        if pending_assessment:
            bias["apply"] += 0.08
        if force_explain:
            bias["understand"] += 0.12
        if _avg(recent, 0.55) < 0.50:
            bias["remember"] += 0.07
        dkey = self._domain_key(domain_id, domain_features)
        drow = self._domain_bucket(dkey, create=False)
        d_bloom_stats = dict((drow or {}).get("bloom_stats") or {})
        d_n = float((drow or {}).get("n") or 0.0)
        guard_level = float(self._guard_level(drow))
        g_w = self._effective_global_weight(d_n, guard_level)
        scores: Dict[str, float] = {}
        total_g = self._stats_total(self.bloom_stats, list(bias.keys()))
        total_d = self._stats_total(d_bloom_stats, list(bias.keys()))
        total = float(g_w * total_g + (1.0 - g_w) * total_d)
        for k in bias.keys():
            row = self._blend_row(
                self.bloom_stats.get(k) or {"n": 0.0, "mean_q": 0.5, "mean_r": 0.0},
                d_bloom_stats.get(k) or {"n": 0.0, "mean_q": 0.5, "mean_r": 0.0},
                g_w,
                default_q=0.5,
            )
            s = self._ucb_score(row, total=total, bias=float(bias[k]))
            if guard_level > 0.0:
                n_local = float((d_bloom_stats.get(k) or {}).get("n") or 0.0)
                s += float(self.transfer_local_explore_bonus) * 0.60 * guard_level / math.sqrt(1.0 + n_local)
            scores[k] = float(s)
        ranked = sorted(scores.items(), key=lambda kv: float(kv[1]), reverse=True)
        best = ranked[0][0] if ranked else base
        margin = float(ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else 0.05
        strong = int((d_bloom_stats.get(best) or {}).get("n") or 0.0) >= int(self.min_count_to_override)
        if not strong:
            strong = int((self.bloom_stats.get(best) or {}).get("n") or 0.0) >= int(self.min_count_to_override)
        warm = int(self.total_updates) >= int(self.warmup_turns)
        overrode = bool(best != base and strong and warm and margin >= 0.015)
        selected = best if overrode else base
        conf = _clamp(0.5 + 1.6 * margin)
        self._record(
            StrategyDecision(
                ts=time.time(),
                mode="bloom",
                selected=selected,
                confidence=float(conf),
                rationale=[f"base={base}", f"best={best}", f"margin={margin:.3f}", f"domain={dkey}", f"gw={g_w:.2f}"],
                evidence={
                    "scores": scores,
                    "overrode": overrode,
                    "uncertainty": float(uncertainty),
                    "domain_id": str(dkey),
                    "global_weight": float(g_w),
                    "domain_n": float(d_n),
                    "guard_level": float(guard_level),
                },
            )
        )
        return {
            "selected_bloom": selected,
            "base_bloom": base,
            "overrode": overrode,
            "confidence": conf,
            "scores": scores,
            "domain_id": str(dkey),
            "global_weight": float(g_w),
            "domain_n": float(d_n),
            "guard_level": float(guard_level),
        }

    def decide_assessment(
        self,
        *,
        concept_id: str,
        bloom_target: str,
        mastery: float,
        focus: float,
        uncertainty: float,
        step_in_episode: int,
        pending_assessment: bool,
        force_explain: bool,
        fatigue: bool = False,
        recent_scores: Optional[List[float]] = None,
        sprint: Optional[Dict[str, Any]] = None,
        domain_id: str = "",
        domain_features: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self.enabled:
            return {
                "should_assess": False,
                "reason": "disabled",
                "confidence": 0.0,
                "recommended_action": "",
                "assessment_type": "",
                "cognitive_load": "low",
            }
        if pending_assessment:
            return {
                "should_assess": False,
                "reason": "already_pending",
                "confidence": 0.0,
                "recommended_action": "",
                "assessment_type": "",
                "cognitive_load": "low",
            }

        sprint_ctx = dict(sprint or {})
        sprint_on = bool(sprint_ctx.get("enabled"))
        sprint_phase = str(sprint_ctx.get("phase") or "").strip().lower()
        sprint_fail_streak = int(sprint_ctx.get("fail_streak") or 0)
        sprint_checkpoint_pass_streak = int(sprint_ctx.get("checkpoint_pass_streak") or 0)
        now_ts = float(sprint_ctx.get("now_ts") or time.time())
        last_check_ts = float(sprint_ctx.get("last_retrieval_check_ts") or 0.0)
        cadence_low = max(1.0, float(sprint_ctx.get("cadence_min_low") or 6.0))
        cadence_high = max(cadence_low, float(sprint_ctx.get("cadence_min_high") or 10.0))
        cadence_target = 0.5 * (cadence_low + cadence_high)
        since_last_check_min = ((now_ts - last_check_ts) / 60.0) if last_check_ts > 0 else 10**9
        cadence_due = bool(sprint_on and since_last_check_min >= cadence_target)

        if sprint_on and sprint_phase in {"diagnose", "fix", "retest_pending"}:
            return {
                "should_assess": False,
                "reason": f"sprint_{sprint_phase}",
                "confidence": 0.95,
                "recommended_action": "",
                "assessment_type": "",
                "cognitive_load": "low",
                "risk": 0.0,
                "spacing_due": False,
                "recent_avg": _avg([float(x) for x in list(recent_scores or []) if isinstance(x, (int, float))], 0.55),
                "sprint_cadence_due": bool(cadence_due),
                "sprint_since_last_check_min": float(since_last_check_min),
            }
        if sprint_on and sprint_phase == "retest":
            return {
                "should_assess": True,
                "reason": "sprint_retest_after_remediation",
                "confidence": 0.98,
                "recommended_action": "ASK_CHECKPOINT_QUIZ",
                "assessment_type": "retrieval_checkpoint",
                "cognitive_load": "medium",
                "risk": _clamp(0.62),
                "spacing_due": False,
                "recent_avg": _avg([float(x) for x in list(recent_scores or []) if isinstance(x, (int, float))], 0.55),
                "sprint_cadence_due": bool(cadence_due),
                "sprint_since_last_check_min": float(since_last_check_min),
            }

        step = int(max(0, int(step_in_episode)))
        m = _clamp(float(mastery))
        f = _clamp(float(focus))
        u = _clamp(float(uncertainty))
        force_explain_active = bool(force_explain)
        fatigued = bool(fatigue)
        b = str(bloom_target or "").strip().lower()
        recent = [float(x) for x in list(recent_scores or []) if isinstance(x, (int, float))]
        recent_avg = _avg(recent, 0.55)
        spacing_row = self._spacing_row(concept_id)
        spacing_due = bool(float(spacing_row.get("last_step") or -1.0) >= 0.0 and float(step) >= float(spacing_row.get("due_step") or 0.0))
        needs_checkpoint_pass_build = bool(
            int(sprint_checkpoint_pass_streak) < int(self.assessment_pass_streak_required)
        )
        mandatory_interval = int(
            self.mandatory_assessment_interval_high
            if (u >= 0.55 or sprint_fail_streak >= 1 or needs_checkpoint_pass_build)
            else self.mandatory_assessment_interval_low
        )
        mandatory_due = bool(step >= 2 and ((step + 1) % max(3, min(4, mandatory_interval)) == 0))
        risk = _clamp(0.55 * u + 0.30 * (1.0 - m) + 0.15 * (1.0 - f))
        dkey = self._domain_key(domain_id, domain_features)

        if force_explain_active and (not mandatory_due):
            return {
                "should_assess": False,
                "reason": "force_explain",
                "confidence": 0.0,
                "recommended_action": "",
                "assessment_type": "",
                "cognitive_load": "low",
                "risk": float(risk),
                "spacing_due": bool(spacing_due),
                "sprint_cadence_due": bool(cadence_due),
                "sprint_since_last_check_min": float(since_last_check_min),
                "recent_avg": float(recent_avg),
                "mandatory_turn_due": bool(mandatory_due),
                "mandatory_interval": int(mandatory_interval),
                "domain_id": str(dkey),
            }

        reasons: List[str] = []
        score = 0.0
        if mandatory_due:
            score += 0.80
            reasons.append("mandatory_turn_cadence")
        if spacing_due:
            score += 0.34
            reasons.append("spacing_due")
        if cadence_due:
            score += 0.55
            reasons.append("sprint_cadence_due")
        if sprint_fail_streak >= 1:
            score += 0.14 + 0.10 * min(2, sprint_fail_streak)
            reasons.append("sprint_fail_streak")
        if needs_checkpoint_pass_build:
            score += 0.18
            reasons.append("checkpoint_pass_streak_build")
        if u >= 0.72:
            score += 0.30
            reasons.append("high_uncertainty")
        if step >= 4 and m >= 0.62 and recent_avg >= 0.60:
            score += 0.26
            reasons.append("checkpoint_readiness")
        if b in {"analyze", "evaluate", "create"} and (u >= 0.58 or risk >= 0.60):
            score += 0.18
            reasons.append("higher_bloom_verification")
        if fatigued:
            score -= 0.08
            reasons.append("fatigue_guard")
        if f < 0.32:
            score -= 0.12
            reasons.append("low_focus_delay")
        if step < 2:
            score -= 0.10
            reasons.append("early_step_delay")

        conf = _clamp(0.45 + score)
        should_assess = bool(mandatory_due or score >= (0.18 if sprint_on else 0.26))
        assessment_type = ""
        cognitive_load = "low"
        action = ""
        if should_assess:
            # Assessment type selection:
            # - spacing_due/low-focus/fatigue => short distributed check
            # - higher bloom + stable focus => teach-back verification
            # - otherwise retrieval checkpoint
            if spacing_due or f < 0.42 or fatigued:
                assessment_type = "distributed_check"
                action = "SPACED_RECALL"
                cognitive_load = "low"
            elif sprint_on and (cadence_due or sprint_fail_streak >= 1):
                assessment_type = "retrieval_checkpoint"
                action = "ASK_CHECKPOINT_QUIZ"
                cognitive_load = "medium"
            elif b in {"analyze", "evaluate", "create"} and f >= 0.45 and u <= 0.78:
                assessment_type = "teach_back"
                action = "ASK_STUDENT_TO_TEACH_BACK"
                cognitive_load = "high"
            else:
                assessment_type = "retrieval_checkpoint"
                action = "ASK_CHECKPOINT_QUIZ"
                cognitive_load = "medium"
        if action == "ASK_STUDENT_TO_TEACH_BACK" and f < 0.45:
            # Protect against overload: downgrade to retrieval when focus is unstable.
            assessment_type = "retrieval_checkpoint"
            action = "ASK_CHECKPOINT_QUIZ"
            cognitive_load = "medium"
        reason = ",".join(reasons[:4]) if reasons else "no_trigger"
        self._record(
            StrategyDecision(
                ts=time.time(),
                mode="assessment_gate",
                selected=(action or "none"),
                confidence=float(conf),
                rationale=reasons[:6],
                evidence={
                    "should_assess": bool(should_assess),
                    "risk": float(risk),
                    "mastery": float(m),
                    "focus": float(f),
                    "uncertainty": float(u),
                    "step_in_episode": int(step),
                    "spacing_due": bool(spacing_due),
                    "sprint_cadence_due": bool(cadence_due),
                    "sprint_since_last_check_min": float(since_last_check_min),
                    "sprint_phase": str(sprint_phase),
                    "sprint_fail_streak": int(sprint_fail_streak),
                    "sprint_checkpoint_pass_streak": int(sprint_checkpoint_pass_streak),
                    "recent_avg": float(recent_avg),
                    "assessment_pass_threshold": float(self.assessment_pass_threshold),
                    "assessment_pass_streak_required": int(self.assessment_pass_streak_required),
                    "mandatory_turn_due": bool(mandatory_due),
                    "mandatory_interval": int(mandatory_interval),
                    "bloom_target": str(b),
                    "fatigue": bool(fatigued),
                    "assessment_type": str(assessment_type),
                    "cognitive_load": str(cognitive_load),
                    "domain_id": str(dkey),
                },
            )
        )
        return {
            "should_assess": bool(should_assess),
            "reason": str(reason),
            "confidence": float(conf),
            "recommended_action": str(action),
            "assessment_type": str(assessment_type),
            "cognitive_load": str(cognitive_load),
            "risk": float(risk),
            "spacing_due": bool(spacing_due),
            "sprint_cadence_due": bool(cadence_due),
            "sprint_since_last_check_min": float(since_last_check_min),
            "recent_avg": float(recent_avg),
            "sprint_checkpoint_pass_streak": int(sprint_checkpoint_pass_streak),
            "assessment_pass_threshold": float(self.assessment_pass_threshold),
            "assessment_pass_streak_required": int(self.assessment_pass_streak_required),
            "mandatory_turn_due": bool(mandatory_due),
            "mandatory_interval": int(mandatory_interval),
            "domain_id": str(dkey),
        }

    def decide_action(
        self,
        *,
        candidate_actions: List[str],
        current_action: str,
        bloom_target: str,
        uncertainty: float,
        pending_assessment: bool,
        force_explain: bool,
        mastery: float,
        focus: float,
        concept_id: str = "",
        step_in_episode: int = 0,
        student_text: str = "",
        session_mix_counts: Optional[Dict[str, int]] = None,
        session_mix_targets: Optional[Dict[str, float]] = None,
        lecture_block: bool = False,
        domain_id: str = "",
        domain_features: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cands = [str(x).strip().upper() for x in list(candidate_actions or []) if str(x).strip()]
        if not cands:
            return {"selected_action": "", "preferred_actions": [], "approach": "", "confidence": 0.0}
        stage = self._stage(float(mastery))
        bloom = str(bloom_target or "").strip().lower()
        dkey = self._domain_key(domain_id, domain_features)
        drow = self._domain_bucket(dkey, create=False)
        d_action_stats = dict((drow or {}).get("action_stats") or {})
        d_technique_stats = dict((drow or {}).get("technique_stats") or {})
        d_n = float((drow or {}).get("n") or 0.0)
        guard_level = float(self._guard_level(drow))
        g_w = self._effective_global_weight(d_n, guard_level)
        spacing_row = self._spacing_row(concept_id)
        spacing_due = bool(float(spacing_row.get("last_step") or -1.0) >= 0.0 and float(step_in_episode) >= float(spacing_row.get("due_step") or 0.0))
        mix_counts = dict(session_mix_counts or {})
        mix_targets = dict(session_mix_targets or {})
        mix_total = max(1.0, float(sum(max(0, int(mix_counts.get(k, 0))) for k in ("retrieval", "worked", "explain"))))
        mix_ratios = {
            "retrieval": float(max(0, int(mix_counts.get("retrieval", 0))) / mix_total),
            "worked": float(max(0, int(mix_counts.get("worked", 0))) / mix_total),
            "explain": float(max(0, int(mix_counts.get("explain", 0))) / mix_total),
        }
        supported = []
        cand_set = set(cands)
        for t, acts in self.TECHNIQUE_ACTIONS.items():
            if any(a in cand_set for a in acts):
                supported.append(t)
        supported = supported or ["retrieval_practice"]
        total_t_g = self._stats_total(self.technique_stats, list(self.TECHNIQUE_PRIOR.keys()))
        total_t_d = self._stats_total(d_technique_stats, list(self.TECHNIQUE_PRIOR.keys()))
        total_t = float(g_w * total_t_g + (1.0 - g_w) * total_t_d)
        t_scores: Dict[str, float] = {}
        for t in supported:
            prior = float(self.TECHNIQUE_PRIOR.get(t, 0.5))
            row = self._blend_row(
                self.technique_stats.get(t) or {"n": 0.0, "mean_q": prior, "mean_r": 0.0},
                d_technique_stats.get(t) or {"n": 0.0, "mean_q": prior, "mean_r": 0.0},
                g_w,
                default_q=prior,
            )
            t_scores[t] = self._ucb_score(
                row,
                total=total_t,
                bias=self._technique_bias(t, stage=stage, bloom=bloom, pending=bool(pending_assessment), force_explain=bool(force_explain), spacing_due=spacing_due, focus=float(focus), uncertainty=float(uncertainty), student_text=student_text),
            )
            if guard_level > 0.0:
                n_local = float((d_technique_stats.get(t) or {}).get("n") or 0.0)
                t_scores[t] = float(t_scores[t] + float(self.transfer_local_explore_bonus) * 0.55 * guard_level / math.sqrt(1.0 + n_local))
        selected_tech = max(t_scores.items(), key=lambda kv: float(kv[1]))[0]
        tech_actions = set(self.TECHNIQUE_ACTIONS.get(selected_tech, []))
        total_a_g = self._stats_total(self.action_stats, cands)
        total_a_d = self._stats_total(d_action_stats, cands)
        total_a = float(g_w * total_a_g + (1.0 - g_w) * total_a_d)
        a_scores: List[Tuple[str, float]] = []
        for a in cands:
            row = self._blend_row(
                self.action_stats.get(a) or {"n": 0.0, "mean_q": 0.5, "mean_r": 0.0},
                d_action_stats.get(a) or {"n": 0.0, "mean_q": 0.5, "mean_r": 0.0},
                g_w,
                default_q=0.5,
            )
            s = self._ucb_score(row, total=total_a, bias=0.0)
            if a in tech_actions:
                s += 0.18
            bucket = self.action_bucket(a)
            if mix_targets:
                target_ratio = float(mix_targets.get(bucket, 0.0))
                cur_ratio = float(mix_ratios.get(bucket, 0.0))
                s += 0.28 * (target_ratio - cur_ratio)
            if spacing_due and a in {"SPACED_RECALL", "ASK_CHECKPOINT_QUIZ"}:
                s += 0.14
            if a == str(current_action or "").strip().upper():
                s += 0.04
            if force_explain and a == "EXPLAIN_SIMPLE":
                s += 0.20
            if bool(lecture_block):
                if bucket == "explain":
                    s -= 0.42
                elif bucket == "retrieval":
                    s += 0.16
            if guard_level > 0.0:
                n_local = float((d_action_stats.get(a) or {}).get("n") or 0.0)
                s += float(self.transfer_local_explore_bonus) * guard_level / math.sqrt(1.0 + n_local)
            a_scores.append((a, float(s)))
        a_scores.sort(key=lambda kv: float(kv[1]), reverse=True)
        preferred = [x for x, _ in a_scores]
        selected_action = preferred[0] if preferred else cands[0]
        margin = float(a_scores[0][1] - a_scores[1][1]) if len(a_scores) > 1 else 0.05
        conf = _clamp(0.5 + 1.5 * margin)
        app = str(self.TECHNIQUE_PRIMARY_APPROACH.get(selected_tech, self.action_to_approach(selected_action)))
        self._record(
            StrategyDecision(
                ts=time.time(),
                mode="technique_action",
                selected=selected_action,
                confidence=float(conf),
                rationale=[f"technique={selected_tech}", f"stage={stage}", f"spacing_due={spacing_due}", f"domain={dkey}", f"gw={g_w:.2f}"],
                evidence={
                    "technique_scores": t_scores,
                    "action_scores": {k: float(v) for k, v in a_scores},
                    "domain_id": str(dkey),
                    "global_weight": float(g_w),
                    "domain_n": float(d_n),
                    "guard_level": float(guard_level),
                },
            )
        )
        return {
            "selected_action": selected_action,
            "preferred_actions": preferred,
            "approach": app,
            "confidence": float(conf),
            "action_scores": {k: float(v) for k, v in a_scores},
            "selected_technique": selected_tech,
            "technique_scores": t_scores,
            "technique_instruction": str(self.TECHNIQUE_HINTS.get(selected_tech, "")),
            "stage": stage,
            "spacing_due": spacing_due,
            "mix_ratios": mix_ratios,
            "mix_targets": mix_targets,
            "lecture_block": bool(lecture_block),
            "domain_id": str(dkey),
            "global_weight": float(g_w),
            "domain_n": float(d_n),
            "guard_level": float(guard_level),
        }

    def observe_turn(
        self,
        *,
        action_name: str,
        bloom_target: str,
        quality: float,
        reward: float,
        mastery: float,
        focus: float,
        concept_id: str,
        pending_assessment: bool,
        chosen_technique: str = "",
        step_in_episode: int = 0,
        uncertainty: float = 0.5,
        sprint_enabled: bool = False,
        step_minutes: float = 2.5,
        rubric_delta: Optional[float] = None,
        retention_delta: Optional[float] = None,
        domain_id: str = "",
        domain_features: Optional[Dict[str, Any]] = None,
    ) -> None:
        q = _clamp(float(quality))
        r = float(reward)
        has_delta = bool((rubric_delta is not None) or (retention_delta is not None))
        rd = 0.0 if rubric_delta is None else float(rubric_delta)
        td = 0.0 if retention_delta is None else float(retention_delta)
        rd_u = _delta_to_unit(rubric_delta, float(os.environ.get("THRONGLET_STRATEGY_RUBRIC_DELTA_SCALE", "0.30")))
        td_u = _delta_to_unit(retention_delta, float(os.environ.get("THRONGLET_STRATEGY_RETENTION_DELTA_SCALE", "0.20")))
        delta_mix = float(os.environ.get("THRONGLET_STRATEGY_DELTA_MIX", "0.34"))
        delta_mix = _clamp(delta_mix, 0.0, 0.75)
        q_eff = _clamp((1.0 - delta_mix) * q + delta_mix * (0.55 * rd_u + 0.45 * td_u))
        r_eff = float(r + 0.18 * rd + 0.24 * td)
        a = str(action_name or "").strip().upper()
        b = str(bloom_target or "").strip().lower()
        if b not in {x.value for x in BloomLevel}:
            b = BloomLevel.UNDERSTAND.value
        t = str(chosen_technique or self.action_to_technique(a, fallback=self.last_technique or "retrieval_practice")).strip().lower()
        if t not in self.TECHNIQUE_PRIOR:
            t = self.action_to_technique(a)
        self._update_stat(self.approach_stats, self.action_to_approach(a), q_eff, r_eff)
        self._update_stat(self.action_stats, a, q_eff, r_eff)
        self._update_stat(self.bloom_stats, b, q_eff, r_eff)
        self._update_stat(self.technique_stats, t, q_eff, r_eff)
        if self.last_bloom:
            self._update_stat(self.transition_stats, f"{self.last_bloom}->{b}", q_eff, r_eff)
        dkey = self._domain_key(domain_id, domain_features)
        drow = self._domain_bucket(dkey, create=True)
        d_approach = dict((drow.get("approach_stats") or {}))
        d_action = dict((drow.get("action_stats") or {}))
        d_bloom = dict((drow.get("bloom_stats") or {}))
        d_transition = dict((drow.get("transition_stats") or {}))
        d_technique = dict((drow.get("technique_stats") or {}))
        self._update_stat(d_approach, self.action_to_approach(a), q_eff, r_eff)
        self._update_stat(d_action, a, q_eff, r_eff)
        self._update_stat(d_bloom, b, q_eff, r_eff)
        self._update_stat(d_technique, t, q_eff, r_eff)
        if self.last_bloom:
            self._update_stat(d_transition, f"{self.last_bloom}->{b}", q_eff, r_eff)
        drow["approach_stats"] = d_approach
        drow["action_stats"] = d_action
        drow["bloom_stats"] = d_bloom
        drow["transition_stats"] = d_transition
        drow["technique_stats"] = d_technique
        drow["n"] = float(drow.get("n") or 0.0) + 1.0
        drow["last_ts"] = float(time.time())
        if isinstance(domain_features, dict) and domain_features:
            keep = {}
            for k in ("domain", "concept_prefix", "source_group", "tags"):
                if k in domain_features:
                    keep[k] = domain_features.get(k)
            drow["features"] = keep
        guard = dict(drow.get("guard") or {"level": 0.0, "bad_streak": 0.0, "good_streak": 0.0, "last_signal": 0.0})
        if bool(self.transfer_guard_enabled) and has_delta:
            signal = float(0.55 * rd + 0.45 * td)
            neg_thr = float(self.transfer_guard_neg_threshold)
            pos_thr = float(self.transfer_guard_pos_threshold)
            bad = float(guard.get("bad_streak") or 0.0)
            good = float(guard.get("good_streak") or 0.0)
            level = _clamp(float(guard.get("level") or 0.0))
            if signal <= neg_thr:
                bad += 1.0
                good = 0.0
            elif signal >= pos_thr:
                good += 1.0
                bad = 0.0
            else:
                bad = max(0.0, bad * 0.85)
                good = max(0.0, good * 0.85)
            if bad >= float(self.transfer_guard_trigger):
                level = _clamp(level + float(self.transfer_guard_up))
                bad = max(0.0, bad - float(self.transfer_guard_trigger) + 1.0)
            if good >= float(self.transfer_guard_recover):
                level = _clamp(level - float(self.transfer_guard_down))
                good = max(0.0, good - float(self.transfer_guard_recover) + 1.0)
            guard.update({"level": float(level), "bad_streak": float(bad), "good_streak": float(good), "last_signal": float(signal)})
        drow["guard"] = guard
        self.domain_stats[str(dkey)] = drow
        self._prune_domains()
        self.last_bloom = b
        self.last_technique = t
        row = self._spacing_row(concept_id)
        step = float(max(0, int(step_in_episode)))
        interval = float(max(2.0, float(row.get("interval") or 3.0)))
        streak = float(max(0.0, float(row.get("streak") or 0.0)))
        retrieval_like = bool(t in self.RETRIEVAL_FAMILY or a in {"ASK_CHECKPOINT_QUIZ", "SPACED_RECALL", "ASK_STUDENT_TO_TEACH_BACK"})
        if retrieval_like:
            if bool(sprint_enabled):
                # Compressed in-session spacing schedule ~15m -> 45m -> 120m.
                step_min = max(0.35, min(12.0, float(step_minutes or 2.5)))
                stage = int(float(row.get("sprint_stage") or 0.0))
                if q_eff >= 0.75:
                    streak += 1.0
                    stage = min(2, stage + 1)
                elif q_eff >= 0.55:
                    streak = max(1.0, streak)
                else:
                    streak = 0.0
                    stage = 0
                mins = [15.0, 45.0, 120.0]
                target_min = mins[min(2, max(0, stage))]
                if q_eff < 0.55:
                    target_min = 6.0
                interval = max(2.0, float(target_min / max(0.35, step_min)))
                row["sprint_stage"] = float(stage)
            else:
                if q_eff >= 0.75:
                    streak += 1.0
                    interval = min(80.0, max(interval + 1.0, interval * 1.7))
                elif q_eff >= 0.55:
                    streak = max(1.0, streak)
                    interval = min(60.0, max(3.0, interval * 1.25 + 1.0))
                else:
                    streak = 0.0
                    interval = max(2.0, interval * 0.55)
        row.update({"interval": float(interval), "due_step": float(step + interval), "last_step": step, "last_q": float(q_eff), "streak": float(streak)})
        self.spacing_schedule[str(concept_id or "__global__").strip().lower() or "__global__"] = row
        ema = 0.10
        self.learn_state["updates"] = float(self.learn_state.get("updates", 0.0) or 0.0) + 1.0
        self.learn_state["quality_ema"] = (1.0 - ema) * float(self.learn_state.get("quality_ema", 0.5) or 0.5) + ema * float(q_eff)
        self.learn_state["reward_ema"] = (1.0 - ema) * float(self.learn_state.get("reward_ema", 0.0) or 0.0) + ema * float(r_eff)
        self.learn_state["rubric_delta_ema"] = (1.0 - ema) * float(self.learn_state.get("rubric_delta_ema", 0.0) or 0.0) + ema * float(rd)
        self.learn_state["retention_delta_ema"] = (1.0 - ema) * float(self.learn_state.get("retention_delta_ema", 0.0) or 0.0) + ema * float(td)
        self.total_updates += 1
        self._record(
            StrategyDecision(
                ts=time.time(),
                mode="learn",
                selected=a,
                confidence=float(q_eff),
                rationale=[f"technique={t}", f"bloom={b}", f"concept={concept_id}"],
                evidence={
                    "quality": q_eff,
                    "reward": r_eff,
                    "quality_raw": q,
                    "reward_raw": r,
                    "rubric_delta": float(rd),
                    "retention_delta": float(td),
                    "rubric_delta_unit": float(rd_u),
                    "retention_delta_unit": float(td_u),
                    "mastery": float(mastery),
                    "focus": float(focus),
                    "uncertainty": float(_clamp(uncertainty)),
                    "pending_assessment": bool(pending_assessment),
                    "domain_id": str(dkey),
                    "guard_level": float(self._guard_level(drow)),
                    "spacing": dict(row),
                },
            )
        )

    def payload(self) -> Dict[str, Any]:
        top_approach = max(self.approach_stats.items(), key=lambda kv: float((kv[1] or {}).get("mean_q", 0.0)), default=("", {"mean_q": 0.0}))
        top_tech = max(self.technique_stats.items(), key=lambda kv: float((kv[1] or {}).get("mean_q", 0.0)), default=("", {"mean_q": 0.0}))
        return {
            "enabled": bool(self.enabled),
            "profile_id": self.profile_id,
            "total_updates": int(self.total_updates),
            "domain_count": int(len(self.domain_stats)),
            "domain_blend_global_max": float(self.domain_blend_global_max),
            "domain_blend_global_min": float(self.domain_blend_global_min),
            "domain_warmup": float(self.domain_warmup),
            "transfer_guard_enabled": bool(self.transfer_guard_enabled),
            "transfer_guard_max_penalty": float(self.transfer_guard_max_penalty),
            "transfer_local_explore_bonus": float(self.transfer_local_explore_bonus),
            "top_approach": str(top_approach[0]),
            "top_approach_score": float((top_approach[1] or {}).get("mean_q", 0.0)),
            "top_technique": str(top_tech[0]),
            "top_technique_score": float((top_tech[1] or {}).get("mean_q", 0.0)),
            "approach_stats": dict(self.approach_stats),
            "technique_stats": dict(self.technique_stats),
            "bloom_stats": dict(self.bloom_stats),
            "transition_stats": dict(self.transition_stats),
            "spacing_schedule": dict(self.spacing_schedule),
            "learn_state": dict(self.learn_state),
            "top_domains": self._top_domains(limit=6),
            "last_bloom": str(self.last_bloom or ""),
            "last_technique": str(self.last_technique or ""),
            "last_decision": (asdict(self.last_decision) if self.last_decision is not None else None),
            "history": len(self.history),
        }

    def render_context(self, *, max_chars: int = 900) -> str:
        p = self.payload()
        rows = ["OUTER_TUTOR_STRATEGY_STATE:"]
        rows.append(
            f"enabled={p.get('enabled')} updates={p.get('total_updates')} top_approach={p.get('top_approach') or '-'} top_technique={p.get('top_technique') or '-'}"
        )
        rows.append(
            f"domains={int(p.get('domain_count') or 0)} gw=[{float(p.get('domain_blend_global_min') or 0.0):.2f},{float(p.get('domain_blend_global_max') or 0.0):.2f}] warmup={float(p.get('domain_warmup') or 0.0):.0f}"
        )
        rows.append(
            "transfer_guard "
            + f"enabled={bool(p.get('transfer_guard_enabled'))} "
            + f"max_penalty={float(p.get('transfer_guard_max_penalty') or 0.0):.2f} "
            + f"local_explore={float(p.get('transfer_local_explore_bonus') or 0.0):.2f}"
        )
        ls = dict(p.get("learn_state") or {})
        if ls:
            rows.append(
                "learn "
                + f"q_ema={float(ls.get('quality_ema', 0.0)):.2f} "
                + f"r_ema={float(ls.get('reward_ema', 0.0)):.2f} "
                + f"rubric_d_ema={float(ls.get('rubric_delta_ema', 0.0)):.3f} "
                + f"ret_d_ema={float(ls.get('retention_delta_ema', 0.0)):.3f}"
            )
        t_stats = dict(p.get("technique_stats") or {})
        if t_stats:
            parts = []
            for k, row in sorted(t_stats.items(), key=lambda kv: float((kv[1] or {}).get("mean_q", 0.0)), reverse=True)[:6]:
                parts.append(f"{k}:q={float((row or {}).get('mean_q', 0.0)):.2f}/n={int(float((row or {}).get('n', 0.0)))}")
            rows.append("techniques " + ", ".join(parts))
        rows.append(f"spacing concepts={len(dict(p.get('spacing_schedule') or {}))}")
        if self.last_decision is not None:
            rows.append(f"last mode={self.last_decision.mode} selected={self.last_decision.selected} conf={self.last_decision.confidence:.2f}")
        top_domains = list(p.get("top_domains") or [])
        if top_domains:
            parts = []
            for d in top_domains[:4]:
                parts.append(
                    f"{str(d.get('domain') or '')}:n={float(d.get('n') or 0.0):.0f}/gw={float(d.get('global_weight') or 0.0):.2f}/g={float(d.get('guard_level') or 0.0):.2f}"
                )
            rows.append("domain_top " + ", ".join(parts))
        out = "\n".join(rows)
        return out[: max(120, int(max_chars))]
