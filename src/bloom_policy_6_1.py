"""Bloom level policies  

Includes a simple heuristic policy and an adaptive sequence-aware bandit policy.

The adaptive policy learns per-user/per-concept Bloom transitions and reuses a "golden" sequence while automatically increasing exploration under drift.

TO BE DONE AGAIN , check the heuristics and review the golden sequence again , it might not be such a good idea
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from contracts_6_1 import BloomLevel, BloomState, StudentProfile, rolling_mean, clamp01


_BLOOM_ORDER: Tuple[BloomLevel, ...] = (
    BloomLevel.REMEMBER,
    BloomLevel.UNDERSTAND,
    BloomLevel.APPLY,
    BloomLevel.ANALYZE,
    BloomLevel.EVALUATE,
    BloomLevel.CREATE,
)


def _env_bool(name: str, default: str = "0") -> bool:
    return str(os.environ.get(name, default)).strip().lower() in {"1", "true", "yes", "on"}


def _bloom_idx(level: BloomLevel) -> int:
    try:
        return _BLOOM_ORDER.index(level)
    except Exception:
        return 0


def _safe_id(text: Any, fallback: str) -> str:
    t = str(text or "").strip().lower()
    if not t:
        return fallback
    out: List[str] = []
    for ch in t:
        if ch.isalnum() or ch in ("_", "-", ".", "/"):
            out.append(ch)
        else:
            out.append("_")
    norm = "".join(out).strip("_")
    return norm[:96] if norm else fallback


def _to_level(value: Any) -> Optional[BloomLevel]:
    if isinstance(value, BloomLevel):
        return value
    if value is None:
        return None
    s = str(value).strip().lower()
    for lv in _BLOOM_ORDER:
        if s == lv.value:
            return lv
    return None


def _apply_focus_gate(level: BloomLevel, focus_score: Optional[float]) -> BloomLevel:
    if focus_score is None:
        return level
    try:
        fs = float(focus_score)
    except Exception:
        return level
    if fs < 0.35:
        return BloomLevel.REMEMBER if level == BloomLevel.REMEMBER else BloomLevel.UNDERSTAND
    if fs < 0.70 and level in {BloomLevel.ANALYZE, BloomLevel.EVALUATE, BloomLevel.CREATE}:
        return BloomLevel.APPLY
    return level


def initial_level_from_diagnostic(score: float) -> BloomLevel:
    score = clamp01(score)
    if score < 0.35:
        return BloomLevel.REMEMBER
    if score < 0.60:
        return BloomLevel.UNDERSTAND
    if score < 0.80:
        return BloomLevel.APPLY
    return BloomLevel.ANALYZE


@dataclass
class ExtractedBloomPath:
    """Human-readable Bloom trajectory extracted from a learned policy."""

    levels: List[BloomLevel]
    expected_gain: float
    confidence: float
    support: int


class BloomPolicy:
    def choose_next_level(
        self,
        concept_id: str,
        bloom_state: BloomState,
        mastery: float,
        student_profile: StudentProfile,
        recent_scores: List[float],
        focus_score: Optional[float] = None,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> BloomLevel:
        raise NotImplementedError


class SimplePersonalizedBloomPolicy(BloomPolicy):
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def choose_next_level(
        self,
        concept_id: str,
        bloom_state: BloomState,
        mastery: float,
        student_profile: StudentProfile,
        recent_scores: List[float],
        focus_score: Optional[float] = None,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> BloomLevel:
        avg_score = rolling_mean(recent_scores, k=5)
        stuck = bloom_state.stuck >= 2
        if mastery < 0.3 or avg_score < 0.35 or stuck:
            level = BloomLevel.REMEMBER if self.rng.random() < 0.5 else BloomLevel.UNDERSTAND
            return _apply_focus_gate(level, focus_score)
        if mastery < 0.6:
            level = BloomLevel.UNDERSTAND if self.rng.random() < 0.5 else BloomLevel.APPLY
            return _apply_focus_gate(level, focus_score)
        if mastery < 0.85:
            level = BloomLevel.APPLY if self.rng.random() < 0.6 else BloomLevel.ANALYZE
            return _apply_focus_gate(level, focus_score)
        level = BloomLevel.ANALYZE if self.rng.random() < 0.7 else BloomLevel.EVALUATE
        return _apply_focus_gate(level, focus_score)


class BanditBloomPolicy(BloomPolicy):
    """Adaptive sequence-aware Bloom policy.

    Learns from two signals:
    - Node reward: context -> next Bloom level quality.
    - Transition reward: context + previous Bloom -> next Bloom quality.

    Personalization scope is per (profile_id, concept_id) with coarse mastery/stuck
    bins and deterministic backoff to broader scopes when support is sparse.

    A cached "golden" sequence is maintained per learner/concept and reused when
    confidence is high; drift raises exploration to adapt sequence choices.
    """

    def __init__(self, epsilon: float = 0.08, seed: int = 0):
        self.paper_mode = _env_bool("THRONGLET_BLOOM_PAPER_MODE")
        if self.paper_mode and "THRONGLET_BLOOM_EPSILON" not in os.environ:
            epsilon = 0.20
        else:
            epsilon = float(os.environ.get("THRONGLET_BLOOM_EPSILON", epsilon))
        self.epsilon = float(max(0.01, min(0.50, epsilon)))
        self.seed = int(seed)
        self.rng = random.Random(self.seed)

        node_default = "0.40" if self.paper_mode else "0.30"
        trans_default = "0.60" if self.paper_mode else "0.70"
        self.node_weight = float(max(0.0, min(1.0, float(os.environ.get("THRONGLET_BLOOM_NODE_WEIGHT", node_default)))))
        self.transition_weight = float(max(0.0, min(1.0, float(os.environ.get("THRONGLET_BLOOM_TRANS_WEIGHT", trans_default)))))
        denom = max(1e-6, self.node_weight + self.transition_weight)
        self.node_weight /= denom
        self.transition_weight /= denom

        self.ucb_c = float(max(0.0, min(0.6, float(os.environ.get("THRONGLET_BLOOM_UCB_C", "0.10")))))
        mode = str(os.environ.get("THRONGLET_BLOOM_TRANS_SELECT", "thompson")).strip().lower()
        self.transition_select_mode = mode if mode in {"thompson", "ucb"} else "thompson"
        trans_ucb_default = "1.0" if self.paper_mode else "0.26"
        self.transition_ucb_c = float(max(0.0, min(1.2, float(os.environ.get("THRONGLET_BLOOM_TRANS_UCB_C", trans_ucb_default)))))
        self.paper_dynamic_ucb = self.paper_mode and _env_bool("THRONGLET_BLOOM_PAPER_DYNAMIC_UCB", "1")
        self.paper_reward_window = int(max(4, min(200, int(os.environ.get("THRONGLET_BLOOM_PAPER_REWARD_WINDOW", "20")))))
        self.paper_variance_threshold = float(max(0.0, float(os.environ.get("THRONGLET_BLOOM_PAPER_VAR_THRESH", "0.25"))))
        self.paper_shift_threshold = float(max(0.0, float(os.environ.get("THRONGLET_BLOOM_PAPER_SHIFT_THRESH", "0.10"))))
        self.paper_support_min = float(max(1.0, min(200.0, float(os.environ.get("THRONGLET_BLOOM_PAPER_SUPPORT_MIN", "5")))))
        self.paper_transition_mode = "thompson"
        self.paper_ucb_quiet = 0
        self.reward_running_mean = 0.0
        self.reward_running_count = 0.0
        self.reward_history: List[float] = []
        self.refresh_every = int(max(2, min(32, int(os.environ.get("THRONGLET_BLOOM_GOLDEN_REFRESH_EVERY", "6")))))
        self.min_support_for_golden = float(max(1.0, min(200.0, float(os.environ.get("THRONGLET_BLOOM_GOLDEN_MIN_SUPPORT", "4")))))
        self.min_conf_for_golden = float(max(0.35, min(0.95, float(os.environ.get("THRONGLET_BLOOM_GOLDEN_MIN_CONF", "0.58")))))
        self.golden_top_k = int(max(1, min(6, int(os.environ.get("THRONGLET_BLOOM_GOLDEN_TOPK", "3")))))
        self.golden_explore_min = float(max(0.05, min(0.40, float(os.environ.get("THRONGLET_BLOOM_GOLDEN_EXPLORE_MIN", "0.15")))))
        self.golden_explore_max = float(max(0.08, min(0.50, float(os.environ.get("THRONGLET_BLOOM_GOLDEN_EXPLORE_MAX", "0.20")))))
        if self.golden_explore_min > self.golden_explore_max:
            self.golden_explore_min = self.golden_explore_max
        self.drift_neg_threshold = float(os.environ.get("THRONGLET_BLOOM_DRIFT_NEG_THRESH", "-0.02"))
        self.drift_pos_threshold = float(os.environ.get("THRONGLET_BLOOM_DRIFT_POS_THRESH", "0.02"))

        self.rewards: Dict[str, float] = {}
        self.counts: Dict[str, float] = {}
        self.transition_rewards: Dict[str, float] = {}
        self.transition_counts: Dict[str, float] = {}
        self.transition_success: Dict[str, float] = {}
        self.transition_trials: Dict[str, float] = {}

        self.scope_quality_ema: Dict[str, float] = {}
        self.scope_bad_streak: Dict[str, int] = {}
        self.scope_good_streak: Dict[str, int] = {}
        self.scope_drift: Dict[str, float] = {}
        self.scope_updates: Dict[str, int] = {}
        self.scope_repeat_no_gain_streak: Dict[str, int] = {}

        self.golden_sequences: Dict[str, Dict[str, Any]] = {}
        self.golden_sequence_memory: Dict[str, List[Dict[str, Any]]] = {}
        self._pending_prev: Dict[str, BloomLevel] = {}
        self._last_decision: Dict[str, Any] = {}

    # ---------- Context/scopes ----------
    def _profile_id(self, student_profile: Optional[StudentProfile]) -> str:
        pid = getattr(student_profile, "student_id", "anon") if student_profile is not None else "anon"
        return _safe_id(pid, "anon")

    def _concept_id(self, concept_id: str) -> str:
        return _safe_id(concept_id, "general")

    def _ctx_bins(self, mastery: float, stuck: int) -> Tuple[int, int]:
        m = max(0.0, min(0.999, float(mastery)))
        mbin = int(m * 4)
        sbin = 1 if int(stuck) >= 2 else 0
        return int(mbin), int(sbin)

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return float(default)

    @staticmethod
    def _bin3(value: float, low: float, high: float) -> int:
        v = float(value)
        if v < float(low):
            return 0
        if v < float(high):
            return 1
        return 2

    def _concept_state_tag(self, concept_state: Optional[Dict[str, Any]]) -> str:
        if not isinstance(concept_state, dict) or not concept_state:
            return "f=1|u=1|l=1"
        focus = self._safe_float(
            concept_state.get("focus_score", concept_state.get("focus", 0.5)),
            0.5,
        )
        unc = self._safe_float(
            concept_state.get("uncertainty", concept_state.get("strategy_uncertainty", 0.5)),
            0.5,
        )
        prereq = max(0.0, self._safe_float(concept_state.get("prereq_count", 0.0), 0.0))
        evidence = max(0.0, self._safe_float(concept_state.get("evidence_count", 0.0), 0.0))
        depth = max(0.0, self._safe_float(concept_state.get("concept_depth", 0.0), 0.0))
        need_break = bool(concept_state.get("need_break") or False)
        # Load bin summarizes cognitive load/readiness pressure.
        load_raw = 0.30 * min(1.0, prereq / 2.0) + 0.25 * min(1.0, depth / 3.0) + 0.20 * (1.0 if need_break else 0.0)
        load_raw += 0.25 * (1.0 if evidence < 1.0 else 0.0)
        fbin = self._bin3(focus, 0.40, 0.75)
        ubin = self._bin3(unc, 0.35, 0.65)
        lbin = self._bin3(load_raw, 0.35, 0.70)
        return f"f={int(fbin)}|u={int(ubin)}|l={int(lbin)}"

    def _concept_cluster(self, concept_id: str) -> str:
        raw = str(self._concept_id(concept_id or "")).strip().lower()
        if not raw:
            return "general"
        parts = [raw]
        for sep in ("|", "/", ".", "-", "_"):
            nxt: List[str] = []
            for p in parts:
                nxt.extend([x for x in p.split(sep) if x])
            parts = nxt
        generic = {"concept", "concepts", "topic", "module", "lesson"}
        tokens = [p for p in parts if p and p not in generic]
        if not tokens:
            tokens = [raw]
        cluster = "_".join(tokens[:2])
        return _safe_id(cluster, "general")

    def _readiness_band(self, *, mastery: float, uncertainty: float, stuck: int) -> str:
        m = max(0.0, min(1.0, float(mastery)))
        u = max(0.0, min(1.0, float(uncertainty)))
        s = int(stuck)
        if s >= 2 or m < 0.45 or u > 0.65:
            return "r0_low"
        if m < 0.75 or u > 0.40:
            return "r1_mid"
        return "r2_high"

    def _context_signature(
        self,
        *,
        profile_id: str,
        concept_id: str,
        mastery: float,
        stuck: int,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> str:
        unc = 0.5
        if isinstance(concept_state, dict):
            unc = self._safe_float(
                concept_state.get("uncertainty", concept_state.get("strategy_uncertainty", 0.5)),
                0.5,
            )
        cluster = self._concept_cluster(concept_id)
        band = self._readiness_band(mastery=float(mastery), uncertainty=float(unc), stuck=int(stuck))
        return f"p={str(profile_id)}|cc={cluster}|rb={band}"

    def _scope_concept(self, profile_id: str, concept_id: str) -> str:
        return f"p={profile_id}|c={concept_id}"

    def _scope_exact(self, profile_id: str, concept_id: str, mbin: int, sbin: int, state_tag: str = "") -> str:
        base = f"{self._scope_concept(profile_id, concept_id)}|m={int(mbin)}|s={int(sbin)}"
        st = str(state_tag or "").strip()
        return f"{base}|cs={st}" if st else base

    def _scope_profile(self, profile_id: str, mbin: int, sbin: int, state_tag: str = "") -> str:
        base = f"p={profile_id}|c=*|m={int(mbin)}|s={int(sbin)}"
        st = str(state_tag or "").strip()
        return f"{base}|cs={st}" if st else base

    def _scope_concept_bin(self, concept_id: str, mbin: int, sbin: int, state_tag: str = "") -> str:
        base = f"p=*|c={concept_id}|m={int(mbin)}|s={int(sbin)}"
        st = str(state_tag or "").strip()
        return f"{base}|cs={st}" if st else base

    def _scope_global(self, mbin: int, sbin: int, state_tag: str = "") -> str:
        base = f"p=*|c=*|m={int(mbin)}|s={int(sbin)}"
        st = str(state_tag or "").strip()
        return f"{base}|cs={st}" if st else base

    def _scope_candidates(
        self,
        profile_id: str,
        concept_id: str,
        mbin: int,
        sbin: int,
        state_tag: str = "",
    ) -> List[str]:
        st = str(state_tag or "").strip()
        if not st:
            return [
                self._scope_exact(profile_id, concept_id, mbin, sbin),
                self._scope_profile(profile_id, mbin, sbin),
                self._scope_concept_bin(concept_id, mbin, sbin),
                self._scope_global(mbin, sbin),
            ]
        return [
            self._scope_exact(profile_id, concept_id, mbin, sbin, st),
            self._scope_exact(profile_id, concept_id, mbin, sbin, ""),
            self._scope_profile(profile_id, mbin, sbin, st),
            self._scope_concept_bin(concept_id, mbin, sbin, st),
            self._scope_profile(profile_id, mbin, sbin, ""),
            self._scope_concept_bin(concept_id, mbin, sbin, ""),
            self._scope_global(mbin, sbin, st),
            self._scope_global(mbin, sbin, ""),
        ]

    @staticmethod
    def _node_key(scope: str, level: BloomLevel) -> str:
        return f"{scope}|lv={level.value}"

    @staticmethod
    def _transition_key(scope: str, prev_level: BloomLevel, next_level: BloomLevel) -> str:
        return f"{scope}|tr={prev_level.value}->{next_level.value}"

    @staticmethod
    def _mean_count(sum_map: Dict[str, float], count_map: Dict[str, float], key: str) -> Tuple[float, float]:
        cnt = float(count_map.get(key, 0.0) or 0.0)
        if cnt <= 0.0:
            return 0.0, 0.0
        total = float(sum_map.get(key, 0.0) or 0.0)
        return float(total / max(1e-9, cnt)), float(cnt)

    @staticmethod
    def _weighted_backoff_mean_count(
        sum_map: Dict[str, float],
        count_map: Dict[str, float],
        keys: List[str],
        weights: Optional[List[float]] = None,
    ) -> Tuple[float, float]:
        if not keys:
            return 0.0, 0.0
        if weights is None or len(weights) != len(keys):
            weights = [1.0 for _ in keys]
        s_acc = 0.0
        c_acc = 0.0
        for key, w in zip(keys, weights):
            mean, cnt = BanditBloomPolicy._mean_count(sum_map, count_map, key)
            if cnt <= 0.0:
                continue
            ww = float(max(0.0, w))
            s_acc += ww * mean * cnt
            c_acc += ww * cnt
        if c_acc <= 0.0:
            return 0.0, 0.0
        return float(s_acc / c_acc), float(c_acc)

    @staticmethod
    def _add_reward(sum_map: Dict[str, float], count_map: Dict[str, float], key: str, reward: float, weight: float) -> None:
        w = float(max(0.0, weight))
        if w <= 0.0:
            return
        sum_map[key] = float(sum_map.get(key, 0.0) or 0.0) + float(reward) * w
        count_map[key] = float(count_map.get(key, 0.0) or 0.0) + w

    # ---------- Estimators ----------
    def _node_stats(
        self,
        *,
        profile_id: str,
        concept_id: str,
        mbin: int,
        sbin: int,
        level: BloomLevel,
        state_tag: str = "",
    ) -> Tuple[float, float]:
        scopes = self._scope_candidates(profile_id, concept_id, mbin, sbin, state_tag=state_tag)
        keys = [self._node_key(sc, level) for sc in scopes]
        if len(keys) <= 4:
            w = [1.0, 0.7, 0.7, 0.45]
        else:
            w = [1.0, 0.85, 0.72, 0.72, 0.62, 0.62, 0.50, 0.40]
        return self._weighted_backoff_mean_count(self.rewards, self.counts, keys, weights=w)

    def _transition_stats(
        self,
        *,
        profile_id: str,
        concept_id: str,
        mbin: int,
        sbin: int,
        prev_level: BloomLevel,
        next_level: BloomLevel,
        state_tag: str = "",
    ) -> Tuple[float, float]:
        scopes = self._scope_candidates(profile_id, concept_id, mbin, sbin, state_tag=state_tag)
        keys = [self._transition_key(sc, prev_level, next_level) for sc in scopes]
        if len(keys) <= 4:
            w = [1.0, 0.8, 0.8, 0.55]
        else:
            w = [1.0, 0.88, 0.80, 0.80, 0.68, 0.68, 0.56, 0.46]
        return self._weighted_backoff_mean_count(
            self.transition_rewards,
            self.transition_counts,
            keys,
            weights=w,
        )

    def _transition_success_trials(
        self,
        *,
        profile_id: str,
        concept_id: str,
        mbin: int,
        sbin: int,
        prev_level: BloomLevel,
        next_level: BloomLevel,
        state_tag: str = "",
    ) -> Tuple[float, float]:
        scopes = self._scope_candidates(profile_id, concept_id, mbin, sbin, state_tag=state_tag)
        if len(scopes) <= 4:
            weights = [1.0, 0.8, 0.8, 0.55]
        else:
            weights = [1.0, 0.88, 0.80, 0.80, 0.68, 0.68, 0.56, 0.46]
        succ = 0.0
        trials = 0.0
        for sc, w in zip(scopes, weights):
            key = self._transition_key(sc, prev_level, next_level)
            ww = float(max(0.0, w))
            succ += ww * float(self.transition_success.get(key, 0.0) or 0.0)
            trials += ww * float(self.transition_trials.get(key, 0.0) or 0.0)
        return float(max(0.0, succ)), float(max(0.0, trials))

    def _active_transition_select_mode(self) -> str:
        if self.paper_mode and self.paper_dynamic_ucb:
            return str(self.paper_transition_mode)
        return str(self.transition_select_mode)

    def _observe_paper_reward(self, reward: float) -> None:
        if not self.paper_mode:
            return
        r = float(max(-1.0, min(1.0, float(reward))))
        n = float(self.reward_running_count)
        self.reward_running_mean = float((self.reward_running_mean * n + r) / max(1.0, n + 1.0))
        self.reward_running_count = float(n + 1.0)
        self.reward_history.append(r)
        max_hist = max(2 * int(self.paper_reward_window), 4)
        if len(self.reward_history) > max_hist:
            del self.reward_history[: len(self.reward_history) - max_hist]
        if not self.paper_dynamic_ucb:
            return

        w = int(self.paper_reward_window)
        recent = list(self.reward_history[-w:])
        var = 0.0
        if len(recent) >= 2:
            mu = sum(recent) / float(len(recent))
            var = sum((x - mu) * (x - mu) for x in recent) / float(max(1, len(recent) - 1))

        shift = 0.0
        if len(self.reward_history) >= 2 * w:
            rows = list(self.reward_history[-2 * w:])
            left = rows[:w]
            right = rows[w:]
            shift = abs((sum(right) / float(max(1, len(right)))) - (sum(left) / float(max(1, len(left)))))

        should_ucb = bool(var > float(self.paper_variance_threshold) or shift > float(self.paper_shift_threshold))
        if should_ucb:
            self.paper_transition_mode = "ucb"
            self.paper_ucb_quiet = 0
            return
        if self.paper_transition_mode == "ucb":
            self.paper_ucb_quiet += 1
            if self.paper_ucb_quiet >= w:
                self.paper_transition_mode = "thompson"
                self.paper_ucb_quiet = 0

    def _transition_value(
        self,
        *,
        profile_id: str,
        concept_id: str,
        mbin: int,
        sbin: int,
        prev_level: BloomLevel,
        next_level: BloomLevel,
        state_tag: str = "",
    ) -> Tuple[float, float, float]:
        tr_mean, tr_cnt = self._transition_stats(
            profile_id=profile_id,
            concept_id=concept_id,
            mbin=mbin,
            sbin=sbin,
            prev_level=prev_level,
            next_level=next_level,
            state_tag=state_tag,
        )
        succ, trials = self._transition_success_trials(
            profile_id=profile_id,
            concept_id=concept_id,
            mbin=mbin,
            sbin=sbin,
            prev_level=prev_level,
            next_level=next_level,
            state_tag=state_tag,
        )
        if float(trials) > 0.0:
            a = 1.0 + float(succ)
            b = 1.0 + float(max(0.0, trials - succ))
            mean_prob = float(a / max(1e-9, a + b))
        else:
            mean_prob = clamp01(0.5 + 0.5 * float(tr_mean))
        total_trials = float(max(1.0, sum(float(v) for v in self.transition_trials.values())))
        mode = self._active_transition_select_mode()
        if mode == "ucb":
            explore = float(self.transition_ucb_c * math.sqrt(math.log(1.0 + total_trials) / (1.0 + max(0.0, trials))))
            score = float((2.0 * mean_prob - 1.0) + explore)
        else:
            a = 1.0 + float(succ)
            b = 1.0 + float(max(0.0, trials - succ))
            sample = float(self.rng.betavariate(max(1e-6, a), max(1e-6, b)))
            score = float(2.0 * sample - 1.0)
        return float(score), float(trials), float(mean_prob)

    # ---------- Drift / exploration ----------
    def _dynamic_epsilon(self, *, scope_concept: str, support: float) -> float:
        drift = float(self.scope_drift.get(scope_concept, 0.0) or 0.0)
        bad = float(self.scope_bad_streak.get(scope_concept, 0) or 0)
        good = float(self.scope_good_streak.get(scope_concept, 0) or 0)

        eps = float(self.epsilon)
        eps += 0.18 * max(0.0, min(1.0, drift))
        eps += 0.03 * max(0.0, bad)
        eps -= 0.02 * max(0.0, good)
        support_min = float(self.paper_support_min if self.paper_mode else self.min_support_for_golden)
        if float(support) < support_min:
            eps += 0.06
        return float(max(0.02, min(0.50, eps)))

    def _update_drift(self, *, scope_concept: str, delta: float) -> None:
        d = float(delta)
        prev = float(self.scope_quality_ema.get(scope_concept, 0.0) or 0.0)
        ema = 0.90 * prev + 0.10 * d
        self.scope_quality_ema[scope_concept] = float(ema)

        bad = int(self.scope_bad_streak.get(scope_concept, 0) or 0)
        good = int(self.scope_good_streak.get(scope_concept, 0) or 0)
        drift = float(self.scope_drift.get(scope_concept, 0.0) or 0.0)

        if d <= float(self.drift_neg_threshold):
            bad += 1
            good = max(0, good - 1)
        elif d >= float(self.drift_pos_threshold):
            good += 1
            bad = max(0, bad - 1)
        else:
            bad = max(0, bad - 1)
            good = max(0, good - 1)

        if bad >= 2:
            drift = min(1.0, drift + 0.18)
            bad = max(0, bad - 1)
        if good >= 3:
            drift = max(0.0, drift - 0.10)
            good = max(0, good - 2)

        self.scope_bad_streak[scope_concept] = int(bad)
        self.scope_good_streak[scope_concept] = int(good)
        self.scope_drift[scope_concept] = float(drift)

    # ---------- Golden sequence ----------
    @staticmethod
    def _sequence_key(seq: List[str]) -> str:
        return "->".join([str(x).strip().lower() for x in seq if str(x).strip()])

    @staticmethod
    def _row_last_ts(row: Dict[str, Any]) -> float:
        return float(row.get("updated_ts", 0.0) or 0.0)

    @staticmethod
    def _golden_rank_tuple(row: Dict[str, Any]) -> Tuple[float, float, float, float, str]:
        seq = [str(x).strip().lower() for x in list(row.get("sequence") or []) if str(x).strip()]
        return (
            -float(row.get("expected_gain", 0.0) or 0.0),
            -float(row.get("confidence", 0.0) or 0.0),
            -float(row.get("support", 0.0) or 0.0),
            -float(row.get("updated_ts", 0.0) or 0.0),
            BanditBloomPolicy._sequence_key(seq),
        )

    @staticmethod
    def _next_from_sequence(seq: List[str], prev_level: BloomLevel) -> Optional[BloomLevel]:
        if not seq:
            return None
        pv = str(prev_level.value)
        for i, s in enumerate(seq):
            if str(s) == pv and (i + 1) < len(seq):
                return _to_level(seq[i + 1])
        return _to_level(seq[0])

    def _prune_golden_memory(self, max_signatures: int = 2048) -> None:
        if len(self.golden_sequence_memory) <= int(max_signatures):
            return
        rows = []
        for sig, lst in list(self.golden_sequence_memory.items()):
            seqs = list(lst or [])
            ts = max([self._row_last_ts(r) for r in seqs], default=0.0)
            rows.append((float(ts), str(sig)))
        rows.sort(key=lambda x: x[0])
        drop = max(0, len(rows) - int(max_signatures))
        for _ts, sig in rows[:drop]:
            self.golden_sequence_memory.pop(sig, None)

    def _golden_suggest(
        self,
        *,
        scope_concept: str,
        context_signature: str,
        prev_level: BloomLevel,
    ) -> Tuple[Optional[BloomLevel], Dict[str, Any]]:
        drift = float(self.scope_drift.get(scope_concept, 0.0) or 0.0)
        if drift >= 0.65:
            return None, {"hit": False, "source": "", "reason": "drift_high"}

        mem_rows = list(self.golden_sequence_memory.get(context_signature) or [])
        if mem_rows:
            ranked = sorted(mem_rows, key=self._golden_rank_tuple)
            for idx, row in enumerate(ranked, start=1):
                conf = float(row.get("confidence", 0.0) or 0.0)
                sup = float(row.get("support", 0.0) or 0.0)
                if conf < float(self.min_conf_for_golden) and sup < float(self.min_support_for_golden):
                    continue
                seq = [str(x).strip().lower() for x in (row.get("sequence") or []) if str(x).strip()]
                nxt = self._next_from_sequence(seq, prev_level)
                if nxt is None:
                    continue
                return nxt, {
                    "hit": True,
                    "source": "memory_signature",
                    "rank": int(idx),
                    "context_signature": str(context_signature),
                    "sequence": list(seq),
                    "confidence": float(conf),
                    "support": float(sup),
                    "expected_gain": float(row.get("expected_gain", 0.0) or 0.0),
                }

        # Backward-compatible fallback by (profile, concept).
        row = self.golden_sequences.get(scope_concept)
        if isinstance(row, dict):
            conf = float(row.get("confidence", 0.0) or 0.0)
            sup = float(row.get("support", 0.0) or 0.0)
            if conf >= float(self.min_conf_for_golden) or sup >= float(self.min_support_for_golden):
                seq = [str(x).strip().lower() for x in (row.get("sequence") or []) if str(x).strip()]
                nxt = self._next_from_sequence(seq, prev_level)
                if nxt is not None:
                    return nxt, {
                        "hit": True,
                        "source": "legacy_scope",
                        "rank": 1,
                        "context_signature": str(context_signature),
                        "sequence": list(seq),
                        "confidence": float(conf),
                        "support": float(sup),
                        "expected_gain": float(row.get("expected_gain", 0.0) or 0.0),
                    }

        return None, {"hit": False, "source": "", "reason": "no_match"}

    def _maybe_refresh_golden(
        self,
        *,
        scope_concept: str,
        concept_id: str,
        student_profile: Optional[StudentProfile],
        mastery: float,
        stuck: int,
        start_level: BloomLevel,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        paths = self.extract_paths(
            mastery=mastery,
            stuck=stuck,
            concept_id=concept_id,
            student_profile=student_profile,
            start_level=start_level,
            horizon=4,
            k=max(5, int(self.golden_top_k)),
            beam=10,
            jump_penalty=0.02,
            repeat_penalty=0.02,
            concept_state=concept_state,
        )
        if not paths:
            return
        top = paths[0]
        conf = float(top.confidence)
        sup = int(top.support)
        if conf < float(self.min_conf_for_golden) and sup < int(self.min_support_for_golden):
            return
        profile_id = self._profile_id(student_profile)
        context_signature = self._context_signature(
            profile_id=profile_id,
            concept_id=concept_id,
            mastery=float(mastery),
            stuck=int(stuck),
            concept_state=concept_state,
        )
        now_ts = float(time.time())
        existing = list(self.golden_sequence_memory.get(context_signature) or [])
        merged: Dict[str, Dict[str, Any]] = {}
        for row in existing:
            if not isinstance(row, dict):
                continue
            seq = [str(x).strip().lower() for x in list(row.get("sequence") or []) if str(x).strip()]
            if not seq:
                continue
            key = self._sequence_key(seq)
            merged[key] = {
                "sequence": list(seq),
                "expected_gain": float(row.get("expected_gain", 0.0) or 0.0),
                "confidence": float(row.get("confidence", 0.0) or 0.0),
                "support": float(row.get("support", 0.0) or 0.0),
                "updated_ts": float(row.get("updated_ts", 0.0) or 0.0),
                "context_signature": str(context_signature),
            }
        for p in paths[: max(5, int(self.golden_top_k))]:
            seq = [lv.value for lv in list(p.levels or []) if isinstance(lv, BloomLevel)]
            if not seq:
                continue
            key = self._sequence_key(seq)
            row_new = {
                "sequence": list(seq),
                "expected_gain": float(p.expected_gain),
                "confidence": float(p.confidence),
                "support": float(p.support),
                "updated_ts": float(now_ts),
                "context_signature": str(context_signature),
            }
            prev = merged.get(key)
            if isinstance(prev, dict):
                row_new["expected_gain"] = float(max(float(prev.get("expected_gain", 0.0) or 0.0), float(row_new["expected_gain"])))
                row_new["confidence"] = float(max(float(prev.get("confidence", 0.0) or 0.0), float(row_new["confidence"])))
                row_new["support"] = float(max(float(prev.get("support", 0.0) or 0.0), float(row_new["support"])))
            merged[key] = row_new
        ranked_rows = sorted(list(merged.values()), key=self._golden_rank_tuple)[: int(self.golden_top_k)]
        self.golden_sequence_memory[context_signature] = ranked_rows
        self._prune_golden_memory(max_signatures=2048)

        best = ranked_rows[0]
        self.golden_sequences[scope_concept] = {
            "sequence": list(best.get("sequence") or []),
            "expected_gain": float(best.get("expected_gain", 0.0) or 0.0),
            "confidence": float(best.get("confidence", 0.0) or 0.0),
            "support": float(best.get("support", 0.0) or 0.0),
            "updated_ts": float(best.get("updated_ts", now_ts) or now_ts),
            "drift": float(self.scope_drift.get(scope_concept, 0.0) or 0.0),
            "context_signature": str(context_signature),
        }

    # ---------- Online learning ----------
    def update(
        self,
        mastery: float,
        stuck: int,
        level: BloomLevel,
        delta: float,
        *,
        concept_id: str = "",
        student_profile: Optional[StudentProfile] = None,
        prev_level: Optional[BloomLevel] = None,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        lv = _to_level(level)
        if lv is None:
            return

        profile_id = self._profile_id(student_profile)
        concept_key = self._concept_id(concept_id)
        mbin, sbin = self._ctx_bins(mastery, stuck)
        state_tag = self._concept_state_tag(concept_state)
        scopes = self._scope_candidates(profile_id, concept_key, mbin, sbin, state_tag=state_tag)

        reward = float(delta)
        node_scope_weights = [1.0, 0.80, 0.70, 0.70, 0.55, 0.55, 0.42, 0.35] if len(scopes) > 4 else [1.0, 0.45, 0.45, 0.25]
        for sc, w in zip(scopes, node_scope_weights):
            self._add_reward(self.rewards, self.counts, self._node_key(sc, lv), reward, w)

        scope_concept = self._scope_concept(profile_id, concept_key)
        pv = _to_level(prev_level)
        if pv is None:
            pv = self._pending_prev.get(scope_concept)

        if pv is not None:
            tr_scope_weights = [1.0, 0.88, 0.80, 0.80, 0.68, 0.68, 0.56, 0.46] if len(scopes) > 4 else [1.0, 0.55, 0.55, 0.30]
            if self.paper_mode:
                baseline = float(self.reward_running_mean) if self.reward_running_count > 0.0 else 0.0
                success_prob = 1.0 if float(reward) > baseline else 0.0
            else:
                success_prob = clamp01(0.5 + 0.5 * reward)
            for sc, w in zip(scopes, tr_scope_weights):
                tr_key = self._transition_key(sc, pv, lv)
                self._add_reward(self.transition_rewards, self.transition_counts, tr_key, reward, w)
                ww = float(max(0.0, w))
                if ww <= 0.0:
                    continue
                self.transition_success[tr_key] = float(self.transition_success.get(tr_key, 0.0) or 0.0) + success_prob * ww
                self.transition_trials[tr_key] = float(self.transition_trials.get(tr_key, 0.0) or 0.0) + ww
            if lv == pv and float(reward) <= 0.0:
                self.scope_repeat_no_gain_streak[scope_concept] = int(self.scope_repeat_no_gain_streak.get(scope_concept, 0) or 0) + 1
            else:
                self.scope_repeat_no_gain_streak[scope_concept] = 0
        else:
            self.scope_repeat_no_gain_streak[scope_concept] = int(max(0, int(self.scope_repeat_no_gain_streak.get(scope_concept, 0) or 0) - 1))

        self._update_drift(scope_concept=scope_concept, delta=reward)
        self._observe_paper_reward(reward)
        n = int(self.scope_updates.get(scope_concept, 0) or 0) + 1
        self.scope_updates[scope_concept] = int(n)
        if (not self.paper_mode) and (n % int(self.refresh_every) == 0 or float(self.scope_drift.get(scope_concept, 0.0) or 0.0) > 0.55):
            self._maybe_refresh_golden(
                scope_concept=scope_concept,
                concept_id=concept_key,
                student_profile=student_profile,
                mastery=float(mastery),
                stuck=int(stuck),
                start_level=(pv if pv is not None else lv),
                concept_state=concept_state,
            )

    def _score_level(
        self,
        *,
        profile_id: str,
        concept_id: str,
        mbin: int,
        sbin: int,
        prev_level: BloomLevel,
        level: BloomLevel,
        state_tag: str = "",
    ) -> Tuple[float, float, float, float, float]:
        node_mean, node_cnt = self._node_stats(
            profile_id=profile_id,
            concept_id=concept_id,
            mbin=mbin,
            sbin=sbin,
            level=level,
            state_tag=state_tag,
        )
        tr_mode_score, tr_cnt, _tr_prob = self._transition_value(
            profile_id=profile_id,
            concept_id=concept_id,
            mbin=mbin,
            sbin=sbin,
            prev_level=prev_level,
            next_level=level,
            state_tag=state_tag,
        )
        tr_mean, _tr_cnt_for_mean = self._transition_stats(
            profile_id=profile_id,
            concept_id=concept_id,
            mbin=mbin,
            sbin=sbin,
            prev_level=prev_level,
            next_level=level,
            state_tag=state_tag,
        )

        nw = float(self.node_weight)
        tw = float(self.transition_weight)
        if tr_cnt < 1.0:
            tw *= 0.35
            nw = 1.0 - tw

        support = float(node_cnt + tr_cnt)
        explore = float(self.ucb_c / math.sqrt(1.0 + max(0.0, support)))
        repeat_penalty = 0.02 if level == prev_level else 0.0
        scope_concept = self._scope_concept(profile_id, concept_id)
        repeat_no_gain = int(self.scope_repeat_no_gain_streak.get(scope_concept, 0) or 0)
        if level == prev_level and repeat_no_gain > 3:
            repeat_penalty += float(min(0.22, 0.05 * float(repeat_no_gain - 3)))

        score = nw * float(node_mean) + tw * float(tr_mode_score) + explore - repeat_penalty
        # Prefer smoother transitions over large jumps when evidence is sparse.
        jump = abs(_bloom_idx(level) - _bloom_idx(prev_level))
        if jump >= 3 and tr_cnt < 5.0:
            score -= 0.03 * float(jump)
        return float(score), float(support), float(node_mean), float(tr_mean), float(explore)

    def choose_next_level(
        self,
        concept_id: str,
        bloom_state: BloomState,
        mastery: float,
        student_profile: StudentProfile,
        recent_scores: List[float],
        focus_score: Optional[float] = None,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> BloomLevel:
        profile_id = self._profile_id(student_profile)
        concept_key = self._concept_id(concept_id)
        mbin, sbin = self._ctx_bins(mastery, int(getattr(bloom_state, "stuck", 0) or 0))
        state_tag = self._concept_state_tag(concept_state)

        prev_level = _to_level(getattr(bloom_state, "current", None)) or BloomLevel.REMEMBER
        scope_concept = self._scope_concept(profile_id, concept_key)
        context_signature = self._context_signature(
            profile_id=profile_id,
            concept_id=concept_key,
            mastery=float(mastery),
            stuck=int(getattr(bloom_state, "stuck", 0) or 0),
            concept_state=concept_state,
        )

        # Track pending prev level for delayed update calls.
        self._pending_prev[scope_concept] = prev_level

        levels = list(_BLOOM_ORDER)
        scored: List[Tuple[float, BloomLevel, float, float, float, float]] = []
        for lv in levels:
            s, sup, nm, tm, ex = self._score_level(
                profile_id=profile_id,
                concept_id=concept_key,
                mbin=mbin,
                sbin=sbin,
                prev_level=prev_level,
                level=lv,
                state_tag=state_tag,
            )
            scored.append((s, lv, sup, nm, tm, ex))
        scored.sort(key=lambda x: (x[0], x[2], -_bloom_idx(x[1]), x[1].value), reverse=True)

        best_score, best_lv, best_sup, best_nm, best_tm, _best_ex = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else (best_score - 0.20)

        dyn_eps = self._dynamic_epsilon(scope_concept=scope_concept, support=best_sup)
        effective_eps = float(dyn_eps)

        golden_choice = None
        golden_info: Dict[str, Any] = {}
        if not self.paper_mode:
            golden_choice, golden_info = self._golden_suggest(
                scope_concept=scope_concept,
                context_signature=context_signature,
                prev_level=prev_level,
            )
        if golden_choice is not None:
            effective_eps = float(min(self.golden_explore_max, max(self.golden_explore_min, dyn_eps)))
        route = "bandit"
        picked = best_lv

        if golden_choice is not None and self.rng.random() > effective_eps:
            picked = golden_choice
            route = "golden_memory"

        if self.rng.random() < effective_eps:
            # Exploration over top half to stay useful while adapting.
            half = max(2, len(scored) // 2)
            picked = self.rng.choice([row[1] for row in scored[:half]])
            route = "explore"

        # Focus gate last, for cognitive load control.
        gated = _apply_focus_gate(picked, focus_score)

        margin = float(best_score - second_score)
        margin_norm = clamp01((margin + 0.20) / 0.80)
        support_term = 1.0 - math.exp(-float(max(0.0, best_sup)) / 6.0)
        confidence = clamp01(0.20 + 0.50 * support_term + 0.30 * margin_norm)

        self._last_decision = {
            "route": str(route),
            "profile_id": str(profile_id),
            "concept_id": str(concept_key),
            "prev_level": str(prev_level.value),
            "selected_level": str(gated.value),
            "raw_selected_level": str(picked.value),
            "best_level": str(best_lv.value),
            "best_score": float(best_score),
            "best_node_mean": float(best_nm),
            "best_transition_mean": float(best_tm),
            "best_support": float(best_sup),
            "margin": float(margin),
            "confidence": float(confidence),
            "dynamic_epsilon": float(dyn_eps),
            "effective_epsilon": float(effective_eps),
            "scope_drift": float(self.scope_drift.get(scope_concept, 0.0) or 0.0),
            "repeat_no_gain_streak": int(self.scope_repeat_no_gain_streak.get(scope_concept, 0) or 0),
            "state_tag": str(state_tag),
            "context_signature": str(context_signature),
            "golden": dict(golden_info or {}),
            "golden_memory_count": int(len(list(self.golden_sequence_memory.get(context_signature) or []))),
            "paper_mode": bool(self.paper_mode),
            "transition_select_mode": str(self._active_transition_select_mode()),
            "configured_transition_select_mode": str(self.transition_select_mode),
            "paper_transition_mode": str(self.paper_transition_mode),
            "reward_running_mean": float(self.reward_running_mean),
            "reward_running_count": float(self.reward_running_count),
            "focus_score": (None if focus_score is None else float(focus_score)),
            "mastery": float(mastery),
            "stuck": int(getattr(bloom_state, "stuck", 0) or 0),
            "recent_avg": float(rolling_mean(recent_scores, k=5)),
        }
        return gated

    # ---------- Persistence ----------
    def get_state(self) -> Dict[str, Any]:
        return {
            "kind": "bandit_bloom_v3_transition_policy",
            "paper_mode": bool(self.paper_mode),
            "epsilon": float(self.epsilon),
            "seed": int(self.seed),
            "node_weight": float(self.node_weight),
            "transition_weight": float(self.transition_weight),
            "ucb_c": float(self.ucb_c),
            "transition_select_mode": str(self.transition_select_mode),
            "paper_transition_mode": str(self.paper_transition_mode),
            "paper_dynamic_ucb": bool(self.paper_dynamic_ucb),
            "paper_reward_window": int(self.paper_reward_window),
            "paper_variance_threshold": float(self.paper_variance_threshold),
            "paper_shift_threshold": float(self.paper_shift_threshold),
            "paper_support_min": float(self.paper_support_min),
            "paper_ucb_quiet": int(self.paper_ucb_quiet),
            "reward_running_mean": float(self.reward_running_mean),
            "reward_running_count": float(self.reward_running_count),
            "reward_history": list(self.reward_history[-max(4, 2 * int(self.paper_reward_window)):]),
            "transition_ucb_c": float(self.transition_ucb_c),
            "refresh_every": int(self.refresh_every),
            "min_support_for_golden": float(self.min_support_for_golden),
            "min_conf_for_golden": float(self.min_conf_for_golden),
            "golden_top_k": int(self.golden_top_k),
            "golden_explore_min": float(self.golden_explore_min),
            "golden_explore_max": float(self.golden_explore_max),
            "drift_neg_threshold": float(self.drift_neg_threshold),
            "drift_pos_threshold": float(self.drift_pos_threshold),
            "rewards": dict(self.rewards),
            "counts": dict(self.counts),
            "transition_rewards": dict(self.transition_rewards),
            "transition_counts": dict(self.transition_counts),
            "transition_success": dict(self.transition_success),
            "transition_trials": dict(self.transition_trials),
            "scope_quality_ema": dict(self.scope_quality_ema),
            "scope_bad_streak": dict(self.scope_bad_streak),
            "scope_good_streak": dict(self.scope_good_streak),
            "scope_drift": dict(self.scope_drift),
            "scope_updates": dict(self.scope_updates),
            "scope_repeat_no_gain_streak": dict(self.scope_repeat_no_gain_streak),
            "golden_sequences": dict(self.golden_sequences),
            "golden_sequence_memory": dict(self.golden_sequence_memory),
            "last_decision": dict(self._last_decision),
        }

    def set_state(self, state: Optional[Dict[str, Any]]) -> None:
        if not state or not isinstance(state, dict):
            return
        try:
            self.epsilon = float(max(0.01, min(0.50, float(state.get("epsilon", self.epsilon)))))
            self.seed = int(state.get("seed", self.seed))
            self.rng = random.Random(self.seed)

            self.node_weight = float(max(0.0, min(1.0, float(state.get("node_weight", self.node_weight)))))
            self.transition_weight = float(max(0.0, min(1.0, float(state.get("transition_weight", self.transition_weight)))))
            denom = max(1e-6, self.node_weight + self.transition_weight)
            self.node_weight /= denom
            self.transition_weight /= denom

            self.ucb_c = float(max(0.0, min(0.6, float(state.get("ucb_c", self.ucb_c)))))
            mode = str(state.get("transition_select_mode", self.transition_select_mode)).strip().lower()
            self.transition_select_mode = mode if mode in {"thompson", "ucb"} else self.transition_select_mode
            pmode = str(state.get("paper_transition_mode", self.paper_transition_mode)).strip().lower()
            self.paper_transition_mode = pmode if pmode in {"thompson", "ucb"} else self.paper_transition_mode
            self.paper_ucb_quiet = int(max(0, int(state.get("paper_ucb_quiet", self.paper_ucb_quiet))))
            self.reward_running_mean = float(state.get("reward_running_mean", self.reward_running_mean) or 0.0)
            self.reward_running_count = float(max(0.0, float(state.get("reward_running_count", self.reward_running_count) or 0.0)))
            hist = list(state.get("reward_history") or [])
            self.reward_history = [float(x) for x in hist if isinstance(x, (int, float))]
            self.transition_ucb_c = float(max(0.0, min(1.2, float(state.get("transition_ucb_c", self.transition_ucb_c)))))
            self.refresh_every = int(max(2, min(64, int(state.get("refresh_every", self.refresh_every)))))
            self.min_support_for_golden = float(max(1.0, min(200.0, float(state.get("min_support_for_golden", self.min_support_for_golden)))))
            self.min_conf_for_golden = float(max(0.35, min(0.95, float(state.get("min_conf_for_golden", self.min_conf_for_golden)))))
            self.golden_top_k = int(max(1, min(6, int(state.get("golden_top_k", self.golden_top_k)))))
            self.golden_explore_min = float(max(0.05, min(0.40, float(state.get("golden_explore_min", self.golden_explore_min)))))
            self.golden_explore_max = float(max(0.08, min(0.50, float(state.get("golden_explore_max", self.golden_explore_max)))))
            if self.golden_explore_min > self.golden_explore_max:
                self.golden_explore_min = self.golden_explore_max
            self.drift_neg_threshold = float(state.get("drift_neg_threshold", self.drift_neg_threshold))
            self.drift_pos_threshold = float(state.get("drift_pos_threshold", self.drift_pos_threshold))

            self.rewards = {str(k): float(v) for k, v in (state.get("rewards") or {}).items()}
            self.counts = {str(k): float(v) for k, v in (state.get("counts") or {}).items()}
            self.transition_rewards = {str(k): float(v) for k, v in (state.get("transition_rewards") or {}).items()}
            self.transition_counts = {str(k): float(v) for k, v in (state.get("transition_counts") or {}).items()}
            self.transition_success = {str(k): float(v) for k, v in (state.get("transition_success") or {}).items()}
            self.transition_trials = {str(k): float(v) for k, v in (state.get("transition_trials") or {}).items()}

            self.scope_quality_ema = {str(k): float(v) for k, v in (state.get("scope_quality_ema") or {}).items()}
            self.scope_bad_streak = {str(k): int(v) for k, v in (state.get("scope_bad_streak") or {}).items()}
            self.scope_good_streak = {str(k): int(v) for k, v in (state.get("scope_good_streak") or {}).items()}
            self.scope_drift = {str(k): float(v) for k, v in (state.get("scope_drift") or {}).items()}
            self.scope_updates = {str(k): int(v) for k, v in (state.get("scope_updates") or {}).items()}
            self.scope_repeat_no_gain_streak = {str(k): int(v) for k, v in (state.get("scope_repeat_no_gain_streak") or {}).items()}

            gs = state.get("golden_sequences") or {}
            if isinstance(gs, dict):
                self.golden_sequences = {str(k): dict(v) for k, v in gs.items() if isinstance(v, dict)}
            else:
                self.golden_sequences = {}
            gsm = state.get("golden_sequence_memory") or {}
            if isinstance(gsm, dict):
                out_mem: Dict[str, List[Dict[str, Any]]] = {}
                for k, v in gsm.items():
                    sig = str(k).strip()
                    if not sig:
                        continue
                    rows: List[Dict[str, Any]] = []
                    for row in list(v or []):
                        if not isinstance(row, dict):
                            continue
                        seq = [str(x).strip().lower() for x in list(row.get("sequence") or []) if str(x).strip()]
                        if not seq:
                            continue
                        rows.append(
                            {
                                "sequence": list(seq),
                                "expected_gain": float(row.get("expected_gain", 0.0) or 0.0),
                                "confidence": float(row.get("confidence", 0.0) or 0.0),
                                "support": float(row.get("support", 0.0) or 0.0),
                                "updated_ts": float(row.get("updated_ts", 0.0) or 0.0),
                                "context_signature": str(row.get("context_signature", sig) or sig),
                            }
                        )
                    rows.sort(key=self._golden_rank_tuple)
                    if rows:
                        out_mem[sig] = rows[: int(self.golden_top_k)]
                self.golden_sequence_memory = out_mem
                self._prune_golden_memory(max_signatures=2048)
            else:
                self.golden_sequence_memory = {}

            ld = state.get("last_decision") or {}
            self._last_decision = dict(ld) if isinstance(ld, dict) else {}
        except Exception:
            return

    # ---------- Introspection / path view ----------
    def score_table(
        self,
        *,
        mastery: float,
        stuck: int,
        prev_level: Optional[BloomLevel] = None,
        concept_id: str = "",
        student_profile: Optional[StudentProfile] = None,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[BloomLevel, Dict[str, float]]:
        """Return the current acquisition score for each Bloom level."""

        profile_id = self._profile_id(student_profile)
        concept_key = self._concept_id(concept_id)
        mbin, sbin = self._ctx_bins(mastery, stuck)
        state_tag = self._concept_state_tag(concept_state)
        prev = _to_level(prev_level) or BloomLevel.REMEMBER
        rows: Dict[BloomLevel, Dict[str, float]] = {}
        for lv in list(_BLOOM_ORDER):
            score, support, node_mean, transition_mean, explore = self._score_level(
                profile_id=profile_id,
                concept_id=concept_key,
                mbin=mbin,
                sbin=sbin,
                prev_level=prev,
                level=lv,
                state_tag=state_tag,
            )
            rows[lv] = {
                "score": float(score),
                "support": float(support),
                "node_mean": float(node_mean),
                "transition_mean": float(transition_mean),
                "explore": float(explore),
            }
        return rows

    def level_stats(
        self,
        *,
        mastery: float,
        stuck: int,
        concept_id: str = "",
        student_profile: Optional[StudentProfile] = None,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[BloomLevel, Dict[str, float]]:
        profile_id = self._profile_id(student_profile)
        concept_key = self._concept_id(concept_id)
        mbin, sbin = self._ctx_bins(mastery, stuck)
        state_tag = self._concept_state_tag(concept_state)
        stats: Dict[BloomLevel, Dict[str, float]] = {}
        prev_level = BloomLevel.REMEMBER
        for lv in list(BloomLevel):
            node_mean, node_cnt = self._node_stats(
                profile_id=profile_id,
                concept_id=concept_key,
                mbin=mbin,
                sbin=sbin,
                level=lv,
                state_tag=state_tag,
            )
            tr_mean, tr_cnt = self._transition_stats(
                profile_id=profile_id,
                concept_id=concept_key,
                mbin=mbin,
                sbin=sbin,
                prev_level=prev_level,
                next_level=lv,
                state_tag=state_tag,
            )
            stats[lv] = {
                "mean": float(self.node_weight * node_mean + self.transition_weight * tr_mean),
                "count": float(node_cnt + tr_cnt),
                "node_mean": float(node_mean),
                "transition_mean": float(tr_mean),
            }
        return stats

    def extract_paths(
        self,
        *,
        mastery: float,
        stuck: int,
        start_level: Optional[BloomLevel] = None,
        horizon: int = 4,
        k: int = 5,
        beam: int = 12,
        jump_penalty: float = 0.02,
        repeat_penalty: float = 0.03,
        concept_id: str = "",
        student_profile: Optional[StudentProfile] = None,
        concept_state: Optional[Dict[str, Any]] = None,
    ) -> List[ExtractedBloomPath]:
        """Beam-search top-K Bloom sequences for current personalized context."""

        horizon = int(max(1, min(8, horizon)))
        k = int(max(1, min(20, k)))
        beam = int(max(k, min(64, beam)))

        profile_id = self._profile_id(student_profile)
        concept_key = self._concept_id(concept_id)
        mbin, sbin = self._ctx_bins(mastery, stuck)
        state_tag = self._concept_state_tag(concept_state)

        levels = list(_BLOOM_ORDER)
        if start_level is None:
            scored = [
                self._score_level(
                    profile_id=profile_id,
                    concept_id=concept_key,
                    mbin=mbin,
                    sbin=sbin,
                    prev_level=BloomLevel.REMEMBER,
                    level=lv,
                    state_tag=state_tag,
                )
                + (lv,)
                for lv in levels
            ]
            scored.sort(key=lambda t: (t[0], t[1], t[-1].value), reverse=True)
            start_level = scored[0][-1] if scored else BloomLevel.REMEMBER

        beams: List[Tuple[float, float, List[BloomLevel]]] = [(0.0, 10**9, [start_level])]

        for _ in range(horizon - 1):
            new_beams: List[Tuple[float, float, List[BloomLevel]]] = []
            for score, sup, seq in beams:
                prev = seq[-1]
                prev_idx = _bloom_idx(prev)
                for lv in levels:
                    s_lv, support_lv, _nm, _tm, _ex = self._score_level(
                        profile_id=profile_id,
                        concept_id=concept_key,
                        mbin=mbin,
                        sbin=sbin,
                        prev_level=prev,
                        level=lv,
                        state_tag=state_tag,
                    )
                    s2 = float(score) + float(s_lv)

                    jump = abs(_bloom_idx(lv) - prev_idx)
                    if jump >= 3:
                        s2 -= float(jump_penalty) * float(jump)
                    if lv == prev:
                        s2 -= float(repeat_penalty)

                    sup2 = min(float(sup), float(support_lv))
                    new_beams.append((s2, sup2, seq + [lv]))

            new_beams.sort(key=lambda t: (t[0], t[1], "|".join(x.value for x in t[2])), reverse=True)
            beams = new_beams[:beam]

        seen = set()
        uniq: List[Tuple[float, float, List[BloomLevel]]] = []
        for s, sup, seq in beams:
            key = tuple(lv.value for lv in seq)
            if key in seen:
                continue
            seen.add(key)
            uniq.append((float(s), float(max(0.0, sup if sup != 10**9 else 0.0)), list(seq)))

        uniq.sort(key=lambda t: (t[0], t[1], "|".join(x.value for x in t[2])), reverse=True)
        top = uniq[:k]

        out: List[ExtractedBloomPath] = []
        second = top[1][0] if len(top) > 1 else (top[0][0] - 0.20 if top else 0.0)
        for s, sup, seq in top:
            margin = float(s - second)
            support_term = 1.0 - math.exp(-float(max(0.0, sup)) / 6.0)
            conf = clamp01(0.25 + 0.55 * support_term + 0.20 * clamp01((margin + 0.20) / 0.80))
            out.append(
                ExtractedBloomPath(
                    levels=seq,
                    expected_gain=float(s),
                    confidence=float(conf),
                    support=int(max(0.0, sup)),
                )
            )
        return out

    def last_decision_payload(self) -> Dict[str, Any]:
        return dict(self._last_decision or {})


def choose_policy(default_bandit: bool = True, seed: int = 0) -> BloomPolicy:
    try:
        mode = str(os.environ.get("THRONGLET_BLOOM_POLICY", "")).strip().lower()
        if mode in {"simple", "heuristic"}:
            return SimplePersonalizedBloomPolicy(seed=seed)
        if mode in {"bandit", "sequence", "adaptive", ""}:
            return BanditBloomPolicy(seed=seed)
        return BanditBloomPolicy(seed=seed) if default_bandit else SimplePersonalizedBloomPolicy(seed=seed)
    except Exception:
        return SimplePersonalizedBloomPolicy(seed=seed)
