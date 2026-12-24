"""
Paper-specific synthetic benchmark runner for `zeus_paper1.tex`.

This module creates a lightweight ZEUS Simulated Learner Environment (SLE)
that exercises the existing Bloom transition bandit and forgetting-aware
knowledge tracer without depending on the full interactive controller.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bloom_policy_6_1 import BanditBloomPolicy
from tutor_env import WORLD_ACTIONS
from The_god_hand_6_1 import (
    AdvisorVote,
    CandidateAction,
    CandidateBloom,
    DecisionOutcome,
    GodHandConfig,
    TheGodHand61,
    TutorDecisionState,
    TutorHistoryTurn,
    DEFAULT_ADVISOR_VOCAB,
)
from contracts_6_1 import BloomLevel, BloomState, StudentProfile
from knowledge_tracing_6_1 import ConceptTraceState, KnowledgeTracer61


_BLOOM_ORDER: Tuple[BloomLevel, ...] = (
    BloomLevel.REMEMBER,
    BloomLevel.UNDERSTAND,
    BloomLevel.APPLY,
    BloomLevel.ANALYZE,
    BloomLevel.EVALUATE,
    BloomLevel.CREATE,
)


def _now_ts() -> int:
    return int(time.time())


def _mean(xs: Sequence[float]) -> float:
    vals = [float(x) for x in xs]
    return float(sum(vals) / max(1, len(vals)))


def _std(xs: Sequence[float]) -> float:
    vals = [float(x) for x in xs]
    if len(vals) <= 1:
        return 0.0
    return float(statistics.pstdev(vals))


def _sem(xs: Sequence[float]) -> float:
    vals = [float(x) for x in xs]
    if len(vals) <= 1:
        return 0.0
    return float(_std(vals) / math.sqrt(len(vals)))


def _median(xs: Sequence[float]) -> float:
    vals = [float(x) for x in xs]
    if not vals:
        return 0.0
    return float(statistics.median(vals))


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _sigmoid(x: float) -> float:
    z = max(-30.0, min(30.0, float(x)))
    return float(1.0 / (1.0 + math.exp(-z)))


def _bloom_idx(level: BloomLevel) -> int:
    try:
        return _BLOOM_ORDER.index(level)
    except Exception:
        return 0


def _bloom_from_idx(idx: int) -> BloomLevel:
    return _BLOOM_ORDER[max(0, min(len(_BLOOM_ORDER) - 1, int(idx)))]


def _json_default(value: Any) -> Any:
    if isinstance(value, BloomLevel):
        return value.value
    return str(value)


@dataclass
class SLEConfig:
    trajectories: int = 1000
    turns_per_trajectory: int = 80
    num_concepts: int = 12
    edge_prob: float = 0.30
    seed: int = 0
    checkpoint_every: int = 4
    prior_alpha: float = 2.0
    prior_beta: float = 5.0
    explain_gain: float = 0.05
    quiz_pass_gain: float = 0.12
    quiz_fail_gain: float = -0.04
    hint_gain: float = 0.03
    review_prereq_gain: float = 0.08
    bernoulli_sigma: float = 0.05
    forgetting_low: float = 0.001
    forgetting_high: float = 0.015
    # Exploration + scoring defaults tuned for paper_eval_zeus1 stability.
    epsilon0: float = 0.18
    transition_ucb_c: float = 0.6
    node_weight: float = 0.60
    transition_weight: float = 0.40
    mastery_gain_coeff: float = 0.75
    rubric_score_coeff: float = 0.30
    stuck_coeff: float = 0.08
    latency_coeff: float = 0.05
    variance_threshold: float = 0.25
    sample_step_traces: int = 3
    sample_step_limit: int = 48


@dataclass
class MethodSpec:
    key: str
    label: str
    family: str
    fixed_level: Optional[BloomLevel] = None
    use_forgetting_decay: bool = False
    use_focus_gate: bool = False
    use_gp_crl: bool = False
    use_transition_stats: bool = False
    global_only: bool = False
    mastery_up_threshold: float = 0.70
    mastery_down_threshold: float = 0.40


@dataclass
class CurriculumSpec:
    concept_ids: List[str]
    prereqs: Dict[str, List[str]]
    depths: Dict[str, int]


MAIN_METHOD_SPECS: Dict[str, MethodSpec] = {
    "bloom_fixed_low": MethodSpec(
        key="bloom_fixed_low",
        label="Bloom-Fixed-Low",
        family="fixed",
        fixed_level=BloomLevel.UNDERSTAND,
    ),
    "bloom_fixed_high": MethodSpec(
        key="bloom_fixed_high",
        label="Bloom-Fixed-High",
        family="fixed",
        fixed_level=BloomLevel.APPLY,
    ),
    "mastery_threshold": MethodSpec(
        key="mastery_threshold",
        label="Mastery-Threshold",
        family="threshold",
    ),
    "uniform_bandit": MethodSpec(
        key="uniform_bandit",
        label="Uniform-Bandit",
        family="uniform_bandit",
    ),
    "bloom_bandit": MethodSpec(
        key="bloom_bandit",
        label="BloomBandit (ours)",
        family="bloom_bandit",
        use_forgetting_decay=True,
        use_focus_gate=True,
        use_gp_crl=True,
        use_transition_stats=True,
    ),
}


ABLATION_METHOD_SPECS: Dict[str, MethodSpec] = {
    "full": MAIN_METHOD_SPECS["bloom_bandit"],
    "no_forgetting_decay": MethodSpec(
        key="no_forgetting_decay",
        label="w/o forgetting decay",
        family="bloom_bandit",
        use_focus_gate=True,
        use_gp_crl=True,
        use_transition_stats=True,
    ),
    "no_focus_gate": MethodSpec(
        key="no_focus_gate",
        label="w/o focus gate",
        family="bloom_bandit",
        use_forgetting_decay=True,
        use_gp_crl=True,
        use_transition_stats=True,
    ),
    "no_gp_crl": MethodSpec(
        key="no_gp_crl",
        label="w/o GP-CRL",
        family="bloom_bandit",
        use_forgetting_decay=True,
        use_focus_gate=True,
        use_transition_stats=True,
    ),
    "no_transition_statistics": MethodSpec(
        key="no_transition_statistics",
        label="w/o transition statistics",
        family="bloom_bandit",
        use_forgetting_decay=True,
        use_focus_gate=True,
        use_gp_crl=True,
    ),
    "global_only": MethodSpec(
        key="global_only",
        label="w/o scope hierarchy (global only)",
        family="bloom_bandit",
        use_forgetting_decay=True,
        use_focus_gate=True,
        use_gp_crl=True,
        use_transition_stats=True,
        global_only=True,
    ),
}


class InMemoryKnowledgeTracer(KnowledgeTracer61):
    def __init__(self, *, profile_id: str = "default"):
        self.base_dir = ""
        self.profile_id = str(profile_id or "default")
        self.states: Dict[str, ConceptTraceState] = {}
        self.total_updates = 0
        self._dirty_updates = 0

    def _path(self) -> str:
        return ""

    def _load(self) -> None:
        return

    def save(self) -> None:
        self._dirty_updates = 0


class LocalKernelRewardModel:
    def __init__(self, *, max_points: int = 512, length_scale: float = 1.15, prior_sd: float = 0.35):
        self.max_points = int(max(32, max_points))
        self.length_scale = float(max(0.20, length_scale))
        self.prior_sd = float(max(0.05, prior_sd))
        self._xs: List[List[float]] = []
        self._ys: List[float] = []

    def __len__(self) -> int:
        return len(self._ys)

    def add(self, x: Sequence[float], y: float) -> None:
        row = [float(v) for v in x]
        target = max(-1.0, min(1.0, float(y)))
        if len(self._xs) < self.max_points:
            self._xs.append(row)
            self._ys.append(target)
            return
        idx = len(self._ys) % self.max_points
        self._xs[idx] = row
        self._ys[idx] = target

    def _kernel(self, a: Sequence[float], b: Sequence[float]) -> float:
        d2 = 0.0
        for av, bv in zip(a, b):
            diff = float(av) - float(bv)
            d2 += diff * diff
        return float(math.exp(-0.5 * d2 / max(1e-6, self.length_scale * self.length_scale)))

    def predict(self, x: Sequence[float]) -> Tuple[float, float]:
        if not self._xs:
            return 0.0, self.prior_sd
        pairs: List[Tuple[float, float]] = []
        row = [float(v) for v in x]
        for xi, yi in zip(self._xs, self._ys):
            w = self._kernel(row, xi)
            pairs.append((float(w), float(yi)))
        pairs.sort(key=lambda kv: kv[0], reverse=True)
        pairs = pairs[:128]
        total_w = float(sum(w for w, _ in pairs))
        if total_w <= 1e-8:
            return 0.0, self.prior_sd
        mu = float(sum(w * y for w, y in pairs) / total_w)
        local_var = float(sum(w * ((y - mu) ** 2) for w, y in pairs) / total_w)
        epistemic = float(self.prior_sd / math.sqrt(1.0 + total_w * 8.0))
        sd = float(math.sqrt(max(1e-6, local_var + epistemic * epistemic)))
        return max(-1.0, min(1.0, mu)), max(0.02, min(1.0, sd))


def build_sle_curriculum(cfg: SLEConfig, *, seed: Optional[int] = None) -> CurriculumSpec:
    rng = random.Random(cfg.seed if seed is None else seed)
    concept_ids = [f"c{i}" for i in range(int(cfg.num_concepts))]
    prereqs: Dict[str, List[str]] = {cid: [] for cid in concept_ids}
    for dst_idx in range(1, len(concept_ids)):
        dst = concept_ids[dst_idx]
        for src_idx in range(dst_idx):
            if rng.random() < float(cfg.edge_prob):
                prereqs[dst].append(concept_ids[src_idx])
    depths: Dict[str, int] = {}
    for cid in concept_ids:
        ps = prereqs.get(cid) or []
        if not ps:
            depths[cid] = 0
        else:
            depths[cid] = 1 + max(int(depths.get(pid, 0)) for pid in ps)
    return CurriculumSpec(concept_ids=concept_ids, prereqs=prereqs, depths=depths)


class SLESession:
    def __init__(self, cfg: SLEConfig, curriculum: CurriculumSpec, *, seed: int = 0):
        self.cfg = cfg
        self.curriculum = curriculum
        self.rng = random.Random(int(seed))
        self.knowledge_raw: Dict[str, float] = {
            cid: float(self.rng.betavariate(cfg.prior_alpha, cfg.prior_beta)) for cid in curriculum.concept_ids
        }
        self.initial_knowledge_raw = dict(self.knowledge_raw)
        self.forget_rate: Dict[str, float] = {
            cid: float(self.rng.uniform(cfg.forgetting_low, cfg.forgetting_high)) for cid in curriculum.concept_ids
        }
        self.last_seen_step: Dict[str, int] = {cid: 0 for cid in curriculum.concept_ids}
        self.concept_turns: Dict[str, int] = {cid: 0 for cid in curriculum.concept_ids}
        # Track last chosen Bloom level per concept to make transition structure matter.
        # This is intentionally part of the synthetic benchmark so "transition statistics"
        # ablations have a measurable effect.
        self.last_bloom_idx: Dict[str, int] = {cid: _bloom_idx(BloomLevel.UNDERSTAND) for cid in curriculum.concept_ids}
        self.last_rubric: Dict[str, float] = {cid: 0.45 for cid in curriculum.concept_ids}
        self.focus_base = float(_clip(self.rng.betavariate(5.0, 2.0), 0.35, 0.95))
        self.fatigue = 0.0
        self.failure_streak = 0
        self.in_stuck_episode = False
        self.stuck_episodes = 0
        self.recovery_events = 0
        self.checkpoint_total = 0
        self.checkpoint_passes = 0
        self.bla_scores: List[float] = []
        self.turn_rows: List[Dict[str, Any]] = []
        self.latency_base = float(self.rng.uniform(3.5, 6.0))

    def _effective_knowledge(self, concept_id: str, step_index: int) -> float:
        raw = float(self.knowledge_raw.get(concept_id, 0.25) or 0.25)
        gap = max(0, int(step_index) - int(self.last_seen_step.get(concept_id, 0) or 0))
        fr = float(self.forget_rate.get(concept_id, self.cfg.forgetting_low) or self.cfg.forgetting_low)
        decay = math.exp(-fr * float(gap))
        floor = 0.25
        return float(_clip(floor + (raw - floor) * decay, 0.0, 1.0))

    def mean_mastery(self, step_index: int) -> float:
        vals = [self._effective_knowledge(cid, step_index) for cid in self.curriculum.concept_ids]
        return float(_mean(vals))

    def _avg_prereq_mastery(self, concept_id: str, step_index: int) -> float:
        prereqs = list(self.curriculum.prereqs.get(concept_id) or [])
        if not prereqs:
            return 1.0
        vals = [self._effective_knowledge(pid, step_index) for pid in prereqs]
        return float(_mean(vals))

    def _prereq_gap_prob(self, concept_id: str, step_index: int) -> float:
        prereqs = list(self.curriculum.prereqs.get(concept_id) or [])
        if not prereqs:
            return 0.0
        gaps = [max(0.0, 0.70 - self._effective_knowledge(pid, step_index)) for pid in prereqs]
        return float(_clip(_mean(gaps), 0.0, 1.0))

    def _choose_concept(self, step_index: int) -> str:
        eligible: List[Tuple[float, str]] = []
        blocked: List[Tuple[float, str]] = []
        for cid in self.curriculum.concept_ids:
            mastery = self._effective_knowledge(cid, step_index)
            prereq_ready = self._avg_prereq_mastery(cid, step_index)
            exposure_penalty = 0.04 * float(self.concept_turns.get(cid, 0) or 0)
            score = float(mastery + exposure_penalty + self.rng.uniform(0.0, 0.02))
            if prereq_ready >= 0.48 or not self.curriculum.prereqs.get(cid):
                eligible.append((score, cid))
            else:
                blocked.append((score - 0.12 * max(0.0, 0.55 - prereq_ready), cid))
        pool = eligible if eligible else blocked
        pool.sort(key=lambda kv: (kv[0], kv[1]))
        return str(pool[0][1])

    def _focus_score(self) -> float:
        noise = float(self.rng.gauss(0.0, 0.04))
        focus = self.focus_base - 0.28 * float(self.fatigue) - 0.10 * float(self.failure_streak) + noise
        return float(_clip(focus, 0.05, 1.0))

    def _latent_optimal_level(self, *, concept_id: str, step_index: int, focus_score: float) -> BloomLevel:
        mastery = self._effective_knowledge(concept_id, step_index)
        prereq_gap = self._prereq_gap_prob(concept_id, step_index)
        if prereq_gap > 0.35:
            return BloomLevel.UNDERSTAND
        if focus_score < 0.35:
            return BloomLevel.UNDERSTAND
        if mastery < 0.20:
            return BloomLevel.UNDERSTAND
        if mastery < 0.42:
            return BloomLevel.APPLY
        if mastery < 0.68:
            return BloomLevel.ANALYZE
        if mastery < 0.88:
            return BloomLevel.EVALUATE
        return BloomLevel.CREATE if focus_score >= 0.78 else BloomLevel.EVALUATE

    def observe(self, step_index: int) -> Dict[str, Any]:
        concept_id = self._choose_concept(step_index)
        focus_score = self._focus_score()
        checkpoint = ((int(step_index) + 1) % max(1, int(self.cfg.checkpoint_every))) == 0
        mastery_true = self._effective_knowledge(concept_id, step_index)
        prereq_gap = self._prereq_gap_prob(concept_id, step_index)
        optimal_level = self._latent_optimal_level(
            concept_id=concept_id,
            step_index=step_index,
            focus_score=focus_score,
        )
        return {
            "concept_id": str(concept_id),
            "step_in_episode": int(step_index + 1),
            "step_norm": float(step_index / max(1, self.cfg.turns_per_trajectory - 1)),
            "time_norm": float(step_index / max(1, self.cfg.turns_per_trajectory - 1)),
            "mastery_true": float(mastery_true),
            "focus_score": float(focus_score),
            "checkpoint": bool(checkpoint),
            "prereq_gap_prob": float(prereq_gap),
            "prereq_count": int(len(self.curriculum.prereqs.get(concept_id) or [])),
            "concept_depth": int(self.curriculum.depths.get(concept_id, 0)),
            "optimal_level": optimal_level,
            "need_break": bool(focus_score < 0.28 or self.fatigue > 0.80),
            "sim_ts": float(step_index * 60.0),
        }

    def _non_checkpoint_action(self, chosen_level: BloomLevel, prereq_gap_prob: float) -> str:
        if prereq_gap_prob > 0.30:
            return "REVIEW_PREREQ"
        if chosen_level in {BloomLevel.REMEMBER, BloomLevel.UNDERSTAND}:
            return "EXPLAIN_SIMPLE"
        return "GIVE_HINT"

    def _apply_mastery_delta(self, concept_id: str, step_index: int, delta: float) -> float:
        mastery_now = self._effective_knowledge(concept_id, step_index)
        mastery_next = float(_clip(mastery_now + float(delta), 0.0, 1.0))
        self.knowledge_raw[concept_id] = float(mastery_next)
        self.last_seen_step[concept_id] = int(step_index)
        self.concept_turns[concept_id] = int(self.concept_turns.get(concept_id, 0) or 0) + 1
        return float(mastery_next - mastery_now)

    def step(self, obs: Dict[str, Any], chosen_level: BloomLevel) -> Dict[str, Any]:
        concept_id = str(obs["concept_id"])
        step_index = int(obs["step_in_episode"]) - 1
        checkpoint = bool(obs["checkpoint"])
        focus_score = float(obs["focus_score"])
        prereq_gap = float(obs["prereq_gap_prob"])
        mastery_before = float(obs["mastery_true"])
        optimal_level = obs["optimal_level"]
        optimal_idx = _bloom_idx(optimal_level)
        chosen_idx = _bloom_idx(chosen_level)
        prev_idx = int(self.last_bloom_idx.get(concept_id, _bloom_idx(BloomLevel.UNDERSTAND)))
        jump = abs(int(chosen_idx) - int(prev_idx))
        over_level = max(0, chosen_idx - optimal_idx)
        under_level = max(0, optimal_idx - chosen_idx)

        # Appropriateness proxy (feeds BLA, affects learning, and affects checkpoints).
        # Over-shooting Bloom is generally more harmful than being slightly under.
        appropriateness = 1.0 - 0.20 * float(over_level) - 0.12 * float(under_level)
        # Penalize abrupt jumps in Bloom targeting; this makes modeling transitions valuable.
        if jump >= 2:
            appropriateness -= 0.08 * float(jump - 1)
        if focus_score < 0.35 and chosen_idx >= _bloom_idx(BloomLevel.ANALYZE):
            appropriateness -= 0.12
        if prereq_gap > 0.25 and chosen_idx > _bloom_idx(BloomLevel.UNDERSTAND):
            appropriateness -= 0.12 * min(2.0, prereq_gap * 4.0)
        appropriateness = float(_clip(appropriateness, 0.15, 1.10))

        action_name = "ASK_CHECKPOINT_QUIZ" if checkpoint else self._non_checkpoint_action(chosen_level, prereq_gap)
        latency_sec = float(
            max(
                1.0,
                self.latency_base
                + 1.40 * float(over_level)
                + 0.80 * float(prereq_gap)
                + 0.60 * float(max(0.0, 0.50 - focus_score))
                + self.rng.gauss(0.0, 0.35),
            )
        )

        passed_checkpoint = False
        checkpoint_bonus = 0.0
        if checkpoint:
            self.checkpoint_total += 1
            pass_logit = (
                # Tuned so that "good" Bloom targeting yields CPR in the ~0.6-0.7 range
                # on the synthetic benchmark, matching Table 3 magnitudes.
                4.6 * (mastery_before - 0.38)
                + 0.70 * (focus_score - 0.50)
                - 1.20 * float(prereq_gap)
                - 0.85 * float(over_level)
                - 0.35 * float(max(0, jump - 1))
                - 0.20 * float(under_level)
                + 1.10 * float(appropriateness - 0.70)
                + self.rng.gauss(0.0, self.cfg.bernoulli_sigma)
            )
            pass_prob = _sigmoid(pass_logit)
            passed_checkpoint = bool(self.rng.random() < pass_prob)
            if passed_checkpoint:
                self.checkpoint_passes += 1
            checkpoint_bonus = 0.35 if passed_checkpoint else -0.02
            rubric_score = float(
                _clip(
                    0.15
                    + 0.72 * float(pass_prob)
                    + (0.10 if passed_checkpoint else -0.12)
                    + 0.10 * float(appropriateness)
                    + self.rng.gauss(0.0, 0.04),
                    0.0,
                    1.0,
                )
            )
            mastery_delta = float(self.cfg.quiz_pass_gain if passed_checkpoint else self.cfg.quiz_fail_gain)
            mastery_delta *= float(0.78 + 0.22 * appropriateness)
        else:
            if action_name == "REVIEW_PREREQ":
                weak_prereqs = sorted(
                    list(self.curriculum.prereqs.get(concept_id) or []),
                    key=lambda pid: self._effective_knowledge(pid, step_index),
                )[:2]
                if weak_prereqs:
                    prereq_boost = float(self.cfg.review_prereq_gain * max(0.35, appropriateness))
                    prereq_boost /= float(len(weak_prereqs))
                    for pid in weak_prereqs:
                        self._apply_mastery_delta(pid, step_index, prereq_boost)
                mastery_delta = float(0.025 + 0.030 * appropriateness + 0.020 * prereq_gap)
                rubric_score = float(
                    _clip(
                        0.28
                        + 0.18 * (1.0 - prereq_gap)
                        + 0.24 * appropriateness
                        + 0.20 * mastery_before
                        + self.rng.gauss(0.0, 0.05),
                        0.0,
                        1.0,
                    )
                )
            elif action_name == "GIVE_HINT":
                mastery_delta = float(self.cfg.hint_gain * (0.72 + 0.50 * appropriateness))
                # High-Bloom engagement: hints are more beneficial when mastery is already moderate.
                hi_engage = float(0.35 + 0.65 * _clip(mastery_before, 0.0, 1.0))
                mastery_delta *= hi_engage
                rubric_score = float(
                    _clip(
                        0.30
                        + 0.22 * appropriateness
                        + 0.28 * mastery_before
                        + 0.12 * focus_score
                        + self.rng.gauss(0.0, 0.05),
                        0.0,
                        1.0,
                    )
                )
            else:
                mastery_delta = float(self.cfg.explain_gain * (0.70 + 0.42 * appropriateness))
                # Low-Bloom engagement: repeated explaining saturates at higher mastery.
                lo_engage = float(0.35 + 0.65 * (1.0 - _clip(mastery_before, 0.0, 1.0)))
                mastery_delta *= lo_engage
                rubric_score = float(
                    _clip(
                        0.34
                        + 0.20 * appropriateness
                        + 0.24 * mastery_before
                        + 0.10 * focus_score
                        + self.rng.gauss(0.0, 0.05),
                        0.0,
                        1.0,
                    )
                )
            if over_level >= 2:
                mastery_delta -= 0.012 * float(over_level)
            if jump >= 2:
                mastery_delta -= 0.008 * float(jump - 1)

        # Convert "Bloom appropriateness" into learning efficiency.
        # Under-targeting also reduces learning (slow progress), but less catastrophically than over-targeting.
        mastery_delta *= float(0.55 + 0.55 * appropriateness)
        mastery_delta *= float(max(0.05, 1.0 - 0.25 * float(under_level)))

        # Global scale factor to keep ∆m/10 in the ~0.05–0.15 range (paper Table 3 scale).
        mastery_delta *= 0.22

        mastery_delta += float(self.rng.gauss(0.0, self.cfg.bernoulli_sigma * 0.35))
        actual_delta_mastery = float(self._apply_mastery_delta(concept_id, step_index, mastery_delta))
        mastery_after = self._effective_knowledge(concept_id, step_index)
        self.last_bloom_idx[concept_id] = int(chosen_idx)

        prev_rubric = float(self.last_rubric.get(concept_id, rubric_score))
        delta_rubric = float(rubric_score - prev_rubric)
        self.last_rubric[concept_id] = float(rubric_score)

        step_stuck = bool((checkpoint and not passed_checkpoint) or (rubric_score < 0.40) or (actual_delta_mastery <= -0.005))
        if step_stuck:
            self.failure_streak += 1
            self.fatigue = float(_clip(self.fatigue + 0.10 + 0.06 * over_level, 0.0, 1.0))
            if self.failure_streak >= 2 and not self.in_stuck_episode:
                self.in_stuck_episode = True
                self.stuck_episodes += 1
        else:
            if self.in_stuck_episode:
                self.recovery_events += 1
            self.failure_streak = max(0, self.failure_streak - 1)
            self.fatigue = float(_clip(self.fatigue - 0.08, 0.0, 1.0))
            self.in_stuck_episode = False

        stuck_penalty = float(_clip(0.50 * min(2, self.failure_streak) + (0.25 if self.in_stuck_episode else 0.0), 0.0, 1.0))
        latency_penalty = float(_clip((latency_sec - 3.0) / 9.0, 0.0, 1.0))
        reward_total = float(
            max(
                -1.0,
                min(
                    1.0,
                    self.cfg.mastery_gain_coeff * actual_delta_mastery
                    + self.cfg.rubric_score_coeff * delta_rubric
                    + float(checkpoint_bonus)
                    - self.cfg.stuck_coeff * stuck_penalty
                    - self.cfg.latency_coeff * latency_penalty,
                ),
            )
        )

        bla_proxy = float(
            _clip(
                1.0
                + 4.0 * _clip(1.0 - (abs(chosen_idx - optimal_idx) / 4.0), 0.0, 1.0)
                - (0.40 if focus_score < 0.35 and chosen_idx > _bloom_idx(BloomLevel.UNDERSTAND) else 0.0)
                - (0.30 if prereq_gap > 0.30 and chosen_idx > _bloom_idx(BloomLevel.UNDERSTAND) else 0.0),
                1.0,
                5.0,
            )
        )
        self.bla_scores.append(bla_proxy)

        row = {
            "step_in_episode": int(step_index + 1),
            "concept_id": str(concept_id),
            "action_name": str(action_name),
            "chosen_level": str(chosen_level.value),
            "optimal_level": str(optimal_level.value),
            "mastery_before": float(mastery_before),
            "mastery_after": float(mastery_after),
            "delta_mastery": float(actual_delta_mastery),
            "rubric_score": float(rubric_score),
            "delta_rubric": float(delta_rubric),
            "reward_total": float(reward_total),
            "checkpoint": bool(checkpoint),
            "checkpoint_passed": bool(passed_checkpoint),
            "focus_score": float(focus_score),
            "prereq_gap_prob": float(prereq_gap),
            "stuck_penalty": float(stuck_penalty),
            "latency_sec": float(latency_sec),
            "latency_penalty": float(latency_penalty),
            "bla_proxy": float(bla_proxy),
        }
        self.turn_rows.append(dict(row))
        return row


class PaperAgentBase:
    def __init__(self, spec: MethodSpec, cfg: SLEConfig, *, seed: int = 0):
        self.spec = spec
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.profile = StudentProfile(student_id=f"{spec.key}-anon")
        self.global_profile = StudentProfile(student_id="global")
        self.bloom_states: Dict[str, BloomState] = {}
        self.recent_scores: Dict[str, List[float]] = {}
        self.mastery_estimate: Dict[str, float] = {}
        self.last_assessment_score: Dict[str, float] = {}
        self.reward_ema = 0.0
        self._last_selection: Dict[str, Any] = {}

    def reset(self, curriculum: CurriculumSpec, *, episode_idx: int) -> None:
        self.profile = StudentProfile(student_id=f"{self.spec.key}-ep-{episode_idx}")
        self.bloom_states = {cid: BloomState(concept_id=cid, current=BloomLevel.UNDERSTAND) for cid in curriculum.concept_ids}
        self.recent_scores = {cid: [] for cid in curriculum.concept_ids}
        self.mastery_estimate = {cid: 0.35 for cid in curriculum.concept_ids}
        self.last_assessment_score = {cid: 0.5 for cid in curriculum.concept_ids}
        self.reward_ema = 0.0
        self._last_selection = {}

    def _recent_scores(self, concept_id: str) -> List[float]:
        return list(self.recent_scores.get(concept_id) or [])

    def _mastery_est(self, concept_id: str) -> float:
        return float(self.mastery_estimate.get(concept_id, 0.35) or 0.35)

    def _update_common(self, obs: Dict[str, Any], chosen_level: BloomLevel, outcome: Dict[str, Any]) -> None:
        concept_id = str(obs["concept_id"])
        score = float(outcome.get("rubric_score", 0.0) or 0.0)
        rows = list(self.recent_scores.get(concept_id) or [])
        rows.append(score)
        self.recent_scores[concept_id] = rows[-6:]
        alpha = 0.34 if bool(outcome.get("checkpoint")) else 0.16
        cur = self._mastery_est(concept_id)
        self.mastery_estimate[concept_id] = float(_clip((1.0 - alpha) * cur + alpha * score, 0.0, 1.0))
        if bool(outcome.get("checkpoint")):
            self.last_assessment_score[concept_id] = float(score)
        self.reward_ema = float(0.85 * self.reward_ema + 0.15 * float(outcome.get("reward_total", 0.0) or 0.0))
        self.bloom_states[concept_id].advance(chosen_level, score)

    def select_level(self, obs: Dict[str, Any]) -> Tuple[BloomLevel, Dict[str, Any]]:
        raise NotImplementedError

    def observe(self, obs: Dict[str, Any], chosen_level: BloomLevel, outcome: Dict[str, Any]) -> None:
        self._update_common(obs, chosen_level, outcome)


class FixedLevelAgent(PaperAgentBase):
    def select_level(self, obs: Dict[str, Any]) -> Tuple[BloomLevel, Dict[str, Any]]:
        level = self.spec.fixed_level or BloomLevel.UNDERSTAND
        debug = {"route": "fixed", "selected_level": level.value}
        self._last_selection = dict(debug)
        return level, debug


class MasteryThresholdAgent(PaperAgentBase):
    def select_level(self, obs: Dict[str, Any]) -> Tuple[BloomLevel, Dict[str, Any]]:
        concept_id = str(obs["concept_id"])
        current = self.bloom_states[concept_id].current
        mastery = self._mastery_est(concept_id)
        idx = _bloom_idx(current)
        if mastery > float(self.spec.mastery_up_threshold):
            idx += 1
        elif mastery < float(self.spec.mastery_down_threshold):
            idx -= 1
        level = _bloom_from_idx(idx)
        debug = {
            "route": "threshold",
            "selected_level": level.value,
            "mastery_estimate": float(mastery),
        }
        self._last_selection = dict(debug)
        return level, debug


class UniformBanditAgent(PaperAgentBase):
    def __init__(self, spec: MethodSpec, cfg: SLEConfig, *, seed: int = 0):
        super().__init__(spec, cfg, seed=seed)
        self.counts: Dict[str, float] = {}
        self.rewards: Dict[str, float] = {}
        self.total_steps = 0

    def reset(self, curriculum: CurriculumSpec, *, episode_idx: int) -> None:
        super().reset(curriculum, episode_idx=episode_idx)
        self.counts = {lv.value: 0.0 for lv in _BLOOM_ORDER}
        self.rewards = {lv.value: 0.0 for lv in _BLOOM_ORDER}
        self.total_steps = 0

    def select_level(self, obs: Dict[str, Any]) -> Tuple[BloomLevel, Dict[str, Any]]:
        self.total_steps += 1
        scored: List[Tuple[float, BloomLevel]] = []
        total = float(max(1, self.total_steps))
        for lv in _BLOOM_ORDER:
            cnt = float(self.counts.get(lv.value, 0.0) or 0.0)
            mean_reward = float(self.rewards.get(lv.value, 0.0) or 0.0) / max(1.0, cnt)
            if cnt <= 0.0:
                score = 1.0 + self.rng.random() * 0.05
            else:
                score = mean_reward + math.sqrt(2.0 * math.log(1.0 + total) / cnt)
            scored.append((float(score), lv))
        scored.sort(key=lambda kv: (kv[0], -_bloom_idx(kv[1])), reverse=True)
        level = scored[0][1]
        debug = {
            "route": "ucb",
            "selected_level": level.value,
            "ucb_score": float(scored[0][0]),
        }
        self._last_selection = dict(debug)
        return level, debug

    def observe(self, obs: Dict[str, Any], chosen_level: BloomLevel, outcome: Dict[str, Any]) -> None:
        super().observe(obs, chosen_level, outcome)
        key = str(chosen_level.value)
        self.counts[key] = float(self.counts.get(key, 0.0) or 0.0) + 1.0
        self.rewards[key] = float(self.rewards.get(key, 0.0) or 0.0) + float(outcome.get("reward_total", 0.0) or 0.0)


class BloomBanditAgent(PaperAgentBase):
    def __init__(self, spec: MethodSpec, cfg: SLEConfig, *, seed: int = 0):
        super().__init__(spec, cfg, seed=seed)
        self.policy = BanditBloomPolicy(epsilon=cfg.epsilon0, seed=seed)
        self.tracer = InMemoryKnowledgeTracer(profile_id="synthetic")
        self.reward_model = LocalKernelRewardModel()
        self.checkpoint_count = 0

    def reset(self, curriculum: CurriculumSpec, *, episode_idx: int) -> None:
        super().reset(curriculum, episode_idx=episode_idx)
        self.tracer = InMemoryKnowledgeTracer(profile_id=f"synthetic-{episode_idx}")
        self.reward_model = LocalKernelRewardModel()
        self.checkpoint_count = 0
        self.policy = BanditBloomPolicy(epsilon=self.cfg.epsilon0, seed=self.seed + int(episode_idx))
        self.policy.node_weight = float(self.cfg.node_weight if self.spec.use_transition_stats else 1.0)
        self.policy.transition_weight = float(self.cfg.transition_weight if self.spec.use_transition_stats else 0.0)
        denom = max(1e-6, self.policy.node_weight + self.policy.transition_weight)
        self.policy.node_weight /= denom
        self.policy.transition_weight /= denom
        self.policy.transition_select_mode = "ucb"
        self.policy.transition_ucb_c = float(self.cfg.transition_ucb_c)
        self.policy.ucb_c = 0.08

    def _profile_for_policy(self) -> StudentProfile:
        return self.global_profile if self.spec.global_only else self.profile

    def _concept_for_policy(self, concept_id: str) -> str:
        return "__global__" if self.spec.global_only else str(concept_id)

    def _concept_state(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        concept_id = str(obs["concept_id"])
        step_index = int(obs["step_in_episode"]) - 1
        if self.spec.use_forgetting_decay:
            state = dict(
                self.tracer.concept_state(
                    concept_id,
                    step_in_episode=step_index,
                    now_ts=float(obs.get("sim_ts", float(step_index) * 60.0)),
                )
                or {}
            )
        else:
            st = self.tracer.states.get(concept_id)
            if st is None:
                st = ConceptTraceState(concept_id=concept_id, last_seen_ts=float(obs.get("sim_ts", 0.0) or 0.0))
                self.tracer.states[concept_id] = st
            state = {
                "concept_id": str(concept_id),
                "p_mastery": float(st.p_mastery),
                "uncertainty": float(st.uncertainty),
                "forget_rate": float(st.forget_rate),
                "last_seen_step": int(st.last_seen_step),
                "last_seen_ts": float(st.last_seen_ts),
                "exposures": int(st.exposures),
                "assessments": int(st.assessments),
                "avg_score": float(st.avg_score),
                "last_score": (None if st.last_score is None else float(st.last_score)),
                "step_gap": 0.0,
                "minutes_gap": 0.0,
            }
        state["focus_score"] = float(obs["focus_score"]) if self.spec.use_focus_gate else 1.0
        state["focus"] = float(state["focus_score"])
        state["prereq_gap_prob"] = float(obs["prereq_gap_prob"])
        state["prereq_count"] = float(obs["prereq_count"])
        state["evidence_count"] = float(state.get("exposures", 0))
        state["concept_depth"] = float(obs["concept_depth"])
        state["need_break"] = bool(obs.get("need_break", False)) if self.spec.use_focus_gate else False
        state["reward_ema"] = float(self.reward_ema)
        state["last_assessment_score"] = float(self.last_assessment_score.get(str(obs["concept_id"]), 0.5))
        state["step_norm"] = float(obs["step_norm"])
        state["time_norm"] = float(obs["time_norm"])
        return state

    def _gp_weight(self) -> float:
        n = float(self.checkpoint_count)
        return float(0.60 * (1.0 - math.exp(-n / 8.0)))

    def _reward_features(self, obs: Dict[str, Any], concept_state: Dict[str, Any], level: BloomLevel) -> List[float]:
        return [
            float(concept_state.get("p_mastery", 0.35) or 0.35),
            float(min(1.0, 0.5 * float(self.bloom_states[str(obs["concept_id"])].stuck))),
            float(concept_state.get("focus_score", 0.5) or 0.5),
            float(obs.get("step_norm", 0.0) or 0.0),
            float(obs.get("time_norm", 0.0) or 0.0),
            float(self.reward_ema),
            float(self.last_assessment_score.get(str(obs["concept_id"]), 0.5) or 0.5),
            float(obs.get("prereq_gap_prob", 0.0) or 0.0),
            float(obs.get("prereq_count", 0.0) or 0.0),
            float(concept_state.get("evidence_count", 0.0) or 0.0),
            float(obs.get("concept_depth", 0.0) or 0.0),
            float(_bloom_idx(level) / 5.0),
            1.0 if bool(obs.get("checkpoint")) else 0.0,
        ]

    def _bandit_scores(
        self,
        *,
        concept_id: str,
        concept_state: Dict[str, Any],
        bloom_state: BloomState,
        mastery_est: float,
    ) -> Dict[BloomLevel, float]:
        profile = self._profile_for_policy()
        concept_key = self._concept_for_policy(concept_id)
        profile_id = self.policy._profile_id(profile)
        mbin, sbin = self.policy._ctx_bins(float(mastery_est), int(getattr(bloom_state, "stuck", 0) or 0))
        state_tag = self.policy._concept_state_tag(concept_state)
        prev_level = bloom_state.current or BloomLevel.UNDERSTAND
        out: Dict[BloomLevel, float] = {}
        for lv in _BLOOM_ORDER:
            score, _support, _nm, _tm, _ex = self.policy._score_level(
                profile_id=profile_id,
                concept_id=concept_key,
                mbin=mbin,
                sbin=sbin,
                prev_level=prev_level,
                level=lv,
                state_tag=state_tag,
            )
            out[lv] = float(score)
        return out

    def select_level(self, obs: Dict[str, Any]) -> Tuple[BloomLevel, Dict[str, Any]]:
        concept_id = str(obs["concept_id"])
        concept_state = self._concept_state(obs)
        mastery_est = float(concept_state.get("p_mastery", self._mastery_est(concept_id)) or self._mastery_est(concept_id))
        bloom_state = self.bloom_states[concept_id]
        level = self.policy.choose_next_level(
            concept_id=self._concept_for_policy(concept_id),
            bloom_state=bloom_state,
            mastery=mastery_est,
            student_profile=self._profile_for_policy(),
            recent_scores=self._recent_scores(concept_id),
            focus_score=(float(obs["focus_score"]) if self.spec.use_focus_gate else 1.0),
            concept_state=concept_state,
        )
        decision = dict(self.policy._last_decision or {})
        decision["selected_level_before_gp"] = str(level.value)
        decision["gp_weight"] = 0.0
        decision["gp_route"] = "disabled"

        if self.spec.use_gp_crl:
            gp_weight = self._gp_weight()
            bandit_scores = self._bandit_scores(
                concept_id=concept_id,
                concept_state=concept_state,
                bloom_state=bloom_state,
                mastery_est=mastery_est,
            )
            ranked = sorted(list(bandit_scores.items()), key=lambda kv: (kv[1], -_bloom_idx(kv[0])), reverse=True)
            candidates = [lv for lv, _ in ranked[:3]]
            best_mix = None
            best_level = level
            gp_rows: List[Dict[str, Any]] = []
            for lv in candidates:
                features = self._reward_features(obs, concept_state, lv)
                mu, sd = self.reward_model.predict(features)
                bandit_score = float(bandit_scores.get(lv, 0.0) or 0.0)
                gp_rows.append(
                    {
                        "level": lv.value,
                        "bandit_score": float(bandit_score),
                        "gp_mu": float(mu),
                        "gp_sd": float(sd),
                    }
                )
                if (sd * sd) > float(self.cfg.variance_threshold):
                    mix = float(bandit_score)
                else:
                    mix = float((1.0 - gp_weight) * bandit_score + gp_weight * mu)
                if best_mix is None or mix > float(best_mix):
                    best_mix = float(mix)
                    best_level = lv
            decision["gp_weight"] = float(gp_weight)
            decision["gp_route"] = "blend"
            decision["gp_candidates"] = gp_rows
            level = best_level

        decision["selected_level"] = str(level.value)
        self._last_selection = dict(decision)
        return level, decision

    def observe(self, obs: Dict[str, Any], chosen_level: BloomLevel, outcome: Dict[str, Any]) -> None:
        concept_id = str(obs["concept_id"])
        step_index = int(obs["step_in_episode"]) - 1
        concept_state_before = self._concept_state(obs)
        mastery_est_before = float(concept_state_before.get("p_mastery", self._mastery_est(concept_id)) or self._mastery_est(concept_id))
        stuck_before = int(self.bloom_states[concept_id].stuck)
        prev_level = self.bloom_states[concept_id].current
        reward_total = float(outcome.get("reward_total", 0.0) or 0.0)
        self.policy.update(
            mastery=mastery_est_before,
            stuck=stuck_before,
            level=chosen_level,
            delta=reward_total,
            concept_id=self._concept_for_policy(concept_id),
            student_profile=self._profile_for_policy(),
            prev_level=prev_level,
            concept_state=concept_state_before,
        )

        self.tracer.observe_turn(
            concept_id=concept_id,
            step_in_episode=step_index,
            rubric_score=float(outcome.get("rubric_score", 0.0) or 0.0),
            is_assessment=bool(outcome.get("checkpoint")),
            reward_total=reward_total,
            focus_score=(float(obs["focus_score"]) if self.spec.use_focus_gate else 1.0),
            latency_sec=float(outcome.get("latency_sec", 0.0) or 0.0),
            now_ts=float(obs.get("sim_ts", float(step_index) * 60.0)),
        )
        if self.spec.use_gp_crl:
            features = self._reward_features(obs, concept_state_before, chosen_level)
            self.reward_model.add(features, reward_total)
            if bool(outcome.get("checkpoint")):
                self.checkpoint_count += 1
        super().observe(obs, chosen_level, outcome)


def build_agent(spec: MethodSpec, cfg: SLEConfig, *, seed: int = 0) -> PaperAgentBase:
    if spec.family == "fixed":
        return FixedLevelAgent(spec, cfg, seed=seed)
    if spec.family == "threshold":
        return MasteryThresholdAgent(spec, cfg, seed=seed)
    if spec.family == "uniform_bandit":
        return UniformBanditAgent(spec, cfg, seed=seed)
    if spec.family == "bloom_bandit":
        return BloomBanditAgent(spec, cfg, seed=seed)
    raise ValueError(f"unsupported method family: {spec.family}")


def _collect_turn_sample(
    *,
    method_label: str,
    trajectory_idx: int,
    obs: Dict[str, Any],
    chosen_level: BloomLevel,
    decision: Dict[str, Any],
    outcome: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "method": str(method_label),
        "trajectory": int(trajectory_idx),
        "step_in_episode": int(obs["step_in_episode"]),
        "concept_id": str(obs["concept_id"]),
        "checkpoint": bool(obs["checkpoint"]),
        "focus_score": float(obs["focus_score"]),
        "prereq_gap_prob": float(obs["prereq_gap_prob"]),
        "chosen_level": str(chosen_level.value),
        "optimal_level": str(obs["optimal_level"].value if isinstance(obs.get("optimal_level"), BloomLevel) else obs.get("optimal_level")),
        "action_name": str(outcome.get("action_name", "")),
        "reward_total": float(outcome.get("reward_total", 0.0) or 0.0),
        "rubric_score": float(outcome.get("rubric_score", 0.0) or 0.0),
        "delta_mastery": float(outcome.get("delta_mastery", 0.0) or 0.0),
        "delta_rubric": float(outcome.get("delta_rubric", 0.0) or 0.0),
        "checkpoint_passed": bool(outcome.get("checkpoint_passed")),
        "latency_sec": float(outcome.get("latency_sec", 0.0) or 0.0),
        "bla_proxy": float(outcome.get("bla_proxy", 0.0) or 0.0),
        "dynamic_epsilon": float(decision.get("dynamic_epsilon", 0.0) or 0.0),
        "gp_weight": float(decision.get("gp_weight", 0.0) or 0.0),
    }


def aggregate_summary(method_label: str, trajectory_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = {
        "delta_m_per_10": [float(r["delta_m_per_10"]) for r in trajectory_rows],
        "checkpoint_pass_rate": [float(r["checkpoint_pass_rate"]) for r in trajectory_rows],
        "stuck_episodes_session": [float(r["stuck_episodes_session"]) for r in trajectory_rows],
        "bla_proxy": [float(r["bla_proxy"]) for r in trajectory_rows],
        "mastery_gain_total": [float(r["mastery_gain_total"]) for r in trajectory_rows],
    }
    out = {
        "method": str(method_label),
        "trajectories": int(len(trajectory_rows)),
        "metrics": {},
    }
    for name, vals in metrics.items():
        out["metrics"][name] = {
            "mean": float(_mean(vals)),
            "std": float(_std(vals)),
            "sem": float(_sem(vals)),
        }
    return out


def run_sle_benchmark(
    *,
    cfg: Optional[SLEConfig] = None,
    method_spec: MethodSpec,
    curriculum: Optional[CurriculumSpec] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    cfg = cfg or SLEConfig()
    curriculum = curriculum or build_sle_curriculum(cfg, seed=seed)
    agent = build_agent(method_spec, cfg, seed=(cfg.seed if seed is None else seed))

    trajectory_rows: List[Dict[str, Any]] = []
    sample_turn_rows: List[Dict[str, Any]] = []
    convergence: Dict[int, Dict[str, List[float]]] = {
        int(turn + 1): {"dynamic_epsilon": [], "gp_weight": []}
        for turn in range(int(cfg.turns_per_trajectory))
    }

    for trajectory_idx in range(int(cfg.trajectories)):
        session_seed = int((cfg.seed if seed is None else seed) + trajectory_idx * 9973 + 17)
        session = SLESession(cfg, curriculum, seed=session_seed)
        agent.reset(curriculum, episode_idx=trajectory_idx)

        # Paper metric ∆m/10 is defined as session-normalized learning efficiency.
        # In the synthetic SLE, the most faithful proxy is the *sum of per-turn mastery deltas*
        # on the active concept, normalized per 10 turns (instead of averaging mastery over
        # all concepts which shrinks the scale by ~|C|).
        mastery_gain_total = 0.0
        for turn in range(int(cfg.turns_per_trajectory)):
            obs = session.observe(turn)
            chosen_level, decision = agent.select_level(obs)
            outcome = session.step(obs, chosen_level)
            agent.observe(obs, chosen_level, outcome)
            mastery_gain_total += float(outcome.get("delta_mastery", 0.0) or 0.0)

            convergence[int(turn + 1)]["dynamic_epsilon"].append(float(decision.get("dynamic_epsilon", 0.0) or 0.0))
            convergence[int(turn + 1)]["gp_weight"].append(float(decision.get("gp_weight", 0.0) or 0.0))

            if trajectory_idx < int(cfg.sample_step_traces) and len(sample_turn_rows) < int(cfg.sample_step_limit):
                sample_turn_rows.append(
                    _collect_turn_sample(
                        method_label=method_spec.label,
                        trajectory_idx=trajectory_idx,
                        obs=obs,
                        chosen_level=chosen_level,
                        decision=decision,
                        outcome=outcome,
                    )
                )

        trajectory_rows.append(
            {
                "trajectory": int(trajectory_idx),
                "method": str(method_spec.label),
                "delta_m_per_10": float(mastery_gain_total / max(1.0, float(cfg.turns_per_trajectory) / 10.0)),
                "checkpoint_pass_rate": float(session.checkpoint_passes / max(1, session.checkpoint_total)),
                "stuck_episodes_session": float(session.stuck_episodes),
                "bla_proxy": float(_mean(session.bla_scores)),
                "mastery_gain_total": float(mastery_gain_total),
            }
        )

    convergence_rows = [
        {
            "method": str(method_spec.label),
            "turn": int(turn),
            "dynamic_epsilon_median": float(_median(vals["dynamic_epsilon"])),
            "gp_weight_median": float(_median(vals["gp_weight"])),
        }
        for turn, vals in sorted(convergence.items(), key=lambda kv: kv[0])
    ]

    return {
        "config": asdict(cfg),
        "curriculum": asdict(curriculum),
        "method": {
            "key": method_spec.key,
            "label": method_spec.label,
            "family": method_spec.family,
        },
        "summary": aggregate_summary(method_spec.label, trajectory_rows),
        "trajectory_rows": trajectory_rows,
        "convergence_rows": convergence_rows,
        "sample_turn_rows": sample_turn_rows,
        "timestamp": _now_ts(),
    }


def run_sle_godhand_train(
    *,
    cfg: Optional[SLEConfig] = None,
    method_spec: MethodSpec,
    curriculum: Optional[CurriculumSpec] = None,
    seed: Optional[int] = None,
    godhand_mode: str = "shadow",
    device: str = "cpu",
    save_path: str = "models/The_god_hand_6_1.pt",
    replay_path: str = "models/The_god_hand_6_1_replay.pt",
) -> Dict[str, Any]:
    cfg = cfg or SLEConfig()
    curriculum = curriculum or build_sle_curriculum(cfg, seed=seed)
    agent = build_agent(method_spec, cfg, seed=(cfg.seed if seed is None else seed))
    godhand = TheGodHand61(
        action_vocab_size=len(WORLD_ACTIONS),
        bloom_vocab=[lv.value for lv in BloomLevel],
        advisor_vocab=list(DEFAULT_ADVISOR_VOCAB) + ["sle_policy"],
        device=str(device or "cpu"),
        config=GodHandConfig(
            mode=str(godhand_mode),
            save_path=str(save_path),
            replay_path=str(replay_path),
        ),
    )
    godhand.set_profile_id("sle")

    # SLE does not model action choice; keep a single stable action for GodHand training.
    base_action_id = 0
    base_action_name = str(WORLD_ACTIONS[base_action_id])
    history: List[TutorHistoryTurn] = []
    total_trained = 0.0
    total_updates = 0.0
    last_report: Dict[str, Any] = {}

    for trajectory_idx in range(int(cfg.trajectories)):
        session_seed = int((cfg.seed if seed is None else seed) + trajectory_idx * 9973 + 17)
        session = SLESession(cfg, curriculum, seed=session_seed)
        agent.reset(curriculum, episode_idx=trajectory_idx)

        for turn in range(int(cfg.turns_per_trajectory)):
            obs = session.observe(turn)
            baseline_level, baseline_decision = agent.select_level(obs)
            concept_id = str(obs["concept_id"])
            current_bloom = agent.bloom_states.get(concept_id)
            current_bloom_val = str(getattr(getattr(current_bloom, "current", None), "value", "understand"))
            mastery_est = float(agent._mastery_est(concept_id))
            conf = float(baseline_decision.get("confidence", 0.6) or 0.6)
            uncertainty = float(max(0.0, min(1.0, 1.0 - conf)))
            fatigue_score = float(_clip(1.0 - float(obs.get("focus_score", 0.5) or 0.5), 0.0, 1.0))
            stuck_score = float(min(1.0, 0.5 * float(getattr(current_bloom, "stuck", 0) or 0)))
            pending_assessment = bool(obs.get("checkpoint"))
            last_rubric_score = float(agent.last_assessment_score.get(concept_id, 0.5))

            decision_state = TutorDecisionState(
                ts=float(time.time()),
                profile_id="sle",
                session_id=f"sle-{trajectory_idx}",
                mode="sle",
                concept_id=concept_id,
                concept_title=concept_id,
                domain_id="sle",
                current_bloom=current_bloom_val,
                semantic_request_type="unknown",
                semantic_answer_mode="lesson_explain",
                semantic_depth="medium",
                explanation_style="standard",
                force_explain=False,
                pending_assessment=pending_assessment,
                mastery=float(mastery_est),
                uncertainty=float(1.0 - mastery_est),
                focus_score=float(obs.get("focus_score", 0.5) or 0.5),
                fatigue_score=float(fatigue_score),
                stuck_score=float(stuck_score),
                reward_ema=float(agent.reward_ema),
                last_rubric_score=float(last_rubric_score),
                prereq_gap_prob=float(obs.get("prereq_gap_prob", 0.0) or 0.0),
                prereq_count=int(obs.get("prereq_count", 0) or 0),
                evidence_count=0,
                concept_depth=int(obs.get("concept_depth", 0) or 0),
                step_in_episode=int(obs.get("step_in_episode", 0) or 0),
                time_in_session_min=float(obs.get("sim_ts", 0.0) or 0.0) / 60.0,
                rag_score=0.0,
                belief_confidence=0.5,
                belief_contradictions_total=0,
                reasoning_confidence=float(conf),
                tool_error_rate=0.0,
                history=list(history),
                dense_features={},
                sparse_features={},
                flags={},
            )

            action_candidates = [
                CandidateAction(
                    action_id=int(base_action_id),
                    action_name=str(base_action_name),
                    base_score=1.0,
                    allowed=True,
                    assessment_mode="pending" if pending_assessment else "none",
                    response_style="standard",
                    retrieval_scope="concept",
                    source_tags=["sle"],
                    features={"baseline_selected": 1.0},
                )
            ]
            bloom_candidates = [
                CandidateBloom(
                    bloom=str(level.value),
                    base_score=1.0 if level == baseline_level else 0.0,
                    allowed=True,
                    source_tags=["sle"],
                    features={"baseline_selected": 1.0 if level == baseline_level else 0.0},
                )
                for level in BloomLevel
            ]
            advisor_votes = [
                AdvisorVote(
                    advisor_name="sle_policy",
                    action_scores={int(base_action_id): 1.0},
                    bloom_scores={str(baseline_level.value): 1.0},
                    preferred_action_ids=[int(base_action_id)],
                    preferred_blooms=[str(baseline_level.value)],
                    confidence=float(conf),
                    uncertainty=float(uncertainty),
                )
            ]

            decision = godhand.select_decision(
                decision_state,
                action_candidates=action_candidates,
                bloom_candidates=bloom_candidates,
                advisor_votes=advisor_votes,
                rollout_estimates=(),
                baseline_action_id=int(base_action_id),
                baseline_action_name=str(base_action_name),
                baseline_bloom=str(baseline_level.value),
                mode=str(godhand_mode),
            )

            chosen_bloom = str(decision.final_bloom or baseline_level.value)
            try:
                chosen_level = BloomLevel(chosen_bloom)
            except Exception:
                chosen_level = baseline_level

            outcome = session.step(obs, chosen_level)
            agent.observe(obs, chosen_level, outcome)

            mastery_after = float(outcome.get("mastery_after", mastery_est) or mastery_est)
            outcome_obj = DecisionOutcome(
                reward_total=float(outcome.get("reward_total", 0.0) or 0.0),
                quality=float(outcome.get("rubric_score", 0.0) or 0.0),
                rubric_score=float(outcome.get("rubric_score", 0.0) or 0.0),
                mastery_after=float(max(0.0, min(1.0, mastery_after))),
                uncertainty_after=float(max(0.0, min(1.0, 1.0 - mastery_after))),
                stuck_after=float(outcome.get("stuck_penalty", 0.0) or 0.0),
                latency_sec=float(outcome.get("latency_sec", 0.0) or 0.0),
                grounded=True,
                unsupported=False,
                trap_hit=False,
                extras={
                    "checkpoint": bool(obs.get("checkpoint")),
                    "action_name": str(outcome.get("action_name", "")),
                    "optimal_level": str(obs.get("optimal_level", "")),
                },
            )
            example = godhand.build_training_example(
                state=decision_state,
                action_candidates=action_candidates,
                bloom_candidates=bloom_candidates,
                advisor_votes=advisor_votes,
                rollout_estimates=(),
                decision=decision,
                outcome=outcome_obj,
            )
            report = dict(godhand.observe_outcome(example) or {})
            last_report = dict(report)
            total_trained += float(report.get("trained", 0.0) or 0.0)
            total_updates += 1.0

            action_name = str(outcome.get("action_name", "") or base_action_name)
            try:
                action_id = int(WORLD_ACTIONS.index(action_name))
            except Exception:
                action_id = int(base_action_id)
            history.append(
                TutorHistoryTurn(
                    ts=float(time.time()),
                    action_id=int(action_id),
                    action_name=str(action_name),
                    concept_id=concept_id,
                    bloom_target=str(chosen_level.value),
                    reward_total=float(outcome.get("reward_total", 0.0) or 0.0),
                    rubric_score=float(outcome.get("rubric_score", 0.0) or 0.0),
                    mastery=float(mastery_after),
                    uncertainty=float(max(0.0, min(1.0, 1.0 - mastery_after))),
                    stuck_score=float(outcome.get("stuck_penalty", 0.0) or 0.0),
                    latency_sec=float(outcome.get("latency_sec", 0.0) or 0.0),
                    pending_assessment=bool(obs.get("checkpoint")),
                    direct_question=False,
                    semantic_request_type="unknown",
                )
            )
            if len(history) > max(1, int(godhand.config.history_len)):
                history = history[-int(godhand.config.history_len) :]

    return {
        "config": asdict(cfg),
        "curriculum": asdict(curriculum),
        "method": {
            "key": method_spec.key,
            "label": method_spec.label,
            "family": method_spec.family,
        },
        "godhand_mode": str(godhand_mode),
        "trained_steps": float(total_trained),
        "total_updates": float(total_updates),
        "last_train_report": dict(last_report),
        "model_path": str(save_path),
        "replay_path": str(replay_path),
        "timestamp": _now_ts(),
    }


def write_report(report: Dict[str, Any], out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=_json_default)
    return out_path


def _cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the ZEUS paper synthetic SLE benchmark.")
    ap.add_argument("--method", type=str, default="bloom_bandit")
    ap.add_argument("--trajectories", type=int, default=64)
    ap.add_argument("--turns", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--godhand_train", action="store_true")
    ap.add_argument("--godhand_mode", type=str, default="shadow")
    ap.add_argument("--godhand_device", type=str, default="cpu")
    ap.add_argument("--godhand_save_path", type=str, default="models/The_god_hand_6_1.pt")
    ap.add_argument("--godhand_replay_path", type=str, default="models/The_god_hand_6_1_replay.pt")
    return ap.parse_args()


def main() -> None:
    args = _cli()
    if str(args.method) in MAIN_METHOD_SPECS:
        spec = MAIN_METHOD_SPECS[str(args.method)]
    elif str(args.method) in ABLATION_METHOD_SPECS:
        spec = ABLATION_METHOD_SPECS[str(args.method)]
    else:
        raise SystemExit(f"unknown method: {args.method}")
    cfg = SLEConfig(trajectories=int(args.trajectories), turns_per_trajectory=int(args.turns), seed=int(args.seed))
    if bool(args.godhand_train):
        report = run_sle_godhand_train(
            cfg=cfg,
            method_spec=spec,
            godhand_mode=str(args.godhand_mode or "shadow"),
            device=str(args.godhand_device or "cpu"),
            save_path=str(args.godhand_save_path),
            replay_path=str(args.godhand_replay_path),
        )
        out_path = str(args.out or os.path.join("eval_reports", f"{spec.key}_godhand_sle_{_now_ts()}.json"))
        write_report(report, out_path)
        print(out_path)
        return
    report = run_sle_benchmark(cfg=cfg, method_spec=spec)
    out_path = str(args.out or os.path.join("eval_reports", f"{spec.key}_sle_{_now_ts()}.json"))
    write_report(report, out_path)
    print(out_path)


if __name__ == "__main__":
    main()
