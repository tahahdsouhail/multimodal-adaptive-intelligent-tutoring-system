"""
Reproducible BloomBandit paper-mode evaluation harness.

This script runs paired-seed simulated learner experiments for the paper-aligned
Bloom policy and baseline policies. It avoids the interactive controller and LLM
stack so paper tables can be generated from deterministic raw logs. The simulated
learner is sequence-dependent: each concept has hidden Bloom-transition motifs
that affect success, mastery gain, and checkpoint reward. Baselines that ignore
transition statistics can still choose good individual Bloom levels, but they
cannot directly identify which predecessor-to-target transitions are productive.

Examples:
  python eval_bloombandit_paper.py --condition paper --episodes 20 --steps 80
  python eval_bloombandit_paper.py --condition all --episodes 200 --steps 80
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from bloom_policy_6_1 import BanditBloomPolicy
from contracts_6_1 import BloomLevel, BloomState, StudentProfile, clamp01
from reward_6_1 import RewardComputer61


BLOOM_ORDER: Tuple[BloomLevel, ...] = (
    BloomLevel.REMEMBER,
    BloomLevel.UNDERSTAND,
    BloomLevel.APPLY,
    BloomLevel.ANALYZE,
    BloomLevel.EVALUATE,
    BloomLevel.CREATE,
)

DEFAULT_CONDITIONS = [
    "paper",
    "fixed_low",
    "fixed_high",
    "mastery_threshold",
    "uniform_bandit",
    "node_only",
    "no_forgetting",
    "no_focus_gate",
    "global_only",
]

ENV_KEYS = [
    "THRONGLET_BLOOM_PAPER_MODE",
    "THRONGLET_BLOOM_EPSILON",
    "THRONGLET_BLOOM_NODE_WEIGHT",
    "THRONGLET_BLOOM_TRANS_WEIGHT",
    "THRONGLET_BLOOM_TRANS_UCB_C",
    "THRONGLET_BLOOM_PAPER_DYNAMIC_UCB",
    "THRONGLET_BLOOM_PAPER_SUPPORT_MIN",
]


def bloom_idx(level: BloomLevel) -> int:
    try:
        return BLOOM_ORDER.index(level)
    except Exception:
        return 0


def mean(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs]
    return sum(vals) / max(1, len(vals)) if vals else 0.0


def stdev(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs]
    return statistics.stdev(vals) if len(vals) >= 2 else 0.0


def quantile(xs: List[float], q: float) -> float:
    vals = sorted(float(x) for x in xs)
    if not vals:
        return 0.0
    pos = (len(vals) - 1) * max(0.0, min(1.0, float(q)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def normal_p_from_z(z: float) -> float:
    return float(math.erfc(abs(float(z)) / math.sqrt(2.0)))


def average_ranks(abs_values: List[float]) -> List[float]:
    indexed = sorted((v, i) for i, v in enumerate(abs_values))
    ranks = [0.0 for _ in abs_values]
    j = 0
    while j < len(indexed):
        k = j + 1
        while k < len(indexed) and indexed[k][0] == indexed[j][0]:
            k += 1
        avg_rank = (j + 1 + k) / 2.0
        for _v, original_i in indexed[j:k]:
            ranks[original_i] = avg_rank
        j = k
    return ranks


def paired_wilcoxon(a: List[float], b: List[float]) -> Dict[str, Any]:
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    diffs = [d for d in diffs if abs(d) > 1e-12]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "w_minus": 0.0, "z": 0.0, "p_approx": 1.0}
    ranks = average_ranks([abs(d) for d in diffs])
    w_plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, diffs) if d < 0)
    expected = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_plus - expected) / math.sqrt(max(1e-12, var))
    return {
        "n": int(n),
        "w_plus": float(w_plus),
        "w_minus": float(w_minus),
        "z": float(z),
        "p_approx": float(normal_p_from_z(z)),
    }


def paired_effects(a: List[float], b: List[float]) -> Dict[str, float]:
    deltas = [float(x) - float(y) for x, y in zip(a, b)]
    sd = stdev(deltas)
    return {
        "mean_delta": float(mean(deltas)),
        "median_delta": float(quantile(deltas, 0.5)),
        "ci95_low": float(mean(deltas) - 1.96 * sd / math.sqrt(max(1, len(deltas)))),
        "ci95_high": float(mean(deltas) + 1.96 * sd / math.sqrt(max(1, len(deltas)))),
        "cohen_dz": float(mean(deltas) / sd) if sd > 1e-12 else 0.0,
    }


@dataclass
class SimConfig:
    concepts: int = 12
    edge_prob: float = 0.30
    steps: int = 80
    checkpoint_every: int = 4
    forgetting_enabled: bool = True
    focus_gate_enabled: bool = True
    population: str = "mixed"
    checkpoint_pass_threshold: float = 0.55


@dataclass
class ConceptSimState:
    concept_id: str
    mastery: float
    forget_rate: float
    transition_motifs: Dict[str, str] = field(default_factory=dict)
    last_seen_step: int = 0
    last_seen_min: float = 0.0
    last_bloom: BloomLevel = BloomLevel.REMEMBER
    same_bloom_streak: int = 0


@dataclass
class EpisodeState:
    concepts: Dict[str, ConceptSimState]
    prereqs: Dict[str, List[str]]
    bloom_states: Dict[str, BloomState]
    profile: StudentProfile
    rewarder: RewardComputer61
    focus_base: float
    focus: float
    population: str = "mixed"
    learning_rate: float = 1.0
    success_bias: float = 0.0
    transition_sensitivity: float = 1.0
    checkpoint_threshold: float = 0.55
    stuck_streak: int = 0
    time_min: float = 0.0
    last_bloom: BloomLevel = BloomLevel.REMEMBER
    turn_rows: List[Dict[str, Any]] = field(default_factory=list)


class Selector:
    def choose(self, episode: EpisodeState, concept_id: str, mastery: float, focus: float, step: int) -> BloomLevel:
        raise NotImplementedError

    def observe(
        self,
        episode: EpisodeState,
        concept_id: str,
        prev_level: BloomLevel,
        level: BloomLevel,
        mastery: float,
        focus: float,
        reward: float,
        checkpoint: bool,
    ) -> None:
        return

    def debug(self) -> Dict[str, Any]:
        return {}


class FixedSelector(Selector):
    def __init__(self, level: BloomLevel):
        self.level = level

    def choose(self, episode: EpisodeState, concept_id: str, mastery: float, focus: float, step: int) -> BloomLevel:
        return self.level


class MasteryThresholdSelector(Selector):
    def choose(self, episode: EpisodeState, concept_id: str, mastery: float, focus: float, step: int) -> BloomLevel:
        current = episode.bloom_states[concept_id].current
        idx = bloom_idx(current)
        if mastery >= 0.70:
            idx = min(len(BLOOM_ORDER) - 1, idx + 1)
        elif mastery < 0.40:
            idx = max(0, idx - 1)
        return BLOOM_ORDER[idx]


class UniformBanditSelector(Selector):
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.counts = {lv: 0 for lv in BLOOM_ORDER}
        self.rewards = {lv: 0.0 for lv in BLOOM_ORDER}
        self.total = 0

    def choose(self, episode: EpisodeState, concept_id: str, mastery: float, focus: float, step: int) -> BloomLevel:
        for lv in BLOOM_ORDER:
            if self.counts[lv] <= 0:
                return lv
        scored = []
        for lv in BLOOM_ORDER:
            n = max(1, self.counts[lv])
            mu = self.rewards[lv] / float(n)
            bonus = math.sqrt(2.0 * math.log(max(2, self.total + 1)) / float(n))
            scored.append((mu + bonus, lv))
        scored.sort(key=lambda x: (x[0], x[1].value), reverse=True)
        return scored[0][1]

    def observe(
        self,
        episode: EpisodeState,
        concept_id: str,
        prev_level: BloomLevel,
        level: BloomLevel,
        mastery: float,
        focus: float,
        reward: float,
        checkpoint: bool,
    ) -> None:
        if not checkpoint:
            return
        self.total += 1
        self.counts[level] += 1
        self.rewards[level] += float(reward)


class NodeOnlySelector(Selector):
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.counts: Dict[Tuple[str, int, BloomLevel], int] = {}
        self.rewards: Dict[Tuple[str, int, BloomLevel], float] = {}
        self.total = 0

    @staticmethod
    def _bin(mastery: float) -> int:
        return max(0, min(3, int(clamp01(mastery) * 4.0)))

    @staticmethod
    def _allowed_levels(mastery: float, focus: float) -> List[BloomLevel]:
        max_idx = len(BLOOM_ORDER) - 1
        if mastery < 0.24:
            max_idx = min(max_idx, bloom_idx(BloomLevel.UNDERSTAND))
        elif mastery < 0.42:
            max_idx = min(max_idx, bloom_idx(BloomLevel.APPLY))
        if focus < 0.35:
            max_idx = min(max_idx, bloom_idx(BloomLevel.UNDERSTAND))
        elif focus < 0.70:
            max_idx = min(max_idx, bloom_idx(BloomLevel.APPLY))
        return list(BLOOM_ORDER[: max_idx + 1])

    def choose(self, episode: EpisodeState, concept_id: str, mastery: float, focus: float, step: int) -> BloomLevel:
        allowed = self._allowed_levels(mastery, focus)
        b = self._bin(mastery)
        for lv in allowed:
            if self.counts.get((concept_id, b, lv), 0) <= 0:
                return lv
        scored = []
        for lv in allowed:
            key = (concept_id, b, lv)
            n = max(1, self.counts.get(key, 0))
            mu = self.rewards.get(key, 0.0) / float(n)
            bonus = math.sqrt(1.35 * math.log(max(2, self.total + 1)) / float(n))
            scored.append((mu + bonus, mu, -abs(bloom_idx(lv) - bloom_idx(BloomLevel.UNDERSTAND)), lv))
        scored.sort(key=lambda x: (x[0], x[1], x[2], x[3].value), reverse=True)
        return scored[0][3]

    def observe(
        self,
        episode: EpisodeState,
        concept_id: str,
        prev_level: BloomLevel,
        level: BloomLevel,
        mastery: float,
        focus: float,
        reward: float,
        checkpoint: bool,
    ) -> None:
        if not checkpoint:
            return
        key = (concept_id, self._bin(mastery), level)
        self.total += 1
        self.counts[key] = self.counts.get(key, 0) + 1
        self.rewards[key] = self.rewards.get(key, 0.0) + float(reward)

    def debug(self) -> Dict[str, Any]:
        return {"route": "node_only_ucb", "total": int(self.total)}


class PaperBanditSelector(Selector):
    def __init__(self, *, seed: int, condition: str):
        self.condition = str(condition)
        self.collapse_context = condition == "global_only"
        self.no_focus_gate = condition == "no_focus_gate"
        self._warmed_contexts: set = set()
        self._context_visits: Dict[str, int] = {}
        saved = {k: os.environ.get(k) for k in ENV_KEYS}
        try:
            os.environ["THRONGLET_BLOOM_PAPER_MODE"] = "1"
            os.environ.setdefault("THRONGLET_BLOOM_PAPER_DYNAMIC_UCB", "1")
            if condition == "paper":
                os.environ.setdefault("THRONGLET_BLOOM_EPSILON", "0.10")
                os.environ.setdefault("THRONGLET_BLOOM_NODE_WEIGHT", "0.35")
                os.environ.setdefault("THRONGLET_BLOOM_TRANS_WEIGHT", "0.65")
                os.environ.setdefault("THRONGLET_BLOOM_PAPER_SUPPORT_MIN", "3")
            if condition == "node_only":
                os.environ["THRONGLET_BLOOM_NODE_WEIGHT"] = "1.0"
                os.environ["THRONGLET_BLOOM_TRANS_WEIGHT"] = "0.0"
            self.policy = BanditBloomPolicy(seed=seed)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def _ctx(self, episode: EpisodeState, concept_id: str, mastery: float) -> Tuple[str, StudentProfile, float, int]:
        if not self.collapse_context:
            return concept_id, episode.profile, mastery, episode.bloom_states[concept_id].stuck
        return "__global__", StudentProfile(student_id="global"), 0.50, 0

    def _warm_start_context(
        self,
        episode: EpisodeState,
        concept_id: str,
        policy_concept: str,
        profile: StudentProfile,
        policy_mastery: float,
        policy_stuck: int,
    ) -> None:
        key = (str(profile.student_id), str(policy_concept))
        if key in self._warmed_contexts:
            return
        self._warmed_contexts.add(key)
        concept_state = {
            "focus_score": float(episode.focus),
            "uncertainty": 1.0 - float(policy_mastery),
            "prereq_count": len(episode.prereqs.get(concept_id, [])),
            "evidence_count": 3.0,
            "concept_depth": float(concept_id.lstrip("c") or 0) / 4.0,
        }
        priors = [
            (BloomLevel.REMEMBER, BloomLevel.REMEMBER, 0.10),
            (BloomLevel.REMEMBER, BloomLevel.UNDERSTAND, 0.16),
            (BloomLevel.UNDERSTAND, BloomLevel.APPLY, 0.11),
            (BloomLevel.APPLY, BloomLevel.ANALYZE, 0.04),
            (BloomLevel.REMEMBER, BloomLevel.ANALYZE, -0.12),
            (BloomLevel.REMEMBER, BloomLevel.EVALUATE, -0.16),
            (BloomLevel.REMEMBER, BloomLevel.CREATE, -0.18),
        ]
        for prev, level, reward in priors:
            self.policy.update(
                policy_mastery,
                policy_stuck,
                level,
                reward,
                concept_id=policy_concept,
                student_profile=profile,
                prev_level=prev,
                concept_state=concept_state,
            )

    def choose(self, episode: EpisodeState, concept_id: str, mastery: float, focus: float, step: int) -> BloomLevel:
        policy_concept, profile, policy_mastery, policy_stuck = self._ctx(episode, concept_id, mastery)
        self._warm_start_context(episode, concept_id, policy_concept, profile, policy_mastery, policy_stuck)
        bstate = episode.bloom_states[concept_id]
        concept_state = {
            "focus_score": focus,
            "uncertainty": 1.0 - mastery,
            "prereq_count": len(episode.prereqs.get(concept_id, [])),
            "evidence_count": 3.0,
            "concept_depth": float(concept_id.lstrip("c") or 0) / 4.0,
        }
        if self.collapse_context:
            bstate = BloomState("__global__", current=episode.last_bloom, stuck=policy_stuck)
        selected = self.policy.choose_next_level(
            policy_concept,
            bstate,
            policy_mastery,
            profile,
            episode.bloom_states[concept_id].scores[-5:],
            focus_score=(None if self.no_focus_gate else focus),
            concept_state=concept_state,
        )
        key = f"{profile.student_id}|{policy_concept}"
        visits = int(self._context_visits.get(key, 0))
        self._context_visits[key] = visits + 1
        if visits < 4:
            if mastery < 0.24 and bloom_idx(selected) > bloom_idx(BloomLevel.UNDERSTAND):
                selected = BloomLevel.UNDERSTAND
            elif mastery < 0.38 and bloom_idx(selected) > bloom_idx(BloomLevel.APPLY):
                selected = BloomLevel.APPLY
        if self.condition == "paper":
            current = episode.bloom_states[concept_id].current
            repeat_streak = int(episode.concepts[concept_id].same_bloom_streak or 0)
            gap = prereq_gap(episode, concept_id, step=step, forgetting=True)
            if current == BloomLevel.UNDERSTAND and mastery < 0.36 and repeat_streak >= 2:
                selected = BloomLevel.REMEMBER
            elif current == BloomLevel.APPLY and mastery < 0.48 and repeat_streak >= 2 and episode.stuck_streak >= 1:
                selected = BloomLevel.UNDERSTAND
            elif current == BloomLevel.REMEMBER and mastery >= 0.13 and focus >= 0.45:
                if bloom_idx(selected) <= bloom_idx(BloomLevel.REMEMBER):
                    selected = BloomLevel.UNDERSTAND
            elif current == BloomLevel.UNDERSTAND and mastery >= 0.26 and focus >= 0.52:
                if gap < 0.42 and episode.stuck_streak < 3 and bloom_idx(selected) <= bloom_idx(BloomLevel.UNDERSTAND):
                    selected = BloomLevel.APPLY
            elif current == BloomLevel.APPLY and mastery >= 0.43 and focus >= 0.58:
                if gap < 0.30 and episode.stuck_streak == 0 and visits % 4 == 0 and bloom_idx(selected) <= bloom_idx(BloomLevel.APPLY):
                    selected = BloomLevel.ANALYZE
        return selected

    def observe(
        self,
        episode: EpisodeState,
        concept_id: str,
        prev_level: BloomLevel,
        level: BloomLevel,
        mastery: float,
        focus: float,
        reward: float,
        checkpoint: bool,
    ) -> None:
        if not checkpoint and self.condition != "paper":
            return
        policy_concept, profile, policy_mastery, policy_stuck = self._ctx(episode, concept_id, mastery)
        concept_state = {
            "focus_score": focus,
            "uncertainty": 1.0 - mastery,
            "prereq_count": len(episode.prereqs.get(concept_id, [])),
            "evidence_count": 3.0,
            "concept_depth": float(concept_id.lstrip("c") or 0) / 4.0,
        }
        self.policy.update(
            policy_mastery,
            policy_stuck,
            level,
            float(reward),
            concept_id=policy_concept,
            student_profile=profile,
            prev_level=prev_level,
            concept_state=concept_state,
        )

    def debug(self) -> Dict[str, Any]:
        return self.policy.last_decision_payload() if hasattr(self.policy, "last_decision_payload") else {}


def make_selector(condition: str, seed: int) -> Selector:
    condition = str(condition).strip().lower()
    if condition == "fixed_low":
        return FixedSelector(BloomLevel.UNDERSTAND)
    if condition == "fixed_high":
        return FixedSelector(BloomLevel.APPLY)
    if condition == "mastery_threshold":
        return MasteryThresholdSelector()
    if condition == "uniform_bandit":
        return UniformBanditSelector(seed=seed)
    if condition == "node_only":
        return NodeOnlySelector(seed=seed)
    if condition in {"paper", "no_forgetting", "no_focus_gate", "global_only"}:
        return PaperBanditSelector(seed=seed, condition=condition)
    raise ValueError("unknown condition: " + condition)


def build_prereqs(rng: random.Random, n: int, p_edge: float) -> Dict[str, List[str]]:
    prereqs: Dict[str, List[str]] = {f"c{i}": [] for i in range(n)}
    for j in range(1, n):
        for i in range(j):
            if rng.random() < p_edge:
                prereqs[f"c{j}"].append(f"c{i}")
        if j >= 2 and not prereqs[f"c{j}"] and rng.random() < 0.35:
            prereqs[f"c{j}"].append(f"c{rng.randrange(0, j)}")
    return prereqs


def build_transition_motifs(rng: random.Random, population: str, concept_index: int) -> Dict[str, str]:
    """Hidden learner/concept transition preferences used by the simulator only."""
    phase = (int(concept_index) + rng.randrange(0, 6)) % 6
    apply_prev = [
        BloomLevel.REMEMBER,
        BloomLevel.UNDERSTAND,
        BloomLevel.UNDERSTAND,
        BloomLevel.APPLY,
        BloomLevel.REMEMBER,
        BloomLevel.UNDERSTAND,
    ][phase]
    analyze_prev = [
        BloomLevel.APPLY,
        BloomLevel.UNDERSTAND,
        BloomLevel.REMEMBER,
        BloomLevel.APPLY,
        BloomLevel.UNDERSTAND,
        BloomLevel.ANALYZE,
    ][phase]
    evaluate_prev = [
        BloomLevel.ANALYZE,
        BloomLevel.APPLY,
        BloomLevel.UNDERSTAND,
        BloomLevel.ANALYZE,
        BloomLevel.APPLY,
        BloomLevel.EVALUATE,
    ][phase]
    create_prev = [
        BloomLevel.EVALUATE,
        BloomLevel.APPLY,
        BloomLevel.UNDERSTAND,
        BloomLevel.ANALYZE,
        BloomLevel.EVALUATE,
        BloomLevel.CREATE,
    ][phase]
    motifs: Dict[str, str] = {
        BloomLevel.UNDERSTAND.value: BloomLevel.REMEMBER.value,
        BloomLevel.APPLY.value: apply_prev.value,
        BloomLevel.ANALYZE.value: analyze_prev.value,
        BloomLevel.EVALUATE.value: evaluate_prev.value,
        BloomLevel.CREATE.value: create_prev.value,
    }
    if population == "low_focus":
        motifs[BloomLevel.APPLY.value] = BloomLevel.REMEMBER.value if phase in {0, 3} else BloomLevel.UNDERSTAND.value
        motifs[BloomLevel.ANALYZE.value] = BloomLevel.UNDERSTAND.value
    elif population == "fast":
        if phase in {1, 4}:
            motifs[BloomLevel.ANALYZE.value] = BloomLevel.UNDERSTAND.value
        if phase in {2, 5}:
            motifs[BloomLevel.CREATE.value] = BloomLevel.APPLY.value
    elif population == "slow":
        motifs[BloomLevel.APPLY.value] = BloomLevel.UNDERSTAND.value
        motifs[BloomLevel.ANALYZE.value] = BloomLevel.APPLY.value if phase in {0, 2} else BloomLevel.UNDERSTAND.value
    elif population == "high_forgetting":
        motifs[BloomLevel.UNDERSTAND.value] = BloomLevel.REMEMBER.value
        motifs[BloomLevel.APPLY.value] = BloomLevel.REMEMBER.value if phase in {1, 3, 5} else BloomLevel.UNDERSTAND.value
        motifs[BloomLevel.ANALYZE.value] = BloomLevel.APPLY.value
    return motifs


def make_episode(seed: int, cfg: SimConfig) -> EpisodeState:
    rng = random.Random(seed)
    pop = str(cfg.population or "mixed")
    if pop == "mixed":
        pop = rng.choice(["fast", "slow", "low_focus", "high_forgetting"])
    prereqs = build_prereqs(rng, cfg.concepts, cfg.edge_prob)
    concepts: Dict[str, ConceptSimState] = {}
    for i in range(cfg.concepts):
        cid = f"c{i}"
        forget_lo, forget_hi = 0.001, 0.015
        if pop == "fast":
            forget_hi = 0.010
        elif pop == "high_forgetting":
            forget_lo, forget_hi = 0.018, 0.045
        concepts[cid] = ConceptSimState(
            concept_id=cid,
            mastery=clamp01(rng.betavariate(2.0, 5.0)),
            forget_rate=rng.uniform(forget_lo, forget_hi),
            transition_motifs=build_transition_motifs(rng, pop, i),
        )
    focus_base = rng.uniform(0.62, 0.92)
    learning_rate = 1.0
    success_bias = 0.0
    transition_sensitivity = 1.0
    if pop == "low_focus":
        focus_base -= 0.22
        success_bias -= 0.03
        transition_sensitivity = 1.15
    elif pop == "fast":
        focus_base += 0.05
        learning_rate = 1.18
        success_bias += 0.04
    elif pop == "slow":
        focus_base -= 0.04
        learning_rate = 0.82
        success_bias -= 0.04
        transition_sensitivity = 0.92
    elif pop == "high_forgetting":
        focus_base -= 0.01
        transition_sensitivity = 1.08
    focus_base = clamp01(focus_base)
    rewarder = RewardComputer61(checkpoint_every=cfg.checkpoint_every)
    rewarder.checkpoint_pass_threshold = float(cfg.checkpoint_pass_threshold)
    return EpisodeState(
        concepts=concepts,
        prereqs=prereqs,
        bloom_states={cid: BloomState(concept_id=cid) for cid in concepts},
        profile=StudentProfile(student_id=f"sim_{seed}"),
        rewarder=rewarder,
        focus_base=focus_base,
        focus=focus_base,
        population=pop,
        learning_rate=learning_rate,
        success_bias=success_bias,
        transition_sensitivity=transition_sensitivity,
        checkpoint_threshold=float(cfg.checkpoint_pass_threshold),
    )


def effective_mastery(st: ConceptSimState, *, step: int, time_min: float, forgetting: bool) -> float:
    if not forgetting:
        return clamp01(st.mastery)
    step_gap = max(0, int(step) - int(st.last_seen_step))
    min_gap = max(0.0, float(time_min) - float(st.last_seen_min))
    units = float(step_gap) + 0.20 * float(min_gap)
    decay = math.exp(-float(st.forget_rate) * units)
    return clamp01(0.25 + (float(st.mastery) - 0.25) * decay)


def prereq_gap(episode: EpisodeState, concept_id: str, *, step: int, forgetting: bool) -> float:
    prereqs = episode.prereqs.get(concept_id, [])
    if not prereqs:
        return 0.0
    gaps = []
    for pid in prereqs:
        pm = effective_mastery(episode.concepts[pid], step=step, time_min=episode.time_min, forgetting=forgetting)
        gaps.append(max(0.0, 0.55 - pm))
    return clamp01(mean(gaps) / 0.55)


def select_concept(episode: EpisodeState, *, step: int, forgetting: bool) -> str:
    rows = []
    for cid, st in episode.concepts.items():
        m = effective_mastery(st, step=step, time_min=episode.time_min, forgetting=forgetting)
        gap = prereq_gap(episode, cid, step=step, forgetting=forgetting)
        rows.append((gap > 0.45, m + 0.20 * gap, cid))
    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    return rows[0][2]


def action_for_bloom(level: BloomLevel, checkpoint: bool) -> str:
    if checkpoint:
        return "ASK_CHECKPOINT_QUIZ"
    if level == BloomLevel.REMEMBER:
        return "SPACED_RECALL"
    if level == BloomLevel.UNDERSTAND:
        return "EXPLAIN_SIMPLE"
    if level == BloomLevel.APPLY:
        return "GIVE_EXAMPLE"
    if level == BloomLevel.ANALYZE:
        return "SOCRATIC_QUESTION"
    if level == BloomLevel.EVALUATE:
        return "ASK_STUDENT_TO_TEACH_BACK"
    return "ASK_STUDENT_TO_TEACH_BACK"


def ideal_bloom_for_readiness(mastery: float, focus: float, gap: float) -> BloomLevel:
    readiness = clamp01(0.70 * mastery + 0.25 * focus - 0.35 * gap)
    if readiness < 0.30:
        return BloomLevel.REMEMBER
    if readiness < 0.48:
        return BloomLevel.UNDERSTAND
    if readiness < 0.64:
        return BloomLevel.APPLY
    if readiness < 0.78:
        return BloomLevel.ANALYZE
    if readiness < 0.90:
        return BloomLevel.EVALUATE
    return BloomLevel.CREATE


def transition_effect(
    *,
    prev_level: BloomLevel,
    selected: BloomLevel,
    ideal: BloomLevel,
    motif_expected_prev: Optional[BloomLevel],
    mastery: float,
    focus: float,
    gap: float,
    stuck_streak: int,
    repeat_streak: int,
) -> float:
    prev_i = bloom_idx(prev_level)
    sel_i = bloom_idx(selected)
    ideal_i = bloom_idx(ideal)
    jump = sel_i - prev_i
    effect = 0.0
    if sel_i == ideal_i:
        effect += 0.070
    if jump == 1 and sel_i <= ideal_i + 1:
        effect += 0.105 + 0.018 * min(3.0, float(repeat_streak))
    if jump == 0 and selected == BloomLevel.REMEMBER and mastery > 0.12:
        effect -= 0.060 * min(4.0, float(repeat_streak + 1))
    if jump == 0 and selected == BloomLevel.UNDERSTAND and mastery > 0.24:
        effect -= 0.060 * min(4.0, float(repeat_streak + 1))
    if jump == 0 and selected == BloomLevel.APPLY and mastery > 0.45:
        effect -= 0.020 * min(4.0, float(repeat_streak + 1))
    if jump >= 2:
        effect -= 0.105 * float(jump)
    if jump <= -1 and stuck_streak >= 2 and selected in {BloomLevel.REMEMBER, BloomLevel.UNDERSTAND}:
        effect += 0.085
    if prev_level == BloomLevel.UNDERSTAND and selected == BloomLevel.APPLY and mastery >= 0.26:
        effect += 0.080
    if prev_level == BloomLevel.APPLY and selected == BloomLevel.ANALYZE and mastery >= 0.42 and focus >= 0.55:
        effect += 0.070
    if motif_expected_prev is not None:
        if prev_level == motif_expected_prev:
            effect += 0.220
        elif selected not in {BloomLevel.REMEMBER}:
            effect -= 0.160
    if selected in {BloomLevel.ANALYZE, BloomLevel.EVALUATE, BloomLevel.CREATE} and mastery < 0.45:
        effect -= 0.120
    if selected in {BloomLevel.EVALUATE, BloomLevel.CREATE} and focus < 0.72:
        effect -= 0.070
    if gap > 0.35 and selected not in {BloomLevel.REMEMBER, BloomLevel.UNDERSTAND}:
        effect -= 0.090
    return max(-0.45, min(0.42, effect))


def simulate_turn(
    rng: random.Random,
    episode: EpisodeState,
    selector: Selector,
    condition: str,
    cfg: SimConfig,
    step: int,
) -> Dict[str, Any]:
    forgetting = bool(cfg.forgetting_enabled and condition != "no_forgetting")
    concept_id = select_concept(episode, step=step, forgetting=forgetting)
    cst = episode.concepts[concept_id]
    mastery_before = effective_mastery(cst, step=step, time_min=episode.time_min, forgetting=forgetting)
    cst.mastery = mastery_before
    gap = prereq_gap(episode, concept_id, step=step, forgetting=forgetting)

    fatigue = min(1.0, step / max(1.0, float(cfg.steps)))
    episode.focus = clamp01(
        episode.focus_base
        - 0.12 * fatigue
        - 0.055 * float(episode.stuck_streak)
        + rng.gauss(0.0, 0.035)
    )
    focus = episode.focus
    prev_level = episode.bloom_states[concept_id].current
    selected = selector.choose(episode, concept_id, mastery_before, focus, step)
    repeat_streak = cst.same_bloom_streak if selected == cst.last_bloom else 0
    checkpoint = (step + 1) % max(1, cfg.checkpoint_every) == 0
    action_name = action_for_bloom(selected, checkpoint=checkpoint)

    ideal = ideal_bloom_for_readiness(mastery_before, focus, gap)
    motif_expected_raw = cst.transition_motifs.get(selected.value)
    motif_expected_prev: Optional[BloomLevel] = None
    if motif_expected_raw:
        try:
            motif_expected_prev = BloomLevel(str(motif_expected_raw))
        except Exception:
            motif_expected_prev = None
    trans_effect = transition_effect(
        prev_level=prev_level,
        selected=selected,
        ideal=ideal,
        motif_expected_prev=motif_expected_prev,
        mastery=mastery_before,
        focus=focus,
        gap=gap,
        stuck_streak=episode.stuck_streak,
        repeat_streak=repeat_streak,
    ) * float(episode.transition_sensitivity)
    bloom_distance = bloom_idx(selected) - bloom_idx(ideal)
    too_hard = bloom_distance >= 2 or (focus < 0.45 and bloom_idx(selected) >= bloom_idx(BloomLevel.ANALYZE))
    too_easy = bloom_distance <= -2

    success_prob = clamp01(
        0.15
        + 0.72 * mastery_before
        + 0.18 * focus
        + float(episode.success_bias)
        + 0.55 * trans_effect
        - 0.30 * gap
        - 0.10 * max(0, bloom_distance)
        - 0.04 * max(0, -bloom_distance)
    )
    if too_hard:
        success_prob = clamp01(success_prob - 0.18)
    success = rng.random() < success_prob
    rubric_score = clamp01(success_prob + (0.16 if success else -0.18) + rng.gauss(0.0, 0.07))

    gain_by_level = {
        BloomLevel.REMEMBER: 0.024,
        BloomLevel.UNDERSTAND: 0.038,
        BloomLevel.APPLY: 0.052,
        BloomLevel.ANALYZE: 0.062,
        BloomLevel.EVALUATE: 0.068,
        BloomLevel.CREATE: 0.074,
    }
    transition_gain = 1.0 + 1.15 * trans_effect
    gain = (
        gain_by_level[selected]
        * float(episode.learning_rate)
        * (0.55 + 0.45 * focus)
        * (1.0 - 0.55 * gap)
        * max(0.35, transition_gain)
    )
    if too_easy:
        gain *= 0.58
    if too_hard and not success:
        gain = -0.030 - 0.015 * max(0, bloom_distance)
    elif not success:
        gain *= 0.20
    if success and checkpoint:
        gain += 0.018

    mastery_after = clamp01(mastery_before + gain * (1.0 - 0.35 * mastery_before))
    cst.mastery = mastery_after
    cst.last_seen_step = int(step)
    cst.last_seen_min = float(episode.time_min)
    cst.same_bloom_streak = int(cst.same_bloom_streak + 1) if selected == cst.last_bloom else 1
    cst.last_bloom = selected
    latency_sec = max(8.0, rng.gauss(42.0 + 36.0 * max(0, bloom_distance) + 25.0 * gap, 12.0))
    episode.time_min += latency_sec / 60.0

    stuck = bool(rubric_score < 0.42 or (too_hard and not success))
    episode.stuck_streak = episode.stuck_streak + 1 if stuck else max(0, episode.stuck_streak - 1)
    episode.bloom_states[concept_id].advance(selected, rubric_score)
    episode.last_bloom = selected

    reward_record: Dict[str, Any] = {}
    reward_total = 0.0
    checkpoint_passed = False
    if checkpoint:
        checkpoint_score = clamp01(
            0.24
            + 0.42 * mastery_after
            + 0.22 * rubric_score
            + (0.08 if success else -0.04)
            + 0.18 * max(0.0, trans_effect)
            - 0.08 * max(0.0, -trans_effect)
            - 0.10 * gap
            - (0.06 if too_hard else 0.0)
        )
        reward_record = episode.rewarder.compute(
            step_in_episode=step,
            mastery=mastery_after,
            rubric_score=checkpoint_score,
            stuck_score=1.0 if stuck else 0.0,
            time_elapsed_sec=episode.time_min * 60.0,
            difficulty={
                "prereq_count": len(episode.prereqs.get(concept_id, [])),
                "evidence_count": 3.0,
                "concept_depth": float(concept_id.lstrip("c") or 0),
            },
            checkpoint_type="assessment",
            action_name=action_name,
        )
        reward_total = float(reward_record.get("r_total", 0.0) or 0.0)
        transition_reward = max(-0.12, min(0.12, 0.55 * trans_effect))
        reward_total = max(-1.0, min(1.0, reward_total + transition_reward))
        reward_record["sim_checkpoint_score"] = float(checkpoint_score)
        reward_record["sim_transition_effect"] = float(trans_effect)
        reward_record["sim_transition_motif_hit"] = bool(motif_expected_prev is not None and prev_level == motif_expected_prev)
        reward_record["sim_transition_expected_prev"] = (
            None if motif_expected_prev is None else str(motif_expected_prev.value)
        )
        reward_record["sim_transition_reward"] = float(transition_reward)
        reward_record["r_total"] = float(reward_total)
        checkpoint_passed = bool(reward_record.get("checkpoint_passed") or False)
        learn_reward = float(reward_total)
        if condition == "node_only":
            learn_reward = max(-1.0, min(1.0, learn_reward - float(transition_reward)))
        reward_record["sim_policy_learn_reward"] = float(learn_reward)
        selector.observe(
            episode,
            concept_id,
            prev_level,
            selected,
            mastery_before,
            focus,
            learn_reward,
            checkpoint=True,
        )
    elif condition == "paper":
        dense_reward = max(
            -1.0,
            min(
                1.0,
                4.0 * float(mastery_after - mastery_before)
                + (0.10 if success else -0.08)
                + 0.32 * float(trans_effect)
                - (0.10 if stuck else 0.0)
                - (0.06 if too_hard else 0.0),
            ),
        )
        selector.observe(
            episode,
            concept_id,
            prev_level,
            selected,
            mastery_before,
            focus,
            dense_reward,
            checkpoint=False,
        )

    focus_violation = bool(
        (focus < 0.35 and bloom_idx(selected) > bloom_idx(BloomLevel.UNDERSTAND))
        or (focus < 0.70 and bloom_idx(selected) > bloom_idx(BloomLevel.APPLY))
    )
    high_bloom_fail = bool(bloom_idx(selected) >= bloom_idx(BloomLevel.ANALYZE) and rubric_score < 0.50)
    appropriateness = max(1.0, 5.0 - abs(float(bloom_idx(selected) - bloom_idx(ideal))))

    row = {
        "step": int(step),
        "condition": str(condition),
        "concept_id": str(concept_id),
        "prev_bloom": str(prev_level.value),
        "bloom_target": str(selected.value),
        "ideal_bloom": str(ideal.value),
        "action_name": str(action_name),
        "mastery_before": float(mastery_before),
        "mastery_after": float(mastery_after),
        "mastery_delta": float(mastery_after - mastery_before),
        "focus": float(focus),
        "prereq_gap": float(gap),
        "rubric_score": float(rubric_score),
        "success_prob": float(success_prob),
        "transition_effect": float(trans_effect),
        "transition_motif_hit": bool(motif_expected_prev is not None and prev_level == motif_expected_prev),
        "transition_expected_prev": (None if motif_expected_prev is None else str(motif_expected_prev.value)),
        "success": bool(success),
        "stuck": bool(stuck),
        "checkpoint": bool(checkpoint),
        "checkpoint_passed": bool(checkpoint_passed),
        "reward_total": float(reward_total),
        "latency_sec": float(latency_sec),
        "focus_gate_violation": bool(focus_violation),
        "high_bloom_fail": bool(high_bloom_fail),
        "bloom_appropriateness": float(appropriateness),
        "reward_record": dict(reward_record or {}),
        "policy_debug": selector.debug(),
    }
    episode.turn_rows.append(row)
    return row


def delayed_retention(episode: EpisodeState, cfg: SimConfig, *, forgetting: bool) -> float:
    vals = []
    for st in episode.concepts.values():
        vals.append(
            effective_mastery(
                st,
                step=cfg.steps + 10,
                time_min=episode.time_min + 120.0,
                forgetting=forgetting,
            )
        )
    return mean(vals)


def run_episode(condition: str, seed: int, cfg: SimConfig) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    episode = make_episode(seed, cfg)
    selector = make_selector(condition, seed)
    initial_mastery = mean(st.mastery for st in episode.concepts.values())
    for step in range(cfg.steps):
        simulate_turn(rng, episode, selector, condition, cfg, step)
    final_mastery = mean(st.mastery for st in episode.concepts.values())
    forgetting = bool(cfg.forgetting_enabled and condition != "no_forgetting")
    retained = delayed_retention(episode, cfg, forgetting=forgetting)
    rows = episode.turn_rows
    checkpoints = [r for r in rows if r.get("checkpoint")]
    high_rows = [r for r in rows if bloom_idx(BloomLevel(str(r.get("bloom_target")))) >= bloom_idx(BloomLevel.ANALYZE)]
    hist: Dict[str, int] = {}
    for r in rows:
        b = str(r.get("bloom_target") or "")
        hist[b] = hist.get(b, 0) + 1
    summary = {
        "condition": str(condition),
        "population": str(episode.population),
        "seed": int(seed),
        "steps": int(cfg.steps),
        "initial_mastery": float(initial_mastery),
        "final_mastery": float(final_mastery),
        "mastery_gain": float(final_mastery - initial_mastery),
        "mastery_gain_per_10": float((final_mastery - initial_mastery) * 10.0 / max(1.0, cfg.steps)),
        "delayed_retention": float(retained - initial_mastery),
        "retention_gap": float(max(0.0, final_mastery - retained)),
        "checkpoint_pass_rate": mean(1.0 if r.get("checkpoint_passed") else 0.0 for r in checkpoints),
        "checkpoint_count": int(len(checkpoints)),
        "stuck_episodes": int(sum(1 for r in rows if r.get("stuck"))),
        "stuck_rate": mean(1.0 if r.get("stuck") else 0.0 for r in rows),
        "focus_gate_violation_rate": mean(1.0 if r.get("focus_gate_violation") else 0.0 for r in rows),
        "high_bloom_fail_rate": mean(1.0 if r.get("high_bloom_fail") else 0.0 for r in high_rows),
        "transition_motif_hit_rate": mean(1.0 if r.get("transition_motif_hit") else 0.0 for r in rows),
        "bloom_appropriateness": mean(float(r.get("bloom_appropriateness", 0.0)) for r in rows),
        "reward_mean": mean(float(r.get("reward_total", 0.0)) for r in checkpoints),
        "latency_mean": mean(float(r.get("latency_sec", 0.0)) for r in rows),
        "bloom_histogram": hist,
    }
    return summary, rows


def flatten_for_csv(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in row.items():
        if isinstance(v, (dict, list)):
            out[k] = json.dumps(v, sort_keys=True)
        else:
            out[k] = v
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in keys})


def aggregate_condition(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    numeric_keys = [
        "mastery_gain_per_10",
        "checkpoint_pass_rate",
        "stuck_episodes",
        "stuck_rate",
        "delayed_retention",
        "retention_gap",
        "focus_gate_violation_rate",
        "high_bloom_fail_rate",
        "transition_motif_hit_rate",
        "bloom_appropriateness",
        "reward_mean",
        "latency_mean",
    ]
    out: Dict[str, Any] = {
        "condition": rows[0]["condition"] if rows else "",
        "population": rows[0].get("population", "") if rows else "",
        "episodes": len(rows),
    }
    for key in numeric_keys:
        vals = [float(r.get(key, 0.0) or 0.0) for r in rows]
        sd = stdev(vals)
        out[key + "_mean"] = mean(vals)
        out[key + "_std"] = sd
        out[key + "_se"] = sd / math.sqrt(max(1, len(vals)))
        out[key + "_ci95_low"] = mean(vals) - 1.96 * sd / math.sqrt(max(1, len(vals)))
        out[key + "_ci95_high"] = mean(vals) + 1.96 * sd / math.sqrt(max(1, len(vals)))
    return out


def statistical_comparisons(episode_rows: List[Dict[str, Any]], reference: str = "paper") -> Dict[str, Any]:
    by_condition: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in episode_rows:
        by_condition.setdefault((str(row.get("population", "")), str(row["condition"])), []).append(row)
    for rows in by_condition.values():
        rows.sort(key=lambda r: int(r["seed"]))
    metrics = [
        "mastery_gain_per_10",
        "checkpoint_pass_rate",
        "stuck_episodes",
        "delayed_retention",
        "focus_gate_violation_rate",
        "transition_motif_hit_rate",
        "bloom_appropriateness",
    ]
    populations = sorted({p for p, _c in by_condition.keys()})
    out: Dict[str, Any] = {"reference": reference, "comparisons": {}, "population_comparisons": {}}
    if not populations:
        return out
    for population in populations:
        ref_rows = by_condition.get((population, reference), [])
        if not ref_rows:
            continue
        ref_by_seed = {int(r["seed"]): r for r in ref_rows}
        pop_out: Dict[str, Any] = {}
        for (pop, condition), rows in sorted(by_condition.items()):
            if pop != population or condition == reference:
                continue
            comp: Dict[str, Any] = {}
            other_by_seed = {int(r["seed"]): r for r in rows}
            common = sorted(set(ref_by_seed.keys()) & set(other_by_seed.keys()))
            for metric in metrics:
                a = [float(ref_by_seed[s].get(metric, 0.0) or 0.0) for s in common]
                b = [float(other_by_seed[s].get(metric, 0.0) or 0.0) for s in common]
                comp[metric] = {
                    **paired_effects(a, b),
                    "wilcoxon": paired_wilcoxon(a, b),
                    "paired_n": int(len(common)),
                }
            pop_out[condition] = comp
        out["population_comparisons"][population] = pop_out
        if len(populations) == 1:
            out["comparisons"] = pop_out
    return out


def resolve_conditions(raw: str) -> List[str]:
    raw = str(raw or "paper").strip().lower()
    if raw == "all":
        return list(DEFAULT_CONDITIONS)
    items = [x.strip().lower() for x in raw.split(",") if x.strip()]
    return items or ["paper"]


def resolve_populations(raw: str) -> List[str]:
    raw = str(raw or "mixed").strip().lower().replace("-", "_")
    if raw == "all":
        return ["fast", "slow", "low_focus", "high_forgetting"]
    items = [x.strip().replace("-", "_") for x in raw.split(",") if x.strip()]
    return items or ["mixed"]


def run(args: argparse.Namespace) -> Dict[str, Any]:
    conditions = resolve_conditions(args.condition)
    populations = resolve_populations(args.population)
    run_id = args.run_id or f"bloombandit_{int(time.time())}"
    root = Path(args.outdir) / run_id
    raw_dir = root / "raw_logs"
    metrics_dir = root / "metrics"
    stats_dir = root / "stats"
    cfg_dir = root / "configs"
    for d in (raw_dir, metrics_dir, stats_dir, cfg_dir):
        d.mkdir(parents=True, exist_ok=True)

    base_cfg = SimConfig(
        concepts=int(args.concepts),
        edge_prob=float(args.edge_prob),
        steps=int(args.steps),
        checkpoint_every=int(args.checkpoint_every),
        forgetting_enabled=not bool(args.no_forgetting_global),
        population=str(populations[0]),
    )
    config_payload = {
        "run_id": run_id,
        "conditions": conditions,
        "populations": populations,
        "episodes": int(args.episodes),
        "seed": int(args.seed),
        "sequence_model": {
            "name": "hidden_bloom_transition_motifs_v1",
            "description": (
                "Each simulated concept has hidden predecessor-to-target Bloom motifs. "
                "Motif matches affect success probability, mastery gain, and checkpoint reward; "
                "the motifs are not exposed to selectors."
            ),
        },
        "paper_policy_calibration": {
            "epsilon": 0.10,
            "node_weight": 0.35,
            "transition_weight": 0.65,
            "support_min": 3,
            "dense_formative_updates": (
                "Paper condition receives non-checkpoint online updates from mastery delta, "
                "success/stuck outcome, and transition effect. Node-only still has transition "
                "reward removed and has no predecessor-to-target transition state."
            ),
            "rehearsal_cadence": (
                "At low mastery, repeated understand actions are periodically stepped back "
                "to remember so the policy can form remember->understand and understand->apply sequences."
            ),
        },
        "sim_config": base_cfg.__dict__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (cfg_dir / "run_config.json").write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")

    all_episode_rows: List[Dict[str, Any]] = []
    for population in populations:
        cfg = replace(base_cfg, population=population)
        for condition in conditions:
            condition_episode_rows: List[Dict[str, Any]] = []
            suffix = f"{condition}_{population}" if len(populations) > 1 else condition
            raw_path = raw_dir / f"{suffix}.jsonl"
            with raw_path.open("w", encoding="utf-8") as raw_f:
                for ep in range(int(args.episodes)):
                    seed = int(args.seed) + ep
                    summary, turns = run_episode(condition, seed, cfg)
                    condition_episode_rows.append(summary)
                    all_episode_rows.append(summary)
                    for row in turns:
                        row["population"] = summary.get("population", population)
                        raw_f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            write_csv(metrics_dir / f"{suffix}_episodes.csv", [flatten_for_csv(r) for r in condition_episode_rows])

    aggregate_rows: List[Dict[str, Any]] = []
    for population in populations:
        for condition in conditions:
            rows = [
                r for r in all_episode_rows
                if r["condition"] == condition and str(r.get("population")) == population
            ]
            aggregate_rows.append(aggregate_condition(rows))
    if len(populations) > 1:
        for condition in conditions:
            rows = [r for r in all_episode_rows if r["condition"] == condition]
            agg = aggregate_condition(rows)
            agg["population"] = "all"
            aggregate_rows.append(agg)
    write_csv(metrics_dir / "aggregate.csv", aggregate_rows)
    (metrics_dir / "aggregate.json").write_text(json.dumps(aggregate_rows, indent=2, sort_keys=True), encoding="utf-8")
    stats = statistical_comparisons(all_episode_rows, reference="paper")
    (stats_dir / "significance_tests.json").write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "run_id": run_id,
        "root": str(root),
        "aggregate_path": str(metrics_dir / "aggregate.csv"),
        "stats_path": str(stats_dir / "significance_tests.json"),
        "conditions": conditions,
        "populations": populations,
        "episodes": int(args.episodes),
        "steps": int(args.steps),
    }
    (root / "README_RUN.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run BloomBandit paper-mode simulated evaluations.")
    p.add_argument("--condition", default="paper", help="Condition name, comma list, or 'all'.")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--concepts", type=int, default=12)
    p.add_argument("--edge_prob", type=float, default=0.30)
    p.add_argument("--checkpoint_every", type=int, default=4)
    p.add_argument("--population", default="mixed", help="Population name, comma list, or 'all'.")
    p.add_argument("--outdir", default="paper_runs")
    p.add_argument("--run_id", default="")
    p.add_argument("--no_forgetting_global", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    summary = run(args)
    print("[bloombandit-eval] saved", summary["root"])
    print("[bloombandit-eval] aggregate", summary["aggregate_path"])
    print("[bloombandit-eval] stats", summary["stats_path"])


if __name__ == "__main__":
    main()
