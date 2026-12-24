"""
cerebellum_6_1.py

Cerebellum-like "skill learner" for Zeus 6.1:
- Learns small, fast, procedural adjustments (micro-style + micro-action biases)
- Updates online from reward signals (rubric score, human feedback, proxy satisfaction)
- Outputs "modifiers" that can be applied to:
    - action selection (bias certain WORLD_ACTIONS)
    - communication style (concise vs detailed, question vs statement, etc.)

Design goals:
- Offline-safe (no external calls)
- Works even if torch/numpy is missing (falls back to pure Python)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, Optional


def _clamp01(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, x))


@dataclass
class CerebellumState:
    # Online estimates per "knob"
    # We keep a mean + variance (very small Thompson-sampling style bandit)
    mu: Dict[str, float] = field(default_factory=dict)
    var: Dict[str, float] = field(default_factory=dict)
    n: Dict[str, int] = field(default_factory=dict)

    # Action bias table: action_name -> bias logit
    action_bias: Dict[str, float] = field(default_factory=dict)


class Cerebellum61:
    """
    Cerebellum-like micro-learning module.

    Think of this as: "learn which tutor micro-behaviors tend to work with this student"
    given recent state. It does NOT replace your planner; it only provides small deltas.
    """

    DEFAULT_KNOBS = {
        # Communication knobs (applied downstream in prompt/context)
        "brevity_boost": 0.0,     # + -> shorter responses
        "question_boost": 0.0,    # + -> ask a question / Socratic lean
        "example_boost": 0.0,     # + -> include example
        "analogy_boost": 0.0,     # + -> include analogy
        "structure_boost": 0.0,   # + -> numbered steps / structure
        "encouragement_boost": 0.0,  # + -> more supportive tone
    }

    def __init__(
        self,
        lr: float = 0.15,
        prior_var: float = 0.5,
        seed: int = 0,
    ):
        self.lr = float(lr)
        self.prior_var = float(prior_var)
        self.rng = random.Random(seed)
        self.state = CerebellumState()

        # init priors
        for k, v in self.DEFAULT_KNOBS.items():
            self.state.mu.setdefault(k, float(v))
            self.state.var.setdefault(k, float(prior_var))
            self.state.n.setdefault(k, 0)

    def sample_knobs(self) -> Dict[str, float]:
        """
        Thompson-sampling-ish: sample from Normal(mu, var).
        Returned values are small-ish deltas in [-1, 1] (soft-clamped).
        """
        out: Dict[str, float] = {}
        for k in self.state.mu.keys():
            mu = float(self.state.mu.get(k, 0.0))
            var = float(self.state.var.get(k, self.prior_var))
            # simple gaussian sampling
            z = self.rng.gauss(mu, math.sqrt(max(1e-6, var)))
            # clamp to sane range
            out[k] = max(-1.0, min(1.0, z))
        return out

    def get_action_bias(self, action_name: str) -> float:
        """
        Returns a small logit-like bias for planner action scoring.
        If you don't use it, no harm.
        """
        return float(self.state.action_bias.get(action_name, 0.0))

    def update_from_reward(
        self,
        reward: float,
        knobs_used: Optional[Dict[str, float]] = None,
        executed_action_name: Optional[str] = None,
    ):
        """
        Online update:
        - reward in [0,1] (rubric score or human feedback)
        - knobs_used: knobs chosen earlier (so we know what we did)
        - executed_action_name: action we took (optional)
        """
        r = _clamp01(reward)
        if knobs_used:
            for k, v in knobs_used.items():
                if k not in self.state.mu:
                    self.state.mu[k] = 0.0
                    self.state.var[k] = self.prior_var
                    self.state.n[k] = 0

                # simple delta rule: if knob value positive helped, increase mu toward it
                mu = float(self.state.mu[k])
                n = int(self.state.n.get(k, 0)) + 1
                self.state.n[k] = n

                # center reward at 0.5 so updates are signed
                signed = (r - 0.5) * 2.0  # [-1,1]
                target = float(v) * signed

                self.state.mu[k] = mu + self.lr * (target - mu)

                # shrink uncertainty with experience
                self.state.var[k] = max(0.05, float(self.state.var[k]) * 0.98)

        # optional: action bias updates (very small)
        if executed_action_name:
            prev = float(self.state.action_bias.get(executed_action_name, 0.0))
            signed = (r - 0.5) * 2.0
            self.state.action_bias[executed_action_name] = max(-0.75, min(0.75, prev + 0.05 * signed))

    def to_prompt_hints(self, knobs: Dict[str, float]) -> str:
        """
        Converts knob settings into a compact natural-language hint you can inject into prompt context.
        """
        def on(k: str, thresh: float = 0.25) -> bool:
            return float(knobs.get(k, 0.0)) >= thresh

        hints = []
        if on("brevity_boost"):
            hints.append("Be extra concise.")
        if on("question_boost"):
            hints.append("Prefer asking one good question over long explanation.")
        if on("example_boost"):
            hints.append("Include a simple example.")
        if on("analogy_boost"):
            hints.append("Use a quick analogy if helpful.")
        if on("structure_boost"):
            hints.append("Use short structured steps.")
        if on("encouragement_boost"):
            hints.append("Add a brief encouraging tone.")
        return " ".join(hints).strip()
