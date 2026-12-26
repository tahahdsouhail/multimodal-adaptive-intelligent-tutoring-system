"""Small, explicit Bayesian Knowledge Tracing implementation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp
from typing import Dict


@dataclass
class TraceState:
    p_mastery: float = 0.25
    p_guess: float = 0.20
    p_slip: float = 0.10
    p_transit: float = 0.12
    uncertainty: float = 0.75
    exposures: int = 0
    assessments: int = 0

    def bounded(self) -> "TraceState":
        self.p_mastery = max(0.0, min(1.0, self.p_mastery))
        self.p_guess = max(0.001, min(0.999, self.p_guess))
        self.p_slip = max(0.001, min(0.999, self.p_slip))
        self.p_transit = max(0.0, min(1.0, self.p_transit))
        self.uncertainty = max(0.0, min(1.0, self.uncertainty))
        return self


class BayesianKnowledgeTracer:
    """BKT whose only evidence update is an explicit assessment result."""

    def __init__(self, states: Dict[str, TraceState] | None = None):
        self.states: Dict[str, TraceState] = states or {}

    def state_for(self, concept_id: str) -> TraceState:
        if concept_id not in self.states:
            self.states[concept_id] = TraceState()
        return self.states[concept_id]

    def observe(self, concept_id: str, score: float, *, confidence: float = 1.0) -> TraceState:
        state = self.state_for(concept_id)
        score = max(0.0, min(1.0, float(score)))
        confidence = max(0.0, min(1.0, float(confidence)))
        prior = state.p_mastery
        correct = prior * (1.0 - state.p_slip)
        incorrect = (1.0 - prior) * state.p_guess
        if score >= 0.5:
            denominator = max(1e-9, correct + incorrect)
            posterior = correct / denominator
        else:
            incorrect_obs = prior * state.p_slip
            not_mastered_obs = (1.0 - prior) * (1.0 - state.p_guess)
            denominator = max(1e-9, incorrect_obs + not_mastered_obs)
            posterior = incorrect_obs / denominator
        observed = posterior + (1.0 - posterior) * state.p_transit
        state.p_mastery = prior + confidence * (observed - prior)
        state.uncertainty = max(0.02, min(1.0, state.uncertainty * 0.88 + (1.0 - confidence) * 0.12))
        state.assessments += 1
        state.exposures += 1
        return state.bounded()

    def expose(self, concept_id: str) -> TraceState:
        state = self.state_for(concept_id)
        state.exposures += 1
        state.uncertainty = max(0.05, state.uncertainty * 0.995)
        return state.bounded()

    def decay(self, concept_id: str, elapsed_days: float, forget_rate: float = 0.08) -> TraceState:
        state = self.state_for(concept_id)
        retention = exp(-max(0.0, float(elapsed_days)) * max(0.0, float(forget_rate)))
        state.p_mastery *= retention
        state.uncertainty = min(1.0, state.uncertainty + (1.0 - retention) * 0.25)
        return state.bounded()

    def snapshot(self) -> Dict[str, Dict[str, float | int]]:
        return {concept_id: asdict(state) for concept_id, state in self.states.items()}

    @classmethod
    def from_snapshot(cls, raw: Dict[str, Dict[str, float | int]]) -> "BayesianKnowledgeTracer":
        states = {cid: TraceState(**dict(values)) for cid, values in (raw or {}).items()}
        return cls(states)
