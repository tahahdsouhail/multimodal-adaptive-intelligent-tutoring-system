"""
parietal_6_1.py

Parietal-like working memory for Zeus 6.1:
- Maintains a structured scratchpad across turns:
    - current goal
    - misconceptions/hypotheses about student's confusion
    - key entities/terms in play
    - "open loop" questions to resolve
- Produces a compact, prompt-ready summary.

This is the "explicit workspace" that persists beyond the LLM's transient generation.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


def _clean(s: str, limit: int = 200) -> str:
    s = " ".join((s or "").strip().split())
    return s[:limit]


@dataclass
class WorkingHypothesis:
    text: str
    confidence: float = 0.35
    last_updated_ts: float = field(default_factory=lambda: time.time())


@dataclass
class ParietalScratchpad:
    concept_id: str = "unknown"
    goal: str = ""
    key_terms: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)
    hypotheses: Dict[str, WorkingHypothesis] = field(default_factory=dict)
    last_plan: str = ""
    last_intent: str = ""

    def decay(self, decay_rate: float = 0.96):
        # Light decay of hypothesis confidence to avoid stale beliefs
        for k, h in list(self.hypotheses.items()):
            h.confidence *= decay_rate
            if h.confidence < 0.12:
                del self.hypotheses[k]


class Parietal61:
    def __init__(self):
        self.pad = ParietalScratchpad()

    def set_concept(self, concept_id: str):
        if concept_id and concept_id != self.pad.concept_id:
            # new concept => reset most scratchpad, keep general style minimal
            self.pad = ParietalScratchpad(concept_id=concept_id)

    def _extract_terms(self, text: str, k: int = 6) -> List[str]:
        # heuristic: long-ish words and TitleCase tokens
        words = re.findall(r"[A-Za-z]{5,}", text or "")
        uniq = []
        for w in words:
            lw = w.lower()
            if lw in {"because", "therefore", "however", "suppose", "which", "their", "about"}:
                continue
            if lw not in uniq:
                uniq.append(lw)
            if len(uniq) >= k:
                break
        return uniq

    def update_from_turn(
        self,
        student_text: str,
        intent_name: str,
        action_name: str,
        bloom_target: str,
        rubric_score: Optional[float] = None,
        missing_prereq: Optional[str] = None,
        kg_definition: str = "",
        kg_claims: Optional[List[str]] = None,
    ):
        self.pad.decay()

        stxt = (student_text or "").strip()
        self.pad.last_intent = str(intent_name or "")
        self.pad.last_plan = f"{action_name} @ {bloom_target}"

        # update key terms
        terms = self._extract_terms(stxt)
        for t in terms:
            if t not in self.pad.key_terms:
                self.pad.key_terms.append(t)
        self.pad.key_terms = self.pad.key_terms[-12:]

        # update goal heuristically
        if "explain" in stxt.lower():
            self.pad.goal = "Explain the concept clearly."
        elif "example" in stxt.lower():
            self.pad.goal = "Provide a concrete example."
        elif "why" in stxt.lower():
            self.pad.goal = "Clarify the underlying reason."
        elif not self.pad.goal:
            self.pad.goal = "Improve understanding step-by-step."

        # misconceptions / hypotheses
        if missing_prereq:
            key = f"missing_prereq:{missing_prereq}"
            self.pad.hypotheses[key] = WorkingHypothesis(
                text=f"Student likely missing prerequisite: {missing_prereq}.",
                confidence=0.75,
            )
            q = f"Do you want a quick refresher on {missing_prereq}?"
            if q not in self.pad.open_questions:
                self.pad.open_questions.append(q)

        # if rubric score low, assume confusion about definition/claims
        if rubric_score is not None and float(rubric_score) < 0.45:
            key = "confusion:definition_or_claims"
            hyp = self.pad.hypotheses.get(key)
            if hyp is None:
                self.pad.hypotheses[key] = WorkingHypothesis(
                    text="Student may be confusing the definition or key claims; simplify and check understanding.",
                    confidence=0.55,
                )
            else:
                hyp.confidence = min(0.9, hyp.confidence + 0.08)
                hyp.last_updated_ts = time.time()

        # If student text contradicts claims (very rough)
        if kg_claims:
            low = stxt.lower()
            for c in kg_claims[:3]:
                c0 = (c or "").lower().split()
                if c0 and c0[0] not in low and ("not" in low or "never" in low):
                    key = "possible_contradiction"
                    self.pad.hypotheses[key] = WorkingHypothesis(
                        text="Student may be stating a negation/contradiction; verify with one question then correct gently.",
                        confidence=0.45,
                    )
                    break

        # keep open questions short
        self.pad.open_questions = [_clean(q, 120) for q in self.pad.open_questions][-6:]

    def render(self, max_chars: int = 600) -> str:
        """
        Prompt-ready summary.
        """
        parts = []
        if self.pad.goal:
            parts.append(f"Goal: {_clean(self.pad.goal, 120)}")
        if self.pad.last_plan:
            parts.append(f"Last plan: {_clean(self.pad.last_plan, 120)}")
        if self.pad.key_terms:
            parts.append("Key terms: " + ", ".join(self.pad.key_terms[-8:]))
        # hypotheses: show top 2 by confidence
        hyps = sorted(self.pad.hypotheses.values(), key=lambda h: h.confidence, reverse=True)[:2]
        if hyps:
            parts.append("Hypotheses: " + " | ".join(f"{_clean(h.text, 160)} (c={h.confidence:.2f})" for h in hyps))
        if self.pad.open_questions:
            parts.append("Open questions: " + " | ".join(self.pad.open_questions[-2:]))

        out = "\n".join(parts).strip()
        return out[:max_chars]
