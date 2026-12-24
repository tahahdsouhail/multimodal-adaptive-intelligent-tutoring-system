"""
hippocampus_6_1.py

Online hippocampus-like episodic memory for Zeus 6.1:
- Stores episodes (student_text, tutor_text, concept_id, timestamps, optional rubric)
- Retrieval by embedding similarity (uses kernel.encoder if available; falls back to keyword overlap)
- "Verification": tracks claimed facts with confidence and flags conflicts.

This is NOT your KG (semantic memory). This is "what happened with this student".
"""

from __future__ import annotations

import os
import time
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def _clean(s: str, limit: int = 220) -> str:
    s = " ".join((s or "").strip().split())
    return s[:limit]


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(len(a)):
        dot += a[i] * b[i]
        na += a[i] * a[i]
        nb += b[i] * b[i]
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return dot / math.sqrt(na * nb)


@dataclass
class Episode:
    ts: float
    concept_id: str
    student_text: str
    tutor_text: str
    rubric_score: Optional[float] = None
    bloom_target: Optional[str] = None
    action_name: Optional[str] = None
    # embedding is stored as python list for portability
    emb: Optional[List[float]] = None


@dataclass
class VerifiedFact:
    key: str
    value: str
    confidence: float = 0.4
    last_seen_ts: float = field(default_factory=lambda: time.time())
    conflicts: int = 0


class Hippocampus61:
    def __init__(self, max_episodes: int = 3000):
        self.max_episodes = int(max_episodes)
        self.episodes: List[Episode] = []
        self.facts: Dict[str, VerifiedFact] = {}
        self.profile_id: str = "default"
        self.creaplet = None
        self._creaplet_path: Optional[str] = None
        if os.environ.get("THRONGLET_CREAPLET", "0") == "1":
            try:
                from creaplet_memory_adapter_6_1 import CreapletMemoryAdapter61

                base_dir = os.environ.get("THRONGLET_MEM_DIR", "profiles")
                self.creaplet = CreapletMemoryAdapter61(base_dir=base_dir)
            except Exception:
                self.creaplet = None

    def set_profile_id(self, profile_id: str) -> None:
        self.profile_id = str(profile_id or "default")
        if self.creaplet is None:
            return
        base_dir = os.environ.get("THRONGLET_MEM_DIR", "profiles")
        path = os.path.join(base_dir, self.profile_id, "creaplet_mem.pt")
        self._creaplet_path = path
        try:
            self.creaplet.load(path)
        except Exception:
            pass

    # -------- Embedding helpers (best effort) --------
    def _embed(self, kernel: Any, text: str) -> Optional[List[float]]:
        """
        Uses kernel.encoder(text) if it returns a tensor-like with .detach().view(-1).
        Falls back to None if not available.
        """
        try:
            z = kernel.encoder(text)
            # torch tensor -> list
            if hasattr(z, "detach"):
                z = z.detach()
            if hasattr(z, "view"):
                z = z.view(-1)
            if hasattr(z, "tolist"):
                arr = z.tolist()
                # ensure floats
                return [float(x) for x in arr]
        except Exception:
            return None
        return None

    def write_episode(
        self,
        kernel: Any,
        concept_id: str,
        student_text: str,
        tutor_text: str,
        rubric_score: Optional[float] = None,
        bloom_target: Optional[str] = None,
        action_name: Optional[str] = None,
    ):
        emb = self._embed(kernel, student_text)
        ep = Episode(
            ts=time.time(),
            concept_id=concept_id or "unknown",
            student_text=(student_text or "").strip(),
            tutor_text=(tutor_text or "").strip(),
            rubric_score=rubric_score,
            bloom_target=bloom_target,
            action_name=action_name,
            emb=emb,
        )
        self.episodes.append(ep)
        if len(self.episodes) > self.max_episodes:
            self.episodes = self.episodes[-self.max_episodes :]

        # update verified facts (light heuristics)
        self._update_facts_from_text(student_text, rubric_score=rubric_score)
        if self.creaplet is not None:
            try:
                text = (student_text or "").strip()
                if tutor_text:
                    text = (text + "\n" + (tutor_text or "").strip()).strip()
                self.creaplet.add(text, {"concept_id": concept_id})
            except Exception:
                pass

    # -------- Retrieval --------
    def retrieve(
        self,
        kernel: Any,
        query: str,
        top_k: int = 3,
        concept_id: Optional[str] = None,
    ) -> List[Tuple[Episode, float]]:
        q = (query or "").strip()
        if not q:
            return []
        if not self.episodes and self.creaplet is None:
            return []

        qemb = self._embed(kernel, q)
        scored: List[Tuple[Episode, float]] = []

        # Embedding retrieval when possible, else keyword overlap
        if qemb is not None:
            for ep in self.episodes:
                if concept_id and ep.concept_id != concept_id:
                    continue
                if ep.emb is None:
                    continue
                sim = _cosine(qemb, ep.emb)
                if sim > 0.0:
                    scored.append((ep, sim))
        else:
            qwords = set(re.findall(r"[A-Za-z]{4,}", q.lower()))
            for ep in self.episodes:
                if concept_id and ep.concept_id != concept_id:
                    continue
                ewords = set(re.findall(r"[A-Za-z]{4,}", (ep.student_text or "").lower()))
                inter = len(qwords & ewords)
                if inter:
                    scored.append((ep, float(inter)))

        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[: max(0, int(top_k))]
        if self.creaplet is None:
            return scored
        try:
            fuse = os.environ.get("THRONGLET_MEM_FUSE", "1") == "1"
            crep = self.creaplet.query(q, k=top_k)
            mem_hits: List[Tuple[Episode, float]] = []
            for r in crep:
                ep = Episode(
                    ts=time.time(),
                    concept_id=concept_id or "memory",
                    student_text=str(r.get("text") or ""),
                    tutor_text="",
                    rubric_score=None,
                )
                mem_hits.append((ep, float(r.get("score", 0.0) or 0.0)))
            if fuse:
                scored.extend(mem_hits)
                scored.sort(key=lambda x: x[1], reverse=True)
                return scored[: max(0, int(top_k))]
            return mem_hits[: max(0, int(top_k))]
        except Exception:
            return scored

    def mem_stats(self) -> Dict[str, Any]:
        if self.creaplet is None:
            return {"backend": "hippocampus", "count": len(self.episodes)}
        try:
            st = self.creaplet.stats()
        except Exception:
            st = {}
        out = {"backend": "creaplet", "count": st.get("count", 0), "path": st.get("path", "")}
        return out

    def mem_rebuild(self) -> None:
        if self.creaplet is None:
            return
        try:
            for ep in self.episodes:
                text = (ep.student_text or "").strip()
                if ep.tutor_text:
                    text = (text + "\n" + ep.tutor_text.strip()).strip()
                self.creaplet.add(text, {"concept_id": ep.concept_id})
        except Exception:
            pass

    # -------- Verification (very light) --------
    def _update_facts_from_text(self, text: str, rubric_score: Optional[float] = None):
        """
        Extremely simple "fact" extraction:
        - looks for patterns like "X is Y" or "X means Y"
        - stores as fact key = normalized X, value = Y
        - uses rubric_score as confidence booster if available
        """
        t = (text or "").strip()
        if not t:
            return

        boost = 0.0
        if rubric_score is not None:
            boost = (float(rubric_score) - 0.5) * 0.2  # small

        patterns = [
            r"^\s*([A-Za-z][A-Za-z0-9 _-]{2,40})\s+is\s+(.{3,120})\s*$",
            r"^\s*([A-Za-z][A-Za-z0-9 _-]{2,40})\s+means\s+(.{3,120})\s*$",
        ]
        for pat in patterns:
            m = re.match(pat, t, flags=re.IGNORECASE)
            if not m:
                continue
            key = _clean(m.group(1).lower(), 60)
            val = _clean(m.group(2), 120)

            if key in self.facts:
                f = self.facts[key]
                # crude conflict check: very different value strings
                if f.value.lower() != val.lower() and len(set(f.value.lower().split()) & set(val.lower().split())) <= 1:
                    f.conflicts += 1
                    f.confidence = max(0.1, f.confidence - 0.08)
                else:
                    f.confidence = min(0.95, f.confidence + 0.05 + boost)
                    f.value = val  # refresh phrasing
                f.last_seen_ts = time.time()
            else:
                self.facts[key] = VerifiedFact(
                    key=key,
                    value=val,
                    confidence=max(0.2, 0.45 + boost),
                )

    def render_verified_facts(self, max_items: int = 4, max_chars: int = 500) -> str:
        """
        Prompt-ready memory statement (only top-confidence facts, ignoring conflict-heavy ones).
        """
        arr = list(self.facts.values())
        arr.sort(key=lambda f: (f.confidence - 0.15 * f.conflicts, f.last_seen_ts), reverse=True)
        picked = []
        for f in arr:
            if f.conflicts >= 2 and f.confidence < 0.5:
                continue
            picked.append(f)
            if len(picked) >= max_items:
                break
        if not picked:
            return ""
        lines = [f"- {f.key}: {f.value} (c={f.confidence:.2f})" for f in picked]
        out = "Episodic facts (student-stated, verified-ish):\n" + "\n".join(lines)
        return out[:max_chars]
