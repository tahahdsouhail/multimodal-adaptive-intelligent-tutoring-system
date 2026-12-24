from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


def _safe_id(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return "default"
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:64]


def _clean(s: str, n: int = 180) -> str:
    return " ".join((s or "").strip().split())[:n]


def _tokenize(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]{2,}", (s or "").lower())


def _overlap(a: str, b: str) -> float:
    ta = set(_tokenize(a))
    tb = set(_tokenize(b))
    if not ta or not tb:
        return 0.0
    return float(len(ta & tb)) / max(1.0, float(len(ta | tb)))


def _has_negation(s: str) -> bool:
    low = (s or "").lower()
    return any(k in low for k in [" not ", " never ", " no ", "isn't", "is not", "cannot", "can't"])


@dataclass
class BeliefNode:
    key: str
    value: str
    polarity: int
    confidence: float
    support: int
    contradictions: int
    source: str
    last_updated_ts: float


class UnifiedBeliefState61:
    """
    Lightweight belief graph:
    - updates from user/assistant assertions
    - detects contradictions for same key
    - revises confidence based on support/conflict
    - persists per profile
    """

    def __init__(self, *, base_dir: str = "profiles", profile_id: str = "default", max_nodes: int = 400):
        self.base_dir = base_dir
        self.profile_id = _safe_id(profile_id)
        self.max_nodes = int(max_nodes)
        self.nodes: Dict[str, BeliefNode] = {}
        self._load()

    def _path(self) -> str:
        os.makedirs(self.base_dir, exist_ok=True)
        return os.path.join(self.base_dir, f"{self.profile_id}.beliefs.json")

    def set_profile_id(self, profile_id: str) -> None:
        self.profile_id = _safe_id(profile_id)
        self.nodes = {}
        self._load()

    def _load(self) -> None:
        path = self._path()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            arr = data.get("nodes") if isinstance(data, dict) else []
            out: Dict[str, BeliefNode] = {}
            for row in (arr or []):
                if not isinstance(row, dict):
                    continue
                k = str(row.get("key") or "").strip()
                if not k:
                    continue
                out[k] = BeliefNode(
                    key=k,
                    value=str(row.get("value") or ""),
                    polarity=int(row.get("polarity") or 1),
                    confidence=float(row.get("confidence") or 0.4),
                    support=int(row.get("support") or 1),
                    contradictions=int(row.get("contradictions") or 0),
                    source=str(row.get("source") or "unknown"),
                    last_updated_ts=float(row.get("last_updated_ts") or time.time()),
                )
            self.nodes = out
        except Exception:
            self.nodes = {}

    def _save(self) -> None:
        rows = [asdict(v) for v in self.nodes.values()]
        rows.sort(key=lambda r: float(r.get("last_updated_ts", 0.0)), reverse=True)
        payload = {"profile_id": self.profile_id, "nodes": rows[: self.max_nodes], "updated_at": time.time()}
        with open(self._path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _extract_assertions(self, text: str) -> List[Tuple[str, str, int]]:
        t = _clean(text, 300)
        if not t:
            return []
        out: List[Tuple[str, str, int]] = []

        m_name = re.search(r"\bmy name is\s+([A-Za-z][A-Za-z0-9 _-]{0,40})\b", t, flags=re.IGNORECASE)
        if m_name:
            name = _clean(m_name.group(1), 50)
            if name:
                out.append(("user.name", name, 1))

        m_you = re.search(r"\byour name is\s+([A-Za-z][A-Za-z0-9 _-]{0,40})\b", t, flags=re.IGNORECASE)
        if m_you:
            name = _clean(m_you.group(1), 50)
            if name:
                out.append(("assistant.name", name, 1))

        pats = [
            r"^\s*([A-Za-z][A-Za-z0-9 _-]{1,48})\s+is\s+(.{1,160})\s*$",
            r"^\s*([A-Za-z][A-Za-z0-9 _-]{1,48})\s+means\s+(.{1,160})\s*$",
        ]
        for pat in pats:
            m = re.match(pat, t, flags=re.IGNORECASE)
            if not m:
                continue
            subj = _clean(m.group(1), 60).lower()
            obj = _clean(m.group(2), 140)
            if not subj or not obj:
                continue
            subj = re.sub(r"[^a-z0-9_. -]+", "", subj).strip()
            if not subj:
                continue
            pol = -1 if _has_negation(obj) else 1
            out.append((f"fact.{subj}", obj, pol))
        return out

    def _update_one(self, key: str, value: str, polarity: int, source: str, score_hint: Optional[float]) -> None:
        now = time.time()
        prev = self.nodes.get(key)
        if prev is None:
            conf = 0.55 if score_hint is None else max(0.2, min(0.95, 0.45 + 0.4 * float(score_hint)))
            self.nodes[key] = BeliefNode(
                key=key,
                value=value,
                polarity=1 if polarity >= 0 else -1,
                confidence=conf,
                support=1,
                contradictions=0,
                source=source,
                last_updated_ts=now,
            )
            return

        same_polarity = (prev.polarity == (1 if polarity >= 0 else -1))
        value_sim = _overlap(prev.value, value)
        contradictory = (not same_polarity) or (value_sim < 0.15 and prev.value.lower() != value.lower())

        if contradictory:
            prev.contradictions += 1
            prev.confidence = max(0.1, prev.confidence - 0.15)
            if prev.contradictions >= 2:
                prev.value = value
                prev.polarity = 1 if polarity >= 0 else -1
                prev.confidence = max(0.2, prev.confidence)
        else:
            prev.support += 1
            prev.value = value
            delta = 0.06 if score_hint is None else max(0.02, min(0.12, 0.03 + 0.08 * float(score_hint)))
            prev.confidence = min(0.98, prev.confidence + delta)
        prev.source = source
        prev.last_updated_ts = now

    def update_from_text(self, text: str, *, source: str = "user", score_hint: Optional[float] = None) -> int:
        assertions = self._extract_assertions(text)
        if not assertions:
            return 0
        n = 0
        for key, value, pol in assertions:
            self._update_one(key, value, pol, source, score_hint)
            n += 1
        self._save()
        return n

    def reset(self) -> None:
        self.nodes = {}
        self._save()

    def metrics(self) -> Dict[str, object]:
        nodes = list(self.nodes.values())
        if not nodes:
            return {
                "node_count": 0,
                "top_confidence": 0.0,
                "avg_confidence": 0.0,
                "contradictions_total": 0,
                "has_contradiction": False,
                "top_keys": [],
            }
        confs = [float(getattr(n, "confidence", 0.0) or 0.0) for n in nodes]
        contradictions_total = sum(int(getattr(n, "contradictions", 0) or 0) for n in nodes)
        top = sorted(nodes, key=lambda n: float(getattr(n, "confidence", 0.0) or 0.0), reverse=True)[:3]
        return {
            "node_count": len(nodes),
            "top_confidence": float(max(confs)),
            "avg_confidence": float(sum(confs) / max(1, len(confs))),
            "contradictions_total": int(contradictions_total),
            "has_contradiction": bool(contradictions_total > 0),
            "top_keys": [str(getattr(n, "key", "") or "") for n in top if getattr(n, "key", None)],
        }

    def has_contradiction(self, *, min_count: int = 1) -> bool:
        threshold = max(1, int(min_count))
        total = sum(int(getattr(n, "contradictions", 0) or 0) for n in self.nodes.values())
        return bool(total >= threshold)

    def render_context(self, *, max_items: int = 8, max_chars: int = 700) -> str:
        rows = list(self.nodes.values())
        rows.sort(key=lambda b: (b.confidence - 0.12 * b.contradictions, b.last_updated_ts), reverse=True)
        picks = rows[: max(1, int(max_items))]
        if not picks:
            return ""
        lines = []
        for b in picks:
            line = f"- {b.key}: {b.value} (c={b.confidence:.2f}, supp={b.support}, ctr={b.contradictions})"
            lines.append(line)
        out = "Belief state (persistent, revisable):\n" + "\n".join(lines)
        return out[: max(120, int(max_chars))]
