from __future__ import annotations

import ast
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    import sympy as sp
except Exception:
    sp = None

try:
    from z3 import Int, Solver, sat
except Exception:
    Int = Solver = None
    sat = None


def _safe_id(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return "default"
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:64]


def _clean(s: str, n: int = 180) -> str:
    return " ".join((s or "").strip().split())[:n]


def _norm_prop(s: str) -> str:
    t = _clean(s, 180).lower()
    t = re.sub(r"[^a-z0-9 _\-\.]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _is_noisy_seed_text(s: str) -> bool:
    t = _norm_prop(s)
    if not t:
        return True
    banned = (
        "bardbl",
        "malware",
        "what kind of",
        "do you know what",
        "your name",
        "my name ?",
    )
    if any(b in t for b in banned):
        return True
    if t.endswith("?"):
        return True
    if len(t.split()) <= 2 and any(ch.isdigit() for ch in t):
        return True
    return False


def _sanitize_seed_text(s: Any, max_chars: int = 220) -> str:
    t = _clean(str(s or ""), max_chars)
    if not t:
        return ""
    return "" if _is_noisy_seed_text(t) else t


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v) > 0.0
    s = str(v or "").strip().lower()
    return s in {"1", "true", "yes", "y", "on"}


@dataclass
class ReasoningFact:
    key: str
    value: str
    confidence: float
    source: str
    updated_ts: float


@dataclass
class ImplicationRule:
    antecedent: str
    consequent: str
    confidence: float
    source: str
    updated_ts: float


@dataclass
class ReasoningQuery:
    query_text: str
    query_type: str
    concept_id: str
    domain_id: str
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProofStep:
    rule_id: str
    premise_ids: List[str]
    conclusion: str
    confidence: float
    solver: str = "graph"


@dataclass
class ProofResult:
    status: str
    answer: str
    confidence: float
    contradiction_count: int
    steps: List[ProofStep] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    solver_stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningPlan:
    chosen_action: str
    alternatives: List[str]
    rationale: List[str]
    uncertainty: float
    hard_gates_triggered: List[str] = field(default_factory=list)


@dataclass
class ReasoningControlDecision:
    ts: float
    mode: str
    intent: str
    action: str
    confidence: float
    uncertainty: float
    requires_llm: bool
    seed_reply: str
    rationale: List[str]
    evidence: Dict[str, Any]


class NativeReasoningCore61:
    def __init__(self, *, base_dir: str = "profiles", profile_id: str = "default", max_rules: int = 1200):
        self.base_dir = base_dir
        self.profile_id = _safe_id(profile_id)
        self.max_rules = int(max_rules)
        self.max_depth = max(2, int(os.environ.get("ZEUS_REASONING_MAX_DEPTH", "6")))
        self.max_width = max(2, int(os.environ.get("ZEUS_REASONING_MAX_WIDTH", "24")))
        self.min_edge_conf = _clamp(float(os.environ.get("ZEUS_REASONING_MIN_EDGE_CONF", "0.10")), 0.01, 0.95)
        self.proof_conf_min = _clamp(float(os.environ.get("ZEUS_REASONING_PROOF_CONF_MIN", "0.62")))
        self.contradiction_severity_gate = _clamp(float(os.environ.get("ZEUS_REASONING_CONTRADICTION_SEVERITY_GATE", "0.55")))
        self.solver_timeout_ms = max(100, int(os.environ.get("ZEUS_REASONING_SOLVER_TIMEOUT_MS", "2500")))
        self.hybrid_alpha = _clamp(float(os.environ.get("ZEUS_REASONING_HYBRID_ALPHA", "0.50")))
        self.shadow_history_max = max(20, int(os.environ.get("ZEUS_REASONING_SHADOW_MAX", "300")))
        self.facts: Dict[str, ReasoningFact] = {}
        self.rules: List[ImplicationRule] = []
        self.contradiction_ledger: List[Dict[str, Any]] = []
        self.shadow_history: List[Dict[str, Any]] = []
        self.last_decision: Optional[ReasoningControlDecision] = None
        self._dirty_ops = 0
        self._last_save_ts = time.time()
        try:
            self._save_every_ops = max(1, int(os.environ.get("ZEUS_NATIVE_REASONING_SAVE_EVERY_OPS", "6")))
        except Exception:
            self._save_every_ops = 6
        try:
            self._save_every_sec = max(1.0, float(os.environ.get("ZEUS_NATIVE_REASONING_SAVE_EVERY_SEC", "8")))
        except Exception:
            self._save_every_sec = 8.0
        self._load()

    def set_profile_id(self, profile_id: str) -> None:
        self.profile_id = _safe_id(profile_id)
        self.facts = {}
        self.rules = []
        self.contradiction_ledger = []
        self.shadow_history = []
        self.last_decision = None
        self._dirty_ops = 0
        self._last_save_ts = time.time()
        self._load()

    def _path(self) -> str:
        os.makedirs(self.base_dir, exist_ok=True)
        return os.path.join(self.base_dir, f"{self.profile_id}.reasoning.json")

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

    def _load(self) -> None:
        path = self._path()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            facts = {}
            for r in (data.get("facts") or []):
                if not isinstance(r, dict):
                    continue
                k = str(r.get("key") or "").strip()
                v = str(r.get("value") or "").strip()
                if not k or not v:
                    continue
                facts[k] = ReasoningFact(
                    key=k,
                    value=v,
                    confidence=float(r.get("confidence") or 0.5),
                    source=str(r.get("source") or "unknown"),
                    updated_ts=float(r.get("updated_ts") or time.time()),
                )
            rules = []
            for r in (data.get("rules") or []):
                if not isinstance(r, dict):
                    continue
                a = _norm_prop(str(r.get("antecedent") or ""))
                c = _norm_prop(str(r.get("consequent") or ""))
                if not a or not c:
                    continue
                rules.append(
                    ImplicationRule(
                        antecedent=a,
                        consequent=c,
                        confidence=float(r.get("confidence") or 0.5),
                        source=str(r.get("source") or "unknown"),
                        updated_ts=float(r.get("updated_ts") or time.time()),
                    )
                )
            self.facts = facts
            self.rules = rules[-self.max_rules :]
            self.contradiction_ledger = list(data.get("contradiction_ledger") or [])[-800:]
            self.shadow_history = list(data.get("shadow_history") or [])[-self.shadow_history_max :]
            last_dec = data.get("last_decision")
            if isinstance(last_dec, dict):
                self.last_decision = ReasoningControlDecision(
                    ts=float(last_dec.get("ts") or time.time()),
                    mode=str(last_dec.get("mode") or "chat"),
                    intent=str(last_dec.get("intent") or "answer"),
                    action=str(last_dec.get("action") or "render"),
                    confidence=float(last_dec.get("confidence") or 0.5),
                    uncertainty=float(last_dec.get("uncertainty") or 0.5),
                    requires_llm=bool(last_dec.get("requires_llm", True)),
                    seed_reply=str(last_dec.get("seed_reply") or ""),
                    rationale=list(last_dec.get("rationale") or []),
                    evidence=dict(last_dec.get("evidence") or {}),
                )
            else:
                self.last_decision = None
            self._last_save_ts = time.time()
        except Exception:
            self.facts = {}
            self.rules = []
            self.contradiction_ledger = []
            self.shadow_history = []
            self.last_decision = None
            self._last_save_ts = time.time()

    def _save(self) -> None:
        payload = {
            "profile_id": self.profile_id,
            "updated_at": time.time(),
            "facts": [asdict(v) for v in self.facts.values()],
            "rules": [asdict(r) for r in self.rules[-self.max_rules :]],
            "contradiction_ledger": list(self.contradiction_ledger[-800:]),
            "shadow_history": list(self.shadow_history[-self.shadow_history_max :]),
            "last_decision": (asdict(self.last_decision) if self.last_decision is not None else None),
        }
        with open(self._path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _record_decision(self, d: ReasoningControlDecision) -> ReasoningControlDecision:
        self.last_decision = d
        self._mark_dirty()
        return d

    def record_shadow_turn(
        self,
        *,
        mode: str,
        live_action: str,
        shadow_action: str,
        confidence: float,
        uncertainty: float,
        expected_gain: float = 0.0,
        delta_reason: str = "",
        quality: Optional[float] = None,
    ) -> None:
        row = {
            "ts": float(time.time()),
            "mode": str(mode or "tutor"),
            "live_action": str(live_action or "").strip().upper(),
            "shadow_action": str(shadow_action or "").strip().upper(),
            "different": bool(str(live_action or "").strip().upper() != str(shadow_action or "").strip().upper()),
            "confidence": float(_clamp(confidence)),
            "uncertainty": float(_clamp(uncertainty)),
            "expected_gain": float(expected_gain),
            "delta_reason": str(delta_reason or "")[:160],
            "quality": (None if quality is None else float(_clamp(quality))),
        }
        self.shadow_history.append(row)
        self.shadow_history = self.shadow_history[-self.shadow_history_max :]
        self._mark_dirty()

    def shadow_metrics(self, k: int = 80) -> Dict[str, Any]:
        arr = list(self.shadow_history[-max(1, int(k)) :])
        if not arr:
            return {
                "rows": 0,
                "different_rate": 0.0,
                "avg_expected_gain": 0.0,
                "avg_quality_on_diff": 0.0,
            }
        diffs = [r for r in arr if bool(r.get("different"))]
        qd = [float(r.get("quality")) for r in diffs if isinstance(r.get("quality"), (int, float))]
        return {
            "rows": len(arr),
            "different_rate": float(len(diffs) / max(1, len(arr))),
            "avg_expected_gain": float(sum(float(r.get("expected_gain") or 0.0) for r in arr) / max(1, len(arr))),
            "avg_quality_on_diff": float(sum(qd) / max(1, len(qd))) if qd else 0.0,
        }

    def shadow_table(self, k: int = 8, max_chars: int = 1600) -> str:
        arr = list(self.shadow_history[-max(1, int(k)) :])
        if not arr:
            return "REASON_SHADOW:\n(empty)"
        lines = ["REASON_SHADOW:", "ts | mode | live -> shadow | conf | unc | exp_gain | reason"]
        for r in arr:
            lines.append(
                f"{int(float(r.get('ts') or 0)):>10} | {str(r.get('mode') or '')[:5]:<5} | "
                + f"{str(r.get('live_action') or '-')[:18]:<18} -> {str(r.get('shadow_action') or '-')[:18]:<18} | "
                + f"{float(r.get('confidence') or 0.0):.2f} | {float(r.get('uncertainty') or 0.0):.2f} | "
                + f"{float(r.get('expected_gain') or 0.0):.3f} | {str(r.get('delta_reason') or '')[:48]}"
            )
        out = "\n".join(lines)
        return out[: max(120, int(max_chars))]

    def sync_from_beliefs(self, belief_nodes: Dict[str, object]) -> None:
        now = time.time()
        for key, node in (belief_nodes or {}).items():
            k = str(key).strip()
            val = str(getattr(node, "value", "") or "").strip()
            conf = float(getattr(node, "confidence", 0.5) or 0.5)
            if not k or not val:
                continue
            prev = self.facts.get(k)
            if prev is not None and _norm_prop(prev.value) and _norm_prop(prev.value) != _norm_prop(val):
                self.contradiction_ledger.append(
                    {
                        "ts": now,
                        "key": k,
                        "old": str(prev.value),
                        "new": str(val),
                        "severity": float(_clamp(0.50 + 0.25 * abs(float(conf) - float(prev.confidence)))),
                        "source": "belief_state",
                    }
                )
                self.contradiction_ledger = self.contradiction_ledger[-800:]
            if prev is None or conf >= float(prev.confidence):
                self.facts[k] = ReasoningFact(
                    key=k,
                    value=val,
                    confidence=max(0.05, min(0.99, conf)),
                    source="belief_state",
                    updated_ts=now,
                )
        self._mark_dirty()

    def _upsert_rule(self, antecedent: str, consequent: str, confidence: float, source: str) -> bool:
        a = _norm_prop(antecedent)
        c = _norm_prop(consequent)
        if not a or not c or a == c:
            return False
        now = time.time()
        for i, r in enumerate(self.rules):
            if r.antecedent == a and r.consequent == c:
                self.rules[i] = ImplicationRule(
                    antecedent=a,
                    consequent=c,
                    confidence=max(0.05, min(0.99, max(r.confidence, confidence))),
                    source=source,
                    updated_ts=now,
                )
                return True
        self.rules.append(
            ImplicationRule(
                antecedent=a,
                consequent=c,
                confidence=max(0.05, min(0.99, confidence)),
                source=source,
                updated_ts=now,
            )
        )
        if len(self.rules) > self.max_rules:
            self.rules = self.rules[-self.max_rules :]
        return True

    def _strip_quantifier_prefix(self, text: str) -> str:
        t = _clean(text, 320)
        if not t:
            return ""
        t = re.sub(
            r"^\s*(for all|forall|for every|for each|for any)\b[^,:;]*[:;,]?\s*",
            "",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(
            r"^\s*(there exists|exists)\b[^,:;]*[:;,]?\s*",
            "",
            t,
            flags=re.IGNORECASE,
        )
        return t.strip()

    def _split_antecedents(self, text: str) -> List[str]:
        raw = self._strip_quantifier_prefix(text)
        if not raw:
            return []
        parts = re.split(r"\b(?:and|with|plus)\b|&&|&|,", raw, flags=re.IGNORECASE)
        out = []
        for p in parts:
            n = _norm_prop(p)
            if n:
                out.append(n)
        if out:
            return out
        n = _norm_prop(raw)
        return [n] if n else []

    def _ingest_rule_line(self, row: str, *, confidence_hint: float, source: str) -> int:
        """
        Parse implication-like forms including multi-step chains and quantified patterns.
        """
        r = self._strip_quantifier_prefix(row)
        if not r:
            return 0
        added = 0

        # Multi-step chains: A -> B -> C
        chain_parts = [p.strip() for p in re.split(r"\s*(?:->|=>)\s*", r) if str(p or "").strip()]
        if len(chain_parts) >= 3:
            for i in range(len(chain_parts) - 1):
                if self._upsert_rule(chain_parts[i], chain_parts[i + 1], confidence_hint * 0.96, source):
                    added += 1

        # Bi-implication.
        m_iff = re.search(r"^\s*(.+?)\s+\b(?:iff|if and only if)\b\s+(.+?)\s*$", r, flags=re.IGNORECASE)
        if m_iff:
            if self._upsert_rule(m_iff.group(1), m_iff.group(2), confidence_hint * 0.94, source):
                added += 1
            if self._upsert_rule(m_iff.group(2), m_iff.group(1), confidence_hint * 0.94, source):
                added += 1

        # if A then B
        m_if = re.search(r"\bif\s+(.+?)\s*,?\s*then\s+(.+)$", r, flags=re.IGNORECASE)
        if m_if:
            ant = m_if.group(1)
            cons = m_if.group(2)
            if self._upsert_rule(ant, cons, confidence_hint, source):
                added += 1
            ants = self._split_antecedents(ant)
            if len(ants) >= 2:
                for a in ants:
                    if self._upsert_rule(a, cons, confidence_hint * 0.88, source):
                        added += 1

        # A implies B / leads to / causes
        m_imp = re.search(r"^\s*(.+?)\s+(implies|lead[s]? to|causes?)\s+(.+)$", r, flags=re.IGNORECASE)
        if m_imp:
            ant = m_imp.group(1)
            cons = m_imp.group(3)
            if self._upsert_rule(ant, cons, confidence_hint, source):
                added += 1
            ants = self._split_antecedents(ant)
            if len(ants) >= 2:
                for a in ants:
                    if self._upsert_rule(a, cons, confidence_hint * 0.88, source):
                        added += 1
        return added

    def ingest_evidence(
        self,
        *,
        text: str = "",
        claims: Optional[List[str]] = None,
        belief_nodes: Optional[Dict[str, object]] = None,
        source: str = "context",
        confidence_hint: float = 0.55,
    ) -> Dict[str, Any]:
        rules_added = 0
        text_rows = []
        t = _clean(text, 800)
        if t:
            text_rows.append(t)
        for c in list(claims or []):
            cc = _clean(str(c), 320)
            if cc:
                text_rows.append(cc)
        for row in text_rows:
            rules_added += int(self._ingest_rule_line(row, confidence_hint=confidence_hint, source=source))
        if isinstance(belief_nodes, dict) and belief_nodes:
            self.sync_from_beliefs(belief_nodes)
        if rules_added > 0:
            self._mark_dirty()
        return {"rules_added": int(rules_added), "facts": int(len(self.facts))}

    def update_from_text(self, text: str, *, source: str = "user", confidence_hint: float = 0.55) -> int:
        res = self.ingest_evidence(text=text, source=source, confidence_hint=confidence_hint)
        return int(res.get("rules_added") or 0)

    def classify_query(self, query_text: str) -> str:
        q = _clean(query_text, 320)
        low = f" {q.lower()} "
        if any(k in low for k in [" who am i", " what is my name", " who are you", " your name "]):
            return "identity_memory"
        if re.search(r"\b(for all|forall|for each|exists|there exists)\b", q, flags=re.IGNORECASE):
            return "implication"
        if re.search(r"\b(does|can)\b.+\b(imply|lead to|cause)\b", q, flags=re.IGNORECASE):
            return "implication"
        if re.search(r"\bwhat follows from\b", q, flags=re.IGNORECASE):
            return "follow-from"
        if re.search(r"\b(solve|equation|derive|simplify|integral|differentiate)\b", q, flags=re.IGNORECASE):
            return "math-solve"
        if re.search(r"[=<>]|[\+\-\*/\^]", q) and any(ch.isdigit() for ch in q):
            return "math-solve"
        return "tutor-control"

    def _extract_implication_query(self, q: str) -> Tuple[str, str]:
        m = re.search(r"does\s+(.+?)\s+(imply|lead to|cause)\s+(.+)\??$", q, flags=re.IGNORECASE)
        if m:
            return _norm_prop(m.group(1)), _norm_prop(m.group(3))
        m2 = re.search(r"what follows from\s+(.+)\??$", q, flags=re.IGNORECASE)
        if m2:
            return _norm_prop(m2.group(1)), ""
        m3 = re.search(r"(?:for all|forall|for each)\s+.+?:?\s*(.+?)\s+(?:implies|=>|->)\s+(.+)$", q, flags=re.IGNORECASE)
        if m3:
            return _norm_prop(m3.group(1)), _norm_prop(m3.group(2))
        return "", ""

    def _node_prior(self, node: str, *, start: str = "", goal: str = "") -> float:
        n = _norm_prop(node)
        if not n:
            return 0.35
        score = 0.72
        n_tokens = set(re.findall(r"[a-z0-9]{3,}", n))
        if start:
            s_tokens = set(re.findall(r"[a-z0-9]{3,}", _norm_prop(start)))
            if s_tokens:
                score += 0.10 * (len(n_tokens & s_tokens) / max(1.0, float(len(s_tokens))))
        if goal:
            g_tokens = set(re.findall(r"[a-z0-9]{3,}", _norm_prop(goal)))
            if g_tokens:
                score += 0.16 * (len(n_tokens & g_tokens) / max(1.0, float(len(g_tokens))))
        for f in self.facts.values():
            if _norm_prop(str(f.value)) == n:
                score = max(score, 0.60 + 0.35 * _clamp(float(f.confidence)))
                break
        return float(_clamp(score, 0.35, 1.0))

    def _edge_confidence(self, a: str, b: str) -> float:
        aa = _norm_prop(a)
        bb = _norm_prop(b)
        best = 0.0
        for r in self.rules:
            if r.antecedent == aa and r.consequent == bb:
                best = max(best, float(r.confidence))
        return float(_clamp(best if best > 0.0 else 0.15))

    def _infer_path(
        self,
        start: str,
        goal: str,
        *,
        max_depth: Optional[int] = None,
        max_width: Optional[int] = None,
    ) -> Tuple[bool, float, List[str]]:
        s = _norm_prop(start)
        g = _norm_prop(goal)
        depth_cap = int(max_depth if max_depth is not None else self.max_depth)
        width_cap = int(max_width if max_width is not None else self.max_width)
        if not s:
            return False, 0.0, []
        if g and s == g:
            return True, 0.99, [s]
        graph: Dict[str, List[Tuple[str, float]]] = {}
        for r in self.rules:
            w = float(_clamp(float(r.confidence), 0.01, 0.99))
            if w < float(self.min_edge_conf):
                continue
            graph.setdefault(r.antecedent, []).append((r.consequent, w))
        best: Dict[str, float] = {s: 1.0}
        parent: Dict[str, Optional[str]] = {s: None}
        frontier = [s]
        depth = 0
        target = g
        while frontier and depth < depth_cap:
            nxt = []
            cand_scores: Dict[str, float] = {}
            cand_parent: Dict[str, str] = {}
            for cur in frontier:
                cur_score = float(best.get(cur, 0.0))
                if cur_score <= 0.0:
                    continue
                for nb, w in graph.get(cur, []):
                    if nb == cur:
                        continue
                    if parent.get(cur) == nb:
                        continue
                    edge = max(0.05, min(0.99, w))
                    prior = self._node_prior(nb, start=s, goal=target)
                    depth_penalty = max(0.75, 1.0 - 0.03 * float(depth))
                    score = cur_score * edge * prior * depth_penalty
                    if score > cand_scores.get(nb, 0.0):
                        cand_scores[nb] = score
                        cand_parent[nb] = cur
            ranked = sorted(cand_scores.items(), key=lambda kv: float(kv[1]), reverse=True)[: max(1, width_cap)]
            for nb, score in ranked:
                if score > best.get(nb, 0.0):
                    best[nb] = score
                    parent[nb] = cand_parent[nb]
                    nxt.append(nb)
            frontier = nxt
            depth += 1
            if target and target in best:
                break
        if target:
            if target not in best:
                return False, 0.0, []
            path = [target]
            cur = target
            while parent.get(cur) is not None:
                cur = parent[cur]  # type: ignore[index]
                path.append(cur)
            path.reverse()
            return True, float(best[target]), path
        if not best:
            return False, 0.0, []
        end = max(best.items(), key=lambda kv: float(kv[1]))[0]
        path = [end]
        cur = end
        while parent.get(cur) is not None:
            cur = parent[cur]  # type: ignore[index]
            path.append(cur)
        path.reverse()
        return True, float(best.get(end, 0.0)), path

    def prove(
        self,
        query_text: str,
        *,
        start: str = "",
        goal: str = "",
        max_depth: Optional[int] = None,
        max_width: Optional[int] = None,
    ) -> ProofResult:
        q = _clean(query_text, 320)
        s = _norm_prop(start)
        g = _norm_prop(goal)
        if not s:
            s, gx = self._extract_implication_query(q)
            if gx:
                g = gx
        contradiction_count = int(self.diagnose_contradictions().get("contradictions_total") or 0)
        if not s:
            return ProofResult(
                status="unsupported",
                answer="I could not extract a formal implication query.",
                confidence=0.25,
                contradiction_count=contradiction_count,
                steps=[],
                assumptions=[],
                solver_stats={"solver": "graph", "depth": int(max_depth or self.max_depth), "width": int(max_width or self.max_width)},
            )
        ok, conf, path = self._infer_path(s, g, max_depth=max_depth, max_width=max_width)
        if ok and path:
            steps: List[ProofStep] = []
            for i in range(1, len(path)):
                a = path[i - 1]
                b = path[i]
                rid = f"r:{a}->{b}"
                steps.append(
                    ProofStep(
                        rule_id=rid,
                        premise_ids=[f"p:{a}"],
                        conclusion=b,
                        confidence=float(self._edge_confidence(a, b)),
                        solver="graph",
                    )
                )
            if g:
                ans = f"Proved: '{_clean(s)}' implies '{_clean(g)}'."
            else:
                ans = f"Strongest derivation from '{_clean(s)}': {' -> '.join(path)}."
            return ProofResult(
                status="proved",
                answer=ans,
                confidence=float(_clamp(conf)),
                contradiction_count=contradiction_count,
                steps=steps,
                assumptions=[],
                solver_stats={"solver": "graph", "depth": int(max_depth or self.max_depth), "width": int(max_width or self.max_width), "path_len": len(path)},
            )
        if g:
            ans = f"Unproved: no rule chain from '{_clean(s)}' to '{_clean(g)}'."
        else:
            ans = f"Unproved: no consequences found for '{_clean(s)}'."
        return ProofResult(
            status="unproved",
            answer=ans,
            confidence=0.25,
            contradiction_count=contradiction_count,
            steps=[],
            assumptions=[_clean(s)] + ([_clean(g)] if g else []),
            solver_stats={"solver": "graph", "depth": int(max_depth or self.max_depth), "width": int(max_width or self.max_width)},
        )

    def _solve_constraints_z3(self, text: str) -> ProofResult:
        contradiction_count = int(self.diagnose_contradictions().get("contradictions_total") or 0)
        if Solver is None or Int is None:
            return ProofResult(
                status="solver_unavailable",
                answer="Z3 is unavailable in this environment.",
                confidence=0.20,
                contradiction_count=contradiction_count,
                steps=[],
                assumptions=[],
                solver_stats={"solver": "z3", "available": False},
            )
        expr = str(text or "").strip()
        low = expr.lower()
        if "subject to" in low:
            expr = expr.split("subject to", 1)[1].strip()
        clauses = [c.strip() for c in re.split(r"[;,]", expr) if c.strip()]
        if not clauses:
            return ProofResult(
                status="unsupported",
                answer="No constraints were found for Z3 solving.",
                confidence=0.20,
                contradiction_count=contradiction_count,
                steps=[],
                assumptions=[],
                solver_stats={"solver": "z3", "available": True},
            )
        var_names = sorted(set(re.findall(r"\b[a-zA-Z]\w*\b", " ".join(clauses))))
        if not var_names:
            var_names = ["x"]
        vars_z3 = {name: Int(name) for name in var_names}

        def _compile_clause(c: str):
            cc = c.replace("^", "**")
            if "==" not in cc:
                cc = re.sub(r"(?<![<>=!])=(?!=)", "==", cc)
            tree = ast.parse(cc, mode="eval")
            code = compile(tree, "<z3expr>", "eval")
            return eval(code, {"__builtins__": {}}, vars_z3)  # noqa: S307

        s = Solver()
        try:
            s.set("timeout", int(self.solver_timeout_ms))
        except Exception:
            pass
        added = 0
        for c in clauses:
            try:
                s.add(_compile_clause(c))
                added += 1
            except Exception:
                continue
        if added <= 0:
            return ProofResult(
                status="unsupported",
                answer="Could not parse constraints for Z3.",
                confidence=0.20,
                contradiction_count=contradiction_count,
                steps=[],
                assumptions=clauses,
                solver_stats={"solver": "z3", "available": True, "parsed": 0},
            )
        t0 = time.time()
        res = s.check()
        elapsed_ms = int((time.time() - t0) * 1000)
        if sat is not None and res == sat:
            model = s.model()
            assigns = [f"{k}={model[vars_z3[k]]}" for k in vars_z3.keys() if model[vars_z3[k]] is not None]
            return ProofResult(
                status="solved",
                answer="Satisfiable constraints. One model: " + ", ".join(assigns[:8]),
                confidence=0.85,
                contradiction_count=contradiction_count,
                steps=[],
                assumptions=clauses,
                solver_stats={"solver": "z3", "timeout": False, "unknown": False, "unsat": False, "elapsed_ms": elapsed_ms},
            )
        if str(res).lower() == "unsat":
            return ProofResult(
                status="unsat",
                answer="Constraints are unsatisfiable.",
                confidence=0.90,
                contradiction_count=contradiction_count,
                steps=[],
                assumptions=clauses,
                solver_stats={"solver": "z3", "timeout": False, "unknown": False, "unsat": True, "elapsed_ms": elapsed_ms},
            )
        timeout_flag = bool(elapsed_ms >= int(self.solver_timeout_ms))
        return ProofResult(
            status="unknown",
            answer="Solver returned unknown (possibly timeout or unsupported arithmetic).",
            confidence=0.35,
            contradiction_count=contradiction_count,
            steps=[],
            assumptions=clauses,
            solver_stats={"solver": "z3", "timeout": timeout_flag, "unknown": True, "unsat": False, "elapsed_ms": elapsed_ms},
        )

    def solve_math(self, query_text: str) -> ProofResult:
        q = _clean(query_text, 420)
        contradiction_count = int(self.diagnose_contradictions().get("contradictions_total") or 0)
        low = q.lower()
        if any(k in low for k in ["subject to", ">=", "<=", "!="]) and Solver is not None:
            return self._solve_constraints_z3(q)
        if sp is None:
            return ProofResult(
                status="solver_unavailable",
                answer="SymPy is unavailable in this environment.",
                confidence=0.20,
                contradiction_count=contradiction_count,
                steps=[],
                assumptions=[],
                solver_stats={"solver": "sympy", "available": False},
            )
        t0 = time.time()
        expr = q
        expr = re.sub(r"^\s*solve\s*", "", expr, flags=re.IGNORECASE).strip()
        expr = expr.replace("^", "**")
        try:
            if "=" in expr:
                lhs, rhs = expr.split("=", 1)
                eq = sp.Eq(sp.sympify(lhs), sp.sympify(rhs))
                syms = sorted(eq.free_symbols, key=lambda s: str(s))
                if not syms:
                    val = bool(eq)
                    return ProofResult(
                        status="solved",
                        answer=f"Equation evaluates to {val}.",
                        confidence=0.80,
                        contradiction_count=contradiction_count,
                        steps=[],
                        assumptions=[],
                        solver_stats={"solver": "sympy", "elapsed_ms": int((time.time() - t0) * 1000)},
                    )
                var = syms[0]
                sol = sp.solve(eq, var)
                answer = f"Solve for {var}: {sol}"
            else:
                ex = sp.sympify(expr)
                if ex.free_symbols:
                    var = sorted(ex.free_symbols, key=lambda s: str(s))[0]
                    sol = sp.solve(ex, var)
                    answer = f"Solve for {var}: {sol}"
                else:
                    simp = sp.simplify(ex)
                    answer = f"Simplified value: {simp}"
            return ProofResult(
                status="solved",
                answer=answer,
                confidence=0.85,
                contradiction_count=contradiction_count,
                steps=[],
                assumptions=[],
                solver_stats={"solver": "sympy", "elapsed_ms": int((time.time() - t0) * 1000), "timeout": False, "unknown": False, "unsat": False},
            )
        except Exception as e:
            return ProofResult(
                status="unsupported",
                answer=f"I could not parse/solve that expression safely ({str(e)[:120]}).",
                confidence=0.25,
                contradiction_count=contradiction_count,
                steps=[],
            assumptions=[q],
            solver_stats={"solver": "sympy", "elapsed_ms": int((time.time() - t0) * 1000), "parse_error": True},
        )

    def _contradiction_support_graph(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        nodes: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []
        hot_key_scores: Dict[str, float] = {}
        for i, row in enumerate(rows):
            key = str(row.get("key") or "").strip() or f"unknown_{i}"
            old_v = _clean(str(row.get("old") or ""))
            new_v = _clean(str(row.get("new") or ""))
            sev = float(_clamp(float(row.get("severity") or 0.0)))
            src = str(row.get("source") or "")
            old_id = f"{key}:old:{old_v.lower()[:48]}"
            new_id = f"{key}:new:{new_v.lower()[:48]}"
            if old_id not in nodes:
                nodes[old_id] = {"id": old_id, "key": key, "kind": "belief", "text": old_v}
            if new_id not in nodes:
                nodes[new_id] = {"id": new_id, "key": key, "kind": "belief", "text": new_v}
            edges.append(
                {
                    "id": f"e{i}",
                    "from": old_id,
                    "to": new_id,
                    "key": key,
                    "severity": sev,
                    "source": src,
                }
            )
            hot_key_scores[key] = max(float(hot_key_scores.get(key) or 0.0), sev)
        hot_keys = sorted(hot_key_scores.items(), key=lambda kv: float(kv[1]), reverse=True)[:8]
        return {
            "nodes": list(nodes.values())[:80],
            "edges": edges[:120],
            "hot_keys": [{"key": k, "severity": float(v)} for k, v in hot_keys],
        }

    def diagnose_contradictions(self, *, min_severity: float = 0.0) -> Dict[str, Any]:
        rows = list(self.contradiction_ledger or [])
        if min_severity > 0.0:
            rows = [r for r in rows if float(r.get("severity") or 0.0) >= float(min_severity)]
        total = len(rows)
        sev = [float(r.get("severity") or 0.0) for r in rows]
        max_sev = max(sev) if sev else 0.0
        avg_sev = sum(sev) / max(1, len(sev)) if sev else 0.0
        unresolved = [r for r in rows if float(r.get("severity") or 0.0) >= 0.30]
        remediation_required = bool(max_sev >= float(self.contradiction_severity_gate) or len(unresolved) >= 1)
        resolve_action = ""
        resolve_reason = ""
        if max_sev >= float(self.contradiction_severity_gate):
            resolve_action = "REVIEW_PREREQ"
            resolve_reason = "high_severity_contradiction"
        elif len(unresolved) >= 2:
            resolve_action = "GIVE_HINT"
            resolve_reason = "multi_contradiction_fixup"
        elif len(unresolved) >= 1:
            resolve_action = "SOCRATIC_QUESTION"
            resolve_reason = "single_contradiction_clarify"
        support_graph = self._contradiction_support_graph(rows)
        return {
            "contradictions_total": int(total),
            "contradictions_resolved": int(max(0, total - len(unresolved))),
            "max_severity": float(_clamp(max_sev)),
            "avg_severity": float(_clamp(avg_sev)),
            "remediation_required": bool(remediation_required),
            "top": list(unresolved[-5:]),
            "resolve_action": str(resolve_action),
            "resolve_reason": str(resolve_reason),
            "resolve_policy": [
                "REVIEW_PREREQ",
                "GIVE_HINT",
                "SOCRATIC_QUESTION",
                "ASK_CHECKPOINT_QUIZ",
            ],
            "support_graph": support_graph,
        }

    def answer(self, user_text: str) -> Optional[Dict[str, object]]:
        q = _clean(user_text, 320)
        low = f" {q.lower()} "
        if " who am i" in low or " what is my name" in low:
            f = self.facts.get("user.name")
            if f and f.value:
                return {"answer": f"You are {f.value}.", "confidence": float(f.confidence), "trace": [f"fact:user.name={f.value}"]}
        if " who are you" in low or " what is your name" in low:
            f = self.facts.get("assistant.name")
            if f and f.value:
                return {"answer": f"My name is {f.value}.", "confidence": float(f.confidence), "trace": [f"fact:assistant.name={f.value}"]}
        qtype = self.classify_query(q)
        if qtype in {"implication", "follow-from"}:
            pr = self.prove(q)
            return {"answer": pr.answer, "confidence": float(pr.confidence), "trace": [s.conclusion for s in pr.steps]}
        if qtype == "math-solve":
            pr = self.solve_math(q)
            return {"answer": pr.answer, "confidence": float(pr.confidence), "trace": [pr.status]}
        return None

    def _pick_action(self, candidates: List[str], preferred: List[str], fallback: str) -> str:
        cand = [str(x).strip().upper() for x in list(candidates or []) if str(x).strip()]
        pref = [str(x).strip().upper() for x in list(preferred or []) if str(x).strip()]
        if not cand:
            return str(fallback or "SOCRATIC_QUESTION").strip().upper() or "SOCRATIC_QUESTION"
        aset = set(cand)
        for p in pref:
            if p in aset:
                return p
        return cand[0]

    def _run_reasoning_pipeline(
        self,
        *,
        query: ReasoningQuery,
        proof: ProofResult,
        context: Dict[str, Any],
        contradiction_diag: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Strict 3-stage pipeline:
        1) hypothesis
        2) evidence_check
        3) consistency_check
        """
        qtype = str(query.query_type or "").strip().lower()
        uncertainty = _clamp(float(context.get("uncertainty") or 0.5))
        deep_unc_gate = _clamp(float(os.environ.get("ZEUS_REASONING_DEEP_UNCERTAINTY_GATE", "0.74")))
        contradiction_replan_gate = _clamp(float(os.environ.get("ZEUS_REASONING_CONTRADICTION_REPLAN_SCORE", "0.45")))

        hypotheses: List[str] = []
        if qtype in {"implication", "follow-from"}:
            start, goal = self._extract_implication_query(query.query_text)
            if start:
                hypotheses.append(f"H1:{start}")
            if goal:
                hypotheses.append(f"H2:{goal}")
                if start:
                    hypotheses.append(f"H3:{start} -> {goal}")
        if qtype == "math-solve":
            qtxt = _clean(query.query_text, 180)
            if qtxt:
                hypotheses.append(f"H1:{qtxt}")
        if not hypotheses:
            for claim in list(context.get("key_claims") or [])[:3]:
                txt = _sanitize_seed_text(claim, max_chars=140)
                if txt:
                    hypotheses.append(f"H:{txt}")
        if not hypotheses:
            seed = _sanitize_seed_text(context.get("canonical_definition"), max_chars=160)
            if seed:
                hypotheses.append(f"H:{seed}")
        hypotheses = [h for h in hypotheses if h][:6]
        hypothesis_stage = {
            "status": "ok" if hypotheses else "empty",
            "hypotheses": hypotheses,
            "count": int(len(hypotheses)),
        }

        rag_hits = int(
            context.get("rag_hit_count")
            or context.get("rag_hits")
            or context.get("retrieval_hits")
            or 0
        )
        rag_score = _clamp(float(context.get("rag_score") or context.get("rag_top_score") or 0.0))
        key_claims = [str(x).strip() for x in list(context.get("key_claims") or []) if str(x).strip()]
        source_snippets = [str(x).strip() for x in list(context.get("source_snippets") or []) if str(x).strip()]
        required_evidence = _as_bool(context.get("required_evidence") or context.get("requires_evidence"))
        used_evidence = _as_bool(context.get("used_evidence") or context.get("evidence_used") or context.get("grounded"))
        had_evidence = _as_bool(context.get("had_evidence_available") or context.get("had_evidence")) or rag_hits > 0
        evidence_signals = int((1 if rag_hits > 0 else 0) + (1 if rag_score >= 0.02 else 0) + (1 if key_claims else 0) + (1 if source_snippets else 0))
        missing_evidence = bool(
            _as_bool(context.get("missing_evidence"))
            or (required_evidence and had_evidence and (not used_evidence))
            or ((qtype in {"implication", "follow-from", "math-solve"}) and evidence_signals <= 0)
        )
        evidence_stage = {
            "status": "gap" if missing_evidence else "ok",
            "required_evidence": bool(required_evidence),
            "used_evidence": bool(used_evidence),
            "had_evidence": bool(had_evidence),
            "rag_hits": int(max(0, rag_hits)),
            "rag_score": float(rag_score),
            "key_claim_count": int(len(key_claims)),
            "source_snippet_count": int(len(source_snippets)),
            "signals": int(max(0, evidence_signals)),
            "missing_evidence": bool(missing_evidence),
        }

        contradictions_total = int(max(0, int(contradiction_diag.get("contradictions_total") or 0)))
        contradiction_max = _clamp(float(contradiction_diag.get("max_severity") or 0.0))
        contradiction_avg = _clamp(float(contradiction_diag.get("avg_severity") or 0.0))
        contradiction_score = _clamp(
            0.55 * contradiction_max
            + 0.30 * contradiction_avg
            + 0.15 * min(1.0, float(contradictions_total) / 3.0)
        )
        consistency_replan = bool(
            contradiction_score >= contradiction_replan_gate
            or bool(contradiction_diag.get("remediation_required"))
        )
        consistency_stage = {
            "status": "conflict" if consistency_replan else "ok",
            "contradictions_total": int(contradictions_total),
            "contradiction_max_severity": float(contradiction_max),
            "contradiction_avg_severity": float(contradiction_avg),
            "contradiction_score": float(contradiction_score),
            "replan_required": bool(consistency_replan),
            "replan_gate": float(contradiction_replan_gate),
        }

        low_proof_conf = bool(
            qtype in {"implication", "follow-from", "math-solve"}
            and float(proof.confidence) < float(self.proof_conf_min)
        )
        force_deep = bool(
            uncertainty >= deep_unc_gate
            or missing_evidence
            or consistency_replan
            or low_proof_conf
        )
        pipeline_rationale: List[str] = []
        if uncertainty >= deep_unc_gate:
            pipeline_rationale.append(f"uncertainty_gate:{uncertainty:.2f}>={deep_unc_gate:.2f}")
        if missing_evidence:
            pipeline_rationale.append("evidence_gap")
        if low_proof_conf:
            pipeline_rationale.append(f"low_proof_conf:{float(proof.confidence):.2f}")
        if consistency_replan:
            pipeline_rationale.append(f"consistency_replan:{contradiction_score:.2f}")
        return {
            "pipeline_version": "v1",
            "hypothesis": hypothesis_stage,
            "evidence_check": evidence_stage,
            "consistency_check": consistency_stage,
            "force_deep_reasoning": bool(force_deep),
            "force_replan": bool(consistency_replan),
            "rationale": pipeline_rationale[:8],
        }

    def _build_reasoning_plan(
        self,
        *,
        mode: str,
        query: ReasoningQuery,
        proof: ProofResult,
        context: Dict[str, Any],
        pipeline: Optional[Dict[str, Any]] = None,
    ) -> ReasoningPlan:
        uncertainty = _clamp(float(context.get("uncertainty") or 0.5))
        candidates = [str(x).strip().upper() for x in list(context.get("candidate_action_names") or []) if str(x).strip()]
        current_action = str(context.get("current_action_name") or context.get("action_name") or "").strip().upper()
        if current_action and current_action not in candidates:
            candidates = candidates + [current_action]
        contradiction_diag = self.diagnose_contradictions()
        pipe = dict(pipeline or {})
        evidence_stage = dict(pipe.get("evidence_check") or {})
        consistency_stage = dict(pipe.get("consistency_check") or {})
        hard_gates: List[str] = []
        rationale: List[str] = []
        chosen = ""
        if bool(contradiction_diag.get("remediation_required")):
            hard_gates.append("contradiction_remediate")
            resolve_action = str(contradiction_diag.get("resolve_action") or "").strip().upper()
            preferred = [resolve_action] if resolve_action else []
            preferred.extend(["REVIEW_PREREQ", "GIVE_HINT", "SOCRATIC_QUESTION", "ASK_CHECKPOINT_QUIZ"])
            chosen = self._pick_action(candidates, preferred, current_action or "REVIEW_PREREQ")
            rationale.append("contradiction severity gate triggered")
        elif bool(pipe.get("force_replan")):
            hard_gates.append("consistency_replan")
            chosen = self._pick_action(
                candidates,
                ["REVIEW_PREREQ", "ASK_CHECKPOINT_QUIZ", "SOCRATIC_QUESTION", "GIVE_HINT"],
                current_action or "REVIEW_PREREQ",
            )
            rationale.append(
                "consistency replan triggered "
                + f"(score={float(consistency_stage.get('contradiction_score') or 0.0):.2f})"
            )
        elif bool(evidence_stage.get("missing_evidence")):
            hard_gates.append("evidence_gap_probe")
            chosen = self._pick_action(
                candidates,
                ["ASK_CHECKPOINT_QUIZ", "SOCRATIC_QUESTION", "ASK_STUDENT_TO_TEACH_BACK", "GIVE_HINT"],
                current_action or "SOCRATIC_QUESTION",
            )
            rationale.append("evidence gap triggered deeper probe")
        elif bool(pipe.get("force_deep_reasoning")):
            hard_gates.append("deep_reasoning_mode")
            chosen = self._pick_action(
                candidates,
                ["SOCRATIC_QUESTION", "ASK_STUDENT_TO_TEACH_BACK", "ASK_CHECKPOINT_QUIZ", "GIVE_HINT"],
                current_action or "SOCRATIC_QUESTION",
            )
            rationale.append("deep reasoning mode forced")
        elif uncertainty >= _clamp(float(os.environ.get("ZEUS_REASONING_GATE_UNCERTAINTY_TEST", "0.72"))):
            hard_gates.append("high_uncertainty_test")
            chosen = self._pick_action(candidates, ["ASK_CHECKPOINT_QUIZ", "SOCRATIC_QUESTION", "ASK_STUDENT_TO_TEACH_BACK"], current_action or "SOCRATIC_QUESTION")
            rationale.append("uncertainty gate triggered")
        elif query.query_type in {"implication", "follow-from", "math-solve"} and float(proof.confidence) < float(self.proof_conf_min):
            hard_gates.append("low_proof_confidence")
            chosen = self._pick_action(candidates, ["SOCRATIC_QUESTION", "GIVE_HINT", "EXPLAIN_SIMPLE"], current_action or "SOCRATIC_QUESTION")
            rationale.append("proof confidence below threshold")
        else:
            if mode == "tutor":
                chosen = self._pick_action(
                    candidates,
                    ["SOCRATIC_QUESTION", "GIVE_HINT", "EXPLAIN_SIMPLE", "GIVE_EXAMPLE", "ASK_CHECKPOINT_QUIZ"],
                    current_action or "EXPLAIN_SIMPLE",
                )
            else:
                chosen = "RESPOND_FROM_RULES" if proof.status in {"proved", "solved"} and proof.confidence >= self.proof_conf_min else "RENDER_CHAT"
            rationale.append("normal plan routing")
        alts = [c for c in candidates if c and c != chosen][:4]
        rationale.extend(
            [
                f"query_type={query.query_type}",
                f"proof_status={proof.status}",
                f"proof_conf={float(proof.confidence):.2f}",
                f"unc={float(uncertainty):.2f}",
            ]
        )
        if pipe:
            rationale.extend(list(pipe.get("rationale") or [])[:4])
        return ReasoningPlan(
            chosen_action=str(chosen).strip().upper(),
            alternatives=alts,
            rationale=rationale[:10],
            uncertainty=float(uncertainty),
            hard_gates_triggered=hard_gates,
        )

    def decide_control(
        self,
        *,
        mode: str,
        user_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Typed control decision for orchestration.
        Backward-compatible shape with richer evidence payload.
        """
        ctx = dict(context or {})
        qtext = _clean(user_text, 420)
        qtype = self.classify_query(qtext)
        query = ReasoningQuery(
            query_text=qtext,
            query_type=qtype,
            concept_id=str(ctx.get("concept_id") or ""),
            domain_id=str(ctx.get("domain_id") or ""),
            context={k: v for k, v in ctx.items() if k not in {"key_claims", "belief_nodes"}},
        )
        try:
            self.ingest_evidence(
                text=str(ctx.get("canonical_definition") or ""),
                claims=list(ctx.get("key_claims") or []),
                belief_nodes=(ctx.get("belief_nodes") if isinstance(ctx.get("belief_nodes"), dict) else None),
                source="decide_control",
                confidence_hint=float(ctx.get("confidence_hint") or 0.58),
            )
        except Exception:
            pass
        contradiction_diag = self.diagnose_contradictions()
        proof = ProofResult(
            status="noop",
            answer="",
            confidence=0.35,
            contradiction_count=int(contradiction_diag.get("contradictions_total") or 0),
            steps=[],
            assumptions=[],
            solver_stats={"solver": "none"},
        )
        if qtype in {"implication", "follow-from"}:
            proof = self.prove(qtext)
        elif qtype == "math-solve":
            proof = self.solve_math(qtext)
        elif qtype == "identity_memory":
            ans = self.answer(qtext)
            if isinstance(ans, dict):
                proof = ProofResult(
                    status="memory",
                    answer=str(ans.get("answer") or ""),
                    confidence=float(_clamp(ans.get("confidence") or 0.0)),
                    contradiction_count=int(contradiction_diag.get("contradictions_total") or 0),
                    steps=[],
                    assumptions=[],
                    solver_stats={"solver": "memory"},
                )
        pipeline = self._run_reasoning_pipeline(
            query=query,
            proof=proof,
            context=ctx,
            contradiction_diag=contradiction_diag,
        )
        plan = self._build_reasoning_plan(
            mode=str(mode),
            query=query,
            proof=proof,
            context=ctx,
            pipeline=pipeline,
        )
        reasoning_conf = _clamp(float(ctx.get("reasoning_confidence") or 0.0))
        belief_conf = _clamp(float(ctx.get("belief_confidence") or 0.0))
        rag_score = _clamp(float(ctx.get("rag_score") or 0.0))
        unc = float(_clamp(float(ctx.get("uncertainty") or plan.uncertainty)))
        hard_gate = bool(plan.hard_gates_triggered)
        blended_conf = _clamp(
            float(self.hybrid_alpha) * float(proof.confidence)
            + (1.0 - float(self.hybrid_alpha)) * max(reasoning_conf, belief_conf, rag_score)
        )
        if hard_gate:
            blended_conf = max(0.35, blended_conf - 0.10)
        if bool(pipeline.get("force_replan")):
            blended_conf = max(0.30, blended_conf - 0.08)
        requires_llm = True
        seed_reply = str(ctx.get("plan_text") or "").strip()
        action = "render_chat" if str(mode).strip().lower() == "chat" else "render_tutor"
        if str(mode).strip().lower() == "chat":
            if proof.status in {"proved", "solved", "memory"} and float(proof.confidence) >= float(self.proof_conf_min):
                action = "respond_from_rules"
                seed_reply = str(proof.answer or "").strip()
                requires_llm = False
            elif "consistency_replan" in set(plan.hard_gates_triggered):
                action = "ask_clarify"
                seed_reply = "I detected internal contradictions. State one premise at a time so I can re-plan consistently."
                requires_llm = False
            elif "evidence_gap_probe" in set(plan.hard_gates_triggered):
                action = "ask_clarify"
                seed_reply = "I need one concrete fact or source to proceed with a grounded multi-step answer."
                requires_llm = False
            elif "high_uncertainty_test" in set(plan.hard_gates_triggered):
                action = "ask_clarify"
                seed_reply = "Can you clarify your exact goal in one sentence so I can reason precisely?"
                requires_llm = False
            elif "low_proof_confidence" in set(plan.hard_gates_triggered):
                action = "ask_clarify"
                seed_reply = "State the exact proposition/equation you want proved or solved."
                requires_llm = False
        else:
            concept_title = _sanitize_seed_text(ctx.get("concept_title"), max_chars=80) or "current concept"
            definition = _sanitize_seed_text(ctx.get("canonical_definition"), max_chars=320)
            claims: List[str] = []
            for x in list(ctx.get("key_claims") or []):
                c = _sanitize_seed_text(x, max_chars=220)
                if c:
                    claims.append(c)
            action_name = str(ctx.get("action_name") or "").strip().upper()
            pending_assessment = bool(ctx.get("pending_assessment") or False)
            seed_lines: List[str] = []
            if concept_title:
                seed_lines.append(f"Concept: {concept_title}")
            if definition:
                seed_lines.append(f"Core idea: {definition}")
            for c in claims[:3]:
                if c and c not in seed_lines:
                    seed_lines.append(f"- {c}")
            if action_name in {"SOCRATIC_QUESTION", "ASK_STUDENT_TO_TEACH_BACK"}:
                seed_lines.append("Quick check: explain the core idea in your own words in 2 lines.")
            elif action_name in {"ASK_CHECKPOINT_QUIZ", "SPACED_RECALL"} or pending_assessment:
                seed_lines.append("Checkpoint: give one correct example and one failure case.")
            if qtype == "math-solve" and proof.answer:
                seed_lines.append(f"Math result: {proof.answer}")
            if not seed_lines:
                seed_lines.append("I will teach this concept step by step with a short checkpoint.")
            seed_reply = "\n".join(seed_lines).strip()
            requires_llm = True
        evidence = {
            "query": asdict(query),
            "proof_result": {
                "status": str(proof.status),
                "answer": str(proof.answer),
                "confidence": float(proof.confidence),
                "contradiction_count": int(proof.contradiction_count),
                "steps": [asdict(s) for s in list(proof.steps or [])[:12]],
                "assumptions": list(proof.assumptions or [])[:12],
                "solver_stats": dict(proof.solver_stats or {}),
            },
            "reasoning_plan": asdict(plan),
            "reasoning_pipeline": dict(pipeline or {}),
            "contradictions": dict(contradiction_diag),
            "proof_depth": int(len(list(proof.steps or []))),
            "proof_width": int((proof.solver_stats or {}).get("width") or self.max_width),
            "proof_hit": bool(proof.status in {"proved", "solved", "memory"} and float(proof.confidence) >= float(self.proof_conf_min)),
            "math_solve_hit": bool(qtype == "math-solve" and proof.status in {"solved", "unsat"} and float(proof.confidence) >= 0.70),
            "contradiction_gate_triggered": bool("contradiction_remediate" in set(plan.hard_gates_triggered)),
            "solver_used": str((proof.solver_stats or {}).get("solver") or "none"),
            "solver_timeout": bool((proof.solver_stats or {}).get("timeout") or False),
            "solver_unknown": bool((proof.solver_stats or {}).get("unknown") or False),
            "solver_unsat": bool((proof.solver_stats or {}).get("unsat") or False),
            "candidate_actions_scored": [str(plan.chosen_action)] + list(plan.alternatives or []),
            "chosen_action": str(plan.chosen_action),
        }
        rationale = list(plan.rationale or [])
        rationale.extend(
            [
                f"reasoning={float(reasoning_conf):.2f}",
                f"belief={float(belief_conf):.2f}",
                f"rag={float(rag_score):.2f}",
            ]
        )
        dec = ReasoningControlDecision(
            ts=time.time(),
            mode=str(mode).strip().lower() or "chat",
            intent="answer" if str(mode).strip().lower() == "chat" else "teach",
            action=str(action),
            confidence=float(blended_conf),
            uncertainty=float(unc),
            requires_llm=bool(requires_llm),
            seed_reply=str(seed_reply),
            rationale=rationale[:12],
            evidence=evidence,
        )
        return asdict(self._record_decision(dec))

    def render_context(self, max_rules: int = 8, max_chars: int = 900) -> str:
        rows = sorted(self.rules, key=lambda r: (r.confidence, r.updated_ts), reverse=True)[: max(1, int(max_rules))]
        lines = [
            "NATIVE_REASONING_STATE:",
            f"facts={len(self.facts)} rules={len(self.rules)} contradictions={len(self.contradiction_ledger)}",
            f"depth={self.max_depth} width={self.max_width} proof_conf_min={self.proof_conf_min:.2f}",
        ]
        for r in rows:
            lines.append(f"- {r.antecedent} -> {r.consequent} (c={r.confidence:.2f})")
        sm = self.shadow_metrics(k=64)
        lines.append(
            "shadow "
            + f"rows={int(sm.get('rows') or 0)} diff_rate={float(sm.get('different_rate') or 0.0):.2f} "
            + f"exp_gain={float(sm.get('avg_expected_gain') or 0.0):.3f}"
        )
        out = "\n".join(lines)
        return out[: max(160, int(max_chars))]

    def stats(self) -> Dict[str, object]:
        contradictions = self.diagnose_contradictions()
        last = asdict(self.last_decision) if self.last_decision is not None else None
        return {
            "facts": len(self.facts),
            "rules": len(self.rules),
            "profile_id": self.profile_id,
            "contradictions_total": int(contradictions.get("contradictions_total") or 0),
            "contradictions_max_severity": float(contradictions.get("max_severity") or 0.0),
            "shadow_metrics": self.shadow_metrics(k=80),
            "last_decision": last,
        }

