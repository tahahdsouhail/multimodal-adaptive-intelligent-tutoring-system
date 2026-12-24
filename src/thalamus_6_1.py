"""
thalamus_6_1.py




Thalamus-like attentional gating  6.1:
how it works :

it Selects which evidence snippets / claims / prereqs / memory episodes should reach the prompt
also Prunes noisy context to keep the LLM grounded and focused
Works with   KGContext + TutorTurn lists by returning pruned copies.

This is a "routing + bandwidth control" layer.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import replace
from typing import Any, List, Optional, Tuple

from contracts_6_1 import KGContext, EvidenceSnippet, TutorTurn


_STOP = set(
    """
a an the and or but if then else so because to of in on at for from by with as is are was were be been being
i you he she it we they me my your our their this that these those there here what why how when where
""".split()
)

def normalize_token(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "", (s or "").lower())
    return s.strip()


def tokenize(text: str) -> List[str]:
    raw = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]{1,}", (text or "").lower())
    toks = []
    for t in raw:
        t = normalize_token(t)
        if not t or t in _STOP or len(t) < 3:
            continue
        toks.append(t)
    return toks


def _jaccard(a: List[str], b: List[str]) -> float:
    A, B = set(a), set(b)
    if not A or not B:
        return 0.0
    return len(A & B) / max(1, len(A | B))


def extract_nouns_like_tokens_from_claims(key_claims: List[str]) -> List[str]:
    toks: List[str] = []
    for c in key_claims or []:
        for t in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{2,}", c):
            if t.istitle() or len(t) >= 5:
                tt = normalize_token(t)
                if tt and tt not in _STOP and not tt.isdigit():
                    toks.append(tt)
    return toks


def build_expanded_terms(
    concept_name: str,
    concept_aliases: List[str],
    prereqs: List[str],
    neighbors: List[str],
    key_claims: List[str],
    parietal_key_terms: Optional[List[str]] = None,
) -> Tuple[set, List[str]]:
    phrases = []
    if concept_name:
        phrases.append(concept_name)
    for a in concept_aliases or []:
        if a:
            phrases.append(a)
    for p in prereqs or []:
        if p:
            phrases.append(p)
    phrases.extend(expand_terms_with_simple_synonyms(phrases))
    phrases = _uniq_ordered(phrases)
    expanded = []
    expanded.extend(tokenize(" ".join(phrases)))
    expanded.extend(tokenize(" ".join(neighbors or [])))
    expanded.extend(extract_nouns_like_tokens_from_claims(key_claims or []))
    expanded.extend(tokenize(" ".join(parietal_key_terms or [])))
    expanded_set = set(expanded)
    return expanded_set, phrases


def _overlap_score(a: str, b: str) -> float:
    A = tokenize(a)
    B = tokenize(b)
    if not A or not B:
        return 0.0
    return len(set(A) & set(B)) / math.sqrt(len(set(A)) * len(set(B)))


def _uniq_ordered(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for it in items:
        if it and it not in seen:
            seen.add(it)
            out.append(it)
    return out


def expand_terms_with_simple_synonyms(phrases: List[str]) -> List[str]:
    out: List[str] = []
    for p in phrases or []:
        if not p:
            continue
        s = str(p).strip()
        if not s:
            continue
        low = s.lower()
        out.append(low)
        out.append(low.replace("-", " "))
        out.append(low.replace("_", " "))
        out.append(low.replace(" ", "-"))
        out.append(low.replace(" ", "_"))
        toks = re.findall(r"[A-Za-z0-9]+", low)
        for t in toks:
            if t.endswith("s") and len(t) > 4:
                out.append(t[:-1])
        m = re.findall(r"\(([^)]+)\)", s)
        for inner in m:
            inner = inner.strip()
            if inner:
                out.append(inner)
    return out


def _cosine(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    num = 0.0
    da = 0.0
    db = 0.0
    for i in range(n):
        av = float(a[i])
        bv = float(b[i])
        num += av * bv
        da += av * av
        db += bv * bv
    if da <= 0.0 or db <= 0.0:
        return 0.0
    return num / math.sqrt(da * db)


def _avg_embedding(vectors: List[List[float]]) -> Optional[List[float]]:
    if not vectors:
        return None
    dim = min(len(v) for v in vectors if v)
    if dim <= 0:
        return None
    out = [0.0] * dim
    for v in vectors:
        for i in range(dim):
            out[i] += float(v[i])
    n = float(len(vectors))
    return [x / n for x in out]


class Thalamus61:
    def __init__(
        self,
        max_evidence: int = 3,
        max_claims: int = 3,
        max_prereqs: int = 2,
        max_dialogue_turns: int = 3,
    ):
        self.max_evidence = int(max_evidence)
        self.max_claims = int(max_claims)
        self.max_prereqs = int(max_prereqs)
        self.max_dialogue_turns = int(max_dialogue_turns)

    def gate_kg(
        self,
        kg: KGContext,
        student_text: str,
        parietal: Optional[Any] = None,
        max_evidence: Optional[int] = None,
    ) -> KGContext:
        """
        Returns a pruned KGContext copy emphasizing relevance to student_text.
        """
        if kg is None:
            return kg

        concept_name = kg.concept_title or kg.concept_id
        concept_aliases = list(getattr(kg, "concept_aliases", []) or [])
        parietal_terms = []
        if isinstance(parietal, dict):
            parietal_terms = parietal.get("key_terms") or []
        expanded_terms, exact_phrases = build_expanded_terms(
            concept_name,
            concept_aliases,
            kg.prereqs or [],
            kg.neighbors or [],
            kg.key_claims or [],
            parietal_terms,
        )

        # score evidence by hybrid lexical scoring
        lex_scored: List[Tuple[int, EvidenceSnippet, float, float, float, float, bool]] = []
        active = set((getattr(kg, "domain_tags", []) or []) + ([kg.domain] if getattr(kg, "domain", "") else []))
        for idx, sn in enumerate((kg.evidence or [])[:12]):
            base = float(getattr(sn, "score", 0.0) or 0.0)
            overlap = _jaccard(tokenize(student_text), tokenize(sn.text))
            expanded_overlap = _jaccard(list(expanded_terms), tokenize(sn.text)) if expanded_terms else 0.0
            exact_bonus = 0.0
            s_low = (sn.text or "").lower()
            if concept_name and concept_name.lower() in s_low:
                exact_bonus += 0.10
            prereq_hits = 0
            for p in (kg.prereqs or []):
                if p and p.lower() in s_low:
                    prereq_hits += 1
            exact_bonus += min(0.18, 0.06 * prereq_hits)
            alias_hit = False
            for a in concept_aliases:
                if a and a.lower() in s_low:
                    alias_hit = True
                    break
            if alias_hit:
                exact_bonus += 0.06
            domain_bonus = 0.0
            sn_tags = getattr(sn, "domain_tags", []) or []
            if active and sn_tags and any(t in active for t in sn_tags):
                domain_bonus = 0.10
            topic_hit = bool(
                expanded_overlap >= 0.05
                or overlap >= 0.05
                or (concept_name and concept_name.lower() in s_low)
                or alias_hit
                or prereq_hits > 0
                or domain_bonus > 0.0
            )
            off_topic_penalty = 0.45 if not topic_hit else 0.0
            lexical = base + 0.25 * expanded_overlap + 0.10 * overlap + exact_bonus + domain_bonus
            lexical -= off_topic_penalty
            lex_scored.append((idx, sn, lexical, base, expanded_overlap, overlap, topic_hit))

        lex_scored.sort(key=lambda x: (-x[2], -x[3], x[0]))
        top_k = lex_scored[:4]
        emb_list = []
        for _i, sn, _lex, _b, _ex, _ov, _topic_hit in top_k:
            emb = getattr(sn, "embedding", None)
            if isinstance(emb, list) and emb:
                emb_list.append(emb)
        query_emb = _avg_embedding(emb_list) if emb_list else None

        scored_ev: List[Tuple[int, EvidenceSnippet, float, float, float, float, float, bool]] = []
        for idx, sn, lexical, base, expanded_overlap, overlap, topic_hit in lex_scored:
            sem = 0.0
            emb = getattr(sn, "embedding", None)
            if query_emb is not None and isinstance(emb, list) and emb:
                sem = _cosine(query_emb, emb)
            final = lexical + 0.20 * max(0.0, sem)
            scored_ev.append((idx, sn, final, base, expanded_overlap, overlap, sem, topic_hit))

        scored_ev.sort(key=lambda x: (-x[2], -x[3], x[0]))
        max_keep = int(max_evidence or self.max_evidence)
        ev: List[EvidenceSnippet] = []
        for _i, sn, score, _b, ex, ov, _sem, topic_hit in scored_ev:
            # Drop snippets that have no topical signal at all unless they score above
            # a stricter relevance floor after penalties.
            if not topic_hit and (float(ex) <= 0.0 and float(ov) <= 0.0 and float(score) <= 0.50):
                continue
            ev.append(sn)
            if len(ev) >= max_keep:
                break

        # Keep anchor snippet (definition tag or highest base score)
        anchor = None
        for sn in (kg.evidence or []):
            if getattr(sn, "tags", None) and "definition" in (sn.tags or []):
                anchor = sn
                break
        if anchor is None and kg.evidence:
            anchor = max(kg.evidence, key=lambda s: float(getattr(s, "score", 0.0) or 0.0))
        if anchor is not None and anchor not in ev:
            ev = [anchor] + ev
        ev = ev[: max(1, (max_evidence or self.max_evidence) + 1)]

        # claims: keep ones matching student text more
        claims = list(kg.key_claims or [])
        if expanded_terms:
            claims_scored = [(c, _jaccard(list(expanded_terms), tokenize(c))) for c in claims[:10]]
        else:
            claims_scored = [(c, _overlap_score(student_text, c)) for c in claims[:10]]
        claims_scored.sort(key=lambda x: x[1], reverse=True)
        claims_out = [c for c, _ in claims_scored[: self.max_claims]]

        # prereqs: keep ones most aligned
        prereqs = list(kg.prereqs or [])
        if expanded_terms:
            prereq_scored = [(p, _jaccard(list(expanded_terms), tokenize(p))) for p in prereqs[:10]]
        else:
            prereq_scored = [(p, _overlap_score(student_text, p)) for p in prereqs[:10]]
        prereq_scored.sort(key=lambda x: x[1], reverse=True)
        prereq_out = [p for p, _ in prereq_scored[: self.max_prereqs]]
        if prereqs and not prereq_out:
            prereq_out = [prereqs[0]]

        # summary: keep short (PromptBuilder already truncates, but do it anyway)
        summary = (kg.summary or "").strip()
        if len(summary) > 320:
            summary = summary[:320]

        if os.environ.get("DEBUG_THALAMUS", "0") == "1":
            dbg = []
            for _i, sn, score, base, expanded_overlap, overlap, sem, topic_hit in scored_ev[:5]:
                dbg.append(
                    f"{score:.3f} base={base:.2f} ex={expanded_overlap:.2f} ov={overlap:.2f} sem={sem:.2f} topic={int(topic_hit)} :: {sn.text[:80]}"
                )
            print("[thalamus] top evidence:", "; ".join(dbg))

        # return a pruned copy (dataclass)
        out = replace(
            kg,
            key_claims=claims_out,
            evidence=ev,
            prereqs=prereq_out,
            summary=summary,
        )
        try:
            out.debug_terms = sorted(list(expanded_terms))[:12]
        except Exception:
            pass
        return out

    def gate_dialogue(self, recent_dialogue: List[TutorTurn]) -> List[TutorTurn]:
        """
        Keeps the last N turns (simple).
        """
        if not recent_dialogue:
            return []
        return list(recent_dialogue[-self.max_dialogue_turns :])

    def build_attention_note(
        self,
        student_text: str,
        kg: KGContext,
        episodic_facts_text: str = "",
        parietal_text: str = "",
        cerebellum_hint: str = "",
        max_chars: int = 600,
    ) -> str:
        """
        A single compact string you can inject into prompt context as "ATTENTION".
        """
        parts = []
        if cerebellum_hint:
            parts.append("Style hint: " + cerebellum_hint)
        if parietal_text:
            parts.append("Working memory:\n" + parietal_text)
        if episodic_facts_text:
            parts.append(episodic_facts_text)
        if kg and kg.canonical_definition:
            parts.append("Anchor definition: " + kg.canonical_definition[:180])
        if os.environ.get("DEBUG_THALAMUS", "0") == "1":
            dbg_terms = getattr(kg, "debug_terms", None)
            if dbg_terms:
                parts.append("Debug terms: " + ", ".join(dbg_terms))

        out = "\n\n".join(p.strip() for p in parts if p and p.strip())
        return out[:max_chars]
