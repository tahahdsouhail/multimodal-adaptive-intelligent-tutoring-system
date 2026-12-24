"""
Lightweight curriculum helper: turns a book.txt into concepts, prereqs, and quizzes.
"""

from __future__ import annotations

import collections
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Concept:
    concept_id: str
    title: str
    text: str
    prereqs: List[str] = field(default_factory=list)


@dataclass
class ConceptQuiz:
    question_id: str
    question: str
    correct_answer: str
    distractors: List[str]
    concept_id: str
    asked_at_step: int


_STOPWORDS = {
    "about",
    "after",
    "also",
    "article",
    "based",
    "been",
    "both",
    "cannot",
    "control",
    "data",
    "design",
    "does",
    "each",
    "from",
    "have",
    "into",
    "many",
    "more",
    "paper",
    "part",
    "proposed",
    "results",
    "robot",
    "robots",
    "section",
    "should",
    "shows",
    "such",
    "that",
    "their",
    "there",
    "these",
    "this",
    "used",
    "using",
    "with",
    "without",
}


def _clean_text(text: str) -> str:
    return " ".join((text or "").replace("\ufeff", "").split()).strip()


def _tokenize(text: str) -> List[str]:
    out: List[str] = []
    for tok in re.split(r"[^a-z0-9]+", (text or "").lower()):
        if len(tok) < 4:
            continue
        if tok in _STOPWORDS:
            continue
        if tok[0].isdigit():
            continue
        if len(set(tok)) <= 1:
            continue
        out.append(tok)
    return out


def _top_keywords(text: str, k: int = 8) -> List[str]:
    toks = _tokenize(text)
    freq = collections.Counter(toks)
    out: List[str] = []
    for w, _ in freq.most_common(max(1, int(k * 4))):
        if len(out) >= k:
            break
        if any(ch.isdigit() for ch in w):
            continue
        out.append(w)
    return out[:k]


def _clean_title(title: str) -> Optional[str]:
    s = re.sub(r"[^A-Za-z0-9 _\-]+", " ", str(title or "")).strip()
    s = re.sub(r"\s+", " ", s)
    if len(s) < 3:
        return None
    if sum(ch.isalpha() for ch in s) < 3:
        return None
    words = [w for w in s.split(" ") if w]
    words = words[:8]
    if not words:
        return None
    return " ".join(w.capitalize() for w in words)


def _extract_tagged_sections(raw: str) -> List[Tuple[str, str]]:
    sections: List[Tuple[str, str]] = []
    current_title: Optional[str] = None
    current_lines: List[str] = []

    def _flush() -> None:
        nonlocal current_title, current_lines
        if not current_title:
            return
        body = "\n".join(current_lines).strip()
        title = _clean_title(current_title)
        if title and body:
            sections.append((title, body))
        current_title = None
        current_lines = []

    for raw_line in (raw or "").splitlines():
        line = raw_line.rstrip()
        m_bracket = re.match(r"^\s*\[([^\]\n]{1,120})\]\s*$", line)
        m_hash = re.match(r"^\s*#{1,4}\s+(.{1,120})\s*$", line)
        if m_bracket or m_hash:
            _flush()
            current_title = (m_bracket.group(1) if m_bracket else m_hash.group(1)).strip()
            current_lines = []
            continue
        if current_title is not None:
            current_lines.append(line)
    _flush()
    return sections


class Curriculum:
    """
    Deterministic curriculum over simple concept graph with quiz templates.
    """

    def __init__(self, book_path: str, max_concepts: int = 8, max_steps_per_episode: int = 200):
        if not os.path.exists(book_path):
            raise FileNotFoundError(f"book not found: {book_path}")
        with open(book_path, "r", encoding="utf-8") as f:
            self.raw_book = f.read()
        self.max_steps_per_episode = int(max_steps_per_episode)
        self.concepts: List[Concept] = self._build_concepts(max_concepts=max_concepts)

    # ---------------- concept helpers ----------------
    def _build_concepts(self, max_concepts: int) -> List[Concept]:
        max_concepts = max(1, int(max_concepts))

        # Check if the raw_book is JSON
        try:
            import json
            stripped = self.raw_book.strip()
            if stripped.startswith("{") or stripped.startswith("["):
                data = json.loads(stripped)
                json_concepts: List[Concept] = []
                
                # Case 1: {"items": [...]}
                if isinstance(data, dict) and "items" in data and isinstance(data["items"], list):
                    items = data["items"]
                # Case 2: {"concepts": {...}} or {"concepts": [...]}
                elif isinstance(data, dict) and "concepts" in data:
                    concepts_data = data["concepts"]
                    if isinstance(concepts_data, list):
                        items = concepts_data
                    elif isinstance(concepts_data, dict):
                        items = []
                        for cid, cinfo in concepts_data.items():
                            if isinstance(cinfo, dict):
                                item = dict(cinfo)
                                if "concept_id" not in item:
                                    item["concept_id"] = cid
                                items.append(item)
                    else:
                        items = []
                # Case 3: List of concepts directly
                elif isinstance(data, list):
                    items = data
                # Case 4: Dict of concepts directly
                elif isinstance(data, dict):
                    items = []
                    for cid, cinfo in data.items():
                        if isinstance(cinfo, dict):
                            item = dict(cinfo)
                            if "concept_id" not in item:
                                item["concept_id"] = cid
                            items.append(item)
                else:
                    items = []

                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        continue
                    cid = str(item.get("concept_id") or item.get("id") or f"c{idx}")
                    title = str(item.get("name") or item.get("title") or f"Concept {idx}")
                    
                    text_parts = []
                    for field_name in ("definition", "why", "summary", "text", "description"):
                        val = item.get(field_name)
                        if val:
                            if isinstance(val, list):
                                text_parts.append(" ".join(str(v) for v in val))
                            else:
                                text_parts.append(str(val))
                    
                    for field_name in ("key_equations", "canonical_equations", "key_claims"):
                        val = item.get(field_name)
                        if val and isinstance(val, list):
                            text_parts.append("Equations/Claims:\n" + "\n".join(f"- {v}" for v in val))
                            
                    text = "\n\n".join(text_parts).strip()
                    if not text:
                        text = f"Concept materials for {title}."
                        
                    prereqs_raw = item.get("prerequisites") or item.get("prereqs") or []
                    if not isinstance(prereqs_raw, list):
                        prereqs = [str(prereqs_raw)]
                    else:
                        prereqs = [str(p) for p in prereqs_raw]
                        
                    json_concepts.append(
                        Concept(concept_id=cid, title=title, text=text, prereqs=prereqs)
                    )
                if json_concepts:
                    return json_concepts[:max_concepts]
        except Exception as e:
            print(f"[curriculum] Failed to parse JSON curriculum: {e}")

        tagged_sections = _extract_tagged_sections(self.raw_book)
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", self.raw_book) if p.strip()]
        concepts: List[Concept] = []
        seen_titles: set[str] = set()

        def _append_concept(title: str, text: str) -> None:
            clean_title = _clean_title(title)
            if not clean_title:
                return
            key = clean_title.lower()
            if key in seen_titles:
                return
            seen_titles.add(key)
            prereqs = [c.concept_id for c in concepts[-2:]] if concepts else []
            cid = f"c{len(concepts)}"
            concepts.append(
                Concept(
                    concept_id=cid,
                    title=clean_title,
                    text=_clean_text(text) or _clean_text(self.raw_book),
                    prereqs=prereqs,
                )
            )

        for title, body in tagged_sections:
            if len(concepts) >= max_concepts:
                break
            _append_concept(title, body)

        if len(concepts) < max_concepts:
            keywords = _top_keywords(self.raw_book, k=max_concepts * 3)
            for kw in keywords:
                if len(concepts) >= max_concepts:
                    break
                best_text = ""
                best_hits = -1
                low_kw = kw.lower()
                for para in paragraphs[: max(1, min(240, len(paragraphs)))]:
                    hits = para.lower().count(low_kw)
                    if hits > best_hits:
                        best_hits = hits
                        best_text = para
                _append_concept(kw, best_text or (paragraphs[0] if paragraphs else self.raw_book))

        if not concepts:
            fallback_text = paragraphs[0] if paragraphs else self.raw_book
            concepts.append(Concept(concept_id="c0", title="Concept", text=_clean_text(fallback_text), prereqs=[]))
        return concepts


    def concept_ids(self) -> List[str]:
        return [c.concept_id for c in self.concepts]

    def first_concept_id(self) -> str:
        return self.concepts[0].concept_id

    def get_concept(self, concept_id: str) -> Optional[Concept]:
        for c in self.concepts:
            if c.concept_id == concept_id:
                return c
        return None

    def next_concept(self, current_id: str, mastery: Dict[str, float]) -> Optional[str]:
        for c in self.concepts:
            if mastery.get(c.concept_id, 0.0) < 0.8:
                return c.concept_id
        return None

    # ---------------- quizzes ----------------
    def make_quiz(self, concept_id: str, asked_at_step: int) -> ConceptQuiz:
        c = self.get_concept(concept_id)
        title = c.title if c else "the concept"
        qid = f"q-{concept_id}-{asked_at_step}"
        question = f"What is a key idea of {title}?"
        correct_answer = f"{title} relates to {title} core idea"
        distractors = [f"{title} is unrelated", f"Not sure about {title}"]
        return ConceptQuiz(
            question_id=qid,
            question=question,
            correct_answer=correct_answer,
            distractors=distractors,
            concept_id=concept_id,
            asked_at_step=asked_at_step,
        )

    def evaluate_quiz_answer(self, quiz: ConceptQuiz, student_text: str) -> bool:
        clean = " ".join((student_text or "").lower().split())
        return quiz.correct_answer.lower().split()[0] in clean or quiz.correct_answer.lower() in clean

    # ---------------- profiles ----------------
    def student_profile_summary(self, mastery: Dict[str, float]) -> str:
        mastered = [cid for cid, v in mastery.items() if v >= 0.8]
        struggling = [cid for cid, v in mastery.items() if v < 0.3]
        return (
            f"mastered={len(mastered)} struggling={len(struggling)} "
            f"avg_mastery={sum(mastery.values())/max(1,len(mastery)):.2f}"
        )
