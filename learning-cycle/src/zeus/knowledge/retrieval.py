"""Simple provenance-preserving lexical retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List


def tokens(text: str) -> set[str]:
    return {item.lower() for item in re.findall(r"[A-Za-z0-9_]{3,}", text or "")}


@dataclass
class RetrievalResult:
    source_id: str
    text: str
    score: float
    concept_ids: List[str] = field(default_factory=list)


class TextRetriever:
    def __init__(self, rows: Iterable[RetrievalResult] | None = None):
        self.rows = list(rows or [])

    def add(self, source_id: str, text: str, *, concept_ids: List[str] | None = None) -> None:
        self.rows.append(RetrievalResult(source_id=source_id, text=text, score=0.0, concept_ids=list(concept_ids or [])))

    def search(self, query: str, *, limit: int = 5, concept_id: str | None = None) -> List[RetrievalResult]:
        query_tokens = tokens(query)
        scored: List[RetrievalResult] = []
        for row in self.rows:
            row_tokens = tokens(row.text)
            overlap = len(query_tokens & row_tokens) / max(1, len(query_tokens))
            concept_bonus = 0.25 if concept_id and concept_id in row.concept_ids else 0.0
            if overlap or concept_bonus:
                scored.append(RetrievalResult(row.source_id, row.text, overlap + concept_bonus, list(row.concept_ids)))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[: max(0, int(limit))]
