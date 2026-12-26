"""Knowledge repository that can consume simple JSON concept graphs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from ..domain.concept_graph import Concept, ConceptGraph
from .retrieval import TextRetriever


class KnowledgeRepository:
    def __init__(self, graph: ConceptGraph | None = None, retriever: TextRetriever | None = None):
        self.graph = graph or ConceptGraph()
        self.retriever = retriever or TextRetriever()

    @classmethod
    def from_path(cls, path: Path) -> "KnowledgeRepository":
        path = Path(path)
        repository = cls()
        if path.is_file():
            repository._load_json(path)
        elif path.is_dir():
            for candidate in (path / "tutor_ready.json", path / "kg2_curriculum_plan.json", path / "concepts.json"):
                if candidate.exists():
                    repository._load_json(candidate)
                    break
            for text_path in path.rglob("*.txt"):
                try:
                    repository.retriever.add(str(text_path), text_path.read_text(encoding="utf-8", errors="ignore"))
                except OSError:
                    continue
        return repository

    def _load_json(self, path: Path) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return
        rows = raw.get("concepts", raw) if isinstance(raw, dict) else raw
        if isinstance(rows, list):
            rows = {str(row.get("concept_id") or row.get("id") or f"c{index}"): row for index, row in enumerate(rows)}
        for concept_id, source in (rows or {}).items():
            source = dict(source or {})
            concept = Concept(
                concept_id=str(source.get("concept_id") or concept_id),
                title=str(source.get("title") or source.get("name") or concept_id),
                description=str(source.get("description") or source.get("definition") or source.get("summary") or ""),
                domain=str(source.get("domain") or "general"),
                prerequisites=list(source.get("prerequisites") or source.get("prereqs") or []),
                claims=list(source.get("claims") or source.get("key_claims") or []),
                examples=list(source.get("examples") or source.get("worked_examples") or []),
                equations=list(source.get("equations") or source.get("canonical_equations") or []),
                media_ids=list(source.get("media_ids") or []),
                source_ids=[str(path)],
            )
            self.graph.add(concept)
            searchable = " ".join([concept.title, concept.description, *concept.claims, *concept.examples, *concept.equations])
            self.retriever.add(str(path) + "#" + concept.concept_id, searchable, concept_ids=[concept.concept_id])

    def concept(self, concept_id: str) -> Concept | None:
        return self.graph.get(concept_id)

    def context(self, concept_id: str, *, query: str = "", limit: int = 5) -> Dict[str, Any]:
        concept = self.graph.get(concept_id)
        if concept is None:
            return {"concept_id": concept_id, "found": False, "evidence": []}
        query = query or concept.title
        evidence = self.retriever.search(query, limit=limit, concept_id=concept_id)
        return {
            "concept_id": concept.concept_id,
            "title": concept.title,
            "description": concept.description,
            "claims": list(concept.claims),
            "examples": list(concept.examples),
            "equations": list(concept.equations),
            "prerequisites": list(concept.prerequisites),
            "media_ids": list(concept.media_ids),
            "evidence": [result.__dict__ for result in evidence],
            "found": True,
        }
