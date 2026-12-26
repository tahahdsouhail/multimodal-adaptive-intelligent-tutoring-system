"""Concept graph and source-provenance records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Set


@dataclass
class Concept:
    concept_id: str
    title: str
    description: str = ""
    domain: str = "general"
    prerequisites: List[str] = field(default_factory=list)
    claims: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    equations: List[str] = field(default_factory=list)
    media_ids: List[str] = field(default_factory=list)
    source_ids: List[str] = field(default_factory=list)
    inferred_prerequisites: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConceptGraph:
    concepts: Dict[str, Concept] = field(default_factory=dict)

    def add(self, concept: Concept) -> None:
        self.concepts[concept.concept_id] = concept

    def get(self, concept_id: str) -> Concept | None:
        return self.concepts.get(concept_id)

    def require(self, concept_id: str) -> Concept:
        concept = self.get(concept_id)
        if concept is None:
            raise KeyError(f"Unknown concept: {concept_id}")
        return concept

    def prerequisites_for(self, concept_id: str) -> List[Concept]:
        concept = self.require(concept_id)
        return [self.concepts[item] for item in concept.prerequisites if item in self.concepts]

    def dependency_order(self, concept_ids: Iterable[str]) -> List[str]:
        selected: Set[str] = set(concept_ids)
        result: List[str] = []
        temporary: Set[str] = set()
        permanent: Set[str] = set()

        def visit(cid: str) -> None:
            if cid in permanent or cid not in self.concepts:
                return
            if cid in temporary:
                return
            temporary.add(cid)
            for prereq in self.concepts[cid].prerequisites:
                if prereq in selected:
                    visit(prereq)
            temporary.remove(cid)
            permanent.add(cid)
            result.append(cid)

        for cid in selected:
            visit(cid)
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {key: value.to_dict() for key, value in self.concepts.items()}

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ConceptGraph":
        graph = cls()
        rows = raw.get("concepts", raw)
        if isinstance(rows, list):
            rows = {str(row.get("concept_id") or row.get("id")): row for row in rows}
        for cid, row in (rows or {}).items():
            values = dict(row or {})
            values.setdefault("concept_id", str(cid))
            values.setdefault("title", str(values["concept_id"]))
            graph.add(Concept(**{key: values[key] for key in Concept.__dataclass_fields__ if key in values}))
        return graph
