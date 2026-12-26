"""Grounded context assembly for teaching and assessment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from .kg_repository import KnowledgeRepository


@dataclass
class GroundingContext:
    concept_id: str
    definition: str = ""
    claims: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    equations: List[str] = field(default_factory=list)
    prerequisites: List[str] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    media_ids: List[str] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GroundingService:
    def __init__(self, repository: KnowledgeRepository):
        self.repository = repository

    def get(self, concept_id: str, query: str = "") -> GroundingContext:
        raw = self.repository.context(concept_id, query=query)
        evidence = list(raw.get("evidence") or [])
        has_definition = bool(str(raw.get("description") or "").strip())
        confidence = min(1.0, (0.45 if has_definition else 0.0) + min(0.55, len(evidence) * 0.12))
        return GroundingContext(
            concept_id=concept_id,
            definition=str(raw.get("description") or ""),
            claims=list(raw.get("claims") or []),
            examples=list(raw.get("examples") or []),
            equations=list(raw.get("equations") or []),
            prerequisites=list(raw.get("prerequisites") or []),
            evidence=evidence,
            media_ids=list(raw.get("media_ids") or []),
            confidence=confidence,
        )
