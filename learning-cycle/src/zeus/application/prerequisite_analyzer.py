"""Prerequisite-specific gap analysis."""

from __future__ import annotations

from typing import Dict, List

from ..domain.concept_graph import ConceptGraph


class PrerequisiteAnalyzer:
    def missing_for(self, concept_id: str, mastery_by_concept: Dict[str, float], graph: ConceptGraph, threshold: float = 0.70) -> List[str]:
        concept = graph.get(concept_id)
        if concept is None:
            return []
        missing: List[str] = []
        for prerequisite in concept.prerequisites:
            if mastery_by_concept.get(prerequisite, 0.0) < threshold:
                missing.append(prerequisite)
        return missing
