"""Typed catalog of intervention techniques."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class InterventionTechnique:
    key: str
    label: str
    strategy: str
    suitable_gaps: tuple[str, ...]


class InterventionCatalog:
    def __init__(self):
        self._techniques: Dict[str, InterventionTechnique] = {
            "simple_explanation": InterventionTechnique("simple_explanation", "Explanation", "start from the definition and connect it to one prior idea", ("missing_foundation", "fluency")),
            "prerequisite_refresher": InterventionTechnique("prerequisite_refresher", "Prerequisite refresher", "repair the most important missing prerequisite first", ("missing_foundation",)),
            "contrastive_explanation": InterventionTechnique("contrastive_explanation", "Contrastive explanation", "compare the correct idea with the likely misconception", ("misconception",)),
            "worked_example": InterventionTechnique("worked_example", "Worked example", "show a complete example and annotate each decision", ("misconception", "missing_foundation", "fluency")),
            "retrieval_practice": InterventionTechnique("retrieval_practice", "Retrieval practice", "ask the learner to retrieve the idea before showing the answer", ("fluency", "retention")),
            "faded_example": InterventionTechnique("faded_example", "Faded example", "show a partial solution and let the learner complete the next step", ("fluency",)),
            "guided_practice": InterventionTechnique("guided_practice", "Guided practice", "solve a similar problem with progressively fewer hints", ("fluency", "transfer")),
            "teach_back": InterventionTechnique("teach_back", "Teach back", "ask the learner to teach the concept back in their own words", ("misconception", "transfer")),
            "analogy": InterventionTechnique("analogy", "Analogy", "connect the concept to a familiar learner-selected interest", ("transfer",)),
            "varied_application": InterventionTechnique("varied_application", "Varied application", "apply the same principle in a new context", ("transfer",)),
            "comparison": InterventionTechnique("comparison", "Comparison", "compare two cases and identify the governing difference", ("transfer", "misconception")),
            "spaced_recall": InterventionTechnique("spaced_recall", "Spaced recall", "retrieve a previously learned concept after a delay", ("retention",)),
            "interest_link": InterventionTechnique("interest_link", "Interest link", "connect the concept to a relevant learner interest", ("missing_foundation", "transfer", "misconception")),
        }

    def get(self, key: str) -> InterventionTechnique:
        return self._techniques.get(key, InterventionTechnique(key, key.replace("_", " ").title(), "adapt the explanation to the identified gap", ()))

    def for_gap(self, gap_type: str) -> List[InterventionTechnique]:
        return [item for item in self._techniques.values() if gap_type in item.suitable_gaps]

    def keys(self) -> List[str]:
        return list(self._techniques)
