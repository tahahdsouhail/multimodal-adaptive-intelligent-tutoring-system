"""Response planning kept separate from teaching/intervention selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from ..domain.intervention import Intervention
from ..knowledge.grounding import GroundingContext
from .fallback_renderer import FallbackRenderer
from .llm_gateway import LLMGateway
from .prompt_builder import PromptBuilder


@dataclass
class ResponsePlan:
    purpose: str
    intervention_id: str
    sections: List[str] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    requires_question: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ResponsePlanner:
    def __init__(self, prompt_builder: PromptBuilder | None = None, gateway: LLMGateway | None = None):
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.gateway = gateway or LLMGateway()
        self.fallback = FallbackRenderer()

    def teach(self, intervention: Intervention, grounding: GroundingContext, profile: Any) -> tuple[ResponsePlan, str]:
        plan = ResponsePlan(
            purpose="teaching",
            intervention_id=intervention.intervention_id,
            sections=["core idea", intervention.technique, "learner check"],
            evidence_ids=[str(row.get("source_id")) for row in grounding.evidence if row.get("source_id")],
        )
        fallback = self.fallback.render_teaching(intervention, grounding)
        text = self.gateway.generate(self.prompt_builder.teaching_prompt(profile, intervention, grounding), fallback_text=fallback)
        return plan, text
