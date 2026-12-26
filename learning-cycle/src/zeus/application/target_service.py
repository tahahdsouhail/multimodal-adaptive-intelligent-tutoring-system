"""Learning-target creation and validation."""

from __future__ import annotations

import re
from typing import Any, Dict, List
from uuid import uuid4

from ..domain.learning_target import LearningObjective, LearningTarget


class TargetService:
    def create_target(self, title: str, domain: str, objectives: List[Dict[str, Any]] | None = None, **metadata: Any) -> LearningTarget:
        clean_title = " ".join(str(title).split()).strip()
        if not clean_title:
            raise ValueError("Learning target title cannot be empty")
        objective_rows = objectives or [{"description": f"Understand the core concepts of {clean_title}"}]
        parsed: List[LearningObjective] = []
        for index, row in enumerate(objective_rows):
            row = dict(row)
            description = " ".join(str(row.get("description") or row.get("title") or "").split()).strip()
            if not description:
                raise ValueError(f"Objective {index} has no description")
            objective_id = str(row.get("objective_id") or self._slug(description, f"objective_{index}"))
            parsed.append(
                LearningObjective(
                    objective_id=objective_id,
                    description=description,
                    concept_ids=list(row.get("concept_ids") or []),
                    target_bloom=int(row.get("target_bloom", 1)),
                    success_threshold=float(row.get("success_threshold", 0.75)),
                    priority=float(row.get("priority", 1.0)),
                )
            )
        return LearningTarget(
            target_id=str(metadata.pop("target_id", uuid4())),
            title=clean_title,
            domain=str(domain or "general"),
            objectives=parsed,
            material_ids=list(metadata.pop("material_ids", [])),
            desired_formats=list(metadata.pop("desired_formats", ["text"])),
            pace=str(metadata.pop("pace", "standard")),
            deadline=metadata.pop("deadline", None),
            success_criteria=list(metadata.pop("success_criteria", [])),
            metadata=metadata,
        )

    @staticmethod
    def _slug(value: str, fallback: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
        return slug[:64] or fallback
