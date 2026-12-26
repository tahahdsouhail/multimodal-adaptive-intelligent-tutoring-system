"""Atomic JSON snapshots for learner-facing state."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from ..domain.learner_profile import LearnerProfile


class ProfileRepository:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, learner_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in learner_id).strip(".") or "anonymous"
        return self.base_dir / f"{safe}.json"

    def load(self, learner_id: str) -> Dict[str, Any]:
        path = self.path_for(learner_id)
        if not path.exists():
            return {}
        try:
            return dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return {}

    def save(self, learner_id: str, state: Dict[str, Any]) -> Path:
        target = self.path_for(learner_id)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, target)
        return target

    def load_profile(self, learner_id: str) -> LearnerProfile:
        raw = self.load(learner_id).get("profile")
        return LearnerProfile.from_dict(raw or {"learner_id": learner_id})

    def save_profile(self, profile: LearnerProfile, **state: Any) -> Path:
        current = self.load(profile.learner_id)
        current.update(state)
        current["profile"] = profile.to_dict()
        return self.save(profile.learner_id, current)
