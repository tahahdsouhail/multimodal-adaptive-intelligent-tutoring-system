"""Explicit configuration for the new runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ZeusConfig:
    state_dir: Path = Path("zeus_next_data")
    content_dir: Path = Path(".")
    profile_id: str = "demo"
    benchmark_items_per_objective: int = 2
    assessment_pass_threshold: float = 0.70
    difficulty_tolerance: float = 0.12
    max_retrieval_results: int = 5
    llm_mode: str = "fallback"

    def prepare(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.content_dir = self.content_dir.resolve()

