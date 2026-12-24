"""
Beam planner wrapper with Bloom-aware bonus for Thronglet 6.1.
"""

from __future__ import annotations

from typing import Optional

from planner import BeamPlanner, ActionEmbeddingWorld
from contracts_6_1 import BloomLevel


class BeamPlanner61(BeamPlanner):
    def __init__(self, w_bloom: float = 0.3, bloom_target: Optional[BloomLevel] = None, **kwargs):
        super().__init__(**kwargs)
        self.w_bloom = float(w_bloom)
        self.bloom_target = bloom_target
        self.rerank_fn = None

    def choose_action(self, *args, **kwargs):
        res = super().choose_action(*args, **kwargs)
        # Optional rerank hook (for imagination adapters).
        if self.rerank_fn is not None:
            try:
                res = self.rerank_fn(res)
            except Exception:
                pass
        return res
