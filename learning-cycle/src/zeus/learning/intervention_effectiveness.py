"""Online statistics for intervention lift."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from typing import Dict


@dataclass
class EffectivenessStats:
    intervention_id: str
    count: int = 0
    mean_lift: float = 0.0
    m2: float = 0.0

    @property
    def variance(self) -> float:
        return self.m2 / max(1, self.count - 1)

    @property
    def standard_error(self) -> float:
        return sqrt(self.variance / max(1, self.count))

    @property
    def confidence(self) -> float:
        return min(1.0, self.count / 10.0) * (1.0 / (1.0 + self.standard_error))


class EffectivenessModel:
    def __init__(self, stats: Dict[str, EffectivenessStats] | None = None):
        self.stats = stats or {}

    def update(self, intervention_id: str, lift: float) -> EffectivenessStats:
        stat = self.stats.setdefault(intervention_id, EffectivenessStats(intervention_id))
        stat.count += 1
        delta = float(lift) - stat.mean_lift
        stat.mean_lift += delta / stat.count
        stat.m2 += delta * (float(lift) - stat.mean_lift)
        return stat

    def estimate(self, intervention_id: str) -> tuple[float, float]:
        stat = self.stats.get(intervention_id)
        if stat is None:
            return 0.0, 0.0
        return stat.mean_lift, stat.confidence

    def snapshot(self) -> Dict[str, Dict[str, object]]:
        return {key: asdict(value) for key, value in self.stats.items()}

    @classmethod
    def from_snapshot(cls, raw: Dict[str, Dict[str, object]]) -> "EffectivenessModel":
        return cls({key: EffectivenessStats(**dict(value)) for key, value in (raw or {}).items()})
