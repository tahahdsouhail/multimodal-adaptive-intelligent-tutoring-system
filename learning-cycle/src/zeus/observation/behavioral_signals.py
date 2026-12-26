"""Behavioral observations with explicit limits on interpretation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class BehavioralSignal:
    kind: str
    value: float
    confidence: float
    source: str
    timestamp: str
    valid_for: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.value = max(0.0, min(1.0, float(self.value)))
        self.confidence = max(0.0, min(1.0, float(self.confidence)))

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class BehavioralObservation:
    signals: List[BehavioralSignal] = field(default_factory=list)
    interpretation: str = "supplementary_behavioral_evidence"

    def summary(self) -> Dict[str, float]:
        grouped: Dict[str, List[float]] = {}
        for signal in self.signals:
            grouped.setdefault(signal.kind, []).append(signal.value * signal.confidence)
        return {key: sum(values) / len(values) for key, values in grouped.items() if values}
