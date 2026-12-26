"""Conservative fusion of behavioral signals; never converts them to mastery."""

from __future__ import annotations

from typing import Dict, Iterable

from .behavioral_signals import BehavioralSignal


class SignalFusion:
    def summarize(self, signals: Iterable[BehavioralSignal]) -> Dict[str, float]:
        rows = list(signals)
        result: Dict[str, float] = {}
        for kind in sorted({row.kind for row in rows}):
            selected = [row for row in rows if row.kind == kind]
            weight = sum(row.confidence for row in selected)
            result[kind] = sum(row.value * row.confidence for row in selected) / max(1e-9, weight)
        return result

    def engagement_hint(self, summary: Dict[str, float]) -> str:
        focus = summary.get("focus", summary.get("attention", 0.5))
        fatigue = summary.get("fatigue", 0.0)
        if fatigue > 0.75:
            return "consider_break"
        if focus < 0.30:
            return "use_shorter_step"
        return "no_behavioral_adjustment"
