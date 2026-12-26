"""Adapter for Lyssa-like frames without coupling the core to MediaPipe."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, List

from .behavioral_signals import BehavioralSignal


class LyssaAdapter:
    def signals_from_frame(self, frame: Any) -> List[BehavioralSignal]:
        timestamp = datetime.now(timezone.utc).isoformat()
        if frame is None:
            return []
        scores = getattr(frame, "emotion_scores", None) or (frame.get("emotion_scores", {}) if isinstance(frame, dict) else {})
        signals: List[BehavioralSignal] = []
        for emotion, value in dict(scores).items():
            signals.append(BehavioralSignal(str(emotion), float(value), 0.35, "lyssa", timestamp, ["engagement_hint"]))
        dominant = getattr(frame, "dominant_emotion", None) or (frame.get("dominant_emotion") if isinstance(frame, dict) else None)
        if dominant:
            signals.append(BehavioralSignal("dominant_emotion", 1.0, 0.30, "lyssa", timestamp, ["engagement_hint"]))
        return signals
