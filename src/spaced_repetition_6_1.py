"""
spaced_repetition_6_1.py
Minimal SM-2 style scheduler for Zeus 6.1.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from typing import Any, Dict, List, Optional


def _now_ts(now: Optional[_dt.datetime] = None) -> float:
    if now is None:
        now = _dt.datetime.utcnow()
    return float(now.timestamp())


def _item_id(concept_id: str, question: str) -> str:
    h = hashlib.md5((concept_id + "|" + question).encode("utf-8")).hexdigest()[:10]
    return f"{concept_id}:{h}"


def ingest_flashcards(profile: Dict[str, Any], flashcards: List[Dict[str, str]], concept_id: str) -> None:
    sr = profile.setdefault("sr", {})
    for card in flashcards:
        q = str(card.get("q") or "").strip()
        if not q:
            continue
        item_id = _item_id(concept_id, q)
        if item_id in sr:
            continue
        sr[item_id] = {
            "item_id": item_id,
            "concept_id": concept_id,
            "question": q,
            "answer": str(card.get("a") or "").strip(),
            "interval_days": 1,
            "ease": 2.5,
            "due_ts": _now_ts(),
            "last_grade": None,
        }


def update_schedule(item: Dict[str, Any], grade_0_5: int, now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    grade = max(0, min(5, int(grade_0_5)))
    ease = float(item.get("ease", 2.5) or 2.5)
    interval = int(item.get("interval_days", 1) or 1)
    if grade < 3:
        interval = 1
    else:
        if interval == 1:
            interval = 6
        else:
            interval = int(round(interval * ease))
        ease = max(1.3, ease + (0.1 - (5 - grade) * (0.08 + (5 - grade) * 0.02)))
    item["interval_days"] = max(1, interval)
    item["ease"] = ease
    item["last_grade"] = grade
    item["due_ts"] = _now_ts(now) + interval * 86400.0
    return item


def get_due_items(profile: Dict[str, Any], now: Optional[_dt.datetime] = None, limit: int = 5) -> List[Dict[str, Any]]:
    sr = profile.get("sr") or {}
    now_ts = _now_ts(now)
    items = [v for v in sr.values() if isinstance(v, dict)]
    due = [it for it in items if float(it.get("due_ts", 0.0)) <= now_ts]
    due.sort(key=lambda it: float(it.get("due_ts", 0.0)))
    return due[: max(1, int(limit))]
