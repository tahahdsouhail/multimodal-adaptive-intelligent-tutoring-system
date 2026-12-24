"""
curriculum_scheduler_6_1.py
Lightweight curriculum planner for Zeus 6.1.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from spaced_repetition_6_1 import get_due_items


def _now_ts() -> float:
    return time.time()


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def get_mastery_map(profile: Dict[str, Any]) -> Dict[str, float]:
    raw = profile.get("mastery_snapshot") or profile.get("mastery") or {}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, float] = {}
    for k, v in raw.items():
        try:
            out[str(k)] = float(v)
        except Exception:
            out[str(k)] = 0.0
    return out


def compute_readiness(profile: Dict[str, Any], concept_id: str, prereqs: List[str], mastery_map: Dict[str, float]) -> float:
    concept_mastery = float(mastery_map.get(concept_id, 0.0) or 0.0)
    prereq_scores = [float(mastery_map.get(p, 0.0) or 0.0) for p in prereqs if p]
    prereq_mean = sum(prereq_scores) / max(1, len(prereq_scores)) if prereq_scores else 0.5
    readiness = 0.5 * prereq_mean + 0.5 * concept_mastery
    missing = sum(1 for p in prereqs if p and p not in mastery_map)
    readiness -= 0.05 * missing
    return _clamp01(readiness)


def propose_session_plan(
    profile: Dict[str, Any],
    kg_provider: Any,
    current_concept_id: Optional[str],
    *,
    max_steps: int = 8,
) -> Dict[str, Any]:
    mastery_map = get_mastery_map(profile)
    due = get_due_items(profile, limit=5)
    steps: List[Dict[str, Any]] = []
    rationale: List[str] = []
    blocked: List[Dict[str, Any]] = []

    if due:
        for item in due[:2]:
            steps.append({"type": "review", "item": item, "concept_id": item.get("concept_id")})
        rationale.append(f"Added {min(2, len(due))} spaced-repetition review items.")

    concepts: List[str] = []
    if hasattr(kg_provider, "list_concepts"):
        try:
            concepts = list(kg_provider.list_concepts() or [])
        except Exception:
            concepts = []
    if current_concept_id and current_concept_id not in concepts:
        concepts.append(str(current_concept_id))

    unlock_threshold = float(os.environ.get("THRONGLET_UNLOCK_THRESHOLD", "0.65"))
    new_per_session = int(os.environ.get("THRONGLET_NEW_PER_SESSION", "1"))
    mixed_every = int(os.environ.get("THRONGLET_MIXED_ASSESS_EVERY", "3"))

    candidates = []
    for cid in concepts[:80]:
        try:
            kg_ctx = kg_provider.get_context(
                concept_id=cid,
                bloom_target=None,
                student_profile=None,
                last_student_text="",
                k_evidence=1,
                k_prereqs=5,
                k_neighbors=5,
            )
            prereqs = list(getattr(kg_ctx, "prereqs", []) or [])
            neighbors = list(getattr(kg_ctx, "neighbors", []) or [])
            readiness = compute_readiness(profile, cid, prereqs, mastery_map)
            candidates.append(
                {
                    "concept_id": cid,
                    "readiness": readiness,
                    "mastery": float(mastery_map.get(cid, 0.0) or 0.0),
                    "neighbor_count": len(neighbors),
                    "prereqs": prereqs,
                }
            )
            if readiness < unlock_threshold:
                blocked.append({"concept_id": cid, "reason": "prereq mastery below threshold"})
        except Exception:
            continue

    unlocked = [c for c in candidates if c["readiness"] >= unlock_threshold]
    unlocked.sort(key=lambda c: (-c["neighbor_count"], c["mastery"], c["concept_id"]))

    new_added = 0
    for c in unlocked:
        if new_added >= new_per_session:
            break
        steps.append({"type": "new", "concept_id": c["concept_id"]})
        new_added += 1
    if new_added:
        rationale.append(f"Added {new_added} new concepts above readiness threshold.")

    if unlocked:
        weak = sorted(unlocked, key=lambda c: (c["mastery"], -c["neighbor_count"]))[:1]
        if weak:
            steps.append({"type": "review", "concept_id": weak[0]["concept_id"]})
            rationale.append("Added one weak-review concept.")

    if current_concept_id:
        steps.append({"type": "review", "concept_id": current_concept_id})

    # Ensure no more than 2 consecutive "new"
    cleaned = []
    new_streak = 0
    for s in steps:
        if s.get("type") == "new":
            new_streak += 1
        else:
            new_streak = 0
        if new_streak > 2:
            s = {"type": "review", "concept_id": s.get("concept_id")}
            new_streak = 0
        cleaned.append(s)
    steps = cleaned[: max_steps]

    # Insert mixed assessments every N steps
    if mixed_every > 0:
        with_mix = []
        for i, s in enumerate(steps, start=1):
            with_mix.append(s)
            if i % mixed_every == 0:
                mix_concepts = [x.get("concept_id") for x in steps[max(0, i - 3) : i] if x.get("concept_id")]
                if mix_concepts:
                    with_mix.append({"type": "mixed_assessment", "concepts": mix_concepts[:3]})
        steps = with_mix[: max_steps + 2]

    stats = {
        "due_count": len(due),
        "unlocked_count": len(unlocked),
        "blocked_count": len(blocked),
    }
    return {
        "steps": steps,
        "blocked": blocked,
        "stats": stats,
        "rationale": rationale,
        "generated_at": _now_ts(),
    }


def store_plan(profile: Dict[str, Any], plan: Dict[str, Any]) -> None:
    cur = profile.get("curriculum") if isinstance(profile.get("curriculum"), dict) else {}
    cur["last_plan"] = plan
    cur["updated_at"] = _now_ts()
    profile["curriculum"] = cur
