"""profile_store_6_1.py

Lightweight persistence for Layer-0/4 profile priors and analytics.

Stores, per profile:
  - StudentProfile fields (verbosity, prefs, etc.)
  - Bloom policy parameters (for BanditBloomPolicy)
  - Extracted top-K Bloom "highlight trails" (explainability view)
  - Learning trace events (JSONL) that can be analyzed later

This module is intentionally file-system based and JSON-first so it is easy to
inspect and move between machines.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from contracts_6_1 import StudentProfile, now_iso


def _safe_id(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return "default"
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:64]


class ProfileStore61:
    def __init__(self, base_dir: str = "profiles"):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)

    def list_profiles(self) -> List[str]:
        suffixes = (
            "autonomy",
            "beliefs",
            "cognitive_hub",
            "knowledge_trace_6_1",
            "reasoning",
            "reasoning_policy",
            "tutor_strategy_6_1",
        )
        out = set()
        for fn in os.listdir(self.base_dir):
            if not fn.endswith(".json") or fn.startswith("_"):
                continue
            stem = fn[:-5]
            profile_id = stem
            for suffix in suffixes:
                tag = f".{suffix}"
                if stem.endswith(tag):
                    base = stem[: -len(tag)]
                    if base:
                        profile_id = base
                    break
            if profile_id and not profile_id.startswith("_"):
                out.add(profile_id)
        return sorted(out)

    def profile_path(self, profile_id: str) -> str:
        pid = _safe_id(profile_id)
        return os.path.join(self.base_dir, f"{pid}.json")

    def trace_path(self, profile_id: str) -> str:
        pid = _safe_id(profile_id)
        return os.path.join(self.base_dir, f"{pid}.traces.jsonl")

    def get_profile_dir(self, profile_id: str) -> str:
        pid = _safe_id(profile_id)
        path = os.path.join(self.base_dir, pid)
        os.makedirs(path, exist_ok=True)
        return path

    def get_gp_state_paths(self, profile_id: str) -> Dict[str, str]:
        base = self.get_profile_dir(profile_id)
        return {
            "reward": os.path.join(base, "gp_reward.pt"),
            "bloom": os.path.join(base, "gp_bloom.pt"),
            "multi": os.path.join(base, "gp_multi.pt"),
        }

    def record_gp_state(self, profile_id: str, paths: Dict[str, str], meta: Optional[Dict[str, Any]] = None) -> None:
        data = self.load(profile_id)
        gp_state = dict(data.get("gp_state") or {})
        gp_state.update(
            {
                "enabled": True,
                "reward_model_path": paths.get("reward"),
                "bloom_model_path": paths.get("bloom"),
                "multi_model_path": paths.get("multi"),
                "updated_at": now_iso(),
            }
        )
        if isinstance(meta, dict):
            gp_state.update(meta)
        data["gp_state"] = gp_state
        with open(self.profile_path(profile_id), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def store_highlighted_trails(
        self,
        profile_id: str,
        concept_id: str,
        trails: List[Dict[str, Any]],
        max_store: int = 50,
    ) -> None:
        data = self.load(profile_id)
        existing = list(data.get("highlighted_trails") or [])
        for t in trails:
            row = dict(t)
            row["concept_id"] = concept_id
            existing.append(row)
        if len(existing) > max_store:
            existing = existing[-max_store:]
        data["highlighted_trails"] = existing
        with open(self.profile_path(profile_id), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def add_consolidation(self, profile_id: str, concept_id: str, note: str) -> None:
        data = self.load(profile_id)
        cons = dict(data.get("consolidation") or {})
        entries = list(cons.get(concept_id) or [])
        entries.append({"t": now_iso(), "note": str(note)})
        cons[concept_id] = entries[-50:]
        data["consolidation"] = cons
        with open(self.profile_path(profile_id), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def add_flashcards(self, profile_id: str, concept_id: str, cards: List[Dict[str, str]]) -> None:
        data = self.load(profile_id)
        fc = dict(data.get("flashcards") or {})
        entries = list(fc.get(concept_id) or [])
        for c in cards:
            entries.append({"q": str(c.get("q") or ""), "a": str(c.get("a") or ""), "t": now_iso()})
        fc[concept_id] = entries[-200:]
        data["flashcards"] = fc
        with open(self.profile_path(profile_id), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def add_contradiction(self, profile_id: str, concept_id: str, warning: str) -> None:
        data = self.load(profile_id)
        cont = dict(data.get("contradictions") or {})
        entries = list(cont.get(concept_id) or [])
        entries.append({"t": now_iso(), "warning": str(warning)})
        cont[concept_id] = entries[-100:]
        data["contradictions"] = cont
        with open(self.profile_path(profile_id), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def save_curriculum_plan(self, profile_id: str, plan: Dict[str, Any]) -> None:
        if os.environ.get("THRONGLET_EVAL_MODE", "0") == "1":
            return
        data = self.load(profile_id)
        cur = dict(data.get("curriculum") or {})
        cur["last_plan"] = plan
        cur["updated_at"] = now_iso()
        data["curriculum"] = cur
        data["curriculum_plan"] = plan
        with open(self.profile_path(profile_id), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load_curriculum_plan(self, profile_id: str) -> Optional[Dict[str, Any]]:
        data = self.load(profile_id)
        if isinstance(data.get("curriculum_plan"), dict):
            return data.get("curriculum_plan")
        cur = data.get("curriculum") if isinstance(data, dict) else {}
        if not isinstance(cur, dict):
            return None
        return cur.get("last_plan")

    def update_learning_curve(
        self,
        profile_id: str,
        path_id: str,
        r_total: float,
        *,
        concept_id: str,
        checkpoint_type: str,
        max_series: int = 200,
    ) -> None:
        data = self.load(profile_id)
        curves = dict(data.get("learning_curve_by_path") or {})
        row = dict(curves.get(path_id) or {"count": 0, "mean_r": 0.0, "var_r": 0.0, "M2": 0.0, "time_series": []})
        count = int(row.get("count", 0))
        mean = float(row.get("mean_r", 0.0))
        m2 = float(row.get("M2", 0.0))
        count += 1
        delta = float(r_total) - mean
        mean += delta / count
        delta2 = float(r_total) - mean
        m2 += delta * delta2
        var = m2 / (count - 1) if count > 1 else 0.0
        row["count"] = count
        row["mean_r"] = mean
        row["var_r"] = max(0.0, var)
        row["M2"] = m2
        row["last_updated"] = now_iso()
        ts_list = list(row.get("time_series") or [])
        ts_list.append(
            {
                "t": now_iso(),
                "r": float(r_total),
                "concept_id": concept_id,
                "checkpoint_type": checkpoint_type,
            }
        )
        if len(ts_list) > max_series:
            ts_list = ts_list[-max_series:]
        row["time_series"] = ts_list
        curves[path_id] = row
        data["learning_curve_by_path"] = curves
        with open(self.profile_path(profile_id), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self, profile_id: str) -> Dict[str, Any]:
        path = self.profile_path(profile_id)
        if not os.path.exists(path):
            return {
                "schema_version": 1,
                "profile_id": _safe_id(profile_id),
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "student_profile": {},
                "bloom_policy_state": None,
                "highlights": {},
                "gp_state": {
                    "enabled": False,
                    "reward_model_path": None,
                    "bloom_model_path": None,
                    "multi_model_path": None,
                    "updated_at": now_iso(),
                },
                "highlighted_trails": [],
                "learning_curve_by_path": {},
                "consolidation": {},
                "flashcards": {},
                "contradictions": {},
                "sr": {},
                "curriculum": {},
                "curriculum_plan": None,
            }
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {}
            return data
        except Exception:
            return {}

    def save(
        self,
        profile_id: str,
        *,
        student_profile: Optional[StudentProfile] = None,
        bloom_policy_state: Optional[Dict[str, Any]] = None,
        highlights: Optional[Dict[str, Any]] = None,
    ) -> None:
        pid = _safe_id(profile_id)
        path = self.profile_path(pid)
        prev = self.load(pid) if os.path.exists(path) else {}

        data: Dict[str, Any] = {
            "schema_version": int(prev.get("schema_version", 1) if isinstance(prev, dict) else 1),
            "profile_id": pid,
            "created_at": prev.get("created_at", now_iso()) if isinstance(prev, dict) else now_iso(),
            "updated_at": now_iso(),
            "student_profile": prev.get("student_profile", {}) if isinstance(prev, dict) else {},
            "bloom_policy_state": prev.get("bloom_policy_state") if isinstance(prev, dict) else None,
            "highlights": prev.get("highlights", {}) if isinstance(prev, dict) else {},
            "gp_state": prev.get("gp_state", {}) if isinstance(prev, dict) else {},
            "highlighted_trails": prev.get("highlighted_trails", []) if isinstance(prev, dict) else [],
            "learning_curve_by_path": prev.get("learning_curve_by_path", {}) if isinstance(prev, dict) else {},
            "consolidation": prev.get("consolidation", {}) if isinstance(prev, dict) else {},
            "flashcards": prev.get("flashcards", {}) if isinstance(prev, dict) else {},
            "contradictions": prev.get("contradictions", {}) if isinstance(prev, dict) else {},
            "sr": prev.get("sr", {}) if isinstance(prev, dict) else {},
            "curriculum": prev.get("curriculum", {}) if isinstance(prev, dict) else {},
        }

        if student_profile is not None:
            try:
                data["student_profile"] = asdict(student_profile)
            except Exception:
                data["student_profile"] = {}

        if bloom_policy_state is not None:
            data["bloom_policy_state"] = bloom_policy_state

        if highlights is not None:
            data["highlights"] = highlights

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def save_session(self, profile_id: str, session_data: Dict[str, Any]) -> None:
        """Merge *session_data* into the 'session' key of the profile JSON.

        All other keys (highlights, flashcards, bloom_policy_state, …) are
        preserved untouched.  The write is a read-modify-write over the small
        profile JSON file and is safe to call after every tutor turn.
        """
        if os.environ.get("THRONGLET_EVAL_MODE", "0") == "1":
            return
        pid = _safe_id(profile_id)
        path = self.profile_path(pid)
        data = self.load(pid) if os.path.exists(path) else {}
        if not isinstance(data, dict):
            data = {}
        existing_session = dict(data.get("session") or {})
        existing_session.update(dict(session_data or {}))
        existing_session["last_seen"] = now_iso()
        data["session"] = existing_session
        data["updated_at"] = now_iso()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load_session(self, profile_id: str) -> Dict[str, Any]:
        """Return the persisted 'session' sub-dict for *profile_id*, or {}."""
        data = self.load(profile_id)
        session = data.get("session")
        if isinstance(session, dict):
            return session
        return {}

    def append_trace(self, profile_id: str, event: Dict[str, Any]) -> None:
        pid = _safe_id(profile_id)
        event = dict(event or {})
        event.setdefault("ts", now_iso())
        with open(self.trace_path(pid), "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
