# kindergarden_6_1.py
# The main  runner for Thronglet 6.1  
#this is where the learning happens , the classroom
import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from thronglet_6_1 import ZeusAgentController6
from thronglet_5_1 import ZeusKernel
from tutor_env_6_1 import TutorEnv61
from planner_6_1 import BeamPlanner61 as BeamPlanner
from kg_provider_6_1 import FileKGProvider
from bloom_policy_6_1 import choose_policy
from intent_builder_6_1 import IntentBuilder61
from assessment_6_1 import AssessmentFactory, Grader
from prompt_builder_6_1 import PromptBuilder
from llm_6_1 import NullLLM, make_llm_from_env, verify_llm_backend
from curriculum import Curriculum

from contracts_6_1 import StudentProfile, BloomLevel, now_iso
from profile_store_6_1 import ProfileStore61
from spaced_repetition_6_1 import get_due_items, update_schedule
from curriculum_scheduler_6_1 import propose_session_plan
from tool_agent_6_1 import ToolCall
from kg_healthcheck_6_1 import run_kg_healthcheck


ANSI = sys.stdout.isatty()
_SESSION_CLOCK_START_TS: Optional[float] = None


def _c(s: str, code: str) -> str:
    if not ANSI:
        return s
    return f"\x1b[{code}m{s}\x1b[0m"


def _fmt_hhmmss(total_sec: int) -> str:
    s = max(0, int(total_sec))
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:02d}"


def _session_clock_label(role: str) -> str:
    label = f"{str(role):<7}"
    if _SESSION_CLOCK_START_TS is None:
        return label
    elapsed = _fmt_hhmmss(int(time.time() - float(_SESSION_CLOCK_START_TS)))
    return f"{label} [t+{elapsed}]"


def ui_student(text: str) -> str:
    return _c(_session_clock_label("STUDENT"), "1;36") + _c(" -> ", "0;36") + text


def ui_tutor(text: str) -> str:
    return _c(_session_clock_label("TUTOR"), "1;33") + _c(" -> ", "0;33") + text


def ui_system(text: str) -> str:
    return _c("SYSTEM ", "1;35") + _c(" -> ", "0;35") + text


def _to_float(v: Any, d: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(d)


def _to_int(v: Any, d: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return int(d)


def _avg(xs: List[float], default: float = 0.0) -> float:
    vals = [float(x) for x in list(xs or [])]
    if not vals:
        return float(default)
    return float(sum(vals) / max(1, len(vals)))


def _safe_iso_to_ts(s: Any) -> Optional[float]:
    t = str(s or "").strip()
    if not t:
        return None
    try:
        return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _fmt_table(rows: List[Dict[str, Any]], cols: List[str], max_width: int = 18) -> str:
    if not rows:
        return "(empty)"
    widths: Dict[str, int] = {c: min(max_width, len(c)) for c in cols}
    for r in rows:
        for c in cols:
            val = str(r.get(c, ""))
            widths[c] = min(max_width, max(widths[c], len(val)))
    def _line(row: Dict[str, Any]) -> str:
        return " | ".join(str(row.get(c, "")).ljust(widths[c])[: widths[c]] for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)
    head = {c: c for c in cols}
    out = [_line(head), sep]
    for r in rows:
        out.append(_line(r))
    return "\n".join(out)


def _build_profile_progress_rows(store: ProfileStore61, profile_id: str, *, max_rows: int = 40) -> Dict[str, Any]:
    data = store.load(profile_id)
    profile_path = store.profile_path(profile_id)
    base_dir = os.path.dirname(profile_path)
    pid = os.path.splitext(os.path.basename(profile_path))[0]
    now_ts = time.time()

    sp = dict((data or {}).get("student_profile") or {})
    mastery_prof = dict(sp.get("mastery") or {})
    last_scores = dict(sp.get("last_scores") or {})
    stuck_counts = dict(sp.get("stuck_counts") or {})

    ktrace_path = os.path.join(base_dir, f"{pid}.knowledge_trace_6_1.json")
    ktrace_states: Dict[str, Dict[str, Any]] = {}
    try:
        if os.path.exists(ktrace_path):
            with open(ktrace_path, "r", encoding="utf-8") as f:
                kdata = json.load(f)
            for row in list((kdata or {}).get("states") or []):
                if isinstance(row, dict):
                    cid = str(row.get("concept_id") or "").strip()
                    if cid:
                        ktrace_states[cid] = dict(row)
    except Exception:
        ktrace_states = {}

    strategy_path = os.path.join(base_dir, f"{pid}.tutor_strategy_6_1.json")
    spacing_schedule: Dict[str, Dict[str, Any]] = {}
    try:
        if os.path.exists(strategy_path):
            with open(strategy_path, "r", encoding="utf-8") as f:
                sdata = json.load(f)
            spacing_schedule = dict((sdata or {}).get("spacing_schedule") or {})
    except Exception:
        spacing_schedule = {}

    trace_stats: Dict[str, Dict[str, Any]] = {}
    tpath = store.trace_path(profile_id)
    if os.path.exists(tpath):
        try:
            with open(tpath, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if str(ev.get("type") or "") != "tutor_step_trace":
                        continue
                    cid = str(ev.get("concept_id") or "").strip()
                    if not cid:
                        continue
                    row = trace_stats.get(
                        cid,
                        {
                            "turns": 0,
                            "sum_reward": 0.0,
                            "sum_focus": 0.0,
                            "focus_n": 0,
                            "sum_stuck": 0.0,
                            "stuck_n": 0,
                            "first_ts": None,
                            "last_ts": None,
                        },
                    )
                    row["turns"] = int(row["turns"]) + 1
                    row["sum_reward"] = float(row["sum_reward"]) + _to_float(ev.get("reward"), 0.0)
                    fv = ev.get("focus_score")
                    if fv is not None:
                        row["sum_focus"] = float(row["sum_focus"]) + _to_float(fv, 0.0)
                        row["focus_n"] = int(row["focus_n"]) + 1
                    sv = ev.get("stuck")
                    if sv is not None:
                        row["sum_stuck"] = float(row["sum_stuck"]) + _to_float(sv, 0.0)
                        row["stuck_n"] = int(row["stuck_n"]) + 1
                    ts_val = _safe_iso_to_ts(ev.get("ts"))
                    if ts_val is not None:
                        row["first_ts"] = ts_val if row["first_ts"] is None else min(float(row["first_ts"]), float(ts_val))
                        row["last_ts"] = ts_val if row["last_ts"] is None else max(float(row["last_ts"]), float(ts_val))
                    trace_stats[cid] = row
        except Exception:
            trace_stats = {}

    cids = set()
    cids.update(str(k) for k in mastery_prof.keys())
    cids.update(str(k) for k in last_scores.keys())
    cids.update(str(k) for k in stuck_counts.keys())
    cids.update(str(k) for k in ktrace_states.keys())
    cids.update(str(k) for k in spacing_schedule.keys())
    cids.update(str(k) for k in trace_stats.keys())

    rows: List[Dict[str, Any]] = []
    for cid in sorted(cids):
        kt = dict(ktrace_states.get(cid) or {})
        tr = dict(trace_stats.get(cid) or {})
        sp_row = dict(spacing_schedule.get(cid) or spacing_schedule.get(str(cid).lower()) or {})
        last_seen_ts = _to_float(kt.get("last_seen_ts"), 0.0)
        trace_last_ts = tr.get("last_ts")
        best_last_ts = last_seen_ts if last_seen_ts > 0 else (_to_float(trace_last_ts, 0.0) if trace_last_ts is not None else 0.0)
        since_min = ((now_ts - best_last_ts) / 60.0) if best_last_ts > 0 else 0.0
        span_min = 0.0
        if tr.get("first_ts") is not None and tr.get("last_ts") is not None:
            span_min = max(0.0, (_to_float(tr.get("last_ts")) - _to_float(tr.get("first_ts"))) / 60.0)
        focus_avg = (_to_float(tr.get("sum_focus")) / max(1, _to_int(tr.get("focus_n"), 0))) if _to_int(tr.get("focus_n"), 0) > 0 else 0.0
        reward_avg = (_to_float(tr.get("sum_reward")) / max(1, _to_int(tr.get("turns"), 0))) if _to_int(tr.get("turns"), 0) > 0 else 0.0
        stuck_avg = (_to_float(tr.get("sum_stuck")) / max(1, _to_int(tr.get("stuck_n"), 0))) if _to_int(tr.get("stuck_n"), 0) > 0 else _to_float(stuck_counts.get(cid), 0.0)
        rows.append(
            {
                "concept": cid,
                "m_prof": f"{_to_float(mastery_prof.get(cid), 0.0):.2f}",
                "m_trace": f"{_to_float(kt.get('p_mastery'), 0.0):.2f}",
                "conf_u": f"{_to_float(kt.get('uncertainty'), 0.0):.2f}",
                "frate": f"{_to_float(kt.get('forget_rate'), 0.0):.4f}",
                "turns": str(_to_int(tr.get("turns"), 0)),
                "expo": str(_to_int(kt.get("exposures"), 0)),
                "assess": str(_to_int(kt.get("assessments"), 0)),
                "avg_score": f"{_to_float(kt.get('avg_score'), _to_float(last_scores.get(cid), 0.0)):.2f}",
                "last_score": f"{_to_float(kt.get('last_score'), _to_float(last_scores.get(cid), 0.0)):.2f}",
                "stuck": f"{stuck_avg:.2f}",
                "focus": f"{focus_avg:.2f}",
                "r_avg": f"{reward_avg:.2f}",
                "since_m": f"{max(0.0, since_min):.1f}",
                "span_m": f"{span_min:.1f}",
                "sp_int": f"{_to_float(sp_row.get('interval'), 0.0):.1f}",
                "sp_due": f"{_to_float(sp_row.get('due_step'), 0.0):.1f}",
                "sp_last": f"{_to_float(sp_row.get('last_step'), 0.0):.1f}",
                "sp_q": f"{_to_float(sp_row.get('last_q'), 0.0):.2f}",
                "sp_strk": f"{_to_float(sp_row.get('streak'), 0.0):.1f}",
            }
        )

    rows.sort(
        key=lambda r: (
            -_to_float(r.get("conf_u"), 0.0),
            _to_float(r.get("m_trace"), 0.0),
            _to_float(r.get("since_m"), 0.0),
        )
    )
    if max_rows > 0:
        rows = rows[: int(max_rows)]
    return {
        "profile_id": str(profile_id),
        "rows": rows,
        "total_concepts": len(cids),
        "source_files": {
            "profile": profile_path,
            "trace": tpath,
            "knowledge_trace": ktrace_path,
            "strategy": strategy_path,
        },
    }


def _build_profile_mastery_eta(
    store: ProfileStore61,
    profile_id: str,
    *,
    max_rows: int = 12,
    target_mastery: float = 0.65,
    max_uncertainty: float = 0.30,
) -> Dict[str, Any]:
    target_mastery = max(0.50, min(0.99, float(target_mastery)))
    max_uncertainty = max(0.05, min(0.95, float(max_uncertainty)))
    rep = _build_profile_progress_rows(store, profile_id, max_rows=5000)
    rows = list(rep.get("rows") or [])

    # Pull first/last mastery and timing from trace to estimate observed slope.
    mstats: Dict[str, Dict[str, Any]] = {}
    tpath = str((rep.get("source_files") or {}).get("trace") or "")
    if tpath and os.path.exists(tpath):
        try:
            with open(tpath, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if str(ev.get("type") or "") != "tutor_step_trace":
                        continue
                    cid = str(ev.get("concept_id") or "").strip()
                    if not cid:
                        continue
                    m = ev.get("mastery")
                    ts = _safe_iso_to_ts(ev.get("ts"))
                    row = mstats.get(
                        cid,
                        {
                            "first_m": None,
                            "last_m": None,
                            "first_ts": None,
                            "last_ts": None,
                            "n": 0,
                        },
                    )
                    if m is not None:
                        mv = _to_float(m, 0.0)
                        if row["first_m"] is None:
                            row["first_m"] = mv
                        row["last_m"] = mv
                    if ts is not None:
                        if row["first_ts"] is None:
                            row["first_ts"] = ts
                        row["last_ts"] = ts
                    row["n"] = int(row["n"]) + 1
                    mstats[cid] = row
        except Exception:
            mstats = {}

    eta_rows: List[Dict[str, Any]] = []
    mastered = 0
    eta_sum_min = 0.0
    eta_count = 0
    unknown = 0

    for r in rows:
        cid = str(r.get("concept") or "").strip()
        if not cid:
            continue
        m = _to_float(r.get("m_trace"), 0.0)
        u = _to_float(r.get("conf_u"), 1.0)
        avg_score = _to_float(r.get("avg_score"), 0.0)
        turns = max(0, _to_int(r.get("turns"), 0))
        span_min = max(0.0, _to_float(r.get("span_m"), 0.0))
        gap = max(0.0, target_mastery - m)

        if m >= target_mastery and u <= max_uncertainty:
            mastered += 1
            eta_rows.append(
                {
                    "concept": cid,
                    "m": f"{m:.2f}",
                    "u": f"{u:.2f}",
                    "eta_h": "0.0",
                    "pace": "mastered",
                    "confidence": "high",
                }
            )
            continue

        ms = dict(mstats.get(cid) or {})
        first_m = ms.get("first_m")
        last_m = ms.get("last_m")
        n = max(0, _to_int(ms.get("n"), 0))
        slope_turn = 0.0
        if n >= 2 and first_m is not None and last_m is not None:
            slope_turn = (_to_float(last_m) - _to_float(first_m)) / max(1.0, float(n - 1))

        if slope_turn <= 0.001:
            base = 0.008 + 0.030 * max(0.0, min(1.0, avg_score))
            focus_bonus = 0.004 * max(0.0, _to_float(r.get("focus"), 0.0))
            slope_turn = base + focus_bonus

        slope_turn *= max(0.35, 1.0 - 0.65 * max(0.0, min(1.0, u)))
        slope_turn = max(0.0025, min(0.22, slope_turn))

        eta_turns = gap / slope_turn if slope_turn > 1e-9 else 0.0
        if turns >= 2 and span_min > 0.0:
            min_per_turn = span_min / max(1.0, float(turns - 1))
        else:
            min_per_turn = 2.5
        min_per_turn = max(0.6, min(12.0, min_per_turn))
        eta_min = eta_turns * min_per_turn

        if gap > 0.0:
            eta_sum_min += eta_min
            eta_count += 1
        conf = "low"
        if n >= 8 or turns >= 8:
            conf = "high"
        elif n >= 4 or turns >= 4:
            conf = "med"
        if u >= 0.65:
            conf = "low"

        pace_label = "observed" if n >= 2 and first_m is not None and last_m is not None else "blended"
        if eta_min > 1200.0:
            unknown += 1
            eta_h = ">20.0"
        else:
            eta_h = f"{eta_min / 60.0:.1f}"
        eta_rows.append(
            {
                "concept": cid,
                "m": f"{m:.2f}",
                "u": f"{u:.2f}",
                "eta_h": eta_h,
                "pace": pace_label,
                "confidence": conf,
            }
        )

    def _eta_sort_key(x: Dict[str, Any]) -> Any:
        eh = str(x.get("eta_h") or "")
        if eh.startswith(">"):
            v = 1e9
        else:
            v = _to_float(eh, 0.0)
        return (-v, _to_float(x.get("m"), 0.0))

    eta_rows.sort(key=_eta_sort_key)
    if max_rows > 0:
        eta_rows = eta_rows[: int(max_rows)]

    overall_h = (eta_sum_min / 60.0) if eta_count > 0 else 0.0
    return {
        "profile_id": str(profile_id),
        "target_mastery": float(target_mastery),
        "max_uncertainty": float(max_uncertainty),
        "rows": eta_rows,
        "total_concepts": int(rep.get("total_concepts") or 0),
        "mastered_count": int(mastered),
        "pending_count": max(0, int(rep.get("total_concepts") or 0) - int(mastered)),
        "overall_eta_hours": float(overall_h),
        "estimated_from": "profile+ktrace+traces",
        "unknown_count": int(unknown),
    }


def _build_profile_benchmark_report(
    store: ProfileStore61,
    profile_id: str,
    *,
    max_rows: int = 12,
    target_mastery: float = 0.80,
    max_uncertainty: float = 0.25,
    pass_score: float = 0.70,
    recall_streak_required: int = 2,
) -> Dict[str, Any]:
    target_mastery = max(0.50, min(0.99, float(target_mastery)))
    max_uncertainty = max(0.05, min(0.95, float(max_uncertainty)))
    pass_score = max(0.40, min(0.95, float(pass_score)))
    recall_streak_required = max(1, min(8, int(recall_streak_required)))

    progress = _build_profile_progress_rows(store, profile_id, max_rows=5000)
    eta = _build_profile_mastery_eta(
        store,
        profile_id,
        max_rows=5000,
        target_mastery=target_mastery,
        max_uncertainty=max_uncertainty,
    )
    rows = list(progress.get("rows") or [])
    total_concepts = int(progress.get("total_concepts") or 0)
    eta_by_concept = {str(r.get("concept") or ""): dict(r) for r in list(eta.get("rows") or [])}

    trace_path = str((progress.get("source_files") or {}).get("trace") or "")
    retrieval_actions = {"ASK_CHECKPOINT_QUIZ", "SPACED_RECALL", "ASK_STUDENT_TO_TEACH_BACK", "SOCRATIC_QUESTION"}
    assessment_actions = {"ASK_CHECKPOINT_QUIZ", "SPACED_RECALL", "ASK_STUDENT_TO_TEACH_BACK"}

    first_ts = None
    last_ts = None
    total_turns = 0
    retrieval_turns = 0
    assessment_turns = 0
    rubric_values: List[float] = []
    reward_values: List[float] = []
    focus_values: List[float] = []
    fail_streak: Dict[str, int] = {}
    max_recall_streak: Dict[str, int] = {}
    current_recall_streak: Dict[str, int] = {}
    concept_turns: Dict[str, int] = {}
    concept_retrieval_turns: Dict[str, int] = {}

    if trace_path and os.path.exists(trace_path):
        try:
            with open(trace_path, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if str(ev.get("type") or "") != "tutor_step_trace":
                        continue
                    total_turns += 1
                    cid = str(ev.get("concept_id") or "").strip()
                    if cid:
                        concept_turns[cid] = int(concept_turns.get(cid, 0) or 0) + 1
                    ts = _safe_iso_to_ts(ev.get("ts"))
                    if ts is not None:
                        first_ts = ts if first_ts is None else min(float(first_ts), float(ts))
                        last_ts = ts if last_ts is None else max(float(last_ts), float(ts))
                    rv = ev.get("reward")
                    if rv is not None:
                        reward_values.append(_to_float(rv, 0.0))
                    fv = ev.get("focus_score")
                    if fv is not None:
                        focus_values.append(_to_float(fv, 0.0))
                    score = ev.get("rubric_score")
                    score_v = None if score is None else _to_float(score, 0.0)
                    if score_v is not None:
                        rubric_values.append(score_v)
                    a = str(ev.get("action_name") or "").strip().upper()
                    if a in retrieval_actions:
                        retrieval_turns += 1
                        if cid:
                            concept_retrieval_turns[cid] = int(concept_retrieval_turns.get(cid, 0) or 0) + 1
                        # Build recall streak only from retrieval-like checks.
                        succ = None
                        if score_v is not None:
                            succ = bool(score_v >= pass_score)
                        elif rv is not None:
                            succ = bool(_to_float(rv, 0.0) > 0.0)
                        if succ is True:
                            current_recall_streak[cid] = int(current_recall_streak.get(cid, 0) or 0) + 1
                            max_recall_streak[cid] = max(
                                int(max_recall_streak.get(cid, 0) or 0),
                                int(current_recall_streak[cid]),
                            )
                            fail_streak[cid] = 0
                        elif succ is False:
                            current_recall_streak[cid] = 0
                            fail_streak[cid] = int(fail_streak.get(cid, 0) or 0) + 1
                    if a in assessment_actions:
                        assessment_turns += 1
        except Exception:
            pass

    elapsed_h = 0.0
    if first_ts is not None and last_ts is not None and float(last_ts) > float(first_ts):
        elapsed_h = max(0.0, (float(last_ts) - float(first_ts)) / 3600.0)
    elif total_turns > 0:
        elapsed_h = max(0.1, float(total_turns) * 2.5 / 60.0)

    eta_h = float(eta.get("overall_eta_hours") or 0.0)
    projected_total_h = max(0.0, float(elapsed_h) + float(eta_h))

    ref_concepts = max(1.0, _to_float(os.environ.get("ZEUS_BENCH_REFERENCE_CONCEPTS", "24"), 24.0))
    baseline_passive_full = max(1.0, _to_float(os.environ.get("ZEUS_BENCH_PASSIVE_HOURS", "100"), 100.0))
    baseline_active_full = max(1.0, _to_float(os.environ.get("ZEUS_BENCH_ACTIVE_HOURS", "82.5"), 82.5))
    scope_factor = max(0.25, float(total_concepts) / float(ref_concepts)) if total_concepts > 0 else 1.0
    baseline_passive_h = float(baseline_passive_full) * float(scope_factor)
    baseline_active_h = float(baseline_active_full) * float(scope_factor)

    def _safe_ratio(a: float, b: float) -> float:
        if abs(float(b)) < 1e-9:
            return 0.0
        return float(a) / float(b)

    saving_vs_passive = 100.0 * (1.0 - _safe_ratio(projected_total_h, baseline_passive_h)) if baseline_passive_h > 0 else 0.0
    saving_vs_active = 100.0 * (1.0 - _safe_ratio(projected_total_h, baseline_active_h)) if baseline_active_h > 0 else 0.0
    speedup_vs_passive = _safe_ratio(baseline_passive_h, max(0.1, projected_total_h))
    speedup_vs_active = _safe_ratio(baseline_active_h, max(0.1, projected_total_h))

    out_rows: List[Dict[str, Any]] = []
    retention_values: List[float] = []
    mastered_count = 0
    at_risk_count = 0
    for r in rows:
        cid = str(r.get("concept") or "").strip()
        if not cid:
            continue
        m = _to_float(r.get("m_trace"), 0.0)
        u = _to_float(r.get("conf_u"), 1.0)
        avg_score = _to_float(r.get("avg_score"), 0.0)
        streak = int(max_recall_streak.get(cid, 0) or 0)
        fail = int(fail_streak.get(cid, 0) or 0)
        turns = int(concept_turns.get(cid, _to_int(r.get("turns"), 0)) or 0)
        retr = int(concept_retrieval_turns.get(cid, 0) or 0)
        eta_row = dict(eta_by_concept.get(cid) or {})
        eta_h_txt = str(eta_row.get("eta_h") or "-")
        mastered = bool(m >= target_mastery and u <= max_uncertainty and streak >= recall_streak_required)
        if mastered:
            mastered_count += 1
        at_risk = bool((u > 0.50) or (fail >= 2) or (avg_score < pass_score and turns >= 4))
        if at_risk:
            at_risk_count += 1
        retention = max(0.0, min(1.0, 0.55 * avg_score + 0.30 * (1.0 - u) + 0.15 * min(1.0, float(streak) / float(recall_streak_required))))
        retention_values.append(retention)
        status = "mastered" if mastered else ("at_risk" if at_risk else "pending")
        out_rows.append(
            {
                "concept": cid,
                "m": f"{m:.2f}",
                "u": f"{u:.2f}",
                "avg": f"{avg_score:.2f}",
                "r_streak": str(streak),
                "fails": str(fail),
                "ret_idx": f"{retention:.2f}",
                "eta_h": eta_h_txt,
                "status": status,
                "turns": str(turns),
                "retr": str(retr),
            }
        )

    def _eta_to_float(txt: str) -> float:
        t = str(txt or "").strip()
        if not t:
            return 0.0
        if t.startswith(">"):
            return 1e9
        return _to_float(t, 0.0)

    out_rows.sort(
        key=lambda x: (
            0 if str(x.get("status")) == "at_risk" else (1 if str(x.get("status")) == "pending" else 2),
            -_eta_to_float(str(x.get("eta_h") or "")),
            _to_float(x.get("m"), 0.0),
        )
    )
    if max_rows > 0:
        out_rows = out_rows[: int(max_rows)]

    retention_index = _avg([float(x) for x in retention_values], default=0.0)
    retrieval_ratio = _safe_ratio(float(retrieval_turns), max(1.0, float(total_turns)))
    assessment_ratio = _safe_ratio(float(assessment_turns), max(1.0, float(total_turns)))
    rubric_mean = _avg([float(x) for x in rubric_values], default=0.0)
    reward_mean = _avg([float(x) for x in reward_values], default=0.0)
    focus_mean = _avg([float(x) for x in focus_values], default=0.0)

    confidence_note = "low"
    if total_turns >= 40 and (len(rubric_values) >= 10):
        confidence_note = "high"
    elif total_turns >= 16:
        confidence_note = "medium"

    return {
        "profile_id": str(profile_id),
        "target_mastery": float(target_mastery),
        "max_uncertainty": float(max_uncertainty),
        "pass_score": float(pass_score),
        "recall_streak_required": int(recall_streak_required),
        "concepts_total": int(total_concepts),
        "mastered_count": int(mastered_count),
        "pending_count": max(0, int(total_concepts) - int(mastered_count)),
        "at_risk_count": int(at_risk_count),
        "turns_total": int(total_turns),
        "elapsed_hours": float(elapsed_h),
        "eta_hours": float(eta_h),
        "projected_total_hours": float(projected_total_h),
        "baseline": {
            "reference_concepts": float(ref_concepts),
            "scope_factor": float(scope_factor),
            "passive_hours": float(baseline_passive_h),
            "active_hours": float(baseline_active_h),
            "saving_vs_passive_pct": float(saving_vs_passive),
            "saving_vs_active_pct": float(saving_vs_active),
            "speedup_vs_passive_x": float(speedup_vs_passive),
            "speedup_vs_active_x": float(speedup_vs_active),
        },
        "quality": {
            "retention_index": float(retention_index),
            "rubric_mean": float(rubric_mean),
            "reward_mean": float(reward_mean),
            "focus_mean": float(focus_mean),
            "retrieval_ratio": float(retrieval_ratio),
            "assessment_ratio": float(assessment_ratio),
            "confidence_note": str(confidence_note),
        },
        "rows": out_rows,
        "source_files": dict(progress.get("source_files") or {}),
    }


def _coerce_student_profile(raw: Any, profile_id: str) -> StudentProfile:
    raw = raw if isinstance(raw, dict) else {}

    # preferred_bloom comes back as a string in JSON; coerce to BloomLevel
    pb = raw.get("preferred_bloom")
    preferred_bloom = None
    if isinstance(pb, str) and pb:
        try:
            preferred_bloom = BloomLevel(pb)
        except Exception:
            preferred_bloom = None

    sp = StudentProfile(
        student_id=str(raw.get("student_id") or profile_id),
        verbosity=str(raw.get("verbosity") or "short"),
        preferred_bloom=preferred_bloom,
        mastery=dict(raw.get("mastery") or {}),
        last_scores=dict(raw.get("last_scores") or {}),
        stuck_counts=dict(raw.get("stuck_counts") or {}),
    )
    # Always bind to active profile id
    sp.student_id = str(profile_id)
    return sp


def _choose_profile_interactively(store: ProfileStore61, suggested: Optional[str] = None) -> str:
    profiles = store.list_profiles()

    print(ui_system("[profile] Select a profile (cold-start priors + persistence)."))
    if profiles:
        print(ui_system("[profile] Existing:"))
        for i, p in enumerate(profiles, start=1):
            print(ui_system(f"  {i}. {p}"))
    else:
        print(ui_system("[profile] No profiles found yet."))

    hint = "(enter name / number / blank for 'default')"
    if suggested:
        hint = f"(enter name / number / blank for '{suggested}')"
    val = input(f"profile> {hint}: ").strip()

    if not val:
        return suggested or "default"

    if val.isdigit() and profiles:
        idx = int(val)
        if 1 <= idx <= len(profiles):
            return profiles[idx - 1]

    return val


def _compute_highlight_bundle(controller: ZeusAgentController6, env: TutorEnv61) -> Optional[Dict[str, Any]]:
    """Extracts a top-K Bloom path view for the current context bins."""
    policy = getattr(controller, "bloom_policy", None)
    if policy is None or not hasattr(policy, "extract_paths") or not hasattr(policy, "level_stats"):
        return None

    concept_id = env.current_concept_id
    bloom_state = controller._bloom_state(concept_id)
    mastery = float(env.mastery_snapshot.get(concept_id, 0.0))
    stuck = int(bloom_state.stuck)

    m = max(0.0, min(0.999, mastery))
    mbin = int(m * 3)
    sbin = 1 if stuck >= 2 else 0
    ctx_key = f"{mbin}:{sbin}"

    try:
        paths = policy.extract_paths(
            mastery=mastery,
            stuck=stuck,
            start_level=bloom_state.current,
            horizon=4,
            k=5,
            beam=12,
            concept_id=concept_id,
            student_profile=getattr(controller, "profile", None),
        )
    except TypeError:
        try:
            paths = policy.extract_paths(
                mastery=mastery,
                stuck=stuck,
                start_level=bloom_state.current,
                horizon=4,
                k=5,
                beam=12,
            )
        except Exception:
            paths = []
    except Exception:
        paths = []

    try:
        stats = policy.level_stats(
            mastery=mastery,
            stuck=stuck,
            concept_id=concept_id,
            student_profile=getattr(controller, "profile", None),
        )
    except TypeError:
        try:
            stats = policy.level_stats(mastery=mastery, stuck=stuck)
        except Exception:
            stats = {}
    except Exception:
        stats = {}

    paths_ser = []
    for p in paths or []:
        try:
            paths_ser.append(
                {
                    "levels": [lv.value for lv in p.levels],
                    "expected_gain": float(p.expected_gain),
                    "confidence": float(p.confidence),
                    "support": int(p.support),
                }
            )
        except Exception:
            continue

    stats_ser: Dict[str, Dict[str, float]] = {}
    try:
        for lv, row in (stats or {}).items():
            stats_ser[str(getattr(lv, "value", lv))] = {
                "mean": float(row.get("mean", 0.0)),
                "count": int(row.get("count", 0)),
            }
    except Exception:
        stats_ser = {}

    return {
        "context_key": ctx_key,
        "t": now_iso(),
        "concept_id": concept_id,
        "mastery": mastery,
        "stuck": stuck,
        "start_level": getattr(bloom_state.current, "value", str(bloom_state.current)),
        "level_stats": stats_ser,
        "paths": paths_ser,
    }


def _render_paths(bundle: Dict[str, Any]) -> str:
    ctx = bundle.get("context_key")
    concept = bundle.get("concept_id")
    mastery = bundle.get("mastery")
    stuck = bundle.get("stuck")
    out = [f"[paths] concept={concept} mastery={mastery:.3f} stuck={stuck} ctx={ctx}"]

    stats = bundle.get("level_stats") or {}
    if stats:
        out.append("[paths] per-level means (mean,count):")
        order = ["remember", "understand", "apply", "analyze", "evaluate", "create"]
        for lv in order:
            row = stats.get(lv)
            if not row:
                continue
            out.append(f"  - {lv}: {row.get('mean',0.0):.3f}, n={int(row.get('count',0))}")

    paths = bundle.get("paths") or []
    if not paths:
        out.append("[paths] no extracted paths yet (insufficient data).")
        return "\n".join(out)

    out.append("[paths] top-K highlight trails:")
    for i, p in enumerate(paths, start=1):
        lv = "->".join(p.get("levels") or [])
        out.append(
            f"  {i}. {lv} | gain={float(p.get('expected_gain',0.0)):.3f} "
            f"conf={float(p.get('confidence',0.0)):.2f} support={int(p.get('support',0))}"
        )
    return "\n".join(out)


def _persist_profile_snapshot(
    store: ProfileStore61,
    profile_id: str,
    controller: ZeusAgentController6,
    env: TutorEnv61,
    *,
    reason: str = "periodic",
) -> None:
    try:
        data = store.load(profile_id)
        highlights = data.get("highlights", {}) if isinstance(data, dict) else {}

        bundle = _compute_highlight_bundle(controller, env)
        if bundle is not None:
            bloom_paths = highlights.get("bloom_paths", {}) if isinstance(highlights, dict) else {}
            if not isinstance(bloom_paths, dict):
                bloom_paths = {}
            bloom_paths[str(bundle.get("context_key"))] = bundle
            highlights["bloom_paths"] = bloom_paths
            highlights["last_bundle_reason"] = str(reason)
            highlights["updated_at"] = now_iso()

        policy_state = None
        if hasattr(controller.bloom_policy, "get_state"):
            try:
                policy_state = controller.bloom_policy.get_state()
            except Exception:
                policy_state = None

        store.save(
            profile_id,
            student_profile=getattr(controller, "profile", None),
            bloom_policy_state=policy_state,
            highlights=highlights,
        )
    except Exception:
        return



def _maybe_float_or_none(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return float(f)
    except Exception:
        return None


def _file_end_offset(path: str) -> int:
    try:
        if not path or not os.path.exists(path):
            return 0
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            return int(f.tell())
    except Exception:
        return 0


def _read_jsonl_from_offset(path: str, start_offset: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        if not path or not os.path.exists(path):
            return rows
        with open(path, "r", encoding="utf-8") as f:
            try:
                if int(start_offset) > 0:
                    f.seek(int(start_offset))
            except Exception:
                pass
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except Exception:
        return []
    return rows


def _selected_score_and_margin(scores: Dict[str, Any], selected_key: str) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(scores, dict):
        return None, None
    pairs: List[Tuple[str, float]] = []
    for k, v in scores.items():
        fv = _maybe_float_or_none(v)
        if fv is not None:
            pairs.append((str(k).strip(), float(fv)))
    if not pairs:
        return None, None
    pairs.sort(key=lambda kv: float(kv[1]), reverse=True)
    sk = str(selected_key or "").strip().upper()
    selected = None
    if sk:
        for k, v in pairs:
            if str(k).strip().upper() == sk:
                selected = float(v)
                break
    if selected is None:
        selected = float(pairs[0][1])
    margin = float(pairs[0][1] - pairs[1][1]) if len(pairs) > 1 else None
    return selected, margin


def _extract_metrics_step_rows_from_lab(
    lab_rows: List[Dict[str, Any]],
    *,
    profile_id: str,
    run_id: str,
    policy_name: str,
    world_model_type: str,
    gp_ucb_beta: Optional[float],
    gp_thompson: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    step_rows: List[Dict[str, Any]] = []
    assessment_rows: List[Dict[str, Any]] = []
    prev_state: Dict[str, Dict[str, float]] = {}

    for row in lab_rows:
        if str(row.get("type") or "") != "tutor_step_6_1":
            continue

        concept_id = str(row.get("concept_id") or "")
        rubric = dict(row.get("rubric") or {}) if isinstance(row.get("rubric"), dict) else {}
        rubric_score = _maybe_float_or_none(rubric.get("score"))
        rubric_conf = _maybe_float_or_none(rubric.get("confidence"))
        missing_prereq = rubric.get("missing_prereq")

        mastery_after = _maybe_float_or_none(row.get("mastery_blended"))
        if mastery_after is None:
            mastery_after = _maybe_float_or_none(row.get("mastery_env"))
        stuck_after = _maybe_float_or_none(row.get("strategy_uncertainty"))
        focus_after = _maybe_float_or_none(row.get("focus_score"))

        state_before = dict(prev_state.get(concept_id) or {})
        state_after: Dict[str, Any] = {}
        if mastery_after is not None:
            state_after["mastery"] = float(mastery_after)
        if stuck_after is not None:
            state_after["stuck"] = float(stuck_after)
        if focus_after is not None:
            state_after["focus"] = float(focus_after)
        if rubric_score is not None:
            state_after["rubric"] = float(rubric_score)

        if concept_id:
            prev_state[concept_id] = {
                "mastery": float(mastery_after) if mastery_after is not None else float(state_before.get("mastery", 0.0)),
                "stuck": float(stuck_after) if stuck_after is not None else float(state_before.get("stuck", 0.0)),
                "focus": float(focus_after) if focus_after is not None else float(state_before.get("focus", 0.0)),
            }

        osa = dict(row.get("outer_strategy_action") or {}) if isinstance(row.get("outer_strategy_action"), dict) else {}
        osb = dict(row.get("outer_strategy_bloom") or {}) if isinstance(row.get("outer_strategy_bloom"), dict) else {}

        selected_action_name = str(row.get("action_name") or osa.get("selected_action") or "").strip()
        selected_action_id = row.get("action_id")
        action_scores = dict(osa.get("action_scores") or {}) if isinstance(osa.get("action_scores"), dict) else {}
        action_conf = _maybe_float_or_none(osa.get("confidence"))
        action_mu, action_margin = _selected_score_and_margin(action_scores, selected_action_name)
        if action_mu is None:
            action_mu = action_conf
        elif not (0.0 <= float(action_mu) <= 1.0):
            action_mu = action_conf
        action_sd = (1.0 - float(action_conf)) if action_conf is not None else None
        if action_sd is not None:
            action_sd = max(0.0, min(1.0, float(action_sd)))

        selected_bloom = str(osb.get("selected_bloom") or row.get("bloom_target") or "").strip()
        bloom_scores = dict(osb.get("scores") or {}) if isinstance(osb.get("scores"), dict) else {}
        bloom_conf = _maybe_float_or_none(osb.get("confidence"))
        bloom_mu, bloom_margin = _selected_score_and_margin(bloom_scores, selected_bloom)
        if bloom_mu is None:
            bloom_mu = bloom_conf
        elif not (0.0 <= float(bloom_mu) <= 1.0):
            bloom_mu = bloom_conf
        bloom_sd = (1.0 - float(bloom_conf)) if bloom_conf is not None else None
        if bloom_sd is not None:
            bloom_sd = max(0.0, min(1.0, float(bloom_sd)))

        reward_total = _maybe_float_or_none(row.get("reward"))
        row_ts = _maybe_float_or_none(row.get("t"))
        if row_ts is None:
            row_ts = time.time()

        reward_parts: Dict[str, Any] = {}
        if row.get("online_rubric_delta") is not None:
            reward_parts["delta_rubric"] = _maybe_float_or_none(row.get("online_rubric_delta"))
        if row.get("online_retention_delta") is not None:
            reward_parts["delta_mastery"] = _maybe_float_or_none(row.get("online_retention_delta"))

        gp_enabled = bool(row.get("gp_enabled"))
        selection_mode = None
        ucb_beta = None
        if gp_enabled:
            selection_mode = "thompson" if bool(gp_thompson) else "ucb"
            ucb_beta = _maybe_float_or_none(gp_ucb_beta)

        step = {
            "row_type": "step",
            "timestamp": float(row_ts),
            "run_id": run_id,
            "mode": "interactive_live",
            "policy_name": str(policy_name),
            "world_model_type": str(row.get("world_type") or world_model_type),
            "profile_id": str(profile_id),
            "concept_id": concept_id,
            "reward_total": reward_total,
            "learning_score": mastery_after,
            "rubric_score": rubric_score,
            "latency_sec": None,
            "bloom_target": str(row.get("bloom_target") or ""),
            "selected_action": selected_action_id,
            "selected_action_name": selected_action_name,
            "selected_action_mu": action_mu,
            "selected_action_sd": action_sd,
            "selected_bloom_mu": bloom_mu,
            "selected_bloom_sd": bloom_sd,
            "selection_mode": selection_mode,
            "ucb_beta": ucb_beta,
            "delta_gp_used": gp_enabled,
            "state_before": state_before,
            "state_after": state_after,
            "state_meta": state_after,
            "reward_parts": reward_parts,
            "missing_prereq": missing_prereq,
            "session_completed": False,
        }
        if action_margin is not None:
            step["top_action_margin"] = float(action_margin)
        if bloom_margin is not None:
            step["top_bloom_margin"] = float(bloom_margin)

        step_rows.append(step)

        if rubric_score is not None or missing_prereq is not None:
            assessment_rows.append(
                {
                    "row_type": "assessment",
                    "score": rubric_score,
                    "confidence": rubric_conf,
                    "missing_prereq": missing_prereq,
                    "bloom_level": str(row.get("bloom_target") or ""),
                }
            )

    return step_rows, assessment_rows


def _build_knowledge_payload(controller: ZeusAgentController6, env: TutorEnv61) -> Optional[Dict[str, Any]]:
    tracer = getattr(controller, "knowledge_tracer", None)
    if tracer is None:
        return None

    payload: Dict[str, Any] = {}
    try:
        payload = dict(
            tracer.payload(
                max_items=12,
                step_in_episode=int(getattr(env, "step_in_episode", 0) or 0),
                now_ts=time.time(),
            )
            or {}
        )
    except Exception:
        payload = {}

    concepts: List[Dict[str, Any]] = []
    states = getattr(tracer, "states", None)
    if isinstance(states, dict):
        for cid in sorted(states.keys()):
            st = states.get(cid)
            if st is None:
                continue
            concepts.append(
                {
                    "concept_id": str(getattr(st, "concept_id", cid)),
                    "p_mastery": _maybe_float_or_none(getattr(st, "p_mastery", None)),
                    "uncertainty": _maybe_float_or_none(getattr(st, "uncertainty", None)),
                    "forget_rate": _maybe_float_or_none(getattr(st, "forget_rate", None)),
                    "last_seen_step": _to_int(getattr(st, "last_seen_step", 0), 0),
                    "last_seen_ts": _maybe_float_or_none(getattr(st, "last_seen_ts", None)),
                    "exposures": _to_int(getattr(st, "exposures", 0), 0),
                    "assessments": _to_int(getattr(st, "assessments", 0), 0),
                    "avg_score": _maybe_float_or_none(getattr(st, "avg_score", None)),
                    "last_score": _maybe_float_or_none(getattr(st, "last_score", None)),
                }
            )
    if concepts:
        payload["concepts"] = concepts

    return payload or None


def _build_memory_payload(controller: ZeusAgentController6) -> Optional[Dict[str, Any]]:
    hip = getattr(controller, "hippocampus", None)
    par = getattr(controller, "parietal", None)

    hip_row: Dict[str, Any] = {}
    if hip is not None:
        episodes = list(getattr(hip, "episodes", []) or [])
        facts = dict(getattr(hip, "facts", {}) or {})
        fact_conf: List[float] = []
        conflict_count = 0
        for frow in facts.values():
            c = _maybe_float_or_none(getattr(frow, "confidence", None))
            if c is not None:
                fact_conf.append(c)
            conflict_count += _to_int(getattr(frow, "conflicts", 0), 0)
        avg_fact_conf = _avg(fact_conf, default=0.0) if fact_conf else None
        hip_row = {
            "episodes_count": len(episodes),
            "avg_retrieval_score": None,
            "retrieval_hit_rate": None,
            "facts_count": len(facts),
            "avg_fact_confidence": avg_fact_conf,
            "fact_conflict_count": int(conflict_count),
        }

    par_row: Dict[str, Any] = {}
    if par is not None and hasattr(par, "pad"):
        pad = getattr(par, "pad")
        hypotheses = dict(getattr(pad, "hypotheses", {}) or {})
        h_conf: List[float] = []
        for h in hypotheses.values():
            c = _maybe_float_or_none(getattr(h, "confidence", None))
            if c is not None:
                h_conf.append(c)
        avg_h_conf = _avg(h_conf, default=0.0) if h_conf else None
        par_row = {
            "key_terms_count": len(list(getattr(pad, "key_terms", []) or [])),
            "open_questions_count": len(list(getattr(pad, "open_questions", []) or [])),
            "hypotheses_count": len(hypotheses),
            "avg_hypothesis_confidence": avg_h_conf,
        }

    if not hip_row and not par_row:
        return None
    return {"row_type": "memory", "hippocampus": hip_row, "parietal": par_row}


def _build_cerebellum_row(controller: ZeusAgentController6) -> Optional[Dict[str, Any]]:
    cere = getattr(controller, "cerebellum", None)
    if cere is None:
        return None
    state = getattr(cere, "state", None)
    if state is None:
        return None

    mu = dict(getattr(state, "mu", {}) or {})
    var = dict(getattr(state, "var", {}) or {})
    n = dict(getattr(state, "n", {}) or {})
    keys = sorted(set(mu.keys()) | set(var.keys()) | set(n.keys()))

    knobs: Dict[str, Dict[str, Any]] = {}
    total_updates = 0
    for k in keys:
        nn = _to_int(n.get(k), 0)
        total_updates += int(nn)
        knobs[str(k)] = {
            "mu": _maybe_float_or_none(mu.get(k)),
            "var": _maybe_float_or_none(var.get(k)),
            "n": int(nn),
        }

    action_bias = dict(getattr(state, "action_bias", {}) or {})

    return {
        "row_type": "cerebellum",
        "knob_count": len(knobs),
        "knobs": knobs,
        "total_knob_updates": int(total_updates),
        "action_bias_count": len(action_bias),
        "action_biases": [{"action": str(k), "bias": _maybe_float_or_none(v)} for k, v in sorted(action_bias.items())],
    }


def _build_curriculum_payload(store: ProfileStore61, profile_id: str) -> Optional[Dict[str, Any]]:
    try:
        data = store.load(profile_id)
    except Exception:
        data = {}

    cur = dict(data.get("curriculum") or {}) if isinstance(data, dict) else {}
    plan = store.load_curriculum_plan(profile_id) or {}

    due_items = []
    try:
        due_items = list(get_due_items(data, limit=200) or [])
    except Exception:
        due_items = []

    blocked = list(plan.get("blocked_concepts") or plan.get("blocked") or cur.get("blocked_concepts") or [])
    blocked = [str(x).strip() for x in blocked if str(x).strip()]

    unlocked_candidates = plan.get("ordered_concepts") or plan.get("concepts") or plan.get("items") or []
    unlocked = len(list(unlocked_candidates)) if isinstance(unlocked_candidates, list) else _to_int(plan.get("unlocked_count"), 0)

    payload = {
        "row_type": "curriculum",
        "due_count": len(due_items),
        "unlocked_count": int(unlocked),
        "blocked_count": len(blocked),
        "new_concepts_added": _to_int(cur.get("new_concepts_added"), 0),
        "review_items_added": _to_int(cur.get("review_items_added"), 0),
        "mixed_assessment_insertions": _to_int(cur.get("mixed_assessment_insertions"), 0),
        "avg_readiness": _maybe_float_or_none(cur.get("avg_readiness")),
        "blocked_concepts": blocked,
    }
    return payload


def _build_trails_from_highlight(controller: ZeusAgentController6, env: TutorEnv61) -> List[Dict[str, Any]]:
    bundle = _compute_highlight_bundle(controller, env)
    if not isinstance(bundle, dict):
        return []
    trails: List[Dict[str, Any]] = []
    context_key = str(bundle.get("context_key") or "")
    ts = bundle.get("t")
    for p in list(bundle.get("paths") or []):
        if not isinstance(p, dict):
            continue
        trails.append(
            {
                "trail_type": "bloom_path",
                "sequence": list(p.get("levels") or []),
                "expected_gain": _maybe_float_or_none(p.get("expected_gain")),
                "confidence": _maybe_float_or_none(p.get("confidence")),
                "context_signature": context_key,
                "timestamp": ts,
            }
        )
    return trails


def _build_self_improvement_payload(
    lab_rows: List[Dict[str, Any]],
    trace_rows: List[Dict[str, Any]],
    controller: ZeusAgentController6,
) -> List[Dict[str, Any]]:
    dmn_jobs: List[Dict[str, Any]] = []
    for r in trace_rows:
        if not isinstance(r, dict):
            continue
        t = str(r.get("type") or "")
        if t in {"dmn_job_start", "dmn_job_stop"}:
            dmn_jobs.append({"type": t, "ts": r.get("ts")})

    gp_train_ran = False
    trail_extract_ran = False
    imagination_train_ran = False
    eval_gate_present = False
    eval_gate_passed = None
    train_loss = None
    val_loss = None
    n_train = None
    n_val = None
    swap_count = 0
    last_model_path = None

    for r in lab_rows:
        if not isinstance(r, dict):
            continue
        typ = str(r.get("type") or "")
        if typ == "self_improve_train":
            gp_train_ran = True
            rep = dict(r.get("report") or {}) if isinstance(r.get("report"), dict) else {}
            train_loss = _maybe_float_or_none(rep.get("train_loss"))
            val_loss = _maybe_float_or_none(rep.get("val_loss"))
            n_train = _to_int(rep.get("n_train"), 0)
            n_val = _to_int(rep.get("n_val"), 0)
            if rep.get("saved_path"):
                last_model_path = str(rep.get("saved_path"))
            if "ok" in rep:
                eval_gate_present = True
                eval_gate_passed = bool(rep.get("ok"))
        elif typ == "self_improve_swap":
            if r.get("model_path"):
                swap_count += 1
                last_model_path = str(r.get("model_path"))

    if last_model_path is None:
        try:
            si = getattr(controller, "self_improver", None)
            if si is not None and getattr(si, "current_model_path", None):
                last_model_path = str(getattr(si, "current_model_path"))
        except Exception:
            pass

    if not dmn_jobs and not gp_train_ran and swap_count == 0 and last_model_path is None:
        return []

    return [
        {
            "row_type": "self_improvement",
            "dmn_jobs_count": len(dmn_jobs),
            "dmn_jobs": dmn_jobs,
            "gp_train_ran": bool(gp_train_ran),
            "trail_extract_ran": bool(trail_extract_ran),
            "imagination_train_ran": bool(imagination_train_ran),
            "eval_gate_present": bool(eval_gate_present),
            "eval_gate_passed": eval_gate_passed,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "n_train": n_train,
            "n_val": n_val,
            "swap_count": int(swap_count),
            "last_model_path": last_model_path,
        }
    ]


def _auto_generate_project_metrics(
    *,
    controller: ZeusAgentController6,
    env: TutorEnv61,
    store: ProfileStore61,
    profile_id: str,
    run_id: str,
    world_model_type: str,
    policy_name: str,
    eval_summary: Optional[Dict[str, Any]],
    lab_log_path: str,
    lab_log_start_offset: int,
    trace_log_path: str,
    trace_log_start_offset: int,
) -> Dict[str, str]:
    from project_metrics_6_1 import (
        build_project_report,
        write_csv_summary,
        write_json_report,
        write_markdown_summary,
    )

    lab_rows = _read_jsonl_from_offset(lab_log_path, start_offset=lab_log_start_offset)
    trace_rows = _read_jsonl_from_offset(trace_log_path, start_offset=trace_log_start_offset)

    step_rows, assessment_rows = _extract_metrics_step_rows_from_lab(
        lab_rows,
        profile_id=profile_id,
        run_id=run_id,
        policy_name=policy_name,
        world_model_type=world_model_type,
        gp_ucb_beta=_maybe_float_or_none(getattr(controller, "gp_ucb_beta", None)),
        gp_thompson=bool(getattr(controller, "gp_thompson", False)),
    )

    knowledge_payload = _build_knowledge_payload(controller, env)
    curriculum_payload = _build_curriculum_payload(store, profile_id)
    memory_payload = _build_memory_payload(controller)
    cerebellum_row = _build_cerebellum_row(controller)
    trails = _build_trails_from_highlight(controller, env)
    self_improvement_rows = _build_self_improvement_payload(lab_rows, trace_rows, controller)

    run_rows: List[Dict[str, Any]] = list(step_rows)
    if cerebellum_row:
        run_rows.append(cerebellum_row)

    if not run_rows and not assessment_rows and not knowledge_payload and not self_improvement_rows:
        return {}

    report = build_project_report(
        run_rows=run_rows,
        eval_summary=eval_summary,
        knowledge_payload=knowledge_payload,
        trails=trails or None,
        assessments=assessment_rows or None,
        curriculum_outputs=[curriculum_payload] if curriculum_payload else None,
        memory_payloads=[memory_payload] if memory_payload else None,
        self_improvement_payloads=self_improvement_rows or None,
        mode="interactive_live",
        policy_name=policy_name,
        world_model_type=world_model_type,
        run_id=run_id,
    )

    outdir = os.path.join("eval_reports", "project_metrics")
    os.makedirs(outdir, exist_ok=True)
    return {
        "json": write_json_report(report, outdir),
        "csv": write_csv_summary(report, outdir),
        "md": write_markdown_summary(report, outdir),
    }

def main():
    global _SESSION_CLOCK_START_TS

    ap = argparse.ArgumentParser()
    ap.add_argument("--book_path", type=str, default="book.txt")
    ap.add_argument("--kg_dir", type=str, default=".")
    ap.add_argument("--llm_mode", type=str, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--init_book", action="store_true")
    ap.add_argument("--profile", type=str, default=None)
    ap.add_argument("--profiles_dir", type=str, default=os.environ.get("ZEUS_PROFILES_DIR", "profiles"))
    ap.add_argument("--world_type", type=str, default="gpssm")
    args = ap.parse_args()

    if not os.path.exists(args.book_path):
        print(ui_system(
            f"[error] book file '{args.book_path}' not found. "
            "Create it with --init_book or provide a different path via --book_path."
        ))
        if args.init_book:
            with open(args.book_path, "w", encoding="utf-8") as f:
                f.write("# Thronglet book template\n\n[concept_id]\nSummary of the concept.\n")
            print(ui_system(f"[ok] created template book at {args.book_path}"))
        return

    env_mode = (os.getenv("THRONGLET_LLM_MODE", "") or "").strip().lower()
    base_url = (os.getenv("THRONGLET_LLM_BASE_URL", "") or "").strip()
    if args.llm_mode and str(args.llm_mode).strip():
        effective_mode = str(args.llm_mode).strip().lower()
    elif env_mode in {"", "fallback"}:
        effective_mode = "openai_compat" if base_url else "auto"
        if env_mode == "fallback":
            print(ui_system(f"[llm] overriding env fallback mode -> {effective_mode}"))
    else:
        effective_mode = env_mode
    os.environ["THRONGLET_LLM_MODE"] = effective_mode
    if effective_mode == "openai_compat" and not os.getenv("THRONGLET_LLM_BASE_URL"):
        print(ui_system(
            "openai_compat selected but THRONGLET_LLM_BASE_URL is not set. "
            "For Ollama, set THRONGLET_LLM_BASE_URL=http://localhost:11434 and "
            "THRONGLET_LLM_MODEL=<model>."
        ))
    if effective_mode == "openai_compat" and not os.getenv("THRONGLET_LLM_MODEL"):
        print(ui_system(
            "openai_compat selected but THRONGLET_LLM_MODEL is not set. "
            "Current default in code is 'distilgpt2' (usually not present in Ollama). "
            "Set THRONGLET_LLM_MODEL to an installed Ollama model, e.g. dolphin3:8b."
        ))

    # -----------------
    # Layer 0: Profile selection + prior loading
    # -----------------
    store = ProfileStore61(base_dir=args.profiles_dir)
    active_profile_id = (args.profile or "").strip() or _choose_profile_interactively(store)

    curriculum = Curriculum(args.book_path)
    env = TutorEnv61(curriculum, mode="LIVE")
    kernel = ZeusKernel(
        z_dim=16,
        a_dim=8,
        dataset_size=1,
        device=args.device,
        language_model_path=None,
        sentence_model_path="sentence-transformers/all-MiniLM-L6-v2",
        local_files_only=True,
        world_type=args.world_type,
    )
    print(ui_system(f"[world] type={args.world_type} class={type(kernel.world).__name__}"))
    planner = BeamPlanner()
    kg_dir_effective = str(args.kg_dir or ".").strip() or "."
    if kg_dir_effective in {".", ".\\", "./"}:
        hive_dir = os.path.join(".", "Hive_Mind")
        if os.path.isdir(hive_dir):
            has_structured = any(
                os.path.exists(os.path.join(hive_dir, p))
                for p in ("tutor_ready.json", "kg2_curriculum_plan.json")
            )
            if has_structured:
                kg_dir_effective = hive_dir
                print(ui_system(f"[kg] auto-selected structured KG dir: {kg_dir_effective}"))
    kg_provider = FileKGProvider(base_dir=kg_dir_effective)
    controller = ZeusAgentController6(
        kernel=kernel,
        env=env,
        planner=planner,
        kg_provider=kg_provider,
        bloom_policy=choose_policy(),
        intent_builder=IntentBuilder61(),
        prompt_builder=PromptBuilder(),
        assessment_factory=AssessmentFactory(),
        grader=Grader(),
        log_path="lab_log.jsonl",
    )
    if os.environ.get("THRONGLET_SELF_IMPROVE", "1") == "1":
        try:
            from zeus_self_improver_6_1 import SelfImprover61

            controller.self_improver = SelfImprover61(
                controller=controller,
                lab_log_path=getattr(controller, "log_path", "lab_log.jsonl"),
                models_dir=os.environ.get("ZEUS_OUTCOME_MODELS_DIR", "models"),
            )
            print(ui_system("[self_improve] attached"))
        except Exception as exc:
            print(ui_system(f"[self_improve] disabled: {exc}"))
    controller.profile_store = store
    controller.profile_id = active_profile_id

    def _active_kg_dir() -> str:
        try:
            base_dir = str(getattr(getattr(controller, "kg_provider", None), "base_dir", "") or "").strip()
        except Exception:
            base_dir = ""
        return base_dir or kg_dir_effective

    def _coerce_optional_bool(value: Any) -> Optional[bool]:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str) and value.strip():
            return value.strip().lower() in {"1", "true", "on", "yes"}
        return None

    def _apply_autolearn_cfg(auto_cfg: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(auto_cfg, dict):
            return None
        enabled_opt = _coerce_optional_bool(auto_cfg.get("enabled"))
        plan_path = str(auto_cfg.get("plan_path") or "").strip()
        if plan_path and hasattr(controller, "switch_knowledge_bundle"):
            return dict(controller.switch_knowledge_bundle(plan_path, enabled=enabled_opt) or {})
        kw: Dict[str, Any] = {}
        if enabled_opt is not None:
            kw["enabled"] = enabled_opt
        if plan_path:
            kw["plan_path"] = plan_path
        if kw and hasattr(controller, "configure_autolearn"):
            return dict(controller.configure_autolearn(**kw) or {})
        return None

    try:
        gp_loaded = controller.load_gp_state(active_profile_id)
        if gp_loaded.get("loaded"):
            print(ui_system(f"[gp] loaded state: {gp_loaded.get('detail')}"))
    except Exception:
        pass

    # Load profile priors into controller
    profile_data = store.load(active_profile_id)
    controller.profile = _coerce_student_profile(profile_data.get("student_profile"), active_profile_id)
    try:
        controller.hippocampus.set_profile_id(active_profile_id)
    except Exception:
        pass
    try:
        controller.belief_set_profile_id(active_profile_id)
    except Exception:
        pass
    if profile_data.get("bloom_policy_state") and hasattr(controller.bloom_policy, "set_state"):
        try:
            controller.bloom_policy.set_state(profile_data.get("bloom_policy_state"))
        except Exception:
            pass
    try:
        cur = profile_data.get("curriculum") if isinstance(profile_data, dict) else {}
        auto = cur.get("autolearn") if isinstance(cur, dict) else {}
        _ = _apply_autolearn_cfg(auto)
        sprint_cfg = cur.get("sprint") if isinstance(cur, dict) else {}
        if isinstance(sprint_cfg, dict) and hasattr(controller, "set_sprint_mode"):
            s_enabled = sprint_cfg.get("enabled")
            s_mix = sprint_cfg.get("mix_mode")
            if isinstance(s_enabled, bool):
                controller.set_sprint_mode(bool(s_enabled), mix_mode=(str(s_mix) if s_mix is not None else None))
            elif isinstance(s_enabled, (int, float)):
                controller.set_sprint_mode(bool(s_enabled), mix_mode=(str(s_mix) if s_mix is not None else None))
            elif isinstance(s_enabled, str) and s_enabled.strip():
                controller.set_sprint_mode(s_enabled.strip().lower() in {"1", "true", "on", "yes"}, mix_mode=(str(s_mix) if s_mix is not None else None))
    except Exception:
        pass

    controller.llm = make_llm_from_env()
    controller.grader = Grader(llm=controller.llm)
    if effective_mode in {"openai_compat", "hf"}:
        if isinstance(controller.llm, NullLLM):
            print(ui_system(
                f"[error] LLM mode '{effective_mode}' did not initialize a usable backend. "
                "The session will stop instead of falling back to NullLLM."
            ))
            return
        try:
            verify_llm_backend(controller.llm)
        except Exception as exc:
            print(ui_system(
                f"[error] LLM backend healthcheck failed for mode={effective_mode}: {exc}"
            ))
            return
    print(ui_system(f"[llm] mode={effective_mode} backend={type(controller.llm).__name__}"))

    print(ui_system(
        "[Thronglet 6.1] Enter ':quit' to exit, ':concept <id>' to switch concept, ':good' or ':bad' to log feedback."
    ))
    print(ui_system(
        "Commands: :profile [name], :paths [k|save], :curve [k], :plan [n], :next, :mix, :eval [suite] [items], :gate [auto|outcome|lora|imagination], :imag on|off, :imagtrain, :imagdiag, :memstats, :memrebuild, :belief [k], :reason [k|prove <text>|solve <expr>|diag|shadow [k]|stats], :hub [chars], :autonomy [chars], :rpolicy [chars|transfer [k]], :strategy [chars|debug on|off|status], :sprint [on|off|status|mix golden|fixed], :progress [profile] [k], :eta [profile] [k], :benchmark [profile] [k] [save], :ktrace [k], :autolearn [on|off|status|reload|path <file>], :autocoach [on|off|status], :hybrid, :kgcheck, :rag [status|ingest <path>|query <text>|debug on|off|reset], :due [k|quiz], :stats, :chat, :tutor, :concepts, :concept <id>, :diagnostic, :rest [minutes], :resume"
    ))
    print(ui_system("Tools: /web <query>, /read <path>, /write <path> ::: <content>, /append <path> ::: <content>, /ls [path]"))
    print(ui_system(f"[profile] active={active_profile_id} (dir={args.profiles_dir})"))
    try:
        wb = int(getattr(getattr(controller, "dmn", None), "focus").work_block_sec)
        session_cap = int(getattr(getattr(controller, "dmn", None), "focus").session_limit_sec)
    except Exception:
        wb = 60 * 60
        session_cap = wb
    print(ui_system(f"[session] clock=on max={max(1, session_cap // 60)}m break_if=tired_only"))
    try:
        if hasattr(controller, "sprint_status"):
            st = controller.sprint_status()
            if bool(st.get("enabled")):
                print(
                    ui_system(
                        f"[sprint] enabled=True mix={st.get('mix_mode')} "
                        f"gate=m>={float(st.get('mastery_threshold') or 0.0):.2f},u<={float(st.get('uncertainty_threshold') or 1.0):.2f},recall>={int(st.get('recall_streak_required') or 0)}"
                    )
                )
    except Exception:
        pass
    if os.environ.get("THRONGLET_KG_CHECK", "1") == "1":
        try:
            report = run_kg_healthcheck(_active_kg_dir())
            if not report.get("ok"):
                print(ui_system(f"[kgcheck] warnings: {report.get('warnings') or report.get('missing_files')}"))
        except Exception:
            pass

    last_out: Optional[Dict[str, Any]] = None
    mixed_assessment: Optional[Dict[str, Any]] = None
    chat_mode = False
    step_counter = 0
    SAVE_EVERY = int(os.environ.get("ZEUS_PROFILE_SAVE_EVERY", "8"))
    session_start_ts = time.time()
    _SESSION_CLOCK_START_TS = session_start_ts
    safe_profile = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in str(active_profile_id)) or "default"
    session_run_id = f"kg61_{safe_profile}_{int(session_start_ts)}"
    strategy_turn_debug = os.environ.get("ZEUS_STRATEGY_TURN_DEBUG", "0") == "1"
    last_eval_summary: Optional[Dict[str, Any]] = None
    auto_coach_enabled = os.environ.get("ZEUS_AUTOCOACH", "0") == "1"
    tutor_auto_bootstrap_enabled = os.environ.get("ZEUS_TUTOR_AUTOLEARN_GOLDEN", "1") == "1"
    auto_coach_cfg: Dict[str, Any] = {
        "checkpoint_every": max(2, int(os.environ.get("ZEUS_AUTOCOACH_CHECKPOINT_EVERY", "4"))),
        "due_every": max(3, int(os.environ.get("ZEUS_AUTOCOACH_DUE_EVERY", "8"))),
        "mastery_gate": max(0.50, min(0.99, float(os.environ.get("ZEUS_AUTOCOACH_MASTERY_GATE", "0.85")))),
        "uncertainty_gate": max(0.05, min(0.80, float(os.environ.get("ZEUS_AUTOCOACH_UNCERTAINTY_GATE", "0.30")))),
        "min_turns_per_concept": max(2, int(os.environ.get("ZEUS_AUTOCOACH_MIN_TURNS_PER_CONCEPT", "8"))),
        "auto_resume": os.environ.get("ZEUS_AUTOCOACH_AUTO_RESUME", "1") == "1",
        "diagnostic_on_switch": os.environ.get("ZEUS_AUTOCOACH_DIAG_ON_SWITCH", "1") == "1",
    }
    auto_coach_verbose_ui = os.environ.get("ZEUS_AUTOCOACH_VERBOSE_UI", "0") == "1"
    auto_coach_state: Dict[str, Any] = {
        "current_concept_id": str(getattr(env, "current_concept_id", "") or ""),
        "concept_start_turn": 0,
        "last_checkpoint_turn": 0,
        "last_due_turn": 0,
        "diagnostic_armed": False,
        "last_explain_turn": 0,
        "last_assessment_turn": -10_000,
    }
    lyssa_enabled = os.environ.get("ZEUS_LYSSA_AUTOSTART", "1") == "1"
    lyssa_camera = _to_int(os.environ.get("ZEUS_LYSSA_CAMERA", "0"), 0)
    lyssa_view = os.environ.get("ZEUS_LYSSA_VIEW", "1") == "1"
    lyssa_verbose_ui = os.environ.get("ZEUS_LYSSA_VERBOSE_UI", "0") == "1"
    lyssa_script_candidates = [
        os.path.join(os.path.dirname(__file__), "lyssa_6_1.py"),
        os.path.join(os.path.dirname(__file__), "legacy code", "lyssa_6_1.py"),
    ]
    lyssa_script = next((p for p in lyssa_script_candidates if os.path.exists(p)), lyssa_script_candidates[0])
    lyssa_proc: Optional[subprocess.Popen[str]] = None
    lyssa_reader_thread: Optional[threading.Thread] = None
    lyssa_signal_state: Dict[str, Any] = {
        "clarity_turns": 0,
        "easy_turns": 0,
        "pending_counts": {},
    }

    lab_log_path = str(getattr(controller, "log_path", "lab_log.jsonl"))
    lab_log_start_offset = _file_end_offset(lab_log_path)
    trace_log_path = store.trace_path(active_profile_id)
    trace_log_start_offset = _file_end_offset(trace_log_path)

    def _apply_lyssa_signal(payload: Dict[str, Any]) -> None:
        kind = str(payload.get("signal_kind") or "").strip().lower()
        source = str(payload.get("source_emotion") or "").strip().lower()
        strength = _to_float(payload.get("strength"), 0.0)
        if not kind:
            return

        # Lightweight bridge: turn LYSSA affect signals into tutor steering hints.
        if kind == "positive_signal":
            controller.last_human_feedback = 1.0
        elif kind == "need_clarity":
            lyssa_signal_state["clarity_turns"] = max(2, int(lyssa_signal_state.get("clarity_turns") or 0))
        elif kind == "need_easier_session":
            lyssa_signal_state["clarity_turns"] = max(3, int(lyssa_signal_state.get("clarity_turns") or 0))
            lyssa_signal_state["easy_turns"] = max(3, int(lyssa_signal_state.get("easy_turns") or 0))
            try:
                concept_id = str(getattr(env, "current_concept_id", "") or "").strip()
                if concept_id:
                    bs = controller._bloom_state(concept_id)
                    bs.stuck = max(2, int(getattr(bs, "stuck", 0) or 0))
            except Exception:
                pass
            controller.last_human_feedback = 0.0

        pending = lyssa_signal_state.setdefault("pending_counts", {})
        pending[kind] = int(pending.get(kind, 0)) + 1

        try:
            ev = {
                "t": now_ts,
                "type": "lyssa_signal",
                "signal_kind": kind,
                "source_emotion": source,
                "strength": strength,
                "profile_id": active_profile_id,
                "concept_id": str(getattr(env, "current_concept_id", "") or ""),
            }
            with open(controller.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _lyssa_reader_loop() -> None:
        local_proc = lyssa_proc
        if local_proc is None or local_proc.stdout is None:
            return
        try:
            for raw in local_proc.stdout:
                line = str(raw or "").strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except Exception:
                    continue
                if isinstance(payload, dict) and payload.get("signal_kind"):
                    _apply_lyssa_signal(payload)
        except Exception:
            pass

    def _flush_lyssa_ui_events() -> None:
        if not lyssa_verbose_ui:
            lyssa_signal_state["pending_counts"] = {}
            return
        pending = dict(lyssa_signal_state.get("pending_counts") or {})
        if not pending:
            return
        parts = [f"{k} x{int(v)}" for k, v in sorted(pending.items())]
        print(ui_system(f"[lyssa] recent signals: {', '.join(parts)}"))
        lyssa_signal_state["pending_counts"] = {}

    def _start_lyssa_bridge() -> None:
        nonlocal lyssa_proc, lyssa_reader_thread
        if not lyssa_enabled:
            return
        if lyssa_proc is not None and lyssa_proc.poll() is None:
            return
        if not os.path.exists(lyssa_script):
            print(ui_system(f"[lyssa] missing script. checked: {lyssa_script_candidates}"))
            return
        cmd = [sys.executable, "-u", lyssa_script, "--camera", str(lyssa_camera)]
        if not lyssa_view:
            cmd.append("--no-view")
        try:
            lyssa_proc = subprocess.Popen(
                cmd,
                cwd=os.path.dirname(lyssa_script) or ".",
                env=dict(os.environ, PYTHONUNBUFFERED="1"),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            lyssa_reader_thread = threading.Thread(target=_lyssa_reader_loop, daemon=True)
            lyssa_reader_thread.start()
            print(ui_system(f"[lyssa] started (camera={lyssa_camera}, view={'on' if lyssa_view else 'off'})"))
        except Exception as exc:
            lyssa_proc = None
            lyssa_reader_thread = None
            print(ui_system(f"[lyssa] failed to start: {exc}"))

    def _stop_lyssa_bridge() -> None:
        nonlocal lyssa_proc, lyssa_reader_thread
        p = lyssa_proc
        lyssa_proc = None
        lyssa_reader_thread = None
        if p is None:
            return
        try:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=2.0)
                except Exception:
                    p.kill()
                    p.wait(timeout=2.0)
        except Exception:
            pass

    def _persist_autolearn_cfg(*, enabled: Optional[bool] = None, plan_path: Optional[str] = None) -> None:
        try:
            data = store.load(active_profile_id)
            cur = dict(data.get("curriculum") or {})
            auto = dict(cur.get("autolearn") or {})
            if enabled is not None:
                auto["enabled"] = bool(enabled)
            if isinstance(plan_path, str) and plan_path.strip():
                auto["plan_path"] = plan_path.strip()
            cur["autolearn"] = auto
            data["curriculum"] = cur
            with open(store.profile_path(active_profile_id), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _persist_sprint_cfg(*, enabled: Optional[bool] = None, mix_mode: Optional[str] = None) -> None:
        try:
            data = store.load(active_profile_id)
            cur = dict(data.get("curriculum") or {})
            sprint = dict(cur.get("sprint") or {})
            if enabled is not None:
                sprint["enabled"] = bool(enabled)
            if isinstance(mix_mode, str) and mix_mode.strip():
                sprint["mix_mode"] = mix_mode.strip().lower()
            cur["sprint"] = sprint
            data["curriculum"] = cur
            with open(store.profile_path(active_profile_id), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _ensure_tutor_learning_defaults(reason: str, *, quiet_if_no_change: bool = True) -> None:
        """
        Keep tutoring defaults aligned to the requested fast-learning regime:
        autolearn ON + sprint ON with golden mix mode.
        """
        if not bool(tutor_auto_bootstrap_enabled):
            return
        changed: List[str] = []
        autolearn_enabled_now: Optional[bool] = None
        sprint_enabled_now: Optional[bool] = None
        sprint_mix_now: str = ""
        try:
            if hasattr(controller, "autolearn_status"):
                st = dict(controller.autolearn_status() or {})
                autolearn_enabled_now = bool(st.get("enabled"))
            if hasattr(controller, "configure_autolearn") and autolearn_enabled_now is not True:
                st = dict(controller.configure_autolearn(enabled=True) or {})
                autolearn_enabled_now = bool(st.get("enabled"))
                changed.append("autolearn=on")
            _persist_autolearn_cfg(enabled=True)
        except Exception:
            pass
        try:
            if hasattr(controller, "sprint_status"):
                st = dict(controller.sprint_status() or {})
                sprint_enabled_now = bool(st.get("enabled"))
                sprint_mix_now = str(st.get("mix_mode") or "").strip().lower()
            if hasattr(controller, "set_sprint_mode") and (sprint_enabled_now is not True or sprint_mix_now != "golden"):
                st = dict(controller.set_sprint_mode(True, mix_mode="golden") or {})
                sprint_enabled_now = bool(st.get("enabled"))
                sprint_mix_now = str(st.get("mix_mode") or "").strip().lower()
                changed.append("sprint=on(golden)")
            _persist_sprint_cfg(enabled=True, mix_mode="golden")
        except Exception:
            pass
        if changed or (not quiet_if_no_change):
            change_txt = ", ".join(changed) if changed else "already_set"
            print(ui_system(f"[tutor] defaults({reason}): {change_txt}"))

    def _switch_profile(new_id: str) -> None:
        nonlocal active_profile_id, profile_data

        # Save current profile before switching
        _persist_profile_snapshot(store, active_profile_id, controller, env, reason="switch")

        active_profile_id = str(new_id).strip() or "default"
        profile_data = store.load(active_profile_id)
        controller.profile = _coerce_student_profile(profile_data.get("student_profile"), active_profile_id)
        controller.profile_id = active_profile_id
        try:
            controller.hippocampus.set_profile_id(active_profile_id)
        except Exception:
            pass
        try:
            controller.belief_set_profile_id(active_profile_id)
        except Exception:
            pass
        if profile_data.get("bloom_policy_state") and hasattr(controller.bloom_policy, "set_state"):
            try:
                controller.bloom_policy.set_state(profile_data.get("bloom_policy_state"))
            except Exception:
                pass
        try:
            cur = profile_data.get("curriculum") if isinstance(profile_data, dict) else {}
            auto = cur.get("autolearn") if isinstance(cur, dict) else {}
            _ = _apply_autolearn_cfg(auto)
            sprint_cfg = cur.get("sprint") if isinstance(cur, dict) else {}
            if isinstance(sprint_cfg, dict) and hasattr(controller, "set_sprint_mode"):
                s_enabled = sprint_cfg.get("enabled")
                s_mix = sprint_cfg.get("mix_mode")
                if isinstance(s_enabled, bool):
                    controller.set_sprint_mode(bool(s_enabled), mix_mode=(str(s_mix) if s_mix is not None else None))
                elif isinstance(s_enabled, (int, float)):
                    controller.set_sprint_mode(bool(s_enabled), mix_mode=(str(s_mix) if s_mix is not None else None))
                elif isinstance(s_enabled, str) and s_enabled.strip():
                    controller.set_sprint_mode(s_enabled.strip().lower() in {"1", "true", "on", "yes"}, mix_mode=(str(s_mix) if s_mix is not None else None))
        except Exception:
            pass
        print(ui_system(f"[profile] active={active_profile_id}"))
        auto_coach_state["current_concept_id"] = str(getattr(env, "current_concept_id", "") or "")
        auto_coach_state["concept_start_turn"] = int(step_counter)
        auto_coach_state["diagnostic_armed"] = False
        if not chat_mode:
            _ensure_tutor_learning_defaults("profile_switch")

    def _autocoach_status_line() -> str:
        cur = str(getattr(env, "current_concept_id", "") or "")
        gate = float(auto_coach_cfg.get("mastery_gate") or 0.85)
        mastery_env = _to_float(getattr(env, "mastery_snapshot", {}).get(cur, 0.0), 0.0)
        bloom_txt = "unknown"
        kt_mastery = mastery_env
        kt_uncertainty = 0.50
        try:
            bs = controller._bloom_state(cur)
            bloom_txt = str(getattr(getattr(bs, "current", None), "value", "unknown") or "unknown")
        except Exception:
            bloom_txt = "unknown"
        try:
            tracer = getattr(controller, "knowledge_tracer", None)
            if tracer is not None and cur:
                step_now = int(getattr(env, "step_in_episode", 0) or 0)
                st = dict(tracer.concept_state(concept_id=cur, step_in_episode=step_now) or {})
                kt_mastery = _to_float(st.get("p_mastery"), mastery_env)
                kt_uncertainty = _to_float(st.get("uncertainty"), 0.50)
        except Exception:
            pass
        mastery = 0.60 * mastery_env + 0.40 * kt_mastery
        return (
            f"[autocoach] enabled={bool(auto_coach_enabled)} concept={cur} "
            f"mastery={mastery:.2f}/{gate:.2f} "
            f"bloom={bloom_txt} kt={kt_mastery:.2f}±{kt_uncertainty:.2f} "
            f"ckpt_every={int(auto_coach_cfg.get('checkpoint_every') or 4)} "
            f"due_every={int(auto_coach_cfg.get('due_every') or 8)}"
        )

    def _autocoach_event(text: str, *, always: bool = False) -> None:
        if always or auto_coach_verbose_ui:
            print(ui_system(text))

    def _autocoach_kt_metrics(concept_id: str) -> Tuple[float, float]:
        cid = str(concept_id or "").strip()
        mastery_env = _to_float(getattr(env, "mastery_snapshot", {}).get(cid, 0.0), 0.0)
        kt_mastery = mastery_env
        kt_uncertainty = 0.50
        try:
            tracer = getattr(controller, "knowledge_tracer", None)
            if tracer is not None and cid:
                step_now = int(getattr(env, "step_in_episode", 0) or 0)
                st = dict(tracer.concept_state(concept_id=cid, step_in_episode=step_now) or {})
                kt_mastery = _to_float(st.get("p_mastery"), mastery_env)
                kt_uncertainty = _to_float(st.get("uncertainty"), 0.50)
        except Exception:
            pass
        return float(kt_mastery), float(kt_uncertainty)

    def _autocoach_select_bloom_target(concept_id: str) -> Tuple[BloomLevel, float, float]:
        cid = str(concept_id or "").strip()
        order = [
            BloomLevel.REMEMBER,
            BloomLevel.UNDERSTAND,
            BloomLevel.APPLY,
            BloomLevel.ANALYZE,
            BloomLevel.EVALUATE,
            BloomLevel.CREATE,
        ]
        idx_map = {b: i for i, b in enumerate(order)}
        cur_level = BloomLevel.UNDERSTAND
        stuck = 0
        try:
            bs = controller._bloom_state(cid)
            cur_level = getattr(bs, "current", None) or BloomLevel.UNDERSTAND
            stuck = int(getattr(bs, "stuck", 0) or 0)
        except Exception:
            cur_level = BloomLevel.UNDERSTAND
            stuck = 0
        kt_mastery, kt_uncertainty = _autocoach_kt_metrics(cid)

        if kt_mastery < 0.35 or kt_uncertainty > 0.55:
            target = BloomLevel.REMEMBER
        elif kt_mastery < 0.55 or kt_uncertainty > 0.45:
            target = BloomLevel.UNDERSTAND
        elif kt_mastery < 0.72 or kt_uncertainty > 0.35:
            target = BloomLevel.APPLY
        elif kt_mastery < 0.84:
            target = BloomLevel.ANALYZE
        else:
            target = BloomLevel.EVALUATE

        cur_i = int(idx_map.get(cur_level, idx_map[BloomLevel.UNDERSTAND]))
        tgt_i = int(idx_map.get(target, idx_map[BloomLevel.UNDERSTAND]))

        if stuck >= 2:
            nxt_i = max(0, cur_i - 1)
        elif tgt_i > cur_i:
            nxt_i = min(cur_i + 1, tgt_i)
        elif tgt_i < cur_i:
            nxt_i = max(cur_i - 1, tgt_i)
        else:
            nxt_i = cur_i
        return order[nxt_i], float(kt_mastery), float(kt_uncertainty)

    def _autocoach_concept_label(concept_id: str) -> str:
        cid = str(concept_id or "").strip()
        if not cid:
            return "this concept"
        try:
            kg_ctx = controller.kg_provider.get_context(
                concept_id=cid,
                bloom_target=BloomLevel.REMEMBER,
                student_profile=getattr(controller, "profile", None),
                last_student_text="",
                k_evidence=1,
                k_prereqs=1,
                k_neighbors=1,
            )
            label = str(getattr(kg_ctx, "concept_title", "") or "").strip()
            if label:
                return label
        except Exception:
            pass
        try:
            concept = env.curriculum.get_concept(cid)
            label = str(getattr(concept, "title", "") or "").strip() if concept is not None else ""
            if label:
                return label
        except Exception:
            pass
        return cid

    def _autocoach_soft_diagnostic_message(raw_msg: str, reason: str, concept_id: str) -> str:
        body = str(raw_msg or "").strip()
        body = re.sub(r"^Diagnostic probe\s*\(answer briefly\):\s*", "", body, flags=re.I)
        body = re.sub(r"^\(Diagnostic\)\s*", "", body, flags=re.I)
        label = _autocoach_concept_label(concept_id)
        lead = {
            "startup": f"We'll start with a quick baseline on {label} so I can tune the lesson to your level.",
            "enabled": f"I'll take over the tutoring flow now. First, a quick baseline on {label}.",
            "session start": f"Before we continue, give me a quick baseline on {label}.",
            "concept switch": f"We're moving to {label}. First I want a quick read on your current level.",
            "mastery gate": f"Good. You cleared the last concept. Let's calibrate {label} quickly before we push on.",
        }.get(str(reason or "").strip().lower(), f"Quick baseline on {label}:")
        if not body:
            return lead
        return (lead + "\n" + body).strip()

    def _autocoach_soft_checkpoint_message(prompt: str, reason: str, concept_id: str) -> str:
        body = str(prompt or "").strip()
        label = _autocoach_concept_label(concept_id)
        lead = {
            "cadence": f"Quick check so I can see whether {label} is locked in:",
            "enabled": f"Let's do one quick check on {label}:",
        }.get(str(reason or "").strip().lower(), f"Quick check on {label}:")
        return (lead + ("\n" + body if body else "")).strip()

    def _autocoach_arm_diagnostic(reason: str) -> bool:
        nonlocal last_out
        if not auto_coach_enabled or chat_mode:
            return False
        if controller.pending_spec is not None:
            return False
        concept_id = str(getattr(env, "current_concept_id", "") or "").strip()
        if not concept_id:
            return False
        try:
            msg = controller.start_concept_diagnostic(concept_id)
        except Exception:
            return False
        auto_coach_state["diagnostic_armed"] = True
        auto_coach_state["last_checkpoint_turn"] = int(step_counter)
        pretty = _autocoach_soft_diagnostic_message(msg, reason, concept_id)
        _autocoach_event(f"[autocoach] {reason}: diagnostic armed for {concept_id}")
        print(ui_tutor(pretty))
        last_out = {"tutor_message": pretty}
        return True

    def _autocoach_arm_checkpoint(reason: str) -> bool:
        nonlocal last_out
        if not auto_coach_enabled or chat_mode:
            return False
        if controller.pending_spec is not None:
            return False
        concept_id = str(getattr(env, "current_concept_id", "") or "").strip()
        if not concept_id:
            return False
        bloom_target, kt_mastery, kt_uncertainty = _autocoach_select_bloom_target(concept_id)
        try:
            kg_ctx = controller.kg_provider.get_context(
                concept_id=concept_id,
                bloom_target=bloom_target,
                student_profile=getattr(controller, "profile", None),
                last_student_text="",
                k_evidence=3,
                k_prereqs=2,
                k_neighbors=3,
            )
            kg_ctx = controller.thalamus.gate_kg(kg_ctx, "")
            spec = controller.assessment_factory.make_spec(concept_id, bloom_target, kg_ctx)
        except Exception:
            spec = None
        if spec is None:
            return False
        controller.pending_spec = spec
        auto_coach_state["last_checkpoint_turn"] = int(step_counter)
        prompt = str(getattr(spec, "prompt_to_student", "") or "").strip()
        msg = _autocoach_soft_checkpoint_message(prompt, reason, concept_id) if prompt else "Quick checkpoint."
        msg = (
            f"{msg}\n"
            f"Bloom target: {str(getattr(bloom_target, 'value', 'understand'))} "
            f"(KT mastery={kt_mastery:.2f}, uncertainty={kt_uncertainty:.2f})"
        ).strip()
        _autocoach_event(
            f"[autocoach] {reason}: checkpoint armed ({concept_id}) "
            f"bloom={str(getattr(bloom_target, 'value', 'understand'))} "
            f"kt={kt_mastery:.2f}±{kt_uncertainty:.2f}"
        )
        print(ui_tutor(msg))
        last_out = {"tutor_message": msg}
        return True

    def _autocoach_due_reminder() -> None:
        if not auto_coach_enabled:
            return
        auto_coach_state["last_due_turn"] = int(step_counter)
        try:
            data = store.load(active_profile_id)
            due = get_due_items(data, limit=3)
        except Exception:
            due = []
        if not due:
            return
        print(ui_system(f"[autocoach] due review queue: {len(due)} items"))
        for item in due[:2]:
            cid = str(item.get("concept_id") or "")
            q = str(item.get("question") or "").strip()
            if len(q) > 120:
                q = q[:120].rstrip() + "..."
            print(ui_system(f"  - {cid}: {q}"))

    def _autocoach_enable(*, startup: bool = False) -> None:
        nonlocal auto_coach_enabled, chat_mode
        auto_coach_enabled = True
        chat_mode = False
        auto_coach_state["current_concept_id"] = str(getattr(env, "current_concept_id", "") or "")
        auto_coach_state["concept_start_turn"] = int(step_counter)
        auto_coach_state["diagnostic_armed"] = False
        try:
            if hasattr(controller, "configure_autolearn"):
                controller.configure_autolearn(enabled=True)
            _persist_autolearn_cfg(enabled=True)
        except Exception:
            pass
        try:
            if hasattr(controller, "set_sprint_mode"):
                controller.set_sprint_mode(True, mix_mode="golden")
            _persist_sprint_cfg(enabled=True, mix_mode="golden")
        except Exception:
            pass
        if not startup:
            print(ui_system(_autocoach_status_line()))
        _autocoach_arm_diagnostic("startup" if startup else "enabled")

    def _autocoach_disable() -> None:
        nonlocal auto_coach_enabled
        auto_coach_enabled = False
        print(ui_system("[autocoach] disabled"))

    def _autocoach_after_turn(out: Dict[str, Any]) -> None:
        if not auto_coach_enabled or chat_mode:
            return
        dbg = dict(out.get("debug") or {})
        rub = dict(dbg.get("rubric") or {}) if isinstance(dbg.get("rubric"), dict) else {}
        if rub.get("score") is not None:
            auto_coach_state["last_assessment_turn"] = int(step_counter)
        if bool(dbg.get("force_explain")):
            auto_coach_state["last_explain_turn"] = int(step_counter)
            auto_coach_state["last_checkpoint_turn"] = int(step_counter)
            return
        if (
            bool(getattr(controller, "in_rest_mode", False))
            and bool(auto_coach_cfg.get("auto_resume"))
            and str(getattr(controller, "rest_reason", "") or "") == "tired"
        ):
            controller.in_rest_mode = False
            controller.rest_reason = ""
            try:
                controller.dmn.focus.last_break_ts = time.time()
            except Exception:
                pass
            try:
                controller._pending_recap = True
            except Exception:
                pass
            print(ui_system("[autocoach] auto-resume after rest"))
        current_concept = str(getattr(env, "current_concept_id", "") or "")
        if current_concept != str(auto_coach_state.get("current_concept_id") or ""):
            auto_coach_state["current_concept_id"] = current_concept
            auto_coach_state["concept_start_turn"] = int(step_counter)
            auto_coach_state["diagnostic_armed"] = False
            if bool(auto_coach_cfg.get("diagnostic_on_switch")):
                _autocoach_arm_diagnostic("concept switch")
            return
        if (not bool(auto_coach_state.get("diagnostic_armed"))) and controller.pending_spec is None:
            _autocoach_arm_diagnostic("session start")
            return
        kt_mastery_now, kt_unc_now = _autocoach_kt_metrics(current_concept)
        ckpt_every = int(auto_coach_cfg.get("checkpoint_every") or 4)
        if kt_unc_now >= 0.45:
            ckpt_every = max(2, ckpt_every - 1)
        elif kt_unc_now <= 0.20:
            ckpt_every = ckpt_every + 2
        last_assessment_turn = int(auto_coach_state.get("last_assessment_turn") or -10_000)
        recent_assessment = (int(step_counter) - last_assessment_turn) <= 1
        if (
            controller.pending_spec is None
            and (not recent_assessment)
            and (int(step_counter) - int(auto_coach_state.get("last_checkpoint_turn") or 0) >= ckpt_every)
        ):
            _autocoach_arm_checkpoint("cadence")
        due_every = int(auto_coach_cfg.get("due_every") or 8)
        if int(step_counter) - int(auto_coach_state.get("last_due_turn") or 0) >= due_every:
            _autocoach_due_reminder()
        gate = float(auto_coach_cfg.get("mastery_gate") or 0.85)
        unc_gate = float(auto_coach_cfg.get("uncertainty_gate") or 0.30)
        min_turns = int(auto_coach_cfg.get("min_turns_per_concept") or 8)
        mastery_env_now = _to_float(getattr(env, "mastery_snapshot", {}).get(current_concept, 0.0), 0.0)
        mastery_now = 0.60 * mastery_env_now + 0.40 * kt_mastery_now
        if (
            mastery_now >= gate
            and kt_unc_now <= unc_gate
            and int(step_counter) - int(auto_coach_state.get("concept_start_turn") or 0) >= min_turns
            and controller.pending_spec is None
        ):
            try:
                next_cid = env.curriculum.next_concept(current_concept, getattr(env, "mastery_snapshot", {}) or {})
            except Exception:
                next_cid = None
            if next_cid and str(next_cid) != current_concept:
                env.reset(concept_id=str(next_cid))
                auto_coach_state["current_concept_id"] = str(next_cid)
                auto_coach_state["concept_start_turn"] = int(step_counter)
                auto_coach_state["diagnostic_armed"] = False
                print(
                    ui_system(
                        f"[autocoach] mastery gate hit ({current_concept}={mastery_now:.2f}, unc={kt_unc_now:.2f}) "
                        f"-> next concept {next_cid}"
                    )
                )
                _autocoach_arm_diagnostic("mastery gate")

    if not chat_mode:
        _ensure_tutor_learning_defaults("startup")

    if auto_coach_enabled:
        _autocoach_enable(startup=True)
    _start_lyssa_bridge()

    def _student_prompt_line() -> str:
        _flush_lyssa_ui_events()
        in_rest = bool(getattr(controller, "in_rest_mode", False))
        phase = "REST" if in_rest else "WORK"
        focus_val = None
        need_break = False
        session_max_reached = False
        try:
            fr = dict(getattr(controller, "last_focus_report", {}) or {})
            if fr.get("focus_score") is not None:
                focus_val = float(fr.get("focus_score"))
            need_break = bool(fr.get("need_break"))
            session_max_reached = bool(fr.get("session_max_reached"))
        except Exception:
            focus_val = None
            need_break = False
            session_max_reached = False
        focus_text = f" f={focus_val:.2f}" if focus_val is not None else ""
        due_text = ""
        if session_max_reached and not in_rest:
            due_text = " limit!"
        elif need_break and not in_rest:
            due_text = " break!"
        auto = " AUTO" if auto_coach_enabled else ""
        return ui_student(f"[{phase}{focus_text}{due_text}{auto}] ")

    while True:
        try:
            line = input(_student_prompt_line()).strip()
        except (EOFError, KeyboardInterrupt):
            print(ui_system("[bye]"))
            break
        if not line:
            continue

        if mixed_assessment and (not line.startswith(":")) and (not line.startswith("/")) and (not chat_mode):
            results = []
            for item in mixed_assessment.get("items", []):
                spec = item.get("spec")
                kg_ctx = item.get("kg_ctx")
                if spec is None or kg_ctx is None:
                    continue
                res = controller.grader.grade(line, spec, kg_ctx)
                results.append((item.get("concept_id"), res))
            if results:
                avg = sum(r.score for _cid, r in results) / max(1, len(results))
                print(ui_system(f"[mix] avg_score={avg:.3f} across {len(results)} concepts"))
                for cid, r in results:
                    print(ui_system(f"  - {cid}: score={r.score:.3f} missing_prereq={r.missing_prereq}"))
            mixed_assessment = None
            continue

        if line.startswith("/"):
            cmd = line.split()[0]
            body = line[len(cmd):].strip()
            calls = []
            if cmd == "/web":
                calls = [ToolCall("web.search", {"query": body, "k": 5})]
            elif cmd == "/read":
                calls = [ToolCall("file.read", {"path": body})]
            elif cmd == "/write":
                if ":::" in body:
                    path, content = body.split(":::", 1)
                else:
                    parts = body.split(None, 1)
                    path, content = (parts[0], parts[1] if len(parts) > 1 else "")
                calls = [ToolCall("file.write", {"path": path.strip(), "content": content.strip()})]
            elif cmd == "/append":
                if ":::" in body:
                    path, content = body.split(":::", 1)
                else:
                    parts = body.split(None, 1)
                    path, content = (parts[0], parts[1] if len(parts) > 1 else "")
                calls = [ToolCall("file.append", {"path": path.strip(), "content": content.strip()})]
            elif cmd == "/ls":
                calls = [ToolCall("file.ls", {"path": body or "."})]
            if calls:
                results, logs = controller.tool_agent.execute(calls)
                controller._log_tool_calls(logs)
                if results:
                    msg = results[0].output_text if results[0].ok else results[0].error
                    print(ui_tutor(msg or ""))
                continue

        if line.startswith(":"):
            parts = line.split()
            cmd = parts[0].lower()

            if cmd in {":quit", ":q", ":exit"}:
                break

            if cmd == ":profile":
                if len(parts) >= 2:
                    # Accept both documented form ":profile [name]" and plain ":profile name".
                    arg = line[len(parts[0]) :].strip()
                    if arg.startswith("[") and arg.endswith("]") and len(arg) >= 2:
                        arg = arg[1:-1].strip()
                    arg = arg.strip().strip("\"'")
                    if arg.isdigit():
                        profiles = store.list_profiles()
                        idx = int(arg)
                        if 1 <= idx <= len(profiles):
                            arg = profiles[idx - 1]
                    _switch_profile(arg or active_profile_id)
                else:
                    _switch_profile(_choose_profile_interactively(store, suggested=active_profile_id))
                continue

            if cmd in {":concepts", ":concept", ":concepts?", ":concept?"} and (
                len(parts) == 1 or parts[0] == ":concept?"
            ):
                concepts = []
                if hasattr(kg_provider, "list_concepts"):
                    concepts = kg_provider.list_concepts()
                if concepts:
                    show = concepts[:50]
                    print(ui_system(f"[concepts] {len(concepts)} available; showing first {len(show)}:"))
                    print(", ".join(show))
                else:
                    print(ui_system("[concepts] none found (tutor_ready.json missing or empty)"))
                continue

            if cmd == ":concept" and len(parts) >= 2:
                env.reset(concept_id=parts[1])
                if hasattr(kg_provider, "list_concepts"):
                    avail = set(kg_provider.list_concepts() or [])
                    if avail and parts[1] not in avail:
                        print(ui_system("[error] unknown concept. Try :concepts"))
                        continue
                print(ui_system(f"[ok] switched to {parts[1]}"))
                msg = controller.start_concept_diagnostic(parts[1])
                print(ui_tutor(msg))
                last_out = {"tutor_message": msg}
                auto_coach_state["current_concept_id"] = str(parts[1])
                auto_coach_state["concept_start_turn"] = int(step_counter)
                auto_coach_state["diagnostic_armed"] = True
                auto_coach_state["last_checkpoint_turn"] = int(step_counter)
                continue

            if cmd in {":diagnostic", ":diagnose"}:
                concept_id = env.current_concept_id
                msg = controller.start_concept_diagnostic(concept_id)
                print(ui_tutor(msg))
                last_out = {"tutor_message": msg}
                auto_coach_state["diagnostic_armed"] = True
                auto_coach_state["last_checkpoint_turn"] = int(step_counter)
                continue

            if cmd == ":stats":
                print(ui_system(f"[stats] concept={env.current_concept_id} mastery={env.mastery_snapshot}"))
                continue

            if cmd == ":paths":
                k = 5
                if len(parts) >= 2 and parts[1].isdigit():
                    k = int(parts[1])
                data = store.load(active_profile_id)
                trails = [t for t in (data.get("highlighted_trails") or []) if t.get("concept_id") == env.current_concept_id]
                if trails:
                    show = trails[-k:]
                    print(ui_system(f"[paths] GP highlighted trails (showing {len(show)}):"))
                    for t in show:
                        seq = "->".join(t.get("sequence") or [])
                        print(f"  - {seq} | gain={t.get('expected_gain')} conf={t.get('confidence')}")
                    continue
                bundle = _compute_highlight_bundle(controller, env)
                if bundle is None:
                    print(ui_system("[paths] not available (policy does not support extract_paths/level_stats)"))
                    continue
                print(_render_paths(bundle))
                if len(parts) >= 2 and parts[1].lower() == "save":
                    _persist_profile_snapshot(store, active_profile_id, controller, env, reason="manual_paths_save")
                    print(ui_system("[paths] saved highlights into profile JSON"))
                continue

            if cmd == ":curve":
                k = 5
                if len(parts) >= 2 and parts[1].isdigit():
                    k = int(parts[1])
                data = store.load(active_profile_id)
                curves = data.get("learning_curve_by_path") or {}
                items = list(curves.items())
                items.sort(key=lambda it: float((it[1] or {}).get("mean_r", 0.0)), reverse=True)
                show = items[:k]
                if not show:
                    print(ui_system("[curve] none yet"))
                    continue
                print(ui_system("[curve] top paths by mean_r:"))
                for pid, row in show:
                    print(f"  - {pid} | mean_r={row.get('mean_r'):.3f} n={row.get('count')}")
                continue

            if cmd == ":plan":
                steps = 8
                if len(parts) >= 2 and parts[1].isdigit():
                    steps = int(parts[1])
                prof = store.load(active_profile_id)
                plan = propose_session_plan(prof, kg_provider, env.current_concept_id, max_steps=steps)
                store.save_curriculum_plan(active_profile_id, plan)
                print(ui_system(f"[plan] steps={len(plan.get('steps') or [])} blocked={len(plan.get('blocked') or [])}"))
                for i, s in enumerate(plan.get("steps") or [], start=1):
                    if s.get("type") == "mixed_assessment":
                        print(f"  {i}. mixed_assessment: {', '.join(s.get('concepts') or [])}")
                    else:
                        print(f"  {i}. {s.get('type')} -> {s.get('concept_id')}")
                continue

            if cmd == ":next":
                plan = store.load_curriculum_plan(active_profile_id) or {}
                steps = list(plan.get("steps") or [])
                nxt = None
                for s in steps:
                    if s.get("type") == "new" and s.get("concept_id"):
                        nxt = s.get("concept_id")
                        break
                if not nxt:
                    current = str(getattr(env, "current_concept_id", "") or "").strip()
                    try:
                        seq = []
                        if hasattr(controller, "_resolve_autolearn_sequence"):
                            seq = [
                                str(x).strip()
                                for x in list(controller._resolve_autolearn_sequence() or [])
                                if str(x).strip()
                            ]
                        if current and current in seq:
                            idx = seq.index(current)
                            for cid in seq[idx + 1 :]:
                                if cid and cid != current:
                                    nxt = cid
                                    break
                        elif seq:
                            nxt = seq[0]
                    except Exception:
                        nxt = None
                if not nxt:
                    current = str(getattr(env, "current_concept_id", "") or "").strip()
                    try:
                        ids = [
                            str(x).strip()
                            for x in list(env.curriculum.concept_ids() or [])
                            if str(x).strip()
                        ]
                        if current and current in ids:
                            idx = ids.index(current)
                            if idx + 1 < len(ids):
                                nxt = ids[idx + 1]
                    except Exception:
                        nxt = None
                if not nxt:
                    print(ui_system("[next] no next concept found; run :plan or use :concept <id>"))
                    continue
                env.reset(concept_id=nxt)
                msg = controller.start_concept_diagnostic(nxt)
                print(ui_system(f"[concept] switched to {nxt}"))
                print(ui_tutor(msg))
                last_out = {"tutor_message": msg}
                continue

            if cmd == ":mix":
                plan = store.load_curriculum_plan(active_profile_id) or {}
                steps = list(plan.get("steps") or [])
                concepts = []
                for s in steps:
                    cid = s.get("concept_id")
                    if cid and cid not in concepts:
                        concepts.append(cid)
                    if len(concepts) >= 3:
                        break
                if not concepts:
                    print(ui_system("[mix] no concepts in plan; run :plan"))
                    continue
                items = []
                prompts = []
                for cid in concepts:
                    try:
                        kg_ctx = kg_provider.get_context(
                            concept_id=cid,
                            bloom_target=BloomLevel.UNDERSTAND,
                            student_profile=controller.profile,
                            last_student_text="",
                            k_evidence=2,
                            k_prereqs=2,
                            k_neighbors=2,
                        )
                        spec = controller.assessment_factory.make_spec(cid, BloomLevel.UNDERSTAND, kg_ctx)
                        prompts.append(f"- {spec.prompt_to_student}")
                        items.append({"concept_id": cid, "spec": spec, "kg_ctx": kg_ctx})
                    except Exception:
                        continue
                if not items:
                    print(ui_system("[mix] failed to build assessment"))
                    continue
                prompt = "Mixed assessment (answer briefly):\n" + "\n".join(prompts)
                mixed_assessment = {"items": items}
                print(ui_tutor(prompt))
                last_out = {"tutor_message": prompt}
                continue

            if cmd == ":imag":
                if not hasattr(controller, "imagination"):
                    print(ui_system("[imag] unavailable"))
                    continue
                if len(parts) >= 2 and parts[1].lower() in {"on", "off"}:
                    controller.imagination.enabled = parts[1].lower() == "on"
                    if controller.imagination.enabled:
                        controller.imagination.load_latest()
                    print(ui_system(f"[imag] enabled={controller.imagination.enabled}"))
                else:
                    print(ui_system(f"[imag] enabled={controller.imagination.enabled}"))
                continue

            if cmd == ":imagtrain":
                summary = controller.run_dmn_offline_jobs()
                print(ui_system(f"[imagtrain] jobs={', '.join(summary.get('ran', [])) or 'none'}"))
                continue

            if cmd == ":imagdiag":
                diag = getattr(controller, "last_imagination_diag", {})
                print(ui_system(f"[imagdiag] {diag}"))
                continue

            if cmd == ":memstats":
                try:
                    stats = controller.hippocampus.mem_stats()
                    print(ui_system(f"[memstats] {stats}"))
                except Exception:
                    print(ui_system("[memstats] unavailable"))
                continue

            if cmd == ":memrebuild":
                try:
                    controller.hippocampus.mem_rebuild()
                    print(ui_system("[memrebuild] done"))
                except Exception:
                    print(ui_system("[memrebuild] failed"))
                continue

            if cmd == ":belief":
                k = 8
                if len(parts) >= 2 and parts[1].isdigit():
                    k = int(parts[1])
                txt = controller.belief_snapshot(max_items=k) if hasattr(controller, "belief_snapshot") else ""
                if txt:
                    print(ui_system("[belief]"))
                    print(txt)
                else:
                    print(ui_system("[belief] empty"))
                continue

            if cmd == ":reason":
                sub = str(parts[1]).strip().lower() if len(parts) >= 2 else ""
                if sub in {"prove", "p"}:
                    q = ""
                    seg = line.split(None, 2)
                    if len(seg) >= 3:
                        q = str(seg[2]).strip()
                    if not q:
                        print(ui_system("[reason] usage: :reason prove <text>"))
                        continue
                    out = controller.reasoning_prove(q) if hasattr(controller, "reasoning_prove") else {"ok": False, "error": "unavailable"}
                    print(ui_system("[reason.prove]"))
                    print(json.dumps(out, ensure_ascii=False, indent=2))
                    continue
                if sub in {"solve", "s"}:
                    q = ""
                    seg = line.split(None, 2)
                    if len(seg) >= 3:
                        q = str(seg[2]).strip()
                    if not q:
                        print(ui_system("[reason] usage: :reason solve <expr_or_constraints>"))
                        continue
                    out = controller.reasoning_solve(q) if hasattr(controller, "reasoning_solve") else {"ok": False, "error": "unavailable"}
                    print(ui_system("[reason.solve]"))
                    print(json.dumps(out, ensure_ascii=False, indent=2))
                    continue
                if sub in {"diag", "diagnostic"}:
                    out = controller.reasoning_diag() if hasattr(controller, "reasoning_diag") else {"ok": False, "error": "unavailable"}
                    print(ui_system("[reason.diag]"))
                    print(json.dumps(out, ensure_ascii=False, indent=2))
                    continue
                if sub in {"shadow"}:
                    k = 8
                    if len(parts) >= 3 and str(parts[2]).strip().isdigit():
                        k = int(parts[2])
                    txt = controller.reasoning_shadow_snapshot(k=max(1, k), max_chars=2200) if hasattr(controller, "reasoning_shadow_snapshot") else ""
                    if txt:
                        print(ui_system("[reason.shadow]"))
                        print(txt)
                    else:
                        print(ui_system("[reason.shadow] empty"))
                    continue
                if sub in {"stats"}:
                    out = controller.reasoning_stats_snapshot() if hasattr(controller, "reasoning_stats_snapshot") else {"ok": False, "error": "unavailable"}
                    print(ui_system("[reason.stats]"))
                    print(json.dumps(out, ensure_ascii=False, indent=2))
                    continue
                k = 8
                if len(parts) >= 2 and parts[1].isdigit():
                    k = int(parts[1])
                txt = controller.reasoning_snapshot(max_rules=k) if hasattr(controller, "reasoning_snapshot") else ""
                if txt:
                    print(ui_system("[reason]"))
                    print(txt)
                else:
                    print(ui_system("[reason] empty"))
                continue

            if cmd == ":hub":
                n = 1200
                if len(parts) >= 2 and parts[1].isdigit():
                    n = int(parts[1])
                txt = controller.cognitive_hub_snapshot(max_chars=n) if hasattr(controller, "cognitive_hub_snapshot") else ""
                if txt:
                    print(ui_system("[hub]"))
                    print(txt)
                else:
                    print(ui_system("[hub] empty"))
                continue

            if cmd == ":autonomy":
                n = 1200
                if len(parts) >= 2 and parts[1].isdigit():
                    n = int(parts[1])
                txt = controller.autonomy_snapshot(max_chars=n) if hasattr(controller, "autonomy_snapshot") else ""
                if txt:
                    print(ui_system("[autonomy]"))
                    print(txt)
                else:
                    print(ui_system("[autonomy] empty"))
                continue

            if cmd == ":rpolicy":
                if len(parts) >= 2 and str(parts[1]).strip().lower() in {"transfer", "domains", "xfer"}:
                    k = 8
                    if len(parts) >= 3 and str(parts[2]).strip().isdigit():
                        k = int(parts[2])
                    txt = (
                        controller.reasoning_policy_transfer_snapshot(max_rows=max(1, k), max_chars=2200)
                        if hasattr(controller, "reasoning_policy_transfer_snapshot")
                        else ""
                    )
                    if txt:
                        print(ui_system("[rpolicy.transfer]"))
                        print(txt)
                    else:
                        print(ui_system("[rpolicy.transfer] empty"))
                    continue
                n = 1200
                if len(parts) >= 2 and parts[1].isdigit():
                    n = int(parts[1])
                txt = controller.reasoning_policy_snapshot(max_chars=n) if hasattr(controller, "reasoning_policy_snapshot") else ""
                if txt:
                    print(ui_system("[rpolicy]"))
                    print(txt)
                else:
                    print(ui_system("[rpolicy] empty"))
                continue

            if cmd == ":strategy":
                if len(parts) >= 2 and parts[1].lower() == "debug":
                    mode = parts[2].lower() if len(parts) >= 3 else "status"
                    if mode not in {"on", "off", "status"}:
                        print(ui_system("[strategy] debug usage: :strategy debug on|off|status"))
                        continue
                    if mode == "on":
                        strategy_turn_debug = True
                    elif mode == "off":
                        strategy_turn_debug = False
                    print(ui_system(f"[strategy] debug_turn={strategy_turn_debug}"))
                    continue
                n = 1200
                if len(parts) >= 2 and parts[1].isdigit():
                    n = int(parts[1])
                txt = controller.tutor_strategy_snapshot(max_chars=n) if hasattr(controller, "tutor_strategy_snapshot") else ""
                if txt:
                    print(ui_system("[strategy]"))
                    print(txt)
                else:
                    print(ui_system("[strategy] empty"))
                continue

            if cmd == ":sprint":
                if not hasattr(controller, "set_sprint_mode") or not hasattr(controller, "sprint_status"):
                    print(ui_system("[sprint] not available in this build"))
                    continue
                arg = parts[1].lower() if len(parts) >= 2 else "status"
                if arg in {"on", "off"}:
                    mix_mode = None
                    if len(parts) >= 3:
                        mm = str(parts[2]).strip().lower()
                        if mm in {"golden", "fixed"}:
                            mix_mode = mm
                    st = controller.set_sprint_mode(arg == "on", mix_mode=mix_mode)
                    _persist_sprint_cfg(enabled=bool(st.get("enabled")), mix_mode=str(st.get("mix_mode") or ""))
                    if bool(st.get("enabled")):
                        _persist_autolearn_cfg(enabled=True)
                    print(
                        ui_system(
                            f"[sprint] enabled={st.get('enabled')} mix={st.get('mix_mode')} "
                            f"phase={st.get('phase') or '-'}"
                        )
                    )
                    continue
                if arg == "mix":
                    if len(parts) < 3:
                        print(ui_system("[sprint] usage: :sprint mix golden|fixed"))
                        continue
                    mm = str(parts[2]).strip().lower()
                    if mm not in {"golden", "fixed"}:
                        print(ui_system("[sprint] mix must be golden or fixed"))
                        continue
                    cur = controller.sprint_status()
                    st = controller.set_sprint_mode(bool(cur.get("enabled")), mix_mode=mm)
                    _persist_sprint_cfg(enabled=bool(st.get("enabled")), mix_mode=str(st.get("mix_mode") or ""))
                    print(ui_system(f"[sprint] mix_mode={st.get('mix_mode')}"))
                    continue
                if arg not in {"status"}:
                    print(ui_system("[sprint] usage: :sprint on|off|status|mix golden|fixed"))
                    continue
                st = controller.sprint_status()
                mx = dict(st.get("mix_ratio") or {})
                tg = dict(st.get("mix_targets") or {})
                print(
                    ui_system(
                        f"[sprint] enabled={st.get('enabled')} mix={st.get('mix_mode')} "
                        f"phase={st.get('phase') or '-'} concept={st.get('phase_concept') or '-'}"
                    )
                )
                print(
                    ui_system(
                        f"[sprint] cadence={float(st.get('cadence_min_low') or 0.0):.1f}-{float(st.get('cadence_min_high') or 0.0):.1f}m "
                        f"mastery>={float(st.get('mastery_threshold') or 0.0):.2f} "
                        f"u<={float(st.get('uncertainty_threshold') or 1.0):.2f} "
                        f"recall_streak>={int(st.get('recall_streak_required') or 0)}"
                    )
                )
                print(
                    ui_system(
                        "[sprint] mix_ratio "
                        f"retrieval={float(mx.get('retrieval') or 0.0):.2f} "
                        f"worked={float(mx.get('worked') or 0.0):.2f} "
                        f"explain={float(mx.get('explain') or 0.0):.2f} | targets "
                        f"r={float(tg.get('retrieval') or 0.0):.2f} "
                        f"w={float(tg.get('worked') or 0.0):.2f} "
                        f"e={float(tg.get('explain') or 0.0):.2f}"
                    )
                )
                if bool(st.get("final_mixed_test_ready")):
                    print(ui_system("[sprint] cumulative mixed test ready (use :mix)"))
                continue

            if cmd == ":ktrace":
                k = 8
                if len(parts) >= 2 and parts[1].isdigit():
                    k = int(parts[1])
                txt = controller.knowledge_trace_snapshot(max_items=k) if hasattr(controller, "knowledge_trace_snapshot") else ""
                if txt:
                    print(ui_system("[ktrace]"))
                    print(txt)
                else:
                    print(ui_system("[ktrace] empty"))
                continue

            if cmd == ":progress":
                target_profile = active_profile_id
                max_rows = 40
                if len(parts) >= 2:
                    p1 = str(parts[1]).strip()
                    if p1.isdigit():
                        max_rows = int(p1)
                    elif p1:
                        target_profile = p1
                if len(parts) >= 3:
                    p2 = str(parts[2]).strip()
                    if p2.isdigit():
                        max_rows = int(p2)
                max_rows = max(1, min(500, int(max_rows)))
                rep = _build_profile_progress_rows(store, target_profile, max_rows=max_rows)
                rows = list(rep.get("rows") or [])
                print(
                    ui_system(
                        f"[progress] profile={target_profile} rows={len(rows)} total_concepts={rep.get('total_concepts')}"
                    )
                )
                if not rows:
                    print(ui_system("[progress] no data yet for this profile"))
                    continue
                cols = [
                    "concept",
                    "m_prof",
                    "m_trace",
                    "conf_u",
                    "frate",
                    "turns",
                    "expo",
                    "assess",
                    "avg_score",
                    "last_score",
                    "stuck",
                    "focus",
                    "r_avg",
                    "since_m",
                    "span_m",
                    "sp_int",
                    "sp_due",
                    "sp_last",
                    "sp_q",
                    "sp_strk",
                ]
                print(_fmt_table(rows, cols, max_width=18))
                continue

            if cmd == ":eta":
                target_profile = active_profile_id
                max_rows = int(os.environ.get("ZEUS_ETA_ROWS", "12") or 12)
                if len(parts) >= 2:
                    p1 = str(parts[1]).strip()
                    if p1.isdigit():
                        max_rows = int(p1)
                    elif p1:
                        target_profile = p1
                if len(parts) >= 3:
                    p2 = str(parts[2]).strip()
                    if p2.isdigit():
                        max_rows = int(p2)
                max_rows = max(1, min(500, int(max_rows)))
                target_mastery = _to_float(os.environ.get("ZEUS_ETA_TARGET_MASTERY", "0.85"), 0.85)
                max_uncertainty = _to_float(os.environ.get("ZEUS_ETA_MAX_UNCERTAINTY", "0.30"), 0.30)
                rep = _build_profile_mastery_eta(
                    store,
                    target_profile,
                    max_rows=max_rows,
                    target_mastery=target_mastery,
                    max_uncertainty=max_uncertainty,
                )
                rows = list(rep.get("rows") or [])
                print(
                    ui_system(
                        f"[eta] profile={target_profile} target_m={float(rep.get('target_mastery') or 0.0):.2f} "
                        f"max_u={float(rep.get('max_uncertainty') or 0.0):.2f} rows={len(rows)}"
                    )
                )
                if not rows:
                    print(ui_system("[eta] no data yet for this profile"))
                    continue
                print(
                    ui_system(
                        f"[eta] mastered={rep.get('mastered_count')}/{rep.get('total_concepts')} "
                        f"pending={rep.get('pending_count')} est_hours={float(rep.get('overall_eta_hours') or 0.0):.1f} "
                        f"unknown={rep.get('unknown_count')}"
                    )
                )
                cols = ["concept", "m", "u", "eta_h", "pace", "confidence"]
                print(_fmt_table(rows, cols, max_width=18))
                continue

            if cmd in {":benchmark", ":bench"}:
                target_profile = active_profile_id
                max_rows = int(os.environ.get("ZEUS_BENCH_ROWS", "12") or 12)
                save_report = False
                for tok in parts[1:]:
                    t = str(tok).strip()
                    if not t:
                        continue
                    if t.lower() == "save":
                        save_report = True
                        continue
                    if t.isdigit():
                        max_rows = int(t)
                        continue
                    target_profile = t
                max_rows = max(1, min(500, int(max_rows)))
                target_mastery = _to_float(
                    os.environ.get("ZEUS_BENCH_TARGET_MASTERY", os.environ.get("ZEUS_ETA_TARGET_MASTERY", "0.80")),
                    0.80,
                )
                max_uncertainty = _to_float(
                    os.environ.get("ZEUS_BENCH_MAX_UNCERTAINTY", os.environ.get("ZEUS_ETA_MAX_UNCERTAINTY", "0.25")),
                    0.25,
                )
                pass_score = _to_float(os.environ.get("ZEUS_BENCH_PASS_SCORE", "0.70"), 0.70)
                streak_req = _to_int(os.environ.get("ZEUS_BENCH_RECALL_STREAK", "2"), 2)
                rep = _build_profile_benchmark_report(
                    store,
                    target_profile,
                    max_rows=max_rows,
                    target_mastery=target_mastery,
                    max_uncertainty=max_uncertainty,
                    pass_score=pass_score,
                    recall_streak_required=streak_req,
                )
                rows = list(rep.get("rows") or [])
                baseline = dict(rep.get("baseline") or {})
                quality = dict(rep.get("quality") or {})
                print(
                    ui_system(
                        f"[benchmark] profile={target_profile} concepts={rep.get('concepts_total')} "
                        f"mastered={rep.get('mastered_count')} pending={rep.get('pending_count')} "
                        f"risk={rep.get('at_risk_count')}"
                    )
                )
                print(
                    ui_system(
                        f"[benchmark] elapsed_h={float(rep.get('elapsed_hours') or 0.0):.1f} "
                        f"eta_h={float(rep.get('eta_hours') or 0.0):.1f} "
                        f"projected_h={float(rep.get('projected_total_hours') or 0.0):.1f} "
                        f"turns={int(rep.get('turns_total') or 0)}"
                    )
                )
                print(
                    ui_system(
                        f"[benchmark] vs_passive={float(baseline.get('speedup_vs_passive_x') or 0.0):.2f}x "
                        f"save={float(baseline.get('saving_vs_passive_pct') or 0.0):.1f}% | "
                        f"vs_active={float(baseline.get('speedup_vs_active_x') or 0.0):.2f}x "
                        f"save={float(baseline.get('saving_vs_active_pct') or 0.0):.1f}%"
                    )
                )
                print(
                    ui_system(
                        f"[benchmark] retention={float(quality.get('retention_index') or 0.0):.2f} "
                        f"rubric={float(quality.get('rubric_mean') or 0.0):.2f} "
                        f"retrieval_ratio={float(quality.get('retrieval_ratio') or 0.0):.2f} "
                        f"confidence={quality.get('confidence_note')}"
                    )
                )
                if rows:
                    cols = ["concept", "m", "u", "avg", "r_streak", "fails", "ret_idx", "eta_h", "status", "turns", "retr"]
                    print(_fmt_table(rows, cols, max_width=18))
                else:
                    print(ui_system("[benchmark] no concept rows yet"))
                if save_report:
                    try:
                        os.makedirs("eval_reports", exist_ok=True)
                        tstamp = int(time.time())
                        safe_pid = str(target_profile).replace("\\", "_").replace("/", "_").replace(":", "_")
                        out_path = os.path.join("eval_reports", f"benchmark_{safe_pid}_{tstamp}.json")
                        with open(out_path, "w", encoding="utf-8") as f:
                            json.dump(rep, f, indent=2, ensure_ascii=False)
                        print(ui_system(f"[benchmark] report={out_path}"))
                    except Exception as exc:
                        print(ui_system(f"[benchmark] save failed: {exc}"))
                continue

            if cmd == ":autolearn":
                arg = parts[1].lower() if len(parts) >= 2 else "status"
                if not hasattr(controller, "configure_autolearn") or not hasattr(controller, "autolearn_status"):
                    print(ui_system("[autolearn] not available in this build"))
                    continue
                if arg in {"on", "off"}:
                    st = controller.configure_autolearn(enabled=(arg == "on"))
                    _persist_autolearn_cfg(enabled=bool(st.get("enabled")))
                    print(
                        ui_system(
                            f"[autolearn] enabled={st.get('enabled')} plan={st.get('plan_path')} "
                            f"resolved={st.get('resolved_concepts')} current={st.get('current_concept')}"
                        )
                    )
                    continue
                if arg == "reload":
                    plan_path = str((controller.autolearn_status() or {}).get("plan_path") or "").strip()
                    if not plan_path:
                        print(ui_system("[autolearn] no plan configured"))
                        continue
                    if hasattr(controller, "switch_knowledge_bundle"):
                        st = controller.switch_knowledge_bundle(plan_path)
                    else:
                        st = controller.configure_autolearn(plan_path=plan_path)
                    if st.get("ok") is False:
                        print(ui_system(f"[autolearn] reload failed: {st.get('error')}"))
                        continue
                    _persist_autolearn_cfg(enabled=bool(st.get("enabled")), plan_path=str(st.get("plan_path") or ""))
                    print(
                        ui_system(
                            f"[autolearn] reloaded plan_items={st.get('plan_items')} resolved={st.get('resolved_concepts')} "
                            f"kg={st.get('kg_dir') or _active_kg_dir()} rag={st.get('rag_dir') or ''}"
                        )
                    )
                    continue
                if arg == "path":
                    if len(parts) < 3:
                        print(ui_system("[autolearn] usage: :autolearn path <file>"))
                        continue
                    path = " ".join(parts[2:]).strip()
                    if hasattr(controller, "switch_knowledge_bundle"):
                        st = controller.switch_knowledge_bundle(path)
                    else:
                        st = controller.configure_autolearn(plan_path=path)
                    if st.get("ok") is False:
                        print(ui_system(f"[autolearn] switch failed: {st.get('error')}"))
                        continue
                    _persist_autolearn_cfg(enabled=bool(st.get("enabled")), plan_path=str(st.get("plan_path") or ""))
                    print(
                        ui_system(
                            f"[autolearn] plan={st.get('plan_path')} items={st.get('plan_items')} resolved={st.get('resolved_concepts')}"
                        )
                    )
                    print(
                        ui_system(
                            f"[autolearn] bundle={st.get('bundle_dir') or os.path.dirname(str(st.get('plan_path') or ''))} "
                            f"kg={st.get('kg_dir') or _active_kg_dir()} "
                            f"rag={st.get('rag_dir') or ''} chunks={st.get('rag_chunks')}"
                        )
                    )
                    if str(st.get("concept_switched_to") or "").strip():
                        print(ui_system(f"[autolearn] current concept -> {st.get('concept_switched_to')}"))
                    continue
                st = controller.knowledge_bundle_status() if hasattr(controller, "knowledge_bundle_status") else controller.autolearn_status()
                preview = ", ".join(list(st.get("preview") or [])[:6])
                print(
                    ui_system(
                        f"[autolearn] enabled={st.get('enabled')} plan={st.get('plan_path')} "
                        f"items={st.get('plan_items')} resolved={st.get('resolved_concepts')} "
                        f"current={st.get('current_concept')} in_plan={st.get('current_in_plan')}"
                    )
                )
                if st.get("kg_dir") or st.get("rag_dir"):
                    print(
                        ui_system(
                            f"[autolearn] kg={st.get('kg_dir') or _active_kg_dir()} "
                            f"rag={st.get('rag_dir') or ''} chunks={st.get('rag_chunks')}"
                        )
                    )
                if preview:
                    print(ui_system(f"[autolearn] preview: {preview}"))
                continue

            if cmd == ":autocoach":
                arg = parts[1].lower() if len(parts) >= 2 else "status"
                if arg == "on":
                    _autocoach_enable()
                elif arg == "off":
                    _autocoach_disable()
                elif arg == "status":
                    print(ui_system(_autocoach_status_line()))
                else:
                    print(ui_system("[autocoach] usage: :autocoach on|off|status"))
                continue

            if cmd == ":hybrid":
                st = controller.hybrid_snapshot() if hasattr(controller, "hybrid_snapshot") else {"enabled": False}
                print(ui_system(f"[hybrid] enabled={st.get('enabled')}"))
                if st.get("enabled"):
                    print(ui_system(f"[hybrid] step={st.get('step')} replay={st.get('replay')}"))
                    print(ui_system(f"[hybrid] last_train={st.get('last_train')}"))
                continue

            if cmd == ":kgcheck":
                try:
                    report = run_kg_healthcheck(_active_kg_dir())
                    os.makedirs("eval_reports", exist_ok=True)
                    path = os.path.join("eval_reports", f"kgcheck_{int(time.time())}.json")
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(report, f, indent=2, ensure_ascii=False)
                    print(ui_system(f"[kgcheck] ok={report.get('ok')} report={path}"))
                except Exception as exc:
                    print(ui_system(f"[kgcheck] failed: {exc}"))
                continue

            if cmd == ":rag":
                body = line[len(":rag"):].strip()
                low = body.lower()
                if not body or low == "status":
                    st = controller.rag_status() if hasattr(controller, "rag_status") else {"enabled": False}
                    print(
                        ui_system(
                            f"[rag] enabled={st.get('enabled')} chunks={st.get('total_chunks')} "
                            f"index={st.get('index_path')} dir={st.get('data_dir')} debug={st.get('debug')}"
                        )
                    )
                    if st.get("equation_weight") is not None:
                        print(
                            ui_system(
                                "[rag] weights "
                                f"eq={float(st.get('equation_weight') or 0.0):.2f} "
                                f"ref_penalty={float(st.get('reference_penalty') or 0.0):.2f} "
                                f"query_math={float(st.get('query_math_weight') or 0.0):.2f}"
                            )
                        )
                    continue
                if low == "reset":
                    out = controller.rag_reset() if hasattr(controller, "rag_reset") else {"ok": False, "error": "not available"}
                    if out.get("ok"):
                        print(ui_system(f"[rag] reset ok, chunks={out.get('total_chunks')}"))
                    else:
                        print(ui_system(f"[rag] reset failed: {out.get('error')}"))
                    continue
                if low.startswith("ingest"):
                    rest = body[6:].strip()
                    reset = False
                    if "--reset" in rest:
                        rest = rest.replace("--reset", "").strip()
                        reset = True
                    out = controller.rag_ingest(rest, reset=reset) if hasattr(controller, "rag_ingest") else {"ok": False, "error": "not available"}
                    if out.get("ok"):
                        print(
                            ui_system(
                                f"[rag] files={out.get('files_indexed')}/{out.get('files_seen')} "
                                f"added={out.get('chunks_added')} total={out.get('total_chunks')}"
                            )
                        )
                    else:
                        print(ui_system(f"[rag] ingest failed: {out.get('error')}"))
                    continue
                if low.startswith("debug "):
                    mode = body[6:].strip().lower()
                    if mode not in {"on", "off"}:
                        print(ui_system("[rag] debug usage: :rag debug on|off"))
                        continue
                    enabled = mode == "on"
                    out = (
                        controller.rag_set_debug(enabled)
                        if hasattr(controller, "rag_set_debug")
                        else {"ok": False, "error": "not available"}
                    )
                    if out.get("ok"):
                        print(ui_system(f"[rag] debug={out.get('debug')}"))
                    else:
                        print(ui_system(f"[rag] debug failed: {out.get('error')}"))
                    continue
                if low.startswith("query "):
                    q = body[6:].strip()
                    rows = controller.rag_query(q, k=5) if hasattr(controller, "rag_query") else []
                    rag_debug = False
                    if hasattr(controller, "rag_status"):
                        try:
                            rag_debug = bool((controller.rag_status() or {}).get("debug"))
                        except Exception:
                            rag_debug = False
                    if not rows:
                        print(ui_system("[rag] no hits"))
                        continue
                    print(ui_system(f"[rag] top {len(rows)} hits:"))
                    for i, r in enumerate(rows, start=1):
                        src = str(r.get("source") or "")
                        fscore = float(r.get("final_score") or r.get("score") or 0.0)
                        bscore = float(r.get("base_score") or 0.0)
                        eq = float(r.get("equation_score") or 0.0)
                        ref = float(r.get("reference_score") or 0.0)
                        txt = str(r.get("text") or "").replace("\n", " ").strip()
                        if len(txt) > 180:
                            txt = txt[:180].rstrip() + "..."
                        print(f"  {i}. [final={fscore:.3f} base={bscore:.3f} eq={eq:.2f} ref={ref:.2f}] {src}")
                        if rag_debug:
                            print(
                                f"     debug: q_math_match={float(r.get('query_math_match') or 0.0):.2f} "
                                f"q_math_intent={float(r.get('query_math_intent') or 0.0):.2f} "
                                f"formula={str(r.get('rerank_debug') or '')}"
                            )
                        print(f"     {txt}")
                    continue
                print(ui_system("[rag] usage: :rag status | :rag ingest <path> [--reset] | :rag query <text> | :rag debug on|off | :rag reset"))
                continue

            if cmd == ":eval":
                suite = os.environ.get("THRONGLET_EVAL_SUITE", "core_field")
                items = int(os.environ.get("THRONGLET_EVAL_ITEMS", "50"))
                if len(parts) >= 2:
                    suite = parts[1]
                if len(parts) >= 3 and parts[2].isdigit():
                    items = int(parts[2])
                try:
                    from eval_harness_6_1 import run_eval

                    report, path = run_eval(
                        suite=suite,
                        items=items,
                        seed=int(os.environ.get("THRONGLET_EVAL_SEED", "1337")),
                        mode="baseline",
                        kg_dir=_active_kg_dir(),
                        book_path=args.book_path,
                    )
                    last_eval_summary = dict(report or {})
                    print(ui_system(f"[eval] total={report.get('total'):.3f} rubric={report.get('rubric_mean'):.3f}"))
                    print(ui_system(f"[eval] report={path}"))
                except Exception as exc:
                    print(ui_system(f"[eval] failed: {exc}"))
                continue

            if cmd == ":gate":
                try:
                    from eval_harness_6_1 import run_gate

                    gate_type = "auto"
                    if len(parts) >= 2:
                        gate_type = parts[1].lower()
                    decision = run_gate(
                        kg_dir=_active_kg_dir(),
                        suite=os.environ.get("THRONGLET_EVAL_SUITE", "core_field"),
                        items=int(os.environ.get("THRONGLET_EVAL_ITEMS", "50")),
                        seed=int(os.environ.get("THRONGLET_EVAL_SEED", "1337")),
                        gate_type=gate_type,
                    )
                    print(ui_system(f"[gate] passed={decision.passed} reasons={decision.reasons}"))
                except Exception as exc:
                    print(ui_system(f"[gate] failed: {exc}"))
                continue

            if cmd == ":due":
                limit = 5
                quiz = False
                if len(parts) >= 2 and parts[1].isdigit():
                    limit = int(parts[1])
                if len(parts) >= 2 and parts[1].lower() == "quiz":
                    quiz = True
                data = store.load(active_profile_id)
                due = get_due_items(data, limit=limit)
                if not due:
                    print(ui_system("[due] none"))
                    continue
                print(ui_system(f"[due] {len(due)} items:"))
                for it in due:
                    print(ui_system(f"- {it.get('concept_id')}: {it.get('question')}"))
                if quiz:
                    item = due[0]
                    _ = input(ui_student(item.get("question", "")))
                    try:
                        grade = int(input(ui_system("grade 0-5: ")))
                    except Exception:
                        grade = 2
                    update_schedule(item, grade)
                    data["sr"] = data.get("sr") or {}
                    data["sr"][item["item_id"]] = item
                    with open(store.profile_path(active_profile_id), "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2, ensure_ascii=False)
                continue

            if cmd in {":good", ":bad"}:
                rating = 1.0 if cmd == ":good" else 0.0
                try:
                    controller.last_human_feedback = rating
                except Exception:
                    pass
                event = {
                    "t": time.time(),
                    "type": "human_feedback",
                    "rating": rating,
                    "profile_id": active_profile_id,
                    "concept_id": env.current_concept_id,
                    "last_tutor_message": last_out.get("tutor_message", "") if last_out else "",
                    "last_action_id": (last_out.get("debug") or {}).get("action_id") if last_out else None,
                    "last_action_name": (last_out.get("debug") or {}).get("action_name") if last_out else None,
                }
                with open(controller.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")
                print(ui_system(f"[ok] logged feedback rating={rating}"))
                continue

            if line.strip() == ":chat":
                if auto_coach_enabled:
                    print(ui_system("[autocoach] chat mode disabled while auto-coach is ON. Use :autocoach off first."))
                    continue
                chat_mode = True
                if not hasattr(controller, "chat_step"):
                    print(ui_system("[error] chat_step missing; update thronglet_6_1.py to use Zeus chat. Staying in tutor mode."))
                    chat_mode = False
                else:
                    print(ui_system("[mode] FREE CHAT (Zeus brain, no tutoring)"))
                continue

            if line.strip() == ":tutor":
                chat_mode = False
                _ensure_tutor_learning_defaults("tutor_mode")
                # Explicit runtime behavior: entering tutor mode should start LYSSA immediately.
                if not lyssa_enabled:
                    lyssa_enabled = True
                _start_lyssa_bridge()
                print(ui_system("[mode] TUTOR"))
                if controller.pending_spec is None:
                    print(ui_tutor("I'm in tutor mode now. Ask for a concept directly, or I'll guide the next step."))
                continue

            if cmd == ":rest":
                mins = 5
                if len(parts) >= 2:
                    try:
                        mins = max(1, int(float(parts[1])))
                    except Exception:
                        mins = 5
                controller.in_rest_mode = True
                controller.rest_reason = "manual"
                try:
                    controller.dmn.focus.last_break_ts = time.time()
                except Exception:
                    pass
                summary = controller.run_dmn_offline_jobs()
                print(ui_system(f"[dmn] rest for {mins} min. Jobs: {', '.join(summary.get('ran', [])) or 'none'}"))
                continue

            if cmd == ":resume":
                controller.in_rest_mode = False
                controller.rest_reason = ""
                try:
                    controller.dmn.focus.last_break_ts = time.time()
                except Exception:
                    pass
                try:
                    controller._pending_recap = True
                except Exception:
                    pass
                print(ui_system("[dmn] resumed"))
                continue

            print(ui_system("[unknown command]"))
            continue

        if not chat_mode:
            if int(lyssa_signal_state.get("easy_turns") or 0) > 0:
                concept_id = str(getattr(env, "current_concept_id", "") or "").strip()
                if concept_id:
                    try:
                        bs = controller._bloom_state(concept_id)
                        bs.stuck = max(2, int(getattr(bs, "stuck", 0) or 0))
                    except Exception:
                        pass
                lyssa_signal_state["easy_turns"] = max(0, int(lyssa_signal_state.get("easy_turns") or 0) - 1)
            if int(lyssa_signal_state.get("clarity_turns") or 0) > 0:
                line = f"I need a clearer and easier explanation of this: {line}"
                lyssa_signal_state["clarity_turns"] = max(0, int(lyssa_signal_state.get("clarity_turns") or 0) - 1)

        out = controller.chat_step(line) if chat_mode else controller.tutor_step(line)
        print(ui_tutor(out.get("tutor_message", "")))
        last_out = out
        if not chat_mode:
            dbg = dict(out.get("debug") or {})
            bkt = dict(dbg.get("bkt_params") or {})
            if bkt:
                pre = dict(bkt.get("pre") or {})
                post = dict(bkt.get("post") or {})
                try:
                    p_init = float(bkt.get("p_init"))
                except Exception:
                    p_init = 0.0
                try:
                    pre_slip = float(pre.get("p_slip"))
                except Exception:
                    pre_slip = 0.0
                try:
                    post_slip = float(post.get("p_slip"))
                except Exception:
                    post_slip = pre_slip
                try:
                    pre_guess = float(pre.get("p_guess"))
                except Exception:
                    pre_guess = 0.0
                try:
                    post_guess = float(post.get("p_guess"))
                except Exception:
                    post_guess = pre_guess
                try:
                    pre_transit = float(pre.get("p_transit"))
                except Exception:
                    pre_transit = 0.0
                try:
                    post_transit = float(post.get("p_transit"))
                except Exception:
                    post_transit = pre_transit
                concept_lbl = str(bkt.get("concept_id") or dbg.get("concept_id") or getattr(env, "current_concept_id", ""))
                print(
                    ui_system(
                        f"[bkt] concept={concept_lbl} init={p_init:.3f} "
                        f"slip={pre_slip:.3f}->{post_slip:.3f} "
                        f"guess={pre_guess:.3f}->{post_guess:.3f} "
                        f"transit={pre_transit:.3f}->{post_transit:.3f}"
                    )
                )
            bloom_now = str(dbg.get("bloom_target") or "").strip().lower()
            bloom_seq = dict(dbg.get("bloom_sequence") or {})
            seq_plan = dict(bloom_seq.get("plan") or {})
            if not seq_plan:
                strict_reapply = dict(bloom_seq.get("strict_reapply") or {})
                seq_plan = dict(strict_reapply.get("plan") or {})
            seq_levels = [str(x).strip().lower() for x in list(seq_plan.get("sequence") or seq_plan.get("levels") or []) if str(x).strip()]
            try:
                seq_cursor = int(seq_plan.get("cursor") or 0)
            except Exception:
                seq_cursor = 0
            seq_cursor = max(0, min(seq_cursor, len(seq_levels)))
            seq_tail = list(seq_levels[seq_cursor:]) if seq_levels else []
            next_seq_txt = " -> ".join(seq_tail[:8]) if seq_tail else "-"
            if not bloom_now and seq_tail:
                bloom_now = str(seq_tail[0]).strip().lower()
            print(
                ui_system(
                    f"[bloom] current={bloom_now or '-'} next={next_seq_txt}"
                )
            )
        if (not chat_mode) and strategy_turn_debug:
            dbg = dict(out.get("debug") or {})
            assess = dict(dbg.get("strategy_assessment") or {})
            atype = str(dbg.get("strategy_assessment_type") or assess.get("assessment_type") or "")
            reason = str(assess.get("reason") or "")
            should_assess = bool(assess.get("should_assess"))
            risk_val = assess.get("risk")
            risk_txt = "-"
            try:
                if risk_val is not None:
                    risk_txt = f"{float(risk_val):.2f}"
            except Exception:
                risk_txt = str(risk_val)
            print(
                ui_system(
                    f"[strategy.turn] assess={should_assess} "
                    f"type={atype or '-'} risk={risk_txt} reason={reason or '-'}"
                )
            )

        # -----------------
        # Layer 4: Persistence + analytics
        # -----------------
        if not chat_mode:
            step_counter += 1
            dbg = out.get("debug") or {}
            try:
                concept_id = str(dbg.get("concept_id") or env.current_concept_id)
                mastery = float(env.mastery_snapshot.get(concept_id, 0.0))
                stuck = int(controller._bloom_state(concept_id).stuck)

                store.append_trace(
                    active_profile_id,
                    {
                        "type": "tutor_step_trace",
                        "profile_id": active_profile_id,
                        "concept_id": concept_id,
                        "mastery": mastery,
                        "stuck": stuck,
                        "bloom_target": dbg.get("bloom_target"),
                        "action_name": dbg.get("action_name"),
                        "reward": dbg.get("reward"),
                        "rubric_score": (dbg.get("rubric") or {}).get("score") if isinstance(dbg.get("rubric"), dict) else None,
                        "pending_assessment": bool(dbg.get("pending_assessment")),
                        "focus_score": (controller.last_focus_report or {}).get("focus_score") if hasattr(controller, "last_focus_report") else None,
                        "focus_reason": (controller.last_focus_report or {}).get("reason") if hasattr(controller, "last_focus_report") else None,
                    },
                )
            except Exception:
                pass

            _autocoach_after_turn(out)

            if step_counter % max(1, SAVE_EVERY) == 0:
                _persist_profile_snapshot(store, active_profile_id, controller, env, reason="periodic")

    _stop_lyssa_bridge()

    # Final snapshot on exit
    _persist_profile_snapshot(store, active_profile_id, controller, env, reason="exit")

    # Auto-generate unified project metrics for this interactive run.
    try:
        trace_log_path = store.trace_path(active_profile_id)
        metrics_paths = _auto_generate_project_metrics(
            controller=controller,
            env=env,
            store=store,
            profile_id=active_profile_id,
            run_id=session_run_id,
            world_model_type=args.world_type,
            policy_name=type(controller.bloom_policy).__name__,
            eval_summary=last_eval_summary,
            lab_log_path=lab_log_path,
            lab_log_start_offset=lab_log_start_offset,
            trace_log_path=trace_log_path,
            trace_log_start_offset=trace_log_start_offset,
        )
        if metrics_paths:
            print(ui_system(f"[metrics] json={metrics_paths.get('json')}"))
            print(ui_system(f"[metrics] csv={metrics_paths.get('csv')}"))
            print(ui_system(f"[metrics] md={metrics_paths.get('md')}"))
        else:
            print(ui_system("[metrics] skipped (no new run rows)"))
    except Exception as exc:
        print(ui_system(f"[metrics] auto-run failed: {exc}"))


if __name__ == "__main__":
    main()








