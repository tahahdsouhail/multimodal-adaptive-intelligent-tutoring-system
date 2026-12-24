"""
Evaluation/export script for `zeus_paper1.tex`.

This script turns the synthetic benchmark in `sle_runner_6_1.py` into
table-ready CSV/JSON artifacts and also exports a blinded BLA annotation packet
from local tutoring logs when real sessions are available.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sle_runner_6_1 import (
    ABLATION_METHOD_SPECS,
    MAIN_METHOD_SPECS,
    MethodSpec,
    SLEConfig,
    run_sle_benchmark,
    write_report,
)


def _now_ts() -> int:
    return int(time.time())


def _mean(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs]
    return float(sum(vals) / max(1, len(vals)))


def _paired_permutation_p(a: List[float], b: List[float], *, seed: int = 0, iters: int = 2000) -> float:
    n = min(len(a), len(b))
    if n <= 0:
        return 1.0
    diffs = [float(a[i]) - float(b[i]) for i in range(n)]
    obs = abs(_mean(diffs))
    if obs <= 1e-12:
        return 1.0
    rng = random.Random(int(seed))
    extreme = 1
    for _ in range(int(max(200, iters))):
        shuffled = [d if rng.random() < 0.5 else -d for d in diffs]
        if abs(_mean(shuffled)) >= obs:
            extreme += 1
    return float(extreme / float(max(1, iters) + 1))


def _summary_row(report: Dict[str, Any]) -> Dict[str, Any]:
    metrics = dict((report or {}).get("summary", {}).get("metrics") or {})
    method = dict((report or {}).get("method") or {})
    return {
        "method_key": str(method.get("key", "")),
        "method": str(method.get("label", "")),
        "delta_m_per_10_mean": float(metrics.get("delta_m_per_10", {}).get("mean", 0.0) or 0.0),
        "delta_m_per_10_std": float(metrics.get("delta_m_per_10", {}).get("std", 0.0) or 0.0),
        "delta_m_per_10_sem": float(metrics.get("delta_m_per_10", {}).get("sem", 0.0) or 0.0),
        "checkpoint_pass_rate_mean": float(metrics.get("checkpoint_pass_rate", {}).get("mean", 0.0) or 0.0),
        "checkpoint_pass_rate_std": float(metrics.get("checkpoint_pass_rate", {}).get("std", 0.0) or 0.0),
        "checkpoint_pass_rate_sem": float(metrics.get("checkpoint_pass_rate", {}).get("sem", 0.0) or 0.0),
        "stuck_episodes_session_mean": float(metrics.get("stuck_episodes_session", {}).get("mean", 0.0) or 0.0),
        "stuck_episodes_session_std": float(metrics.get("stuck_episodes_session", {}).get("std", 0.0) or 0.0),
        "stuck_episodes_session_sem": float(metrics.get("stuck_episodes_session", {}).get("sem", 0.0) or 0.0),
        "bla_proxy_mean": float(metrics.get("bla_proxy", {}).get("mean", 0.0) or 0.0),
        "bla_proxy_std": float(metrics.get("bla_proxy", {}).get("std", 0.0) or 0.0),
        "bla_proxy_sem": float(metrics.get("bla_proxy", {}).get("sem", 0.0) or 0.0),
    }


def _write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _write_json(path: str, payload: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def _ensure_dir(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    return out_dir


def _run_and_store(
    *,
    cfg: SLEConfig,
    spec: MethodSpec,
    out_dir: str,
    run_name: str,
    seed: int,
) -> Dict[str, Any]:
    report = run_sle_benchmark(cfg=cfg, method_spec=spec, seed=seed)
    raw_path = os.path.join(out_dir, "raw", f"{run_name}_{spec.key}.json")
    write_report(report, raw_path)
    return report


def run_main_table(*, cfg: SLEConfig, out_dir: str, seed: int) -> Dict[str, Any]:
    reports: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    for key in ["bloom_fixed_low", "bloom_fixed_high", "mastery_threshold", "uniform_bandit", "bloom_bandit"]:
        report = _run_and_store(cfg=cfg, spec=MAIN_METHOD_SPECS[key], out_dir=out_dir, run_name="main", seed=seed)
        reports.append(report)
        rows.append(_summary_row(report))

    sig_rows: List[Dict[str, Any]] = []
    target = next((r for r in reports if str(r.get("method", {}).get("key")) == "bloom_bandit"), None)
    if target is not None:
        target_rows = list(target.get("trajectory_rows") or [])
        target_dm = [float(r.get("delta_m_per_10", 0.0) or 0.0) for r in target_rows]
        target_cpr = [float(r.get("checkpoint_pass_rate", 0.0) or 0.0) for r in target_rows]
        for report in reports:
            if report is target:
                continue
            base_rows = list(report.get("trajectory_rows") or [])
            p_dm = _paired_permutation_p(
                target_dm,
                [float(r.get("delta_m_per_10", 0.0) or 0.0) for r in base_rows],
                seed=seed,
            )
            p_cpr = _paired_permutation_p(
                target_cpr,
                [float(r.get("checkpoint_pass_rate", 0.0) or 0.0) for r in base_rows],
                seed=seed + 17,
            )
            sig_rows.append(
                {
                    "baseline": str(report.get("method", {}).get("label", "")),
                    "vs_method": str(target.get("method", {}).get("label", "")),
                    "p_delta_m_per_10": float(p_dm),
                    "p_checkpoint_pass_rate": float(p_cpr),
                }
            )

    csv_path = _write_csv(
        os.path.join(out_dir, "main_table.csv"),
        rows,
        [
            "method_key",
            "method",
            "delta_m_per_10_mean",
            "delta_m_per_10_std",
            "delta_m_per_10_sem",
            "checkpoint_pass_rate_mean",
            "checkpoint_pass_rate_std",
            "checkpoint_pass_rate_sem",
            "stuck_episodes_session_mean",
            "stuck_episodes_session_std",
            "stuck_episodes_session_sem",
            "bla_proxy_mean",
            "bla_proxy_std",
            "bla_proxy_sem",
        ],
    )
    json_path = _write_json(
        os.path.join(out_dir, "main_table.json"),
        {"rows": rows, "significance": sig_rows},
    )
    return {"rows": rows, "significance": sig_rows, "csv": csv_path, "json": json_path, "reports": reports}


def run_ablation_table(*, cfg: SLEConfig, out_dir: str, seed: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    reports: List[Dict[str, Any]] = []
    for key in ["full", "no_forgetting_decay", "no_focus_gate", "no_gp_crl", "no_transition_statistics", "global_only"]:
        report = _run_and_store(cfg=cfg, spec=ABLATION_METHOD_SPECS[key], out_dir=out_dir, run_name="ablation", seed=seed)
        reports.append(report)
        row = _summary_row(report)
        rows.append(
            {
                "ablation_key": str(report.get("method", {}).get("key", "")),
                "ablation": str(report.get("method", {}).get("label", "")),
                "delta_m_per_10": float(row["delta_m_per_10_mean"]),
                "checkpoint_pass_rate": float(row["checkpoint_pass_rate_mean"]),
            }
        )
    csv_path = _write_csv(
        os.path.join(out_dir, "ablation_table.csv"),
        rows,
        ["ablation_key", "ablation", "delta_m_per_10", "checkpoint_pass_rate"],
    )
    json_path = _write_json(os.path.join(out_dir, "ablation_table.json"), {"rows": rows})
    return {"rows": rows, "csv": csv_path, "json": json_path, "reports": reports}


def run_sensitivity_table(*, cfg: SLEConfig, out_dir: str, seed: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    grid: List[Tuple[str, float]] = [
        ("mastery_gain_coeff", 0.25),
        ("mastery_gain_coeff", 0.45),
        ("mastery_gain_coeff", 0.65),
        ("rubric_score_coeff", 0.15),
        ("rubric_score_coeff", 0.30),
        ("rubric_score_coeff", 0.45),
        ("variance_threshold", 0.15),
        ("variance_threshold", 0.25),
        ("variance_threshold", 0.40),
    ]
    for idx, (param, value) in enumerate(grid):
        run_cfg = SLEConfig(**dict(cfg.__dict__))
        setattr(run_cfg, param, float(value))
        report = _run_and_store(cfg=run_cfg, spec=MAIN_METHOD_SPECS["bloom_bandit"], out_dir=out_dir, run_name=f"sensitivity_{idx}", seed=seed + idx)
        row = _summary_row(report)
        rows.append(
            {
                "parameter": str(param),
                "value": float(value),
                "delta_m_per_10": float(row["delta_m_per_10_mean"]),
                "checkpoint_pass_rate": float(row["checkpoint_pass_rate_mean"]),
            }
        )
    csv_path = _write_csv(
        os.path.join(out_dir, "sensitivity_table.csv"),
        rows,
        ["parameter", "value", "delta_m_per_10", "checkpoint_pass_rate"],
    )
    json_path = _write_json(os.path.join(out_dir, "sensitivity_table.json"), {"rows": rows})
    return {"rows": rows, "csv": csv_path, "json": json_path}


def run_convergence_export(*, cfg: SLEConfig, out_dir: str, seed: int) -> Dict[str, Any]:
    report = _run_and_store(cfg=cfg, spec=MAIN_METHOD_SPECS["bloom_bandit"], out_dir=out_dir, run_name="convergence", seed=seed)
    rows = list(report.get("convergence_rows") or [])
    csv_path = _write_csv(
        os.path.join(out_dir, "convergence.csv"),
        rows,
        ["method", "turn", "dynamic_epsilon_median", "gp_weight_median"],
    )
    json_path = _write_json(os.path.join(out_dir, "convergence.json"), {"rows": rows})
    return {"rows": rows, "csv": csv_path, "json": json_path, "report": report}


def _iter_log_rows(log_path: str) -> Iterable[Dict[str, Any]]:
    if not os.path.exists(log_path):
        return []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield obj


def log_summary(*, log_path: str) -> Dict[str, Any]:
    episodes: Dict[str, int] = {}
    tutor_turns = 0
    for row in _iter_log_rows(log_path):
        typ = str(row.get("type", row.get("kind", "")) or "")
        if typ not in {"tutor_step", "tutor_step_6_1"}:
            continue
        episode_id = str(row.get("episode_id", f"ep-{tutor_turns}"))
        tutor_turns += 1
        episodes[episode_id] = int(episodes.get(episode_id, 0) or 0) + 1
    turns_per_session = list(episodes.values())
    return {
        "log_path": str(log_path),
        "sessions": int(len(episodes)),
        "tutor_turns": int(tutor_turns),
        "avg_turns_per_session": float(_mean(turns_per_session)),
    }


def export_bla_packet(*, log_path: str, out_dir: str, sample_n: int, seed: int) -> Dict[str, Any]:
    episodes: Dict[str, List[Dict[str, Any]]] = {}
    for row in _iter_log_rows(log_path):
        typ = str(row.get("type", row.get("kind", "")) or "")
        if typ not in {"tutor_step", "tutor_step_6_1"}:
            continue
        episode_id = str(row.get("episode_id", ""))
        if not episode_id:
            continue
        episodes.setdefault(episode_id, []).append(row)

    eligible = [(ep, rows) for ep, rows in episodes.items() if len(rows) >= 3]
    rng = random.Random(int(seed))
    rng.shuffle(eligible)
    eligible = eligible[: int(max(1, sample_n))]

    packet_rows: List[Dict[str, Any]] = []
    rating_rows: List[Dict[str, Any]] = []
    jsonl_path = os.path.join(out_dir, "bla_packet.jsonl")
    csv_path = os.path.join(out_dir, "bla_rating_sheet.csv")

    os.makedirs(out_dir, exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as out_jsonl:
        for idx, (episode_id, rows) in enumerate(eligible, start=1):
            rows = sorted(rows, key=lambda r: int(r.get("step", 0) or 0))
            session_uid = f"S{idx:04d}"
            trace: List[Dict[str, Any]] = []
            for row in rows:
                env_obs = dict(row.get("env_obs") or {})
                trace.append(
                    {
                        "step": int(row.get("step", env_obs.get("step_in_episode", 0)) or 0),
                        "concept_id": str(env_obs.get("current_concept_id", "")),
                        "concept_title": str(env_obs.get("current_concept_title", "")),
                        "bloom_target": str(row.get("bloom_target", "")),
                        "action_name": str(row.get("executed_world_action_name", row.get("action_name", ""))),
                        "tutor_message": str(row.get("tutor_message", "")),
                        "student_response": str(row.get("student_response", env_obs.get("student_text", ""))),
                    }
                )
            payload = {
                "session_uid": str(session_uid),
                "source_episode_id": str(episode_id),
                "n_turns": int(len(trace)),
                "trace": trace,
            }
            out_jsonl.write(json.dumps(payload, ensure_ascii=False) + "\n")
            packet_rows.append(payload)
            rating_rows.append(
                {
                    "session_uid": str(session_uid),
                    "n_turns": int(len(trace)),
                    "topic": str(trace[0].get("concept_title", "") if trace else ""),
                    "rater_1_bla": "",
                    "rater_2_bla": "",
                    "rater_3_bla": "",
                    "majority_vote_bla": "",
                    "notes": "",
                }
            )

    _write_csv(
        csv_path,
        rating_rows,
        ["session_uid", "n_turns", "topic", "rater_1_bla", "rater_2_bla", "rater_3_bla", "majority_vote_bla", "notes"],
    )
    return {"sessions": len(packet_rows), "jsonl": jsonl_path, "csv": csv_path}


def _cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate ZEUS paper evaluation artifacts.")
    ap.add_argument("--task", type=str, default="all", choices=["all", "main", "ablation", "sensitivity", "convergence", "export_bla", "log_summary"])
    ap.add_argument("--out_dir", type=str, default=os.path.join("eval_reports", f"zeus_paper1_{_now_ts()}"))
    ap.add_argument("--trajectories", type=int, default=200)
    ap.add_argument("--turns", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_path", type=str, default="lab_log.jsonl")
    ap.add_argument("--sample_n", type=int, default=200)
    return ap.parse_args()


def main() -> None:
    args = _cli()
    out_dir = _ensure_dir(str(args.out_dir))
    cfg = SLEConfig(trajectories=int(args.trajectories), turns_per_trajectory=int(args.turns), seed=int(args.seed))

    if args.task == "log_summary":
        payload = log_summary(log_path=str(args.log_path))
        path = _write_json(os.path.join(out_dir, "log_summary.json"), payload)
        print(path)
        return

    if args.task == "export_bla":
        payload = export_bla_packet(log_path=str(args.log_path), out_dir=out_dir, sample_n=int(args.sample_n), seed=int(args.seed))
        path = _write_json(os.path.join(out_dir, "bla_packet_meta.json"), payload)
        print(path)
        return

    payload: Dict[str, Any] = {"task": str(args.task), "out_dir": str(out_dir), "timestamp": _now_ts()}
    if args.task in {"all", "main"}:
        payload["main"] = run_main_table(cfg=cfg, out_dir=out_dir, seed=int(args.seed))
    if args.task in {"all", "ablation"}:
        payload["ablation"] = run_ablation_table(cfg=cfg, out_dir=out_dir, seed=int(args.seed) + 100)
    if args.task in {"all", "sensitivity"}:
        payload["sensitivity"] = run_sensitivity_table(cfg=cfg, out_dir=out_dir, seed=int(args.seed) + 200)
    if args.task in {"all", "convergence"}:
        payload["convergence"] = run_convergence_export(cfg=cfg, out_dir=out_dir, seed=int(args.seed) + 300)

    meta_path = _write_json(os.path.join(out_dir, "run_meta.json"), payload)
    print(meta_path)


if __name__ == "__main__":
    main()
