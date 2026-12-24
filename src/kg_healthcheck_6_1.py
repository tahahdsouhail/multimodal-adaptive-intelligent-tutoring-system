"""
kg_healthcheck_6_1.py
Lightweight KG pack validation wrapper using pack_reader_3_0.py.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, List


def run_kg_healthcheck(kg_dir: str) -> Dict[str, Any]:
    report: Dict[str, Any] = {"ok": False, "missing_files": [], "warnings": [], "stats": {}}
    if not kg_dir:
        report["warnings"].append("kg_dir missing")
        return report
    pack_path = os.path.join(kg_dir, "tutor_pack.json")
    if not os.path.exists(pack_path):
        # find any tutor_pack*.json
        matches = glob.glob(os.path.join(kg_dir, "tutor_pack*.json"))
        pack_path = matches[0] if matches else ""
    if not pack_path or not os.path.exists(pack_path):
        report["missing_files"].append("tutor_pack.json")
        return report
    try:
        import importlib

        pr = importlib.import_module("pack_reader_3_0")
        pack = pr.load_pack(pack_path)
        stats = pr.pack_health_report(pack, pack_path)
        report["stats"] = stats
        report["ok"] = True
    except Exception as exc:
        report["warnings"].append(f"pack_reader failed: {exc}")
    # non-pack artifacts
    for fn in ["tutor_ready.json", "ranked_chunks.txt", "ranked_summary.txt"]:
        if not os.path.exists(os.path.join(kg_dir, fn)):
            report["missing_files"].append(fn)
    return report
