"""Interactive CLI for onboarding and the learning cycle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from ..application.learning_cycle import LearningCycle
from ..infrastructure.configuration import ZeusConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ZEUS Next adaptive learning cycle")
    parser.add_argument("--state-dir", default="zeus_next_data")
    parser.add_argument("--content-dir", default=".")
    parser.add_argument("--profile", default="demo")
    parser.add_argument("--title", default="Core learning target")
    parser.add_argument("--domain", default="general")
    parser.add_argument("--answers-json", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cycle = LearningCycle(ZeusConfig(Path(args.state_dir), Path(args.content_dir), args.profile))
    profile = cycle.profile(args.profile)
    target = cycle.define_target(profile, args.title, args.domain)
    answers: Dict[str, str] | None = None
    if args.answers_json:
        answers = json.loads(Path(args.answers_json).read_text(encoding="utf-8"))
    baseline = cycle.run_baseline(profile, target, answers)
    if not baseline["completed"]:
        print(json.dumps(baseline, indent=2, ensure_ascii=False))
        print("Provide answers with --answers-json to complete the baseline.")
        return 0
    session = cycle.start_intervention(profile, target, baseline["result"])
    print(session.get("teaching_text", session.get("message", "No intervention available")))
    if session.get("gaps"):
        answer = input("\nYour post-intervention answer: ")
        result = cycle.complete_intervention(profile, answer)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
