"""Single coordinator for the complete adaptive-learning cycle."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

from ..domain.assessment import AssessmentItem
from ..domain.events import LearningEvent
from ..domain.intervention import InterventionOutcome
from ..domain.learning_target import LearningTarget
from ..domain.learner_profile import LearnerProfile
from ..infrastructure.configuration import ZeusConfig
from ..infrastructure.event_store import EventStore
from ..infrastructure.profile_repository import ProfileRepository
from ..knowledge.grounding import GroundingService
from ..knowledge.kg_repository import KnowledgeRepository
from ..generation.response_planner import ResponsePlanner
from ..learning.intervention_effectiveness import EffectivenessModel
from .assessment_service import AssessmentService
from .benchmark_service import BenchmarkService
from .benchmark_report import BenchmarkReportBuilder
from .cognitive_profile import CognitiveProfileEstimator
from .gap_analysis_service import GapAnalysisService
from .intervention_engine import InterventionEngine
from .onboarding_service import OnboardingService
from .profile_update_service import ProfileUpdateService
from .progression_service import ProgressionService
from .target_service import TargetService


class LearningCycle:
    def __init__(self, config: ZeusConfig | None = None, *, repository: KnowledgeRepository | None = None):
        self.config = config or ZeusConfig()
        self.config.prepare()
        self.repository = repository or KnowledgeRepository.from_path(self.config.content_dir)
        self.grounding = GroundingService(self.repository)
        self.profile_repository = ProfileRepository(self.config.state_dir / "profiles")
        self.event_store = EventStore(self.config.state_dir / "events.jsonl")
        self.onboarding = OnboardingService()
        self.target_service = TargetService()
        self.benchmark = BenchmarkService(self.config.assessment_pass_threshold)
        self.assessment = AssessmentService(self.benchmark)
        self.benchmark_reports = BenchmarkReportBuilder()
        self.cognitive_profile = CognitiveProfileEstimator()
        self.gaps = GapAnalysisService()
        self.effectiveness = EffectivenessModel()
        self.interventions = InterventionEngine(self.effectiveness)
        self.progression = ProgressionService()
        self.profile_updates = ProfileUpdateService()
        self.responses = ResponsePlanner()
        self.active: Dict[str, Dict[str, Any]] = {}

    def profile(self, learner_id: str, answers: Dict[str, Any] | None = None) -> LearnerProfile:
        profile = self.profile_repository.load_profile(learner_id)
        if answers:
            profile = self.onboarding.create_profile(learner_id, answers)
        self._save(profile)
        self._event("profile_created_or_loaded", profile.learner_id, {"profile": profile.to_dict()})
        return profile

    def define_target(self, profile: LearnerProfile, title: str, domain: str, objectives: List[Dict[str, Any]] | None = None, **metadata: Any) -> LearningTarget:
        target = self.target_service.create_target(title, domain, objectives, **metadata)
        profile.active_target_id = target.target_id
        self._save(profile, target=target.to_dict())
        self._event("learning_target_defined", profile.learner_id, {"target": target.to_dict()})
        return target

    def run_baseline(self, profile: LearnerProfile, target: LearningTarget, answers: Dict[str, str] | None = None) -> Dict[str, Any]:
        report = self.benchmark.build_baseline(target, self.repository.graph, self.config.benchmark_items_per_objective)
        if answers is None:
            return {"report": report.to_dict(), "completed": False}
        results = [self.benchmark.grade(item, answers.get(item.item_id, "")) for item in report.items]
        result = self.benchmark.summarize_baseline(target, report.items, results)
        for row in results:
            self.profile_updates.apply_assessment(profile, row, self.progression)
        cognitive = self.cognitive_profile.update_from_results(profile, results)
        self._save(profile, target=target.to_dict(), benchmark=result.to_dict(), benchmark_report=self.benchmark_reports.build(result), cognitive_profile=cognitive, progression=self._state())
        self._event("baseline_benchmark_completed", profile.learner_id, {"benchmark": result.to_dict()})
        return {"report": report.to_dict(), "result": result.to_dict(), "benchmark_report": self.benchmark_reports.build(result), "completed": True}

    def start_intervention(self, profile: LearnerProfile, target: LearningTarget, benchmark_result: Dict[str, Any]) -> Dict[str, Any]:
        benchmark = self.assessment.result_from_dict(benchmark_result)
        gaps = self.gaps.analyze(target, benchmark, self.repository.graph, profile)
        if not gaps:
            return {"gaps": [], "message": "The baseline meets the target thresholds; schedule review or increase the target Bloom level."}
        gap = gaps[0]
        intervention = self.interventions.select(gap, target, profile)
        grounding = self.grounding.get(intervention.concept_id, query=target.title)
        baseline_items = self.benchmark.build_baseline(target, self.repository.graph, self.config.benchmark_items_per_objective).items
        pre_item = next((row for row in baseline_items if row.concept_id == gap.concept_id), None)
        if pre_item is None:
            pre_item = baseline_items[0]
        post_item = self.benchmark.build_matched_post_item(pre_item, intervention_id=intervention.intervention_id, target_bloom=intervention.target_bloom)
        plan, teaching_text = self.responses.teach(intervention, grounding, profile)
        session = {
            "profile_id": profile.learner_id,
            "target": target.to_dict(),
            "benchmark": benchmark.to_dict(),
            "gaps": [gap.to_dict() for gap in gaps],
            "intervention": intervention.to_dict(),
            "pre_item": pre_item.to_dict(),
            "post_item": post_item.to_dict(),
            "response_plan": plan.to_dict(),
            "teaching_text": teaching_text,
        }
        self.active[profile.learner_id] = session
        self._event("intervention_started", profile.learner_id, session)
        return session

    def complete_intervention(self, profile: LearnerProfile, post_answer: str, *, feedback: float | None = None, duration_seconds: float = 0.0, behavioral_signal_summary: Dict[str, float] | None = None) -> Dict[str, Any]:
        session = self.active.get(profile.learner_id)
        if session is None:
            raise RuntimeError("No active intervention for this learner")
        post_item = self.assessment.item_from_dict(session["post_item"])
        post_result = self.benchmark.grade(post_item, post_answer, duration_seconds=duration_seconds)
        pre_results = list(session["benchmark"]["item_results"])
        pre_result = next((row for row in pre_results if row["item_id"] == session["pre_item"]["item_id"]), pre_results[0] if pre_results else None)
        if pre_result is None:
            raise RuntimeError("Intervention has no paired pre-result")
        pre_score = float(pre_result.get("score", 0.0))
        lift = post_result.score - pre_score
        outcome = InterventionOutcome(
            intervention_id=session["intervention"]["intervention_id"],
            gap_id=session["intervention"]["target_gap_id"],
            concept_id=session["intervention"]["concept_id"],
            pre_result_id=str(pre_result["item_id"]),
            post_result_id=post_result.item_id,
            pre_score=pre_score,
            post_score=post_result.score,
            adjusted_lift=lift,
            confidence=min(post_result.confidence, 0.90),
            duration_seconds=duration_seconds,
            learner_feedback=feedback,
            behavioral_signal_summary=dict(behavioral_signal_summary or {}),
            evidence_ids=[post_result.evidence_id],
        )
        self.effectiveness.update(session["intervention"]["technique"], lift)
        self.profile_updates.apply_assessment(profile, post_result, self.progression)
        self.profile_updates.apply_intervention_outcome(profile, outcome)
        self._save(profile, effectiveness=self.effectiveness.snapshot(), progression=self._state())
        self._event("intervention_completed", profile.learner_id, {"outcome": outcome.to_dict(), "post_result": post_result.to_dict()})
        del self.active[profile.learner_id]
        return {"outcome": outcome.to_dict(), "post_result": post_result.to_dict(), "effectiveness": self.effectiveness.snapshot()}

    def _state(self) -> Dict[str, Any]:
        return {"bkt": self.progression.tracer.snapshot(), "spaced_repetition": self.progression.scheduler.snapshot(), "progress": {key: value.to_dict() for key, value in self.progression.progress.items()}}

    def _save(self, profile: LearnerProfile, **state: Any) -> None:
        self.profile_repository.save_profile(profile, **state)

    def _event(self, event_type: str, learner_id: str, payload: Dict[str, Any]) -> None:
        self.event_store.append(LearningEvent(event_type=event_type, learner_id=learner_id, payload=payload))
