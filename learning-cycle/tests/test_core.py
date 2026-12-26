from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zeus.application.learning_cycle import LearningCycle
from zeus.domain.assessment import AssessmentPurpose
from zeus.domain.concept_graph import Concept, ConceptGraph
from zeus.domain.events import LearningEvent
from zeus.infrastructure.configuration import ZeusConfig
from zeus.infrastructure.event_store import EventStore
from zeus.knowledge.kg_repository import KnowledgeRepository
from zeus.learning.intervention_effectiveness import EffectivenessModel
from zeus.learning.knowledge_tracing import BayesianKnowledgeTracer
from zeus.learning.spaced_repetition import SpacedRepetitionScheduler


class DomainTests(unittest.TestCase):
    def test_bkt_correct_and_incorrect_updates(self) -> None:
        tracer = BayesianKnowledgeTracer()
        before = tracer.state_for("c").p_mastery
        after_correct = tracer.observe("c", 1.0).p_mastery
        after_incorrect = tracer.observe("c", 0.0).p_mastery
        self.assertGreater(after_correct, before)
        self.assertLess(after_incorrect, after_correct)

    def test_effectiveness_online_mean(self) -> None:
        model = EffectivenessModel()
        model.update("worked_example", 0.2)
        model.update("worked_example", 0.4)
        mean, confidence = model.estimate("worked_example")
        self.assertAlmostEqual(mean, 0.3)
        self.assertGreater(confidence, 0.0)

    def test_spaced_repetition_due_item(self) -> None:
        scheduler = SpacedRepetitionScheduler()
        scheduler.add("review:c", "c")
        self.assertEqual(["c"], [item.concept_id for item in scheduler.due()])


class InfrastructureTests(unittest.TestCase):
    def test_event_store_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = EventStore(Path(directory) / "events.jsonl")
            store.append(LearningEvent("test", "learner", {"value": 3}))
            rows = list(store.read())
            self.assertEqual(1, len(rows))
            self.assertEqual("test", rows[0].event_type)


class CycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        graph = ConceptGraph()
        graph.add(Concept("c", "Concept", "A concept explains an idea that can be used to solve a problem.", claims=["The idea can be applied."]))
        repository = KnowledgeRepository(graph)
        repository.retriever.add("source:c", "A concept explains an idea that can be used to solve a problem.", concept_ids=["c"])
        self.cycle = LearningCycle(ZeusConfig(state_dir=Path(self.temp.name), content_dir=Path(self.temp.name), profile_id="test"), repository=repository)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_full_cycle_creates_gap_and_measures_lift(self) -> None:
        profile = self.cycle.profile("test", {"interests": ["engineering"], "learning_preferences": ["worked_example"]})
        target = self.cycle.define_target(profile, "Concepts", "general", [{"objective_id": "obj", "description": "Explain the concept", "concept_ids": ["c"], "target_bloom": 1}])
        item = self.cycle.benchmark.build_baseline(target, self.cycle.repository.graph, 1).items[0]
        baseline = self.cycle.run_baseline(profile, target, {item.item_id: "I do not know yet"})
        session = self.cycle.start_intervention(profile, target, baseline["result"])
        self.assertTrue(session["gaps"])
        completed = self.cycle.complete_intervention(profile, "A concept explains an idea that can be used to solve a problem.")
        self.assertGreaterEqual(completed["post_result"]["score"], completed["outcome"]["pre_score"])
        self.assertTrue((Path(self.temp.name) / "events.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
