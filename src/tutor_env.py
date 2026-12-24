"""
TutorEnv: explicit tutoring environment with LIVE and SIM modes.
World actions are discrete tutoring strategies; reward is learning progress + speed.
"""

import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from curriculum import Curriculum, ConceptQuiz

WORLD_ACTIONS = [
    "EXPLAIN_SIMPLE",
    "EXPLAIN_ANALOGY",
    "SOCRATIC_QUESTION",
    "GIVE_HINT",
    "GIVE_EXAMPLE",
    "ASK_CHECKPOINT_QUIZ",
    "REVIEW_PREREQ",
    "SPACED_RECALL",
    "CHANGE_DIFFICULTY_DOWN",
    "CHANGE_DIFFICULTY_UP",
    "SUMMARIZE_KEYPOINTS",
    "ASK_STUDENT_TO_TEACH_BACK",
    # New Psychological Actions:
    "ACTIVE_FLASHCARD_RECALL",
    "MNEMONIC_SCAFFOLD",
    "ELABORATIVE_INTERROGATION",
    "CONTRASTING_CASES",
    "WORKED_EXAMPLE_WALKTHROUGH",
    "FADED_WORKED_EXAMPLE",
    "SCENARIO_MAPPING",
    "ERROR_ANALYSIS",
    "TRADE_OFF_COMPARISON",
    "CAUSAL_TRACE",
    "CRITIQUE_SOLUTION",
    "SOCRATIC_CHALLENGE",
    "BOUNDARY_STRESS_TEST",
    "OPEN_DESIGN_PROPOSAL",
    "HYPOTHESIS_GENERATION",
    "PEDAGOGICAL_SYNTHESIS",
]
NUM_WORLD_ACTIONS = len(WORLD_ACTIONS)

ACTION_GAINS: Dict[str, float] = {
    "EXPLAIN_SIMPLE": 0.03,
    "EXPLAIN_ANALOGY": 0.025,
    "SOCRATIC_QUESTION": 0.02,
    "GIVE_HINT": 0.018,
    "GIVE_EXAMPLE": 0.03,
    "ASK_CHECKPOINT_QUIZ": 0.0,
    "REVIEW_PREREQ": 0.02,
    "SPACED_RECALL": 0.015,
    "CHANGE_DIFFICULTY_DOWN": 0.012,
    "CHANGE_DIFFICULTY_UP": -0.005,
    "SUMMARIZE_KEYPOINTS": 0.02,
    "ASK_STUDENT_TO_TEACH_BACK": 0.022,
    "ACTIVE_FLASHCARD_RECALL": 0.02,
    "MNEMONIC_SCAFFOLD": 0.021,
    "ELABORATIVE_INTERROGATION": 0.022,
    "CONTRASTING_CASES": 0.024,
    "WORKED_EXAMPLE_WALKTHROUGH": 0.032,
    "FADED_WORKED_EXAMPLE": 0.028,
    "SCENARIO_MAPPING": 0.026,
    "ERROR_ANALYSIS": 0.024,
    "TRADE_OFF_COMPARISON": 0.023,
    "CAUSAL_TRACE": 0.024,
    "CRITIQUE_SOLUTION": 0.021,
    "SOCRATIC_CHALLENGE": 0.018,
    "BOUNDARY_STRESS_TEST": 0.017,
    "OPEN_DESIGN_PROPOSAL": 0.02,
    "HYPOTHESIS_GENERATION": 0.021,
    "PEDAGOGICAL_SYNTHESIS": 0.025,
}


def _action_gain_by_name(action_name: str) -> float:
    return float(ACTION_GAINS.get(str(action_name or "").strip().upper(), 0.0))


def _coerce_concept_id(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        for item in value:
            coerced = _coerce_concept_id(item)
            if coerced:
                return coerced
        return ""
    if isinstance(value, dict):
        for key in ("concept_id", "id", "name", "title"):
            coerced = _coerce_concept_id(value.get(key))
            if coerced:
                return coerced
        return ""
    return str(value or "").strip()


@dataclass
class QuizResult:
    question_id: str
    correct: bool
    latency_sec: float
    attempt_count: int
    asked_at_step: int


@dataclass
class TutorObservation:
    student_text: str
    last_quiz_result: Optional[QuizResult]
    mastery_snapshot: Dict[str, float]
    student_profile_summary: str
    current_concept_id: str
    current_concept_title: str
    step_in_episode: int
    time_elapsed_sec: float

    def to_dict(self) -> Dict:
        return {
            "student_text": self.student_text,
            "last_quiz_result": None
            if self.last_quiz_result is None
            else {
                "question_id": self.last_quiz_result.question_id,
                "correct": bool(self.last_quiz_result.correct),
                "latency_sec": float(self.last_quiz_result.latency_sec),
                "attempt_count": int(self.last_quiz_result.attempt_count),
                "asked_at_step": int(self.last_quiz_result.asked_at_step),
            },
            "mastery_snapshot": dict(self.mastery_snapshot),
            "student_profile_summary": self.student_profile_summary,
            "current_concept_id": self.current_concept_id,
            "current_concept_title": self.current_concept_title,
            "step_in_episode": int(self.step_in_episode),
            "time_elapsed_sec": float(self.time_elapsed_sec),
        }


class SimulatedStudent:
    """
    Minimal simulated student for offline tests.
    Each concept has a latent knowledge scalar in [0, 1].
    """

    def __init__(self, curriculum: Curriculum, seed: Optional[int] = None):
        self.rng = random.Random(seed or 0)
        self.curriculum = curriculum
        self.knowledge: Dict[str, float] = {
            cid: self.rng.uniform(0.05, 0.35) for cid in curriculum.concept_ids()
        }
        self.confusion: float = 0.0
        self.latency_base: float = 1.5

    def _action_gain(self, action_name: str) -> float:
        return _action_gain_by_name(action_name)

    def respond(
        self, concept_id: str, action_name: str, quiz: Optional[ConceptQuiz]
    ) -> Tuple[str, Optional[QuizResult], float]:
        k = float(self.knowledge.get(concept_id, 0.1))
        lat_noise = self.rng.uniform(-0.25, 0.25)
        latency = max(0.5, self.latency_base + lat_noise + self.confusion * 0.6)

        if quiz is not None:
            prob_correct = max(0.05, min(0.95, k + self._action_gain(action_name)))
            correct = self.rng.random() < prob_correct
            text = quiz.correct_answer if correct else quiz.distractors[0]
            qr = QuizResult(
                question_id=quiz.question_id,
                correct=bool(correct),
                latency_sec=float(latency),
                attempt_count=1,
                asked_at_step=quiz.asked_at_step,
            )
            if correct:
                self.knowledge[concept_id] = min(1.0, k + 0.05)
                self.confusion = max(0.0, self.confusion - 0.05)
            else:
                self.confusion = min(1.0, self.confusion + 0.05)
            return text, qr, latency

        delta = self._action_gain(action_name)
        self.knowledge[concept_id] = min(1.0, k + delta)
        self.confusion = max(0.0, self.confusion - delta * 0.5)

        base_resp = {
            "EXPLAIN_SIMPLE": "Got it, that makes sense.",
            "EXPLAIN_ANALOGY": "The analogy helps me see it.",
            "SOCRATIC_QUESTION": "Let me think about that...",
            "GIVE_HINT": "Thanks for the hint.",
            "GIVE_EXAMPLE": "Example clarified it.",
            "ASK_CHECKPOINT_QUIZ": "I'm ready for a checkpoint question.",
            "REVIEW_PREREQ": "I think I remember the prereq now.",
            "SPACED_RECALL": "I can recall the key idea.",
            "CHANGE_DIFFICULTY_DOWN": "This level feels easier.",
            "CHANGE_DIFFICULTY_UP": "Challenging but okay.",
            "SUMMARIZE_KEYPOINTS": "Summary was helpful.",
            "ASK_STUDENT_TO_TEACH_BACK": "I'll try to restate it.",
            "ACTIVE_FLASHCARD_RECALL": "I'm trying to recall it from memory.",
            "MNEMONIC_SCAFFOLD": "That memory trick helps me keep it straight.",
            "ELABORATIVE_INTERROGATION": "Explaining why made it clearer.",
            "CONTRASTING_CASES": "Comparing those cases clarified the difference.",
            "WORKED_EXAMPLE_WALKTHROUGH": "The full walkthrough made the steps clear.",
            "FADED_WORKED_EXAMPLE": "Finishing the last steps helped me practice.",
            "SCENARIO_MAPPING": "Mapping it to a real scenario made it click.",
            "ERROR_ANALYSIS": "Finding the mistake helped me understand better.",
            "TRADE_OFF_COMPARISON": "The trade-off comparison helped me choose better.",
            "CAUSAL_TRACE": "Tracing the cause and effect made sense.",
            "CRITIQUE_SOLUTION": "Critiquing the solution exposed weak points.",
            "SOCRATIC_CHALLENGE": "That challenge made me justify my reasoning.",
            "BOUNDARY_STRESS_TEST": "Testing the edge cases improved my understanding.",
            "OPEN_DESIGN_PROPOSAL": "Designing my own approach was useful.",
            "HYPOTHESIS_GENERATION": "Proposing a hypothesis helped me think deeper.",
            "PEDAGOGICAL_SYNTHESIS": "Teaching it simply helped me consolidate it.",
        }.get(action_name, "Okay.")

        return base_resp, None, latency

    def mastery(self, concept_id: str) -> float:
        return float(self.knowledge.get(concept_id, 0.0))


class TutorEnv:
    """
    Environment where the tutor's actions are world actions.
    LIVE mode expects human responses; SIM mode uses SimulatedStudent.
    """

    def __init__(
        self,
        curriculum: Curriculum,
        mode: str = "LIVE",
        curiosity_lambda: float = 0.2,
        stuck_window: int = 5,
        ineffective_k: int = 3,
        seed: Optional[int] = None,
    ):
        self.curriculum = curriculum
        self.mode = mode.upper()
        self.curiosity_lambda = float(curiosity_lambda)
        self.stuck_window = int(stuck_window)
        self.ineffective_k = int(ineffective_k)
        self.rng = random.Random(seed or 0)

        self.student = SimulatedStudent(curriculum, seed=seed) if self.mode == "SIM" else None
        self.episode_id = f"ep-{int(time.time())}-{self.rng.randint(0, 9999)}"
        self.session_start = time.time()
        self.step_in_episode = 0
        self.episode_start = time.time()
        self.learning_order_mode: str = "curriculum"
        self.learning_order_sequence: List[str] = []
        self.current_concept_id = curriculum.first_concept_id()
        self.latency_ema = 1.5
        self.mastery: Dict[str, float] = {cid: 0.0 for cid in curriculum.concept_ids()}
        self.last_quiz_result: Optional[QuizResult] = None
        self.pending_quiz: Optional[ConceptQuiz] = None
        self.last_action_id: Optional[int] = None
        self.last_reward_components: Dict[str, float] = {}
        self.history_quiz: List[bool] = []
        self.history_mastery_gain: List[float] = []
        self.recent_actions: List[int] = []
        self.pending_info_gain: float = 0.0
        self.auto_advance_enabled: bool = True
        self.set_learning_order(mode="curriculum", sequence=None, jump_to_start=False)

    def _normalize_learning_order_mode(self, mode: Optional[str]) -> str:
        m = str(mode or "").strip().lower()
        if m in {"connectivity", "ranked", "graph", "graph_ranked", "degree"}:
            return "connectivity"
        return "curriculum"

    def _curriculum_concept_ids(self) -> List[str]:
        out: List[str] = []
        for c in list(getattr(self.curriculum, "concepts", []) or []):
            cid = _coerce_concept_id(getattr(c, "concept_id", ""))
            if cid:
                out.append(cid)
        return out

    def _ordered_concept_ids(self) -> List[str]:
        base = self._curriculum_concept_ids()
        if self.learning_order_mode != "connectivity":
            return base
        base_set = set(base)
        seq = [cid for cid in list(self.learning_order_sequence or []) if cid in base_set]
        if not seq:
            return base
        seen = set(seq)
        for cid in base:
            if cid not in seen:
                seq.append(cid)
                seen.add(cid)
        return seq

    def _start_concept_id(self) -> str:
        ordered = self._ordered_concept_ids()
        if ordered:
            return ordered[0]
        return self.curriculum.first_concept_id()

    def _next_concept_by_mode(self, current_id: str, mastery: Dict[str, float]) -> Optional[str]:
        ordered = self._ordered_concept_ids()
        if not ordered:
            return self.curriculum.next_concept(current_id, mastery)

        cur = _coerce_concept_id(current_id)
        if cur not in ordered:
            for cid in ordered:
                if float(mastery.get(cid, 0.0) or 0.0) < 0.8:
                    return cid
            return None

        idx = ordered.index(cur)
        for cid in ordered[idx + 1 :]:
            if float(mastery.get(cid, 0.0) or 0.0) < 0.8:
                return cid
        for cid in ordered:
            if float(mastery.get(cid, 0.0) or 0.0) < 0.8:
                return cid
        return None

    def set_learning_order(self, mode: Optional[str], sequence: Optional[List[str]] = None, jump_to_start: bool = False) -> str:
        chosen = self._normalize_learning_order_mode(mode)
        base = self._curriculum_concept_ids()
        base_set = set(base)

        seq: List[str] = []
        if chosen == "connectivity":
            seen = set()
            for raw in list(sequence or []):
                cid = _coerce_concept_id(raw)
                if not cid or cid in seen or cid not in base_set:
                    continue
                seen.add(cid)
                seq.append(cid)
            for cid in base:
                if cid not in seen:
                    seq.append(cid)
                    seen.add(cid)
        else:
            seq = list(base)

        self.learning_order_mode = chosen
        self.learning_order_sequence = seq

        if jump_to_start:
            start = self._start_concept_id()
            if start:
                self.current_concept_id = start
            self.pending_quiz = None
            self.last_action_id = None
            self.pending_info_gain = 0.0
            self.history_quiz = []
            self.history_mastery_gain = []
            self.recent_actions = []
            self.step_in_episode = 0
            self.episode_start = time.time()
        elif _coerce_concept_id(self.current_concept_id) not in set(self._ordered_concept_ids()):
            self.current_concept_id = self._start_concept_id()

        return self.learning_order_mode

    def reset(self, concept_id: Optional[str] = None):
        self.step_in_episode = 0
        self.episode_start = time.time()
        self.current_concept_id = _coerce_concept_id(concept_id) or self._start_concept_id()
        self.last_quiz_result = None
        self.pending_quiz = None
        self.last_action_id = None
        self.last_reward_components = {}
        self.history_quiz = []
        self.history_mastery_gain = []
        self.recent_actions = []
        self.pending_info_gain = 0.0
        if self.student is not None:
            self.student = SimulatedStudent(self.curriculum, seed=int(self.rng.randint(0, 1e6)))

    def _stuck_flags(self, mastery_gain: float, latency: float) -> Tuple[bool, bool]:
        confused = mastery_gain < 0.0
        window = self.history_quiz[-self.stuck_window :] if self.history_quiz else []
        stuck_quiz = window.count(False) >= 3 if window else False
        stuck_mastery = sum(self.history_mastery_gain[-6:]) < 0.01 if len(self.history_mastery_gain) >= 6 else False
        stuck_latency = False
        if len(self.history_mastery_gain) >= 4:
            stuck_latency = latency > self.latency_ema * 1.1
        stuck = stuck_quiz or stuck_mastery or stuck_latency
        return stuck, confused

    @staticmethod
    def _live_response_quality(student_text: str) -> float:
        text = str(student_text or "").strip().lower()
        if not text:
            return 0.25
        toks = re.findall(r"[a-z0-9_]+", text)
        n_tok = len(toks)
        elaboration = min(1.0, float(n_tok) / 28.0)
        positive_markers = (
            "because",
            "therefore",
            "so ",
            "thus",
            "example",
            "means",
            "i think",
            "it works",
            "step",
        )
        negative_markers = (
            "idk",
            "i don't know",
            "dont know",
            "not sure",
            "confused",
            "maybe",
            "?",
        )
        pos_hits = sum(1 for m in positive_markers if m in text)
        neg_hits = sum(1 for m in negative_markers if m in text)
        has_math = bool(re.search(r"[=+\-*/^<>]", text) and re.search(r"\d", text))
        quality = (
            0.40
            + 0.30 * float(elaboration)
            + 0.06 * float(min(3, pos_hits))
            - 0.08 * float(min(3, neg_hits))
            + (0.05 if has_math else 0.0)
        )
        return float(max(0.05, min(0.95, quality)))

    def _estimate_live_mastery_after(
        self,
        *,
        prev_mastery: float,
        action_name: str,
        student_text: str,
        latency_sec: float,
    ) -> float:
        base_gain = _action_gain_by_name(action_name)
        quality = self._live_response_quality(student_text)
        lat = max(0.5, float(latency_sec))
        lat_ratio = float(max(0.60, min(1.30, float(self.latency_ema) / lat)))
        delta = float(base_gain) * float(0.55 + 0.75 * quality) * float(lat_ratio)
        if quality < 0.30:
            delta -= 0.012
        elif quality > 0.72:
            delta += 0.006

        retrieval_actions = {"ASK_CHECKPOINT_QUIZ", "SPACED_RECALL", "ASK_STUDENT_TO_TEACH_BACK", "ACTIVE_FLASHCARD_RECALL"}
        if action_name in retrieval_actions:
            delta += 0.004 * float(max(0.0, quality - 0.50))

        new_mastery = float(prev_mastery) + float(delta)
        return float(max(0.0, min(1.0, new_mastery)))

    def _reward(
        self,
        mastery_gain: float,
        quiz_bonus: float,
        speed_bonus: float,
        stuck_penalty: float,
        ineffective_penalty: float,
        info_gain: float,
    ) -> float:
        return (
            1.5 * mastery_gain
            + 0.7 * quiz_bonus
            + 0.2 * speed_bonus
            - stuck_penalty
            - ineffective_penalty
            + self.curiosity_lambda * info_gain
        )

    def _render_tutor_message(self, action_id: int, quiz: Optional[ConceptQuiz]) -> str:
        name = WORLD_ACTIONS[action_id]
        concept = self.curriculum.get_concept(self.current_concept_id)
        title = concept.title if concept else "the topic"
        msg = ""
        if name == "EXPLAIN_SIMPLE":
            msg = f"Let me explain {title} in simple terms."
        elif name == "EXPLAIN_ANALOGY":
            msg = f"Here's an analogy for {title}."
        elif name == "SOCRATIC_QUESTION":
            msg = f"What do you think is the key idea behind {title}?"
        elif name == "GIVE_HINT":
            msg = f"Hint: focus on the core relation in {title}."
        elif name == "GIVE_EXAMPLE":
            msg = f"Example time: consider this scenario about {title}."
        elif name == "ASK_CHECKPOINT_QUIZ":
            if quiz is not None:
                msg = f"Checkpoint quiz on {title}: {quiz.question}"
            else:
                msg = f"Checkpoint quiz on {title}: answer the next question carefully."
        elif name == "REVIEW_PREREQ":
            prereq = (concept.prereqs[0] if concept and concept.prereqs else "a prerequisite")
            msg = f"Let's review {prereq} quickly."
        elif name == "SPACED_RECALL":
            msg = f"Can you recall the main point of {title} without looking?"
        elif name == "CHANGE_DIFFICULTY_DOWN":
            msg = f"Let's slow down and make {title} easier."
        elif name == "CHANGE_DIFFICULTY_UP":
            msg = f"Let's push a bit harder on {title}."
        elif name == "SUMMARIZE_KEYPOINTS":
            msg = f"Here are the key points for {title}."
        elif name == "ASK_STUDENT_TO_TEACH_BACK":
            msg = f"Try to teach {title} back to me in your own words."
        elif name == "ACTIVE_FLASHCARD_RECALL":
            msg = f"Quick recall on {title}: define the core idea from memory only."
        elif name == "MNEMONIC_SCAFFOLD":
            msg = f"Let's build a mnemonic scaffold to remember {title}."
        elif name == "ELABORATIVE_INTERROGATION":
            msg = f"Why does {title} work this way? Explain the mechanism."
        elif name == "CONTRASTING_CASES":
            msg = f"Let's compare two similar cases of {title} and spot the key difference."
        elif name == "WORKED_EXAMPLE_WALKTHROUGH":
            msg = f"I'll walk through a full worked example for {title}, step by step."
        elif name == "FADED_WORKED_EXAMPLE":
            msg = f"Here's a partially solved {title} problem; you complete the final steps."
        elif name == "SCENARIO_MAPPING":
            msg = f"Map {title} to a real-world scenario and align each variable."
        elif name == "ERROR_ANALYSIS":
            msg = f"Find and correct the subtle error in this {title} solution."
        elif name == "TRADE_OFF_COMPARISON":
            msg = f"Compare two strategies for {title} and evaluate their trade-offs."
        elif name == "CAUSAL_TRACE":
            msg = f"Trace the causal chain in {title}: what changes first, and what follows?"
        elif name == "CRITIQUE_SOLUTION":
            msg = f"Critique this {title} solution for validity, efficiency, and constraints."
        elif name == "SOCRATIC_CHALLENGE":
            msg = f"Defend your assumption about {title} using definitions or equations."
        elif name == "BOUNDARY_STRESS_TEST":
            msg = f"Stress-test {title} at extreme boundary conditions."
        elif name == "OPEN_DESIGN_PROPOSAL":
            msg = f"Propose an original design approach for {title} under clear constraints."
        elif name == "HYPOTHESIS_GENERATION":
            msg = f"Given this anomaly in {title}, propose a plausible hypothesis."
        elif name == "PEDAGOGICAL_SYNTHESIS":
            msg = f"Explain {title} as if teaching a beginner in very simple language."
        else:
            msg = f"Let's keep working on {title}."
        return msg

    def _obs(self, student_text: str) -> TutorObservation:
        concept = self.curriculum.get_concept(self.current_concept_id)
        mastery = dict(self.mastery)
        return TutorObservation(
            student_text=student_text,
            last_quiz_result=self.last_quiz_result,
            mastery_snapshot=mastery,
            student_profile_summary=self.curriculum.student_profile_summary(mastery),
            current_concept_id=self.current_concept_id,
            current_concept_title=concept.title if concept else "",
            step_in_episode=self.step_in_episode,
            time_elapsed_sec=self.time_elapsed_sec,
        )

    def consume_student_turn(
        self,
        student_text: str,
        latency_sec: Optional[float] = None,
        info_gain_override: Optional[float] = None,
        mastery_after: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Update mastery + reward for the previously applied action (if any).
        Returns reward components for logging/updating policy.
        """
        if latency_sec is None:
            latency_sec = 1.5
        self.current_concept_id = _coerce_concept_id(self.current_concept_id) or self._start_concept_id()
        prev_mastery = float(self.mastery.get(self.current_concept_id, 0.0))
        mastery_gain = 0.0
        quiz_bonus = 0.0
        new_mastery = prev_mastery

        if mastery_after is not None:
            new_mastery = max(new_mastery, float(mastery_after))

        if self.pending_quiz is not None:
            correct = self.curriculum.evaluate_quiz_answer(self.pending_quiz, student_text)
            qr = QuizResult(
                question_id=self.pending_quiz.question_id,
                correct=bool(correct),
                latency_sec=float(latency_sec),
                attempt_count=1,
                asked_at_step=self.pending_quiz.asked_at_step,
            )
            self.last_quiz_result = qr
            self.history_quiz.append(bool(correct))
            if correct:
                new_mastery = min(1.0, new_mastery + 0.08)
                quiz_bonus = 1.0
            else:
                new_mastery = max(0.0, new_mastery - 0.02)
                quiz_bonus = -1.0
            self.pending_quiz = None
        elif mastery_after is None and self.mode == "LIVE":
            if self.last_action_id is not None and 0 <= int(self.last_action_id) < len(WORLD_ACTIONS):
                action_name = str(WORLD_ACTIONS[int(self.last_action_id)])
                new_mastery = self._estimate_live_mastery_after(
                    prev_mastery=float(prev_mastery),
                    action_name=action_name,
                    student_text=student_text,
                    latency_sec=float(latency_sec),
                )

        mastery_gain = new_mastery - prev_mastery
        self.mastery[self.current_concept_id] = new_mastery

        self.latency_ema = 0.8 * self.latency_ema + 0.2 * float(latency_sec)
        speed_bonus = 0.2 if float(latency_sec) < self.latency_ema else 0.0

        stuck, confused = self._stuck_flags(mastery_gain, float(latency_sec))
        stuck_penalty = 0.5 if stuck else (0.2 if confused else 0.0)

        ineffective_penalty = 0.0
        if (
            self.last_action_id is not None
            and self.recent_actions.count(self.last_action_id) >= self.ineffective_k
            and mastery_gain <= 0.0
        ):
            ineffective_penalty = 0.3

        info_gain = float(info_gain_override if info_gain_override is not None else self.pending_info_gain)
        total = self._reward(
            mastery_gain=mastery_gain,
            quiz_bonus=quiz_bonus,
            speed_bonus=speed_bonus,
            stuck_penalty=stuck_penalty,
            ineffective_penalty=ineffective_penalty,
            info_gain=info_gain,
        )

        self.history_mastery_gain.append(mastery_gain)
        self.history_mastery_gain = self.history_mastery_gain[-20:]

        self.last_reward_components = {
            "acc_gain": float(mastery_gain),
            "quiz": float(quiz_bonus),
            "speed": float(speed_bonus),
            "stuck": float(stuck_penalty),
            "ineffective": float(ineffective_penalty),
            "curiosity": float(info_gain),
        }
        return self.last_reward_components | {"reward_total": float(total)}

    def apply_tutor_action(
        self,
        action_id: int,
        planner_action_id: Optional[int] = None,
        info_gain: float = 0.0,
        quiz: Optional[ConceptQuiz] = None,
    ) -> Dict[str, str]:
        self.step_in_episode += 1
        self.recent_actions.append(int(action_id))
        self.recent_actions = self.recent_actions[-10:]
        self.pending_info_gain = float(info_gain)
        self.last_action_id = int(action_id)

        if quiz is None and WORLD_ACTIONS[action_id] == "ASK_CHECKPOINT_QUIZ":
            quiz = self.curriculum.make_quiz(self.current_concept_id, asked_at_step=self.step_in_episode)
            self.pending_quiz = quiz

        tutor_message = self._render_tutor_message(action_id, quiz)
        if quiz is not None:
            self.pending_quiz = quiz

        # advance curriculum when mastery is high (can be disabled by controller)
        if bool(getattr(self, "auto_advance_enabled", True)):
            if self.mastery.get(self.current_concept_id, 0.0) >= 0.8:
                nxt = self._next_concept_by_mode(self.current_concept_id, self.mastery)
                if nxt is not None:
                    self.current_concept_id = nxt

        return {"tutor_message": tutor_message, "planner_action_name": WORLD_ACTIONS[planner_action_id] if planner_action_id is not None else None}

    def step_sim(self, action_id: int, planner_action_id: Optional[int] = None) -> Tuple[Dict, float, bool, Dict]:
        """
        One-step SIM loop: tutor acts, simulated student responds immediately.
        """
        if self.student is None:
            raise ValueError("SIM mode only")

        quiz = None
        if WORLD_ACTIONS[action_id] == "ASK_CHECKPOINT_QUIZ":
            quiz = self.curriculum.make_quiz(self.current_concept_id, asked_at_step=self.step_in_episode + 1)
        apply_info = self.apply_tutor_action(action_id, planner_action_id=planner_action_id, info_gain=0.0, quiz=quiz)
        student_text, qr, latency = self.student.respond(self.current_concept_id, WORLD_ACTIONS[action_id], quiz)
        reward_info = self.consume_student_turn(
            student_text,
            latency_sec=latency,
            mastery_after=self.student.mastery(self.current_concept_id),
        )
        obs = self._obs(student_text).to_dict()
        done = self.step_in_episode >= self.curriculum.max_steps_per_episode
        info = {
            "reward_components": self.last_reward_components,
            "tutor_message": apply_info.get("tutor_message", ""),
            "student_response": student_text,
            "quiz_asked": quiz is not None,
        }
        return obs, float(reward_info["reward_total"]), bool(done), info

    @property
    def mastery_snapshot(self) -> Dict[str, float]:
        return dict(self.mastery)

    @property
    def time_elapsed_sec(self) -> float:
        return float(max(0.0, time.time() - float(self.session_start)))
