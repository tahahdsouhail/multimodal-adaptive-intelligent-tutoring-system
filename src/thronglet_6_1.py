"""
Thronglet 6.1: planner-first tutor with KG grounding, Bloom policy, and LLM generation.
Adds intent+assessment layers without modifying existing modules.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from thronglet_5_1 import ZeusKernel
from planner import ActionEmbeddingWorld
from planner_6_1 import BeamPlanner61 as BeamPlanner
from tutor_env import WORLD_ACTIONS, NUM_WORLD_ACTIONS
from tutor_env_6_1 import TutorEnv61
from cerebellum_6_1 import Cerebellum61
from parietal_6_1 import Parietal61
from hippocampus_6_1 import Hippocampus61
from thalamus_6_1 import Thalamus61
from tools_6_1 import (
    CalculatorTool,
    PythonSandboxTool,
    LocalTextSearchTool,
    CurriculumEditorTool,
    MemoryTool,
    WebSearchTool61,
    FileReadTool61,
    FileWriteTool61,
    FileAppendTool61,
    FileListTool61,
)
from tool_agent_6_1 import ToolAgent61, ToolCall
from task_router_6_1 import TaskRouter61
from tasks_6_1 import TaskContext
from skill_library_6_1 import SkillLibrary61
from outcome_model_6_1 import OutcomePredictor
from contracts_6_1 import (
    BloomLevel,
    BloomState,
    EvidenceSnippet,
    KGContext,
    StudentProfile,
    TutorTurn,
)
from kg_provider_6_1 import KGProvider, FileKGProvider
from bloom_policy_6_1 import choose_policy, initial_level_from_diagnostic
from bloom_sequence_planner_6_1 import (
    BloomSequenceExecutor61,
    BloomSequencePlan,
    BloomSequencePlanner61,
)
from intent_builder_6_1 import IntentBuilder61
from assessment_6_1 import AssessmentFactory, Grader
from prompt_builder_6_1 import PromptBuilder
from llm_6_1 import NullLLM, make_llm_from_env
from zeus_thought_6_1 import ZeusThoughtBuilder, SpeechStyle
from zeus_thought_renderer_6_1 import ZeusThoughtRenderer
from assessment_6_1 import RubricResult
from contracts_6_1 import AssessmentSpec
from zeusconstraints import ZeusConstraints, ConstraintResult
from imagination_adapter_6_1 import ImaginationAdapter61
from student_state_vector_6_1 import build_state_vector
from zeus_policy_middleware_6_1 import ZeusPolicyMiddleware61
from zeuscharacter import ResponsePlan
from dmn_controller_6_1 import DMNController61
from gp_policy_6_1 import GPPolicy61, build_context_vector, build_action_features, build_bloom_features
from path_extractor_6_1 import extract_bloom_trails
from reward_6_1 import RewardComputer61
from private_rag_6_1 import PrivateRAG61
from unified_belief_state_6_1 import UnifiedBeliefState61
from native_reasoning_core_6_1 import NativeReasoningCore61
from cognitive_hub_6_1 import CognitiveHub61
from autonomy_core_6_1 import AutonomyCore61
from hybrid_neuro_controller_6_1 import HybridNeuroController61
from reasoning_policy_6_1 import ReasoningPolicy61
from tutor_strategy_core_6_1 import TutorStrategyCore61
from knowledge_tracing_6_1 import KnowledgeTracer61
from neural_world_model_6_1 import NeuralWorldModel61
from The_god_hand_6_1 import (
    AdvisorVote,
    CandidateAction,
    CandidateBloom,
    DecisionOutcome,
    GodHandConfig,
    RolloutEstimate,
    TheGodHand61,
    TutorDecisionState,
    TutorHistoryTurn,
)


CHAT_STYLE_ACTIONS = [
    "direct_answer",
    "ask_clarify",
    "playful",
    "structured_bullets",
    "concise",
    "deep_detailed",
]
CHAT_OFFSET = NUM_WORLD_ACTIONS

_GREET_RX_SHORT = re.compile(r"^\s*(hi|hello|hey|good morning|good afternoon|good evening)\b", re.I)
_QSTART_RX = re.compile(r"^\s*(what|why|how|when|where|can|could|does|do|is|are)\b", re.I)
_MEAN_RX = re.compile(r"\bwhat does\b.*\bmean\b", re.I)
_CONFUSED_RX = re.compile(r"\b(i don't understand|i do not understand|confused|not clear|explain that)\b", re.I)
_EXPLAIN_CMD_RX = re.compile(
    r"^\s*(explain|teach|rank|list|summari[sz]e|show|outline|compare|define|focus|continue|start|begin)\b",
    re.I,
)
_EXPLANATORY_VARIATION_RX = re.compile(
    r"\b(analogy|analogies|metaphor|metaphors|example|examples|use[- ]case|intuition|compare|comparison|contrast|vs\.?|versus|difference|different|relate this|walk me through|break it down|frame it)\b",
    re.I,
)
_EXPLANATORY_REQUEST_START_RX = re.compile(
    r"^\s*(give|use|make|walk|frame|relate|break|tell)\b",
    re.I,
)
_ASSESSMENT_OPTIN_RX = re.compile(
    r"\b(quiz|test me|checkpoint|assessment|evaluate me|ask me questions?)\b",
    re.I,
)
_ASSESSMENT_REASK_RX = re.compile(
    r"\b(quiz me|test me|ask (?:me )?(?:a|one|another)?\s*(?:quiz|question)"
    r"|give me (?:a|one|another)?\s*(?:quiz|question)|another question)\b",
    re.I,
)
_KICKOFF_PLAN_RX = re.compile(
    r"\b(start (the )?session|what will you teach|teach me (the )?(concepts|core)|most important|from core)\b",
    re.I,
)
_CURRICULUM_LIST_RX = re.compile(
    r"\b(list|rank|show|outline|give|tell)\b.*\b(curriculum|concepts?|core concepts?|top concepts?|main concepts?|foundational concepts?)\b"
    r"|\bwhat\s+(?:are|is)\b.*\b(core concepts?|top concepts?|main concepts?|foundational concepts?|most important concepts?)\b"
    r"|\bwhich\s+(?:are|is)\b.*\b(core concepts?|top concepts?|main concepts?|foundational concepts?|most important concepts?)\b"
    r"|\b(top concepts?|full ranked|ranked curriculum)\b",
    re.I,
)
_EQUATION_REQUEST_RX = re.compile(
    r"\b(equation|equations|latex|formula|formulas|core equations?)\b",
    re.I,
)
_ANALOGY_REQUEST_RX = re.compile(r"\b(analogy|analogies|metaphor|metaphors|like)\b", re.I)
_EXAMPLE_REQUEST_RX = re.compile(r"\b(example|examples|use[- ]case|concrete|show me)\b", re.I)
_COMPARE_REQUEST_RX = re.compile(r"\b(compare|comparison|contrast|difference|different|vs\.?|versus)\b", re.I)
_DEPTH_REQUEST_RX = re.compile(r"\b(deep|deeply|detailed|detail|in depth|thorough|full|fully|rigorous|step by step)\b", re.I)
_SIMPLIFY_REQUEST_RX = re.compile(r"\b(simpler|simple|plain english|plain language|easier|slow down|break it down)\b", re.I)
_CONTINUE_ONLY_RX = re.compile(
    r"^\s*(continue|go on|keep going|next|carry on|proceed|again|repeat|once more|say that again)\s*[.!]?\s*$",
    re.I,
)
_FOLLOWUP_SAME_IDEA_RX = re.compile(
    r"\b("
    r"same\s+(idea|concept|topic|thing)"
    r"|as\s+before"
    r"|like\s+before"
    r"|what\s+you\s+(just\s+)?said"
    r"|previous\s+(answer|explanation|concept|topic)"
    r"|last\s+(answer|explanation|concept|topic)"
    r"|continue\s+(that|this|it)"
    r"|explain\s+(that|this|it)"
    r"|on\s+(that|this)"
    r")\b",
    re.I,
)
_DEFER_ASSESSMENT_RX = re.compile(
    r"\b(just explain|do not quiz|don't quiz|dont quiz|no quiz|not yet|before quizzing|without quizzing|stop quizzing|no checkpoint)\b",
    re.I,
)

_SEMANTIC_REQUEST_TYPES = {
    "unknown",
    "direct_question",
    "clarification_request",
    "analogy_request",
    "example_request",
    "comparison_request",
    "equation_request",
    "continue_lesson",
    "assessment_opt_in",
    "curriculum_kickoff",
    "curriculum_listing",
}
_SEMANTIC_ANSWER_MODES = {"direct_answer", "lesson_explain", "continue_lesson", "assessment"}
_SEMANTIC_EXPLANATION_STYLES = {
    "standard",
    "analogy",
    "example",
    "comparison",
    "simplified",
    "step_by_step",
    "equation",
    "curriculum",
}
_SEMANTIC_DEPTHS = {"low", "medium", "high"}

_CHAT_TEACHING_STYLE_VALUES = {"auto", "socratic", "example-heavy", "concise", "step-by-step"}
_DIRECT_CONCEPTUAL_BLOCKLIST = {
    "hi",
    "hello",
    "hey",
    "thanks",
    "thank you",
    "ok",
    "okay",
    "yes",
    "no",
    "continue",
    "next",
}


def is_greeting(text: str) -> bool:
    if not text:
        return False
    if not _GREET_RX_SHORT.search(text):
        return False
    toks = [t for t in re.split(r"\s+", text.strip()) if t]
    return len(toks) <= 4


def is_direct_question(text: str) -> bool:
    if not text:
        return False
    if "?" in text:
        return True
    if _QSTART_RX.search(text):
        return True
    if _EXPLAIN_CMD_RX.search(text):
        return True
    if _EXPLANATORY_VARIATION_RX.search(text):
        return True
    if _EXPLANATORY_REQUEST_START_RX.search(text) and _EXPLANATORY_VARIATION_RX.search(text):
        return True
    return bool(_MEAN_RX.search(text))


def is_confusion(text: str) -> bool:
    if not text:
        return False
    return bool(_CONFUSED_RX.search(text))


def wants_assessment(text: str) -> bool:
    if not text:
        return False
    return bool(_ASSESSMENT_OPTIN_RX.search(text))


def wants_curriculum_kickoff(text: str) -> bool:
    if not text:
        return False
    return bool(_KICKOFF_PLAN_RX.search(text))


def wants_curriculum_listing(text: str) -> bool:
    if not text:
        return False
    normalized = re.sub(r"\bcurrecul\w*\b", "curriculum", str(text), flags=re.I)
    return bool(_CURRICULUM_LIST_RX.search(normalized))


def wants_equations(text: str) -> bool:
    if not text:
        return False
    return bool(_EQUATION_REQUEST_RX.search(text))


def _safe_float_score(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return float(default)


def _clip01_score(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _compute_tutor_learning_score(
    *,
    rubric_score: Optional[float],
    mastery_before: Optional[float],
    mastery_after: Optional[float],
    latency_sec: Optional[float],
    reward_parts: Optional[Dict[str, Any]] = None,
    user_feedback: Optional[float] = None,
) -> float:
    """
    Keep tutor log-time LearningScore aligned with trainer extraction math.
    """
    rs = _clip01_score(_safe_float_score(rubric_score, 0.0)) if rubric_score is not None else None
    mb = _safe_float_score(mastery_before, 0.0) if mastery_before is not None else None
    ma = _safe_float_score(mastery_after, 0.0) if mastery_after is not None else None
    lat = max(0.0, _safe_float_score(latency_sec, 0.0)) if latency_sec is not None else None

    gain = 0.0
    if mb is not None and ma is not None:
        gain = _clip01_score((ma - mb + 0.2) / 0.4)

    speed = 0.5
    if lat is not None:
        speed = _clip01_score(1.0 - (lat - 1.5) / 6.0)

    rp = reward_parts or {}
    stuck_pen = _clip01_score(_safe_float_score(rp.get("stuck", 0.0), 0.0))
    ineffective_pen = _clip01_score(_safe_float_score(rp.get("ineffective", 0.0), 0.0))

    fb = None
    if user_feedback is not None:
        try:
            fb_raw = float(user_feedback)
            # UI feedback is often [0,1], while objective expects [-1,1].
            if 0.0 <= fb_raw <= 1.0:
                fb_raw = (2.0 * fb_raw) - 1.0
            fb = _clip01_score((fb_raw + 1.0) / 2.0)
        except Exception:
            fb = None

    base = 0.0
    wsum = 0.0
    if rs is not None:
        base += 0.55 * rs
        wsum += 0.55
    base += 0.20 * gain
    wsum += 0.20
    base += 0.15 * speed
    wsum += 0.15
    if fb is not None:
        base += 0.10 * fb
        wsum += 0.10

    score = base / max(1e-6, wsum)
    score = max(0.0, score - 0.15 * stuck_pen - 0.10 * ineffective_pen)
    return _clip01_score(score)


class ZeusAgentController6:
    """
    High-level tutoring controller that wraps the existing planner/env loop with
    intent building, KG grounding, Bloom policy, and assessment grading.
    """
    BLOOM_ACTION_MAP: Dict[str, List[str]] = {
        "remember": [
            "SUMMARIZE_KEYPOINTS",
            "SPACED_RECALL",
            "REVIEW_PREREQ",
            "ACTIVE_FLASHCARD_RECALL",
            "MNEMONIC_SCAFFOLD",
        ],
        "understand": [
            "EXPLAIN_SIMPLE",
            "EXPLAIN_ANALOGY",
            "GIVE_EXAMPLE",
            "ELABORATIVE_INTERROGATION",
            "CONTRASTING_CASES",
        ],
        "apply": [
            "GIVE_HINT",
            "ASK_CHECKPOINT_QUIZ",
            "WORKED_EXAMPLE_WALKTHROUGH",
            "FADED_WORKED_EXAMPLE",
            "SCENARIO_MAPPING",
        ],
        "analyze": [
            "SOCRATIC_QUESTION",
            "ASK_STUDENT_TO_TEACH_BACK",
            "ERROR_ANALYSIS",
            "TRADE_OFF_COMPARISON",
            "CAUSAL_TRACE",
        ],
        "evaluate": [
            "ASK_CHECKPOINT_QUIZ",
            "SOCRATIC_QUESTION",
            "CRITIQUE_SOLUTION",
            "SOCRATIC_CHALLENGE",
            "BOUNDARY_STRESS_TEST",
        ],
        "create": [
            "ASK_STUDENT_TO_TEACH_BACK",
            "GIVE_EXAMPLE",
            "OPEN_DESIGN_PROPOSAL",
            "HYPOTHESIS_GENERATION",
            "PEDAGOGICAL_SYNTHESIS",
        ],
    }

    def __init__(
        self,
        kernel: ZeusKernel,
        env: TutorEnv61,
        planner: Optional[BeamPlanner] = None,
        kg_provider: Optional[KGProvider] = None,
        bloom_policy=None,
        intent_builder=None,
        prompt_builder=None,
        assessment_factory=None,
        grader=None,
        device: Optional[str] = None,
        log_path: str = "lab_log.jsonl",
        eval_mode: bool = False,
    ):
        self.eval_mode = bool(eval_mode or (os.environ.get("THRONGLET_EVAL_MODE", "0") == "1"))
        self.kernel = kernel
        self.env = env
        self.device = torch.device(device or kernel.device or "cpu")
        self.response_max_tokens = int(os.environ.get("THRONGLET_MAX_TOKENS", "700"))
        self.chat_history_window = max(4, int(os.environ.get("THRONGLET_CHAT_HISTORY_WINDOW", "12")))
        self.chat_prompt_history_window = max(2, int(os.environ.get("THRONGLET_CHAT_PROMPT_HISTORY_WINDOW", "8")))
        self.chat_rag_max_chars = max(240, int(os.environ.get("THRONGLET_CHAT_RAG_MAX_CHARS", "800")))
        self.tutor_rag_max_chars = max(320, int(os.environ.get("THRONGLET_TUTOR_RAG_MAX_CHARS", "1000")))
        self.chat_reasoning_ctx_max_chars = max(180, int(os.environ.get("THRONGLET_CHAT_REASONING_CTX_MAX_CHARS", "360")))
        self.chat_belief_ctx_max_chars = max(180, int(os.environ.get("THRONGLET_CHAT_BELIEF_CTX_MAX_CHARS", "360")))
        self.chat_hub_ctx_max_chars = max(160, int(os.environ.get("THRONGLET_CHAT_HUB_CTX_MAX_CHARS", "420")))
        self.chat_autonomy_ctx_max_chars = max(160, int(os.environ.get("THRONGLET_CHAT_AUTONOMY_CTX_MAX_CHARS", "360")))
        self.chat_include_hub_context = os.environ.get("THRONGLET_CHAT_INCLUDE_HUB_CONTEXT", "0") == "1"
        self.chat_include_autonomy_context = os.environ.get("THRONGLET_CHAT_INCLUDE_AUTONOMY_CONTEXT", "0") == "1"
        self.chat_latency_budget_sec = max(0.20, float(os.environ.get("THRONGLET_CHAT_LATENCY_BUDGET_SEC", "1.8")))
        self.chat_budget_soft_margin_sec = max(0.00, float(os.environ.get("THRONGLET_CHAT_BUDGET_SOFT_MARGIN_SEC", "0.30")))
        self.chat_skip_kg_when_tight = os.environ.get("THRONGLET_CHAT_SKIP_KG_WHEN_TIGHT", "1") == "1"
        self.chat_skip_memory_when_tight = os.environ.get("THRONGLET_CHAT_SKIP_MEMORY_WHEN_TIGHT", "1") == "1"
        self.chat_max_auto_tools = max(0, int(os.environ.get("THRONGLET_CHAT_MAX_AUTO_TOOLS", "1")))
        self.chat_disable_tutor_enforcement = os.environ.get("THRONGLET_CHAT_DISABLE_TUTOR_ENFORCEMENT", "1") == "1"
        self.chat_use_ada_fast = os.environ.get("THRONGLET_CHAT_USE_ADA_FAST", "1") == "1"
        self.chat_ada_fast_history_window = max(1, int(os.environ.get("THRONGLET_CHAT_ADA_FAST_HISTORY_WINDOW", "4")))
        self.chat_ada_fast_max_tokens = max(96, int(os.environ.get("THRONGLET_CHAT_ADA_FAST_MAX_TOKENS", "260")))
        self.chat_ada_fast_use_rag = os.environ.get("THRONGLET_CHAT_ADA_FAST_USE_RAG", "1") == "1"
        self.chat_ada_fast_rag_max_chars = max(120, int(os.environ.get("THRONGLET_CHAT_ADA_FAST_RAG_MAX_CHARS", "320")))
        self.chat_ada_fast_write_memory = os.environ.get("THRONGLET_CHAT_ADA_FAST_WRITE_MEMORY", "0") == "1"
        self.tutor_loosen_bloom_on_direct = os.environ.get("THRONGLET_TUTOR_LOOSEN_BLOOM_ON_DIRECT", "1") == "1"
        self.planner = planner or BeamPlanner()
        self.kg_provider = kg_provider or FileKGProvider(base_dir=".")
        self.bloom_paper_mode = os.environ.get("THRONGLET_BLOOM_PAPER_MODE", "0").strip().lower() in {"1", "true", "yes", "on"}
        self.bloom_policy = bloom_policy or choose_policy()
        self.intent_builder = intent_builder or IntentBuilder61()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.assessment_factory = assessment_factory or AssessmentFactory()
        self.grader = grader
        self.log_path = log_path
        self.action_embed_world = ActionEmbeddingWorld(NUM_WORLD_ACTIONS, kernel.a_dim).to(self.device)

        self.profile = StudentProfile()
        # Used for online Bloom credit assignment (update policy based on the
        # student's response to the *previous* tutor action).
        self._last_bloom_choice: Optional[BloomLevel] = None
        self._last_bloom_ctx: Optional[tuple] = None  # (mastery, stuck, concept_id, prev_level, concept_state)
        self._world_last_z: Optional[torch.Tensor] = None
        self._world_last_a: Optional[torch.Tensor] = None
        self.bloom_states: Dict[str, BloomState] = {}
        self.recent_turns: List[TutorTurn] = []
        self.pending_spec: Optional[AssessmentSpec] = None
        self._block_auto_assessment_next_turn: bool = False
        self.last_rubric: Optional[RubricResult] = None
        self.last_rubric_score: Optional[float] = None
        self.last_reward_parts: Dict[str, Any] = {}
        self._diagnostic_for_concept: Optional[str] = None
        self._diagnostic_active: bool = False
        self._diag_override_bloom: Optional[BloomLevel] = None
        self._diag_no_explore_steps: int = 0
        self._last_diag_score: Optional[float] = None
        self._last_diag_initial_bloom: Optional[str] = None
        self._last_reward_total: Optional[float] = None
        self._reward_ema: float = 0.0
        self.last_human_feedback: Optional[float] = None
        self._pending_recap: bool = False
        self._last_ctx_vec: Optional[torch.Tensor] = None
        self._bloom_history: List[str] = []
        # Testing switch: disable Bloom guardrails by default so all levels can be exercised.
        # Set THRONGLET_BLOOM_GUARDS=1 to re-enable the guardrails.
        self.bloom_guardrails_enabled = os.environ.get("THRONGLET_BLOOM_GUARDS", "0") == "1"
        self.bloom_stability_enabled = os.environ.get("THRONGLET_BLOOM_STABILITY", "1") == "1"
        try:
            self.bloom_min_dwell_turns = int(os.environ.get("THRONGLET_BLOOM_MIN_DWELL", "2"))
        except Exception:
            self.bloom_min_dwell_turns = 2
        self.bloom_min_dwell_turns = max(1, min(8, int(self.bloom_min_dwell_turns)))
        try:
            self.bloom_switch_margin = float(os.environ.get("THRONGLET_BLOOM_SWITCH_MARGIN", "0.04"))
        except Exception:
            self.bloom_switch_margin = 0.04
        self.bloom_switch_margin = max(0.0, min(0.25, float(self.bloom_switch_margin)))
        try:
            self.bloom_switch_confidence = float(os.environ.get("THRONGLET_BLOOM_SWITCH_CONF", "0.58"))
        except Exception:
            self.bloom_switch_confidence = 0.58
        self.bloom_switch_confidence = max(0.30, min(0.95, float(self.bloom_switch_confidence)))
        try:
            self.bloom_jump_guard_score = float(os.environ.get("THRONGLET_BLOOM_JUMP_GUARD_SCORE", "0.75"))
        except Exception:
            self.bloom_jump_guard_score = 0.75
        self.bloom_jump_guard_score = max(0.45, min(0.95, float(self.bloom_jump_guard_score)))
        try:
            self.bloom_quota_window = int(os.environ.get("THRONGLET_BLOOM_QUOTA_WINDOW", "20"))
        except Exception:
            self.bloom_quota_window = 20
        self.bloom_quota_window = max(8, min(80, int(self.bloom_quota_window)))
        try:
            self.bloom_understand_cap = float(os.environ.get("THRONGLET_BLOOM_UNDERSTAND_CAP", "0.45"))
        except Exception:
            self.bloom_understand_cap = 0.45
        self.bloom_understand_cap = max(0.20, min(0.80, float(self.bloom_understand_cap)))
        try:
            self.bloom_advanced_min_ready = float(os.environ.get("THRONGLET_BLOOM_ADVANCED_MIN_READY", "0.35"))
        except Exception:
            self.bloom_advanced_min_ready = 0.35
        self.bloom_advanced_min_ready = max(0.10, min(0.90, float(self.bloom_advanced_min_ready)))
        self._bloom_history_max = max(32, int(3 * int(self.bloom_quota_window)))
        self._bloom_stability_state: Dict[str, Dict[str, Any]] = {}
        self.bloom_sequence_enabled = os.environ.get("THRONGLET_BLOOM_SEQUENCE_ENABLED", "1") == "1"
        self.bloom_sequence_strict = os.environ.get("THRONGLET_BLOOM_SEQUENCE_STRICT", "1") == "1"
        self.bloom_sequence_planner = BloomSequencePlanner61(
            horizon=int(os.environ.get("THRONGLET_BLOOM_SEQUENCE_HORIZON", "6")),
            top_k=int(os.environ.get("THRONGLET_BLOOM_SEQUENCE_TOP_K", "5")),
            beam=int(os.environ.get("THRONGLET_BLOOM_SEQUENCE_BEAM", "16")),
            min_confidence=float(os.environ.get("THRONGLET_BLOOM_SEQUENCE_MIN_CONF", "0.35")),
            min_support=int(os.environ.get("THRONGLET_BLOOM_SEQUENCE_MIN_SUPPORT", "0")),
        )
        self.bloom_sequence_executor = BloomSequenceExecutor61(
            pass_score=float(os.environ.get("THRONGLET_BLOOM_SEQUENCE_PASS_SCORE", "0.40")),
            weak_score=float(os.environ.get("THRONGLET_BLOOM_SEQUENCE_WEAK_SCORE", "0.42")),
            max_failures=int(os.environ.get("THRONGLET_BLOOM_SEQUENCE_MAX_FAILURES", "2")),
            max_uncertainty=float(os.environ.get("THRONGLET_BLOOM_SEQUENCE_MAX_UNCERTAINTY", "0.78")),
        )
        self._active_bloom_plans: Dict[str, BloomSequencePlan] = {}
        self._last_tool_calls: List[Dict[str, Any]] = []
        base_gp_enabled = os.environ.get("THRONGLET_GP_ENABLED", "1") == "1"
        self.gp_action_enabled = os.environ.get(
            "THRONGLET_GP_ACTION_ENABLED",
            "1" if base_gp_enabled else "0",
        ) == "1"
        self.gp_bloom_enabled = os.environ.get(
            "THRONGLET_GP_BLOOM_ENABLED",
            "1" if base_gp_enabled else "0",
        ) == "1"
        self.gp_enabled = bool(self.gp_action_enabled or self.gp_bloom_enabled)
        self.gp_mode = os.environ.get("THRONGLET_GP_MODE", "svgp")
        self.gp_ucb_beta = float(os.environ.get("THRONGLET_GP_UCB_BETA", "1.5"))
        self.gp_thompson = os.environ.get("THRONGLET_GP_THOMPSON", "1") == "1"
        self.gp_probe_std = float(os.environ.get("THRONGLET_GP_PROBE_STD_THRESHOLD", "0.25"))
        self.gp_probe_enabled = os.environ.get(
            "THRONGLET_GP_PROBE_ENABLED",
            "1" if self.gp_action_enabled else "0",
        ) == "1"
        self.gp_checkpoint_every = int(os.environ.get("THRONGLET_GP_CHECKPOINT_EVERY", "4"))
        self.gp_activation_min_step = max(0, int(os.environ.get("THRONGLET_GP_ACTIVATION_MIN_STEP", "0")))
        self.gp_action_min_points = max(0, int(os.environ.get("THRONGLET_GP_ACTION_MIN_POINTS", "0")))
        self.gp_bloom_min_points = max(0, int(os.environ.get("THRONGLET_GP_BLOOM_MIN_POINTS", "0")))
        self.gp_probe_min_points = max(0, int(os.environ.get("THRONGLET_GP_PROBE_MIN_POINTS", "1")))
        self.gp_probe_min_step = max(0, int(os.environ.get("THRONGLET_GP_PROBE_MIN_STEP", "4")))
        self.gp_probe_cooldown_steps = max(0, int(os.environ.get("THRONGLET_GP_PROBE_COOLDOWN_STEPS", "3")))
        self.gp_hybrid_respect_gp = os.environ.get("THRONGLET_HYBRID_RESPECT_GP", "1") == "1"
        self._last_gp_probe_step = -10_000
        self.fixed_bloom_target = self._coerce_bloom_level(
            os.environ.get("THRONGLET_FIXED_BLOOM_TARGET", "").strip()
        )
        self.reward_computer = RewardComputer61(checkpoint_every=self.gp_checkpoint_every)
        self.gp_policy = None
        if self.gp_enabled:
            try:
                ctx_dim = int(build_context_vector({}).numel())
                inducing_default = "50" if bool(getattr(self, "bloom_paper_mode", False)) else "128"
                inducing = int(os.environ.get("THRONGLET_GP_INDUCING", inducing_default))
                self.gp_policy = GPPolicy61(
                    ctx_dim=ctx_dim,
                    num_actions=NUM_WORLD_ACTIONS,
                    gp_mode=self.gp_mode,
                    inducing=inducing,
                    enabled=True,
                )
            except Exception:
                self.gp_policy = None

        self.llm = make_llm_from_env()
        if self.grader is None or (
            isinstance(getattr(self.grader, "llm", None), NullLLM)
            and not isinstance(self.llm, NullLLM)
        ):
            self.grader = Grader(llm=self.llm)
        self.semantic_intent_llm_enabled = os.environ.get("THRONGLET_SEMANTIC_INTENT_LLM", "1") == "1"
        try:
            self.semantic_intent_llm_threshold = float(os.environ.get("THRONGLET_SEMANTIC_INTENT_THRESHOLD", "0.72"))
        except Exception:
            self.semantic_intent_llm_threshold = 0.72
        self.semantic_intent_llm_threshold = max(0.30, min(0.98, float(self.semantic_intent_llm_threshold)))
        try:
            self.semantic_intent_llm_max_tokens = int(os.environ.get("THRONGLET_SEMANTIC_INTENT_MAX_TOKENS", "220"))
        except Exception:
            self.semantic_intent_llm_max_tokens = 220
        self.semantic_intent_llm_max_tokens = max(96, min(512, int(self.semantic_intent_llm_max_tokens)))
        self._last_semantic_intent: Dict[str, Any] = {}
        self.thought_builder = ZeusThoughtBuilder()
        self.thought_renderer = ZeusThoughtRenderer(llm=self.llm)
        self.lora_adapters_dir = os.environ.get("THRONGLET_LORA_OUT_DIR", "adapters")
        lora_ptr = self._read_pointer(os.path.join(self.lora_adapters_dir, "current_lora.txt"))
        if lora_ptr:
            print("[lora] pointer present but backend does not support adapters; ignoring")
        self.cerebellum = Cerebellum61()
        self.parietal = Parietal61()
        self.hippocampus = Hippocampus61()
        try:
            self.hippocampus.set_profile_id(self.profile.student_id)
        except Exception:
            pass
        self.thalamus = Thalamus61()
        self.belief_state = UnifiedBeliefState61(
            base_dir=os.environ.get("ZEUS_BELIEF_DIR", "profiles"),
            profile_id=getattr(self.profile, "student_id", "default"),
        )
        self.reasoning_core = NativeReasoningCore61(
            base_dir=os.environ.get("ZEUS_REASONING_DIR", "profiles"),
            profile_id=getattr(self.profile, "student_id", "default"),
        )
        self.cognitive_hub = CognitiveHub61(
            base_dir=os.environ.get("ZEUS_COG_HUB_DIR", "profiles"),
            profile_id=getattr(self.profile, "student_id", "default"),
            max_history=int(os.environ.get("ZEUS_COG_HUB_HISTORY", "80")),
        )
        self.autonomy_core = AutonomyCore61(
            base_dir=os.environ.get("ZEUS_AUTONOMY_DIR", "profiles"),
            profile_id=getattr(self.profile, "student_id", "default"),
        )
        self.reasoning_policy = ReasoningPolicy61(
            base_dir=os.environ.get("ZEUS_REASONING_POLICY_DIR", "profiles"),
            profile_id=getattr(self.profile, "student_id", "default"),
        )
        self.tutor_strategy = TutorStrategyCore61(
            base_dir=os.environ.get("ZEUS_TUTOR_STRATEGY_DIR", "profiles"),
            profile_id=getattr(self.profile, "student_id", "default"),
        )
        self.knowledge_tracer = KnowledgeTracer61(
            base_dir=os.environ.get("ZEUS_KNOWLEDGE_TRACE_DIR", "profiles"),
            profile_id=getattr(self.profile, "student_id", "default"),
        )
        self.neural_world_model = None
        if os.environ.get("THRONGLET_NEURAL_WORLD_ENABLED", "1") == "1":
            try:
                self.neural_world_model = NeuralWorldModel61(
                    state_dim=14,
                    num_actions=NUM_WORLD_ACTIONS,
                    device=str(self.device),
                    base_dir=os.environ.get("THRONGLET_NEURAL_WORLD_DIR", "models"),
                    profile_id=getattr(self.profile, "student_id", "default"),
                    ensemble_size=int(os.environ.get("THRONGLET_NEURAL_WORLD_ENSEMBLE", "4")),
                    hidden=int(os.environ.get("THRONGLET_NEURAL_WORLD_HIDDEN", "128")),
                    action_emb_dim=int(os.environ.get("THRONGLET_NEURAL_WORLD_ACTION_EMB", "16")),
                    lr=float(os.environ.get("THRONGLET_NEURAL_WORLD_LR", "1e-3")),
                    batch_size=int(os.environ.get("THRONGLET_NEURAL_WORLD_BATCH", "32")),
                    replay_size=int(os.environ.get("THRONGLET_NEURAL_WORLD_REPLAY", "4096")),
                    train_every=int(os.environ.get("THRONGLET_NEURAL_WORLD_TRAIN_EVERY", "1")),
                    min_train=int(os.environ.get("THRONGLET_NEURAL_WORLD_MIN_TRAIN", "64")),
                )
            except Exception:
                self.neural_world_model = None
        self.hybrid_controller = None
        if os.environ.get("THRONGLET_HYBRID_CTRL", "1") == "1":
            try:
                self.hybrid_controller = HybridNeuroController61(
                    state_dim=14,
                    num_actions=NUM_WORLD_ACTIONS,
                    device=str(self.device),
                    latent_dim=int(os.environ.get("THRONGLET_HYBRID_LATENT", "64")),
                    lr=float(os.environ.get("THRONGLET_HYBRID_LR", "1e-3")),
                    batch_size=int(os.environ.get("THRONGLET_HYBRID_BATCH", "32")),
                    train_every=int(os.environ.get("THRONGLET_HYBRID_TRAIN_EVERY", "1")),
                    replay_size=int(os.environ.get("THRONGLET_HYBRID_REPLAY", "4096")),
                    save_path=os.environ.get("THRONGLET_HYBRID_PATH", "models/hybrid_controller_6_1.pt"),
                )
                try:
                    base = os.environ.get("THRONGLET_HYBRID_DIR", "models")
                    os.makedirs(base, exist_ok=True)
                    pid = getattr(self.profile, "student_id", "default")
                    p = os.path.join(base, f"{str(pid).strip() or 'default'}.hybrid_controller_6_1.pt")
                    self.hybrid_controller.save_path = p
                    self.hybrid_controller.load(p)
                except Exception:
                    pass
            except Exception:
                self.hybrid_controller = None
        self.god_hand_enabled = os.environ.get("THRONGLET_GOD_HAND_ENABLED", "1") == "1"
        self.god_hand_mode = str(os.environ.get("THRONGLET_GOD_HAND_MODE", "shadow") or "shadow").strip().lower()
        if self.god_hand_mode not in {"off", "shadow", "advisory", "primary"}:
            self.god_hand_mode = "shadow"
        self.god_hand = None
        self._god_hand_session_id = f"{str(getattr(self.profile, 'student_id', 'default')).strip() or 'default'}-{int(time.time())}"
        self._last_god_hand_decision: Dict[str, Any] = {}
        self._last_god_hand_train: Dict[str, Any] = {}
        self._god_hand_pending_bundle: Optional[Dict[str, Any]] = None
        if self.god_hand_enabled:
            try:
                self.god_hand = TheGodHand61(
                    action_vocab_size=NUM_WORLD_ACTIONS,
                    bloom_vocab=[b.value for b in BloomLevel],
                    advisor_vocab=[
                        "gp_policy",
                        "bloom_policy",
                        "tutor_strategy",
                        "reasoning_policy",
                        "hybrid_controller",
                        "neural_world_model",
                        "gpssm_world",
                        "knowledge_tracer",
                        "autonomy_gate",
                        "planner",
                    ],
                    device=str(self.device),
                    config=GodHandConfig(mode=self.god_hand_mode),
                )
                self.god_hand.set_profile_id(getattr(self.profile, "student_id", "default"))
            except Exception:
                self.god_hand = None
        self._last_knobs = None
        self.task_router = TaskRouter61()
        self.constraints = ZeusConstraints()
        state_path = os.environ.get("ZEUS_CHARACTER_STATE_PATH", "zeus_character_state.json")
        self.policy = ZeusPolicyMiddleware61(state_path=state_path)
        self.private_rag = PrivateRAG61.from_env()
        if self.private_rag.enabled:
            try:
                st = self.private_rag.status()
                if int(st.get("total_chunks", 0) or 0) > 0:
                    print(
                        f"[private_rag] loaded chunks={st.get('total_chunks')} "
                        f"index={st.get('index_path')}"
                    )
            except Exception:
                pass
            if os.environ.get("ZEUS_PRIVATE_RAG_AUTO_INGEST", "0") == "1":
                try:
                    s = self.private_rag.ingest_dir(self.private_rag.data_dir, reset=False)
                    if s.get("ok"):
                        print(
                            f"[private_rag] ingest files={s.get('files_indexed')}/{s.get('files_seen')} "
                            f"added={s.get('chunks_added')} total={s.get('total_chunks')}"
                        )
                    else:
                        print(f"[private_rag] ingest skipped: {s.get('error')}")
                except Exception:
                    pass
        self.allow_auto_web = os.environ.get("ZEUS_ALLOW_AUTO_WEB", "0") == "1"
        self.dmn = DMNController61(enabled=os.environ.get("THRONGLET_DMN_ENABLED", "1") == "1")
        self.outcome_models_dir = os.environ.get("ZEUS_OUTCOME_MODELS_DIR", "models")
        self.imagination = ImaginationAdapter61(
            enabled=os.environ.get("THRONGLET_IMAGINATION", "0") == "1",
            models_dir=self.outcome_models_dir,
        )
        self.last_imagination_diag: Dict[str, Any] = {}
        if self.imagination.enabled:
            self.imagination.load_latest()
        if self.eval_mode:
            try:
                random.seed(int(os.environ.get("THRONGLET_EVAL_SEED", "1337")))
                torch.manual_seed(int(os.environ.get("THRONGLET_EVAL_SEED", "1337")))
            except Exception:
                pass
            self.allow_auto_web = False
            self.in_rest_mode = False
            self.imagination.enabled = False
        self.in_rest_mode = False
        self.rest_reason = ""
        self.last_focus_report: Dict[str, Any] = {}
        if type(self.kernel.world).__name__ == "GPSSMWorld":
            try:
                m = getattr(self.kernel.world, "_model", None)
                backend = "gpytorch" if m is not None else "stub"
                print(f"[gpssm] backend={backend} train_every={getattr(self.kernel.world, 'train_every', None)}")
            except Exception:
                pass

        base_tools = [
            CalculatorTool(),
            PythonSandboxTool(),
            LocalTextSearchTool(),
            CurriculumEditorTool(),
            MemoryTool(self.hippocampus, self.kernel),
            WebSearchTool61(),
            FileReadTool61(),
            FileWriteTool61(),
            FileAppendTool61(),
            FileListTool61(),
        ]
        self.tool_agent = ToolAgent61(base_tools, llm=self.llm)
        self.skills = SkillLibrary61(tool_agent=self.tool_agent, llm=self.llm)
        self.outcome = None

        # -----------------------------
        # Self-improve plumbing: outcome model hot-swap + safe exploration
        # -----------------------------
        self._step = 0
        self.rng = random.Random(int(os.environ.get("ZEUS_SEED", "0")))

        # Exploration rate for action selection (safe exploration within candidates)
        self.epsilon = float(os.environ.get("ZEUS_EPSILON", "0.05"))  # 0.00..0.20 typical

        # Outcome model auto-reload settings
        self.outcome_reload_every = int(os.environ.get("ZEUS_OUTCOME_RELOAD_EVERY", "20"))  # steps
        self._outcome_last_loaded_path: Optional[str] = None
        self._outcome_last_mtime: float = 0.0

        # Outcome predictor (may be None)
        self.outcome: Optional[OutcomePredictor] = None
        self._reload_outcome_if_new(force=True)

        # --- Chat-mode state (persistent memory) ---
        self.chat_history = []  # list[tuple[str,str]] like ("USER","...") / ("ASSISTANT","...")
        self.chat_teaching_style = "auto"

        # Identity binding (customize these)
        self.maker_name = os.environ.get("ZEUS_MAKER_NAME", "Maker")
        self.zeus_identity = ""
        self.autolearn_enabled = os.environ.get("ZEUS_AUTOLEARN", "0") == "1"
        self.autolearn_plan_path = os.environ.get(
            "ZEUS_AUTOLEARN_PLAN_PATH",
            os.path.join("Hive_Mind", "kg2_curriculum_plan.json"),
        )
        self._sync_autolearn_plan_path()
        try:
            self.autolearn_mastery_threshold = float(os.environ.get("ZEUS_AUTOLEARN_MASTERY", "0.85"))
        except Exception:
            self.autolearn_mastery_threshold = 0.85
        self.autolearn_mastery_threshold = max(0.30, min(0.98, float(self.autolearn_mastery_threshold)))
        try:
            self.autolearn_min_turns = int(os.environ.get("ZEUS_AUTOLEARN_MIN_TURNS", "2"))
        except Exception:
            self.autolearn_min_turns = 2
        self.autolearn_min_turns = max(0, min(50, int(self.autolearn_min_turns)))
        self._autolearn_plan_items: List[Dict[str, Any]] = []
        self._autolearn_plan_mtime: float = -1.0
        self.native_reasoning_v2 = os.environ.get("ZEUS_NATIVE_REASONING_V2", "1") == "1"
        self.reasoning_shadow_mode = os.environ.get("ZEUS_REASONING_SHADOW_MODE", "1") == "1"
        self.reasoning_strict_enable = os.environ.get("ZEUS_REASONING_STRICT_ENABLE", "0") == "1"
        self.sprint_enabled = os.environ.get("ZEUS_SPRINT_MODE", "0") == "1"
        self.sprint_mix_mode = str(os.environ.get("ZEUS_SPRINT_MIX_MODE", "golden") or "golden").strip().lower()
        try:
            self.sprint_cadence_min_low = float(os.environ.get("ZEUS_SPRINT_CHECK_MIN_LOW", "6"))
        except Exception:
            self.sprint_cadence_min_low = 6.0
        try:
            self.sprint_cadence_min_high = float(os.environ.get("ZEUS_SPRINT_CHECK_MIN_HIGH", "10"))
        except Exception:
            self.sprint_cadence_min_high = 10.0
        self.sprint_cadence_min_low = max(1.0, float(self.sprint_cadence_min_low))
        self.sprint_cadence_min_high = max(float(self.sprint_cadence_min_low), float(self.sprint_cadence_min_high))
        try:
            self.sprint_mastery_threshold = float(os.environ.get("ZEUS_SPRINT_MASTERY", "0.60"))
        except Exception:
            self.sprint_mastery_threshold = 0.60
        try:
            self.sprint_uncertainty_threshold = float(os.environ.get("ZEUS_SPRINT_UNCERTAINTY", "0.55"))
        except Exception:
            self.sprint_uncertainty_threshold = 0.55
        try:
            self.sprint_recall_streak_required = int(os.environ.get("ZEUS_SPRINT_RECALL_STREAK", "1"))
        except Exception:
            self.sprint_recall_streak_required = 1
        self.sprint_recall_streak_required = max(1, min(8, int(self.sprint_recall_streak_required)))
        self.progress_mastery_gate = max(0.50, min(0.99, float(os.environ.get("ZEUS_PROGRESS_MASTERY_GATE", "0.60"))))
        self.progress_uncertainty_gate = max(0.05, min(0.80, float(os.environ.get("ZEUS_PROGRESS_UNCERTAINTY_GATE", "0.55"))))
        self.progress_recall_gate = max(1, min(8, int(os.environ.get("ZEUS_PROGRESS_RECALL_GATE", "1"))))
        self.progress_checkpoint_pass_threshold = max(
            0.40,
            min(0.98, float(os.environ.get("ZEUS_PROGRESS_CHECKPOINT_PASS_SCORE", "0.50"))),
        )
        self.progress_checkpoint_pass_streak = max(
            1,
            min(6, int(os.environ.get("ZEUS_PROGRESS_CHECKPOINT_PASS_STREAK", "1"))),
        )
        self.contradiction_dedupe_window_sec = max(
            30.0,
            min(1800.0, float(os.environ.get("ZEUS_CONTRADICTION_DEDUPE_WINDOW_SEC", "240"))),
        )
        self._contradiction_key_last_seen: Dict[str, float] = {}
        try:
            self.sprint_pass_score = float(os.environ.get("ZEUS_SPRINT_PASS_SCORE", "0.50"))
        except Exception:
            self.sprint_pass_score = 0.50
        self.sprint_pass_score = max(0.40, min(0.95, float(self.sprint_pass_score)))
        self._sprint_state: Dict[str, Any] = {
            "started_ts": float(time.time()),
            "last_retrieval_check_ts": 0.0,
            "phase": "",
            "phase_concept": "",
            "fail_streak": {},
            "recall_streak": {},
            "checkpoint_pass_streak": {},
            "contradiction_remediation_turns": {},
            "mix_counts": {"retrieval": 0, "worked": 0, "explain": 0},
            "final_mixed_test_ready": False,
            "final_mixed_test_announced": False,
            "last_phase_update_ts": 0.0,
        }
        try:
            if hasattr(self.env, "auto_advance_enabled"):
                self.env.auto_advance_enabled = not bool(self.sprint_enabled)
        except Exception:
            pass

    def rag_status(self) -> Dict[str, Any]:
        if not hasattr(self, "private_rag") or self.private_rag is None:
            return {"enabled": False, "error": "private_rag not initialized"}
        return self.private_rag.status()

    def belief_set_profile_id(self, profile_id: str) -> None:
        if hasattr(self, "belief_state") and self.belief_state is not None:
            self.belief_state.set_profile_id(profile_id)
        if hasattr(self, "reasoning_core") and self.reasoning_core is not None:
            self.reasoning_core.set_profile_id(profile_id)
        if hasattr(self, "cognitive_hub") and self.cognitive_hub is not None:
            self.cognitive_hub.set_profile_id(profile_id)
        if hasattr(self, "autonomy_core") and self.autonomy_core is not None:
            self.autonomy_core.set_profile_id(profile_id)
        if hasattr(self, "reasoning_policy") and self.reasoning_policy is not None:
            self.reasoning_policy.set_profile_id(profile_id)
        if hasattr(self, "tutor_strategy") and self.tutor_strategy is not None:
            self.tutor_strategy.set_profile_id(profile_id)
        if hasattr(self, "knowledge_tracer") and self.knowledge_tracer is not None:
            self.knowledge_tracer.set_profile_id(profile_id)
        if hasattr(self, "neural_world_model") and self.neural_world_model is not None:
            self.neural_world_model.set_profile_id(profile_id)
        if hasattr(self, "hybrid_controller") and self.hybrid_controller is not None:
            try:
                base = os.environ.get("THRONGLET_HYBRID_DIR", "models")
                os.makedirs(base, exist_ok=True)
                p = os.path.join(base, f"{str(profile_id).strip() or 'default'}.hybrid_controller_6_1.pt")
                self.hybrid_controller.save_path = p
                self.hybrid_controller.load(p)
            except Exception:
                pass
        if hasattr(self, "god_hand") and self.god_hand is not None:
            try:
                self.god_hand.set_profile_id(profile_id)
            except Exception:
                pass
        self._god_hand_session_id = f"{str(profile_id).strip() or 'default'}-{int(time.time())}"

    def belief_snapshot(self, max_items: int = 8) -> str:
        if not hasattr(self, "belief_state") or self.belief_state is None:
            return ""
        return self.belief_state.render_context(max_items=max_items)

    def _god_hand_history_turns(self, max_items: int = 8) -> List[TutorHistoryTurn]:
        rows: List[TutorHistoryTurn] = []
        turns = list(getattr(self, "recent_turns", []) or [])[-max(1, int(max_items)) :]
        for turn in turns:
            try:
                rubric_score = float(getattr(getattr(turn, "rubric", None), "score", 0.5) or 0.5)
            except Exception:
                rubric_score = 0.5
            try:
                bloom_value = str(getattr(getattr(turn, "bloom_level", None), "value", getattr(turn, "bloom_level", "remember")) or "remember")
            except Exception:
                bloom_value = "remember"
            try:
                direct_question = bool(is_direct_question(str(getattr(turn, "student_text", "") or "")))
            except Exception:
                direct_question = False
            rows.append(
                TutorHistoryTurn(
                    ts=float(time.time()),
                    action_id=int(0),
                    action_name=str(getattr(turn, "action_name", "") or ""),
                    concept_id=str(getattr(turn, "concept_id", "") or ""),
                    bloom_target=str(bloom_value),
                    reward_total=float(getattr(turn, "reward", 0.0) or 0.0),
                    rubric_score=float(rubric_score),
                    mastery=float(self.profile.mastery.get(str(getattr(turn, "concept_id", "") or ""), 0.0) or 0.0),
                    uncertainty=0.5,
                    stuck_score=0.0,
                    latency_sec=0.0,
                    pending_assessment=False,
                    direct_question=bool(direct_question),
                    semantic_request_type="direct_question" if direct_question else "unknown",
                )
            )
        return rows

    def _god_hand_build_advisor_votes(
        self,
        *,
        cand_list: Sequence[int],
        bloom_target: BloomLevel,
        profile_id: Optional[str],
        ctx_vec: torch.Tensor,
        strategy_uncertainty: float,
        kt_state_live: Optional[Dict[str, Any]],
        bloom_policy_decision: Dict[str, Any],
        strategy_bloom_decision: Dict[str, Any],
        strategy_action_decision: Dict[str, Any],
        reasoning_policy_decision: Dict[str, Any],
        hybrid_decision: Optional[Dict[str, Any]],
        neural_world_decision: Dict[str, Any],
        autonomy_gate_info: Dict[str, Any],
        planner_action_id: int,
    ) -> List[AdvisorVote]:
        votes: List[AdvisorVote] = []
        bloom_choices = list(BloomLevel)
        if self.gp_policy is not None and self.gp_enabled:
            try:
                action_scores: Dict[int, float] = {}
                action_uncertainty: Dict[int, float] = {}
                for aid in cand_list:
                    mu, sd = self.gp_policy.predict_action(ctx_vec, int(aid), bloom_target, profile_id)
                    action_scores[int(aid)] = float(mu)
                    action_uncertainty[int(aid)] = float(sd)
                bloom_scores: Dict[str, float] = {}
                bloom_uncertainty: Dict[str, float] = {}
                for lv in bloom_choices:
                    mu, sd = self.gp_policy.predict_bloom(ctx_vec, lv)
                    bloom_scores[str(lv.value)] = float(mu)
                    bloom_uncertainty[str(lv.value)] = float(sd)
                pref_action = max(action_scores.items(), key=lambda kv: float(kv[1]))[0] if action_scores else int(planner_action_id)
                pref_bloom = max(bloom_scores.items(), key=lambda kv: float(kv[1]))[0] if bloom_scores else str(bloom_target.value)
                votes.append(
                    AdvisorVote(
                        advisor_name="gp_policy",
                        action_scores=action_scores,
                        bloom_scores=bloom_scores,
                        action_uncertainty=action_uncertainty,
                        bloom_uncertainty=bloom_uncertainty,
                        preferred_action_ids=[int(pref_action)],
                        preferred_blooms=[str(pref_bloom)],
                        confidence=float(max(0.0, min(1.0, 1.0 - (sum(float(v) for v in action_uncertainty.values()) / max(1, len(action_uncertainty)) if action_uncertainty else 0.5)))),
                        uncertainty=float(max(0.0, min(1.0, (sum(float(v) for v in action_uncertainty.values()) / max(1, len(action_uncertainty)) if action_uncertainty else 0.5)))),
                    )
                )
            except Exception:
                pass
        try:
            bloom_conf = float(strategy_bloom_decision.get("confidence") or bloom_policy_decision.get("confidence") or 0.55)
        except Exception:
            bloom_conf = 0.55
        votes.append(
            AdvisorVote(
                advisor_name="bloom_policy",
                bloom_scores={str(bloom_target.value): 1.0},
                preferred_blooms=[str(bloom_target.value)],
                confidence=float(max(0.0, min(1.0, bloom_conf))),
                uncertainty=float(max(0.0, min(1.0, strategy_uncertainty))),
                aux_features={
                    "stability_applied": 1.0 if bool((bloom_policy_decision or {}).get("applied")) else 0.0,
                    "quota_applied": 1.0 if bool((bloom_policy_decision or {}).get("quota_applied")) else 0.0,
                },
            )
        )
        strategy_pref = [str(x).strip().upper() for x in list((strategy_action_decision or {}).get("preferred_actions") or []) if str(x).strip()]
        selected_action = str((strategy_action_decision or {}).get("selected_action") or "").strip().upper()
        if selected_action:
            strategy_pref = [selected_action] + [x for x in strategy_pref if x != selected_action]
        pref_ids = [int(WORLD_ACTIONS.index(x)) for x in strategy_pref if x in WORLD_ACTIONS]
        strategy_bloom = str((strategy_bloom_decision or {}).get("selected_bloom") or getattr(bloom_target, "value", bloom_target) or "").strip().lower()
        votes.append(
            AdvisorVote(
                advisor_name="tutor_strategy",
                preferred_action_ids=pref_ids,
                preferred_blooms=[strategy_bloom] if strategy_bloom else [],
                confidence=float(max(0.0, min(1.0, float((strategy_action_decision or {}).get("confidence") or (strategy_bloom_decision or {}).get("confidence") or 0.5)))),
                uncertainty=float(max(0.0, min(1.0, strategy_uncertainty))),
                hard_constraints={
                    "assessment_forced": bool((strategy_action_decision or {}).get("assessment_forced") or False),
                    "learning_repair_forced": bool((strategy_action_decision or {}).get("learning_repair_forced") or False),
                },
            )
        )
        rp_pref_names = [str(x).strip().upper() for x in list((reasoning_policy_decision or {}).get("preferred_action_names") or []) if str(x).strip()]
        rp_force = str((reasoning_policy_decision or {}).get("force_action_name") or "").strip().upper()
        if rp_force:
            rp_pref_names = [rp_force] + [x for x in rp_pref_names if x != rp_force]
        rp_ids = [int(WORLD_ACTIONS.index(x)) for x in rp_pref_names if x in WORLD_ACTIONS]
        votes.append(
            AdvisorVote(
                advisor_name="reasoning_policy",
                preferred_action_ids=rp_ids,
                confidence=float(max(0.0, min(1.0, float((reasoning_policy_decision or {}).get("confidence") or 0.5)))),
                uncertainty=float(max(0.0, min(1.0, float((reasoning_policy_decision or {}).get("uncertainty") or 0.5)))),
                hard_constraints={
                    "hard_gate": str((reasoning_policy_decision or {}).get("hard_gate") or ""),
                    "strict_applied": bool((reasoning_policy_decision or {}).get("strict_applied") or False),
                },
            )
        )
        if hybrid_decision:
            try:
                sug = hybrid_decision.get("suggested_action_id")
                votes.append(
                    AdvisorVote(
                        advisor_name="hybrid_controller",
                        preferred_action_ids=([int(sug)] if sug is not None else []),
                        confidence=float(max(0.0, min(1.0, float((hybrid_decision or {}).get("policy_confidence") or 0.5)))),
                        uncertainty=float(max(0.0, min(1.0, float((hybrid_decision or {}).get("uncertainty") or 0.5)))),
                    )
                )
            except Exception:
                pass
        if neural_world_decision:
            try:
                nw_scores: Dict[int, float] = {}
                nw_unc: Dict[int, float] = {}
                for row in list((neural_world_decision or {}).get("topk") or []):
                    aid = int(row.get("action_id"))
                    nw_scores[aid] = float(row.get("utility", 0.0) or 0.0)
                    nw_unc[aid] = float(row.get("uncertainty", 0.5) or 0.5)
                top_aid = neural_world_decision.get("top_action_id")
                votes.append(
                    AdvisorVote(
                        advisor_name="neural_world_model",
                        action_scores=nw_scores,
                        action_uncertainty=nw_unc,
                        preferred_action_ids=([int(top_aid)] if top_aid is not None else []),
                        confidence=float(max(0.0, min(1.0, 1.0 - float((neural_world_decision or {}).get("top_uncertainty") or 0.5)))),
                        uncertainty=float(max(0.0, min(1.0, float((neural_world_decision or {}).get("top_uncertainty") or 0.5)))),
                    )
                )
            except Exception:
                pass
        if kt_state_live:
            votes.append(
                AdvisorVote(
                    advisor_name="knowledge_tracer",
                    confidence=float(max(0.0, min(1.0, 1.0 - float((kt_state_live or {}).get("uncertainty") or 0.5)))),
                    uncertainty=float(max(0.0, min(1.0, float((kt_state_live or {}).get("uncertainty") or 0.5)))),
                    aux_features={
                        "p_mastery": float((kt_state_live or {}).get("p_mastery", 0.0) or 0.0),
                        "uncertainty": float((kt_state_live or {}).get("uncertainty", 0.5) or 0.5),
                        "forget_rate": float((kt_state_live or {}).get("forget_rate", 0.0) or 0.0),
                        "assessments": float((kt_state_live or {}).get("assessments", 0.0) or 0.0),
                    },
                )
            )
        allowed = [int(a) for a in list((autonomy_gate_info or {}).get("allowed") or []) if 0 <= int(a) < NUM_WORLD_ACTIONS]
        if allowed:
            votes.append(
                AdvisorVote(
                    advisor_name="autonomy_gate",
                    preferred_action_ids=list(allowed),
                    confidence=0.65,
                    uncertainty=0.30,
                    hard_constraints={
                        "enabled": bool((autonomy_gate_info or {}).get("enabled") or False),
                        "forced_action_id": (autonomy_gate_info or {}).get("forced_action_id"),
                    },
                )
            )
        votes.append(
            AdvisorVote(
                advisor_name="planner",
                preferred_action_ids=[int(planner_action_id)],
                confidence=0.55,
                uncertainty=0.45,
            )
        )
        return votes

    def _god_hand_build_rollouts(
        self,
        *,
        cand_list: Sequence[int],
        bloom_target: BloomLevel,
        profile_id: Optional[str],
        ctx_vec: torch.Tensor,
        neural_world_decision: Dict[str, Any],
    ) -> List[RolloutEstimate]:
        rows: List[RolloutEstimate] = []
        if self.gp_policy is not None and self.gp_enabled:
            try:
                for aid in cand_list:
                    mu, sd = self.gp_policy.predict_action(ctx_vec, int(aid), bloom_target, profile_id)
                    rows.append(
                        RolloutEstimate(
                            action_id=int(aid),
                            bloom=str(getattr(bloom_target, "value", bloom_target)),
                            horizon_steps=1,
                            source_model="gp_policy",
                            expected_reward=float(mu),
                            uncertainty=float(sd),
                        )
                    )
            except Exception:
                pass
        try:
            for row in list((neural_world_decision or {}).get("topk") or []):
                rows.append(
                    RolloutEstimate(
                        action_id=int(row.get("action_id") or 0),
                        bloom=str(getattr(bloom_target, "value", bloom_target)),
                        horizon_steps=1,
                        source_model="neural_world_model",
                        expected_reward=float(row.get("utility", 0.0) or 0.0),
                        uncertainty=float(row.get("uncertainty", 0.5) or 0.5),
                    )
                )
        except Exception:
            pass
        return rows

    def _god_hand_shadow_decision(
        self,
        *,
        hub_state: Optional[Any],
        student_text: str,
        semantic_intent: Dict[str, Any],
        concept_id: str,
        kg_ctx: Any,
        domain_id: str,
        bloom_state: BloomState,
        bloom_target: BloomLevel,
        cand_list: Sequence[int],
        action_id: int,
        action_name: str,
        planner_action_id: int,
        profile_id: Optional[str],
        ctx_vec: torch.Tensor,
        mastery_scalar: float,
        focus_score: float,
        strategy_uncertainty: float,
        rag_score_live: float,
        contradiction_signal_live: Dict[str, Any],
        belief_top_live: float,
        reasoning_avg_live: float,
        force_explain: bool,
        latency_sec: float,
        progress_gate: Dict[str, Any],
        progress_repair_mode: bool,
        autonomy_gate_info: Dict[str, Any],
        reasoning_policy_decision: Dict[str, Any],
        strategy_action_decision: Dict[str, Any],
        strategy_bloom_decision: Dict[str, Any],
        bloom_policy_decision: Dict[str, Any],
        hybrid_decision: Optional[Dict[str, Any]],
        neural_world_decision: Dict[str, Any],
        kt_state_live: Optional[Dict[str, Any]],
        step_now: int,
        prereq_gap_prob: float,
        prereq_count: float,
        evidence_count: float,
        concept_depth: float,
        selected_technique: str,
        technique_stage: str,
        technique_spacing_due: bool,
    ) -> Optional[Dict[str, Any]]:
        if not getattr(self, "god_hand", None):
            return None
        try:
            candidate_ids = []
            for aid in list(cand_list) + [int(action_id), int(planner_action_id)]:
                aid = int(aid)
                if 0 <= aid < NUM_WORLD_ACTIONS and aid not in candidate_ids:
                    candidate_ids.append(aid)
            action_candidates: List[CandidateAction] = []
            selected_name = str((strategy_action_decision or {}).get("selected_action") or "").strip().upper()
            hybrid_suggested = None if not hybrid_decision else hybrid_decision.get("suggested_action_id")
            neural_top = neural_world_decision.get("top_action_id")
            for aid in candidate_ids:
                name = str(WORLD_ACTIONS[int(aid)])
                action_candidates.append(
                    CandidateAction(
                        action_id=int(aid),
                        action_name=name,
                        base_score=1.0 if int(aid) == int(action_id) else 0.0,
                        allowed=True,
                        assessment_mode=str((strategy_action_decision or {}).get("assessment_type") or ("pending" if self.pending_spec is not None else "none")),
                        response_style=("explain" if force_explain else "guided"),
                        retrieval_scope="concept",
                        source_tags=["candidate_set", "shadow"],
                        features={
                            "planner_selected": 1.0 if int(aid) == int(planner_action_id) else 0.0,
                            "final_selected": 1.0 if int(aid) == int(action_id) else 0.0,
                            "strategy_selected": 1.0 if (selected_name and name == selected_name) else 0.0,
                            "hybrid_suggested": 1.0 if (hybrid_suggested is not None and int(aid) == int(hybrid_suggested)) else 0.0,
                            "neural_top": 1.0 if (neural_top is not None and int(aid) == int(neural_top)) else 0.0,
                        },
                    )
                )
            bloom_candidates = [
                CandidateBloom(
                    bloom=str(level.value),
                    base_score=1.0 if str(level.value) == str(getattr(bloom_target, "value", bloom_target)) else 0.0,
                    allowed=True,
                    source_tags=["shadow"],
                    features={
                        "selected": 1.0 if str(level.value) == str(getattr(bloom_target, "value", bloom_target)) else 0.0,
                        "current": 1.0 if str(level.value) == str(getattr(getattr(bloom_state, "current", None), "value", bloom_state.current)) else 0.0,
                    },
                )
                for level in BloomLevel
            ]
            advisor_votes = self._god_hand_build_advisor_votes(
                cand_list=candidate_ids,
                bloom_target=bloom_target,
                profile_id=profile_id,
                ctx_vec=ctx_vec,
                strategy_uncertainty=float(strategy_uncertainty),
                kt_state_live=kt_state_live,
                bloom_policy_decision=bloom_policy_decision,
                strategy_bloom_decision=strategy_bloom_decision,
                strategy_action_decision=strategy_action_decision,
                reasoning_policy_decision=reasoning_policy_decision,
                hybrid_decision=hybrid_decision,
                neural_world_decision=neural_world_decision,
                autonomy_gate_info=autonomy_gate_info,
                planner_action_id=int(planner_action_id),
            )
            rollouts = self._god_hand_build_rollouts(
                cand_list=candidate_ids,
                bloom_target=bloom_target,
                profile_id=profile_id,
                ctx_vec=ctx_vec,
                neural_world_decision=neural_world_decision,
            )
            decision_state = TutorDecisionState(
                ts=float(time.time()),
                profile_id=str(profile_id or getattr(self.profile, "student_id", "default")),
                session_id=str(getattr(self, "_god_hand_session_id", "")),
                mode="tutor",
                concept_id=str(concept_id),
                concept_title=str(getattr(kg_ctx, "concept_title", "") or concept_id),
                domain_id=str(domain_id or "general"),
                current_bloom=str(getattr(getattr(bloom_state, "current", None), "value", "remember")),
                semantic_request_type=str((semantic_intent or {}).get("request_type") or "unknown"),
                semantic_answer_mode=str((semantic_intent or {}).get("answer_mode") or "lesson_explain"),
                semantic_depth=str((semantic_intent or {}).get("depth") or "medium"),
                explanation_style=str((semantic_intent or {}).get("explanation_style") or "standard"),
                force_explain=bool(force_explain),
                pending_assessment=bool(self.pending_spec is not None),
                mastery=float(mastery_scalar),
                uncertainty=float(strategy_uncertainty),
                focus_score=float(focus_score),
                fatigue_score=float((1.0 - float(focus_score))),
                stuck_score=float((getattr(self.env, "last_reward_components", {}) or {}).get("stuck", 0.0) or 0.0),
                reward_ema=float(self._reward_ema),
                last_rubric_score=float(getattr(self.last_rubric, "score", 0.5) or 0.5) if self.last_rubric else 0.5,
                prereq_gap_prob=float(prereq_gap_prob),
                prereq_count=int(prereq_count),
                evidence_count=int(evidence_count),
                concept_depth=int(concept_depth),
                step_in_episode=int(step_now),
                time_in_session_min=float(getattr(self.env, "time_elapsed_sec", 0.0) or 0.0) / 60.0,
                rag_score=float(rag_score_live),
                belief_confidence=float(belief_top_live),
                belief_contradictions_total=int((contradiction_signal_live or {}).get("dedup_total", 0) or 0),
                reasoning_confidence=float(reasoning_avg_live),
                tool_error_rate=0.0,
                history=self._god_hand_history_turns(max_items=8),
                dense_features={
                    "selected_technique_present": 1.0 if str(selected_technique).strip() else 0.0,
                    "technique_spacing_due": 1.0 if bool(technique_spacing_due) else 0.0,
                    "progress_gate_ready": float(1.0 if bool((progress_gate or {}).get("ready")) else 0.0),
                },
                sparse_features={
                    "selected_technique": str(selected_technique or ""),
                    "technique_stage": str(technique_stage or ""),
                    "student_text": str(student_text or "")[:180],
                },
                flags={
                    "progress_repair_mode": bool(progress_repair_mode),
                    "autonomy_gate_enabled": bool((autonomy_gate_info or {}).get("enabled") or False),
                    "reasoning_hard_gate": bool(str((reasoning_policy_decision or {}).get("hard_gate") or "").strip()),
                },
            )
            decision = self.god_hand.select_decision(
                decision_state,
                action_candidates=action_candidates,
                bloom_candidates=bloom_candidates,
                advisor_votes=advisor_votes,
                rollout_estimates=rollouts,
                baseline_action_id=int(action_id),
                baseline_action_name=str(action_name),
                baseline_bloom=str(getattr(bloom_target, "value", bloom_target)),
                mode=self.god_hand_mode,
            )
            self._god_hand_pending_bundle = {
                "state": decision_state,
                "action_candidates": list(action_candidates),
                "bloom_candidates": list(bloom_candidates),
                "advisor_votes": list(advisor_votes),
                "rollout_estimates": list(rollouts),
                "decision": decision,
            }
            payload = {
                "enabled": True,
                "mode": str(self.god_hand_mode),
                "ready": bool(self.god_hand.is_ready()),
                "baseline_action_id": int(decision.baseline_action_id),
                "baseline_action_name": str(decision.baseline_action_name),
                "baseline_bloom": str(decision.baseline_bloom),
                "network_action_id": int(decision.network_action_id),
                "network_action_name": str(decision.network_action_name),
                "network_bloom": str(decision.network_bloom),
                "final_action_id": int(decision.final_action_id),
                "final_action_name": str(decision.final_action_name),
                "final_bloom": str(decision.final_bloom),
                "override_applied": bool(decision.override_applied),
                "policy_confidence": float(decision.policy_confidence),
                "uncertainty": float(decision.uncertainty),
                "value_estimate": float(decision.value_estimate),
                "advisor_weights": dict(decision.advisor_weights or {}),
                "ranked_actions_top3": [
                    {
                        "action_id": int(row.action_id),
                        "action_name": str(row.action_name),
                        "probability": float(row.probability),
                        "uncertainty": float(row.uncertainty),
                    }
                    for row in list(decision.ranked_actions or [])[:3]
                ],
                "ranked_blooms_top3": [
                    {
                        "bloom": str(row.bloom),
                        "probability": float(row.probability),
                        "uncertainty": float(row.uncertainty),
                    }
                    for row in list(decision.ranked_blooms or [])[:3]
                ],
                "rationale": list(decision.rationale or []),
            }
            self._last_god_hand_decision = dict(payload)
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(hub_state, "god_hand", payload)
                self.cognitive_hub.append_audit(
                    hub_state,
                    "god_hand_shadow_decision",
                    data={
                        "baseline_action_name": str(decision.baseline_action_name),
                        "network_action_name": str(decision.network_action_name),
                        "override_applied": bool(decision.override_applied),
                    },
                )
            return payload
        except Exception as exc:
            payload = {
                "enabled": True,
                "mode": str(self.god_hand_mode),
                "error": str(exc)[:240],
            }
            self._god_hand_pending_bundle = None
            self._last_god_hand_decision = dict(payload)
            if hub_state is not None:
                try:
                    self.cognitive_hub.write_module_structured(hub_state, "god_hand", payload)
                except Exception:
                    pass
            return payload

    def _god_hand_observe_outcome(
        self,
        *,
        hub_state: Optional[Any],
        reward_total: float,
        quality: float,
        rubric_score: Optional[float],
        mastery_after: float,
        uncertainty_after: float,
        stuck_after: float,
        latency_sec: float,
        grounded: bool = True,
        unsupported: bool = False,
        trap_hit: bool = False,
        extras: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not getattr(self, "god_hand", None):
            return {}
        bundle = dict(getattr(self, "_god_hand_pending_bundle", None) or {})
        if not bundle:
            return {}
        self._god_hand_pending_bundle = None
        try:
            outcome = DecisionOutcome(
                reward_total=float(reward_total),
                quality=float(max(0.0, min(1.0, quality))),
                rubric_score=float(rubric_score if rubric_score is not None else quality),
                mastery_after=float(max(0.0, min(1.0, mastery_after))),
                uncertainty_after=float(max(0.0, min(1.0, uncertainty_after))),
                stuck_after=float(max(0.0, min(1.0, stuck_after))),
                latency_sec=float(max(0.0, latency_sec)),
                grounded=bool(grounded),
                unsupported=bool(unsupported),
                trap_hit=bool(trap_hit),
                extras=dict(extras or {}),
            )
            example = self.god_hand.build_training_example(
                state=bundle["state"],
                action_candidates=bundle["action_candidates"],
                bloom_candidates=bundle["bloom_candidates"],
                advisor_votes=bundle["advisor_votes"],
                rollout_estimates=bundle["rollout_estimates"],
                decision=bundle["decision"],
                outcome=outcome,
            )
            report = dict(self.god_hand.observe_outcome(example) or {})
            self._last_god_hand_train = dict(report)
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "god_hand_train",
                    {
                        "outcome": {
                            "reward_total": float(reward_total),
                            "quality": float(quality),
                            "rubric_score": (None if rubric_score is None else float(rubric_score)),
                            "mastery_after": float(mastery_after),
                            "uncertainty_after": float(uncertainty_after),
                            "stuck_after": float(stuck_after),
                            "latency_sec": float(latency_sec),
                            "grounded": bool(grounded),
                            "unsupported": bool(unsupported),
                            "trap_hit": bool(trap_hit),
                        },
                        "train_report": dict(report),
                    },
                )
                self.cognitive_hub.append_audit(
                    hub_state,
                    "god_hand_observe_outcome",
                    data={
                        "trained": bool((report or {}).get("trained")),
                        "replay_size": float((report or {}).get("replay_size") or 0.0),
                    },
                )
            return report
        except Exception as exc:
            report = {"error": str(exc)[:240]}
            self._last_god_hand_train = dict(report)
            if hub_state is not None:
                try:
                    self.cognitive_hub.write_module_structured(hub_state, "god_hand_train", report)
                except Exception:
                    pass
            return report

    def reasoning_snapshot(self, max_rules: int = 8) -> str:
        if not hasattr(self, "reasoning_core") or self.reasoning_core is None:
            return ""
        return self.reasoning_core.render_context(max_rules=max_rules)

    def reasoning_prove(self, text: str) -> Dict[str, Any]:
        if not hasattr(self, "reasoning_core") or self.reasoning_core is None:
            return {"ok": False, "error": "reasoning_core_unavailable"}
        q = str(text or "").strip()
        if not q:
            return {"ok": False, "error": "empty_query"}
        try:
            proof = self.reasoning_core.prove(q)
            return {
                "ok": True,
                "query": q,
                "status": str(proof.status),
                "answer": str(proof.answer),
                "confidence": float(proof.confidence),
                "contradiction_count": int(proof.contradiction_count),
                "steps": [dict(getattr(s, "__dict__", {})) for s in list(proof.steps or [])[:24]],
                "assumptions": list(proof.assumptions or [])[:24],
                "solver_stats": dict(proof.solver_stats or {}),
            }
        except Exception as e:
            return {"ok": False, "error": str(e)[:240]}

    def reasoning_solve(self, text: str) -> Dict[str, Any]:
        if not hasattr(self, "reasoning_core") or self.reasoning_core is None:
            return {"ok": False, "error": "reasoning_core_unavailable"}
        q = str(text or "").strip()
        if not q:
            return {"ok": False, "error": "empty_query"}
        try:
            proof = self.reasoning_core.solve_math(q)
            return {
                "ok": True,
                "query": q,
                "status": str(proof.status),
                "answer": str(proof.answer),
                "confidence": float(proof.confidence),
                "contradiction_count": int(proof.contradiction_count),
                "steps": [dict(getattr(s, "__dict__", {})) for s in list(proof.steps or [])[:24]],
                "assumptions": list(proof.assumptions or [])[:24],
                "solver_stats": dict(proof.solver_stats or {}),
            }
        except Exception as e:
            return {"ok": False, "error": str(e)[:240]}

    def reasoning_diag(self) -> Dict[str, Any]:
        if not hasattr(self, "reasoning_core") or self.reasoning_core is None:
            return {"ok": False, "error": "reasoning_core_unavailable"}
        try:
            diag = self.reasoning_core.diagnose_contradictions()
            diag["ok"] = True
            return diag
        except Exception as e:
            return {"ok": False, "error": str(e)[:240]}

    def reasoning_shadow_snapshot(self, k: int = 8, max_chars: int = 1800) -> str:
        if not hasattr(self, "reasoning_core") or self.reasoning_core is None:
            return ""
        if hasattr(self.reasoning_core, "shadow_table"):
            return self.reasoning_core.shadow_table(k=max(1, int(k)), max_chars=max_chars)
        return ""

    def reasoning_stats_snapshot(self) -> Dict[str, Any]:
        if not hasattr(self, "reasoning_core") or self.reasoning_core is None:
            return {"ok": False, "error": "reasoning_core_unavailable"}
        try:
            out = dict(self.reasoning_core.stats() or {})
            out["ok"] = True
            return out
        except Exception as e:
            return {"ok": False, "error": str(e)[:240]}

    def _native_reasoning_v2_payload(
        self,
        decision: Optional[Dict[str, Any]],
        *,
        shadow_action: str = "",
        delta_reason: str = "",
    ) -> Dict[str, Any]:
        dec = dict(decision or {})
        ev = dict(dec.get("evidence") or {})
        query = dict(ev.get("query") or {})
        proof = dict(ev.get("proof_result") or {})
        plan = dict(ev.get("reasoning_plan") or {})
        contradictions = dict(ev.get("contradictions") or {})
        solver_stats = dict(proof.get("solver_stats") or {})
        steps = list(proof.get("steps") or [])
        proof_depth = int(solver_stats.get("path_len") or len(steps) or 0)
        proof_width = int(
            query.get("context", {}).get("max_width")
            or getattr(self.reasoning_core, "max_width", 0)
            or 0
        )
        payload = {
            "query_type": str(query.get("query_type") or ""),
            "status": str(proof.get("status") or ""),
            "confidence": float(dec.get("confidence") or 0.0),
            "uncertainty": float(dec.get("uncertainty") or 0.0),
            "proof_confidence": float(proof.get("confidence") or 0.0),
            "proof_depth": int(max(0, proof_depth)),
            "proof_width": int(max(0, proof_width)),
            "contradictions_total": int(contradictions.get("contradictions_total") or 0),
            "contradictions_resolved": int(contradictions.get("contradictions_resolved") or 0),
            "remediation_required": bool(contradictions.get("remediation_required") or False),
            "solver_used": str(ev.get("solver_used") or solver_stats.get("solver") or "none"),
            "solver_timeout": bool(ev.get("solver_timeout") or solver_stats.get("timeout") or False),
            "solver_unknown": bool(ev.get("solver_unknown") or solver_stats.get("unknown") or False),
            "solver_unsat": bool(ev.get("solver_unsat") or solver_stats.get("unsat") or False),
            "candidate_actions_scored": list(ev.get("candidate_actions_scored") or [])[:16],
            "chosen_action": str(ev.get("chosen_action") or plan.get("chosen_action") or ""),
            "shadow_action": str(shadow_action or ""),
            "delta_reason": str(delta_reason or "")[:160],
            "proof_hit": bool(ev.get("proof_hit") or False),
            "math_solve_hit": bool(ev.get("math_solve_hit") or False),
            "contradiction_gate_triggered": bool(ev.get("contradiction_gate_triggered") or False),
        }
        return payload

    def _native_reasoning_authority_ok(self, decision: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
        dec = dict(decision or {})
        if not dec:
            return False, "no_decision"
        ev = dict(dec.get("evidence") or {})
        conf = float(dec.get("confidence") or 0.0)
        conf_min = float(os.environ.get("ZEUS_REASONING_PROOF_CONF_MIN", "0.62"))
        if bool(ev.get("solver_timeout") or ev.get("solver_unknown")):
            return False, "solver_unstable"
        if conf < conf_min:
            return False, "low_confidence"
        return True, "ok"

    def _native_reasoning_strict_active(self) -> Tuple[bool, str]:
        if not bool(self.native_reasoning_v2):
            return False, "v2_disabled"
        if bool(self.reasoning_strict_enable):
            return True, "env_strict_enable"
        if os.environ.get("ZEUS_REASONING_STRICT_AUTO", "0") != "1":
            return False, "strict_disabled"
        try:
            k = max(20, int(os.environ.get("ZEUS_REASONING_STRICT_AUTO_WINDOW", "120")))
            min_rows = max(10, int(os.environ.get("ZEUS_REASONING_STRICT_AUTO_MIN_ROWS", "40")))
            max_diff = float(os.environ.get("ZEUS_REASONING_STRICT_AUTO_MAX_DIFF", "0.18"))
            sm = self.reasoning_core.shadow_metrics(k=k)
            rows = int(sm.get("rows") or 0)
            diff_rate = float(sm.get("different_rate") or 1.0)
            if rows < min_rows:
                return False, "shadow_rows_low"
            if diff_rate > max_diff:
                return False, "shadow_diff_high"
            return True, "shadow_stable"
        except Exception:
            return False, "strict_auto_error"

    def cognitive_hub_snapshot(self, max_chars: int = 1200) -> str:
        if not hasattr(self, "cognitive_hub") or self.cognitive_hub is None:
            return ""
        return self.cognitive_hub.render_context(max_chars=max_chars)

    def autonomy_snapshot(self, max_chars: int = 1200) -> str:
        if not hasattr(self, "autonomy_core") or self.autonomy_core is None:
            return ""
        return self.autonomy_core.render_context(max_chars=max_chars)

    def reasoning_policy_snapshot(self, max_chars: int = 1200) -> str:
        if not hasattr(self, "reasoning_policy") or self.reasoning_policy is None:
            return ""
        return self.reasoning_policy.render_context(max_chars=max_chars)

    def reasoning_policy_transfer_snapshot(self, max_rows: int = 8, max_chars: int = 1800) -> str:
        if not hasattr(self, "reasoning_policy") or self.reasoning_policy is None:
            return ""
        if hasattr(self.reasoning_policy, "render_transfer_table"):
            return self.reasoning_policy.render_transfer_table(max_rows=max_rows, max_chars=max_chars)
        return ""

    def neural_world_snapshot(self, max_chars: int = 1200) -> str:
        if not hasattr(self, "neural_world_model") or self.neural_world_model is None:
            return ""
        if hasattr(self.neural_world_model, "render_context"):
            return self.neural_world_model.render_context(max_chars=max_chars)
        return ""

    @staticmethod
    def _hash_to_unit(text: str) -> float:
        t = str(text or "").strip().lower()
        if not t:
            return 0.0
        try:
            h = hashlib.sha1(t.encode("utf-8")).hexdigest()[:8]
            return float(int(h, 16) / float(0xFFFFFFFF))
        except Exception:
            return 0.0

    def _spacing_state_for_concept(self, concept_id: str) -> Dict[str, float]:
        cid = str(concept_id or "").strip().lower()
        out = {"due": 0.0, "interval": 0.0, "streak": 0.0}
        try:
            if getattr(self, "tutor_strategy", None) is not None and cid:
                p = self.tutor_strategy.payload()
                row = dict((p.get("spacing_schedule") or {}).get(cid) or {})
                step_now = float(int(getattr(self.env, "step_in_episode", 0) or 0))
                due_step = float(row.get("due_step") or 0.0)
                last_step = float(row.get("last_step") or -1.0)
                out["due"] = 1.0 if (last_step >= 0.0 and step_now >= due_step) else 0.0
                out["interval"] = float(row.get("interval") or 0.0)
                out["streak"] = float(row.get("streak") or 0.0)
        except Exception:
            pass
        return out

    def _build_neural_world_state(
        self,
        *,
        concept_id: str,
        mastery: float,
        uncertainty: float,
        focus_score: float,
        confusion_flag: bool,
        fatigue_flag: bool,
        contradiction_total: int,
        contradiction_flag: bool,
        pending_assessment: bool,
        bloom_target: BloomLevel,
        last_action_name: str,
        spacing: Optional[Dict[str, float]] = None,
    ) -> List[float]:
        sp = dict(spacing or self._spacing_state_for_concept(concept_id))
        bvals = [b.value for b in BloomLevel]
        bname = str(getattr(bloom_target, "value", bloom_target) or "").strip().lower()
        try:
            bidx = float(bvals.index(bname))
        except Exception:
            bidx = 0.0
        last_idx = float(WORLD_ACTIONS.index(last_action_name)) if str(last_action_name or "") in WORLD_ACTIONS else 0.0
        n_actions = max(1.0, float(max(1, len(WORLD_ACTIONS) - 1)))
        def _u01(x: float) -> float:
            return float(max(0.0, min(1.0, float(x))))
        vec = [
            _u01(float(mastery)),
            _u01(float(uncertainty)),
            1.0 if bool(confusion_flag) else 0.0,
            1.0 if bool(fatigue_flag) else 0.0,
            _u01(float(focus_score)),
            _u01(float(sp.get("due") or 0.0)),
            _u01(float(float(sp.get("interval") or 0.0) / 60.0)),
            _u01(float(float(sp.get("streak") or 0.0) / 4.0)),
            1.0 if bool(contradiction_flag) else 0.0,
            _u01(float(max(0, int(contradiction_total)) / 4.0)),
            self._hash_to_unit(concept_id),
            _u01(float(last_idx / n_actions)),
            1.0 if bool(pending_assessment) else 0.0,
            _u01(float(bidx / max(1.0, float(len(bvals) - 1)))),
        ]
        return [float(x) for x in vec]

    def hybrid_snapshot(self) -> Dict[str, Any]:
        if not hasattr(self, "hybrid_controller") or self.hybrid_controller is None:
            return {"enabled": False}
        p = self.hybrid_controller.payload()
        p["enabled"] = True
        return p

    def tutor_strategy_snapshot(self, max_chars: int = 1200) -> str:
        if not hasattr(self, "tutor_strategy") or self.tutor_strategy is None:
            return ""
        return self.tutor_strategy.render_context(max_chars=max_chars)

    def knowledge_trace_snapshot(self, max_items: int = 8, max_chars: int = 1200) -> str:
        if not hasattr(self, "knowledge_tracer") or self.knowledge_tracer is None:
            return ""
        step_now = int(getattr(self.env, "step_in_episode", 0) or 0)
        return self.knowledge_tracer.render_context(
            max_items=max_items,
            step_in_episode=step_now,
            max_chars=max_chars,
        )

    def _sprint_bucket(self, action_name: str) -> str:
        try:
            if hasattr(self, "tutor_strategy") and self.tutor_strategy is not None:
                return str(self.tutor_strategy.action_bucket(action_name) or "explain")
        except Exception:
            pass
        a = str(action_name or "").strip().upper()
        if a in {"ASK_CHECKPOINT_QUIZ", "SPACED_RECALL", "ASK_STUDENT_TO_TEACH_BACK", "SOCRATIC_QUESTION"}:
            return "retrieval"
        if a in {"GIVE_EXAMPLE", "EXPLAIN_ANALOGY"}:
            return "worked"
        return "explain"

    def _sprint_mix_targets(self) -> Dict[str, float]:
        try:
            if hasattr(self, "tutor_strategy") and self.tutor_strategy is not None:
                return dict(self.tutor_strategy.sprint_mix_targets(self.sprint_mix_mode))
        except Exception:
            pass
        if str(self.sprint_mix_mode or "").strip().lower() in {"fixed", "50_25_25", "balanced"}:
            return {"retrieval": 0.50, "worked": 0.25, "explain": 0.25}
        return {"retrieval": 0.50, "worked": 0.31, "explain": 0.19}

    def sprint_status(self) -> Dict[str, Any]:
        state = dict(getattr(self, "_sprint_state", {}) or {})
        mix_counts = dict(state.get("mix_counts") or {})
        total = max(1, int(sum(max(0, int(mix_counts.get(k, 0))) for k in ("retrieval", "worked", "explain"))))
        mix_ratio = {
            "retrieval": float(max(0, int(mix_counts.get("retrieval", 0))) / float(total)),
            "worked": float(max(0, int(mix_counts.get("worked", 0))) / float(total)),
            "explain": float(max(0, int(mix_counts.get("explain", 0))) / float(total)),
        }
        return {
            "enabled": bool(self.sprint_enabled),
            "mix_mode": str(self.sprint_mix_mode),
            "mix_targets": dict(self._sprint_mix_targets()),
            "mix_counts": mix_counts,
            "mix_ratio": mix_ratio,
            "phase": str(state.get("phase") or ""),
            "phase_concept": str(state.get("phase_concept") or ""),
            "last_retrieval_check_ts": float(state.get("last_retrieval_check_ts") or 0.0),
            "cadence_min_low": float(self.sprint_cadence_min_low),
            "cadence_min_high": float(self.sprint_cadence_min_high),
            "mastery_threshold": float(self.sprint_mastery_threshold),
            "uncertainty_threshold": float(self.sprint_uncertainty_threshold),
            "recall_streak_required": int(self.sprint_recall_streak_required),
            "checkpoint_pass_threshold": float(self.progress_checkpoint_pass_threshold),
            "checkpoint_pass_streak_required": int(self.progress_checkpoint_pass_streak),
            "pass_score": float(self.sprint_pass_score),
            "final_mixed_test_ready": bool(state.get("final_mixed_test_ready")),
            "final_mixed_test_announced": bool(state.get("final_mixed_test_announced")),
        }

    def set_sprint_mode(self, enabled: bool, *, mix_mode: Optional[str] = None) -> Dict[str, Any]:
        self.sprint_enabled = bool(enabled)
        if self.sprint_enabled and not bool(getattr(self, "autolearn_enabled", False)):
            self.autolearn_enabled = True
        if mix_mode is not None:
            mm = str(mix_mode or "").strip().lower()
            if mm:
                self.sprint_mix_mode = mm
        if self.sprint_enabled:
            self._sprint_state = {
                "started_ts": float(time.time()),
                "last_retrieval_check_ts": 0.0,
                "phase": "",
                "phase_concept": "",
                "fail_streak": {},
                "recall_streak": {},
                "checkpoint_pass_streak": {},
                "contradiction_remediation_turns": {},
                "mix_counts": {"retrieval": 0, "worked": 0, "explain": 0},
                "final_mixed_test_ready": False,
                "final_mixed_test_announced": False,
                "last_phase_update_ts": 0.0,
            }
        else:
            st = dict(getattr(self, "_sprint_state", {}) or {})
            st["phase"] = ""
            st["phase_concept"] = ""
            st["final_mixed_test_ready"] = False
            self._sprint_state = st
        try:
            if hasattr(self.env, "auto_advance_enabled"):
                self.env.auto_advance_enabled = not bool(self.sprint_enabled)
        except Exception:
            pass
        return self.sprint_status()

    def _norm_concept_key(self, text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(text or "").lower()).strip()

    def _sync_autolearn_plan_path(self) -> str:
        """Prefer kg2_curriculum_plan.json next to the active KG directory."""
        explicit = str(os.environ.get("ZEUS_AUTOLEARN_PLAN_PATH", "") or "").strip()
        candidates: List[str] = []
        if explicit:
            candidates.append(explicit)
        kg_base = ""
        try:
            kg_base = str(getattr(self.kg_provider, "base_dir", "") or "").strip()
        except Exception:
            kg_base = ""
        if kg_base:
            candidates.append(os.path.join(kg_base, "kg2_curriculum_plan.json"))
        candidates.append(os.path.join("Hive_Mind", "kg2_curriculum_plan.json"))
        candidates.append(str(self.autolearn_plan_path or ""))
        seen = set()
        for path in candidates:
            p = os.path.abspath(str(path or "").strip())
            if not p or p in seen:
                continue
            seen.add(p)
            if os.path.isfile(p):
                self.autolearn_plan_path = p
                self._autolearn_plan_items = []
                self._autolearn_plan_mtime = -1.0
                return p
        return str(self.autolearn_plan_path or "")

    @staticmethod
    def _concept_numeric_id(concept_id: str) -> Optional[int]:
        txt = str(concept_id or "").strip()
        if not txt:
            return None
        m = re.fullmatch(r"c0*([0-9]+)", txt, flags=re.I)
        if not m:
            return None
        try:
            return int(m.group(1))
        except Exception:
            return None

    @classmethod
    def _concept_ids_match(cls, left: str, right: str) -> bool:
        l = str(left or "").strip()
        r = str(right or "").strip()
        if not l or not r:
            return False
        if l.lower() == r.lower():
            return True
        ln = cls._concept_numeric_id(l)
        rn = cls._concept_numeric_id(r)
        return (ln is not None) and (rn is not None) and (ln == rn)

    def _concept_title_for_id(self, concept_id: str) -> str:
        cid = str(concept_id or "").strip()
        if not cid:
            return ""
        if not re.fullmatch(r"c\d+", cid, flags=re.I):
            return cid
        rows = self._autolearn_plan_rows(limit=256)
        for row in rows:
            row_cid = str(row.get("concept_id") or "").strip()
            if self._concept_ids_match(row_cid, cid):
                nm = str(row.get("name") or "").strip()
                if nm and not re.fullmatch(r"c\d+", nm, flags=re.I):
                    return nm
        try:
            tr = getattr(self.kg_provider, "_tutor_ready", None)
            if tr is None and hasattr(self.kg_provider, "_load_tutor_ready"):
                tr = self.kg_provider._load_tutor_ready()
            if isinstance(tr, dict):
                info = None
                if cid in tr:
                    info = tr.get(cid) or {}
                if info is None:
                    for k, v in tr.items():
                        if self._concept_ids_match(str(k or "").strip(), cid):
                            info = v or {}
                            break
                if isinstance(info, dict):
                    nm = str(info.get("name") or info.get("title") or info.get("concept_title") or "").strip()
                    if nm and not re.fullmatch(r"c\d+", nm, flags=re.I):
                        return nm
            simple = getattr(self.kg_provider, "_simple_concepts", None)
            if simple is None and hasattr(self.kg_provider, "_load_tutor_ready"):
                try:
                    self.kg_provider._load_tutor_ready()
                    simple = getattr(self.kg_provider, "_simple_concepts", None)
                except Exception:
                    simple = None
            if isinstance(simple, dict):
                info = None
                if cid in simple:
                    info = simple.get(cid) or {}
                if info is None:
                    for k, v in simple.items():
                        if self._concept_ids_match(str(k or "").strip(), cid):
                            info = v or {}
                            break
                if isinstance(info, dict):
                    nm = str(info.get("name") or info.get("title") or info.get("concept_title") or "").strip()
                    if nm and not re.fullmatch(r"c\d+", nm, flags=re.I):
                        return nm
        except Exception:
            pass
        try:
            concept = self.env.curriculum.get_concept(cid)
            if concept and str(concept.title or "").strip():
                return str(concept.title).strip()
        except Exception:
            pass
        return cid

    def _concept_label(self, concept_id: str) -> str:
        cid = str(concept_id or "").strip()
        if not cid:
            return ""
        title = str(self._concept_title_for_id(cid) or "").strip()
        if title and title.lower() != cid.lower():
            return f"{title} ({cid})"
        return title or cid

    @staticmethod
    def _normalize_phrase_for_match(value: Any) -> str:
        s = str(value or "").strip().lower()
        if not s:
            return ""
        s = re.sub(r"[^a-z0-9]+", " ", s)
        s = re.sub(r"\s{2,}", " ", s).strip()
        return s

    def _resolve_concept_id_from_text(self, text: str, *, fallback: str = "") -> str:
        raw = str(text or "").strip()
        if not raw:
            return str(fallback or "").strip()

        # Direct id mention takes priority.
        explicit = re.search(r"\bc0*\d+\b", raw, flags=re.I)
        if explicit:
            return str(explicit.group(0) or "").strip()

        text_norm = self._normalize_phrase_for_match(raw)
        if not text_norm:
            return str(fallback or "").strip()

        candidates: List[Dict[str, str]] = []
        concept_docs: Dict[str, List[str]] = {}

        def _append_candidate(cid: Any, label: Any) -> None:
            cid_s = str(cid or "").strip()
            label_s = str(label or "").strip()
            if not cid_s or not label_s:
                return
            candidates.append({"cid": cid_s, "label": label_s})

        def _append_concept_doc(cid: Any, fragment: Any) -> None:
            cid_s = str(cid or "").strip()
            frag_s = str(fragment or "").strip()
            if not cid_s or not frag_s:
                return
            concept_docs.setdefault(cid_s, []).append(frag_s)

        rows = self._autolearn_plan_rows(limit=512)
        for row in rows:
            cid = str(row.get("concept_id") or "").strip()
            if not cid:
                continue
            nm = str(row.get("name") or "").strip()
            if nm:
                _append_candidate(cid, nm)
                _append_concept_doc(cid, nm)
            title = str(self._concept_title_for_id(cid) or "").strip()
            if title and title.lower() != nm.lower():
                _append_candidate(cid, title)
                _append_concept_doc(cid, title)
            for alias in list(row.get("aliases") or []):
                _append_candidate(cid, alias)
                _append_concept_doc(cid, alias)
            _append_concept_doc(cid, row.get("why") or "")

        try:
            for concept in list(getattr(self.env.curriculum, "concepts", []) or []):
                cid = str(getattr(concept, "concept_id", "") or "").strip()
                title = str(getattr(concept, "title", "") or "").strip()
                if cid and title:
                    _append_candidate(cid, title)
                    _append_concept_doc(cid, title)
        except Exception:
            pass

        try:
            simple = getattr(self.kg_provider, "_simple_concepts", None)
            if simple is None and hasattr(self.kg_provider, "_load_tutor_ready"):
                try:
                    self.kg_provider._load_tutor_ready()
                except Exception:
                    pass
                simple = getattr(self.kg_provider, "_simple_concepts", None)
            if isinstance(simple, dict):
                for cid, info in simple.items():
                    if not isinstance(info, dict):
                        continue
                    _append_candidate(cid, info.get("name") or info.get("title") or "")
                    _append_concept_doc(cid, info.get("name") or info.get("title") or "")
                    for alias in list(info.get("aliases") or []):
                        _append_candidate(cid, alias)
                        _append_concept_doc(cid, alias)
                    _append_concept_doc(cid, info.get("definition") or info.get("canonical_definition") or "")
                    for claim in list(info.get("key_claims") or []):
                        _append_concept_doc(cid, claim)
            tr = getattr(self.kg_provider, "_tutor_ready", None)
            if isinstance(tr, dict):
                for cid, info in tr.items():
                    if not isinstance(info, dict):
                        continue
                    _append_candidate(cid, info.get("name") or info.get("title") or "")
                    _append_concept_doc(cid, info.get("name") or info.get("title") or "")
                    for alias in list(info.get("aliases") or []):
                        _append_candidate(cid, alias)
                        _append_concept_doc(cid, alias)
                    _append_concept_doc(cid, info.get("definition") or info.get("canonical_definition") or "")
                    for claim in list(info.get("key_claims") or []):
                        _append_concept_doc(cid, claim)
        except Exception:
            pass

        best_cid = ""
        best_len = -1
        best_score = -1
        text_tokens = {tok for tok in text_norm.split() if tok}
        stop_tokens = {
            "a", "an", "and", "are", "as", "at", "about", "by", "can", "could", "define",
            "describe", "explain", "for", "from", "give", "how", "i", "in", "is", "it",
            "its", "meaning", "mean", "of", "on", "please", "show", "tell", "that", "the",
            "this", "to", "understand", "what", "when", "where", "which", "why", "with", "you",
            "your",
        }
        seen_pairs = set()
        for row in candidates:
            cid = str(row.get("cid") or "").strip()
            label = str(row.get("label") or "").strip()
            if not cid or not label:
                continue
            key = (cid.lower(), label.lower())
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            label_norm = self._normalize_phrase_for_match(label)
            if len(label_norm) < 2:
                continue
            score = -1
            if label_norm in text_norm:
                # Exact phrase hit is the strongest match.
                score = 1000 + len(label_norm)
            else:
                label_tokens = [
                    tok for tok in label_norm.split()
                    if len(tok) >= 3 and tok not in stop_tokens
                ]
                if not label_tokens:
                    continue
                overlap = [tok for tok in label_tokens if tok in text_tokens]
                if not overlap:
                    continue
                overlap_ratio = float(len(overlap)) / float(max(1, len(label_tokens)))
                if (
                    len(overlap) >= 2
                    or overlap_ratio >= 0.80
                    or (len(label_tokens) == 1 and len(overlap) == 1 and len(label_tokens[0]) >= 5)
                ):
                    score = int(100.0 * overlap_ratio) + min(len(label_norm), 40)
            if score < 0:
                continue
            if score > best_score or (score == best_score and len(label_norm) > best_len):
                best_score = score
                best_len = len(label_norm)
                best_cid = cid
        if best_score < 0:
            # Fallback pass: score against concept docs (definition + key claims + aliases)
            # so prompts like "modulus, argument, imaginary unit" map to complex numbers
            # even when exact name phrase is absent from the user turn.
            query_tokens = [tok for tok in text_norm.split() if len(tok) >= 3 and tok not in stop_tokens]
            if query_tokens and concept_docs:
                doc_best_cid = ""
                doc_best_score = -1
                query_bigram_keys = set()
                for i in range(0, max(0, len(query_tokens) - 1)):
                    query_bigram_keys.add(f"{query_tokens[i]} {query_tokens[i + 1]}")
                for cid, frags in concept_docs.items():
                    if not frags:
                        continue
                    doc_norm = self._normalize_phrase_for_match(" ".join([str(x) for x in frags if str(x).strip()]))
                    if not doc_norm:
                        continue
                    doc_tokens = {tok for tok in doc_norm.split() if len(tok) >= 3 and tok not in stop_tokens}
                    if not doc_tokens:
                        continue
                    overlap = [tok for tok in query_tokens if tok in doc_tokens]
                    if not overlap:
                        continue
                    overlap_ratio = float(len(set(overlap))) / float(max(1, len(set(query_tokens))))
                    if len(set(overlap)) < 2 and overlap_ratio < 0.50:
                        continue
                    bigram_hits = 0
                    for bg in query_bigram_keys:
                        if bg and bg in doc_norm:
                            bigram_hits += 1
                    score = (len(set(overlap)) * 14) + (bigram_hits * 9)
                    if score > doc_best_score:
                        doc_best_score = score
                        doc_best_cid = str(cid or "").strip()
                if doc_best_score > 0 and doc_best_cid:
                    return doc_best_cid
            return str(fallback or "").strip()
        return best_cid or str(fallback or "").strip()

    def _render_book_curriculum(self, max_items: int = 12) -> str:
        concepts = list(getattr(self.env.curriculum, "concepts", []) or [])
        if not concepts:
            return ""
        lines = ["Curriculum from the loaded book:"]
        for i, concept in enumerate(concepts[: max(1, int(max_items))], start=1):
            cid = str(getattr(concept, "concept_id", "") or "").strip()
            title = str(getattr(concept, "title", "") or "").strip() or self._concept_title_for_id(cid)
            prereqs = list(getattr(concept, "prereqs", []) or [])
            prereq_txt = ", ".join(prereqs[:4]) if prereqs else "none"
            lines.append(f"{i}. {title} ({cid})")
            if prereqs:
                lines.append(f"   Prerequisites: {prereq_txt}")
        lines.append("Say which concept to start, or type :concept <id> in the CLI.")
        return "\n".join(lines)

    def _load_autolearn_plan(self, force: bool = False) -> List[Dict[str, Any]]:
        path = str(self.autolearn_plan_path or "").strip()
        if not path:
            self._autolearn_plan_items = []
            self._autolearn_plan_mtime = -1.0
            return []
        try:
            mtime = float(os.path.getmtime(path))
        except Exception:
            self._autolearn_plan_items = []
            self._autolearn_plan_mtime = -1.0
            return []
        if (not force) and self._autolearn_plan_items and abs(mtime - self._autolearn_plan_mtime) < 1e-9:
            return list(self._autolearn_plan_items)
        items: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            rows = list((data or {}).get("items") or []) if isinstance(data, dict) else []
            for i, row in enumerate(rows, start=1):
                if not isinstance(row, dict):
                    continue
                name = str(row.get("name") or row.get("concept_id") or "").strip()
                if not name:
                    continue
                # kg2 plans may omit concept_id; keep deterministic fallback aligned with
                # FileKGProvider simple-schema ids (c0, c1, ...).
                cid = str(row.get("concept_id") or "").strip()
                if not cid:
                    cid = f"c{max(0, i - 1)}"
                try:
                    order = int(row.get("global_order") or row.get("priority_rank") or i)
                except Exception:
                    order = i
                prereqs = [str(x).strip() for x in list(row.get("prerequisites") or []) if str(x).strip()]
                eqs = [str(x).strip() for x in list(row.get("key_equations") or []) if str(x).strip()]
                aliases = [str(x).strip() for x in list(row.get("aliases") or []) if str(x).strip()]
                items.append(
                    {
                        "name": name,
                        "concept_id": cid,
                        "doc": str(row.get("doc") or "").strip(),
                        "order": int(order),
                        "why": str(row.get("why") or "").strip(),
                        "bloom_start": str(row.get("bloom_start") or "understand").strip().lower() or "understand",
                        "prerequisites": prereqs,
                        "key_equations": eqs,
                        "aliases": aliases,
                    }
                )
            items.sort(key=lambda x: (int(x.get("order", 10**9)), str(x.get("name") or "")))
        except Exception:
            items = []
        self._autolearn_plan_items = items
        self._autolearn_plan_mtime = mtime
        return list(items)

    def _resolve_autolearn_sequence(self) -> List[str]:
        mode = "curriculum"
        try:
            mode = str(getattr(self.env, "learning_order_mode", "curriculum") or "curriculum").strip().lower()
        except Exception:
            mode = "curriculum"

        if mode == "curriculum":
            seq: List[str] = []
            seen = set()
            try:
                for c in list(getattr(self.env.curriculum, "concepts", []) or []):
                    cid = str(getattr(c, "concept_id", "") or "").strip()
                    if not cid or cid in seen:
                        continue
                    seen.add(cid)
                    seq.append(cid)
            except Exception:
                seq = []
            return seq

        # In connectivity mode, prefer the environment's active ordered sequence.
        # This sequence is produced from graph connectivity in server_6_1._apply_learning_order_mode.
        try:
            env_ordered = []
            if hasattr(self.env, "_ordered_concept_ids"):
                env_ordered = list(self.env._ordered_concept_ids() or [])
            if not env_ordered:
                env_ordered = list(getattr(self.env, "learning_order_sequence", []) or [])
            env_ordered = [str(x).strip() for x in env_ordered if str(x).strip()]
            if env_ordered:
                deduped: List[str] = []
                seen = set()
                for cid in env_ordered:
                    if cid in seen:
                        continue
                    seen.add(cid)
                    deduped.append(cid)
                if deduped:
                    return deduped
        except Exception:
            pass

        plan = self._load_autolearn_plan(force=False)
        available: List[str] = []
        if hasattr(self.kg_provider, "list_concepts"):
            try:
                available = list(self.kg_provider.list_concepts() or [])
            except Exception:
                available = []
        available = [str(x).strip() for x in available if str(x).strip()]
        if not plan:
            return available

        if not available:
            out = []
            seen = set()
            for row in plan:
                cid = str(row.get("concept_id") or row.get("name") or "").strip()
                if cid and cid not in seen:
                    seen.add(cid)
                    out.append(cid)
            return out

        by_norm: Dict[str, List[str]] = {}
        for cid in available:
            key = self._norm_concept_key(cid)
            if not key:
                continue
            by_norm.setdefault(key, []).append(cid)

        used = set()
        ordered: List[str] = []
        for row in plan:
            name = str(row.get("name") or "").strip()
            cid_hint = str(row.get("concept_id") or "").strip()
            doc = str(row.get("doc") or "").strip()
            keys = [
                self._norm_concept_key(cid_hint),
                self._norm_concept_key(name),
                self._norm_concept_key(f"{doc}:{name}" if doc and name else ""),
                self._norm_concept_key(doc),
                self._norm_concept_key(name.replace(" ", "_")),
            ]
            keys = [k for k in keys if k]
            picked = None
            for k in keys:
                cand = by_norm.get(k) or []
                for c in cand:
                    if c not in used:
                        picked = c
                        break
                if picked:
                    break
            if picked is None and name:
                nk = self._norm_concept_key(name)
                if len(nk) >= 4:
                    for c in available:
                        ck = self._norm_concept_key(c)
                        if not ck or c in used:
                            continue
                        if nk in ck or ck in nk:
                            picked = c
                            break
            if picked and picked not in used:
                used.add(picked)
                ordered.append(picked)

        for c in available:
            if c not in used:
                ordered.append(c)
        return ordered

    def autolearn_status(self) -> Dict[str, Any]:
        seq = self._resolve_autolearn_sequence()
        current = str(getattr(self.env, "current_concept_id", "") or "")
        learning_mode = str(getattr(self.env, "learning_order_mode", "curriculum") or "curriculum").strip().lower()
        return {
            "enabled": bool(self.autolearn_enabled),
            "plan_path": str(self.autolearn_plan_path or ""),
            "plan_items": len(list(self._autolearn_plan_items or [])),
            "resolved_concepts": len(seq),
            "learning_order_mode": learning_mode,
            "current_concept": current,
            "current_in_plan": bool(current in set(seq)),
            "mastery_threshold": float(self.autolearn_mastery_threshold),
            "min_turns": int(self.autolearn_min_turns),
            "preview": list(seq[:8]),
            "sprint_enabled": bool(self.sprint_enabled),
            "sprint_mastery_threshold": float(self.sprint_mastery_threshold),
            "sprint_uncertainty_threshold": float(self.sprint_uncertainty_threshold),
            "sprint_recall_streak_required": int(self.sprint_recall_streak_required),
        }

    def _autolearn_plan_rows(self, limit: int = 24) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        plan = self._load_autolearn_plan(force=False)
        for i, row in enumerate(list(plan or [])):
            if not isinstance(row, dict):
                continue
            nm = str(row.get("name") or "").strip()
            if not nm:
                continue
            cid = str(row.get("concept_id") or f"c{i}").strip()
            why = str(row.get("why") or "").strip()
            bloom = str(row.get("bloom_start") or "understand").strip().lower() or "understand"
            prereqs = [str(x).strip() for x in list(row.get("prerequisites") or []) if str(x).strip()]
            eqs = [str(x).strip() for x in list(row.get("key_equations") or []) if str(x).strip()]
            aliases = [str(x).strip() for x in list(row.get("aliases") or []) if str(x).strip()]
            rows.append(
                {
                    "concept_id": cid,
                    "name": nm,
                    "why": why,
                    "bloom_start": bloom,
                    "prerequisites": prereqs,
                    "key_equations": eqs,
                    "aliases": aliases,
                    "global_order": int(row.get("order") or i + 1),
                }
            )
            if len(rows) >= int(max(1, limit)):
                break
        return rows

    def _render_ranked_curriculum(self, max_items: int = 12) -> str:
        self._sync_autolearn_plan_path()
        rows = self._autolearn_plan_rows(limit=max_items)
        mode = "curriculum"
        try:
            mode = str(getattr(self.env, "learning_order_mode", "curriculum") or "curriculum").strip().lower()
        except Exception:
            mode = "curriculum"

        if mode == "connectivity":
            seq = list(self._resolve_autolearn_sequence() or [])
            if seq:
                row_pool = self._autolearn_plan_rows(limit=512)
                lines = ["Ranked curriculum (connectivity order):"]
                for i, cid in enumerate(seq[: max(1, int(max_items))], start=1):
                    row_match = None
                    for row in row_pool:
                        rcid = str(row.get("concept_id") or "").strip()
                        if self._concept_ids_match(rcid, cid):
                            row_match = row
                            break
                    nm = ""
                    why = ""
                    bloom = "understand"
                    prereqs: List[str] = []
                    if row_match:
                        nm = str(row_match.get("name") or "").strip()
                        why = str(row_match.get("why") or "").strip()
                        bloom = str(row_match.get("bloom_start") or "understand")
                        prereqs = list(row_match.get("prerequisites") or [])
                    if not nm or re.fullmatch(r"c\d+", nm, flags=re.I):
                        nm = self._concept_title_for_id(cid)
                    display = f"{nm} ({cid})" if cid and nm and nm != cid else (nm or cid)
                    prereq_txt = ", ".join(prereqs[:4]) if prereqs else "none"
                    why_txt = why if why else "high centrality in the concept graph."
                    lines.append(f"{i}. {display}")
                    lines.append(f"   Why: {why_txt}")
                    lines.append(f"   Prerequisites: {prereq_txt}")
                    lines.append(f"   Bloom start: {bloom}")
                lines.append("I will wait for your confirmation before teaching.")
                return "\n".join(lines)

        if not rows:
            preview = list((self.autolearn_status() or {}).get("preview") or [])
            book_msg = self._render_book_curriculum(max_items=max_items)
            if not preview:
                if book_msg:
                    return book_msg
                return (
                    "I don't have a ranked curriculum loaded yet. "
                    "Set one with :autolearn path <file> or load a KG with kg2_curriculum_plan.json."
                )
            lines = ["Ranked curriculum (concept order):"]
            for i, cid in enumerate(preview, start=1):
                label = self._concept_title_for_id(str(cid))
                if label != str(cid):
                    lines.append(f"{i}. {label} ({cid})")
                else:
                    lines.append(f"{i}. {label}")
            if book_msg:
                lines.append("")
                lines.append(book_msg)
            else:
                lines.append("I will wait for your confirmation before teaching.")
            return "\n".join(lines)

        lines = ["Ranked curriculum (AutoLearn plan):"]
        for i, row in enumerate(rows, start=1):
            cid = str(row.get("concept_id") or "").strip()
            nm = str(row.get("name") or "").strip()
            if re.fullmatch(r"c\d+", nm, flags=re.I):
                nm = self._concept_title_for_id(cid or nm)
            display = f"{nm} ({cid})" if cid and nm and nm != cid else (nm or cid)
            why = str(row.get("why") or "").strip()
            bloom = str(row.get("bloom_start") or "understand")
            prereqs = list(row.get("prerequisites") or [])
            prereq_txt = ", ".join(prereqs[:4]) if prereqs else "none"
            why_txt = why if why else "foundational topic in this plan."
            lines.append(f"{i}. {display}")
            lines.append(f"   Why: {why_txt}")
            lines.append(f"   Prerequisites: {prereq_txt}")
            lines.append(f"   Bloom start: {bloom}")
        lines.append("I will wait for your confirmation before teaching.")
        return "\n".join(lines)

    def _render_equation_pack(
        self,
        *,
        concept_id: str,
        kg_ctx: Any,
        max_eq: int = 3,
        preferred_concept_id: str = "",
    ) -> str:
        rows = self._autolearn_plan_rows(limit=64)
        row_match: Optional[Dict[str, Any]] = None
        cid = str(preferred_concept_id or concept_id or "").strip()

        if cid:
            for r in rows:
                if self._concept_ids_match(str(r.get("concept_id") or "").strip(), cid):
                    row_match = r
                    break
        if row_match is None and rows and cid:
            seq = self._resolve_autolearn_sequence()
            try:
                idx = seq.index(cid)
                if 0 <= idx < len(rows):
                    row_match = rows[idx]
            except Exception:
                pass
        if row_match is None and rows:
            row_match = rows[0]

        topic = ""
        eqs: List[str] = []
        prereqs: List[str] = []
        if row_match is not None:
            topic = str(row_match.get("name") or "").strip()
            eqs = [
                self._normalize_terminal_math(str(x).strip())
                for x in list(row_match.get("key_equations") or [])
                if str(x).strip() and self._is_reliable_equation_text(str(x))
            ]
            prereqs = [str(x).strip() for x in list(row_match.get("prerequisites") or []) if str(x).strip()]

        if not topic:
            topic = str(getattr(kg_ctx, "concept_title", "") or cid or "current concept").strip()
        if not eqs:
            claims = [str(x).strip() for x in list(getattr(kg_ctx, "key_claims", []) or []) if str(x).strip()]
            for c in claims:
                if self._is_reliable_equation_text(c):
                    eqs.append(self._normalize_terminal_math(c))
        if not eqs:
            ev = [str(getattr(x, "text", "") or "").strip() for x in list(getattr(kg_ctx, "evidence", []) or [])]
            for t in ev:
                if t and self._is_reliable_equation_text(t):
                    eqs.append(self._normalize_terminal_math(t))
                    if len(eqs) >= max(1, int(max_eq)):
                        break
        eqs = [e for e in eqs if e][: max(1, int(max_eq))]
        if not eqs:
            return (
                f"I don't have reliable equations indexed yet for {topic}. "
                "The current KG row contains prose instead of clean formulas. Regenerate the KG pack or ask for a verbal explanation."
            )

        lines = [f"Core equations for {topic}:"]
        for i, eq in enumerate(eqs, start=1):
            cleaned = self._normalize_terminal_math(re.sub(r"\s+", " ", str(eq)).strip())
            lines.append(f"{i}. {cleaned}")
        if prereqs:
            lines.append("Prerequisites: " + ", ".join(prereqs[:4]))
        lines.append("Reply 'continue' for step-by-step derivation of equation 1.")
        return "\n".join(lines)

    def set_autolearn_enabled(self, enabled: bool) -> Dict[str, Any]:
        self.autolearn_enabled = bool(enabled)
        return self.autolearn_status()

    def knowledge_bundle_status(self) -> Dict[str, Any]:
        kg_dir = str(getattr(getattr(self, "kg_provider", None), "base_dir", "") or "")
        rag = self.rag_status()
        st = self.autolearn_status()
        st.update(
            {
                "kg_dir": kg_dir,
                "rag_dir": str(rag.get("data_dir") or ""),
                "rag_index_path": str(rag.get("index_path") or ""),
                "rag_chunks": int(rag.get("total_chunks") or 0),
                "rag_enabled": bool(rag.get("enabled")),
                "rag_index_exists": bool(rag.get("index_exists")),
            }
        )
        return st

    def configure_autolearn(self, *, enabled: Optional[bool] = None, plan_path: Optional[str] = None) -> Dict[str, Any]:
        if enabled is not None:
            self.autolearn_enabled = bool(enabled)
        if plan_path is not None:
            p = str(plan_path).strip()
            if p:
                self.autolearn_plan_path = os.path.abspath(p)
            self._autolearn_plan_mtime = -1.0
            self._autolearn_plan_items = []
            self._load_autolearn_plan(force=True)
        return self.autolearn_status()

    def switch_knowledge_bundle(
        self,
        plan_path: str,
        *,
        enabled: Optional[bool] = None,
        rebuild_rag_if_missing: bool = True,
    ) -> Dict[str, Any]:
        target_plan = os.path.abspath(str(plan_path or "").strip() or ".")
        if not os.path.isfile(target_plan):
            return {"ok": False, "error": f"plan not found: {target_plan}"}
        bundle_dir = os.path.abspath(os.path.dirname(target_plan) or ".")
        self.configure_autolearn(enabled=enabled, plan_path=target_plan)

        kg_status: Dict[str, Any] = {"base_dir": bundle_dir}
        try:
            if hasattr(self.kg_provider, "set_base_dir"):
                kg_status = dict(self.kg_provider.set_base_dir(bundle_dir) or {})
            elif hasattr(self.kg_provider, "base_dir"):
                self.kg_provider.base_dir = bundle_dir
                kg_status = {"base_dir": bundle_dir}
        except Exception as exc:
            kg_status = {"base_dir": bundle_dir, "error": str(exc)}

        rag_status: Dict[str, Any] = self.rag_status()
        try:
            if hasattr(self, "private_rag") and self.private_rag is not None:
                if hasattr(self.private_rag, "switch_bundle"):
                    rag_status = dict(
                        self.private_rag.switch_bundle(
                            bundle_dir,
                            rebuild_if_missing=bool(rebuild_rag_if_missing),
                        )
                        or {}
                    )
                else:
                    self.private_rag.data_dir = bundle_dir
                    rag_status = self.rag_status()
        except Exception as exc:
            rag_status = {"ok": False, "error": str(exc), "data_dir": bundle_dir}

        seq = self._resolve_autolearn_sequence()
        current = str(getattr(self.env, "current_concept_id", "") or "").strip()
        concept_switched_to = ""
        if seq and current not in set(seq):
            concept_switched_to = str(seq[0] or "").strip()
            if concept_switched_to:
                try:
                    self.env.current_concept_id = concept_switched_to
                except Exception:
                    pass
                self.pending_spec = None
                try:
                    self.parietal.set_concept(concept_switched_to)
                except Exception:
                    pass

        out = self.knowledge_bundle_status()
        out.update(
            {
                "ok": bool(kg_status.get("error") is None) and bool(rag_status.get("ok", True)),
                "bundle_dir": bundle_dir,
                "kg_dir": str(kg_status.get("base_dir") or bundle_dir),
                "kg_schema": kg_status.get("schema"),
                "kg_concepts": kg_status.get("concepts"),
                "rag_dir": str(rag_status.get("data_dir") or out.get("rag_dir") or bundle_dir),
                "rag_index_path": str(rag_status.get("index_path") or out.get("rag_index_path") or ""),
                "rag_chunks": int(rag_status.get("total_chunks") or out.get("rag_chunks") or 0),
                "rag_reloaded": bool(rag_status.get("reloaded")),
                "rag_rebuilt": bool(rag_status.get("rebuilt")),
                "concept_switched_to": concept_switched_to,
            }
        )
        errors = []
        if kg_status.get("error"):
            errors.append(f"kg: {kg_status.get('error')}")
        if rag_status.get("ok") is False:
            errors.append(f"rag: {rag_status.get('error')}")
        if errors:
            out["error"] = "; ".join(errors)
        return out

    def autolearn_maybe_switch(self) -> Optional[Dict[str, Any]]:
        if not bool(self.autolearn_enabled):
            return None
        if self.pending_spec is not None:
            return None
        seq = self._resolve_autolearn_sequence()
        if not seq:
            return None

        current = str(getattr(self.env, "current_concept_id", "") or "")
        step = int(getattr(self.env, "step_in_episode", 0) or 0)
        mastery_map = dict(getattr(self.env, "mastery_snapshot", {}) or {})
        unc_map: Dict[str, float] = {}
        try:
            if getattr(self, "knowledge_tracer", None) is not None:
                kt_map = self.knowledge_tracer.mastery_map(step_in_episode=step)
                for cid, km in dict(kt_map or {}).items():
                    base = float(mastery_map.get(cid, km) or 0.0)
                    mastery_map[cid] = 0.60 * base + 0.40 * float(km)
                    try:
                        st = self.knowledge_tracer.concept_state(concept_id=str(cid), step_in_episode=step)
                        unc_map[str(cid)] = float(st.get("uncertainty", 0.50) or 0.50)
                    except Exception:
                        pass
        except Exception:
            pass
        sprint_state = dict(getattr(self, "_sprint_state", {}) or {})
        recall_streak_map = dict(sprint_state.get("recall_streak") or {})
        checkpoint_pass_map = dict(sprint_state.get("checkpoint_pass_streak") or {})
        mastery_gate = float(max(float(self.sprint_mastery_threshold), float(self.progress_mastery_gate)))
        uncertainty_gate = float(min(float(self.sprint_uncertainty_threshold), float(self.progress_uncertainty_gate)))
        recall_gate = int(max(int(self.sprint_recall_streak_required), int(self.progress_recall_gate)))
        pass_gate = int(max(1, int(self.progress_checkpoint_pass_streak)))

        def _sprint_ready(cid: str) -> bool:
            m = float(mastery_map.get(cid, 0.0) or 0.0)
            u = float(unc_map.get(cid, 0.50) or 0.50)
            rs = int(recall_streak_map.get(cid, 0) or 0)
            cps = int(checkpoint_pass_map.get(cid, 0) or 0)
            return (
                m >= float(mastery_gate)
                and u <= float(uncertainty_gate)
                and rs >= int(recall_gate)
                and cps >= int(pass_gate)
                and step >= int(self.autolearn_min_turns)
            )

        target = None
        reason = ""
        if current not in seq:
            target = seq[0]
            reason = "align_to_plan"
        else:
            if bool(self.sprint_enabled):
                if _sprint_ready(current):
                    idx = seq.index(current)
                    for nxt in seq[idx + 1 :]:
                        if not _sprint_ready(nxt):
                            target = nxt
                            reason = "sprint_mastery_progression"
                            break
                all_ready = all(_sprint_ready(cid) for cid in seq)
                if all_ready:
                    sprint_state["final_mixed_test_ready"] = True
                    self._sprint_state = sprint_state
                    return {
                        "switched": False,
                        "session_complete": True,
                        "reason": "sprint_all_concepts_mastered",
                        "concepts": list(seq),
                    }
            else:
                cur_mastery = float(mastery_map.get(current, 0.0) or 0.0)
                if cur_mastery >= float(self.autolearn_mastery_threshold) and step >= int(self.autolearn_min_turns):
                    idx = seq.index(current)
                    for nxt in seq[idx + 1 :]:
                        if float(mastery_map.get(nxt, 0.0) or 0.0) < float(self.autolearn_mastery_threshold):
                            target = nxt
                            reason = "mastery_progression"
                            break

        if not target or target == current:
            return None
        try:
            self.env.reset(concept_id=target)
        except Exception:
            self.env.current_concept_id = target
        self.pending_spec = None
        return {
            "switched": True,
            "from": current,
            "to": str(target),
            "reason": str(reason),
        }

    def _belief_payload(self) -> Dict[str, Any]:
        try:
            if hasattr(self.belief_state, "metrics"):
                m = dict(self.belief_state.metrics() or {})
                if m:
                    return m
        except Exception:
            pass
        nodes = list((getattr(self.belief_state, "nodes", {}) or {}).values())
        if not nodes:
            return {"node_count": 0}
        confs = [float(getattr(n, "confidence", 0.0) or 0.0) for n in nodes]
        contradictions = sum(int(getattr(n, "contradictions", 0) or 0) for n in nodes)
        top = sorted(nodes, key=lambda n: float(getattr(n, "confidence", 0.0) or 0.0), reverse=True)[:3]
        return {
            "node_count": len(nodes),
            "top_confidence": max(confs),
            "avg_confidence": (sum(confs) / max(1, len(confs))),
            "contradictions_total": contradictions,
            "has_contradiction": bool(contradictions > 0),
            "top_keys": [str(getattr(n, "key", "") or "") for n in top if getattr(n, "key", None)],
        }

    def _contradiction_signal(self, belief_payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        payload = dict(belief_payload or {})
        raw_total = int(payload.get("contradictions_total", 0) or 0)
        keys_in = list(payload.get("contradiction_keys") or payload.get("top_keys") or [])
        keys: List[str] = []
        for row in keys_in:
            txt = str(row or "").strip().lower()
            if not txt:
                continue
            norm = re.sub(r"\s+", " ", txt)
            keys.append(norm[:160])
        # Keep deterministic order while deduplicating.
        dedup_keys = list(dict.fromkeys(keys))
        now_ts = float(time.time())
        dedup_count = 0
        if dedup_keys:
            for key in dedup_keys:
                last = float(self._contradiction_key_last_seen.get(key, 0.0) or 0.0)
                if (now_ts - last) >= float(self.contradiction_dedupe_window_sec):
                    dedup_count += 1
                    self._contradiction_key_last_seen[key] = now_ts
            # Prune old keys to bound memory.
            cutoff = now_ts - max(2.0 * float(self.contradiction_dedupe_window_sec), 120.0)
            self._contradiction_key_last_seen = {
                str(k): float(v)
                for k, v in dict(self._contradiction_key_last_seen or {}).items()
                if float(v) >= cutoff
            }
        else:
            dedup_count = int(raw_total)
        dedup_total = int(max(0, dedup_count))
        has_contradiction = bool(dedup_total > 0 or (raw_total > 0 and not dedup_keys))
        severity = float(min(1.0, max(0.0, 0.35 * float(dedup_total))))
        return {
            "raw_total": int(max(0, raw_total)),
            "dedup_total": int(dedup_total),
            "unique_keys": int(len(dedup_keys)),
            "keys": list(dedup_keys),
            "has_contradiction": bool(has_contradiction),
            "severity": float(severity),
        }

    def _concept_progress_gate_status(self, concept_id: str, mastery: float, uncertainty: float) -> Dict[str, Any]:
        cid = str(concept_id or "")
        sprint_state = dict(getattr(self, "_sprint_state", {}) or {})
        recall_map = dict(sprint_state.get("recall_streak") or {})
        checkpoint_map = dict(sprint_state.get("checkpoint_pass_streak") or {})
        recall = int(recall_map.get(cid, 0) or 0)
        pass_streak = int(checkpoint_map.get(cid, 0) or 0)
        ready = bool(
            float(mastery) >= float(self.progress_mastery_gate)
            and float(uncertainty) <= float(self.progress_uncertainty_gate)
            and int(recall) >= int(self.progress_recall_gate)
            and int(pass_streak) >= int(self.progress_checkpoint_pass_streak)
        )
        return {
            "ready": bool(ready),
            "mastery": float(max(0.0, min(1.0, float(mastery)))),
            "uncertainty": float(max(0.0, min(1.0, float(uncertainty)))),
            "recall_streak": int(recall),
            "checkpoint_pass_streak": int(pass_streak),
            "mastery_gate": float(self.progress_mastery_gate),
            "uncertainty_gate": float(self.progress_uncertainty_gate),
            "recall_gate": int(self.progress_recall_gate),
            "checkpoint_pass_streak_gate": int(self.progress_checkpoint_pass_streak),
            "checkpoint_pass_threshold": float(self.progress_checkpoint_pass_threshold),
        }

    def _reasoning_payload(self) -> Dict[str, Any]:
        stats = self.reasoning_core.stats() if hasattr(self.reasoning_core, "stats") else {}
        rules = list(getattr(self.reasoning_core, "rules", []) or [])
        avg_rule_conf = 0.0
        if rules:
            avg_rule_conf = sum(float(getattr(r, "confidence", 0.0) or 0.0) for r in rules) / max(1, len(rules))
        return {
            "fact_count": int(stats.get("facts", 0) or 0),
            "rule_count": int(stats.get("rules", 0) or 0),
            "avg_rule_confidence": float(avg_rule_conf),
            "profile_id": str(stats.get("profile_id") or ""),
            "contradictions_total": int(stats.get("contradictions_total", 0) or 0),
            "contradictions_max_severity": float(stats.get("contradictions_max_severity", 0.0) or 0.0),
            "shadow_metrics": dict(stats.get("shadow_metrics") or {}),
        }

    def _autonomy_policy_actions(self, policy: str) -> List[str]:
        p = str(policy or "").strip().lower()
        if p == "reasoning":
            return ["SOCRATIC_QUESTION", "GIVE_HINT", "EXPLAIN_ANALOGY", "GIVE_EXAMPLE", "EXPLAIN_SIMPLE"]
        if p == "memory":
            return ["SPACED_RECALL", "REVIEW_PREREQ", "SUMMARIZE_KEYPOINTS", "ASK_STUDENT_TO_TEACH_BACK"]
        if p == "retrieval":
            return ["GIVE_EXAMPLE", "REVIEW_PREREQ", "SUMMARIZE_KEYPOINTS", "EXPLAIN_ANALOGY"]
        if p == "tooling":
            return ["ASK_CHECKPOINT_QUIZ", "SOCRATIC_QUESTION", "GIVE_HINT"]
        if p == "clarify":
            return ["SOCRATIC_QUESTION", "ASK_STUDENT_TO_TEACH_BACK"]
        return []

    def _autonomy_gate_tutor_candidates(
        self,
        cand_list: List[int],
        *,
        planner_action_id: int,
        policy: str,
        action: str,
        pending_assessment: bool,
        force_explain: bool,
    ) -> Dict[str, Any]:
        out = {
            "enabled": os.environ.get("ZEUS_AUTONOMY_GATE_TUTOR", "1") == "1",
            "changed": False,
            "forced_action_id": None,
            "forced_action_name": "",
            "allowed_count_before": len(cand_list),
            "allowed_count_after": len(cand_list),
            "policy": str(policy or ""),
            "action": str(action or ""),
        }
        if not out["enabled"] or not cand_list:
            return out
        allowed = list(dict.fromkeys([int(a) for a in cand_list if 0 <= int(a) < NUM_WORLD_ACTIONS]))
        preferred_names = set(self._autonomy_policy_actions(policy))

        if force_explain:
            preferred_names.update({"EXPLAIN_SIMPLE", "GIVE_HINT", "SOCRATIC_QUESTION"})
        if pending_assessment:
            preferred_names.update({"ASK_CHECKPOINT_QUIZ", "SOCRATIC_QUESTION"})

        if action == "ask_clarify" and "SOCRATIC_QUESTION" in WORLD_ACTIONS:
            forced = int(WORLD_ACTIONS.index("SOCRATIC_QUESTION"))
            out["forced_action_id"] = forced
            out["forced_action_name"] = WORLD_ACTIONS[forced]
            hard = os.environ.get("ZEUS_AUTONOMY_HARD_CLARIFY", "1") == "1"
            out["hard_forced"] = bool(hard)
            if hard:
                allowed = [forced]
                out["changed"] = True
            elif forced not in allowed:
                allowed.append(forced)
                out["changed"] = True

        if preferred_names:
            filtered = [aid for aid in allowed if WORLD_ACTIONS[aid] in preferred_names]
            # Keep gate soft: only filter when enough options remain.
            if len(filtered) >= 2:
                allowed = filtered
                out["changed"] = True

        if planner_action_id in cand_list and planner_action_id not in allowed and not bool(out.get("hard_forced")):
            allowed.append(int(planner_action_id))
            out["changed"] = True

        allowed = list(dict.fromkeys(allowed))
        out["allowed"] = allowed
        out["allowed_names"] = [WORLD_ACTIONS[a] for a in allowed if 0 <= a < len(WORLD_ACTIONS)]
        out["allowed_count_after"] = len(allowed)
        return out

    def _hybrid_chat_route_map(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        by_name = {n: i for i, n in enumerate(WORLD_ACTIONS)}
        out["respond"] = int(by_name.get("EXPLAIN_SIMPLE", 0))
        out["reasoning"] = int(by_name.get("EXPLAIN_ANALOGY", out["respond"]))
        out["retrieval"] = int(by_name.get("GIVE_EXAMPLE", out["respond"]))
        out["memory"] = int(by_name.get("SPACED_RECALL", out["respond"]))
        out["tooling"] = int(by_name.get("GIVE_HINT", out["respond"]))
        out["clarify"] = int(by_name.get("SOCRATIC_QUESTION", out["respond"]))
        return out

    def _chat_state_vector(self, user_text: str, *, rag_score: Optional[float] = None) -> List[float]:
        low = (user_text or "").lower()
        if rag_score is None:
            rag_rows = self.rag_query(user_text, k=3) if hasattr(self, "rag_query") else []
            rag_score = max([float(r.get("final_score") or 0.0) for r in rag_rows], default=0.0)
        else:
            rag_score = float(rag_score)
        belief_top = float((self._belief_payload() or {}).get("top_confidence", 0.0) or 0.0)
        reasoning_avg = float((self._reasoning_payload() or {}).get("avg_rule_confidence", 0.0) or 0.0)
        qlen = float(len(user_text or ""))
        has_q = 1.0 if "?" in (user_text or "") else 0.0
        is_short = 1.0 if qlen < 12 else 0.0
        asks_source = 1.0 if any(k in low for k in ["source", "paper", "book", "pdf"]) else 0.0
        asks_identity = 1.0 if any(k in low for k in ["who am i", "my name", "remember"]) else 0.0
        asks_reason = 1.0 if any(k in low for k in ["why", "how", "derive", "prove", "reason"]) else 0.0
        return [
            float(min(1.0, qlen / 320.0)),
            float(has_q),
            float(is_short),
            float(asks_source),
            float(asks_identity),
            float(asks_reason),
            float(belief_top),
            float(reasoning_avg),
            float(rag_score),
            float(min(1.0, len(getattr(self, "chat_history", []) or []) / max(1.0, float(self.chat_history_window)))),
            float(self._reward_ema),
            0.50,
            float((self.last_focus_report or {}).get("focus_score", 0.0) or 0.0),
            float(min(1.0, float(getattr(self.env, "step_in_episode", 0)) / 50.0)),
        ]

    def rag_ingest(self, path: str = "", *, reset: bool = False) -> Dict[str, Any]:
        if not hasattr(self, "private_rag") or self.private_rag is None:
            return {"ok": False, "error": "private_rag not initialized"}
        target = (path or self.private_rag.data_dir).strip()
        if os.path.isdir(target):
            return self.private_rag.ingest_dir(target, reset=reset)
        if os.path.isfile(target):
            return self.private_rag.ingest_paths([target], reset=reset)
        matches = glob.glob(target, recursive=True)
        if matches:
            return self.private_rag.ingest_paths(matches, reset=reset)
        return {"ok": False, "error": f"path not found: {target}"}

    def rag_reset(self) -> Dict[str, Any]:
        if not hasattr(self, "private_rag") or self.private_rag is None:
            return {"ok": False, "error": "private_rag not initialized"}
        status = self.private_rag.clear()
        status["ok"] = True
        return status

    def rag_query(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        if not hasattr(self, "private_rag") or self.private_rag is None:
            return []
        return self.private_rag.query(query, k=max(1, int(k or 4)))

    def rag_set_debug(self, enabled: bool) -> Dict[str, Any]:
        if not hasattr(self, "private_rag") or self.private_rag is None:
            return {"ok": False, "error": "private_rag not initialized"}
        self.private_rag.set_debug(bool(enabled))
        st = self.private_rag.status()
        st["ok"] = True
        return st

    def _private_rag_context(self, query: str, *, max_chars: int = 1400) -> str:
        if not hasattr(self, "private_rag") or self.private_rag is None:
            return ""
        return self.private_rag.render_context(query, max_chars=max_chars)

    @staticmethod
    def _rag_score_from_rows(rows: List[Dict[str, Any]]) -> float:
        return max([float(r.get("final_score") or 0.0) for r in (rows or [])], default=0.0)

    @staticmethod
    def _rag_equation_score_from_rows(rows: List[Dict[str, Any]]) -> float:
        return max([float(r.get("equation_score") or 0.0) for r in (rows or [])], default=0.0)

    def _bloom_state(self, concept_id: str) -> BloomState:
        if concept_id not in self.bloom_states:
            self.bloom_states[concept_id] = BloomState(concept_id=concept_id)
        return self.bloom_states[concept_id]

    @staticmethod
    def _coerce_bloom_level(value: Any) -> Optional[BloomLevel]:
        if isinstance(value, BloomLevel):
            return value
        if value is None:
            return None
        s = str(value).strip().lower()
        for lv in list(BloomLevel):
            if s == lv.value:
                return lv
        return None

    def _bloom_actions_for_level(self, level: Any) -> List[str]:
        lv = self._coerce_bloom_level(level) or BloomLevel.UNDERSTAND
        key = str(lv.value)
        return [str(x).strip().upper() for x in list(self.BLOOM_ACTION_MAP.get(key) or []) if str(x).strip()]

    def _enforce_bloom_action_candidates(
        self,
        cand_list: List[int],
        *,
        bloom_target: Any,
    ) -> Dict[str, Any]:
        mapped_names = self._bloom_actions_for_level(bloom_target)
        mapped_ids = [int(WORLD_ACTIONS.index(n)) for n in mapped_names if n in WORLD_ACTIONS]
        before = [int(a) for a in list(cand_list or []) if 0 <= int(a) < NUM_WORLD_ACTIONS]
        before = list(dict.fromkeys(before))
        strict = [int(a) for a in before if int(a) in set(mapped_ids)]
        strict = list(dict.fromkeys(strict))
        if not strict:
            strict = list(dict.fromkeys(mapped_ids))
        return {
            "enabled": True,
            "bloom": str(getattr(self._coerce_bloom_level(bloom_target), "value", "understand")),
            "mapped_names": list(mapped_names),
            "mapped_ids": list(mapped_ids),
            "before": list(before),
            "after": list(strict),
            "changed": bool(list(before) != list(strict)),
        }

    def _apply_final_bloom_focus_gate(
        self,
        level: BloomLevel,
        focus_score: Optional[float],
    ) -> Tuple[BloomLevel, Dict[str, Any]]:
        original = self._coerce_bloom_level(level) or BloomLevel.UNDERSTAND
        if not bool(getattr(self, "bloom_guardrails_enabled", False)):
            return original, {
                "enabled": False,
                "applied": False,
                "reason": "disabled_for_testing",
                "original_level": str(original.value),
                "selected_level": str(original.value),
            }
        try:
            fs = float(focus_score)
        except Exception:
            return original, {
                "enabled": True,
                "applied": False,
                "reason": "invalid_focus",
                "original_level": str(original.value),
                "selected_level": str(original.value),
            }

        ceiling: Optional[BloomLevel] = None
        if fs < 0.35:
            ceiling = BloomLevel.UNDERSTAND
        elif fs < 0.70:
            ceiling = BloomLevel.APPLY

        if ceiling is None:
            return original, {
                "enabled": True,
                "applied": False,
                "reason": "focus_high",
                "focus_score": float(fs),
                "original_level": str(original.value),
                "selected_level": str(original.value),
            }

        order = list(BloomLevel)
        gated = ceiling if order.index(original) > order.index(ceiling) else original
        return gated, {
            "enabled": True,
            "applied": bool(gated != original),
            "reason": "focus_ceiling" if gated != original else "within_focus_ceiling",
            "focus_score": float(fs),
            "ceiling": str(ceiling.value),
            "original_level": str(original.value),
            "selected_level": str(gated.value),
        }

    def _select_paper_bloom_mixture(
        self,
        *,
        concept_id: str,
        bloom_state: Any,
        mastery: float,
        stuck: int,
        ctx_vec: torch.Tensor,
        concept_state: Dict[str, Any],
        base_bandit_level: BloomLevel,
    ) -> Tuple[BloomLevel, Dict[str, Any]]:
        if self.gp_policy is None or not hasattr(self.bloom_policy, "score_table"):
            return base_bandit_level, {
                "enabled": bool(getattr(self, "bloom_paper_mode", False)),
                "applied": False,
                "reason": "missing_gp_or_bandit_scores",
                "selected_bloom": str(base_bandit_level.value),
            }

        prev_level = self._coerce_bloom_level(getattr(bloom_state, "current", None)) or BloomLevel.REMEMBER
        try:
            bandit_scores = self.bloom_policy.score_table(
                mastery=float(mastery),
                stuck=int(stuck),
                prev_level=prev_level,
                concept_id=str(concept_id),
                student_profile=self.profile,
                concept_state=dict(concept_state or {}),
            )
        except Exception as exc:
            return base_bandit_level, {
                "enabled": True,
                "applied": False,
                "reason": "bandit_score_error",
                "error": str(exc)[:160],
                "selected_bloom": str(base_bandit_level.value),
            }

        try:
            points = max(0, int(self.gp_policy.bloom_points()))
        except Exception:
            points = 0
        max_w = max(0.0, min(1.0, float(os.environ.get("THRONGLET_BLOOM_PAPER_GP_MAX_WEIGHT", "0.60"))))
        scale = max(1.0, float(os.environ.get("THRONGLET_BLOOM_PAPER_GP_WEIGHT_SCALE", "20")))
        w_gp = max_w * (1.0 - math.exp(-float(points) / scale))
        if points <= 0:
            w_gp = 0.0

        rows: List[Tuple[BloomLevel, float, float, float, float, float]] = []
        gp_ucb_scale = float(self.gp_ucb_beta)
        if hasattr(self.gp_policy, "resolve_ucb_scale"):
            try:
                gp_ucb_scale = float(
                    self.gp_policy.resolve_ucb_scale(
                        requested_scale=float(self.gp_ucb_beta),
                        domain_size=len(list(BloomLevel)),
                        t=max(1, int(points) + 1),
                    )
                )
            except Exception:
                gp_ucb_scale = float(self.gp_ucb_beta)
        for lv in list(BloomLevel):
            brow = dict(bandit_scores.get(lv) or {})
            b_score = float(brow.get("score", 0.0) or 0.0)
            support = float(brow.get("support", 0.0) or 0.0)
            try:
                mu, sd = self.gp_policy.predict_bloom(ctx_vec, lv)
                gp_score = float(mu) + float(gp_ucb_scale) * float(sd)
            except Exception:
                gp_score = 0.0
            final_score = (1.0 - float(w_gp)) * float(b_score) + float(w_gp) * float(gp_score)
            rows.append((lv, float(final_score), float(b_score), float(gp_score), float(support), float(w_gp)))

        rows.sort(key=lambda r: (r[1], r[4], r[0].value), reverse=True)
        selected = rows[0][0] if rows else base_bandit_level
        return selected, {
            "enabled": True,
            "applied": bool(selected != base_bandit_level),
            "reason": "paper_gp_bandit_mixture",
            "selected_bloom": str(selected.value),
            "base_bandit_bloom": str(base_bandit_level.value),
            "prev_bloom": str(prev_level.value),
            "w_gp": float(w_gp),
            "gp_points": int(points),
            "ucb_scale": float(gp_ucb_scale),
            "scores": {
                str(lv.value): {
                    "final": float(final_score),
                    "bandit": float(b_score),
                    "gp_ucb": float(gp_score),
                    "support": float(support),
                }
                for lv, final_score, b_score, gp_score, support, _w in rows
            },
        }

    @staticmethod
    def _bloom_idx(level: BloomLevel) -> int:
        order = list(BloomLevel)
        try:
            return int(order.index(level))
        except Exception:
            return 0

    def _bloom_plan_key(self, concept_id: str) -> str:
        profile_id = self._resolve_profile_id() or getattr(self.profile, "student_id", "default")
        return f"{profile_id}::{str(concept_id or '')}"

    def _get_or_create_bloom_sequence_plan(
        self,
        *,
        concept_id: str,
        bloom_state: Any,
        mastery: float,
        uncertainty: float,
        focus: float,
        concept_state: Dict[str, Any],
        force_explain: bool = False,
    ) -> BloomSequencePlan:
        key = self._bloom_plan_key(concept_id)
        plan = self._active_bloom_plans.get(key)
        if plan is not None and not plan.completed:
            try:
                if not self.bloom_sequence_executor.should_replan(
                    plan,
                    concept_id=str(concept_id),
                    mastery=float(mastery),
                    uncertainty=float(uncertainty),
                    force_explain=bool(force_explain),
                ):
                    return plan
                plan.replans += 1
            except Exception:
                pass

        plan = self.bloom_sequence_planner.compute_plan(
            student_id=self._resolve_profile_id() or getattr(self.profile, "student_id", "default"),
            concept_id=str(concept_id),
            bloom_policy=self.bloom_policy,
            bloom_state=bloom_state,
            student_profile=self.profile,
            mastery=float(mastery),
            uncertainty=float(uncertainty),
            focus=float(focus),
            concept_state=dict(concept_state or {}),
        )
        self._active_bloom_plans[key] = plan
        return plan

    def _apply_bloom_sequence_target(
        self,
        *,
        proposed_bloom: BloomLevel,
        concept_id: str,
        bloom_state: Any,
        mastery: float,
        uncertainty: float,
        focus: float,
        concept_state: Dict[str, Any],
        force_explain: bool,
        diag_applied: bool,
        stage: str = "primary",
    ) -> Tuple[BloomLevel, Dict[str, Any]]:
        if not bool(getattr(self, "bloom_sequence_enabled", False)):
            return proposed_bloom, {"enabled": False, "stage": str(stage)}
        if bool(force_explain):
            return proposed_bloom, {"enabled": True, "applied": False, "stage": str(stage), "reason": "force_explain_bypass"}
        if bool(diag_applied):
            return proposed_bloom, {"enabled": True, "applied": False, "stage": str(stage), "reason": "diagnostic_override_bypass"}
        if self.fixed_bloom_target is not None:
            return proposed_bloom, {"enabled": True, "applied": False, "stage": str(stage), "reason": "fixed_bloom_bypass"}

        try:
            plan = self._get_or_create_bloom_sequence_plan(
                concept_id=str(concept_id),
                bloom_state=bloom_state,
                mastery=float(mastery),
                uncertainty=float(uncertainty),
                focus=float(focus),
                concept_state=dict(concept_state or {}),
                force_explain=bool(force_explain),
            )
            planned = plan.current_level()
        except Exception as exc:
            return proposed_bloom, {
                "enabled": True,
                "applied": False,
                "stage": str(stage),
                "reason": "error",
                "error": str(exc)[:160],
            }

        if planned is None:
            return proposed_bloom, {
                "enabled": True,
                "applied": False,
                "stage": str(stage),
                "reason": "empty_or_completed_plan",
                "plan": plan.to_dict(),
            }
        return planned, {
            "enabled": True,
            "applied": True,
            "stage": str(stage),
            "reason": "sequence_plan_current_level",
            "strict": bool(getattr(self, "bloom_sequence_strict", False)),
            "base_proposed_bloom": str(proposed_bloom.value),
            "selected_bloom": str(planned.value),
            "plan": plan.to_dict(),
        }

    def _observe_bloom_sequence_plan(
        self,
        *,
        concept_id: str,
        rubric_score: Optional[float],
        mastery_before: float,
        mastery_after: float,
        uncertainty: float,
        missing_prereq: Optional[str],
        is_assessment: bool,
        force_explain: bool = False,
    ) -> Dict[str, Any]:
        if not bool(getattr(self, "bloom_sequence_enabled", False)):
            return {"enabled": False}
        key = self._bloom_plan_key(concept_id)
        plan = self._active_bloom_plans.get(key)
        if plan is None:
            return {"enabled": True, "updated": False, "reason": "no_active_plan"}

        before = plan.to_dict()
        try:
            updated = self.bloom_sequence_executor.observe_turn(
                plan,
                rubric_score=rubric_score,
                mastery_delta=float(mastery_after) - float(mastery_before),
                uncertainty=float(uncertainty),
                missing_prereq=missing_prereq,
                is_assessment=bool(is_assessment),
            )
            should_replan = self.bloom_sequence_executor.should_replan(
                updated,
                concept_id=str(concept_id),
                mastery=float(mastery_after),
                uncertainty=float(uncertainty),
                force_explain=bool(force_explain),
                missing_prereq=missing_prereq,
            )
            if should_replan:
                updated.replans += 1
            self._active_bloom_plans[key] = updated
            return {
                "enabled": True,
                "updated": True,
                "should_replan": bool(should_replan),
                "before": before,
                "after": updated.to_dict(),
            }
        except Exception as exc:
            return {"enabled": True, "updated": False, "reason": "error", "error": str(exc)[:160]}

    def _rolling_bloom_mix(
        self,
        *,
        include_level: Optional[BloomLevel] = None,
        window: Optional[int] = None,
    ) -> Dict[str, Any]:
        w = int(window or self.bloom_quota_window)
        w = max(1, int(w))
        rows = list(getattr(self, "_bloom_history", []) or [])[-w:]
        levels: List[BloomLevel] = []
        for raw in rows:
            lv = self._coerce_bloom_level(raw)
            if lv is not None:
                levels.append(lv)
        if include_level is not None:
            levels.append(include_level)
        total = int(len(levels))
        counts: Dict[str, int] = {}
        for lv in levels:
            key = str(lv.value)
            counts[key] = int(counts.get(key, 0) or 0) + 1
        understand_n = int(counts.get(BloomLevel.UNDERSTAND.value, 0) or 0)
        advanced_levels = {
            BloomLevel.APPLY.value,
            BloomLevel.ANALYZE.value,
            BloomLevel.EVALUATE.value,
            BloomLevel.CREATE.value,
        }
        advanced_n = int(sum(int(counts.get(k, 0) or 0) for k in advanced_levels))
        understand_share = float(understand_n / float(total)) if total > 0 else 0.0
        advanced_share = float(advanced_n / float(total)) if total > 0 else 0.0
        return {
            "window": int(w),
            "total": int(total),
            "counts": counts,
            "understand_share": float(understand_share),
            "advanced_share": float(advanced_share),
            "advanced_levels": sorted(list(advanced_levels)),
        }

    def _apply_bloom_quota_control(
        self,
        *,
        proposed_level: BloomLevel,
        mastery: float,
        progress_gate: Optional[Dict[str, Any]] = None,
        force_explain: bool = False,
        diag_applied: bool = False,
    ) -> Tuple[BloomLevel, Dict[str, Any]]:
        pg = dict(progress_gate or {})
        ready = bool(pg.get("ready"))
        before = self._rolling_bloom_mix(include_level=proposed_level, window=self.bloom_quota_window)
        selected = proposed_level
        applied = False
        reasons: List[str] = []

        if not bool(getattr(self, "bloom_guardrails_enabled", False)):
            return selected, {
                "applied": False,
                "changed": False,
                "bypassed": True,
                "reason": "disabled_for_testing",
                "window": int(self.bloom_quota_window),
                "understand_cap": float(self.bloom_understand_cap),
                "advanced_min_ready": float(self.bloom_advanced_min_ready),
                "progress_ready": bool(ready),
                "before": dict(before),
                "after": dict(before),
                "selected_level": str(selected.value),
                "proposed_level": str(proposed_level.value),
            }

        if bool(force_explain) or bool(diag_applied):
            return selected, {
                "applied": False,
                "bypassed": True,
                "reason": "force_or_diag",
                "window": int(self.bloom_quota_window),
                "understand_cap": float(self.bloom_understand_cap),
                "advanced_min_ready": float(self.bloom_advanced_min_ready),
                "progress_ready": bool(ready),
                "before": dict(before),
                "after": dict(before),
            }

        # Gate 1: Cap "understand" over rolling window.
        if (
            selected == BloomLevel.UNDERSTAND
            and float(before.get("understand_share", 0.0) or 0.0) > float(self.bloom_understand_cap)
        ):
            applied = True
            if bool(ready):
                selected = BloomLevel.APPLY if float(mastery) < 0.82 else BloomLevel.ANALYZE
            else:
                selected = BloomLevel.REMEMBER if float(mastery) < 0.45 else BloomLevel.APPLY
            reasons.append("understand_cap")

        # Gate 2: Require advanced share when readiness gate is satisfied.
        after_first = self._rolling_bloom_mix(include_level=selected, window=self.bloom_quota_window)
        if (
            bool(ready)
            and selected in {BloomLevel.REMEMBER, BloomLevel.UNDERSTAND}
            and float(after_first.get("advanced_share", 0.0) or 0.0) < float(self.bloom_advanced_min_ready)
        ):
            applied = True
            selected = BloomLevel.APPLY if float(mastery) < 0.82 else BloomLevel.ANALYZE
            reasons.append("advanced_min_ready")

        after = self._rolling_bloom_mix(include_level=selected, window=self.bloom_quota_window)
        return selected, {
            "applied": bool(applied),
            "bypassed": False,
            "reason": ",".join(reasons) if reasons else "none",
            "reasons": list(reasons),
            "window": int(self.bloom_quota_window),
            "understand_cap": float(self.bloom_understand_cap),
            "advanced_min_ready": float(self.bloom_advanced_min_ready),
            "progress_ready": bool(ready),
            "before": dict(before),
            "after": dict(after),
            "selected_level": str(selected.value),
            "proposed_level": str(proposed_level.value),
        }

    def _stabilize_bloom_target(
        self,
        *,
        concept_id: str,
        bloom_state: BloomState,
        proposed_level: BloomLevel,
        mastery: float,
        recent_scores: List[float],
        ctx_vec: Optional[torch.Tensor],
        policy_decision: Optional[Dict[str, Any]] = None,
    ) -> Tuple[BloomLevel, Dict[str, Any]]:
        """
        Add hysteresis to Bloom switching so we keep a level long enough to teach
        effectively, while still allowing evidence-based moves.
        """
        if (not bool(getattr(self, "bloom_guardrails_enabled", False))) or (not bool(self.bloom_stability_enabled)):
            return proposed_level, {"enabled": False, "applied": False, "reason": "disabled"}

        key = str(concept_id or "__global__")
        row = dict(self._bloom_stability_state.get(key) or {})
        live_level = self._coerce_bloom_level(row.get("level")) or self._coerce_bloom_level(getattr(bloom_state, "current", None)) or BloomLevel.REMEMBER
        dwell = int(row.get("dwell", 0) or 0)
        stuck = int(getattr(bloom_state, "stuck", 0) or 0)
        avg_recent = 0.0
        vals = [float(x) for x in (recent_scores or []) if isinstance(x, (int, float))]
        if vals:
            avg_recent = float(sum(vals) / max(1, len(vals)))
        final = proposed_level
        held = False
        reason = "switch_allowed"
        margin_value: Optional[float] = None
        conf_value: Optional[float] = None

        if proposed_level == live_level:
            final = live_level
            reason = "stay_same"
        else:
            if dwell < int(self.bloom_min_dwell_turns) and stuck < 2:
                final = live_level
                held = True
                reason = "min_dwell"
            else:
                jump = abs(self._bloom_idx(proposed_level) - self._bloom_idx(live_level))
                upward_jump = self._bloom_idx(proposed_level) > self._bloom_idx(live_level)
                # Allow common one-step semantic lift (remember -> apply) while
                # still blocking larger low-evidence jumps.
                if jump >= 3 and upward_jump and avg_recent < float(self.bloom_jump_guard_score) and stuck < 2:
                    final = live_level
                    held = True
                    reason = "jump_guard"
                else:
                    try:
                        if self.gp_policy is not None and self.gp_enabled and ctx_vec is not None:
                            mu_new, _sd_new = self.gp_policy.predict_bloom(ctx_vec, proposed_level)
                            mu_old, _sd_old = self.gp_policy.predict_bloom(ctx_vec, live_level)
                            margin_value = float(mu_new) - float(mu_old)
                            if margin_value < float(self.bloom_switch_margin) and stuck < 2:
                                final = live_level
                                held = True
                                reason = "gp_margin"
                    except Exception:
                        pass
                    if final == proposed_level and isinstance(policy_decision, dict):
                        try:
                            margin_value = float(policy_decision.get("margin")) if policy_decision.get("margin") is not None else margin_value
                        except Exception:
                            pass
                        try:
                            conf_value = float(policy_decision.get("confidence")) if policy_decision.get("confidence") is not None else conf_value
                        except Exception:
                            pass
                        if conf_value is not None and conf_value < float(self.bloom_switch_confidence) and stuck < 2:
                            if margin_value is None or margin_value < float(self.bloom_switch_margin):
                                final = live_level
                                held = True
                                reason = "policy_confidence"

        if final == live_level:
            dwell = int(dwell) + 1
        else:
            dwell = 1
            live_level = final
        self._bloom_stability_state[key] = {
            "level": str(live_level.value),
            "dwell": int(dwell),
            "updated_ts": float(time.time()),
            "mastery": float(max(0.0, min(1.0, mastery))),
        }
        info = {
            "enabled": True,
            "applied": bool(held),
            "held": bool(held),
            "reason": str(reason),
            "prev_level": str(row.get("level") or getattr(bloom_state, "current", BloomLevel.REMEMBER).value),
            "proposed_level": str(proposed_level.value),
            "selected_level": str(final.value),
            "dwell": int(dwell),
            "min_dwell": int(self.bloom_min_dwell_turns),
            "switch_margin": float(self.bloom_switch_margin),
            "switch_confidence": float(self.bloom_switch_confidence),
            "margin": margin_value,
            "confidence": conf_value,
            "stuck": int(stuck),
            "avg_recent": float(avg_recent),
        }
        return final, info

    def _resolve_profile_id(self, profile_id: Optional[str] = None) -> Optional[str]:
        pid = profile_id or getattr(self, "profile_id", None) or getattr(self.profile, "student_id", None)
        if isinstance(pid, str):
            pid = pid.strip()
            if not pid:
                return None
        return pid

    def run_dmn_offline_jobs(self) -> Dict[str, Any]:
        if self.eval_mode:
            return {"ran": [], "ts": time.time(), "skipped": "eval_mode"}
        summary = {"ran": [], "ts": time.time()}
        store = getattr(self, "profile_store", None)
        profile_id = self._resolve_profile_id()
        if store is not None and hasattr(store, "append_trace") and profile_id:
            try:
                store.append_trace(profile_id, {"type": "dmn_job_start"})
                summary["ran"].append("trace_start")
            except Exception:
                pass
        try:
            dmn_summary = self.dmn.run_jobs(self)
            if isinstance(dmn_summary, dict):
                summary.update({k: v for k, v in dmn_summary.items() if k not in {"ran"}})
                summary["ran"].extend(dmn_summary.get("ran", []))
        except Exception:
            pass
        if store is not None and hasattr(store, "append_trace") and profile_id:
            try:
                store.append_trace(profile_id, {"type": "dmn_job_stop"})
                summary["ran"].append("trace_stop")
            except Exception:
                pass
        return summary

    def load_gp_state(self, profile_id: str) -> Dict[str, Any]:
        result = {"loaded": False}
        store = getattr(self, "profile_store", None)
        if not self.gp_enabled or self.gp_policy is None or store is None:
            return result
        profile_id = self._resolve_profile_id(profile_id)
        if not profile_id:
            return result
        try:
            paths = store.get_gp_state_paths(profile_id)
            loaded = self.gp_policy.load_state(paths)
            result = {"loaded": True, "detail": loaded}
        except Exception:
            return {"loaded": False}
        return result

    # ------------------------------------------------------------------
    # Session persistence — save / restore per-profile runtime state
    # ------------------------------------------------------------------

    def save_session_state(self) -> Dict[str, Any]:
        """Snapshot the live tutoring state and persist it to the profile JSON.

        Safe to call after every tutor_step() — the write is a small JSON
        merge into the existing profile file. Returns a brief status dict.
        """
        store = getattr(self, "profile_store", None)
        if store is None or not hasattr(store, "save_session"):
            return {"saved": False, "reason": "no_store"}
        if bool(getattr(self, "eval_mode", False)):
            return {"saved": False, "reason": "eval_mode"}
        pid = self._resolve_profile_id()
        if not pid:
            return {"saved": False, "reason": "no_profile_id"}

        mastery_map: Dict[str, float] = {}
        try:
            mastery_map = {
                str(k): float(v)
                for k, v in dict(getattr(self.env, "mastery", {}) or {}).items()
            }
        except Exception:
            pass

        current_concept_id = ""
        try:
            current_concept_id = str(getattr(self.env, "current_concept_id", "") or "")
        except Exception:
            pass

        learning_order_mode = ""
        learning_order_sequence: List[str] = []
        try:
            learning_order_mode = str(getattr(self.env, "learning_order_mode", "") or "").strip().lower()
            learning_order_sequence = [
                str(x).strip()
                for x in list(getattr(self.env, "learning_order_sequence", []) or [])
                if str(x).strip()
            ]
        except Exception:
            learning_order_mode = ""
            learning_order_sequence = []

        step_in_episode = 0
        try:
            step_in_episode = int(getattr(self.env, "step_in_episode", 0) or 0)
        except Exception:
            pass

        bloom_states_raw: Dict[str, Any] = {}
        try:
            for cid, bs in dict(getattr(self, "bloom_states", {}) or {}).items():
                bloom_states_raw[str(cid)] = {
                    "concept_id": str(getattr(bs, "concept_id", cid)),
                    "current": str(getattr(getattr(bs, "current", None), "value", "remember")),
                    "history": [str(getattr(lv, "value", lv)) for lv in list(getattr(bs, "history", []) or [])],
                    "scores": [float(s) for s in list(getattr(bs, "scores", []) or [])],
                    "stuck": int(getattr(bs, "stuck", 0) or 0),
                }
        except Exception:
            bloom_states_raw = {}

        bloom_plans_raw: Dict[str, Any] = {}
        try:
            for plan_key, plan in dict(getattr(self, "_active_bloom_plans", {}) or {}).items():
                if plan is not None and hasattr(plan, "to_dict"):
                    bloom_plans_raw[str(plan_key)] = plan.to_dict()
        except Exception:
            bloom_plans_raw = {}

        bloom_history: list = []
        try:
            bloom_history = [str(x) for x in list(getattr(self, "_bloom_history", []) or [])]
        except Exception:
            bloom_history = []

        bloom_stability_state: Dict[str, Any] = {}
        try:
            bloom_stability_state = {
                str(k): dict(v)
                for k, v in dict(getattr(self, "_bloom_stability_state", {}) or {}).items()
            }
        except Exception:
            bloom_stability_state = {}

        session_data = {
            "mastery": mastery_map,
            "current_concept_id": current_concept_id,
            "learning_order_mode": learning_order_mode,
            "learning_order_sequence": learning_order_sequence,
            "step_in_episode": step_in_episode,
            "bloom_states": bloom_states_raw,
            "bloom_plans": bloom_plans_raw,
            "bloom_history": bloom_history,
            "bloom_stability_state": bloom_stability_state,
            "chat_teaching_style": str(self._normalize_chat_teaching_style(getattr(self, "chat_teaching_style", "auto"))),
        }

        try:
            store.save_session(pid, session_data)
            return {"saved": True, "profile_id": pid, "concepts_saved": len(mastery_map)}
        except Exception as exc:
            return {"saved": False, "reason": "write_error", "error": str(exc)[:120]}

    def load_session_state(self) -> Dict[str, Any]:
        """Restore the persisted session state for the current profile.

        Called once after the controller is constructed (in build_runtime).
        Hydrates env.mastery, bloom_states, active bloom plans, bloom history,
        and bloom stability state so the session continues where it left off.
        """
        store = getattr(self, "profile_store", None)
        if store is None or not hasattr(store, "load_session"):
            return {"loaded": False, "reason": "no_store"}
        pid = self._resolve_profile_id()
        if not pid:
            return {"loaded": False, "reason": "no_profile_id"}

        try:
            session = store.load_session(pid)
        except Exception as exc:
            return {"loaded": False, "reason": "read_error", "error": str(exc)[:120]}

        if not session:
            return {"loaded": False, "reason": "no_session_data"}

        restored: Dict[str, Any] = {}

        # mastery per concept
        mastery_map = session.get("mastery")
        if isinstance(mastery_map, dict):
            try:
                for cid, val in mastery_map.items():
                    self.env.mastery[str(cid)] = max(0.0, min(1.0, float(val)))
                restored["mastery_concepts"] = len(mastery_map)
            except Exception:
                pass

        order_mode_saved = session.get("learning_order_mode")
        if order_mode_saved is not None and hasattr(self.env, "set_learning_order"):
            try:
                seq_raw = session.get("learning_order_sequence")
                seq_saved = [
                    str(x).strip()
                    for x in list(seq_raw or [])
                    if str(x).strip()
                ] if isinstance(seq_raw, list) else []
                applied = self.env.set_learning_order(
                    mode=str(order_mode_saved),
                    sequence=seq_saved,
                    jump_to_start=False,
                )
                restored["learning_order_mode"] = str(applied)
                restored["learning_order_sequence"] = len(seq_saved)
            except Exception:
                pass

        # current concept (only if it exists in the current curriculum)
        cid_saved = str(session.get("current_concept_id") or "").strip()
        if cid_saved:
            try:
                known = {c.concept_id for c in self.env.curriculum.concepts}
                if cid_saved in known:
                    self.env.current_concept_id = cid_saved
                    restored["current_concept_id"] = cid_saved
            except Exception:
                pass

        # step in episode
        step_saved = session.get("step_in_episode")
        if step_saved is not None:
            try:
                self.env.step_in_episode = max(0, int(step_saved))
                restored["step_in_episode"] = self.env.step_in_episode
            except Exception:
                pass

        # bloom states
        bloom_states_raw = session.get("bloom_states")
        if isinstance(bloom_states_raw, dict):
            try:
                from contracts_6_1 import BloomLevel as _BL, BloomState as _BS
                for cid, raw in bloom_states_raw.items():
                    if not isinstance(raw, dict):
                        continue
                    level_val = str(raw.get("current") or "remember").lower()
                    try:
                        level = _BL(level_val)
                    except Exception:
                        level = _BL.REMEMBER
                    bs = _BS(
                        concept_id=str(raw.get("concept_id") or cid),
                        current=level,
                        history=[],
                        scores=[float(s) for s in list(raw.get("scores") or [])],
                        stuck=int(raw.get("stuck") or 0),
                    )
                    for lv_str in list(raw.get("history") or []):
                        try:
                            bs.history.append(_BL(str(lv_str).lower()))
                        except Exception:
                            pass
                    self.bloom_states[str(cid)] = bs
                restored["bloom_states"] = len(bloom_states_raw)
            except Exception:
                pass

        # active bloom sequence plans
        bloom_plans_raw = session.get("bloom_plans")
        if isinstance(bloom_plans_raw, dict):
            try:
                for plan_key, plan_dict in bloom_plans_raw.items():
                    if not isinstance(plan_dict, dict):
                        continue
                    plan = BloomSequencePlan.from_dict(plan_dict)
                    if plan is not None:
                        self._active_bloom_plans[str(plan_key)] = plan
                restored["bloom_plans"] = len(self._active_bloom_plans)
            except Exception:
                pass

        # bloom history
        bloom_history = session.get("bloom_history")
        if isinstance(bloom_history, list):
            try:
                self._bloom_history = [str(x) for x in bloom_history]
                restored["bloom_history_len"] = len(self._bloom_history)
            except Exception:
                pass

        # bloom stability state
        bloom_stability = session.get("bloom_stability_state")
        if isinstance(bloom_stability, dict):
            try:
                self._bloom_stability_state = {str(k): dict(v) for k, v in bloom_stability.items()}
                restored["bloom_stability_concepts"] = len(self._bloom_stability_state)
            except Exception:
                pass

        style_saved = session.get("chat_teaching_style")
        if style_saved is not None:
            try:
                self.chat_teaching_style = self._normalize_chat_teaching_style(style_saved)
                restored["chat_teaching_style"] = str(self.chat_teaching_style)
            except Exception:
                pass

        return {"loaded": True, "profile_id": pid, "restored": restored}

    def start_concept_diagnostic(self, concept_id: str) -> str:
        """
        Arms a one-shot diagnostic assessment for the given concept and returns
        the tutor message to show immediately (does not consume a student turn).
        """
        kg_ctx = self.kg_provider.get_context(
            concept_id=concept_id,
            bloom_target=BloomLevel.REMEMBER,
            student_profile=self.profile,
            last_student_text="",
            k_evidence=3,
            k_prereqs=2,
            k_neighbors=3,
        )
        kg_ctx = self.thalamus.gate_kg(kg_ctx, "")
        concept_label = (getattr(kg_ctx, "concept_title", "") or "").strip()
        if not concept_label:
            try:
                c = self.env.curriculum.get_concept(concept_id)
                concept_label = (getattr(c, "title", "") or "").strip() if c is not None else ""
            except Exception:
                concept_label = ""
        concept_label = concept_label or concept_id
        prompt = (
            f"(Diagnostic) In 2-3 sentences: (1) define {concept_label}, "
            f"(2) give one simple example/use-case."
        )
        spec = AssessmentSpec(
            concept_id=concept_id,
            bloom=BloomLevel.APPLY,
            prompt_to_student=prompt,
            rubric_notes="DIAGNOSTIC",
            question_id=f"{concept_id}:diagnostic",
            answer_type="application",
            required_points=[
                f"Defines {concept_label} correctly.",
                "Gives one simple example or use-case.",
            ],
            optional_points=[
                "Mentions real and imaginary parts or x + iy when relevant.",
                "Mentions magnitude, phase, points in a plane, waves, or oscillations when relevant.",
            ],
            passing_threshold=0.4,
        )
        self.pending_spec = spec
        self._diagnostic_for_concept = concept_id
        self._diagnostic_active = True
        self._diag_override_bloom = None
        self._diag_no_explore_steps = 0
        self._last_diag_score = None
        self._last_diag_initial_bloom = None

        log_row = {
            "type": "diagnostic_prompt",
            "t": time.time(),
            "concept_id": concept_id,
            "prompt": spec.prompt_to_student,
        }
        try:
            log_path = getattr(self, "log_path", None) or "lab_log.jsonl"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
        except Exception:
            pass

        return "Diagnostic probe (answer briefly):\n" + spec.prompt_to_student


    def _grade_if_pending(self, student_text: str, kg_ctx) -> Optional[RubricResult]:
        if self.pending_spec is None:
            return None
        print("[DEBUG] grading pending assessment")
        print("[DEBUG] pending_spec =", self.pending_spec)
        print("[DEBUG] student_text =", student_text[:300])

        res = self.grader.grade(student_text, self.pending_spec, kg_ctx)
        if bool(getattr(res, "grading_failed", False)):
            self.last_rubric = res
            try:
                log.warning(
                    "Assessment grading failed; preserving pending_spec "
                    "for retry (concept=%s bloom=%s)",
                    getattr(self.pending_spec, "concept_id", "?"),
                    getattr(getattr(self.pending_spec, "bloom", None), "value", "?"),
                )
            except Exception:
                pass
            return res

        st = self._bloom_state(self.pending_spec.concept_id)
        st.advance(self.pending_spec.bloom, res.score)
        self.profile.mastery[self.pending_spec.concept_id] = res.score
        try:
            cid = str(self.pending_spec.concept_id or "")
            if cid and hasattr(self.env, "mastery"):
                self.env.mastery[cid] = max(
                    float(getattr(self.env, "mastery", {}).get(cid, 0.0) or 0.0),
                    float(res.score),
                )
        except Exception:
            pass
        try:
            if bool(self.sprint_enabled):
                sprint_state_now = dict(getattr(self, "_sprint_state", {}) or {})
                pass_map = dict(sprint_state_now.get("checkpoint_pass_streak") or {})
                rem_map = dict(sprint_state_now.get("contradiction_remediation_turns") or {})
                cid = str(self.pending_spec.concept_id or "")
                passed = bool(float(res.score) >= float(self.progress_checkpoint_pass_threshold))
                pass_map[cid] = int(pass_map.get(cid, 0) or 0) + 1 if passed else 0
                if passed:
                    rem_map[cid] = 0
                sprint_state_now["checkpoint_pass_streak"] = pass_map
                sprint_state_now["contradiction_remediation_turns"] = rem_map
                self._sprint_state = sprint_state_now
        except Exception:
            pass
        if res.missing_prereq:
            if isinstance(res.missing_prereq, str):
                next_concept = res.missing_prereq.strip()
            elif isinstance(res.missing_prereq, (list, tuple)):
                next_concept = ""
                for item in res.missing_prereq:
                    next_concept = str(item or "").strip()
                    if next_concept:
                        break
            elif isinstance(res.missing_prereq, dict):
                next_concept = str(
                    res.missing_prereq.get("concept_id")
                    or res.missing_prereq.get("id")
                    or res.missing_prereq.get("name")
                    or ""
                ).strip()
            else:
                next_concept = str(res.missing_prereq or "").strip()
            if next_concept:
                self.env.current_concept_id = next_concept
        if (
            self._diagnostic_active
            and self._diagnostic_for_concept == self.pending_spec.concept_id
            and "DIAGNOSTIC" in (self.pending_spec.rubric_notes or "")
        ):
            init_bloom = initial_level_from_diagnostic(res.score)
            self._diag_override_bloom = init_bloom
            self._diag_no_explore_steps = 1
            self._last_diag_score = res.score
            self._last_diag_initial_bloom = init_bloom.value
            self._diagnostic_active = False
            st.current = init_bloom
        try:
            next_action = str(getattr(res, "next_action", "") or "").strip().lower()
            passed_flag = bool(getattr(res, "passed", False))
            if next_action == "advance" and (passed_flag or float(getattr(res, "score", 0.0) or 0.0) > 0.0):
                self._block_auto_assessment_next_turn = True
        except Exception:
            pass
        self.pending_spec = None
        self.last_rubric = res
        return res

    def _correct_answer_ack_threshold(self) -> float:
        try:
            raw = os.environ.get("THRONGLET_CORRECT_ACK_THRESHOLD", "")
            if raw.strip():
                return max(0.50, min(0.98, float(raw)))
        except Exception:
            pass
        return float(os.environ.get("THRONGLET_DEFAULT_ACK_THRESHOLD", "0.65") or 0.65)

    def _should_ack_correct_assessment(self, rubric: Optional[RubricResult]) -> bool:
        if rubric is None:
            return False
        if bool(getattr(rubric, "grading_failed", False)):
            return False
        if getattr(rubric, "missing_prereq", None):
            return False
        passed = getattr(rubric, "passed", None)
        if isinstance(passed, bool):
            if not passed:
                return False
            try:
                return float(getattr(rubric, "score", 0.0) or 0.0) >= self._correct_answer_ack_threshold()
            except Exception:
                return True
        try:
            return float(getattr(rubric, "score", 0.0) or 0.0) >= self._correct_answer_ack_threshold()
        except Exception:
            return False

    def _correct_assessment_ack_text(self) -> str:
        text = str(os.environ.get("THRONGLET_CORRECT_ACK_TEXT", "You are correct.") or "").strip()
        return text or "You are correct."

    def _assessment_result_text(self, rubric: Optional[RubricResult]) -> str:
        if rubric is None:
            return ""
        if bool(getattr(rubric, "grading_failed", False)):
            return "Assessment result: grading unavailable."
        try:
            score = float(getattr(rubric, "score", 0.0) or 0.0)
        except Exception:
            score = 0.0
        passed = getattr(rubric, "passed", None)
        matched = [str(x).strip() for x in list(getattr(rubric, "matched_points", []) or []) if str(x).strip()]
        misconceptions = [str(x).strip() for x in list(getattr(rubric, "misconceptions", []) or []) if str(x).strip()]
        if isinstance(passed, bool) and passed:
            status = "correct"
         
        elif score >= 0.35 or matched:
            status = "partially correct"
        elif misconceptions:
            status = "incorrect"
        else:
            status = "incorrect"
        return f"Assessment result: {status} (score {score:.2f})."

    def _handle_identity_question(self, student_text: str, concept_title: str) -> Optional[str]:
        return None

    def _enforce_zeus_identity(self, text: str) -> str:
        # Identity rewrite disabled for raw-model debugging.
        return (text or "").strip()

    def _normalize_terminal_math(self, text: str) -> str:
        out = str(text or "")
        if not out:
            return ""
        out = re.sub(r"\\\((.*?)\\\)", r"\1", out)
        out = re.sub(r"\\\[(.*?)\\\]", r"\1", out)
        out = re.sub(r"\$\$\s*(.*?)\s*\$\$", r"\1", out, flags=re.S)
        out = re.sub(r"(?<!\$)\$\s*(.*?)\s*\$(?!\$)", r"\1", out, flags=re.S)
        out = out.replace("\\left", "").replace("\\right", "")
        out = re.sub(r"\\(?:mathrm|text)\{([^{}]+)\}", r"\1", out)
        out = re.sub(r"\\overline\{([^{}]+)\}", r"conj(\1)", out)
        out = re.sub(r"\\hat\{([^{}]+)\}", r"\1_hat", out)
        out = re.sub(r"\\hat\s*([A-Za-z0-9]+)", r"\1_hat", out)
        macro_map = {
            "int": "∫",
            "sum": "Σ",
            "prod": "Π",
            "pi": "π",
            "omega": "ω",
            "theta": "θ",
            "alpha": "α",
            "beta": "β",
            "gamma": "γ",
            "lambda": "λ",
            "mu": "μ",
            "sigma": "σ",
            "delta": "δ",
            "Delta": "Δ",
            "partial": "∂",
            "infty": "∞",
            "to": "→",
            "mapsto": "↦",
            "neq": "≠",
            "leq": "≤",
            "geq": "≥",
            "approx": "≈",
            "cdot": "·",
            "times": "×",
            "sin": "sin",
            "cos": "cos",
            "tan": "tan",
            "log": "log",
            "ln": "ln",
            "exp": "exp",
        }
        out = re.sub(
            r"\\([A-Za-z]+)",
            lambda m: macro_map.get(str(m.group(1) or ""), str(m.group(1) or "")),
            out,
        )
        out = out.replace("{", "").replace("}", "")
        out = out.replace("\\", "")
        out = re.sub(r"\*\*(.*?)\*\*", r"\1", out)
        out = re.sub(r"__(.*?)__", r"\1", out)
        out = re.sub(r"\s{2,}", " ", out)
        return out.strip()

    def _clean_reply(self, reply: str) -> str:
        meta_prefixes = [
            "here's a possible tutor response:",
            "possible tutor response:",
            "clarifying question:",
        ]
        blocked_phrases = [
            "does this align with your request",
            "speech plan",
            "plan_json",
            "directness level",
            "teaching_technique",
            "first claim",
            "next claim",
            "let's move on to our first claim",
            "in this speech plan",
            "top concepts by degree centrality",
        ]
        cleaned_lines = []
        for line in reply.splitlines():
            stripped = line.strip()
            lower = stripped.lower()
            for p in meta_prefixes:
                if lower.startswith(p):
                    stripped = stripped[len(p):].lstrip(": ").strip()
                    lower = stripped.lower()
            if "(bloom target" in lower or "bloom target:" in lower:
                continue
            if any(bp in lower for bp in blocked_phrases):
                continue
            stripped = self._normalize_terminal_math(stripped)
            if stripped:
                cleaned_lines.append(stripped)
        return "\n".join(cleaned_lines).strip()

    def _is_reliable_equation_text(self, text: str) -> bool:
        clean = self._normalize_terminal_math(text)
        if not clean:
            return False
        low = clean.lower()
        if len(clean) > 180:
            return False
        if clean.endswith((".", "?", "!")):
            return False
        if re.search(r"\b(?:this|that|these|those|proved|considering|noting|means|applies|because|example|imagine|suppose|whereas|obtain|distribution are|defined by)\b", low):
            return False
        strong_math = bool(
            re.search(r"=", clean)
            or re.search(r"\\(?:frac|sum|int|partial|dot|nabla|log|exp|theta|lambda|alpha|beta|sigma|mu)\b", clean)
            or re.search(r"[∑Σ∞≤≥≈≠]", clean)
            or re.search(r"\b(?:P|H|I|f|g|p)\s*\([^)]*\)\s*=", clean)
        )
        if not strong_math:
            return False
        word_count = len(re.findall(r"[A-Za-z]{2,}", clean))
        op_count = len(re.findall(r"[=<>+\-*/^_]", clean))
        if word_count > 12 and op_count < 2:
            return False
        return True

    def _dedupe_clarification(self, reply: str, prev_reply: Optional[str], intent_seed: Dict, kg_ctx) -> str:
        if not prev_reply:
            return reply
        current_q = reply.strip().rstrip("?").lower()
        prev_q = prev_reply.strip().rstrip("?").lower()
        if current_q and current_q == prev_q:
            fallback = intent_seed.get("tutor_message") or kg_ctx.canonical_definition or reply
            return fallback
        return reply

    def _read_pointer(self, path: str) -> Optional[str]:
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    return f.read().strip() or None
        except Exception:
            return None
        return None

    def _latest_outcome_model_path(self) -> Optional[str]:
        """
        Returns the newest outcome model checkpoint path.
        Priority:
          0) models/current_outcome_model.txt (pointer)
          1) Newest models/outcome_model_6_1_*.pt (or any .pt) in outcome_models_dir
          2) ZEUS_OUTCOME_MODEL env var
          3) models/outcome_model_6_1.pt (legacy single-file path)
        """
        try:
            ptr = self._read_pointer(os.path.join(self.outcome_models_dir, "current_outcome_model.txt"))
            if ptr and os.path.isfile(ptr):
                return ptr
            if os.path.isdir(self.outcome_models_dir):
                pats = [
                    os.path.join(self.outcome_models_dir, "outcome_model_6_1_*.pt"),
                    os.path.join(self.outcome_models_dir, "outcome_model_6_1*.pt"),
                    os.path.join(self.outcome_models_dir, "*.pt"),
                ]
                candidates = []
                for p in pats:
                    candidates.extend(glob.glob(p))
                candidates = [p for p in candidates if os.path.isfile(p)]
                if candidates:
                    candidates.sort(key=lambda p: os.path.getmtime(p))
                    return candidates[-1]
        except Exception:
            pass

        env_path = os.environ.get("ZEUS_OUTCOME_MODEL")
        if env_path and os.path.isfile(env_path):
            return env_path

        legacy = os.path.join(self.outcome_models_dir, "outcome_model_6_1.pt")
        if os.path.isfile(legacy):
            return legacy

        return None

    def _reload_outcome_if_new(self, force: bool = False) -> bool:
        """
        Hot-swap the outcome model if a newer checkpoint exists.
        Returns True if a new model was loaded.
        """
        if not force:
            if self.outcome_reload_every <= 0:
                return False
            if (self._step % self.outcome_reload_every) != 0:
                return False

        path = self._latest_outcome_model_path()
        if not path:
            return False

        try:
            mtime = float(os.path.getmtime(path))
        except Exception:
            mtime = 0.0

        if (not force) and self._outcome_last_loaded_path == path and mtime <= self._outcome_last_mtime:
            return False

        if (not force) and mtime <= self._outcome_last_mtime and self._outcome_last_loaded_path != path:
            return False

        try:
            self.outcome = OutcomePredictor.load(path, device="cpu")
            self._outcome_last_loaded_path = path
            self._outcome_last_mtime = mtime
            return True
        except Exception:
            return False

    def _build_outcome_features(self, mastery_scalar: float, bloom_target: Any) -> List[float]:
        """
        Build a feature vector for OutcomePredictor.
        IMPORTANT: must match what your OutcomePredictor expects.
        This is a safe default: [mastery, step_frac, bloom_scalar, salience, surprise, uncertainty, novelty, max_sim]
        If your predictor expects fewer/more features, adjust this in one place.
        """
        step = float(getattr(self.env, "step_in_episode", 0) or 0)
        tsec = float(getattr(self.env, "time_elapsed_sec", 1.0) or 1.0)
        step_frac = step / max(1.0, tsec)

        order = ["remember", "understand", "apply", "analyze", "evaluate", "create"]
        bt = str(getattr(bloom_target, "value", bloom_target) or "").lower()
        bloom_scalar = 0.0
        for i, k in enumerate(order):
            if k in bt:
                bloom_scalar = float(i) / max(1.0, (len(order) - 1))
                break

        signals = getattr(self, "last_signals", None)
        if not isinstance(signals, dict):
            signals = {}

        sal = float(signals.get("salience", 0.0) or 0.0)
        sur = float(signals.get("surprise", 0.0) or 0.0)
        unc = float(signals.get("uncertainty", 0.0) or 0.0)
        nov = float(signals.get("novelty", 0.0) or 0.0)
        ms = float(signals.get("max_sim", 0.0) or 0.0)

        return [float(mastery_scalar), float(step_frac), float(bloom_scalar), sal, sur, unc, nov, ms]

    def _sanitize_def_and_claims(self, definition: Optional[str], claims: Optional[List[str]]) -> (str, List[str]):
        """
        Drop obvious diagnostic/meta strings (e.g., degree centrality) from KG snippets.
        """
        defn = (definition or "").strip()
        if "degree" in defn.lower() and "central" in defn.lower():
            defn = ""
        clean_claims = []
        for c in claims or []:
            cl = str(c).strip()
            if not cl:
                continue
            lower = cl.lower()
            if "degree" in lower and "central" in lower:
                continue
            clean_claims.append(cl)
        return defn, clean_claims

    @staticmethod
    def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
        raw = str(text or "").strip()
        if not raw:
            return None
        candidates = [raw]
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            candidates.append(m.group(0))
        for cand in candidates:
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
        return None

    @staticmethod
    def _to_semantic_bool(value: Any, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return default
        txt = str(value).strip().lower()
        if txt in {"1", "true", "yes", "y", "on"}:
            return True
        if txt in {"0", "false", "no", "n", "off"}:
            return False
        return default

    @staticmethod
    def _to_semantic_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return float(default)

    def _normalize_chat_teaching_style(self, value: Any) -> str:
        raw = str(value or "").strip().lower()
        aliases = {
            "auto": "auto",
            "automatic": "auto",
            "default": "auto",
            "socratic": "socratic",
            "concise": "concise",
            "short": "concise",
            "brief": "concise",
            "example-heavy": "example-heavy",
            "example heavy": "example-heavy",
            "examples": "example-heavy",
            "step-by-step": "step-by-step",
            "step by step": "step-by-step",
            "steps": "step-by-step",
        }
        key = aliases.get(raw, raw)
        if key in _CHAT_TEACHING_STYLE_VALUES:
            return key
        return "auto"

    def _looks_like_direct_concept_prompt(self, text: str, semantic_intent: Optional[Dict[str, Any]] = None) -> bool:
        txt = str(text or "").strip()
        if not txt:
            return False
        if txt.startswith("/") or txt.startswith(":"):
            return False
        low = txt.lower()
        if low in _DIRECT_CONCEPTUAL_BLOCKLIST:
            return False
        if is_greeting(low):
            return False
        if wants_assessment(low) or _DEFER_ASSESSMENT_RX.search(low):
            return False
        if bool((semantic_intent or {}).get("direct_question")):
            return True
        req_type = str((semantic_intent or {}).get("request_type") or "").strip().lower()
        if req_type in {
            "direct_question",
            "clarification_request",
            "analogy_request",
            "example_request",
            "comparison_request",
            "equation_request",
        }:
            return True
        # Short noun-phrase conceptual asks like "complex numbers" or "fourier transform"
        # should be treated as direct conceptual requests instead of passive continuation.
        if "?" in txt:
            return True
        words = [w for w in re.split(r"\s+", low) if w]
        if len(words) < 2 or len(words) > 8:
            return False
        if any(w in {"the", "a", "an"} for w in words):
            pass
        has_alpha = bool(re.search(r"[a-z]", low))
        has_concept_signal = bool(
            _EXPLANATORY_VARIATION_RX.search(low)
            or _MEAN_RX.search(low)
            or _QSTART_RX.search(low)
            or re.search(r"[=^(){}\[\]]", txt)
        )
        return bool(has_alpha and (has_concept_signal or len(words) >= 2))

    def _is_same_concept_followup_request(self, text: str, semantic_intent: Optional[Dict[str, Any]] = None) -> bool:
        txt = str(text or "").strip()
        if not txt:
            return False
        if txt.startswith("/") or txt.startswith(":"):
            return False
        if re.search(r"\bc0*\d+\b", txt, flags=re.I):
            return False
        low = txt.lower()
        req_type = str((semantic_intent or {}).get("request_type") or "").strip().lower()
        answer_mode = str((semantic_intent or {}).get("answer_mode") or "").strip().lower()
        style_like = bool(
            req_type in {
                "continue_lesson",
                "analogy_request",
                "example_request",
                "comparison_request",
                "clarification_request",
                "equation_request",
                "direct_question",
            }
            or bool((semantic_intent or {}).get("wants_analogy"))
            or bool((semantic_intent or {}).get("wants_example"))
            or bool((semantic_intent or {}).get("wants_compare"))
            or bool((semantic_intent or {}).get("wants_step_by_step"))
        )
        if _CONTINUE_ONLY_RX.search(txt):
            return True
        if req_type == "continue_lesson" or answer_mode == "continue_lesson":
            return True
        has_reference = bool(_FOLLOWUP_SAME_IDEA_RX.search(low))
        short_turn = len(low.split()) <= 24
        if has_reference and short_turn:
            return True
        return bool(style_like and has_reference and short_turn)

    def _chat_teaching_style_profile(self, style_name: str) -> Dict[str, Any]:
        style = self._normalize_chat_teaching_style(style_name)
        profile = {
            "style": style,
            "directive": "Answer directly and naturally.",
            "max_tokens_cap": int(self.response_max_tokens),
            "temperature_cap": 0.58,
        }
        if style == "socratic":
            profile["directive"] = (
                "Answer directly first, then add one guiding Socratic follow-up "
                "question only if it helps the user think deeper."
            )
            profile["temperature_cap"] = 0.52
        elif style == "example-heavy":
            profile["directive"] = "Answer directly, then include one concrete example."
            profile["temperature_cap"] = 0.62
        elif style == "concise":
            profile["directive"] = "Answer directly in concise form: 2-5 sentences unless asked for depth."
            profile["max_tokens_cap"] = int(max(140, min(420, int(self.response_max_tokens))))
            profile["temperature_cap"] = 0.45
        elif style == "step-by-step":
            profile["directive"] = "Answer directly, then explain in short numbered steps."
            profile["max_tokens_cap"] = int(max(220, min(620, int(self.response_max_tokens))))
            profile["temperature_cap"] = 0.50
        return profile

    @staticmethod
    def _normalize_chat_text_for_dedupe(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "").strip().lower())

    @staticmethod
    def _token_jaccard(a: str, b: str) -> float:
        ta = set(re.findall(r"[a-z0-9]{2,}", str(a or "").lower()))
        tb = set(re.findall(r"[a-z0-9]{2,}", str(b or "").lower()))
        if not ta or not tb:
            return 0.0
        inter = len(ta & tb)
        union = len(ta | tb)
        if union <= 0:
            return 0.0
        return float(inter) / float(union)

    @staticmethod
    def _is_identity_or_memory_query(text: str) -> bool:
        low = str(text or "").lower()
        triggers = (
            "who am i",
            "my name",
            "your name",
            "remember",
            "you said",
            "what did i ask",
            "what did i say",
            "recall",
        )
        return any(t in low for t in triggers)

    def _strip_identity_echo(self, reply: str, user_text: str) -> str:
        if self._is_identity_or_memory_query(user_text):
            return str(reply or "").strip()
        parts = re.split(r"(?<=[.!?])\s+", str(reply or "").strip())
        kept = []
        for p in parts:
            low = p.strip().lower()
            if not low:
                continue
            if ("your name is" in low) or ("my name is" in low):
                continue
            kept.append(p.strip())
        out = " ".join(kept).strip()
        return out or str(reply or "").strip()

    def _dedupe_chat_reply(self, reply: str, *, user_text: str = "") -> str:
        out = str(reply or "").strip()
        if not out:
            return out
        out = self._strip_identity_echo(out, user_text)

        prev_assistant = ""
        for role, text in reversed(list(getattr(self, "chat_history", []) or [])):
            if str(role or "").upper().startswith("ASSISTANT"):
                prev_assistant = str(text or "").strip()
                break
        if not prev_assistant:
            return out

        curr_norm = self._normalize_chat_text_for_dedupe(out)
        prev_norm = self._normalize_chat_text_for_dedupe(prev_assistant)
        if not curr_norm or not prev_norm:
            return out

        sim = self._token_jaccard(curr_norm, prev_norm)
        near_same = (
            (curr_norm == prev_norm)
            or (sim >= 0.92)
            or (len(curr_norm) >= 80 and (curr_norm in prev_norm or prev_norm in curr_norm))
        )
        if not near_same:
            return out

        if self._is_identity_or_memory_query(user_text):
            return out

        short = re.split(r"(?<=[.!?])\s+", out)
        core = " ".join([s.strip() for s in short[:2] if s.strip()]).strip() or out[:260].strip()
        if not core:
            core = out
        return (
            f"{core}\n\n"
            "I can go deeper in one direction: definition, intuition, worked example, or application."
        )

    def _semantic_intent_context(self) -> Dict[str, str]:
        concept_id = str(getattr(self.env, "current_concept_id", "") or "").strip()
        concept_title = concept_id
        try:
            concept = self.env.curriculum.get_concept(concept_id) if concept_id else None
            title = str(getattr(concept, "title", "") or "").strip() if concept is not None else ""
            if title:
                concept_title = title
        except Exception:
            concept_title = concept_id
        last_student = ""
        last_tutor = ""
        if self.recent_turns:
            try:
                last_turn = self.recent_turns[-1]
                last_student = str(getattr(last_turn, "student_text", "") or "").strip()
                last_tutor = str(getattr(last_turn, "tutor_text", "") or "").strip()
            except Exception:
                last_student = ""
                last_tutor = ""
        return {
            "concept_id": concept_id,
            "concept_title": concept_title,
            "last_student": last_student[:240],
            "last_tutor": last_tutor[:360],
        }

    def _deterministic_semantic_intent(self, student_text: str) -> Dict[str, Any]:
        text = str(student_text or "").strip()
        lower = text.lower()
        wants_analogy = bool(_ANALOGY_REQUEST_RX.search(lower))
        wants_example = bool(_EXAMPLE_REQUEST_RX.search(lower))
        wants_compare = bool(_COMPARE_REQUEST_RX.search(lower))
        wants_depth = bool(_DEPTH_REQUEST_RX.search(lower))
        wants_simpler = bool(_SIMPLIFY_REQUEST_RX.search(lower)) or is_confusion(lower)
        wants_step_by_step = bool(re.search(r"\b(step by step|walk me through|derive it|from scratch)\b", lower))
        wants_equation_pack = bool(wants_equations(lower))
        defer_assessment = bool(_DEFER_ASSESSMENT_RX.search(lower))
        direct_surface = bool(
            ("?" in text)
            or _QSTART_RX.search(text)
            or _MEAN_RX.search(text)
            or _EXPLAIN_CMD_RX.search(text)
            or _EXPLANATORY_VARIATION_RX.search(text)
        )
        signals: List[str] = []
        confidence = 0.22
        request_type = "unknown"
        answer_mode = "lesson_explain"
        explanation_style = "standard"
        depth = "medium"
        direct_question = False
        suspend_assessment = False

        if wants_assessment(lower):
            request_type = "assessment_opt_in"
            answer_mode = "assessment"
            confidence = 0.96
            signals.append("assessment_opt_in")
        elif wants_curriculum_listing(lower):
            request_type = "curriculum_listing"
            answer_mode = "direct_answer"
            explanation_style = "curriculum"
            direct_question = True
            suspend_assessment = True
            confidence = 0.95
            signals.append("curriculum_listing")
        elif wants_curriculum_kickoff(lower):
            request_type = "curriculum_kickoff"
            answer_mode = "direct_answer"
            explanation_style = "curriculum"
            direct_question = True
            suspend_assessment = True
            confidence = 0.93
            signals.append("curriculum_kickoff")
        elif _CONTINUE_ONLY_RX.search(text):
            request_type = "continue_lesson"
            answer_mode = "continue_lesson"
            confidence = 0.94
            signals.append("continue_only")
        else:
            if wants_equation_pack:
                request_type = "equation_request"
                explanation_style = "equation"
                signals.append("equation")
                confidence += 0.32
            if wants_compare:
                request_type = "comparison_request"
                explanation_style = "comparison"
                signals.append("compare")
                confidence += 0.30
            elif wants_analogy:
                request_type = "analogy_request"
                explanation_style = "analogy"
                signals.append("analogy")
                confidence += 0.28
            elif wants_example:
                request_type = "example_request"
                explanation_style = "example"
                signals.append("example")
                confidence += 0.24
            elif wants_simpler:
                request_type = "clarification_request"
                explanation_style = "simplified"
                signals.append("clarify")
                confidence += 0.24
            elif direct_surface:
                request_type = "direct_question"
                signals.append("direct_surface")
                confidence += 0.20

            if wants_step_by_step:
                explanation_style = "step_by_step"
                signals.append("step_by_step")
                confidence += 0.12
            if wants_depth:
                depth = "high"
                signals.append("depth_high")
                confidence += 0.10
            elif wants_simpler:
                depth = "low"
            if defer_assessment:
                signals.append("defer_assessment")
                confidence += 0.10

            direct_question = bool(request_type != "unknown" and request_type != "continue_lesson")
            if direct_surface and request_type == "unknown":
                direct_question = True
                request_type = "direct_question"
            if direct_question:
                answer_mode = "direct_answer"
                suspend_assessment = True

        if request_type == "assessment_opt_in":
            suspend_assessment = False
        elif defer_assessment:
            suspend_assessment = True
        confidence = max(0.0, min(0.99, float(confidence)))
        return {
            "request_type": str(request_type),
            "answer_mode": str(answer_mode),
            "explanation_style": str(explanation_style),
            "depth": str(depth),
            "direct_question": bool(direct_question),
            "suspend_assessment": bool(suspend_assessment),
            "wants_analogy": bool(wants_analogy),
            "wants_example": bool(wants_example),
            "wants_compare": bool(wants_compare),
            "wants_depth": bool(wants_depth),
            "wants_step_by_step": bool(wants_step_by_step),
            "wants_equations": bool(wants_equation_pack),
            "confidence": float(confidence),
            "source": "deterministic",
            "recognized_signals": list(signals[:8]),
        }

    def _llm_semantic_intent(self, student_text: str, deterministic: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.semantic_intent_llm_enabled:
            return None
        if type(self.llm).__name__ in {"NullLLM", "DeterministicFallbackLLM"}:
            return None
        if float(deterministic.get("confidence") or 0.0) >= float(self.semantic_intent_llm_threshold):
            return None
        text = str(student_text or "").strip()
        if len(text) < 3:
            return None
        if len(re.findall(r"[A-Za-z0-9_]+", text)) <= 4:
            return None
        ctx = self._semantic_intent_context()
        prompt = "\n".join(
            [
                "SYSTEM:",
                "You are a strict intent parser for Zeus tutor.",
                "Return exactly one JSON object and nothing else.",
                f"Allowed request_type: {sorted(_SEMANTIC_REQUEST_TYPES)}",
                f"Allowed answer_mode: {sorted(_SEMANTIC_ANSWER_MODES)}",
                f"Allowed explanation_style: {sorted(_SEMANTIC_EXPLANATION_STYLES)}",
                f"Allowed depth: {sorted(_SEMANTIC_DEPTHS)}",
                "If the user is asking for a different explanation style, set suspend_assessment=true.",
                "Do not invent unsupported fields.",
                f"Current concept id: {ctx.get('concept_id')}",
                f"Current concept title: {ctx.get('concept_title')}",
                f"Pending assessment: {bool(self.pending_spec is not None)}",
                f"Last student turn: {ctx.get('last_student') or 'None'}",
                f"Last tutor turn: {ctx.get('last_tutor') or 'None'}",
                "Deterministic guess:",
                json.dumps(deterministic, ensure_ascii=False, sort_keys=True),
                "User message:",
                text,
                "JSON schema:",
                '{"request_type":"","answer_mode":"","explanation_style":"","depth":"","direct_question":false,"suspend_assessment":false,"wants_analogy":false,"wants_example":false,"wants_compare":false,"wants_depth":false,"wants_step_by_step":false,"wants_equations":false,"confidence":0.0}',
            ]
        )
        try:
            raw = str(
                self.llm.generate(
                    prompt,
                    temperature=0.05,
                    max_tokens=int(self.semantic_intent_llm_max_tokens),
                )
                or ""
            ).strip()
        except Exception:
            return None
        obj = self._extract_json_object(raw)
        if not isinstance(obj, dict):
            return None
        request_type = str(obj.get("request_type") or "").strip().lower()
        answer_mode = str(obj.get("answer_mode") or "").strip().lower()
        explanation_style = str(obj.get("explanation_style") or "").strip().lower()
        depth = str(obj.get("depth") or "").strip().lower()
        out = {
            "request_type": request_type if request_type in _SEMANTIC_REQUEST_TYPES else "",
            "answer_mode": answer_mode if answer_mode in _SEMANTIC_ANSWER_MODES else "",
            "explanation_style": explanation_style if explanation_style in _SEMANTIC_EXPLANATION_STYLES else "",
            "depth": depth if depth in _SEMANTIC_DEPTHS else "",
            "direct_question": self._to_semantic_bool(obj.get("direct_question"), False),
            "suspend_assessment": self._to_semantic_bool(obj.get("suspend_assessment"), False),
            "wants_analogy": self._to_semantic_bool(obj.get("wants_analogy"), False),
            "wants_example": self._to_semantic_bool(obj.get("wants_example"), False),
            "wants_compare": self._to_semantic_bool(obj.get("wants_compare"), False),
            "wants_depth": self._to_semantic_bool(obj.get("wants_depth"), False),
            "wants_step_by_step": self._to_semantic_bool(obj.get("wants_step_by_step"), False),
            "wants_equations": self._to_semantic_bool(obj.get("wants_equations"), False),
            "confidence": max(0.0, min(0.99, self._to_semantic_float(obj.get("confidence"), 0.0))),
            "source": "llm",
        }
        return out

    def _parse_student_semantic_intent(self, student_text: str) -> Dict[str, Any]:
        deterministic = self._deterministic_semantic_intent(student_text)
        llm_out = self._llm_semantic_intent(student_text, deterministic)
        merged = dict(deterministic)
        if isinstance(llm_out, dict) and llm_out:
            for key in [
                "request_type",
                "answer_mode",
                "explanation_style",
                "depth",
                "direct_question",
                "suspend_assessment",
                "wants_analogy",
                "wants_example",
                "wants_compare",
                "wants_depth",
                "wants_step_by_step",
                "wants_equations",
            ]:
                val = llm_out.get(key)
                if isinstance(val, str) and not val:
                    continue
                if val is not None:
                    merged[key] = val
            merged["confidence"] = max(
                float(deterministic.get("confidence") or 0.0),
                min(
                    0.99,
                    0.55 * float(deterministic.get("confidence") or 0.0)
                    + 0.45 * float(llm_out.get("confidence") or 0.0),
                ),
            )
            merged["source"] = "hybrid"
            merged["llm_used"] = True
        else:
            merged["llm_used"] = False
        if str(merged.get("request_type") or "") == "assessment_opt_in":
            merged["answer_mode"] = "assessment"
            merged["direct_question"] = False
            merged["suspend_assessment"] = False
        if str(merged.get("request_type") or "") == "continue_lesson":
            merged["answer_mode"] = "continue_lesson"
            merged["direct_question"] = False
        if str(merged.get("answer_mode") or "") == "direct_answer":
            merged["direct_question"] = True
        merged["student_text"] = str(student_text or "").strip()
        return merged

    def _pending_assessment_prefers_answer(
        self,
        student_text: str,
        semantic_intent: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if self.pending_spec is None:
            return False
        text = str(student_text or "").strip()
        if not text:
            return False
        lower = text.lower()
        if _DEFER_ASSESSMENT_RX.search(lower):
            return False
        # If learner explicitly asks to be quizzed / asked a question, treat this
        # as a request to present (or re-present) a checkpoint prompt, not as an
        # assessment answer to grade.
        if _ASSESSMENT_REASK_RX.search(lower):
            return False
        if wants_assessment(lower):
            return True
        # Never treat a bare navigation word as a reason to bypass grading when
        # an assessment is pending.  "continue" in that context means "I am ready
        # to attempt / I am giving my attempt", not "skip the quiz".
        # _DEFER_ASSESSMENT_RX still allows the student to explicitly opt out.
        # If the text is ONLY a navigation shorthand (no substantive content)
        # treat it as an assessment opt-in so the next turn asks the question
        # properly rather than silently not grading.
        if _CONTINUE_ONLY_RX.search(text):
            # Very short bare continuation word with a pending quiz → opt-in
            return True
        explicit_help = bool(
            ("?" in text)
            or _QSTART_RX.search(text)
            or _MEAN_RX.search(text)
            or _EXPLAIN_CMD_RX.search(text)
            or is_confusion(lower)
            or (_EXPLANATORY_REQUEST_START_RX.search(text) and _EXPLANATORY_VARIATION_RX.search(text))
        )
        # Guard: if the text is a substantive answer (>12 words), never treat
        # question marks or confusion signals as "help requests" that bypass the
        # pending grader — the student is almost certainly answering.
        if explicit_help and len(text.split()) > 12:
            explicit_help = False
        if explicit_help:
            return False
        req_type = str((semantic_intent or {}).get("request_type") or "").strip().lower()
        answer_mode = str((semantic_intent or {}).get("answer_mode") or "").strip().lower()
        if req_type == "continue_lesson" or answer_mode == "continue_lesson":
            return False
        # Assessment answers often contain phrases like "for example" or
        # compare/contrast wording; keep the pending assessment unless the
        # learner clearly asks to pause or replace it.
        return True

    def _make_response_plan(
        self,
        *,
        mode: str,  # "chat" | "tutor"
        student_text: str,
        intent: Optional[Dict[str, Any]] = None,
        kg_ctx: Optional[Any] = None,
        assessment_spec: Optional[Any] = None,
        intent_seed: Optional[Dict[str, Any]] = None,
        action_name: Optional[str] = None,
        bloom_target: Optional[Any] = None,
        selected_technique: Optional[str] = None,
        technique_instruction: Optional[str] = None,
        tutor_control_decision: Optional[Dict[str, Any]] = None,
        autolearn_notice: Optional[str] = None,
    ) -> ResponsePlan:
        """
        Convert Zeus-side decisions (intent + KG) into a ResponsePlan.
        Keep it conservative: LLM is allowed to phrase, not to invent structure/decisions.
        """
        goal = "answer"
        key_points = []
        steps = []
        questions = []
        warnings = []
        examples = []
        closing = None

        if mode == "tutor":
            it = None
            if intent:
                it = intent.get("intent")
            if it is not None:
                goal = f"tutor:{getattr(it, 'value', str(it))}"
            else:
                goal = "tutor:help"
            action_up = str(action_name or "").strip().upper()
            if action_up:
                goal = f"tutor:{action_up.lower()}"
            concept_title = ""
            if kg_ctx is not None:
                concept_title = str(getattr(kg_ctx, "concept_title", "") or "").strip()
            if not concept_title and intent_seed:
                concept_title = str(intent_seed.get("concept_title") or "").strip()
            if concept_title:
                key_points.append(f"Concept: {concept_title}")

            if kg_ctx is not None:
                defn, claims = self._sanitize_def_and_claims(
                    getattr(kg_ctx, "canonical_definition", None),
                    getattr(kg_ctx, "key_claims", None),
                )
                if defn:
                    key_points.append(defn)
                for c in claims[:3]:
                    if c and str(c).strip():
                        key_points.append(str(c))
            worked_examples = []
            if kg_ctx is not None:
                worked_examples = [
                    str(x).strip()
                    for x in list(getattr(kg_ctx, "worked_examples", []) or [])
                    if str(x).strip()
                ]

             
            if assessment_spec is not None:
                goal = "tutor:assess"
            
            # Check if the student JUST provided work
                is_work_turn = "[WORK]" in student_text.upper()
            
                q = getattr(assessment_spec, "prompt_to_student", None)
            
            # ONLY append the question if the student hasn't answered yet
                if q and not is_work_turn:
                    questions.append(str(q))
            
            # If they DID provide work, override action_up to prevent 
            # the 'action_steps' dictionary from repeating the prompt.
                if is_work_turn:
                    action_up = "GRADING_MODE"    

            if tutor_control_decision:
                seed = str((tutor_control_decision or {}).get("seed_reply") or "").strip()
                if seed:
                    key_points.append(seed)

            if intent_seed:
                tm = intent_seed.get("tutor_message")
                if tm and isinstance(tm, str) and tm.strip():
                    key_points.append(tm.strip())

            action_steps = {
                "EXPLAIN_SIMPLE": [
                    "Define the concept in simple terms.",
                    "Give one concrete intuition or use-case.",
                    "Name the key variables or symbols if equations are used.",
                ],
                "EXPLAIN_ANALOGY": [
                    "Give one analogy.",
                    "Map analogy pieces back to the real concept.",
                    "State one limitation of the analogy.",
                ],
                "GIVE_HINT": [
                    "Give one targeted hint only.",
                    "Do not ask a follow-up question unless an official assessment is active.",
                ],
                "SOCRATIC_QUESTION": [
                    "Give one concise thinking prompt without creating an unofficial assessment.",
                    "Do not ask a follow-up question unless an official assessment is active.",
                ],
                "ASK_CHECKPOINT_QUIZ": [
                    "Use the official assessment prompt only.",
                    "Score the answer and decide whether to remediate or continue.",
                ],
                "ASK_STUDENT_TO_TEACH_BACK": [
                    "Use the official teach-back assessment prompt only.",
                    "Correct one missing or incorrect key idea.",
                ],
                "REVIEW_PREREQ": [
                    "Repair the missing prerequisite first.",
                    "Reconnect prerequisite to the current concept.",
                ],
                "SPACED_RECALL": [
                    "Use the official spaced-recall assessment prompt only.",
                    "Give concise corrective feedback.",
                ],
                "GIVE_EXAMPLE": [
                    "Give one worked example.",
                    "Point out the key step and why it works.",
                ],
                "ACTIVE_FLASHCARD_RECALL": [
                    "Prompt the student to recall or define a specific concept or equation from memory.",
                    "Do not provide the actual definition or answer in the prompt.",
                ],
                "MNEMONIC_SCAFFOLD": [
                    "Provide a helpful memory aid (e.g. acronym, mental model, or association) for the concept.",
                ],
                "ELABORATIVE_INTERROGATION": [
                    "Ask the student a question starting with 'Why' or 'How' to challenge them to explain the mechanism.",
                ],
                "CONTRASTING_CASES": [
                    "Compare and contrast two similar but distinct scenarios or equations.",
                    "Clearly point out the distinguishing feature of each.",
                ],
                "WORKED_EXAMPLE_WALKTHROUGH": [
                    "Provide a complete, step-by-step demonstration of solving a problem.",
                    "Explain the rationale behind each operation.",
                ],
                "FADED_WORKED_EXAMPLE": [
                    "Provide a problem that is partially solved, showing the first steps clearly.",
                    "Ask the student to solve only the final remaining steps.",
                ],
                "SCENARIO_MAPPING": [
                    "Describe a practical real-world scenario.",
                    "Have the student map the variables or equations of the concept directly onto the scenario.",
                ],
                "ERROR_ANALYSIS": [
                    "Present a completed problem or explanation that contains a subtle mistake.",
                    "Prompt the student to identify, explain, and correct the mistake.",
                ],
                "TRADE_OFF_COMPARISON": [
                    "Compare two different valid solutions or strategies.",
                    "Highlight the pros, cons, and performance trade-offs of each.",
                ],
                "CAUSAL_TRACE": [
                    "Prompt the student to trace the causal relationship or sequence of changes in a system.",
                ],
                "CRITIQUE_SOLUTION": [
                    "Present a completed design or solution.",
                    "Prompt the student to evaluate its validity, efficiency, or constraints.",
                ],
                "SOCRATIC_CHALLENGE": [
                    "Respectfully challenge a assumption or assertion made by the student.",
                    "Ask them to defend it using core definitions or equations.",
                ],
                "BOUNDARY_STRESS_TEST": [
                    "Ask the student to evaluate how the system/model behaves under extreme limits or boundaries.",
                ],
                "OPEN_DESIGN_PROPOSAL": [
                    "Present an open-ended design challenge with clear target constraints.",
                    "Ask the student to outline a complete original solution.",
                ],
                "HYPOTHESIS_GENERATION": [
                    "Present a surprising observation or anomaly.",
                    "Ask the student to propose a hypothesis that logically explains it.",
                ],
                "PEDAGOGICAL_SYNTHESIS": [
                    "Ask the student to explain the concept in simple terms to a complete beginner.",
                ],
            }
            default_steps = [
                "State the core idea.",
                "Give one example or equation.",
                "Do not ask a follow-up question unless an official assessment is active.",
            ]
            steps.extend(action_steps.get(action_up, default_steps))
            bt = str(getattr(bloom_target, "value", bloom_target) or "").strip().lower()
            if bt:
                steps.append(f"Target level: {bt}.")
            tech_name = str(selected_technique or "").strip()
            tech_hint = str(technique_instruction or "").strip()
            if tech_name:
                steps.append(f"Technique: {tech_name}.")
            if tech_hint:
                steps.append(tech_hint)

            wants_example_support = bool(
                worked_examples
                and (
                    action_up in ("GIVE_EXAMPLE", "WORKED_EXAMPLE_WALKTHROUGH", "FADED_WORKED_EXAMPLE")
                    or bt == "apply"
                    or bool(_EXAMPLE_REQUEST_RX.search(str(student_text or "")))
                )
            )
            if wants_example_support:
                examples.extend(worked_examples[:2])

            if autolearn_notice:
                warnings.append(str(autolearn_notice).strip())

        else:
            goal = "chat:answer"

        return ResponsePlan(
            goal=goal,
            key_points=key_points[:8],
            steps=steps[:8],
            questions=questions[:2],
            warnings=warnings[:4],
            examples=examples[:3],
            closing=closing,
        )

    # ----------------------------- #
    # Tools routing / helpers       #
    # ----------------------------- #
    def _log_tool_call(self, row: Dict[str, Any]) -> None:
        row = dict(row)
        row.setdefault("t", time.time())
        row.setdefault("type", "tool_call")
        try:
            self._last_tool_calls.append(row)
        except Exception:
            pass
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _log_tool_calls(self, logs: List[Dict[str, Any]]) -> None:
        for row in logs:
            self._log_tool_call(row)

    def _render_plan_template(self, plan: ResponsePlan) -> str:
        lines: List[str] = []
        for kp in list(plan.key_points or [])[:4]:
            k = str(kp or "").strip()
            if k:
                lines.append(k)
        for i, st in enumerate(list(plan.steps or [])[:4], start=1):
            s = str(st or "").strip()
            if s:
                lines.append(f"{i}. {s}")
        if plan.examples:
            ex = str(plan.examples[0] or "").strip()
            if ex:
                lines.append(f"Example: {ex}")
        if plan.questions:
            q = str(plan.questions[0] or "").strip()
            if q:
                lines.append(f"Checkpoint: {q}")
        if plan.closing:
            c = str(plan.closing or "").strip()
            if c:
                lines.append(c)
        out = "\n".join([ln for ln in lines if ln]).strip()
        return out or "Let us continue with one clear step and a short checkpoint."

    def _grounded_equations_from_context(self, kg_ctx: Optional[Any], max_items: int = 3) -> List[str]:
        eqs: List[str] = []
        seen = set()
        candidates: List[str] = []
        if kg_ctx is not None:
            candidates.extend([str(x).strip() for x in list(getattr(kg_ctx, "key_claims", []) or []) if str(x).strip()])
            candidates.extend([str(getattr(x, "text", "") or "").strip() for x in list(getattr(kg_ctx, "evidence", []) or [])])
        for text in candidates:
            if not text:
                continue
            if not self._is_reliable_equation_text(text):
                continue
            key = self._normalize_terminal_math(re.sub(r"\s+", " ", text).strip())
            if key in seen:
                continue
            seen.add(key)
            eqs.append(key)
            if len(eqs) >= max(1, int(max_items)):
                break
        return eqs

    def _build_grounded_answer_packet(
        self,
        *,
        plan: ResponsePlan,
        student_text: str,
        kg_ctx: Optional[Any],
        extra_context: str = "",
        semantic_intent: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        semantic_intent = dict(semantic_intent or {})
        direct_question = bool(
            semantic_intent.get("direct_question")
            if semantic_intent
            else is_direct_question(student_text)
        )
        assessment_prompt = ""
        if str(plan.goal or "").strip().lower() == "tutor:assess" and plan.questions:
            assessment_prompt = str(plan.questions[0] or "").strip()

        concept_title = ""
        if kg_ctx is not None:
            concept_title = str(getattr(kg_ctx, "concept_title", "") or "").strip()
        if not concept_title:
            for kp in list(plan.key_points or []):
                txt = str(kp or "").strip()
                if txt.lower().startswith("concept:"):
                    concept_title = txt.split(":", 1)[-1].strip()
                    break
        canonical_definition = ""
        if kg_ctx is not None:
            canonical_definition = str(getattr(kg_ctx, "canonical_definition", "") or "").strip()

        evidence_snippets: List[str] = []
        if kg_ctx is not None:
            for sn in list(getattr(kg_ctx, "evidence", []) or [])[:4]:
                txt = str(getattr(sn, "text", "") or "").strip()
                if txt:
                    evidence_snippets.append(re.sub(r"\s+", " ", txt))
        key_points = []
        for kp in list(plan.key_points or []):
            txt = str(kp or "").strip()
            if not txt:
                continue
            if txt.lower().startswith("concept:"):
                continue
            key_points.append(txt)
        examples = [str(x).strip() for x in list(plan.examples or []) if str(x).strip()]
        equations = self._grounded_equations_from_context(kg_ctx, max_items=3)
        prereqs = [str(x).strip() for x in list(getattr(kg_ctx, "prereqs", []) or []) if str(x).strip()] if kg_ctx is not None else []
        request_lower = str(student_text or "").strip().lower()
        request_flags = {
            "wants_analogy": bool(semantic_intent.get("wants_analogy")) if semantic_intent else bool(re.search(r"\b(analogy|analogies|metaphor|metaphors|like)\b", request_lower)),
            "wants_example": bool(semantic_intent.get("wants_example")) if semantic_intent else bool(re.search(r"\b(example|examples|use[- ]case|show me)\b", request_lower)),
            "wants_compare": bool(semantic_intent.get("wants_compare")) if semantic_intent else bool(re.search(r"\b(compare|comparison|contrast|difference|different|vs\.?|versus)\b", request_lower)),
            "wants_depth": bool(semantic_intent.get("wants_depth")) if semantic_intent else bool(re.search(r"\b(deep|deeply|detailed|detail|in depth|thorough|full|step by step)\b", request_lower)),
        }
        if (not examples) and kg_ctx is not None:
            kg_examples = [
                str(x).strip()
                for x in list(getattr(kg_ctx, "worked_examples", []) or [])
                if str(x).strip()
            ]
            if kg_examples and (
                request_flags["wants_example"]
                or str(plan.goal or "").strip().lower() == "tutor:give_example"
                or str(semantic_intent.get("explanation_style") or "").strip().lower() == "example"
            ):
                examples = kg_examples[:2]
        packet = {
            "answer_mode": (
                "assessment_bridge"
                if assessment_prompt
                else (
                    "direct_answer"
                    if direct_question or str(semantic_intent.get("answer_mode") or "").strip().lower() == "direct_answer"
                    else "lesson_explain"
                )
            ),
            "student_request": str(student_text or "").strip(),
            "request_flags": request_flags,
            "semantic_intent": {
                "request_type": str(semantic_intent.get("request_type") or ""),
                "answer_mode": str(semantic_intent.get("answer_mode") or ""),
                "explanation_style": str(semantic_intent.get("explanation_style") or ""),
                "depth": str(semantic_intent.get("depth") or ""),
                "confidence": float(semantic_intent.get("confidence") or 0.0) if semantic_intent else 0.0,
                "source": str(semantic_intent.get("source") or ""),
            },
            "concept_title": concept_title,
            "canonical_definition": canonical_definition,
            "key_points": key_points[:5],
            "plan_steps": [str(x).strip() for x in list(plan.steps or []) if str(x).strip()][:4],
            "warnings": [str(x).strip() for x in list(plan.warnings or []) if str(x).strip()][:3],
            "examples": examples[:2],
            "assessment_prompt": assessment_prompt,
            "equations": equations[:3],
            "prerequisites": prereqs[:4],
            "evidence_snippets": evidence_snippets[:4],
            "extra_context_excerpt": str(extra_context or "").strip()[:900],
        }
        return packet

    def _render_grounded_tutor_fallback(self, *, plan: ResponsePlan, packet: Dict[str, Any]) -> str:
        lines: List[str] = []
        concept = str(packet.get("concept_title") or "this concept").strip() or "this concept"
        definition = str(packet.get("canonical_definition") or "").strip()
        key_points = [str(x).strip() for x in list(packet.get("key_points") or []) if str(x).strip()]
        equations = [str(x).strip() for x in list(packet.get("equations") or []) if str(x).strip()]
        examples = [str(x).strip() for x in list(packet.get("examples") or []) if str(x).strip()]
        evidence = [str(x).strip() for x in list(packet.get("evidence_snippets") or []) if str(x).strip()]
        assessment_prompt = str(packet.get("assessment_prompt") or "").strip()

        if definition:
            lines.append(f"{concept}: {definition}")
        elif key_points:
            lines.append(f"{concept}: {key_points[0]}")
        else:
            lines.append(self._render_plan_template(plan))

        for kp in key_points[:2]:
            if kp and kp not in lines:
                lines.append(kp)

        if equations:
            eq = self._normalize_terminal_math(equations[0])
            lines.append("Key equation:")
            lines.append("$$")
            lines.append(eq)
            lines.append("$$")

        if examples:
            lines.append(f"Example: {examples[0]}")
        elif evidence:
            lines.append(f"Grounding: {evidence[0][:220]}")

        return "\n".join([ln for ln in lines if str(ln).strip()]).strip()

    def _render_tutor_from_plan(
        self,
        *,
        plan: ResponsePlan,
        student_text: str,
        kg_ctx: Optional[Any] = None,
        max_tokens: int = 1024,
        extra_context: str = "",
        semantic_intent: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        semantic_intent = dict(semantic_intent or {})
        wants_depth_signal = bool(
            (str(semantic_intent.get("depth") or "").strip().lower() == "high")
            or semantic_intent.get("wants_depth")
            or "detail" in (student_text or "").lower()
            or "deep" in (student_text or "").lower()
            or "explain" in (student_text or "").lower()
            or "why" in (student_text or "").lower()
            or "what is" in (student_text or "").lower()
            or bool(semantic_intent.get("direct_question"))
            or bool(is_direct_question(student_text))
        )
        style = self.policy.character.decide_style(
            mode="tutor",
            student_text=student_text,
            wants_depth=wants_depth_signal,
            is_assessment=bool(plan.questions),
            has_confusion_signals=is_confusion(student_text),
        )
        packet = self._build_grounded_answer_packet(
            plan=plan,
            student_text=student_text,
            kg_ctx=kg_ctx,
            extra_context=extra_context,
            semantic_intent=semantic_intent,
        )
        answer_mode = str(packet.get("answer_mode") or "").strip().lower()
        if answer_mode in {"direct_answer", "lesson_explain"} and not bool(plan.questions):
            style.verbosity = "detailed"
            style.format = "paragraph"
        prompt = self.prompt_builder.build_grounded_expansion_prompt(
            packet=packet,
            extra_context=str(extra_context or ""),
            style={
                "verbosity": str(getattr(style, "verbosity", "normal") or "normal"),
                "tone": str(getattr(style, "tone", "wise mentor") or "wise mentor"),
            },
        )
        tongue_kwargs = dict(self.policy.character.tongue_settings(style))
        if answer_mode == "direct_answer":
            tongue_kwargs["temperature"] = min(float(tongue_kwargs.get("temperature", 0.5) or 0.5), 0.68)
        else:
            tongue_kwargs["temperature"] = min(float(tongue_kwargs.get("temperature", 0.5) or 0.5), 0.58)
        tongue_kwargs["max_tokens"] = max(
            int(max_tokens or self.response_max_tokens),
            int(tongue_kwargs.get("max_tokens", self.response_max_tokens) or self.response_max_tokens),
        )
        llm_used = False
        llm_error = ""
        raw = ""
        try:
            raw = (self.llm.generate(prompt, **tongue_kwargs) or "").strip()
        except Exception as e:
            llm_error = str(e)
            raw = ""
        if raw and not raw.lower().startswith("openaicompatiblellm failed"):
            llm_used = True
            text = self._clean_reply(raw)
            if text:
                text = self.policy.character.enforce(text, style=style, plan=plan)
                return {
                    "text": text,
                    "llm_used": True,
                    "llm_error": "",
                    "fallback_used": False,
                    "fallback_source": "",
                }
        fallback_text = self._render_grounded_tutor_fallback(plan=plan, packet=packet)
        fallback_text = self.policy.character.enforce(fallback_text, style=style, plan=plan)
        return {
            "text": fallback_text,
            "llm_used": llm_used,
            "llm_error": llm_error,
            "fallback_used": True,
            "fallback_source": "grounded_template",
        }

    def _render_with_llm(self, plan_text: str) -> str:
        """
        Unified render path for chat:
        ZeusCharacter builds the prompt, LLM is only the tongue,
        then ZeusCharacter.enforce() and ZeusConstraints.enforce_on_output() hard-gate the output.
        """
        rp = ResponsePlan(goal="chat:answer", key_points=[plan_text.strip()], steps=[], questions=[], warnings=[], examples=[], closing=None)
        style = self.policy.character.decide_style(
            mode="chat",
            student_text=plan_text,
            wants_depth=("detail" in plan_text.lower() or "deep" in plan_text.lower()),
            is_assessment=False,
            has_confusion_signals=False,
        )
        prompt = self.policy.character.render_prompt(plan=rp, style=style, extra_context="")
        tongue_kwargs = dict(self.policy.character.tongue_settings(style))
        tongue_kwargs.setdefault("max_tokens", self.response_max_tokens)
        raw = (self.llm.generate(prompt, **tongue_kwargs) or "").strip()
        if not raw:
            raw = plan_text.strip()
        cooked = self.policy.character.enforce(raw, style=style, plan=rp)
        enforced = self.policy.constraints.enforce_on_output(cooked, user_opted_in_teasing=True)
        return enforced

    def _chat_step_ada_fast(
        self,
        user_text: str,
        *,
        disable_tutor_enforcement: bool,
        chat_style: str,
        style_profile: Dict[str, Any],
        latency_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        ADA-like fast chat path:
        keep Zeus identity/style + optional lightweight RAG, skip heavy tutoring pipeline.
        """
        start = time.time()
        user_check: ConstraintResult = self.constraints.evaluate_text(user_text, role="user")
        if not user_check.ok:
            refusal = user_check.message or self.constraints.cfg.refusal_template
            return {"tutor_message": refusal, "task_type": "chat", "refused": True}

        direct_conceptual = self._looks_like_direct_concept_prompt(user_text)
        style = self.policy.character.decide_style(
            mode="chat",
            student_text=user_text,
            wants_depth=("detail" in user_text.lower() or "deep" in user_text.lower()),
            is_assessment=False,
            has_confusion_signals=False,
        )

        history_lines: List[str] = []
        for role, text in self.chat_history[-int(self.chat_ada_fast_history_window):]:
            speaker = "USER" if str(role).upper().startswith("USER") else "ASSISTANT"
            history_lines.append(f"{speaker}: {text}")

        rag_context = ""
        if bool(self.chat_ada_fast_use_rag) and direct_conceptual:
            try:
                rag_context = self._private_rag_context(user_text, max_chars=int(self.chat_ada_fast_rag_max_chars))
            except Exception:
                rag_context = ""
        if rag_context:
            history_lines.append("SYSTEM_PRIVATE_RAG_CONTEXT:\n" + rag_context)

        prompt_lines: List[str] = [
            "You are Zeus AI in FAST CHAT mode.",
            "Identity rules:",
            "- You are Zeus, not 'a language model'.",
            "- Never say 'as an AI' or 'I am a language model'.",
            "Style rules:",
            "- Be direct, natural, practical, and concise-by-default.",
            "- Answer the latest user request first, then add one useful follow-up detail.",
            "- Avoid repeating previous assistant lines verbatim.",
            "- Keep the tone human and fluid (not robotic, not over-structured).",
        ]
        if disable_tutor_enforcement:
            prompt_lines.append(
                "- Chat policy: do not apply Bloom tutoring enforcement, quiz gating, or assessment flow unless explicitly requested."
            )
        if direct_conceptual:
            prompt_lines.append(
                "- Direct conceptual question detected: answer immediately in sentence one; no lock-in prompts."
            )
        prompt_lines.append(f"- Teaching style memory for this session: {chat_style}.")
        prompt_lines.append(
            f"- Teaching style directive: {str(style_profile.get('directive') or 'Answer directly and naturally.')}"
        )

        prompt = (
            "\n".join(prompt_lines)
            + "\n\nRespond naturally and directly to the latest USER message.\n\n"
            + "\n".join(history_lines)
            + f"\nUSER: {user_text}\nASSISTANT:"
        )

        tongue_kwargs = dict(self.policy.character.tongue_settings(style))
        tongue_kwargs["temperature"] = min(
            float(tongue_kwargs.get("temperature", 0.55)),
            float(style_profile.get("temperature_cap", 0.52)),
        )
        tongue_kwargs.setdefault("max_tokens", self.response_max_tokens)
        try:
            style_cap = int(style_profile.get("max_tokens_cap", self.response_max_tokens) or self.response_max_tokens)
        except Exception:
            style_cap = int(self.response_max_tokens)
        tongue_kwargs["max_tokens"] = max(
            64,
            min(
                int(tongue_kwargs.get("max_tokens", self.response_max_tokens) or self.response_max_tokens),
                int(self.response_max_tokens),
                int(self.chat_ada_fast_max_tokens),
                int(style_cap),
            ),
        )

        try:
            reply = (self.llm.generate(prompt, **tongue_kwargs) or "").strip()
        except Exception:
            reply = ""
        if not reply:
            reply = self._render_with_llm(user_text)
        reply = self._clean_reply(reply)
        reply = self._enforce_zeus_identity(reply)
        reply = self._dedupe_chat_reply(reply, user_text=user_text)

        enforced = self.constraints.enforce_on_output(reply, user_opted_in_teasing=True)
        refused = enforced != reply
        reply = enforced

        self.chat_history.append(("ASSISTANT", reply))
        self.chat_history = self.chat_history[-self.chat_history_window:]

        if bool(self.chat_ada_fast_write_memory):
            concept_id = getattr(self.env, "current_concept_id", "") or "chat"
            try:
                self.hippocampus.write_episode(
                    kernel=self.kernel,
                    concept_id=concept_id,
                    student_text=user_text,
                    tutor_text=reply,
                    rubric_score=None,
                    bloom_target="chat",
                    action_name="CHAT_DIALOGUE_FAST",
                )
            except Exception:
                pass

        elapsed = latency_sec if latency_sec is not None else (time.time() - start)
        log_row = {
            "type": "chat_step_ada_fast_6_1",
            "t": time.time(),
            "user": user_text,
            "reply": reply,
            "latency_sec": float(elapsed),
            "refused": bool(refused),
            "teaching_style": str(chat_style),
            "chat_tutor_enforcement_disabled": bool(disable_tutor_enforcement),
            "fast_path": True,
            "max_tokens": int(tongue_kwargs.get("max_tokens", self.response_max_tokens) or self.response_max_tokens),
            "temperature": float(tongue_kwargs.get("temperature", 0.0) or 0.0),
            "rag_used": bool(rag_context),
        }
        try:
            log_path = getattr(self, "log_path", None) or "lab_log.jsonl"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
        except Exception:
            pass

        return {
            "tutor_message": reply,
            "task_type": "chat",
            "refused": bool(refused),
            "teaching_style": str(chat_style),
            "debug": {
                "chat_mode": True,
                "chat_teaching_style": str(chat_style),
                "chat_tutor_enforcement_disabled": bool(disable_tutor_enforcement),
                "chat_ada_fast": True,
            },
        }

    def _verbosity_to_float(self, v) -> float:
        """
        Normalize verbosity to [0,1].
        Accepts float/int, numeric strings, or labels like 'short'/'medium'/'long'.
        Never raises.
        """
        if v is None:
            return 0.5
        if isinstance(v, (int, float)):
            return max(0.0, min(1.0, float(v)))
        if isinstance(v, str):
            s = v.strip().lower()
            mapping = {
                "short": 0.25,
                "brief": 0.25,
                "medium": 0.55,
                "normal": 0.55,
                "default": 0.55,
                "long": 0.85,
                "detailed": 0.85,
            }
            if s in mapping:
                return mapping[s]
            try:
                return max(0.0, min(1.0, float(s)))
            except Exception:
                return 0.5
        return 0.5

    def chat_step(
        self,
        user_text: str,
        latency_sec: Optional[float] = None,
        teaching_style: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Free chat through Zeus controller (LLM + logs) without tutoring actions.
        """
        chat_t0 = time.time()
        perf_stages: Dict[str, float] = {}
        perf_skipped: List[str] = []

        def _mark_stage(name: str, started_at: float) -> None:
            perf_stages[name] = round(max(0.0, time.time() - started_at), 4)

        def _elapsed_chat() -> float:
            return max(0.0, time.time() - chat_t0)

        def _near_budget() -> bool:
            threshold = max(0.0, float(self.chat_latency_budget_sec) - float(self.chat_budget_soft_margin_sec))
            return _elapsed_chat() >= threshold

        ok, gated = self.policy.gate_user_input(user_text)
        if not ok:
            return {"tutor_message": gated, "task_type": "chat", "refused": True}
        user_text = gated
        disable_tutor_enforcement = bool(getattr(self, "chat_disable_tutor_enforcement", True))
        explicit_style_raw = teaching_style if teaching_style is not None else ""
        explicit_style = self._normalize_chat_teaching_style(explicit_style_raw)
        if teaching_style is not None:
            self.chat_teaching_style = explicit_style
        chat_style = self._normalize_chat_teaching_style(getattr(self, "chat_teaching_style", "auto"))
        style_profile = self._chat_teaching_style_profile(chat_style)
        if bool(getattr(self, "chat_use_ada_fast", True)):
            return self._chat_step_ada_fast(
                user_text,
                disable_tutor_enforcement=disable_tutor_enforcement,
                chat_style=chat_style,
                style_profile=style_profile,
                latency_sec=latency_sec,
            )
        hub_state = None
        try:
            hub_state = self.cognitive_hub.begin_turn(
                mode="chat",
                user_text=user_text,
                intent="free_chat",
                goal="Provide a direct, useful response in chat mode.",
            )
            self.cognitive_hub.write_module(hub_state, "input", user_text)
            self.cognitive_hub.write_module_structured(
                hub_state,
                "input",
                {
                    "chars": len(user_text),
                    "words": len(user_text.split()),
                    "has_question_mark": ("?" in user_text),
                    "starts_with_tool": user_text.strip().startswith("/"),
                },
            )
            self.cognitive_hub.append_audit(hub_state, "chat_turn_started", data={"mode": "chat"})
        except Exception:
            hub_state = None
        try:
            self.belief_state.update_from_text(user_text, source="user")
            self.reasoning_core.sync_from_beliefs(self.belief_state.nodes)
            self.reasoning_core.update_from_text(user_text, source="user", confidence_hint=0.62)
        except Exception:
            pass
        rag_rows_cache: Dict[int, List[Dict[str, Any]]] = {}
        rag_context_cache: Dict[str, str] = {}

        def _chat_rag_rows(k: int = 3) -> List[Dict[str, Any]]:
            kk = max(1, int(k or 3))
            rows = rag_rows_cache.get(kk)
            if rows is None:
                try:
                    rows = self.rag_query(user_text, k=kk) if hasattr(self, "rag_query") else []
                except Exception:
                    rows = []
                rag_rows_cache[kk] = rows
            return rows

        def _chat_rag_score(k: int = 3) -> float:
            return self._rag_score_from_rows(_chat_rag_rows(k))

        def _chat_rag_context(query: str, max_chars: int) -> str:
            key = f"{query}||{int(max_chars)}"
            ctx = rag_context_cache.get(key)
            if ctx is None:
                try:
                    ctx = self._private_rag_context(query, max_chars=int(max_chars))
                except Exception:
                    ctx = ""
                rag_context_cache[key] = ctx
            return ctx

        rag_score_live = 0.0
        if _near_budget():
            perf_skipped.append("rag_score")
        else:
            _t_rag_score = time.time()
            rag_score_live = _chat_rag_score(3)
            _mark_stage("rag_score", _t_rag_score)
        hybrid_chat_route_map = self._hybrid_chat_route_map()
        hybrid_chat_route = "respond"
        hybrid_chat_action_id = int(hybrid_chat_route_map.get("respond", 0))
        hybrid_chat_decision: Dict[str, Any] = {}
        hybrid_chat_state: List[float] = []
        try:
            if self.hybrid_controller is not None and os.environ.get("THRONGLET_HYBRID_CHAT", "1") == "1":
                route_map = dict(hybrid_chat_route_map)
                inv = {int(v): k for k, v in route_map.items()}
                hybrid_chat_state = self._chat_state_vector(user_text, rag_score=rag_score_live)
                hd = self.hybrid_controller.select_action(
                    hybrid_chat_state,
                    list(route_map.values()),
                    epsilon=float(os.environ.get("THRONGLET_HYBRID_CHAT_EPSILON", "0.03")),
                    ucb_beta=float(os.environ.get("THRONGLET_HYBRID_CHAT_UCB_BETA", "0.30")),
                )
                hybrid_chat_route = str(inv.get(int(hd.action_id), "respond"))
                hybrid_chat_action_id = int(hd.action_id)
                hybrid_chat_decision = {
                    "route": hybrid_chat_route,
                    "action_id": int(hd.action_id),
                    "policy_confidence": float(hd.policy_confidence),
                    "uncertainty": float(hd.uncertainty),
                }
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "hybrid_chat",
                        {"decision": dict(hybrid_chat_decision), "state_dim": len(hybrid_chat_state)},
                    )
                    self.cognitive_hub.append_audit(
                        hub_state,
                        "hybrid_chat_route",
                        data={"route": hybrid_chat_route, "uncertainty": float(hd.uncertainty)},
                    )
        except Exception:
            hybrid_chat_route = "respond"
            hybrid_chat_action_id = int(hybrid_chat_route_map.get("respond", 0))
            hybrid_chat_decision = {}
        try:
            belief_payload_live = self._belief_payload() or {}
            contradiction_sig_chat = self._contradiction_signal(belief_payload_live)
            rp_dec = self.reasoning_policy.decide_chat(
                {
                    "user_text": user_text,
                    "reasoning_confidence": float((self._reasoning_payload() or {}).get("avg_rule_confidence", 0.0) or 0.0),
                    "belief_confidence": float(belief_payload_live.get("top_confidence", 0.0) or 0.0),
                    "belief_contradictions_total": int(contradiction_sig_chat.get("dedup_total", 0) or 0),
                    "belief_has_contradiction": bool(contradiction_sig_chat.get("has_contradiction") or False),
                    "contradiction_severity": float(contradiction_sig_chat.get("severity", 0.0) or 0.0),
                    "contradiction_keys": list(contradiction_sig_chat.get("keys") or []),
                    "contradictions_total_raw": int(contradiction_sig_chat.get("raw_total", 0) or 0),
                    "proof_confidence": float((self._reasoning_payload() or {}).get("avg_rule_confidence", 0.0) or 0.0),
                    "query_type": (
                        str(self.reasoning_core.classify_query(user_text))
                        if getattr(self, "reasoning_core", None) is not None
                        else ""
                    ),
                    "ts": float(time.time()),
                    "solver_timeout": False,
                    "solver_unknown": False,
                    "solver_unsat": False,
                    "rag_score": float(rag_score_live),
                    "uncertainty": float((hybrid_chat_decision.get("uncertainty") or 0.45) if hybrid_chat_decision else 0.45),
                    "tool_error_rate": 0.0,
                    "hybrid_route": hybrid_chat_route,
                    "domain_id": "chat",
                    "domain_features": {"domain": "chat"},
                }
            )
            hybrid_chat_route = str(rp_dec.route or hybrid_chat_route)
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "reasoning_policy",
                    self.reasoning_policy.payload(),
                )
                self.cognitive_hub.append_audit(
                    hub_state,
                    "reasoning_policy_chat_decision",
                    data={"route": hybrid_chat_route, "conf": float(rp_dec.confidence), "unc": float(rp_dec.uncertainty)},
                )
        except Exception:
            pass
        chat_control_decision: Dict[str, Any] = {}
        chat_native_payload: Dict[str, Any] = {}
        chat_shadow_recorded = False
        try:
            chat_control_decision = self.reasoning_core.decide_control(
                mode="chat",
                user_text=user_text,
                context={
                    "uncertainty": float((hybrid_chat_decision.get("uncertainty") or 0.45) if hybrid_chat_decision else 0.45),
                    "reasoning_confidence": float((self._reasoning_payload() or {}).get("avg_rule_confidence", 0.0) or 0.0),
                    "belief_confidence": float((self._belief_payload() or {}).get("top_confidence", 0.0) or 0.0),
                    "rag_score": float(rag_score_live),
                    "domain_id": "chat",
                    "min_rule_conf": float(os.environ.get("ZEUS_REASONING_MIN_CONF", "0.62")),
                    "plan_text": str(user_text or "").strip(),
                },
            )
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "native_reasoning_decision",
                    dict(chat_control_decision or {}),
                )
            if self.native_reasoning_v2:
                chat_native_payload = self._native_reasoning_v2_payload(chat_control_decision)
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "native_reasoning",
                        dict(chat_native_payload or {}),
                    )
        except Exception:
            chat_control_decision = {}
            chat_native_payload = {}
        try:
            if hub_state is not None:
                bctx = self.belief_state.render_context(max_items=6, max_chars=520)
                if bctx:
                    self.cognitive_hub.write_module(hub_state, "belief", bctx)
                self.cognitive_hub.write_module_structured(hub_state, "belief", self._belief_payload())
                rctx = self.reasoning_core.render_context(max_rules=6, max_chars=520)
                if rctx:
                    self.cognitive_hub.write_module(hub_state, "reasoning", rctx)
                self.cognitive_hub.write_module_structured(hub_state, "reasoning", self._reasoning_payload())
        except Exception:
            pass
        try:
            use_native_reasoning = os.environ.get("ZEUS_NATIVE_REASONING", "1") == "1"
            if use_native_reasoning and hybrid_chat_route in {"reasoning", "memory", "respond"}:
                min_conf = float(os.environ.get("ZEUS_REASONING_MIN_CONF", "0.55"))
                if hybrid_chat_route == "reasoning":
                    min_conf = min(min_conf, float(os.environ.get("ZEUS_HYBRID_REASONING_MIN_CONF", "0.45")))
                dec_action = str((chat_control_decision or {}).get("action") or "").strip().lower()
                dec_conf = float((chat_control_decision or {}).get("confidence") or 0.0)
                dec_seed = str((chat_control_decision or {}).get("seed_reply") or "").strip()
                dec_requires_llm = bool((chat_control_decision or {}).get("requires_llm", True))
                strict_active, _strict_source = self._native_reasoning_strict_active()
                if strict_active:
                    ok_authority, _ = self._native_reasoning_authority_ok(chat_control_decision)
                    if ok_authority and dec_action in {"respond_from_rules", "ask_clarify"} and dec_seed:
                        dec_requires_llm = False
                        min_conf = min(min_conf, float(os.environ.get("ZEUS_REASONING_PROOF_CONF_MIN", "0.62")))
                if dec_seed and (not dec_requires_llm) and dec_conf >= min_conf:
                    if self.native_reasoning_v2 and self.reasoning_shadow_mode:
                        try:
                            shadow_action = str((chat_native_payload or {}).get("chosen_action") or dec_action or "RESPOND_FROM_RULES")
                            self.reasoning_core.record_shadow_turn(
                                mode="chat",
                                live_action="RESPOND_FROM_RULES",
                                shadow_action=shadow_action,
                                confidence=float(dec_conf),
                                uncertainty=float((chat_control_decision or {}).get("uncertainty") or 0.0),
                                expected_gain=0.0,
                                delta_reason="native_chat_direct",
                                quality=None,
                            )
                            chat_shadow_recorded = True
                        except Exception:
                            pass
                    reply = self._clean_reply(dec_seed)
                    reply = self._enforce_zeus_identity(reply)
                    reply = self._dedupe_chat_reply(reply, user_text=user_text)
                    enforced = self.constraints.enforce_on_output(reply, user_opted_in_teasing=True)
                    refused = enforced != reply
                    reply = enforced
                    self.chat_history.append(("ASSISTANT", reply))
                    self.chat_history = self.chat_history[-self.chat_history_window:]
                    try:
                        self.hippocampus.write_episode(
                            kernel=self.kernel,
                            concept_id=getattr(self.env, "current_concept_id", "") or "chat",
                            student_text=user_text,
                            tutor_text=reply,
                            rubric_score=None,
                            bloom_target="chat",
                            action_name="CHAT_DIALOGUE_REASONING",
                        )
                    except Exception:
                        pass
                    try:
                        if hub_state is not None:
                            self.cognitive_hub.update_signal(hub_state, confidence=float(dec_conf), uncertainty=0.15)
                            self.cognitive_hub.write_module(hub_state, "assistant_reply", reply)
                            self.cognitive_hub.write_module_structured(
                                hub_state,
                                "reasoning_answer",
                                {
                                    "route": "native_reasoning_control",
                                    "action": dec_action,
                                    "answer_confidence": float(dec_conf),
                                    "trace": list((chat_control_decision or {}).get("rationale") or []),
                                    "answer_chars": len(reply),
                                },
                            )
                            self.cognitive_hub.append_audit(
                                hub_state,
                                "chat_routed_native_reasoning",
                                data={"confidence": float(dec_conf), "hybrid_route": hybrid_chat_route},
                            )
                            self.cognitive_hub.run_control_loop(hub_state)
                    except Exception:
                        pass
                    try:
                        if self.hybrid_controller is not None and hybrid_chat_state:
                            q = max(0.0, min(1.0, float(dec_conf)))
                            self.hybrid_controller.observe_transition(
                                state=hybrid_chat_state,
                                action_id=int(hybrid_chat_action_id),
                                reward=float(q * 2.0 - 1.0),
                                next_state=self._chat_state_vector(user_text, rag_score=rag_score_live),
                                quality=q,
                            )
                    except Exception:
                        pass
                    return {"tutor_message": reply, "task_type": "chat_reasoning", "refused": bool(refused)}
        except Exception:
            pass
        # Refuse early if user input violates constraints
        user_check: ConstraintResult = self.constraints.evaluate_text(user_text, role="user")
        if not user_check.ok:
            refusal = user_check.message or self.constraints.cfg.refusal_template
            try:
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "constraints",
                        {"input_ok": False, "stage": "chat_input", "reason": str(user_check.message or "")},
                    )
                    self.cognitive_hub.append_audit(hub_state, "chat_refused_by_constraints", data={"stage": "input"}, level="warn")
                    self.cognitive_hub.run_control_loop(hub_state)
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "hybrid_chat",
                        {"decision": dict(hybrid_chat_decision or {}), "route": hybrid_chat_route, "blocked": True},
                    )
            except Exception:
                pass
            return {"tutor_message": refusal, "task_type": "chat", "refused": True}

        start = time.time()
        latency = latency_sec if latency_sec is not None else None

        if not hasattr(self, "chat_history") or self.chat_history is None:
            self.chat_history = []

        self.chat_history.append(("USER", user_text))
        self.chat_history = self.chat_history[-self.chat_history_window:]

        reply = ""
        refused = False
        tool_context = ""
        route = {"kind": "none"}
        if hybrid_chat_route == "clarify":
            low = (user_text or "").strip().lower()
            identity_or_greeting = bool(
                is_greeting(user_text)
                or any(
                    k in low
                    for k in (
                        "who are you",
                        "what is your name",
                        "your name",
                        "my name is",
                        "hello",
                        "hi",
                        "hey",
                    )
                )
            )
            if identity_or_greeting:
                hybrid_chat_route = "respond"
            else:
                clarify_msg = "Can you clarify your exact goal in one sentence so I can answer precisely?"
                try:
                    if hub_state is not None:
                        self.cognitive_hub.write_module(hub_state, "assistant_reply", clarify_msg)
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "assistant_reply",
                            {"chars": len(clarify_msg), "refused": False, "route": "hybrid_clarify"},
                        )
                        self.cognitive_hub.run_control_loop(hub_state)
                except Exception:
                    pass
                try:
                    if self.hybrid_controller is not None and hybrid_chat_state:
                        self.hybrid_controller.observe_transition(
                            state=hybrid_chat_state,
                            action_id=int(hybrid_chat_action_id),
                            reward=-0.05,
                            next_state=self._chat_state_vector(user_text, rag_score=rag_score_live),
                            quality=0.45,
                        )
                except Exception:
                    pass
                return {"tutor_message": clarify_msg, "task_type": "chat_clarify", "refused": False}

        explicit_calls = []
        if user_text.strip().startswith("/"):
            explicit_calls = self.tool_agent.propose_tool_calls(user_text)
            if explicit_calls:
                results, logs = self.tool_agent.execute(explicit_calls)
                self._log_tool_calls(logs)
                try:
                    if hub_state is not None:
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "tools",
                            {
                                "route": "explicit",
                                "calls": [c.tool_name for c in explicit_calls],
                                "count": len(explicit_calls),
                                "ok": bool(results and results[0].ok),
                                "error_count": 0 if (results and results[0].ok) else 1,
                            },
                        )
                        self.cognitive_hub.append_audit(
                            hub_state, "chat_explicit_tool_route", data={"tools": [c.tool_name for c in explicit_calls]}
                        )
                except Exception:
                    pass
                if results and results[0].ok:
                    reply = results[0].output_text
                else:
                    reply = results[0].error if results else "tool failed"
                enforced = self.constraints.enforce_on_output(reply, user_opted_in_teasing=True)
                refused = enforced != reply
                try:
                    if hub_state is not None:
                        self.cognitive_hub.write_module(hub_state, "assistant_reply", enforced)
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "assistant_reply",
                            {"chars": len(enforced), "refused": bool(refused), "route": "tool_explicit"},
                        )
                        self.cognitive_hub.run_control_loop(hub_state)
                except Exception:
                    pass
                return {"tutor_message": enforced, "task_type": "tool", "refused": refused}
            return {"tutor_message": "Unknown tool command.", "task_type": "tool", "refused": True}

        if os.environ.get("THRONGLET_TOOL_DEFAULTS", "1") == "1" or hybrid_chat_route == "tooling":
            allow_auto_tools = (not _near_budget()) or hybrid_chat_route == "tooling"
            if not allow_auto_tools:
                perf_skipped.append("auto_tools")
            else:
                _t_auto_tools = time.time()
                proposed = self.tool_agent.propose_tool_calls(user_text)
                safe_tools = {"calculator", "local_search", "memory"}
                safe_calls = [c for c in proposed if c.tool_name in safe_tools]
                if hybrid_chat_route == "tooling" and not safe_calls:
                    safe_calls = [ToolCall("local_search", {"query": user_text, "k": 5})]
                if self.chat_max_auto_tools > 0:
                    safe_calls = safe_calls[: self.chat_max_auto_tools]
                else:
                    safe_calls = []
                if safe_calls:
                    results, logs = self.tool_agent.execute(safe_calls)
                    self._log_tool_calls(logs)
                    tool_context = self.tool_agent.format_tool_results(results)
                    route = {"kind": "auto", "tools": [c.tool_name for c in safe_calls]}
                    try:
                        if hub_state is not None:
                            self.cognitive_hub.write_module_structured(
                                hub_state,
                                "tools",
                                {
                                    "route": "auto",
                                    "calls": [c.tool_name for c in safe_calls],
                                    "count": len(safe_calls),
                                    "ok_count": sum(1 for r in (results or []) if getattr(r, "ok", False)),
                                    "error_count": sum(1 for r in (results or []) if not getattr(r, "ok", False)),
                                },
                            )
                    except Exception:
                        pass
                _mark_stage("auto_tools", _t_auto_tools)

        # In explicit FREE CHAT mode, stay in the chat LLM path by default.
        # Optional override: THRONGLET_CHAT_USE_ROUTER=1.
        if os.environ.get("THRONGLET_CHAT_USE_ROUTER", "0") == "1":
            task = self.task_router.route(user_text)
            try:
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "router",
                        {"task_type": str(task.task_type.value), "chat_router_enabled": True},
                    )
            except Exception:
                pass
            if task.task_type.value != "tutoring":
                ctx = TaskContext(user_text=user_text, task=task)
                ctx = self.skills.solve_with_tools(ctx, allow_llm_planner=False)
                reply = self.skills.produce_final_answer(ctx)
                enforced = self.constraints.enforce_on_output(reply, user_opted_in_teasing=True)
                refused = enforced != reply
                try:
                    if hub_state is not None:
                        self.cognitive_hub.write_module(hub_state, "assistant_reply", enforced)
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "assistant_reply",
                            {"chars": len(enforced), "refused": bool(refused), "route": "skills_router"},
                        )
                        self.cognitive_hub.append_audit(hub_state, "chat_routed_via_skills", data={"task": task.task_type.value})
                        self.cognitive_hub.run_control_loop(hub_state)
                except Exception:
                    pass
                return {"tutor_message": enforced, "task_type": task.task_type.value, "refused": refused}

        concept_id = getattr(self.env, "current_concept_id", "") or "chat"
        kg_ctx = None
        kg_lines: List[str] = []
        if self.chat_skip_kg_when_tight and _near_budget():
            perf_skipped.append("kg_context")
        else:
            _t_kg = time.time()
            try:
                kg_ctx = self.kg_provider.get_context(
                    concept_id=concept_id,
                    bloom_target=BloomLevel.REMEMBER,
                    student_profile=self.profile,
                    last_student_text=user_text,
                    k_evidence=2,
                    k_prereqs=2,
                    k_neighbors=2,
                )
                kg_ctx = self.thalamus.gate_kg(kg_ctx, user_text)
                if getattr(kg_ctx, "canonical_definition", None):
                    kg_lines.append(f"Definition: {kg_ctx.canonical_definition}")
                for c in (getattr(kg_ctx, "key_claims", None) or [])[:2]:
                    if c:
                        kg_lines.append(f"Claim: {c}")
                for ev in (getattr(kg_ctx, "evidence", None) or [])[:2]:
                    txt = getattr(ev, "text", "")
                    if txt:
                        kg_lines.append(f"Evidence: {txt[:220]}")
            except Exception:
                kg_ctx = None
            _mark_stage("kg_context", _t_kg)

        episodic_facts = ""
        skip_memory = self.chat_skip_memory_when_tight and _near_budget()
        if skip_memory:
            perf_skipped.append("episodic_facts")
        else:
            _t_epfacts = time.time()
            try:
                episodic_facts = self.hippocampus.render_verified_facts()
            except Exception:
                episodic_facts = ""
            _mark_stage("episodic_facts", _t_epfacts)
        parietal_text = ""
        try:
            parietal_text = self.parietal.render()
        except Exception:
            parietal_text = ""
        episodic_hits: List[str] = []
        if skip_memory:
            perf_skipped.append("episodic_hits")
        else:
            _t_ephits = time.time()
            try:
                hits = self.hippocampus.retrieve(
                    self.kernel,
                    user_text,
                    top_k=2,
                    concept_id=None if concept_id == "chat" else concept_id,
                )
                for ep, _score in hits:
                    if ep.student_text:
                        episodic_hits.append(f"Past user: {ep.student_text[:160]}")
                    if ep.tutor_text:
                        episodic_hits.append(f"Past assistant: {ep.tutor_text[:160]}")
            except Exception:
                episodic_hits = []
            _mark_stage("episodic_hits", _t_ephits)

        style = self.policy.character.decide_style(
            mode="chat",
            student_text=user_text,
            wants_depth=("detail" in user_text.lower() or "deep" in user_text.lower()),
            is_assessment=False,
            has_confusion_signals=False,
        )
        history_lines = []
        for role, text in self.chat_history[-self.chat_prompt_history_window:]:
            speaker = "USER" if str(role).upper().startswith("USER") else "ASSISTANT"
            history_lines.append(f"{speaker}: {text}")
        if tool_context:
            history_lines.append(f"SYSTEM_TOOL_CONTEXT: {tool_context}")
        rag_context = ""
        if _near_budget() and hybrid_chat_route != "retrieval":
            perf_skipped.append("rag_context")
        else:
            _t_rag_ctx = time.time()
            rag_context = _chat_rag_context(user_text, self.chat_rag_max_chars)
            if hybrid_chat_route == "retrieval" and not rag_context:
                rag_context = _chat_rag_context(user_text + " source document reference", self.chat_rag_max_chars)
            _mark_stage("rag_context", _t_rag_ctx)
        if hub_state is not None and rag_context:
            try:
                self.cognitive_hub.write_module(hub_state, "rag", rag_context)
                rag_rows = _chat_rag_rows(4)
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "rag",
                    {
                        "hit_count": len(rag_rows),
                        "top_final_score": self._rag_score_from_rows(rag_rows),
                        "top_equation_score": self._rag_equation_score_from_rows(rag_rows),
                        "sources": [str(r.get("source") or "") for r in rag_rows[:3]],
                    },
                )
            except Exception:
                pass
        if rag_context:
            history_lines.append("SYSTEM_PRIVATE_RAG_CONTEXT:\n" + rag_context)
        if kg_lines:
            history_lines.append("SYSTEM_KG_CONTEXT:\n" + "\n".join(kg_lines))
        if parietal_text:
            history_lines.append(f"SYSTEM_WORKING_MEMORY:\n{parietal_text}")
        if episodic_facts:
            history_lines.append(f"SYSTEM_VERIFIED_FACTS:\n{episodic_facts}")
        if episodic_hits:
            history_lines.append("SYSTEM_EPISODIC_RECALL:\n" + "\n".join(episodic_hits[:4]))
        reasoning_ctx = ""
        if _near_budget() and hybrid_chat_route not in {"reasoning", "memory"}:
            perf_skipped.append("reasoning_ctx")
        else:
            _t_reasoning_ctx = time.time()
            try:
                reasoning_ctx = self.reasoning_core.render_context(max_rules=6, max_chars=self.chat_reasoning_ctx_max_chars)
            except Exception:
                reasoning_ctx = ""
            _mark_stage("reasoning_ctx", _t_reasoning_ctx)
        if reasoning_ctx:
            history_lines.append("SYSTEM_REASONING_STATE:\n" + reasoning_ctx)
        belief_ctx = ""
        if _near_budget() and hybrid_chat_route not in {"reasoning", "memory"}:
            perf_skipped.append("belief_ctx")
        else:
            _t_belief_ctx = time.time()
            try:
                belief_ctx = self.belief_state.render_context(max_items=6, max_chars=self.chat_belief_ctx_max_chars)
            except Exception:
                belief_ctx = ""
            _mark_stage("belief_ctx", _t_belief_ctx)
        if belief_ctx:
            history_lines.append("SYSTEM_BELIEF_STATE:\n" + belief_ctx)
        hub_ctx = ""
        autonomy_ctx = ""
        if hub_state is not None and (not _near_budget()):
            try:
                user_low = user_text.lower()
                prefer_reasoning = any(k in user_low for k in ["why", "how", "derive", "proof", "reason"])
                prefer_retrieval = bool(rag_context)
                prefer_memory = any(k in user_low for k in ["who am i", "my name", "remember", "you said"])
                uncertainty = 0.35 if (prefer_reasoning or prefer_retrieval) else 0.50
                self.cognitive_hub.update_signal(hub_state, confidence=0.60, uncertainty=uncertainty)
                controls = self.cognitive_hub.run_control_loop(hub_state)
                if controls.get("prefer_reasoning"):
                    self.cognitive_hub.write_module(hub_state, "control_hint", "Prefer explicit reasoning chain over shallow response.")
                if controls.get("prefer_memory"):
                    self.cognitive_hub.write_module(hub_state, "control_hint", "Prioritize identity and remembered user facts.")
                if controls.get("prefer_retrieval"):
                    self.cognitive_hub.write_module(hub_state, "control_hint", "Ground answer in retrieved source context when possible.")
                hub_ctx = self.cognitive_hub.render_context(max_chars=self.chat_hub_ctx_max_chars)
                try:
                    decision = self.autonomy_core.decide(
                        mode="chat",
                        user_text=user_text,
                        metrics={
                            "belief_confidence": float((self._belief_payload() or {}).get("top_confidence", 0.0) or 0.0),
                            "reasoning_confidence": float((self._reasoning_payload() or {}).get("avg_rule_confidence", 0.0) or 0.0),
                            "rag_score": float(rag_score_live),
                            "uncertainty": float(uncertainty),
                            "tool_error_rate": 0.0,
                            "quality": 0.60,
                            "latency_sec": float(latency_sec or 0.0),
                        },
                        controls=controls,
                    )
                    self.cognitive_hub.write_module_structured(hub_state, "autonomy", self.autonomy_core.payload())
                    autonomy_ctx = self.autonomy_core.render_context(max_chars=self.chat_autonomy_ctx_max_chars)
                    self.cognitive_hub.append_audit(
                        hub_state,
                        "autonomy_decision",
                        data={"policy": decision.policy, "action": decision.action, "utility": decision.utility},
                    )
                except Exception:
                    pass
            except Exception:
                hub_ctx = ""
        elif hub_state is not None:
            perf_skipped.append("hub_autonomy_context")
        if hub_ctx and self.chat_include_hub_context:
            history_lines.append(hub_ctx)
        if autonomy_ctx and self.chat_include_autonomy_context:
            history_lines.append(autonomy_ctx)
        prompt_head = (
            "You are Zeus AI in FREE CHAT mode.\n"
            "Identity rules:\n"
            "- You are Zeus, not 'a language model'.\n"
            "- Never say 'as an AI' or 'I am a language model'.\n"
            "- If asked what you are, say you are Zeus and can mention you speak through an LLM tongue.\n"
            "Style rules:\n"
            "- Be logical, precise, and practical.\n"
            "- Sound highly intelligent; add light wit only when it improves clarity.\n"
            "- Do not roleplay mythology, gods, Olympus, or archaic speech.\n"
            "- For math/formulas, present 1-3 core equations unless user asks for full derivation.\n"
            "- Use standard Markdown/LaTeX math delimiters: $...$ for inline formulas and $$...$$ for block/display equations.\n"
            "- Always wrap equations inside these delimiters to ensure beautiful rendering in the Web UI.\n"
            "- Keep symbols, units, and variable definitions explicit.\n"
            "- Trust policy: if uncertainty is high or context is missing, state uncertainty briefly and ask one focused clarifying question instead of guessing.\n"
        )
        extra_rules: List[str] = []
        if disable_tutor_enforcement:
            extra_rules.append(
                "- Chat mode policy: do not apply Bloom tutoring enforcement, quiz gating, or assessment flow unless the user explicitly asks for a quiz/test."
            )
        if self._looks_like_direct_concept_prompt(user_text):
            extra_rules.append(
                "- Direct conceptual question detected: answer immediately in the first sentence; do not force memory checks, lock-in prompts, or quiz scaffolding."
            )
        extra_rules.append(f"- Teaching style memory for this chat session: {chat_style}.")
        extra_rules.append(
            f"- Teaching style directive: {str(style_profile.get('directive') or 'Answer directly and naturally.')}"
        )
        extra_rules.append(
            "- Avoid repeating previous assistant lines verbatim; if context repeats, add the next useful detail or ask one focused follow-up."
        )
        prompt = (
            prompt_head
            + "\n".join(extra_rules)
            + "\nRespond naturally and directly to the latest USER message.\n"
            "Do not output plans, instructions, or meta-commentary.\n\n"
            + "\n".join(history_lines)
            + "\nASSISTANT:"
        )
        tongue_kwargs = dict(self.policy.character.tongue_settings(style))
        tongue_kwargs["temperature"] = min(
            float(tongue_kwargs.get("temperature", 0.55)),
            float(style_profile.get("temperature_cap", 0.45)),
        )
        tongue_kwargs.setdefault("max_tokens", self.response_max_tokens)
        try:
            capped_max = int(style_profile.get("max_tokens_cap", self.response_max_tokens) or self.response_max_tokens)
        except Exception:
            capped_max = int(self.response_max_tokens)
        tongue_kwargs["max_tokens"] = max(
            64,
            min(int(tongue_kwargs.get("max_tokens", self.response_max_tokens) or self.response_max_tokens), int(capped_max)),
        )
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "policy",
                    {
                        "route": route,
                        "hybrid_chat_route": hybrid_chat_route,
                        "hybrid_chat_action_id": int(hybrid_chat_action_id),
                        "temperature": float(tongue_kwargs.get("temperature", 0.45) or 0.45),
                        "max_tokens": int(tongue_kwargs.get("max_tokens", self.response_max_tokens) or self.response_max_tokens),
                    },
                )
        except Exception:
            pass
        _t_llm = time.time()
        reply = (self.llm.generate(prompt, **tongue_kwargs) or "").strip()
        _mark_stage("llm_generate", _t_llm)
        if not reply:
            dec_seed = str((chat_control_decision or {}).get("seed_reply") or "").strip()
            reply = dec_seed or self._render_with_llm(user_text)
        reply = self._clean_reply(reply)
        reply = self._enforce_zeus_identity(reply)
        reply = self._dedupe_chat_reply(reply, user_text=user_text)

        # Enforce constraints on output; refusal if violation
        enforced = self.constraints.enforce_on_output(reply, user_opted_in_teasing=True)
        refused = enforced != reply
        reply = enforced
        try:
            self.belief_state.update_from_text(reply, source="assistant")
            self.reasoning_core.sync_from_beliefs(self.belief_state.nodes)
            self.reasoning_core.update_from_text(reply, source="assistant", confidence_hint=0.55)
        except Exception:
            pass
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module(hub_state, "assistant_reply", reply)
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "assistant_reply",
                    {
                        "chars": len(reply),
                        "refused": bool(refused),
                        "route_kind": str(route.get("kind") or "none"),
                        "history_size": len(self.chat_history),
                    },
                )
                self.cognitive_hub.append_audit(
                    hub_state,
                    "chat_reply_emitted",
                    data={"refused": bool(refused), "route_kind": str(route.get("kind") or "none")},
                )
                try:
                    quality = 0.20 if refused else (0.72 if len(reply) >= 80 else 0.60)
                    calib_pred = float((self.autonomy_core.payload().get("decision") or {}).get("utility") or 0.5)
                    self.autonomy_core.update_calibration(predicted_confidence=calib_pred, observed_outcome=quality)
                    chosen = str((self.autonomy_core.payload().get("decision") or {}).get("policy") or "reasoning")
                    self.autonomy_core.learn_from_outcome(reward=(quality * 2.0 - 1.0), quality=quality, chosen_policy=chosen)
                    self.reasoning_policy.learn(
                        mode="chat",
                        route_or_policy=str(hybrid_chat_route),
                        quality=float(quality),
                        reward=float(quality * 2.0 - 1.0),
                        domain_id="chat",
                        domain_features={"domain": "chat"},
                    )
                    self.cognitive_hub.write_module_structured(hub_state, "autonomy", self.autonomy_core.payload())
                    if self.hybrid_controller is not None and hybrid_chat_state:
                        hrep = self.hybrid_controller.observe_transition(
                            state=hybrid_chat_state,
                            action_id=int(hybrid_chat_action_id),
                            reward=float(quality * 2.0 - 1.0),
                            next_state=self._chat_state_vector(user_text, rag_score=rag_score_live),
                            quality=float(quality),
                        )
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "hybrid_chat",
                            {
                                "decision": dict(hybrid_chat_decision or {}),
                                "route": hybrid_chat_route,
                                "train": dict(hrep or {}),
                                "stats": self.hybrid_controller.payload(),
                            },
                        )
                except Exception:
                    pass
        except Exception:
            pass

        try:
            self.hippocampus.write_episode(
                kernel=self.kernel,
                concept_id=concept_id,
                student_text=user_text,
                tutor_text=reply,
                rubric_score=None,
                bloom_target="chat",
                action_name="CHAT_DIALOGUE",
            )
        except Exception:
            pass
        try:
            self.parietal.set_concept(concept_id)
            self.parietal.update_from_turn(
                student_text=user_text,
                intent_name="chat",
                action_name="CHAT_DIALOGUE",
                bloom_target="chat",
                rubric_score=None,
                missing_prereq=None,
                kg_definition=(getattr(kg_ctx, "canonical_definition", "") if kg_ctx is not None else ""),
                kg_claims=(getattr(kg_ctx, "key_claims", []) if kg_ctx is not None else []),
            )
        except Exception:
            pass
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module(
                    hub_state,
                    "working_memory",
                    (self.parietal.render() if hasattr(self, "parietal") else ""),
                )
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "working_memory",
                    {"has_state": True, "chars": len(self.parietal.render() if hasattr(self, "parietal") else "")},
                )
                self.cognitive_hub.run_control_loop(hub_state)
        except Exception:
            pass

        self.chat_history.append(("ASSISTANT", reply))
        self.chat_history = self.chat_history[-self.chat_history_window:]

        if self.native_reasoning_v2 and self.reasoning_shadow_mode and (not chat_shadow_recorded):
            try:
                live_action = "RENDER_CHAT"
                if bool((chat_control_decision or {}).get("requires_llm", True)) is False:
                    live_action = "RESPOND_FROM_RULES"
                shadow_action = str((chat_native_payload or {}).get("chosen_action") or "")
                self.reasoning_core.record_shadow_turn(
                    mode="chat",
                    live_action=live_action,
                    shadow_action=(shadow_action or live_action),
                    confidence=float((chat_control_decision or {}).get("confidence") or 0.0),
                    uncertainty=float((chat_control_decision or {}).get("uncertainty") or 0.0),
                    expected_gain=(0.10 if shadow_action and shadow_action != live_action else 0.0),
                    delta_reason=("shadow_disagree" if shadow_action and shadow_action != live_action else "shadow_agree"),
                    quality=None,
                )
                chat_shadow_recorded = True
            except Exception:
                pass

        chat_native_payload = self._native_reasoning_v2_payload(
            chat_control_decision,
            shadow_action=str((chat_native_payload or {}).get("chosen_action") or ""),
            delta_reason=("shadow_recorded" if chat_shadow_recorded else ""),
        ) if self.native_reasoning_v2 else {}

        elapsed = latency if latency is not None else (time.time() - start)
        log_row = {
            "type": "chat_step_6_1",
            "t": time.time(),
            "user": user_text,
            "reply": reply,
            "latency_sec": elapsed,
            "refused": refused,
            "teaching_style": str(chat_style),
            "chat_tutor_enforcement_disabled": bool(disable_tutor_enforcement),
            "tool_route": route,
            "hybrid_route": str(hybrid_chat_route),
            "hybrid_action_id": int(hybrid_chat_action_id),
            "hybrid_decision": dict(hybrid_chat_decision or {}),
            "native_reasoning_decision": dict(chat_control_decision or {}),
            "native_reasoning": dict(chat_native_payload or {}),
            "reasoning_delta_quality": (0.0 if not chat_native_payload else (0.10 if bool(chat_shadow_recorded) else 0.0)),
            "proof_hit": bool((chat_native_payload or {}).get("proof_hit") or False),
            "math_solve_hit": bool((chat_native_payload or {}).get("math_solve_hit") or False),
            "contradiction_gate_triggered": bool((chat_native_payload or {}).get("contradiction_gate_triggered") or False),
            "performance": {
                "elapsed_sec": float(elapsed),
                "budget_sec": float(self.chat_latency_budget_sec),
                "budget_soft_margin_sec": float(self.chat_budget_soft_margin_sec),
                "budget_exceeded": bool(float(elapsed) > float(self.chat_latency_budget_sec)),
                "stages": dict(perf_stages),
                "skipped": sorted(set(perf_skipped)),
            },
        }
        try:
            log_path = getattr(self, "log_path", None) or "lab_log.jsonl"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
        except Exception:
            pass

        return {
            "tutor_message": reply,
            "task_type": "chat",
            "refused": refused,
            "teaching_style": str(chat_style),
            "debug": {
                "chat_mode": True,
                "chat_teaching_style": str(chat_style),
                "chat_tutor_enforcement_disabled": bool(disable_tutor_enforcement),
            },
        }

    def tutor_step(self, student_text: str, latency_sec: Optional[float] = None) -> Dict[str, Any]:
        latency_sec = latency_sec if latency_sec is not None else 1.5
        # One-message free chat bypass:
        # type "/chat <message>" to force chat mode through Zeus brain
        if student_text.strip().lower().startswith("/chat "):
            return self.chat_step(student_text.strip()[6:], latency_sec=latency_sec)
        ok, gated = self.policy.gate_user_input(student_text)
        if not ok:
            return {"tutor_message": gated, "task_type": "tutoring", "refused": True}
        student_text = gated
        semantic_intent = self._parse_student_semantic_intent(student_text)
        pending_assessment_answer = self._pending_assessment_prefers_answer(student_text, semantic_intent)
        assessment_intent_from_pending = False
        if pending_assessment_answer:
            assessment_intent_from_pending = True
            semantic_intent = {
                **dict(semantic_intent or {}),
                "request_type": "assessment_opt_in",
                "answer_mode": "assessment",
                "direct_question": False,
                "suspend_assessment": False,
            }
        semantic_req_type = str((semantic_intent or {}).get("request_type") or "").strip().lower()
        semantic_answer_mode = str((semantic_intent or {}).get("answer_mode") or "").strip().lower()
        explicit_assessment_request = bool(
            semantic_req_type == "assessment_opt_in" or semantic_answer_mode == "assessment"
        ) and (not assessment_intent_from_pending)
        direct_conceptual_request = self._looks_like_direct_concept_prompt(student_text, semantic_intent)
        same_concept_followup = self._is_same_concept_followup_request(student_text, semantic_intent)
        if (
            bool(self.tutor_loosen_bloom_on_direct)
            and direct_conceptual_request
            and (not pending_assessment_answer)
            and (not explicit_assessment_request)
        ):
            req_hint = str((semantic_intent or {}).get("request_type") or "").strip().lower()
            ans_hint = str((semantic_intent or {}).get("answer_mode") or "").strip().lower()
            semantic_intent = {
                **dict(semantic_intent or {}),
                "request_type": ("direct_question" if req_hint in {"", "unknown"} else req_hint),
                "answer_mode": ("direct_answer" if ans_hint in {"", "lesson_explain", "continue_lesson"} else ans_hint),
                "direct_question": True,
                "suspend_assessment": True,
            }
            semantic_req_type = str((semantic_intent or {}).get("request_type") or "").strip().lower()
            semantic_answer_mode = str((semantic_intent or {}).get("answer_mode") or "").strip().lower()
        cooldown_was_armed = bool(self._block_auto_assessment_next_turn)
        if cooldown_was_armed:
            self._block_auto_assessment_next_turn = False
        auto_assessment_cooldown_active = bool(cooldown_was_armed and (not explicit_assessment_request))
        self._last_semantic_intent = dict(semantic_intent or {})
        force_explain = (
            bool(semantic_intent.get("direct_question"))
            or bool(direct_conceptual_request)
            or is_confusion(student_text)
        ) and (not pending_assessment_answer)
        cleared_pending_due_to_confusion = False
        if self.pending_spec is not None and force_explain:
            # Only clear a pending assessment if the message is short and
            # clearly a help/question request — NOT a substantive attempt.
            # A message over 10 words is almost certainly an answer attempt
            # even if it contains a "?" or confusion signal; keep pending_spec.
            student_word_count = len(str(student_text or "").split())
            if student_word_count <= 10:
                self.pending_spec = None
                cleared_pending_due_to_confusion = True
            else:
                # Treat it as an assessment answer — re-run the classifier
                force_explain = False
                pending_assessment_answer = True
                semantic_intent = {
                    **dict(semantic_intent or {}),
                    "request_type": "assessment_opt_in",
                    "answer_mode": "assessment",
                    "direct_question": False,
                    "suspend_assessment": False,
                }
        hub_state = None
        try:
            hub_state = self.cognitive_hub.begin_turn(
                mode="tutor",
                user_text=student_text,
                intent="tutoring_turn",
                goal="Move learner forward with correct conceptual guidance.",
            )
            self.cognitive_hub.write_module(hub_state, "input", student_text)
            self.cognitive_hub.write_module_structured(
                hub_state,
                "input",
                {
                    "chars": len(student_text),
                    "words": len(student_text.split()),
                    "has_question_mark": ("?" in student_text),
                    "starts_with_tool": student_text.strip().startswith("/"),
                    "semantic_intent": dict(semantic_intent or {}),
                },
            )
            self.cognitive_hub.append_audit(hub_state, "tutor_turn_started", data={"mode": "tutor"})
        except Exception:
            hub_state = None
        try:
            self.belief_state.update_from_text(student_text, source="user")
            self.reasoning_core.sync_from_beliefs(self.belief_state.nodes)
            self.reasoning_core.update_from_text(student_text, source="user", confidence_hint=0.60)
        except Exception:
            pass
        try:
            if hub_state is not None:
                bctx = self.belief_state.render_context(max_items=6, max_chars=520)
                if bctx:
                    self.cognitive_hub.write_module(hub_state, "belief", bctx)
                self.cognitive_hub.write_module_structured(hub_state, "belief", self._belief_payload())
                rctx = self.reasoning_core.render_context(max_rules=6, max_chars=520)
                if rctx:
                    self.cognitive_hub.write_module(hub_state, "reasoning", rctx)
                self.cognitive_hub.write_module_structured(hub_state, "reasoning", self._reasoning_payload())
        except Exception:
            pass
        # Refuse early if user input violates constraints
        user_check: ConstraintResult = self.constraints.evaluate_text(student_text, role="user")
        if not user_check.ok:
            refusal = user_check.message or self.constraints.cfg.refusal_template
            try:
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "constraints",
                        {"input_ok": False, "stage": "tutor_input", "reason": str(user_check.message or "")},
                    )
                    self.cognitive_hub.append_audit(hub_state, "tutor_refused_by_constraints", data={"stage": "input"}, level="warn")
                    self.cognitive_hub.run_control_loop(hub_state)
            except Exception:
                pass
            log_row = {
                "t": time.time(),
                "type": "tutor_step_6_1",
                "concept_id": getattr(self.env, "current_concept_id", None),
                "reward_parts": {},
                "learning_score": float(
                    _compute_tutor_learning_score(
                        rubric_score=None,
                        mastery_before=None,
                        mastery_after=None,
                        latency_sec=latency_sec,
                        reward_parts={},
                        user_feedback=None,
                    )
                ),
                "reply": refusal,
                "refused": True,
                "tool_route": {"kind": "none"},
            }
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
            except Exception:
                pass
            return {"tutor_message": refusal, "task_type": "tutoring", "refused": True}
        tool_context = ""
        if student_text.strip().startswith("/"):
            explicit_calls = self.tool_agent.propose_tool_calls(student_text)
            if explicit_calls:
                results, logs = self.tool_agent.execute(explicit_calls)
                self._log_tool_calls(logs)
                try:
                    if hub_state is not None:
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "tools",
                            {
                                "route": "explicit",
                                "calls": [c.tool_name for c in explicit_calls],
                                "count": len(explicit_calls),
                                "ok": bool(results and results[0].ok),
                                "error_count": 0 if (results and results[0].ok) else 1,
                            },
                        )
                        self.cognitive_hub.append_audit(
                            hub_state,
                            "tutor_explicit_tool_route",
                            data={"tools": [c.tool_name for c in explicit_calls]},
                        )
                except Exception:
                    pass
                if results and results[0].ok:
                    reply = results[0].output_text
                    refused = False
                else:
                    reply = results[0].error if results else "tool failed"
                    refused = True
                log_row = {
                    "t": time.time(),
                    "type": "tutor_step_6_1",
                    "concept_id": getattr(self.env, "current_concept_id", None),
                    "reward_parts": {},
                    "learning_score": float(
                        _compute_tutor_learning_score(
                            rubric_score=None,
                            mastery_before=None,
                            mastery_after=None,
                            latency_sec=latency_sec,
                            reward_parts={},
                            user_feedback=None,
                        )
                    ),
                    "reply": reply,
                    "refused": refused,
                    "tool_route": {"kind": "explicit"},
                }
                try:
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
                except Exception:
                    pass
                try:
                    if hub_state is not None:
                        self.cognitive_hub.write_module(hub_state, "assistant_reply", reply)
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "assistant_reply",
                            {"chars": len(reply), "refused": bool(refused), "route": "tool_explicit"},
                        )
                        self.cognitive_hub.run_control_loop(hub_state)
                except Exception:
                    pass
                return {"tutor_message": reply, "task_type": "tool", "refused": refused}
            try:
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "tools",
                        {"route": "explicit", "calls": [], "count": 0, "error_count": 1, "message": "unknown tool command"},
                    )
                    self.cognitive_hub.append_audit(hub_state, "tutor_unknown_tool_command", level="warn")
                    self.cognitive_hub.run_control_loop(hub_state)
            except Exception:
                pass
            return {"tutor_message": "Unknown tool command.", "task_type": "tool", "refused": True}
        if os.environ.get("THRONGLET_TOOL_DEFAULTS", "1") == "1":
            proposed = self.tool_agent.propose_tool_calls(student_text)
            safe_tools = {"calculator", "local_search", "memory"}
            safe_calls = [c for c in proposed if c.tool_name in safe_tools]
            if safe_calls:
                results, logs = self.tool_agent.execute(safe_calls)
                self._log_tool_calls(logs)
                tool_context = self.tool_agent.format_tool_results(results)
                try:
                    if hub_state is not None:
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "tools",
                            {
                                "route": "auto",
                                "calls": [c.tool_name for c in safe_calls],
                                "count": len(safe_calls),
                                "ok_count": sum(1 for r in (results or []) if getattr(r, "ok", False)),
                                "error_count": sum(1 for r in (results or []) if not getattr(r, "ok", False)),
                            },
                        )
                except Exception:
                    pass
        task = self.task_router.route(student_text)
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "router",
                    {"task_type": str(task.task_type.value), "is_tutoring": bool(task.task_type.value == "tutoring")},
                )
        except Exception:
            pass
        ctx = TaskContext(user_text=student_text, task=task)
        if task.task_type.value != "tutoring":
            ctx = self.skills.solve_with_tools(ctx, allow_llm_planner=False)
            msg = self.skills.produce_final_answer(ctx)
            try:
                if hub_state is not None:
                    self.cognitive_hub.write_module(hub_state, "assistant_reply", msg)
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "assistant_reply",
                        {"chars": len(msg), "refused": False, "route": "skills_router"},
                    )
                    self.cognitive_hub.append_audit(hub_state, "tutor_routed_via_skills", data={"task": task.task_type.value})
                    self.cognitive_hub.run_control_loop(hub_state)
            except Exception:
                pass
            return {
                "tutor_message": msg,
                "task_type": task.task_type.value,
                "tool_outputs": ctx.tool_outputs_text,
            }

        reward_info = self.env.consume_student_turn(student_text, latency_sec=latency_sec)
        reward_total = float(reward_info.get("reward_total", 0.0) or 0.0)
        self.last_reward_total = reward_total
        self.last_reward_parts = dict(getattr(self.env, "last_reward_components", {}) or {})
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "reward",
                    {
                        "reward_total": float(reward_total),
                        "reward_parts": dict(self.last_reward_parts or {}),
                        "latency_sec": float(latency_sec or 0.0),
                    },
                )
        except Exception:
            pass
        human_fb = self.last_human_feedback
        if human_fb is not None:
            reward_total += 0.2 if float(human_fb) >= 0.5 else -0.2
            self.last_human_feedback = None
        reward_trend = 0.0
        if self._last_reward_total is not None:
            reward_trend = reward_total - self._last_reward_total
        self._last_reward_total = reward_total
        if self._reward_ema is None or not math.isfinite(float(self._reward_ema)):
            self._reward_ema = float(reward_total)
        else:
            self._reward_ema = 0.85 * float(self._reward_ema) + 0.15 * float(reward_total)
        focus_report = self.dmn.update(
            {
                "time_elapsed_sec": getattr(self.env, "time_elapsed_sec", 0.0),
                "latency_ema": getattr(self.env, "latency_ema", None),
                "stuck_score": (getattr(self.env, "last_reward_components", {}) or {}).get("stuck", 0.0),
                "last_reward_components": getattr(self.env, "last_reward_components", {}),
                "reward_trend": reward_trend,
                "latency_sec": latency_sec,
            }
        )
        if self.eval_mode and isinstance(focus_report, dict):
            focus_report["need_break"] = False
            focus_report["session_max_reached"] = False
        self.last_focus_report = focus_report
        try:
            if hub_state is not None and isinstance(focus_report, dict):
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "focus",
                    {
                        "focus_score": float(focus_report.get("focus_score", 0.0) or 0.0),
                        "need_break": bool(focus_report.get("need_break")),
                        "reason": str(focus_report.get("reason") or ""),
                        "reward_trend": float(reward_trend),
                    },
                )
        except Exception:
            pass
        auto_pause_reason = ""
        if bool(focus_report.get("session_max_reached")):
            auto_pause_reason = "session_cap"
        elif bool(focus_report.get("need_break")):
            auto_pause_reason = "tired"
        if auto_pause_reason and not self.in_rest_mode:
            self.in_rest_mode = True
            self.rest_reason = auto_pause_reason
            self.pending_spec = None
            try:
                self.dmn.focus.last_break_ts = time.time()
            except Exception:
                pass
            store = getattr(self, "profile_store", None)
            if self.eval_mode:
                store = None
            profile_id = self._resolve_profile_id()
            if store is not None and hasattr(store, "append_trace") and profile_id:
                try:
                    store.append_trace(
                        profile_id,
                        {
                            "type": "session_cap_reached" if auto_pause_reason == "session_cap" else "focus_break_suggested",
                            "focus_score": focus_report.get("focus_score"),
                            "reason": focus_report.get("reason"),
                            "time_elapsed_sec": getattr(self.env, "time_elapsed_sec", 0.0),
                            "concept_id": getattr(self.env, "current_concept_id", None),
                        },
                    )
                except Exception:
                    pass
            self.run_dmn_offline_jobs()
            concept = None
            try:
                concept = self.env.curriculum.get_concept(self.env.current_concept_id)
            except Exception:
                concept = None
            title = concept.title if concept else str(self.env.current_concept_id)
            mins = max(1, int((focus_report.get("suggested_break_sec") or 300) / 60))
            if auto_pause_reason == "session_cap":
                block_mins = max(1, int(float(focus_report.get("session_limit_sec") or 3600) / 60.0))
                msg = (
                    f"This work block reached the {block_mins} min session cap on {title}.\n"
                    f"Stop here or take at least {mins} min before starting a fresh block with :resume.\n"
                    "When you return, I will recap and suggest the next step."
                )
            else:
                msg = (
                    f"Quick break recommended. You seem tired while working on {title}.\n"
                    f"Take about {mins} min, then type :resume.\n"
                    "When you return, I will recap and suggest the next step."
                )
            return {"tutor_message": msg, "task_type": "tutoring", "refused": False}
        if self.in_rest_mode:
            if str(getattr(self, "rest_reason", "") or "") == "session_cap":
                msg = "Session cap pause is active. Type :resume only when you want to start a fresh work block."
            else:
                msg = "Still in rest mode. Type :resume when you're back."
            return {"tutor_message": msg, "task_type": "tutoring", "refused": False}

        # Encode student text for world model update (lightweight)
        user_z = self.kernel.encoder(student_text).detach().view(-1).to(self.device)
        self.kernel.prev_z = user_z
        world_updated = False
        if self._world_last_z is not None and self._world_last_a is not None and hasattr(self.kernel.world, "update"):
            try:
                self.kernel.world.update(
                    self._world_last_z.detach().view(-1),
                    self._world_last_a.detach().view(-1),
                    user_z.detach().view(-1),
                )
                world_updated = True
            except Exception:
                world_updated = False

        if is_greeting(student_text):
            concept = None
            try:
                concept = self.env.curriculum.get_concept(self.env.current_concept_id)
            except Exception:
                concept = None
            title = concept.title if concept else ""
            concept_id = getattr(self.env, "current_concept_id", "")
            label = self._concept_label(concept_id)
            if (not label) and title:
                label = str(title)
            if not label:
                label = str(concept_id)
            msg = (
                f"Hi! Current concept: {label}. "
                "Use :concepts, :concept <id>, :diagnostic, or /chat to switch modes."
            )
            return {"tutor_message": msg, "task_type": "tutoring", "refused": False}

        autolearn_notice = ""
        same_concept_prev_student_text = ""
        same_concept_prev_tutor_text = ""
        if same_concept_followup and self.recent_turns:
            # Continuation prompts ("same idea", "as before", "continue that")
            # should stay on the previous concept instead of auto-switching.
            try:
                prev_turn = self.recent_turns[-1]
                prev_cid = str(getattr(prev_turn, "concept_id", "") or "").strip()
                same_concept_prev_student_text = str(getattr(prev_turn, "student_text", "") or "").strip()
                same_concept_prev_tutor_text = str(getattr(prev_turn, "tutor_text", "") or "").strip()
            except Exception:
                prev_cid = ""
            if prev_cid:
                try:
                    self.env.current_concept_id = prev_cid
                except Exception:
                    pass
        else:
            try:
                switched = self.autolearn_maybe_switch()
                if switched and switched.get("switched"):
                    to_label = self._concept_label(str(switched.get("to") or ""))
                    from_label = self._concept_label(str(switched.get("from") or ""))
                    move_note = f" (from {from_label})" if from_label else ""
                    autolearn_notice = (
                        f"AutoLearn selected next focus: {to_label}{move_note} "
                        f"(reason={switched.get('reason')}).\n"
                    )
                elif switched and switched.get("session_complete"):
                    st = dict(getattr(self, "_sprint_state", {}) or {})
                    if not bool(st.get("final_mixed_test_announced")):
                        autolearn_notice = (
                            "Sprint mastery threshold reached across the planned concepts.\n"
                            "End with a cumulative mixed test now (use :mix).\n"
                        )
                        st["final_mixed_test_announced"] = True
                        self._sprint_state = st
            except Exception:
                autolearn_notice = ""

        if (not explicit_assessment_request) and wants_curriculum_kickoff(student_text):
            self._sync_autolearn_plan_path()
            topic_names: List[str] = []
            topic_cids: List[str] = []
            seen = set()
            mode = "curriculum"
            try:
                mode = str(getattr(self.env, "learning_order_mode", "curriculum") or "curriculum").strip().lower()
            except Exception:
                mode = "curriculum"
            if mode == "connectivity":
                seq = list(self._resolve_autolearn_sequence() or [])
                row_pool = self._autolearn_plan_rows(limit=512)
                for cid_raw in seq:
                    cid = str(cid_raw or "").strip()
                    if not cid:
                        continue
                    row_match = None
                    for row in row_pool:
                        rcid = str(row.get("concept_id") or "").strip()
                        if self._concept_ids_match(rcid, cid):
                            row_match = row
                            break
                    title = str((row_match or {}).get("name") or "").strip()
                    if not title or re.fullmatch(r"c\d+", title, flags=re.I):
                        title = self._concept_title_for_id(cid)
                    display = f"{title} ({cid})" if cid and title and title.lower() != cid.lower() else (title or cid)
                    key = display.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    topic_names.append(display)
                    topic_cids.append(cid)
                    if len(topic_names) >= 6:
                        break
            if not topic_names:
                plan = self._load_autolearn_plan(force=False)
                for row in list(plan or []):
                    cid = str(row.get("concept_id") or "").strip()
                    name_raw = str(row.get("name") or cid).strip()
                    if not name_raw and not cid:
                        continue
                    title = self._concept_title_for_id(cid or name_raw)
                    display = f"{title} ({cid})" if cid and title and title.lower() != cid.lower() else (title or cid or name_raw)
                    key = display.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    topic_names.append(display)
                    topic_cids.append(cid)
                    if len(topic_names) >= 6:
                        break
            if not topic_names:
                preview = list((self.autolearn_status() or {}).get("preview") or [])
                topic_names = [self._concept_label(str(x).strip()) for x in preview if str(x).strip()][:6]
                topic_cids = [str(x).strip() for x in preview if str(x).strip()][:6]
            if topic_names:
                first = topic_names[0]
                if mode == "connectivity" and topic_cids:
                    first_cid = str(topic_cids[0] or "").strip()
                    if first_cid:
                        try:
                            self.env.current_concept_id = first_cid
                            self.pending_spec = None
                        except Exception:
                            pass
                seq = "\n".join([f"{i+1}. {nm}" for i, nm in enumerate(topic_names)])
                msg = (
                    "I will choose the sequence for fastest learning and retention.\n"
                    f"We start with: {first}\n"
                    "Planned order right now:\n"
                    f"{seq}\n"
                    f"Lesson 1 begins now: {first}."
                )
            else:
                msg = (
                    "I will choose the sequence automatically. "
                    "I will start from the most foundational concept and adapt by your mastery and focus each turn."
                )
            if autolearn_notice:
                msg = autolearn_notice + msg
            return {"tutor_message": msg, "task_type": "tutoring", "refused": False}

        if (not explicit_assessment_request) and wants_curriculum_listing(student_text):
            msg = self._render_ranked_curriculum(max_items=12)
            if autolearn_notice:
                msg = autolearn_notice + msg
            return {"tutor_message": msg, "task_type": "tutoring", "refused": False}

        concept_id = self.env.current_concept_id

        def _topic_label_from_text(text: str, fallback: str) -> str:
            raw = str(text or "").strip()
            low = raw.lower()
            if re.search(r"\b(complex|imaginary|modulus|argument|conjugate|phasor|euler)\b", low):
                return "Complex numbers"
            if re.search(r"\b(periodic|period|harmonic|fourier series|frequency)\b", low):
                return "Periodic functions"
            m = re.search(r"\b(?:explain|define|teach|about)\s+(.+)$", raw, flags=re.I)
            if m:
                cand = re.sub(r"\s+", " ", str(m.group(1) or "").strip())
                cand = re.split(r"[?.!]", cand)[0].strip()
                if 3 <= len(cand) <= 80:
                    return cand[:80]
            fb = str(fallback or "").strip()
            return fb or "Direct question topic"

        def _make_anchor_context(label: str, seed_text: str) -> KGContext:
            seed = re.sub(r"\s+", " ", str(seed_text or "").strip())
            if not seed:
                seed = f"User asked about: {label}."
            seed = seed[:420]
            return KGContext(
                concept_id=str(concept_id or ""),
                concept_title=str(label or "Direct question topic"),
                concept_aliases=[str(label or "Direct question topic")],
                canonical_definition=seed,
                key_claims=[seed],
                evidence=[
                    EvidenceSnippet(
                        text=seed,
                        score=0.72,
                        tags=["query_seed"],
                        domain_tags=["direct_question"],
                        embedding=None,
                    )
                ],
                worked_examples=[],
                prereqs=[],
                neighbors=[],
                summary=seed,
                domain="direct_question",
                domain_tags=["direct_question", "followup_anchor"],
            )

        def _off_topic_direct_for_context(text: str, ctx: Any) -> bool:
            if not force_explain:
                return False
            qraw = str(text or "").strip().lower()
            if not qraw:
                return False
            if not (direct_conceptual_request or bool((semantic_intent or {}).get("direct_question"))):
                return False
            stop = {
                "a", "an", "and", "are", "as", "at", "about", "by", "can", "could", "define",
                "describe", "explain", "for", "from", "give", "how", "i", "in", "is", "it",
                "its", "meaning", "mean", "of", "on", "please", "show", "tell", "that", "the",
                "this", "to", "understand", "what", "when", "where", "which", "why", "with", "you",
                "your", "now", "same", "idea", "only", "real", "life",
            }
            qtokens = {
                tok for tok in re.findall(r"[a-z0-9]+", qraw)
                if len(tok) >= 3 and tok not in stop
            }
            if not qtokens:
                return False
            cblob = " ".join(
                [
                    str(getattr(ctx, "concept_title", "") or ""),
                    " ".join([str(x) for x in list(getattr(ctx, "concept_aliases", []) or [])]),
                    str(getattr(ctx, "canonical_definition", "") or ""),
                    " ".join([str(x) for x in list(getattr(ctx, "key_claims", []) or [])[:8]]),
                ]
            ).lower()
            ctokens = {
                tok for tok in re.findall(r"[a-z0-9]+", cblob)
                if len(tok) >= 3 and tok not in stop
            }
            if not ctokens:
                return True
            overlap = qtokens.intersection(ctokens)
            if len(overlap) >= 2:
                return False
            overlap_ratio = float(len(overlap)) / float(max(1, len(qtokens)))
            if overlap_ratio >= 0.34:
                return False
            complex_markers = {"complex", "imaginary", "modulus", "argument", "conjugate", "phasor", "euler"}
            periodic_markers = {"periodic", "period", "harmonic", "frequency", "sine", "cosine"}
            q_has_complex = bool(qtokens.intersection(complex_markers))
            c_has_periodic = bool(ctokens.intersection(periodic_markers))
            c_has_complex = bool(ctokens.intersection(complex_markers))
            if q_has_complex and c_has_periodic and (not c_has_complex):
                return True
            return bool(len(overlap) == 0)

        off_topic_direct = False
        same_concept_followup_anchored = False
        eq_or_assessment_requested = bool(
            (self.pending_spec is None and wants_equations(student_text))
            or explicit_assessment_request
        )
        concept_retarget_requested = bool(
            eq_or_assessment_requested
            or (
                (not same_concept_followup)
                and (
                    direct_conceptual_request
                    or bool((semantic_intent or {}).get("direct_question"))
                )
            )
        )
        if concept_retarget_requested:
            resolved_cid = self._resolve_concept_id_from_text(student_text, fallback=str(concept_id))
            if resolved_cid and (not self._concept_ids_match(str(concept_id or ""), resolved_cid)):
                concept_id = resolved_cid
                try:
                    self.env.current_concept_id = concept_id
                except Exception:
                    pass
        step_now = int(getattr(self.env, "step_in_episode", 0) or 0)
        mastery_env_scalar = float(self.env.mastery_snapshot.get(concept_id, 0.0))
        kt_state_live: Dict[str, Any] = {}
        kt_mastery_scalar = float(mastery_env_scalar)
        kt_uncertainty = 0.50
        try:
            if getattr(self, "knowledge_tracer", None) is not None:
                kt_state_live = self.knowledge_tracer.concept_state(
                    concept_id=str(concept_id),
                    step_in_episode=step_now,
                )
                kt_mastery_scalar = float(kt_state_live.get("p_mastery", kt_mastery_scalar) or kt_mastery_scalar)
                kt_uncertainty = float(kt_state_live.get("uncertainty", kt_uncertainty) or kt_uncertainty)
        except Exception:
            kt_state_live = {}
        mastery_scalar = 0.60 * float(mastery_env_scalar) + 0.40 * float(kt_mastery_scalar)
        mastery_scalar = max(0.0, min(1.0, float(mastery_scalar)))
        strategy_uncertainty = max(0.0, min(1.0, float(kt_uncertainty)))
        bloom_state = self._bloom_state(concept_id)
        kg_ctx = self.kg_provider.get_context(
            concept_id=concept_id,
            bloom_target=bloom_state.current,
            student_profile=self.profile,
            last_student_text=student_text,
            k_evidence=3,
            k_prereqs=2,
            k_neighbors=3,
        )
        kg_ctx = self.thalamus.gate_kg(kg_ctx, student_text)
        if same_concept_followup and same_concept_prev_tutor_text:
            anchor_seed = same_concept_prev_tutor_text or same_concept_prev_student_text
            anchor_label = _topic_label_from_text(
                same_concept_prev_student_text or anchor_seed,
                str(getattr(kg_ctx, "concept_title", "") or concept_id),
            )
            kg_ctx = _make_anchor_context(anchor_label, anchor_seed)
            same_concept_followup_anchored = True
        else:
            off_topic_direct = _off_topic_direct_for_context(student_text, kg_ctx)
            if off_topic_direct:
                anchor_label = _topic_label_from_text(
                    student_text,
                    str(getattr(kg_ctx, "concept_title", "") or concept_id),
                )
                kg_ctx = _make_anchor_context(anchor_label, student_text)
        # If KG is empty/missing, stop the loop and ask for guidance
        if not (getattr(kg_ctx, "canonical_definition", None) or getattr(kg_ctx, "key_claims", None) or getattr(kg_ctx, "evidence", None)):
            suggestions = []
            if hasattr(self.kg_provider, "list_concepts"):
                try:
                    all_concepts = self.kg_provider.list_concepts() or []
                    term = str(concept_id or "").lower()
                    suggestions = [c for c in all_concepts if term and term in str(c).lower()][:5] or all_concepts[:5]
                except Exception:
                    suggestions = []
            msg = "I don't have knowledge for this concept yet. "
            if suggestions:
                msg += "Closest concepts I can load: " + ", ".join(suggestions) + ". "
            msg += "Tell me keywords or a page/section so I can continue."
            return {"tutor_message": msg, "task_type": "tutoring", "refused": False}

        if explicit_assessment_request and (not pending_assessment_answer):
            if self.pending_spec is not None:
                prompt_text = str(getattr(self.pending_spec, "prompt_to_student", "") or "").strip()
                if prompt_text:
                    msg = "Checkpoint question:\n" + prompt_text + "\nReply with your answer in 2-5 sentences."
                    if autolearn_notice:
                        msg = autolearn_notice + msg
                    return {"tutor_message": msg, "task_type": "tutoring", "refused": False}
            try:
                spec_now = self.assessment_factory.make_spec(
                    str(concept_id),
                    bloom_state.current,
                    kg_ctx,
                )
            except Exception:
                spec_now = None
            if spec_now is not None:
                self.pending_spec = spec_now
                prompt_text = str(getattr(spec_now, "prompt_to_student", "") or "").strip()
                msg = (
                    "Checkpoint question:\n"
                    + prompt_text
                    + "\nReply with your answer in 2-5 sentences."
                ).strip()
                if autolearn_notice:
                    msg = autolearn_notice + msg
                return {"tutor_message": msg, "task_type": "tutoring", "refused": False}

        # If an assessment is pending, do not detour into equation-pack rendering.
        # Grade the student's answer first.
        if self.pending_spec is None and wants_equations(student_text):
            msg = self._render_equation_pack(
                concept_id=str(concept_id),
                preferred_concept_id=str(concept_id),
                kg_ctx=kg_ctx,
                max_eq=3,
            )
            if autolearn_notice:
                msg = autolearn_notice + msg
            return {"tutor_message": msg, "task_type": "tutoring", "refused": False}

        if self._pending_recap:
            self._pending_recap = False
            recap = kg_ctx.canonical_definition or (kg_ctx.key_claims[0] if kg_ctx.key_claims else "")
            next_step = "Ask a specific question or say 'continue' for the next step."
            msg = f"Welcome back. Recap: {recap}\n{next_step}"
            return {"tutor_message": msg, "task_type": "tutoring", "refused": False}
        raw_domain = str(getattr(kg_ctx, "domain", "") or "").strip().lower()
        cid_text = str(concept_id or "").strip().lower()
        concept_prefix = ""
        if cid_text:
            for sep in [":", ".", "/", "-", "_"]:
                if sep in cid_text:
                    concept_prefix = cid_text.split(sep)[0].strip()
                    break
        if not concept_prefix:
            concept_prefix = cid_text or "general"
        domain_id = raw_domain or concept_prefix or "general"
        source_group = ""
        try:
            ev0 = (getattr(kg_ctx, "evidence", []) or [None])[0]
            src = str(getattr(ev0, "source", "") or "").strip()
            if src:
                src_norm = src.replace("\\", "/")
                source_group = src_norm.split("/")[-2] if "/" in src_norm else src_norm
        except Exception:
            source_group = ""
        domain_tags = [str(x).strip().lower() for x in list(getattr(kg_ctx, "domain_tags", []) or []) if str(x).strip()]
        domain_features = {
            "domain": str(domain_id),
            "concept_prefix": str(concept_prefix),
            "source_group": str(source_group or ""),
            "tags": list(domain_tags[:8]),
        }
        focus_score = float(self.last_focus_report.get("focus_score", 0.5) or 0.5) if isinstance(self.last_focus_report, dict) else 0.5
        prereq_count = float(len(getattr(kg_ctx, "prereqs", []) or []))
        evidence_count = float(len(getattr(kg_ctx, "evidence", []) or []))
        concept_depth = float(getattr(kg_ctx, "concept_depth", 0.0) or 0.0)
        prereq_gap_prob = max(
            0.0,
            min(
                1.0,
                0.55 * (1.0 - float(mastery_scalar)) + 0.45 * float(kt_uncertainty),
            ),
        )
        ctx_vec = build_context_vector(
            {
                "mastery": float(mastery_scalar),
                "stuck_score": float((getattr(self.env, "last_reward_components", {}) or {}).get("stuck", 0.0)),
                "focus_score": focus_score,
                "step_norm": min(1.0, float(step_now) / 50.0),
                "time_norm": min(1.0, float(getattr(self.env, "time_elapsed_sec", 0.0)) / 5400.0),
                "reward_ema": float(self._reward_ema),
                "last_assessment_score": float(getattr(self.last_rubric, "score", 0.5) or 0.5) if self.last_rubric else 0.5,
                "prereq_gap_prob": float(prereq_gap_prob),
                "prereq_count": prereq_count,
                "evidence_count": evidence_count,
                "concept_depth": concept_depth,
            }
        )
        ctx_vec = ctx_vec.to(dtype=torch.float32)
        self._last_ctx_vec = ctx_vec
        profile_id = self._resolve_profile_id()
        store = getattr(self, "profile_store", None)
        if self.eval_mode:
            store = None
        probe_triggered = False
        gp_activation_status: Dict[str, Any] = {
            "enabled": bool(self.gp_enabled and self.gp_policy is not None),
            "action_points": 0,
            "bloom_points": 0,
            "action_min_points": int(self.gp_action_min_points),
            "bloom_min_points": int(self.gp_bloom_min_points),
            "action_ready": False,
            "bloom_ready": False,
            "ready": False,
        }
        gp_action_active = False
        gp_bloom_active = False
        if self.gp_policy is not None and self.gp_enabled:
            try:
                gp_activation_status = dict(
                    self.gp_policy.activation_status(
                        action_min_points=int(self.gp_action_min_points),
                        bloom_min_points=int(self.gp_bloom_min_points),
                    )
                    or {}
                )
            except Exception:
                gp_activation_status = {
                    "enabled": True,
                    "action_points": 0,
                    "bloom_points": 0,
                    "action_min_points": int(self.gp_action_min_points),
                    "bloom_min_points": int(self.gp_bloom_min_points),
                    "action_ready": bool(self.gp_action_enabled),
                    "bloom_ready": bool(self.gp_bloom_enabled),
                    "ready": bool(self.gp_action_enabled or self.gp_bloom_enabled),
                }
            gp_action_active = bool(
                self.gp_action_enabled
                and bool(gp_activation_status.get("action_ready"))
                and int(step_now) >= int(self.gp_activation_min_step)
            )
            gp_bloom_active = bool(
                self.gp_bloom_enabled
                and bool(gp_activation_status.get("bloom_ready"))
                and int(step_now) >= int(self.gp_activation_min_step)
            )
        tutor_rag_rows_cache: Dict[int, List[Dict[str, Any]]] = {}
        tutor_rag_context_cache: Dict[str, str] = {}

        def _tutor_rag_rows(k: int = 3) -> List[Dict[str, Any]]:
            kk = max(1, int(k or 3))
            rows = tutor_rag_rows_cache.get(kk)
            if rows is None:
                try:
                    rows = self.rag_query(student_text, k=kk)
                except Exception:
                    rows = []
                tutor_rag_rows_cache[kk] = rows
            return rows

        def _tutor_rag_score(k: int = 3) -> float:
            return self._rag_score_from_rows(_tutor_rag_rows(k))

        def _tutor_rag_context(query: str, max_chars: int) -> str:
            key = f"{query}||{int(max_chars)}"
            ctx = tutor_rag_context_cache.get(key)
            if ctx is None:
                try:
                    ctx = self._private_rag_context(query, max_chars=int(max_chars))
                except Exception:
                    ctx = ""
                tutor_rag_context_cache[key] = ctx
            return ctx

        web_context = ""
        explain_rag_chars = int(self.tutor_rag_max_chars)
        if force_explain or is_confusion(student_text):
            explain_rag_chars = max(
                explain_rag_chars,
                int(os.environ.get("THRONGLET_TUTOR_RAG_EXPLAIN_MAX_CHARS", "2200")),
            )
        rag_context = _tutor_rag_context(student_text, explain_rag_chars)
        if hub_state is not None and kt_state_live:
            try:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "knowledge_trace",
                    {
                        "concept_id": str(concept_id),
                        "mastery_env": float(mastery_env_scalar),
                        "mastery_trace": float(kt_mastery_scalar),
                        "mastery_blended": float(mastery_scalar),
                        "uncertainty": float(kt_uncertainty),
                        "state": dict(kt_state_live or {}),
                    },
                )
            except Exception:
                pass
        if hub_state is not None and rag_context:
            try:
                self.cognitive_hub.write_module(hub_state, "rag", rag_context)
                rag_rows = _tutor_rag_rows(4)
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "rag",
                    {
                        "hit_count": len(rag_rows),
                        "top_final_score": self._rag_score_from_rows(rag_rows),
                        "top_equation_score": self._rag_equation_score_from_rows(rag_rows),
                        "sources": [str(r.get("source") or "") for r in rag_rows[:3]],
                    },
                )
            except Exception:
                pass
        if self.allow_auto_web and (not getattr(kg_ctx, "key_claims", None) or not getattr(kg_ctx, "canonical_definition", "")):
            auto_query = f"{concept_id} {student_text}".strip()
            results, logs = self.tool_agent.execute([ToolCall("web.search", {"query": auto_query, "k": 3})])
            for row in logs:
                row["auto"] = True
            self._log_tool_calls(logs)
            if results and results[0].ok:
                web_context = results[0].output_text

        prev_rubric_score = float(self.last_rubric_score) if self.last_rubric_score is not None else None
        graded = self._grade_if_pending(student_text, kg_ctx)
        self.last_rubric = graded
        self.last_rubric_score = float(getattr(graded, "score", 0.0)) if graded else None
        graded_next_action = str(getattr(graded, "next_action", "") or "").strip().lower() if graded is not None else ""
        passed_assessment_advance_this_turn = bool(
            graded is not None
            and graded_next_action == "advance"
            and (
                bool(getattr(graded, "passed", False))
                or float(getattr(graded, "score", 0.0) or 0.0) > 0.0
            )
        )
        correct_answer_ack = self._should_ack_correct_assessment(graded)
        if graded is not None and os.environ.get("THRONGLET_GRADE_DEBUG", "1") == "1":
            try:
                print(
                    "[grade] "
                    f"score={float(getattr(graded, 'score', 0.0) or 0.0):.2f} "
                    f"passed={getattr(graded, 'passed', None)} "
                    f"next={getattr(graded, 'next_action', '') or '-'} "
                    f"failed={bool(getattr(graded, 'grading_failed', False))} "
                    f"ack={bool(correct_answer_ack)} "
                    f"why={str(getattr(graded, 'rationale_short', '') or '')[:120]}"
                )
            except Exception:
                pass
        if (
            graded is not None
            and str(getattr(graded, "next_action", "") or "").strip().lower() == "advance"
            and float(getattr(graded, "score", 0.0) or 0.0) >= self._correct_answer_ack_threshold()
        ):
            correct_answer_ack = True
        correct_assessment_switch: Optional[Dict[str, Any]] = None
        if correct_answer_ack:
            try:
                correct_assessment_switch = self.autolearn_maybe_switch()
            except Exception:
                correct_assessment_switch = None
        diag_override = self._diag_override_bloom

        # -----------------------------
        # Bloom credit assignment (online personalization)
        # The reward computed here reflects the student's response to the
        # *previous* tutor action, so we update the policy using the stored
        # previous (context, bloom_choice).
        # -----------------------------
        rubric_score = float(getattr(graded, "score", 0.0)) if graded is not None and getattr(graded, "score", None) is not None else None
        policy_delta = reward_total
        if rubric_score is not None:
            # small shaping term: encourage transitions that improve rubric outcomes
            policy_delta += 0.15 * (rubric_score - 0.60)
        bloom_concept_state = {
            "focus_score": float(focus_score),
            "focus": float(focus_score),
            "uncertainty": float(strategy_uncertainty),
            "strategy_uncertainty": float(strategy_uncertainty),
            "mastery": float(mastery_scalar),
            "stuck": int(getattr(bloom_state, "stuck", 0) or 0),
            "prereq_count": float(prereq_count),
            "evidence_count": float(evidence_count),
            "concept_depth": float(concept_depth),
            "need_break": bool((self.last_focus_report or {}).get("need_break")) if isinstance(self.last_focus_report, dict) else False,
        }

        if self._last_bloom_choice is not None and self._last_bloom_ctx is not None and hasattr(self.bloom_policy, "update"):
            try:
                m_prev = float(self._last_bloom_ctx[0])
                stuck_prev = int(self._last_bloom_ctx[1])
                concept_prev = str(self._last_bloom_ctx[2]) if len(self._last_bloom_ctx) >= 3 else str(concept_id)
                prev_level = self._last_bloom_ctx[3] if len(self._last_bloom_ctx) >= 4 else None
                prev_concept_state = dict(self._last_bloom_ctx[4]) if len(self._last_bloom_ctx) >= 5 and isinstance(self._last_bloom_ctx[4], dict) else {}
                self.bloom_policy.update(
                    float(m_prev),
                    int(stuck_prev),
                    self._last_bloom_choice,
                    float(policy_delta),
                    concept_id=concept_prev,
                    student_profile=self.profile,
                    prev_level=prev_level,
                    concept_state=prev_concept_state,
                )
            except Exception:
                pass

        mastery_scalar = float(max(0.0, min(1.0, mastery_scalar)))
        recent_scores = bloom_state.scores[-5:]
        strategy_bloom_decision: Dict[str, Any] = {}
        strategy_action_decision: Dict[str, Any] = {}
        strategy_assessment_decision: Dict[str, Any] = {}
        bloom_quota_decision: Dict[str, Any] = {}
        tutor_control_decision: Dict[str, Any] = {}
        sprint_state_live = dict(getattr(self, "_sprint_state", {}) or {})
        sprint_phase = str(sprint_state_live.get("phase") or "").strip().lower()
        sprint_phase_concept = str(sprint_state_live.get("phase_concept") or "").strip()
        sprint_fail_map = dict(sprint_state_live.get("fail_streak") or {})
        sprint_recall_map = dict(sprint_state_live.get("recall_streak") or {})
        sprint_checkpoint_pass_map = dict(sprint_state_live.get("checkpoint_pass_streak") or {})
        sprint_contra_rem_map = dict(sprint_state_live.get("contradiction_remediation_turns") or {})
        sprint_fail_cur = int(sprint_fail_map.get(str(concept_id), 0) or 0)
        sprint_recall_cur = int(sprint_recall_map.get(str(concept_id), 0) or 0)
        sprint_checkpoint_pass_cur = int(sprint_checkpoint_pass_map.get(str(concept_id), 0) or 0)
        sprint_contra_rem_cur = int(sprint_contra_rem_map.get(str(concept_id), 0) or 0)
        sprint_mix_counts = dict(sprint_state_live.get("mix_counts") or {"retrieval": 0, "worked": 0, "explain": 0})
        sprint_mix_targets = self._sprint_mix_targets() if bool(self.sprint_enabled) else {}
        sprint_session_elapsed_min = float(max(0.0, (time.time() - float(sprint_state_live.get("started_ts") or time.time())) / 60.0))
        sprint_lecture_block = bool(
            self.sprint_enabled
            and (
                int(sprint_fail_cur) > 0
                or str(sprint_phase) in {"diagnose", "fix", "retest", "retest_pending"}
            )
        )
        sprint_phase_applied = ""
        rag_score_live = _tutor_rag_score(3)
        belief_payload_live = self._belief_payload() or {}
        contradiction_signal_live = self._contradiction_signal(belief_payload_live)
        belief_top_live = float(belief_payload_live.get("top_confidence", 0.0) or 0.0)
        belief_contradictions_live = int(contradiction_signal_live.get("dedup_total", 0) or 0)
        belief_has_contradiction_live = bool(contradiction_signal_live.get("has_contradiction") or False)
        reasoning_avg_live = float((self._reasoning_payload() or {}).get("avg_rule_confidence", 0.0) or 0.0)
        hybrid_state_vec = [
            float(mastery_scalar),
            float(focus_score),
            float(self._reward_ema),
            float(self.last_rubric_score if self.last_rubric_score is not None else 0.5),
            float(prereq_count),
            float(evidence_count),
            float(concept_depth),
            float((getattr(self.env, "last_reward_components", {}) or {}).get("stuck", 0.0)),
            float(1.0 if self.pending_spec is not None else 0.0),
            float(belief_top_live),
            float(reasoning_avg_live),
            float(rag_score_live),
            float(0.42 if graded is not None else 0.58),
            float(min(1.0, float(getattr(self.env, "step_in_episode", 0)) / 50.0)),
        ]
        bloom_prev_level = getattr(bloom_state, "current", BloomLevel.REMEMBER)
        paper_bloom_decision: Dict[str, Any] = {"enabled": bool(getattr(self, "bloom_paper_mode", False))}
        if force_explain:
            bloom_target = BloomLevel.UNDERSTAND
        elif bool(getattr(self, "bloom_paper_mode", False)):
            bloom_target = self.bloom_policy.choose_next_level(
                concept_id,
                bloom_state,
                mastery_scalar,
                self.profile,
                recent_scores,
                focus_score=focus_score,
                concept_state=dict(bloom_concept_state),
            )
            paper_bloom_decision = {
                "enabled": True,
                "route": "bandit_only",
                "selected_bloom": str(bloom_target.value),
                "gp_bloom_active": bool(gp_bloom_active),
            }
            if self.gp_policy is not None and gp_bloom_active:
                bloom_target, paper_bloom_decision = self._select_paper_bloom_mixture(
                    concept_id=str(concept_id),
                    bloom_state=bloom_state,
                    mastery=float(mastery_scalar),
                    stuck=int(getattr(bloom_state, "stuck", 0) or 0),
                    ctx_vec=ctx_vec,
                    concept_state=dict(bloom_concept_state),
                    base_bandit_level=bloom_target,
                )
        elif self.gp_policy is not None and gp_bloom_active:
            bloom_choices = list(BloomLevel)
            mode = "thompson" if self.gp_thompson else "ucb"
            bloom_target = self.gp_policy.select_bloom(
                bloom_choices,
                ctx_vec,
                mode=mode,
                ucb_beta=self.gp_ucb_beta,
            )
        else:
            bloom_target = self.bloom_policy.choose_next_level(
                concept_id,
                bloom_state,
                mastery_scalar,
                self.profile,
                recent_scores,
                focus_score=focus_score,
                concept_state=dict(bloom_concept_state),
            )
        diag_applied = False
        if diag_override is not None:
            bloom_target = diag_override
            self._diag_override_bloom = None
            diag_applied = True
        if (not bool(getattr(self, "bloom_paper_mode", False))) and not diag_applied and getattr(self, "tutor_strategy", None) is not None:
            try:
                strategy_bloom_decision = self.tutor_strategy.decide_bloom_target(
                    base_bloom=str(bloom_target.value),
                    mastery=float(mastery_scalar),
                    focus=float(focus_score),
                    pending_assessment=bool(self.pending_spec is not None),
                    force_explain=bool(force_explain),
                    recent_scores=[float(x) for x in recent_scores if isinstance(x, (int, float))],
                    uncertainty=float(strategy_uncertainty),
                    domain_id=str(domain_id),
                    domain_features=dict(domain_features or {}),
                )
                picked = str(strategy_bloom_decision.get("selected_bloom") or "").strip().lower()
                if picked in {b.value for b in BloomLevel}:
                    bloom_target = BloomLevel(picked)
            except Exception:
                strategy_bloom_decision = {}
        bloom_sequence_decision: Dict[str, Any] = {}
        bloom_focus_gate_decision: Dict[str, Any] = {}
        try:
            bloom_target, bloom_sequence_decision = self._apply_bloom_sequence_target(
                proposed_bloom=bloom_target,
                concept_id=str(concept_id),
                bloom_state=bloom_state,
                mastery=float(mastery_scalar),
                uncertainty=float(strategy_uncertainty),
                focus=float(focus_score),
                concept_state=dict(bloom_concept_state),
                force_explain=bool(force_explain),
                diag_applied=bool(diag_applied),
                stage="primary",
            )
        except Exception as exc:
            bloom_sequence_decision = {
                "enabled": bool(getattr(self, "bloom_sequence_enabled", False)),
                "applied": False,
                "stage": "primary",
                "reason": "error",
                "error": str(exc)[:160],
            }
        bloom_policy_decision: Dict[str, Any] = {}
        try:
            if hasattr(self.bloom_policy, "last_decision_payload"):
                bloom_policy_decision = dict(self.bloom_policy.last_decision_payload() or {})
        except Exception:
            bloom_policy_decision = {}
        bloom_stability_decision: Dict[str, Any] = {}
        if (not bool(getattr(self, "bloom_paper_mode", False))) and (not force_explain) and (not diag_applied):
            try:
                bloom_target, bloom_stability_decision = self._stabilize_bloom_target(
                    concept_id=str(concept_id),
                    bloom_state=bloom_state,
                    proposed_level=bloom_target,
                    mastery=float(mastery_scalar),
                    recent_scores=recent_scores,
                    ctx_vec=ctx_vec if isinstance(ctx_vec, torch.Tensor) else None,
                    policy_decision=bloom_policy_decision,
                )
            except Exception:
                bloom_stability_decision = {"enabled": bool(self.bloom_stability_enabled), "applied": False, "reason": "error"}
        progress_gate = self._concept_progress_gate_status(
            str(concept_id),
            float(mastery_scalar),
            float(strategy_uncertainty),
        )
        progress_repair_mode = bool(
            bool(getattr(self, "bloom_guardrails_enabled", False))
            and (not bool(getattr(self, "bloom_paper_mode", False)))
            and (not force_explain)
            and (not diag_applied)
            and (not bool(progress_gate.get("ready")))
        )
        if progress_repair_mode and bloom_target in {BloomLevel.ANALYZE, BloomLevel.EVALUATE, BloomLevel.CREATE}:
            if float(mastery_scalar) >= 0.55 and float(strategy_uncertainty) <= 0.35:
                bloom_target = BloomLevel.APPLY
            else:
                bloom_target = BloomLevel.UNDERSTAND
            bloom_stability_decision = {
                **dict(bloom_stability_decision or {}),
                "learning_gate_hold": True,
                "learning_gate_reason": "progress_not_ready",
                "progress_gate": dict(progress_gate),
                "selected_level": str(bloom_target.value),
            }
        # (a) Hot-swap outcome model automatically (reload newest checkpoint)
        self._step += 1
        did_reload = self._reload_outcome_if_new(force=False)

        plan = self.planner.choose_action(
            user_z,
            self.kernel,
            self.action_embed_world,
            tom_mu=None,
            tom_var=None,
            mastery_scalar=mastery_scalar,
        )

        planner_action_id = int(plan.action_id)
        action_id = planner_action_id  # default is planner's suggestion

        # Candidate set kept small & safe
        max_candidates = int(os.environ.get("ZEUS_ACTION_CANDIDATES", "6"))
        candidates = {planner_action_id}
        candidates.add(max(0, planner_action_id - 1))
        candidates.add(min(NUM_WORLD_ACTIONS - 1, planner_action_id + 1))
        while len(candidates) < min(max_candidates, NUM_WORLD_ACTIONS):
            candidates.add(self.rng.randrange(0, NUM_WORLD_ACTIONS))
        cand_list = list(candidates)
        intelligence_mode = str(os.environ.get("ZEUS_INTELLIGENCE_MODE", "primary_learned") or "primary_learned").strip().lower()
        if not intelligence_mode:
            intelligence_mode = "primary_learned"
        learned_ready_checks: List[bool] = []
        if self.outcome is not None:
            learned_ready_checks.append(True)
        if self.gp_policy is not None and self.gp_enabled:
            try:
                learned_ready_checks.append(bool(self.gp_policy.is_ready()))
            except Exception:
                learned_ready_checks.append(True)
        if self.neural_world_model is not None:
            try:
                learned_ready_checks.append(bool(self.neural_world_model.is_ready()))
            except Exception:
                learned_ready_checks.append(True)
        if self.hybrid_controller is not None:
            try:
                learned_ready_checks.append(bool(self.hybrid_controller.is_ready()))
            except Exception:
                learned_ready_checks.append(True)
        learned_policy_ready = bool(any(learned_ready_checks))
        learned_policy_status = {"ready": learned_policy_ready}
        teacher_prior_bias_allowed = (intelligence_mode != "primary_learned") or (not learned_policy_ready)
        teacher_prior_force_allowed = (intelligence_mode != "primary_learned") or (not learned_policy_ready)
        strict_reasoning_final_allowed = (intelligence_mode != "primary_learned") or (not learned_policy_ready)
        action_source = "planner"
        action_source_chain: List[str] = [f"planner:{planner_action_id}"]
        teacher_prior_used = False
        safety_veto_used = False
        hybrid_mode = os.environ.get("THRONGLET_HYBRID_MODE", "primary").strip().lower()
        hybrid_decision: Optional[Dict[str, Any]] = None
        hybrid_overrode = False
        hybrid_train_report: Dict[str, Any] = {}
        neural_world_state_vec: List[float] = []
        neural_world_decision: Dict[str, Any] = {}
        neural_world_train_report: Dict[str, Any] = {}
        bloom_action_gate_decision: Dict[str, Any] = {}
        autonomy_decision = None
        autonomy_gate_info: Dict[str, Any] = {"enabled": False}
        reasoning_policy_decision: Dict[str, Any] = {}
        try:
            rag_rows_for_auto = _tutor_rag_rows(3)
            rag_score_for_auto = _tutor_rag_score(3)
            belief_top = float((self._belief_payload() or {}).get("top_confidence", 0.0) or 0.0)
            reasoning_avg = float((self._reasoning_payload() or {}).get("avg_rule_confidence", 0.0) or 0.0)
            auto_uncertainty = 0.42 if graded is not None else 0.58
            autonomy_decision = self.autonomy_core.decide(
                mode="tutor",
                user_text=student_text,
                metrics={
                    "belief_confidence": belief_top,
                    "reasoning_confidence": reasoning_avg,
                    "rag_score": rag_score_for_auto,
                    "uncertainty": float(auto_uncertainty),
                    "tool_error_rate": float(0.0 if tool_context else 0.0),
                    "quality": float(graded.score if graded and graded.score is not None else 0.58),
                    "focus": float((self.last_focus_report or {}).get("focus_score", 0.0) or 0.0),
                    "reward": float(reward_total),
                    "latency_sec": float(latency_sec or 0.0),
                },
                controls=None,
            )
            autonomy_gate_info = self._autonomy_gate_tutor_candidates(
                cand_list,
                planner_action_id=int(planner_action_id),
                policy=str(getattr(autonomy_decision, "policy", "")),
                action=str(getattr(autonomy_decision, "action", "")),
                pending_assessment=bool(self.pending_spec is not None),
                force_explain=bool(force_explain),
            )
            if autonomy_gate_info.get("enabled"):
                gated = list(autonomy_gate_info.get("allowed") or [])
                hard_forced = bool(autonomy_gate_info.get("hard_forced"))
                if gated and (teacher_prior_bias_allowed or hard_forced):
                    cand_list = gated
                    if hard_forced:
                        safety_veto_used = True
                    elif bool(autonomy_gate_info.get("changed")):
                        teacher_prior_used = True
                forced_id = autonomy_gate_info.get("forced_action_id")
                if forced_id is not None and not force_explain and (teacher_prior_force_allowed or hard_forced):
                    action_id = int(forced_id)
                    action_source = "autonomy_gate"
                    action_source_chain.append(f"autonomy_gate:{action_id}")
                    if hard_forced:
                        safety_veto_used = True
                    else:
                        teacher_prior_used = True
            bloom_action_gate_decision = self._enforce_bloom_action_candidates(
                cand_list,
                bloom_target=bloom_target,
            )
            cand_list = list(bloom_action_gate_decision.get("after") or [])
            if int(action_id) not in set(int(a) for a in cand_list):
                action_id = int(cand_list[0])
                action_source = "bloom_action_gate"
                action_source_chain.append(f"bloom_action_gate:{int(action_id)}")
                teacher_prior_used = True
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "autonomy_gate",
                    {
                        "decision": (
                            {
                                "policy": getattr(autonomy_decision, "policy", ""),
                                "action": getattr(autonomy_decision, "action", ""),
                                "utility": float(getattr(autonomy_decision, "utility", 0.0) or 0.0),
                                "uncertainty": float(getattr(autonomy_decision, "uncertainty", 0.0) or 0.0),
                            }
                            if autonomy_decision is not None
                            else {}
                        ),
                        "gate": dict(autonomy_gate_info or {}),
                    },
                )
                self.cognitive_hub.append_audit(
                    hub_state,
                    "autonomy_gate_applied",
                    data={
                        "changed": bool(autonomy_gate_info.get("changed")),
                        "policy": str(getattr(autonomy_decision, "policy", "")),
                        "action": str(getattr(autonomy_decision, "action", "")),
                    },
                )
        except Exception:
            pass

        try:
            auto_unc = float((autonomy_decision.uncertainty if autonomy_decision is not None else 0.5))
            strategy_uncertainty = max(0.0, min(1.0, 0.65 * float(kt_uncertainty) + 0.35 * float(auto_unc)))
        except Exception:
            strategy_uncertainty = max(0.0, min(1.0, float(strategy_uncertainty)))
        # Re-evaluate progress gate with final blended uncertainty.
        progress_gate = self._concept_progress_gate_status(
            str(concept_id),
            float(mastery_scalar),
            float(strategy_uncertainty),
        )
        progress_repair_mode = bool(
            bool(getattr(self, "bloom_guardrails_enabled", False))
            and (not bool(getattr(self, "bloom_paper_mode", False)))
            and (not force_explain)
            and (not diag_applied)
            and (not bool(progress_gate.get("ready")))
        )
        if progress_repair_mode and bloom_target in {BloomLevel.ANALYZE, BloomLevel.EVALUATE, BloomLevel.CREATE}:
            if teacher_prior_force_allowed or not bool(learned_policy_status.get("ready")):
                if float(mastery_scalar) >= 0.55 and float(strategy_uncertainty) <= 0.35:
                    bloom_target = BloomLevel.APPLY
                else:
                    bloom_target = BloomLevel.UNDERSTAND
                teacher_prior_used = True
                bloom_stability_decision = {
                    **dict(bloom_stability_decision or {}),
                    "learning_gate_hold": True,
                    "learning_gate_reason": "progress_not_ready",
                    "progress_gate": dict(progress_gate),
                    "selected_level": str(bloom_target.value),
                }
            else:
                bloom_stability_decision = {
                    **dict(bloom_stability_decision or {}),
                    "learning_gate_hold": False,
                    "learning_gate_reason": "skipped_primary_learned",
                    "progress_gate": dict(progress_gate),
                    "selected_level": str(getattr(bloom_target, "value", bloom_target)),
                }
        if (not bool(getattr(self, "bloom_paper_mode", False))) and (teacher_prior_bias_allowed or not bool(learned_policy_status.get("ready"))):
            bloom_target, bloom_quota_decision = self._apply_bloom_quota_control(
                proposed_level=bloom_target,
                mastery=float(mastery_scalar),
                progress_gate=dict(progress_gate or {}),
                force_explain=bool(force_explain),
                diag_applied=bool(diag_applied),
            )
            if bool((bloom_quota_decision or {}).get("changed")):
                teacher_prior_used = True
        else:
            bloom_quota_decision = {
                "changed": False,
                "skipped_by_mode": "paper_mode" if bool(getattr(self, "bloom_paper_mode", False)) else str(intelligence_mode),
                "selected_level": str(getattr(bloom_target, "value", bloom_target)),
            }
        if bool(getattr(self, "bloom_sequence_enabled", False)) and bool(getattr(self, "bloom_sequence_strict", False)):
            try:
                strict_bloom, strict_decision = self._apply_bloom_sequence_target(
                    proposed_bloom=bloom_target,
                    concept_id=str(concept_id),
                    bloom_state=bloom_state,
                    mastery=float(mastery_scalar),
                    uncertainty=float(strategy_uncertainty),
                    focus=float(focus_score),
                    concept_state=dict(bloom_concept_state),
                    force_explain=bool(force_explain),
                    diag_applied=bool(diag_applied),
                    stage="strict_reapply",
                )
                if bool((strict_decision or {}).get("applied")):
                    bloom_target = strict_bloom
                    bloom_sequence_decision = {
                        **dict(bloom_sequence_decision or {}),
                        "strict_reapply": dict(strict_decision or {}),
                        "selected_bloom": str(getattr(bloom_target, "value", bloom_target)),
                    }
            except Exception as exc:
                bloom_sequence_decision = {
                    **dict(bloom_sequence_decision or {}),
                    "strict_reapply": {"applied": False, "reason": "error", "error": str(exc)[:160]},
                }
        if self.fixed_bloom_target is not None and not force_explain:
            bloom_target = self.fixed_bloom_target
            bloom_policy_decision = {
                **dict(bloom_policy_decision or {}),
                "forced_by_env": True,
                "forced_target": str(self.fixed_bloom_target.value),
                "selected_level": str(self.fixed_bloom_target.value),
            }
            strategy_bloom_decision = {
                **dict(strategy_bloom_decision or {}),
                "forced_by_env": True,
                "selected_bloom": str(self.fixed_bloom_target.value),
            }
            bloom_stability_decision = {
                **dict(bloom_stability_decision or {}),
                "forced_by_env": True,
                "selected_level": str(self.fixed_bloom_target.value),
            }
            bloom_quota_decision = {
                **dict(bloom_quota_decision or {}),
                "forced_by_env": True,
                "selected_level": str(self.fixed_bloom_target.value),
            }
        try:
            bloom_target, bloom_focus_gate_decision = self._apply_final_bloom_focus_gate(
                bloom_target,
                focus_score,
            )
        except Exception as exc:
            bloom_focus_gate_decision = {
                "enabled": True,
                "applied": False,
                "reason": "error",
                "error": str(exc)[:160],
                "selected_level": str(getattr(bloom_target, "value", bloom_target)),
            }
        # Keep previous-turn credit assignment aligned to final Bloom target.
        self._last_bloom_choice = bloom_target
        self._last_bloom_ctx = (
            float(mastery_scalar),
            int(bloom_state.stuck),
            str(concept_id),
            bloom_prev_level,
            dict(bloom_concept_state),
        )

        # Single reasoning policy interface decides final tutor control intent.
        try:
            rp_dec = self.reasoning_policy.decide_tutor(
                {
                    "uncertainty": float((autonomy_decision.uncertainty if autonomy_decision is not None else 0.5)),
                    "belief_confidence": float(belief_top_live),
                    "belief_contradictions_total": int(belief_contradictions_live),
                    "belief_has_contradiction": bool(belief_has_contradiction_live),
                    "contradiction_severity": float(contradiction_signal_live.get("severity", 0.0) or 0.0),
                    "contradiction_keys": list(contradiction_signal_live.get("keys") or []),
                    "contradictions_total_raw": int(contradiction_signal_live.get("raw_total", 0) or 0),
                    "contradiction_remediation_turns": int(sprint_contra_rem_cur),
                    "autonomy_policy": str((autonomy_decision.policy if autonomy_decision is not None else "")),
                    "autonomy_action": str((autonomy_decision.action if autonomy_decision is not None else "")),
                    "force_explain": bool(force_explain),
                    "pending_assessment": bool(self.pending_spec is not None),
                    "candidate_action_names": [WORLD_ACTIONS[a] for a in cand_list if 0 <= int(a) < len(WORLD_ACTIONS)],
                    "domain_id": str(domain_id),
                    "domain_features": dict(domain_features or {}),
                    "ts": float(time.time()),
                }
            )
            reasoning_policy_decision = {
                "route": str(rp_dec.route),
                "force_action_name": str(rp_dec.force_action_name or ""),
                "preferred_action_names": list(rp_dec.preferred_action_names or []),
                "confidence": float(rp_dec.confidence),
                "uncertainty": float(rp_dec.uncertainty),
                "rationale": list(rp_dec.rationale or []),
                "hard_gate": str((rp_dec.evidence or {}).get("hard_gate") or ""),
            }
            pref_names = set(str(x) for x in (rp_dec.preferred_action_names or []))
            if pref_names and teacher_prior_bias_allowed:
                pref_ids = [i for i in cand_list if WORLD_ACTIONS[i] in pref_names]
                if len(pref_ids) >= 1:
                    cand_list = pref_ids
                    teacher_prior_used = True
            force_name = str(rp_dec.force_action_name or "").strip()
            if force_name and force_name in WORLD_ACTIONS and not force_explain and teacher_prior_force_allowed:
                action_id = int(WORLD_ACTIONS.index(force_name))
                action_source = "reasoning_policy"
                action_source_chain.append(f"reasoning_policy:{action_id}")
                teacher_prior_used = True
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "reasoning_policy",
                    self.reasoning_policy.payload(),
                )
                self.cognitive_hub.append_audit(
                    hub_state,
                    "reasoning_policy_tutor_decision",
                    data={"force": force_name, "pref_count": len(pref_names)},
                )
        except Exception:
            pass

        try:
            if getattr(self, "tutor_strategy", None) is not None and cand_list:
                strategy_action_decision = self.tutor_strategy.decide_action(
                    candidate_actions=[WORLD_ACTIONS[a] for a in cand_list if 0 <= int(a) < len(WORLD_ACTIONS)],
                    current_action=str(WORLD_ACTIONS[int(max(0, min(NUM_WORLD_ACTIONS - 1, action_id)))]),
                    bloom_target=str(getattr(bloom_target, "value", bloom_target) or ""),
                    uncertainty=float(strategy_uncertainty),
                    pending_assessment=bool(self.pending_spec is not None),
                    force_explain=bool(force_explain),
                    mastery=float(mastery_scalar),
                    focus=float(focus_score),
                    concept_id=str(concept_id),
                    step_in_episode=int(getattr(self.env, "step_in_episode", 0) or 0),
                    student_text=str(student_text),
                    session_mix_counts=dict(sprint_mix_counts or {}),
                    session_mix_targets=dict(sprint_mix_targets or {}),
                    lecture_block=bool(sprint_lecture_block),
                    domain_id=str(domain_id),
                    domain_features=dict(domain_features or {}),
                )
                pref_names = [str(x).strip().upper() for x in (strategy_action_decision.get("preferred_actions") or []) if str(x).strip()]
                if pref_names and teacher_prior_bias_allowed:
                    pref_ids = [i for i in cand_list if WORLD_ACTIONS[i] in pref_names]
                    rest_ids = [i for i in cand_list if i not in set(pref_ids)]
                    cand_list = pref_ids + rest_ids
                    teacher_prior_used = True
                selected_name = str(strategy_action_decision.get("selected_action") or "").strip().upper()
                strategy_conf = float(strategy_action_decision.get("confidence") or 0.0)
                if (
                    selected_name
                    and selected_name in WORLD_ACTIONS
                    and strategy_conf >= 0.60
                    and not force_explain
                    and teacher_prior_force_allowed
                ):
                    action_id = int(WORLD_ACTIONS.index(selected_name))
                    action_source = "tutor_strategy"
                    action_source_chain.append(f"tutor_strategy:{action_id}")
                    teacher_prior_used = True
            if hub_state is not None and getattr(self, "tutor_strategy", None) is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "outer_tutor_strategy",
                    {
                        "state": self.tutor_strategy.payload(),
                        "bloom_decision": dict(strategy_bloom_decision or {}),
                        "action_decision": dict(strategy_action_decision or {}),
                        "assessment_decision": dict(strategy_assessment_decision or {}),
                    },
                )
        except Exception:
            pass

        # (b) Outcome-model rerank (if available)
        util = None
        if self.outcome is not None:
            try:
                x_vec = self._build_outcome_features(mastery_scalar=mastery_scalar, bloom_target=bloom_target)
                util = self.outcome.score_actions(x_vec, cand_list)  # {action_id: utility}
                if isinstance(util, dict) and util:
                    best_action_id = max(util.items(), key=lambda kv: float(kv[1]))[0]
                    if int(action_id) != int(best_action_id):
                        action_source = "outcome_model"
                        action_source_chain.append(f"outcome_model:{int(best_action_id)}")
                    action_id = int(best_action_id)
            except Exception:
                util = None
                action_id = planner_action_id

        # (b.1) Imagination rerank (optional, env-gated)
        imag_choice = None
        imag_utility = None
        imag_uncertainty = None
        imag_topk = []
        if self.imagination and self.imagination.is_ready() and not force_explain:
            try:
                state_vec, state_meta = build_state_vector(self, concept_id)
                cand_actions = [WORLD_ACTIONS[aid] for aid in cand_list]
                ranked = self.imagination.rank_actions(
                    state_vec,
                    cand_actions,
                    horizon=int(os.environ.get("THRONGLET_IMAG_HORIZON", "2")),
                )
                if ranked:
                    top_action, top_util, diag = ranked[0]
                    base_util = None
                    for a, u, _d in ranked:
                        if a == WORLD_ACTIONS[action_id]:
                            base_util = u
                            break
                    adv = float(top_util) - float(base_util or 0.0)
                    min_adv = float(os.environ.get("THRONGLET_IMAG_MIN_ADV", "0.01"))
                    if adv >= min_adv:
                        action_id = WORLD_ACTIONS.index(top_action)
                    imag_choice = top_action
                    imag_utility = float(top_util)
                    imag_uncertainty = float(diag.get("uncertainty", 0.0)) if isinstance(diag, dict) else None
                    imag_topk = [(a, float(u)) for a, u, _d in ranked[:3]]
                    if (
                        imag_uncertainty is not None
                        and imag_uncertainty >= 0.7
                        and "ASK_CHECKPOINT_QUIZ" in WORLD_ACTIONS
                        and self.pending_spec is None
                    ):
                        action_id = WORLD_ACTIONS.index("ASK_CHECKPOINT_QUIZ")
                self.last_imagination_diag = {
                    "state_meta": state_meta,
                    "topk": imag_topk,
                    "choice": imag_choice,
                    "utility": imag_utility,
                    "uncertainty": imag_uncertainty,
                }
            except Exception:
                pass

        # (b.2) Neural world-model rerank (predictive brain with ensemble uncertainty)
        if self.neural_world_model is not None and cand_list and not force_explain:
            try:
                last_action_name = str(self.recent_turns[-1].action_name) if self.recent_turns else ""
                confusion_flag_live = bool(is_confusion(student_text))
                fatigue_flag_live = bool((self.last_focus_report or {}).get("need_break")) if isinstance(self.last_focus_report, dict) else False
                neural_world_state_vec = self._build_neural_world_state(
                    concept_id=str(concept_id),
                    mastery=float(mastery_scalar),
                    uncertainty=float(strategy_uncertainty),
                    focus_score=float(focus_score),
                    confusion_flag=bool(confusion_flag_live),
                    fatigue_flag=bool(fatigue_flag_live),
                    contradiction_total=int(belief_contradictions_live),
                    contradiction_flag=bool(belief_has_contradiction_live),
                    pending_assessment=bool(self.pending_spec is not None),
                    bloom_target=bloom_target,
                    last_action_name=str(last_action_name),
                )
                nwm_scores = self.neural_world_model.score_actions(neural_world_state_vec, cand_list)
                if nwm_scores:
                    base_action_id = int(action_id)
                    ranked_nwm = sorted(
                        nwm_scores.items(),
                        key=lambda kv: float((kv[1] or {}).get("utility", 0.0)),
                        reverse=True,
                    )
                    top_aid, top_row = ranked_nwm[0]
                    top_unc = float((top_row or {}).get("uncertainty", 1.0) or 1.0)
                    top_util = float((top_row or {}).get("utility", 0.0) or 0.0)
                    cur_util = float((nwm_scores.get(int(base_action_id)) or {}).get("utility", top_util) or top_util)
                    adv = float(top_util - cur_util)
                    mode = str(os.environ.get("THRONGLET_NEURAL_WORLD_MODE", "advisory") or "advisory").strip().lower()
                    unc_max = float(os.environ.get("THRONGLET_NEURAL_WORLD_UNC_MAX", "0.40") or 0.40)
                    min_adv = float(os.environ.get("THRONGLET_NEURAL_WORLD_MIN_ADV", "0.02") or 0.02)
                    ready = bool(self.neural_world_model.is_ready())
                    applied = False
                    reason = "no_override"
                    if mode == "primary":
                        if ready and top_unc <= unc_max:
                            if int(action_id) != int(top_aid):
                                applied = True
                            action_id = int(top_aid)
                            if applied:
                                action_source = "neural_world_model"
                                action_source_chain.append(f"neural_world_model:{int(top_aid)}")
                            reason = "primary_ready_low_unc"
                        elif not ready:
                            reason = "cold_start"
                        else:
                            reason = "uncertainty_high"
                    else:
                        if ready and top_unc <= unc_max and adv >= min_adv:
                            if int(action_id) != int(top_aid):
                                applied = True
                            action_id = int(top_aid)
                            if applied:
                                action_source = "neural_world_model"
                                action_source_chain.append(f"neural_world_model:{int(top_aid)}")
                            reason = "advisory_positive_advantage"
                        elif not ready:
                            reason = "cold_start"
                        elif top_unc > unc_max:
                            reason = "uncertainty_high"
                        else:
                            reason = "advantage_too_small"
                    neural_world_decision = {
                        "mode": str(mode),
                        "ready": bool(ready),
                        "applied": bool(applied),
                        "reason": str(reason),
                        "top_action_id": int(top_aid),
                        "top_action_name": str(WORLD_ACTIONS[int(top_aid)]),
                        "top_utility": float(top_util),
                        "top_uncertainty": float(top_unc),
                        "current_action_id": int(base_action_id),
                        "current_utility": float(cur_util),
                        "advantage": float(adv),
                        "final_action_id": int(action_id),
                        "final_action_name": str(WORLD_ACTIONS[int(action_id)]),
                        "candidate_count": int(len(nwm_scores)),
                        "topk": [
                            {
                                "action_id": int(aid),
                                "action_name": str(WORLD_ACTIONS[int(aid)]),
                                "utility": float((row or {}).get("utility", 0.0) or 0.0),
                                "uncertainty": float((row or {}).get("uncertainty", 0.0) or 0.0),
                            }
                            for aid, row in ranked_nwm[:3]
                        ],
                    }
                    if hub_state is not None:
                        self.cognitive_hub.write_module_structured(
                            hub_state,
                            "neural_world_model",
                            {
                                "decision": dict(neural_world_decision or {}),
                                "stats": self.neural_world_model.payload(),
                            },
                        )
                        self.cognitive_hub.append_audit(
                            hub_state,
                            "neural_world_model_decision",
                            data={
                                "applied": bool(applied),
                                "reason": str(reason),
                                "top_action_id": int(top_aid),
                                "mode": str(mode),
                            },
                        )
            except Exception:
                pass

        # (b) Safe exploration: ONLY explore inside the candidate set
        # Disable exploration if we are mid-assessment (avoid randomizing assessment flow)
        explored = False
        if force_explain:
            explored = False
        elif self._diag_no_explore_steps > 0:
            self._diag_no_explore_steps -= 1
        elif self.pending_spec is None and self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            explored = True
            if isinstance(util, dict) and util:
                top = sorted(util.items(), key=lambda kv: float(kv[1]), reverse=True)[: min(3, len(util))]
                action_id = int(self.rng.choice([aid for aid, _ in top]))
            else:
                action_id = int(self.rng.choice(cand_list))
            action_source = "exploration"
            action_source_chain.append(f"exploration:{int(action_id)}")

        if self.gp_policy is not None and gp_action_active and not force_explain:
            try:
                probe_turn_gate = (
                    int(step_now) >= int(self.gp_probe_min_step)
                    and (int(step_now) - int(getattr(self, "_last_gp_probe_step", -10_000)))
                    >= int(self.gp_probe_cooldown_steps)
                )
                probe_points_gate = int(gp_activation_status.get("bloom_points", 0) or 0) >= int(self.gp_probe_min_points)
                if (
                    self.gp_probe_enabled
                    and probe_turn_gate
                    and probe_points_gate
                    and self.gp_policy.should_probe(list(BloomLevel), ctx_vec, self.gp_probe_std)
                    and self.pending_spec is None
                ):
                    action_id = WORLD_ACTIONS.index("ASK_CHECKPOINT_QUIZ")
                    probe_triggered = True
                    self._last_gp_probe_step = int(step_now)
                    action_source = "gp_policy_probe"
                    action_source_chain.append(f"gp_policy_probe:{int(action_id)}")
                else:
                    mode = "thompson" if self.gp_thompson else "ucb"
                    action_id = self.gp_policy.select_action(
                        cand_list,
                        ctx_vec,
                        bloom_target,
                        profile_id=profile_id,
                        mode=mode,
                        ucb_beta=self.gp_ucb_beta,
                    )
                    action_source = "gp_policy"
                    action_source_chain.append(f"gp_policy:{int(action_id)}")
                explored = False
            except Exception:
                pass

        # Hybrid NN+Gaussian controller can act as the final learned policy layer.
        if self.hybrid_controller is not None and not force_explain:
            try:
                hybrid_suppressed_by_gp = bool(self.gp_hybrid_respect_gp and str(action_source).startswith("gp_policy"))
                hd = self.hybrid_controller.select_action(
                    hybrid_state_vec,
                    cand_list,
                    epsilon=float(os.environ.get("THRONGLET_HYBRID_EPSILON", "0.04")),
                    ucb_beta=float(os.environ.get("THRONGLET_HYBRID_UCB_BETA", "0.35")),
                )
                hybrid_decision = {
                    "suggested_action_id": int(hd.action_id),
                    "suggested_action_name": str(WORLD_ACTIONS[int(hd.action_id)]),
                    "uncertainty": float(hd.uncertainty),
                    "policy_confidence": float(hd.policy_confidence),
                    "mode": str(hybrid_mode),
                    "suppressed_by_gp": bool(hybrid_suppressed_by_gp),
                }
                if hybrid_mode == "primary" and (not hybrid_suppressed_by_gp):
                    if int(action_id) != int(hd.action_id):
                        hybrid_overrode = True
                    action_id = int(hd.action_id)
                    action_source = "hybrid_controller"
                    action_source_chain.append(f"hybrid_controller:{int(action_id)}")
                else:
                    adv_thresh = float(os.environ.get("THRONGLET_HYBRID_ADVISORY_UNC_MAX", "0.40"))
                    if (not hybrid_suppressed_by_gp) and float(hd.uncertainty) <= adv_thresh:
                        if int(action_id) != int(hd.action_id):
                            hybrid_overrode = True
                        action_id = int(hd.action_id)
                        action_source = "hybrid_controller"
                        action_source_chain.append(f"hybrid_controller:{int(action_id)}")
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "hybrid_controller",
                        {
                            "decision": dict(hybrid_decision),
                            "overrode": bool(hybrid_overrode),
                            "stats": self.hybrid_controller.payload(),
                        },
                    )
                    self.cognitive_hub.append_audit(
                        hub_state,
                        "hybrid_controller_decision",
                        data={"overrode": bool(hybrid_overrode), "mode": str(hybrid_mode), "action_id": int(action_id)},
                    )
            except Exception:
                pass

        # Final autonomy gate enforcement: keep selected action inside gated candidates
        # unless explicit explain mode is forced.
        if autonomy_gate_info.get("enabled") and cand_list and not force_explain and (
            teacher_prior_bias_allowed or bool(autonomy_gate_info.get("hard_forced"))
        ):
            if int(action_id) not in set(int(a) for a in cand_list):
                action_id = int(cand_list[0])
                autonomy_gate_info["post_gate_override"] = True
                action_source = "autonomy_gate_post"
                action_source_chain.append(f"autonomy_gate_post:{int(action_id)}")
                if bool(autonomy_gate_info.get("hard_forced")):
                    safety_veto_used = True
                else:
                    teacher_prior_used = True
            else:
                autonomy_gate_info["post_gate_override"] = False

        if force_explain:
            action_id = WORLD_ACTIONS.index("EXPLAIN_SIMPLE")
            explored = False
            action_source = "force_explain"
            action_source_chain.append(f"force_explain:{int(action_id)}")

        # Strict final authority: reasoning policy selects the final tutor action.
        if (
            getattr(self, "reasoning_policy", None) is not None
            and strict_reasoning_final_allowed
            and os.environ.get("ZEUS_REASONING_POLICY_STRICT", "1") == "1"
        ):
            try:
                current_name = WORLD_ACTIONS[int(max(0, min(NUM_WORLD_ACTIONS - 1, action_id)))]
                unc_final = 0.5
                if autonomy_decision is not None:
                    unc_final = float(getattr(autonomy_decision, "uncertainty", 0.5) or 0.5)
                elif hybrid_decision is not None:
                    unc_final = float((hybrid_decision or {}).get("uncertainty") or 0.5)
                rp_final = self.reasoning_policy.select_tutor_action(
                    {
                        "uncertainty": float(unc_final),
                        "force_explain": bool(force_explain),
                        "pending_assessment": bool(self.pending_spec is not None),
                        "candidate_action_names": [WORLD_ACTIONS[a] for a in cand_list if 0 <= int(a) < len(WORLD_ACTIONS)],
                        "recent_action_names": [
                            str(getattr(t, "action_name", "") or "")
                            for t in (self.recent_turns[-6:] if hasattr(self, "recent_turns") else [])
                        ],
                        "current_action_name": str(current_name),
                        "reasoning_confidence": float(reasoning_avg_live),
                        "belief_confidence": float(belief_top_live),
                        "belief_contradictions_total": int(belief_contradictions_live),
                        "belief_has_contradiction": bool(belief_has_contradiction_live),
                        "contradiction_severity": float(contradiction_signal_live.get("severity", 0.0) or 0.0),
                        "contradiction_keys": list(contradiction_signal_live.get("keys") or []),
                        "contradictions_total_raw": int(contradiction_signal_live.get("raw_total", 0) or 0),
                        "contradiction_remediation_turns": int(sprint_contra_rem_cur),
                        "proof_confidence": float(reasoning_avg_live),
                        "solver_timeout": False,
                        "solver_unknown": False,
                        "solver_unsat": False,
                        "query_type": (
                            str(self.reasoning_core.classify_query(student_text))
                            if getattr(self, "reasoning_core", None) is not None
                            else ""
                        ),
                        "rag_score": float(rag_score_live),
                        "autonomy_policy": str((autonomy_decision.policy if autonomy_decision is not None else "")),
                        "autonomy_action": str((autonomy_decision.action if autonomy_decision is not None else "")),
                        "domain_id": str(domain_id),
                        "concept_id": str(concept_id),
                        "domain_features": dict(domain_features or {}),
                        "ts": float(time.time()),
                    }
                )
                final_name = str(rp_final.force_action_name or "").strip()
                if final_name and final_name in WORLD_ACTIONS:
                    action_id = int(WORLD_ACTIONS.index(final_name))
                    action_source = "reasoning_policy_strict"
                    action_source_chain.append(f"reasoning_policy_strict:{int(action_id)}")
                    teacher_prior_used = True
                reasoning_policy_decision = {
                    **dict(reasoning_policy_decision or {}),
                    "strict_applied": True,
                    "strict_final_action_name": final_name,
                    "strict_confidence": float(rp_final.confidence),
                    "strict_uncertainty": float(rp_final.uncertainty),
                    "strict_rationale": list(rp_final.rationale or []),
                    "strict_evidence": dict(rp_final.evidence or {}),
                }
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(hub_state, "reasoning_policy", self.reasoning_policy.payload())
                    self.cognitive_hub.append_audit(
                        hub_state,
                        "reasoning_policy_strict_final",
                        data={"final_action_name": final_name, "uncertainty": float(rp_final.uncertainty)},
                    )
            except Exception:
                pass

        action_id = int(max(0, min(NUM_WORLD_ACTIONS - 1, action_id)))
        action_name = WORLD_ACTIONS[action_id]
        hard_gate_name_live = str((reasoning_policy_decision or {}).get("hard_gate") or "").strip().lower()
        try:
            strict_ev = dict((reasoning_policy_decision or {}).get("strict_evidence") or {})
            hard_gate_name = str(strict_ev.get("hard_gate") or hard_gate_name_live).strip().lower()
            hard_gate_name_live = str(hard_gate_name or hard_gate_name_live)
            if hard_gate_name and self._sprint_bucket(action_name) == "explain":
                candidate_names = [WORLD_ACTIONS[a] for a in cand_list if 0 <= int(a) < len(WORLD_ACTIONS)]
                for pref in ("ASK_CHECKPOINT_QUIZ", "REVIEW_PREREQ", "SOCRATIC_QUESTION", "GIVE_HINT"):
                    if pref in candidate_names:
                        action_name = str(pref)
                        action_id = int(WORLD_ACTIONS.index(pref))
                        action_source = "reasoning_hard_gate"
                        action_source_chain.append(f"reasoning_hard_gate:{int(action_id)}")
                        safety_veto_used = True
                        break
        except Exception:
            pass
        if (
            progress_repair_mode
            and self.pending_spec is None
            and not force_explain
            and (teacher_prior_force_allowed or not bool(learned_policy_status.get("ready")))
        ):
            if self._sprint_bucket(action_name) == "explain":
                candidate_names = [WORLD_ACTIONS[a] for a in cand_list if 0 <= int(a) < len(WORLD_ACTIONS)]
                for pref in (
                    "ASK_CHECKPOINT_QUIZ",
                    "SOCRATIC_QUESTION",
                    "GIVE_HINT",
                    "REVIEW_PREREQ",
                    "SPACED_RECALL",
                    "ASK_STUDENT_TO_TEACH_BACK",
                ):
                    if pref in candidate_names:
                        action_name = str(pref)
                        action_id = int(WORLD_ACTIONS.index(pref))
                        action_source = "progress_repair"
                        action_source_chain.append(f"progress_repair:{int(action_id)}")
                        teacher_prior_used = True
                        strategy_action_decision = {
                            **dict(strategy_action_decision or {}),
                            "learning_repair_forced": True,
                            "learning_repair_reason": "progress_not_ready",
                            "progress_gate": dict(progress_gate or {}),
                            "selected_action": str(action_name),
                        }
                        break
        selected_technique = str((strategy_action_decision or {}).get("selected_technique") or "").strip().lower()
        technique_instruction = str((strategy_action_decision or {}).get("technique_instruction") or "").strip()
        technique_stage = str((strategy_action_decision or {}).get("stage") or "").strip().lower()
        technique_spacing_due = bool((strategy_action_decision or {}).get("spacing_due") or False)
        try:
            if getattr(self, "tutor_strategy", None) is not None:
                selected_technique = str(
                    self.tutor_strategy.action_to_technique(
                        action_name,
                        fallback=(selected_technique or "retrieval_practice"),
                    )
                ).strip().lower()
                if not technique_instruction:
                    hints = getattr(self.tutor_strategy, "TECHNIQUE_HINTS", {}) or {}
                    technique_instruction = str(hints.get(selected_technique) or "").strip()
        except Exception:
            pass
        if selected_technique:
            strategy_action_decision = {
                **dict(strategy_action_decision or {}),
                "selected_technique": str(selected_technique),
                "technique_instruction": str(technique_instruction),
                "stage": str(technique_stage),
                "spacing_due": bool(technique_spacing_due),
            }
        try:
            if getattr(self, "tutor_strategy", None) is not None:
                fatigue_now = bool((self.last_focus_report or {}).get("need_break")) if isinstance(self.last_focus_report, dict) else False
                strategy_assessment_decision = self.tutor_strategy.decide_assessment(
                    concept_id=str(concept_id),
                    bloom_target=str(getattr(bloom_target, "value", bloom_target) or ""),
                    mastery=float(mastery_scalar),
                    focus=float(focus_score),
                    uncertainty=float(strategy_uncertainty),
                    step_in_episode=int(getattr(self.env, "step_in_episode", 0) or 0),
                    pending_assessment=bool(self.pending_spec is not None),
                    force_explain=bool(force_explain),
                    fatigue=bool(fatigue_now),
                    recent_scores=[float(x) for x in recent_scores if isinstance(x, (int, float))],
                    sprint={
                        "enabled": bool(self.sprint_enabled),
                        "phase": str(sprint_phase),
                        "phase_concept": str(sprint_phase_concept),
                        "fail_streak": int(sprint_fail_cur),
                        "recall_streak": int(sprint_recall_cur),
                        "checkpoint_pass_streak": int(sprint_checkpoint_pass_cur),
                        "last_retrieval_check_ts": float(sprint_state_live.get("last_retrieval_check_ts") or 0.0),
                        "now_ts": float(time.time()),
                        "cadence_min_low": float(self.sprint_cadence_min_low),
                        "cadence_min_high": float(self.sprint_cadence_min_high),
                    },
                    domain_id=str(domain_id),
                    domain_features=dict(domain_features or {}),
                )
                if (
                    bool((strategy_assessment_decision or {}).get("should_assess"))
                    and self.pending_spec is None
                    and (not auto_assessment_cooldown_active)
                ):
                    rec_name = str((strategy_assessment_decision or {}).get("recommended_action") or "").strip().upper()
                    if rec_name not in WORLD_ACTIONS:
                        rec_name = "ASK_CHECKPOINT_QUIZ" if "ASK_CHECKPOINT_QUIZ" in WORLD_ACTIONS else ""
                    if rec_name in WORLD_ACTIONS:
                        action_id = int(WORLD_ACTIONS.index(rec_name))
                        action_name = WORLD_ACTIONS[action_id]
                        selected_technique = str(
                            self.tutor_strategy.action_to_technique(
                                action_name,
                                fallback=(selected_technique or "retrieval_practice"),
                            )
                        ).strip().lower()
                        if not technique_instruction:
                            hints = getattr(self.tutor_strategy, "TECHNIQUE_HINTS", {}) or {}
                            technique_instruction = str(hints.get(selected_technique) or "").strip()
                        strategy_action_decision = {
                            **dict(strategy_action_decision or {}),
                            "selected_action": str(action_name),
                            "selected_technique": str(selected_technique),
                            "technique_instruction": str(technique_instruction),
                            "assessment_forced": True,
                            "assessment_reason": str((strategy_assessment_decision or {}).get("reason") or ""),
                            "assessment_type": str((strategy_assessment_decision or {}).get("assessment_type") or ""),
                            "assessment_load": str((strategy_assessment_decision or {}).get("cognitive_load") or ""),
                        }
        except Exception:
            pass
        if bool(self.sprint_enabled) and not force_explain:
            phase_live = str((getattr(self, "_sprint_state", {}) or {}).get("phase") or sprint_phase).strip().lower()
            phase_concept_live = str((getattr(self, "_sprint_state", {}) or {}).get("phase_concept") or sprint_phase_concept).strip()
            if phase_concept_live and phase_concept_live != str(concept_id):
                phase_live = ""
            forced_name = ""
            if phase_live == "diagnose":
                forced_name = "REVIEW_PREREQ" if "REVIEW_PREREQ" in WORLD_ACTIONS else "SOCRATIC_QUESTION"
                sprint_phase_applied = "diagnose"
            elif phase_live == "fix":
                if "GIVE_HINT" in WORLD_ACTIONS:
                    forced_name = "GIVE_HINT"
                elif "EXPLAIN_ANALOGY" in WORLD_ACTIONS:
                    forced_name = "EXPLAIN_ANALOGY"
                else:
                    forced_name = "EXPLAIN_SIMPLE"
                sprint_phase_applied = "fix"
            elif phase_live == "retest":
                forced_name = "ASK_CHECKPOINT_QUIZ" if "ASK_CHECKPOINT_QUIZ" in WORLD_ACTIONS else ""
                sprint_phase_applied = "retest"
            if forced_name and forced_name in WORLD_ACTIONS:
                action_id = int(WORLD_ACTIONS.index(forced_name))
                action_name = WORLD_ACTIONS[action_id]
                selected_technique = str(
                    self.tutor_strategy.action_to_technique(
                        action_name,
                        fallback=(selected_technique or "retrieval_practice"),
                    )
                ).strip().lower() if getattr(self, "tutor_strategy", None) is not None else str(selected_technique)
                strategy_action_decision = {
                    **dict(strategy_action_decision or {}),
                    "selected_action": str(action_name),
                    "selected_technique": str(selected_technique),
                    "sprint_phase_forced": str(sprint_phase_applied),
                }
                if sprint_phase_applied == "retest":
                    strategy_assessment_decision = {
                        **dict(strategy_assessment_decision or {}),
                        "should_assess": True,
                        "recommended_action": "ASK_CHECKPOINT_QUIZ",
                        "assessment_type": "retrieval_checkpoint",
                        "reason": "sprint_retest_phase",
                    }
        final_bloom_action_gate = self._enforce_bloom_action_candidates(
            cand_list,
            bloom_target=bloom_target,
        )
        cand_list = list(final_bloom_action_gate.get("after") or [])
        if int(action_id) not in set(int(a) for a in cand_list):
            action_id = int(cand_list[0])
            action_name = WORLD_ACTIONS[int(action_id)]
            action_source = "bloom_action_gate_final"
            action_source_chain.append(f"bloom_action_gate_final:{int(action_id)}")
            teacher_prior_used = True
        bloom_action_gate_decision = {
            **dict(bloom_action_gate_decision or {}),
            "final": dict(final_bloom_action_gate or {}),
        }
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "planner",
                    {
                        "planner_action_id": int(planner_action_id),
                        "selected_action_id": int(action_id),
                        "selected_action_name": str(action_name),
                        "candidate_count": len(cand_list),
                        "explored": bool(explored),
                        "probe_triggered": bool(probe_triggered),
                        "bloom_target": str(bloom_target.value),
                        "bloom_quota": dict(bloom_quota_decision or {}),
                        "strategy_uncertainty": float(strategy_uncertainty),
                        "selected_technique": str(selected_technique),
                        "technique_stage": str(technique_stage),
                        "technique_spacing_due": bool(technique_spacing_due),
                        "strategy_assessment": dict(strategy_assessment_decision or {}),
                        "strategy_assessment_type": str((strategy_assessment_decision or {}).get("assessment_type") or ""),
                        "strategy_assessment_load": str((strategy_assessment_decision or {}).get("cognitive_load") or ""),
                        "sprint_enabled": bool(self.sprint_enabled),
                        "sprint_phase": str((getattr(self, "_sprint_state", {}) or {}).get("phase") or ""),
                        "sprint_phase_applied": str(sprint_phase_applied or ""),
                        "sprint_mix_mode": str(self.sprint_mix_mode),
                        "sprint_mix_counts": dict((getattr(self, "_sprint_state", {}) or {}).get("mix_counts") or {}),
                        "hybrid_overrode": bool(hybrid_overrode),
                        "hybrid_suggested_action_id": (
                            int((hybrid_decision or {}).get("suggested_action_id"))
                            if hybrid_decision and (hybrid_decision.get("suggested_action_id") is not None)
                            else None
                        ),
                    },
                )
        except Exception:
            pass
        god_hand_decision: Dict[str, Any] = {}
        try:
            god_hand_decision = self._god_hand_shadow_decision(
                hub_state=hub_state,
                student_text=student_text,
                semantic_intent=dict(semantic_intent or {}),
                concept_id=str(concept_id),
                kg_ctx=kg_ctx,
                domain_id=str(domain_id),
                bloom_state=bloom_state,
                bloom_target=bloom_target,
                cand_list=list(cand_list),
                action_id=int(action_id),
                action_name=str(action_name),
                planner_action_id=int(planner_action_id),
                profile_id=profile_id,
                ctx_vec=ctx_vec,
                mastery_scalar=float(mastery_scalar),
                focus_score=float(focus_score),
                strategy_uncertainty=float(strategy_uncertainty),
                rag_score_live=float(rag_score_live),
                contradiction_signal_live=dict(contradiction_signal_live or {}),
                belief_top_live=float(belief_top_live),
                reasoning_avg_live=float(reasoning_avg_live),
                force_explain=bool(force_explain),
                latency_sec=float(latency_sec or 0.0),
                progress_gate=dict(progress_gate or {}),
                progress_repair_mode=bool(progress_repair_mode),
                autonomy_gate_info=dict(autonomy_gate_info or {}),
                reasoning_policy_decision=dict(reasoning_policy_decision or {}),
                strategy_action_decision=dict(strategy_action_decision or {}),
                strategy_bloom_decision=dict(strategy_bloom_decision or {}),
                bloom_policy_decision=dict(bloom_policy_decision or {}),
                hybrid_decision=(dict(hybrid_decision) if hybrid_decision is not None else None),
                neural_world_decision=dict(neural_world_decision or {}),
                kt_state_live=(dict(kt_state_live) if isinstance(kt_state_live, dict) else None),
                step_now=int(step_now),
                prereq_gap_prob=float(prereq_gap_prob),
                prereq_count=float(prereq_count),
                evidence_count=float(evidence_count),
                concept_depth=float(concept_depth),
                selected_technique=str(selected_technique),
                technique_stage=str(technique_stage),
                technique_spacing_due=bool(technique_spacing_due),
            ) or {}
        except Exception:
            god_hand_decision = {}
        self._bloom_history.append(bloom_target.value)
        self._bloom_history = self._bloom_history[-int(self._bloom_history_max):]
        try:
            a_vec = self.action_embed_world(
                torch.tensor([action_id], device=self.device, dtype=torch.long)
            ).view(-1).detach()
            self._world_last_z = user_z.detach().view(-1)
            self._world_last_a = a_vec
        except Exception:
            self._world_last_z = user_z.detach().view(-1)
            self._world_last_a = None
        knobs = self.cerebellum.sample_knobs()
        self._last_knobs = knobs
        style_hint = self.cerebellum.to_prompt_hints(knobs)

        info_gain = 0.0
        try:
            if hasattr(self.env, "set_pending_bloom_target"):
                self.env.set_pending_bloom_target(
                    bloom_target,
                    profile_id=profile_id,
                    concept_id=concept_id,
                )
        except Exception:
            pass
        intent_seed = self.env.apply_tutor_action_intent(action_id, planner_action_id=plan.action_id, info_gain=info_gain)
        if (off_topic_direct or same_concept_followup_anchored) and isinstance(intent_seed, dict):
            try:
                intent_seed["concept_title"] = str(getattr(kg_ctx, "concept_title", "") or intent_seed.get("concept_title") or concept_id)
                env_state_live = dict(intent_seed.get("env_state") or {})
                env_state_live["off_topic_direct"] = bool(off_topic_direct)
                env_state_live["same_concept_followup_anchored"] = bool(same_concept_followup_anchored)
                intent_seed["env_state"] = env_state_live
            except Exception:
                pass
        intent = self.intent_builder.build(
            action_id=action_id,
            action_name=action_name,
            concept_id=intent_seed["concept_id"],
            concept_title=intent_seed["concept_title"],
            bloom_target=bloom_target,
            kg=kg_ctx,
            student_profile=self.profile,
            env_state=intent_seed.get("env_state", {}),
        )

        spec = intent.get("assessment_spec")
        # If we already graded this turn, do not immediately arm another assessment
        # unless the learner explicitly asks for one.
        auto_assessment_blocked_this_turn = bool(
            (graded is not None and (not explicit_assessment_request))
            or auto_assessment_cooldown_active
        )
        if passed_assessment_advance_this_turn and (not explicit_assessment_request):
            spec = None
            if isinstance(intent, dict):
                intent["is_assessment"] = False
                intent["assessment_spec"] = None
        if force_explain:
            spec = None
            if isinstance(intent, dict):
                intent["is_assessment"] = False
                intent["assessment_spec"] = None
        elif (not correct_answer_ack) and (not auto_assessment_blocked_this_turn) and (
            intent.get("is_assessment")
            or probe_triggered
            or bool((strategy_assessment_decision or {}).get("should_assess"))
        ):
            if self.pending_spec is not None:
                spec = self.pending_spec
            else:
                spec = self.assessment_factory.make_spec(concept_id, bloom_target, kg_ctx)
                self.pending_spec = spec
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "intent",
                    {
                        "intent": str(getattr(intent.get("intent"), "value", intent.get("intent"))),
                        "is_assessment": bool(intent.get("is_assessment") or False),
                        "has_assessment_spec": bool(spec is not None),
                        "concept_id": str(concept_id),
                    },
                )
        except Exception:
            pass
        native_reasoning_payload: Dict[str, Any] = {}
        native_shadow_action = ""
        native_shadow_reason = ""
        native_shadow_recorded = False
        native_reasoning_delta_quality = 0.0
        try:
            tutor_control_decision = self.reasoning_core.decide_control(
                mode="tutor",
                user_text=student_text,
                context={
                    "uncertainty": float(strategy_uncertainty),
                    "reasoning_confidence": float(reasoning_avg_live),
                    "belief_confidence": float(belief_top_live),
                    "rag_score": float(rag_score_live),
                    "domain_id": str(domain_id),
                    "current_action_name": str(action_name),
                    "candidate_action_names": [WORLD_ACTIONS[a] for a in cand_list if 0 <= int(a) < len(WORLD_ACTIONS)],
                    "action_name": str(action_name),
                    "concept_title": str(intent_seed.get("concept_title") or concept_id),
                    "canonical_definition": str(getattr(kg_ctx, "canonical_definition", "") or ""),
                    "key_claims": list(getattr(kg_ctx, "key_claims", []) or []),
                    "pending_assessment": bool((self.pending_spec is not None) or (spec is not None)),
                },
            )
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "native_reasoning_decision",
                    dict(tutor_control_decision or {}),
                )
            if self.native_reasoning_v2:
                native_reasoning_payload = self._native_reasoning_v2_payload(tutor_control_decision)
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "native_reasoning",
                        dict(native_reasoning_payload or {}),
                    )
        except Exception:
            tutor_control_decision = {}
            native_reasoning_payload = {}

        try:
            if self.native_reasoning_v2 and isinstance(tutor_control_decision, dict):
                ev = dict((tutor_control_decision or {}).get("evidence") or {})
                plan_ev = dict(ev.get("reasoning_plan") or {})
                live_action_name = str(action_name or "").strip().upper()
                shadow_action = str(plan_ev.get("chosen_action") or ev.get("chosen_action") or "").strip().upper()
                if not shadow_action:
                    shadow_action = live_action_name
                native_shadow_action = str(shadow_action)
                ok_authority, authority_reason = self._native_reasoning_authority_ok(tutor_control_decision)
                strict_active, strict_source = self._native_reasoning_strict_active()
                strict_applied = False
                if strict_active and ok_authority and shadow_action in WORLD_ACTIONS:
                    strict_applied = True
                    if shadow_action != live_action_name:
                        action_id = int(WORLD_ACTIONS.index(shadow_action))
                        action_name = str(shadow_action)
                        try:
                            if getattr(self, "tutor_strategy", None) is not None:
                                selected_technique = str(
                                    self.tutor_strategy.action_to_technique(
                                        action_name,
                                        fallback=(selected_technique or "retrieval_practice"),
                                    )
                                ).strip().lower()
                                if not technique_instruction:
                                    hints = getattr(self.tutor_strategy, "TECHNIQUE_HINTS", {}) or {}
                                    technique_instruction = str(hints.get(selected_technique) or "").strip()
                        except Exception:
                            pass
                        strategy_action_decision = {
                            **dict(strategy_action_decision or {}),
                            "selected_action": str(action_name),
                            "selected_technique": str(selected_technique),
                            "native_reasoning_forced": True,
                        }
                if strict_applied:
                    native_shadow_reason = "strict_native_authority"
                elif strict_active and (not ok_authority):
                    native_shadow_reason = f"strict_fallback:{authority_reason}"
                elif strict_active and ok_authority and shadow_action not in WORLD_ACTIONS:
                    native_shadow_reason = "strict_fallback:invalid_action"
                else:
                    native_shadow_reason = "shadow_only"
                if self.reasoning_shadow_mode:
                    exp_gain = 0.0
                    if shadow_action and shadow_action != live_action_name:
                        exp_gain += 0.10
                    if bool(ev.get("contradiction_gate_triggered") or False):
                        exp_gain += 0.05
                    self.reasoning_core.record_shadow_turn(
                        mode="tutor",
                        live_action=live_action_name,
                        shadow_action=(shadow_action or live_action_name),
                        confidence=float((tutor_control_decision or {}).get("confidence") or 0.0),
                        uncertainty=float((tutor_control_decision or {}).get("uncertainty") or strategy_uncertainty),
                        expected_gain=float(exp_gain),
                        delta_reason=str(native_shadow_reason),
                        quality=(float(graded.score) if graded and graded.score is not None else None),
                    )
                    native_shadow_recorded = True
                native_reasoning_delta_quality = (
                    0.10 if (shadow_action and shadow_action == str(action_name).strip().upper()) else -0.05
                )
                native_reasoning_payload = self._native_reasoning_v2_payload(
                    tutor_control_decision,
                    shadow_action=str(shadow_action or ""),
                    delta_reason=str(native_shadow_reason),
                )
                native_reasoning_payload["strict_enable"] = bool(strict_active)
                native_reasoning_payload["strict_applied"] = bool(strict_applied)
                native_reasoning_payload["strict_source"] = str(strict_source)
                native_reasoning_payload["authority_ok"] = bool(ok_authority)
                native_reasoning_payload["authority_reason"] = str(authority_reason)
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "native_reasoning",
                        dict(native_reasoning_payload or {}),
                    )
                    self.cognitive_hub.append_audit(
                        hub_state,
                        "native_reasoning_shadow",
                        data={
                            "live_action": str(live_action_name),
                            "shadow_action": str(shadow_action),
                            "strict_applied": bool(strict_applied),
                            "authority_reason": str(authority_reason),
                        },
                    )
        except Exception:
            pass

        belief_ctx = ""
        try:
            belief_ctx = self.belief_state.render_context(max_items=6, max_chars=self.chat_belief_ctx_max_chars)
        except Exception:
            belief_ctx = ""
        reasoning_ctx = ""
        try:
            reasoning_ctx = self.reasoning_core.render_context(max_rules=6, max_chars=self.chat_reasoning_ctx_max_chars)
        except Exception:
            reasoning_ctx = ""
        hub_ctx = ""
        autonomy_ctx = ""
        if hub_state is not None:
            try:
                uncertainty = 0.35
                if graded is None:
                    uncertainty = 0.55
                self.cognitive_hub.update_signal(
                    hub_state,
                    confidence=(graded.score if graded and graded.score is not None else 0.58),
                    uncertainty=uncertainty,
                )
                controls = self.cognitive_hub.run_control_loop(hub_state)
                hub_ctx = self.cognitive_hub.render_context(max_chars=self.chat_hub_ctx_max_chars)
                try:
                    # Reuse the earlier autonomy decision used for action gating.
                    if autonomy_decision is not None:
                        self.cognitive_hub.write_module_structured(hub_state, "autonomy", self.autonomy_core.payload())
                        autonomy_ctx = self.autonomy_core.render_context(max_chars=self.chat_autonomy_ctx_max_chars)
                        self.cognitive_hub.append_audit(
                            hub_state,
                            "autonomy_decision",
                            data={
                                "policy": autonomy_decision.policy,
                                "action": autonomy_decision.action,
                                "utility": autonomy_decision.utility,
                                "gate_changed": bool((autonomy_gate_info or {}).get("changed")),
                            },
                        )
                except Exception:
                    pass
            except Exception:
                hub_ctx = ""
        plan_ctx = (
            tool_context
            + ("\n" + web_context if web_context else "")
            + ("\nPRIVATE_RAG_CONTEXT:\n" + rag_context if rag_context else "")
            + ("\nBELIEF_STATE_CONTEXT:\n" + belief_ctx if belief_ctx else "")
            + ("\nREASONING_STATE_CONTEXT:\n" + reasoning_ctx if reasoning_ctx else "")
            + ("\n" + hub_ctx if hub_ctx else "")
            + ("\n" + autonomy_ctx if autonomy_ctx else "")
        ).strip()
        response_plan = self._make_response_plan(
            mode="tutor",
            student_text=student_text,
            intent=intent,
            kg_ctx=kg_ctx,
            assessment_spec=spec,
            intent_seed=intent_seed,
            action_name=action_name,
            bloom_target=bloom_target,
            selected_technique=selected_technique,
            technique_instruction=technique_instruction,
            tutor_control_decision=tutor_control_decision,
            autolearn_notice=autolearn_notice,
        )
        render_info = self._render_tutor_from_plan(
            plan=response_plan,
            student_text=student_text,
            kg_ctx=kg_ctx,
            max_tokens=self.response_max_tokens,
            extra_context=plan_ctx,
            semantic_intent=semantic_intent,
        )
        reply = str((render_info or {}).get("text") or "").strip()
        renderer_llm_used = bool((render_info or {}).get("llm_used") or False)
        renderer_llm_error = str((render_info or {}).get("llm_error") or "")
        dec_seed = str((tutor_control_decision or {}).get("seed_reply") or "").strip()
        if not reply:
            reply = dec_seed or self._render_plan_template(response_plan) or intent_seed.get("tutor_message", "")
        if spec and not force_explain:
            prompt_text = str(getattr(spec, "prompt_to_student", "") or "").strip()
            if prompt_text and prompt_text not in reply:
                reply = reply + "\nAssessment: " + prompt_text
        if autolearn_notice:
            reply = autolearn_notice + reply
        prev_tutor = self.recent_turns[-1].tutor_text if self.recent_turns else None
        reply = self._dedupe_clarification(reply, prev_tutor, intent_seed, kg_ctx)
        reply = self._clean_reply(reply)
        if not reply:
            reply = (
                dec_seed
                or self._render_plan_template(response_plan)
                or intent_seed.get("tutor_message", "")
                or (kg_ctx.canonical_definition or "")
            )
        planned_next_step_reply = str(reply or "").strip()
        if correct_answer_ack:
            ack_text = self._correct_assessment_ack_text()
            result_text = self._assessment_result_text(graded)
            switch = dict(correct_assessment_switch or {})
            feedback = str(getattr(graded, "feedback_to_student", "") or "").strip() if graded else ""
            if switch.get("switched"):
                next_id = str(switch.get("to") or "").strip()
                reply = (
                    f"{ack_text}\n"
                    + (f"{result_text}\n" if result_text else "")
                    + (f"{feedback}\n" if feedback else "")
                    + f"Moving on to {next_id}."
                ).strip()
            elif switch.get("session_complete"):
                reply = (
                    f"{ack_text}\n"
                    + (f"{result_text}\n" if result_text else "")
                    + (f"{feedback}\n" if feedback else "")
                    + "You cleared the planned concepts. Use :mix for a cumulative mixed test."
                ).strip()
            else:
                reply = (
                    ack_text
                    + (f"\n{result_text}" if result_text else "")
                    + (f"\n{feedback}" if feedback else "")
                ).strip()
                next_step_text = str(planned_next_step_reply or "").strip()
                if next_step_text and ("Assessment:" not in next_step_text[:80]):
                    reply = (reply + "\nNext lesson step:\n" + next_step_text).strip()
                    if str(action_name) in {"EXPLAIN_SIMPLE", "EXPLAIN_ANALOGY", "GIVE_EXAMPLE", "SUMMARIZE_KEYPOINTS"}:
                        reply = (reply + "\nIs there something you want to ask about this step?").strip()
        elif graded is not None and bool(getattr(graded, "grading_failed", False)):
            rationale = str(getattr(graded, "rationale_short", "") or "").strip()
            if "No LLM grader configured." in rationale:
                reply = (
                    "I could not grade that answer because no LLM grader is configured. "
                    "Set THRONGLET_LLM_MODE plus the backend URL/model, then answer again."
                )
            else:
                reply = (
                    "I could not grade that because the configured LLM did not return a usable grading response. "
                    + (f"Details: {rationale}" if rationale else "Check the LLM backend and try again.")
                )
        elif graded is not None:
            feedback = str(getattr(graded, "feedback_to_student", "") or "").strip()
            rationale = str(getattr(graded, "rationale_short", "") or "").strip()
            matched = [str(x).strip() for x in list(getattr(graded, "matched_points", []) or []) if str(x).strip()]
            missing = [str(x).strip() for x in list(getattr(graded, "missing_points", []) or []) if str(x).strip()]
            result_text = self._assessment_result_text(graded)
            next_action = str(getattr(graded, "next_action", "") or "").strip().lower()
            passed_flag = bool(getattr(graded, "passed", False))
            parts = []
            if result_text:
                parts.append(result_text)
            if passed_flag and next_action == "advance":
                if matched:
                    parts.append("Why correct: " + "; ".join(matched[:2]))
                elif rationale:
                    parts.append("Why correct: " + rationale)
                else:
                    parts.append("Why correct: you met the required points for this checkpoint.")
                if missing:
                    parts.append("What to improve (optional): " + "; ".join(missing[:2]))
                next_step_text = str(planned_next_step_reply or "").strip()
                if next_step_text and ("Assessment:" in next_step_text[:80]):
                    next_step_text = ""
                if next_step_text:
                    parts.append("Next lesson step:")
                    parts.append(next_step_text)
                    if str(action_name) in {"EXPLAIN_SIMPLE", "EXPLAIN_ANALOGY", "GIVE_EXAMPLE", "SUMMARIZE_KEYPOINTS"}:
                        parts.append("Is there something you want to ask about this step?")
                else:
                    parts.append("Next: continue to the next lesson step.")
            else:
                if feedback:
                    parts.append(feedback)
                elif rationale:
                    parts.append(rationale)
                if missing:
                    parts.append("Missing: " + "; ".join(missing[:2]))
            if next_action == "remediate":
                parts.append("Let's repair those gaps before the next checkpoint.")
            elif next_action == "retry":
                parts.append("Try that assessment once more.")
            elif next_action == "advance":
                parts.append("Assessment recorded.")
            reply = "\n".join([p for p in parts if p]) or "Assessment recorded."

        # Enforce constraints on tutor output
        enforced = self.constraints.enforce_on_output(reply, user_opted_in_teasing=True)
        refused = enforced != reply
        reply = enforced
        try:
            self.belief_state.update_from_text(reply, source="assistant", score_hint=(graded.score if graded else None))
            self.reasoning_core.sync_from_beliefs(self.belief_state.nodes)
            self.reasoning_core.update_from_text(reply, source="assistant", confidence_hint=(graded.score if graded else 0.55))
        except Exception:
            pass
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module(hub_state, "assistant_reply", reply)
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "assistant_reply",
                    {
                        "chars": len(reply),
                        "refused": bool(refused),
                        "rubric_score": (float(graded.score) if graded and graded.score is not None else None),
                        "missing_prereq": (graded.missing_prereq if graded else None),
                        "pending_assessment": bool(self.pending_spec),
                        "assessment_cooldown_active": bool(auto_assessment_cooldown_active),
                        "correct_answer_ack": bool(correct_answer_ack),
                        "renderer_mode": "plan_first",
                        "renderer_llm_used": bool(renderer_llm_used),
                    },
                )
                self.cognitive_hub.append_audit(
                    hub_state,
                    "tutor_reply_emitted",
                    data={
                        "action_name": str(action_name),
                        "bloom_target": str(bloom_target.value),
                        "refused": bool(refused),
                    },
                )
        except Exception:
            pass

        rubric_score = graded.score if graded else None
        kt_state_post: Dict[str, Any] = {}
        rubric_delta = 0.0
        retention_delta = 0.0
        quality = float(rubric_score) if rubric_score is not None else (0.20 if refused else 0.60)
        if rubric_score is not None and prev_rubric_score is not None:
            try:
                rubric_delta = float(rubric_score) - float(prev_rubric_score)
            except Exception:
                rubric_delta = 0.0
        try:
            calib_pred = float((self.autonomy_core.payload().get("decision") or {}).get("utility") or 0.5)
            self.autonomy_core.update_calibration(predicted_confidence=calib_pred, observed_outcome=quality)
            chosen = str((self.autonomy_core.payload().get("decision") or {}).get("policy") or "reasoning")
            self.autonomy_core.learn_from_outcome(reward=float(reward_total), quality=quality, chosen_policy=chosen)
            if getattr(self, "knowledge_tracer", None) is not None:
                kt_state_post = self.knowledge_tracer.observe_turn(
                    concept_id=str(concept_id),
                    step_in_episode=int(getattr(self.env, "step_in_episode", 0) or 0),
                    rubric_score=(None if rubric_score is None else float(rubric_score)),
                    is_assessment=bool(graded is not None),
                    reward_total=float(reward_total),
                    focus_score=float(focus_score),
                    latency_sec=float(latency_sec or 0.0),
                )
                try:
                    pre_m = float((kt_state_live or {}).get("p_mastery")) if isinstance(kt_state_live, dict) and (kt_state_live.get("p_mastery") is not None) else None
                    post_m = float((kt_state_post or {}).get("p_mastery")) if isinstance(kt_state_post, dict) and (kt_state_post.get("p_mastery") is not None) else None
                    if pre_m is not None and post_m is not None:
                        retention_delta = float(post_m - pre_m)
                except Exception:
                    retention_delta = 0.0
            rp_route = str((reasoning_policy_decision or {}).get("route") or chosen or "reasoning")
            if rp_route not in {"reasoning", "memory", "retrieval", "tooling", "clarify"}:
                rp_route = chosen if chosen in {"reasoning", "memory", "retrieval", "tooling", "clarify"} else "reasoning"
            self.reasoning_policy.learn(
                mode="tutor",
                route_or_policy=rp_route,
                quality=float(quality),
                reward=float(reward_total),
                rubric_delta=float(rubric_delta),
                retention_delta=float(retention_delta),
                uncertainty=float(strategy_uncertainty),
                domain_id=str(domain_id),
                concept_id=str(concept_id),
                action_name=str(action_name),
                domain_features=dict(domain_features or {}),
            )
            if getattr(self, "tutor_strategy", None) is not None:
                self.tutor_strategy.observe_turn(
                    action_name=str(action_name),
                    bloom_target=str(bloom_target.value),
                    quality=float(quality),
                    reward=float(reward_total),
                    mastery=float(mastery_scalar),
                    focus=float(focus_score),
                    concept_id=str(concept_id),
                    pending_assessment=bool(self.pending_spec is not None),
                    chosen_technique=str(selected_technique),
                    step_in_episode=int(getattr(self.env, "step_in_episode", 0) or 0),
                    uncertainty=float(strategy_uncertainty),
                    sprint_enabled=bool(self.sprint_enabled),
                    step_minutes=(
                        max(0.35, min(12.0, (float(getattr(self.env, "time_elapsed_sec", 0.0) or 0.0) / 60.0) / max(1.0, float(int(getattr(self.env, "step_in_episode", 0) or 0)))))
                    ),
                    rubric_delta=float(rubric_delta),
                    retention_delta=float(retention_delta),
                    domain_id=str(domain_id),
                    domain_features=dict(domain_features or {}),
                )
            if bool(self.sprint_enabled):
                sprint_state_now = dict(getattr(self, "_sprint_state", {}) or {})
                mix_counts_now = dict(sprint_state_now.get("mix_counts") or {"retrieval": 0, "worked": 0, "explain": 0})
                bucket_now = self._sprint_bucket(action_name)
                mix_counts_now[bucket_now] = int(mix_counts_now.get(bucket_now, 0) or 0) + 1
                sprint_state_now["mix_counts"] = mix_counts_now

                phase_now = str(sprint_state_now.get("phase") or "").strip().lower()
                phase_concept_now = str(sprint_state_now.get("phase_concept") or "").strip()
                fail_map_now = dict(sprint_state_now.get("fail_streak") or {})
                recall_map_now = dict(sprint_state_now.get("recall_streak") or {})
                rem_map_now = dict(sprint_state_now.get("contradiction_remediation_turns") or {})
                cid_key = str(concept_id)
                retrieval_actions = {"ASK_CHECKPOINT_QUIZ", "SPACED_RECALL", "ASK_STUDENT_TO_TEACH_BACK", "SOCRATIC_QUESTION"}
                success_now = bool(float(quality) >= float(self.sprint_pass_score))
                eval_action_name = str(self.recent_turns[-1].action_name if self.recent_turns else action_name)
                if str(hard_gate_name_live or "").strip().lower().startswith("contradiction"):
                    if str(action_name) in {"REVIEW_PREREQ", "GIVE_HINT", "SOCRATIC_QUESTION"}:
                        rem_map_now[cid_key] = min(2, int(rem_map_now.get(cid_key, 0) or 0) + 1)
                    elif str(action_name) == "ASK_CHECKPOINT_QUIZ":
                        rem_map_now[cid_key] = 0
                if eval_action_name in retrieval_actions:
                    sprint_state_now["last_retrieval_check_ts"] = float(time.time())
                    if success_now:
                        recall_map_now[cid_key] = int(recall_map_now.get(cid_key, 0) or 0) + 1
                        fail_map_now[cid_key] = 0
                        rem_map_now[cid_key] = 0
                    else:
                        recall_map_now[cid_key] = 0
                        fail_map_now[cid_key] = int(fail_map_now.get(cid_key, 0) or 0) + 1
                    if phase_now in {"retest", "retest_pending"}:
                        if success_now:
                            phase_now = ""
                            phase_concept_now = ""
                        else:
                            phase_now = "diagnose"
                            phase_concept_now = cid_key
                    elif int(fail_map_now.get(cid_key, 0) or 0) >= 2:
                        phase_now = "diagnose"
                        phase_concept_now = cid_key
                if sprint_phase_applied == "diagnose":
                    phase_now = "fix"
                    phase_concept_now = cid_key
                elif sprint_phase_applied == "fix":
                    phase_now = "retest"
                    phase_concept_now = cid_key
                elif sprint_phase_applied == "retest":
                    phase_now = "retest_pending"
                    phase_concept_now = cid_key
                if success_now and phase_concept_now == cid_key and phase_now not in {"diagnose", "fix", "retest"}:
                    phase_now = ""
                    phase_concept_now = ""
                sprint_state_now["phase"] = str(phase_now)
                sprint_state_now["phase_concept"] = str(phase_concept_now)
                sprint_state_now["fail_streak"] = fail_map_now
                sprint_state_now["recall_streak"] = recall_map_now
                sprint_state_now["contradiction_remediation_turns"] = rem_map_now
                sprint_state_now["last_phase_update_ts"] = float(time.time())
                self._sprint_state = sprint_state_now
            if hub_state is not None:
                if kt_state_live or kt_state_post:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "knowledge_trace",
                        {
                            "concept_id": str(concept_id),
                            "mastery_env": float(mastery_env_scalar),
                            "mastery_blended": float(mastery_scalar),
                            "pre": dict(kt_state_live or {}),
                            "post": dict(kt_state_post or {}),
                        },
                    )
                self.cognitive_hub.write_module_structured(hub_state, "autonomy", self.autonomy_core.payload())
                self.cognitive_hub.write_module_structured(hub_state, "reasoning_policy", self.reasoning_policy.payload())
                if getattr(self, "tutor_strategy", None) is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "outer_tutor_strategy",
                        {
                            "state": self.tutor_strategy.payload(),
                            "bloom_decision": dict(strategy_bloom_decision or {}),
                            "action_decision": dict(strategy_action_decision or {}),
                            "assessment_decision": dict(strategy_assessment_decision or {}),
                            "uncertainty": float(strategy_uncertainty),
                            "assessment_type": str((strategy_assessment_decision or {}).get("assessment_type") or ""),
                            "assessment_load": str((strategy_assessment_decision or {}).get("cognitive_load") or ""),
                        },
                    )
            if self.hybrid_controller is not None and hybrid_state_vec:
                next_state_vec = [
                    float(self.env.mastery_snapshot.get(concept_id, mastery_scalar)),
                    float((self.last_focus_report or {}).get("focus_score", focus_score) or focus_score),
                    float(self._reward_ema),
                    float(rubric_score if rubric_score is not None else quality),
                    float(prereq_count),
                    float(evidence_count),
                    float(concept_depth),
                    float((getattr(self.env, "last_reward_components", {}) or {}).get("stuck", 0.0)),
                    float(1.0 if self.pending_spec is not None else 0.0),
                    float((self._belief_payload() or {}).get("top_confidence", 0.0) or 0.0),
                    float((self._reasoning_payload() or {}).get("avg_rule_confidence", 0.0) or 0.0),
                    float(rag_score_live),
                    float(0.38 if rubric_score is not None else 0.52),
                    float(min(1.0, float(getattr(self.env, "step_in_episode", 0)) / 50.0)),
                ]
                hybrid_train_report = self.hybrid_controller.observe_transition(
                    state=hybrid_state_vec,
                    action_id=int(action_id),
                    reward=float(reward_total),
                    next_state=next_state_vec,
                    quality=float(quality),
                )
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "hybrid_controller",
                        {
                            "decision": dict(hybrid_decision or {}),
                            "overrode": bool(hybrid_overrode),
                            "train": dict(hybrid_train_report or {}),
                            "stats": self.hybrid_controller.payload(),
                        },
                    )
            if self.neural_world_model is not None and neural_world_state_vec:
                post_mastery = (
                    float(kt_state_post.get("p_mastery"))
                    if isinstance(kt_state_post, dict) and kt_state_post.get("p_mastery") is not None
                    else float(mastery_scalar)
                )
                post_uncertainty = (
                    float(kt_state_post.get("uncertainty"))
                    if isinstance(kt_state_post, dict) and kt_state_post.get("uncertainty") is not None
                    else float(strategy_uncertainty)
                )
                belief_payload_post = self._belief_payload() or {}
                neural_world_next_state_vec = self._build_neural_world_state(
                    concept_id=str(concept_id),
                    mastery=float(post_mastery),
                    uncertainty=float(post_uncertainty),
                    focus_score=float((self.last_focus_report or {}).get("focus_score", focus_score) or focus_score),
                    confusion_flag=bool(is_confusion(student_text)),
                    fatigue_flag=bool((self.last_focus_report or {}).get("need_break")) if isinstance(self.last_focus_report, dict) else False,
                    contradiction_total=int(belief_payload_post.get("contradictions_total", 0) or 0),
                    contradiction_flag=bool(belief_payload_post.get("has_contradiction") or False),
                    pending_assessment=bool(self.pending_spec is not None),
                    bloom_target=bloom_target,
                    last_action_name=str(action_name),
                )
                neural_world_train_report = self.neural_world_model.observe_transition(
                    state_vec=list(neural_world_state_vec),
                    action_id=int(action_id),
                    next_state_vec=list(neural_world_next_state_vec),
                    reward=float(reward_total),
                    retention_delta=float(retention_delta),
                    rubric_delta=float(rubric_delta),
                )
                if hub_state is not None:
                    self.cognitive_hub.write_module_structured(
                        hub_state,
                        "neural_world_model",
                        {
                            "decision": dict(neural_world_decision or {}),
                            "train": dict(neural_world_train_report or {}),
                            "stats": self.neural_world_model.payload(),
                        },
                    )
                    self.cognitive_hub.append_audit(
                        hub_state,
                        "neural_world_model_train",
                        data={
                            "trained": bool((neural_world_train_report or {}).get("trained")),
                            "loss": float((neural_world_train_report or {}).get("loss") or 0.0),
                            "obs_count": int((neural_world_train_report or {}).get("obs_count") or 0),
                        },
                    )
        except Exception:
            pass
        god_hand_train: Dict[str, Any] = {}
        try:
            mastery_after = (
                float(kt_state_post.get("p_mastery"))
                if isinstance(kt_state_post, dict) and (kt_state_post.get("p_mastery") is not None)
                else float(mastery_scalar)
            )
            uncertainty_after = (
                float(kt_state_post.get("uncertainty"))
                if isinstance(kt_state_post, dict) and (kt_state_post.get("uncertainty") is not None)
                else float(strategy_uncertainty)
            )
            stuck_after = float((getattr(self.env, "last_reward_components", {}) or {}).get("stuck", 0.0) or 0.0)
            god_hand_train = self._god_hand_observe_outcome(
                hub_state=hub_state,
                reward_total=float(reward_total),
                quality=float(quality),
                rubric_score=(None if rubric_score is None else float(rubric_score)),
                mastery_after=float(mastery_after),
                uncertainty_after=float(uncertainty_after),
                stuck_after=float(stuck_after),
                latency_sec=float(latency_sec or 0.0),
                grounded=bool(not refused),
                unsupported=False,
                trap_hit=False,
                extras={
                    "concept_id": str(concept_id),
                    "action_name": str(action_name),
                    "bloom_target": str(getattr(bloom_target, "value", bloom_target)),
                    "rubric_delta": float(rubric_delta),
                    "retention_delta": float(retention_delta),
                    "force_explain": bool(force_explain),
                },
            ) or {}
        except Exception:
            god_hand_train = {}
        self.hippocampus.write_episode(
            kernel=self.kernel,
            concept_id=concept_id,
            student_text=student_text,
            tutor_text=reply,
            rubric_score=rubric_score,
            bloom_target=str(bloom_target),
            action_name=action_name,
        )
        self.parietal.set_concept(concept_id)
        self.parietal.update_from_turn(
            student_text=student_text,
            intent_name=str(intent.get("intent")),
            action_name=action_name,
            bloom_target=str(bloom_target),
            rubric_score=rubric_score,
            missing_prereq=(graded.missing_prereq if graded else None),
            kg_definition=kg_ctx.canonical_definition,
            kg_claims=kg_ctx.key_claims,
        )
        if rubric_score is not None:
            self.cerebellum.update_from_reward(
                reward=rubric_score,
                knobs_used=self._last_knobs,
                executed_action_name=action_name,
            )

        checkpoint_type = "assessment" if graded is not None else "micro"
        should_checkpoint = self.reward_computer.is_checkpoint(
            step_in_episode=getattr(self.env, "step_in_episode", 0),
            pending_assessment=bool(self.pending_spec),
            rubric_result=(graded.__dict__ if graded else None),
        )
        if should_checkpoint:
            reward_record = self.reward_computer.compute(
                step_in_episode=getattr(self.env, "step_in_episode", 0),
                mastery=mastery_scalar,
                rubric_score=rubric_score,
                stuck_score=float((getattr(self.env, "last_reward_components", {}) or {}).get("stuck", 0.0)),
                time_elapsed_sec=float(getattr(self.env, "time_elapsed_sec", 0.0)),
                difficulty={"prereq_count": prereq_count, "evidence_count": evidence_count, "concept_depth": concept_depth},
                checkpoint_type=checkpoint_type,
                action_name=str(action_name),
                human_feedback=human_fb,
            )
            if self.gp_policy is not None and self.gp_enabled:
                try:
                    self.gp_policy.add_checkpoint(
                        ctx_vec,
                        action_id,
                        bloom_target,
                        reward=reward_record.get("r_total", 0.0),
                        multi=reward_record,
                        profile_id=profile_id,
                    )
                except Exception:
                    pass
            store = getattr(self, "profile_store", None)
            if store is not None and hasattr(store, "append_trace") and profile_id:
                try:
                    store.append_trace(
                        profile_id,
                        {
                            "type": "checkpoint_reward",
                            "profile_id": profile_id,
                            "concept_id": concept_id,
                            "action_name": action_name,
                            "bloom_target": bloom_target.value,
                            "checkpoint_type": checkpoint_type,
                            "reward": reward_record,
                            "context_vector": ctx_vec.detach().cpu().tolist(),
                            "action_features": build_action_features(action_id, NUM_WORLD_ACTIONS, bloom_target).tolist(),
                            "bloom_features": build_bloom_features(bloom_target).tolist(),
                        },
                    )
                except Exception:
                    pass
            if store is not None and hasattr(store, "update_learning_curve") and profile_id:
                try:
                    window = int(os.environ.get("THRONGLET_GP_CURVE_WINDOW", "4"))
                    seq = self._bloom_history[-window:] if window > 0 else self._bloom_history[-4:]
                    path_id = "B:" + "->".join(seq)
                    store.update_learning_curve(
                        profile_id,
                        path_id,
                        reward_record.get("r_total", 0.0),
                        concept_id=concept_id,
                        checkpoint_type=checkpoint_type,
                        max_series=int(os.environ.get("THRONGLET_GP_CURVE_MAX_SERIES", "200")),
                    )
                except Exception:
                    pass

        turn = TutorTurn(
            tutor_text=reply,
            student_text=student_text,
            action_name=action_name,
            concept_id=concept_id,
            bloom_level=bloom_target,
            reward=reward_info.get("reward_total", 0.0),
            rubric=graded,
        )
        self.recent_turns.append(turn)
        self.recent_turns = self.recent_turns[-8:]

        gp_selection_mode = None
        selected_action_mu = None
        selected_action_sd = None
        selected_bloom_mu = None
        selected_bloom_sd = None
        selected_action_score = None
        selected_bloom_score = None
        top_action_margin = None
        top_bloom_margin = None
        profile_delta_active = False
        action_candidates_scored: List[Dict[str, Any]] = []
        bloom_candidates_scored: List[Dict[str, Any]] = []
        extracted_bloom_trails: List[Dict[str, Any]] = []
        if self.gp_policy is not None and self.gp_enabled:
            if bool(gp_action_active or gp_bloom_active):
                gp_selection_mode = "thompson" if bool(self.gp_thompson) else "ucb"
            try:
                gp_action_ucb_scale = float(self.gp_ucb_beta)
                gp_bloom_ucb_scale = float(self.gp_ucb_beta)
                if gp_selection_mode == "ucb" and hasattr(self.gp_policy, "resolve_ucb_scale"):
                    try:
                        gp_action_ucb_scale = float(
                            self.gp_policy.resolve_ucb_scale(
                                requested_scale=float(self.gp_ucb_beta),
                                domain_size=max(1, len(list(cand_list or []))),
                                t=max(1, int(self.gp_policy.action_points()) + 1),
                            )
                        )
                        gp_bloom_ucb_scale = float(
                            self.gp_policy.resolve_ucb_scale(
                                requested_scale=float(self.gp_ucb_beta),
                                domain_size=len(list(BloomLevel)),
                                t=max(1, int(self.gp_policy.bloom_points()) + 1),
                            )
                        )
                    except Exception:
                        gp_action_ucb_scale = float(self.gp_ucb_beta)
                        gp_bloom_ucb_scale = float(self.gp_ucb_beta)
                amu, asd = self.gp_policy.predict_action(
                    ctx_vec,
                    int(action_id),
                    bloom_target,
                    profile_id=profile_id,
                )
                bmu, bsd = self.gp_policy.predict_bloom(ctx_vec, bloom_target)
                selected_action_mu = float(amu)
                selected_action_sd = float(asd)
                selected_bloom_mu = float(bmu)
                selected_bloom_sd = float(bsd)
                if gp_selection_mode == "ucb":
                    selected_action_score = float(amu) + (float(gp_action_ucb_scale) * float(asd))
                    selected_bloom_score = float(bmu) + (float(gp_bloom_ucb_scale) * float(bsd))
                else:
                    selected_action_score = float(amu)
                    selected_bloom_score = float(bmu)
                try:
                    profile_delta_active = bool(
                        profile_id
                        and getattr(self.gp_policy, "profile_delta_models", None) is not None
                        and str(profile_id) in getattr(self.gp_policy, "profile_delta_models", {})
                    )
                except Exception:
                    profile_delta_active = False
                scored_action_ids = []
                for aid in list(cand_list) + [int(action_id), int(planner_action_id)]:
                    aid = int(aid)
                    if 0 <= aid < NUM_WORLD_ACTIONS and aid not in scored_action_ids:
                        scored_action_ids.append(aid)
                for aid in scored_action_ids:
                    mu_i, sd_i = self.gp_policy.predict_action(
                        ctx_vec,
                        int(aid),
                        bloom_target,
                        profile_id=profile_id,
                    )
                    if gp_selection_mode == "ucb":
                        score_i = float(mu_i) + (float(gp_action_ucb_scale) * float(sd_i))
                    else:
                        score_i = float(mu_i)
                    action_candidates_scored.append(
                        {
                            "action_id": int(aid),
                            "action_name": str(WORLD_ACTIONS[int(aid)]),
                            "mu": float(mu_i),
                            "sd": float(sd_i),
                            "score": float(score_i),
                            "selected": bool(int(aid) == int(action_id)),
                            "planner_selected": bool(int(aid) == int(planner_action_id)),
                        }
                    )
                action_candidates_scored.sort(
                    key=lambda row: (float(row.get("score", 0.0)), float(row.get("mu", 0.0)), -int(row.get("action_id", 0))),
                    reverse=True,
                )
                if len(action_candidates_scored) >= 2:
                    top_action_margin = float(action_candidates_scored[0]["score"]) - float(action_candidates_scored[1]["score"])
                for bloom_level in BloomLevel:
                    mu_i, sd_i = self.gp_policy.predict_bloom(ctx_vec, bloom_level)
                    if gp_selection_mode == "ucb":
                        score_i = float(mu_i) + (float(gp_bloom_ucb_scale) * float(sd_i))
                    else:
                        score_i = float(mu_i)
                    bloom_candidates_scored.append(
                        {
                            "bloom": str(bloom_level.value),
                            "mu": float(mu_i),
                            "sd": float(sd_i),
                            "score": float(score_i),
                            "selected": bool(str(bloom_level.value) == str(bloom_target.value)),
                        }
                    )
                bloom_candidates_scored.sort(
                    key=lambda row: (float(row.get("score", 0.0)), float(row.get("mu", 0.0)), str(row.get("bloom", ""))),
                    reverse=True,
                )
                if len(bloom_candidates_scored) >= 2:
                    top_bloom_margin = float(bloom_candidates_scored[0]["score"]) - float(bloom_candidates_scored[1]["score"])
                try:
                    extracted_bloom_trails = list(
                        extract_bloom_trails(
                            gp_policy=self.gp_policy,
                            ctx_vec=ctx_vec,
                            horizon=max(3, min(6, len(list(getattr(self, "_bloom_history", []) or [])) + 1)),
                            topk=3,
                            beam=6,
                            mode=("ucb" if gp_selection_mode == "ucb" else "mean"),
                            ucb_beta=float(gp_bloom_ucb_scale),
                        )
                    )
                except Exception:
                    extracted_bloom_trails = []
            except Exception:
                selected_action_mu = None
                selected_action_sd = None
                selected_bloom_mu = None
                selected_bloom_sd = None
                selected_action_score = None
                selected_bloom_score = None
                top_action_margin = None
                top_bloom_margin = None
                profile_delta_active = False
                action_candidates_scored = []
                bloom_candidates_scored = []
                extracted_bloom_trails = []
        elif hasattr(self.bloom_policy, "extract_paths"):
            try:
                extracted_rows = self.bloom_policy.extract_paths(
                    mastery=float(mastery_scalar),
                    stuck=int(getattr(bloom_state, "stuck", 0) or 0),
                    horizon=4,
                    topk=3,
                    concept_id=str(concept_id),
                    student_profile=self.profile,
                )
                extracted_bloom_trails = [
                    {
                        "trail_type": "bloom",
                        "sequence": [str(x).upper() for x in list(getattr(row, "sequence", []) or [])],
                        "expected_gain": float(getattr(row, "expected_gain", 0.0) or 0.0),
                        "confidence": float(getattr(row, "confidence", 0.0) or 0.0),
                    }
                    for row in list(extracted_rows or [])
                ][:3]
            except Exception:
                extracted_bloom_trails = []
        sim_truth = {}
        try:
            sim_truth = dict(getattr(self.env, "last_sim_truth", {}) or {})
        except Exception:
            sim_truth = {}
        step_in_episode = int(getattr(self.env, "step_in_episode", 0) or 0)
        time_elapsed_sec = float(getattr(self.env, "time_elapsed_sec", 0.0) or 0.0)
        mastery_snapshot = {}
        try:
            mastery_snapshot = dict(getattr(self.env, "mastery_snapshot", {}) or {})
        except Exception:
            mastery_snapshot = {}
        mastery_after_scalar = (
            float(kt_state_post.get("p_mastery"))
            if isinstance(kt_state_post, dict) and (kt_state_post.get("p_mastery") is not None)
            else float(mastery_scalar)
        )
        bloom_sequence_update: Dict[str, Any] = {}
        try:
            bloom_sequence_update = self._observe_bloom_sequence_plan(
                concept_id=str(concept_id),
                rubric_score=(None if rubric_score is None else float(rubric_score)),
                mastery_before=float(mastery_scalar),
                mastery_after=float(mastery_after_scalar),
                uncertainty=float(strategy_uncertainty),
                missing_prereq=(graded.missing_prereq if graded else None),
                is_assessment=bool(graded is not None),
                force_explain=bool(force_explain),
            )
        except Exception as exc:
            bloom_sequence_update = {
                "enabled": bool(getattr(self, "bloom_sequence_enabled", False)),
                "updated": False,
                "reason": "error",
                "error": str(exc)[:160],
            }
        live_signals = getattr(self, "last_signals", None)
        if not isinstance(live_signals, dict):
            live_signals = {}
        signals_payload = {
            "salience": float(live_signals.get("salience", 0.0) or 0.0),
            "surprise": float(live_signals.get("surprise", 0.0) or 0.0),
            "uncertainty": float(live_signals.get("uncertainty", strategy_uncertainty) or strategy_uncertainty),
            "novelty": float(live_signals.get("novelty", 0.0) or 0.0),
            "max_sim": float(live_signals.get("max_sim", 0.0) or 0.0),
        }
        reward_parts_payload: Dict[str, Any] = {}
        if isinstance(reward_info, dict):
            reward_parts_payload = {
                str(k): float(v or 0.0)
                for k, v in reward_info.items()
                if str(k) != "reward_total"
            }
        if not reward_parts_payload:
            reward_parts_payload = dict(self.last_reward_parts or {})
        tutor_learning_score = float(
            _compute_tutor_learning_score(
                rubric_score=(None if rubric_score is None else float(rubric_score)),
                mastery_before=float(mastery_scalar),
                mastery_after=float(mastery_after_scalar),
                latency_sec=float(latency_sec or 0.0),
                reward_parts=reward_parts_payload,
                user_feedback=human_fb,
            )
        )
        display_concept_id = str(concept_id or "").strip()
        display_concept_title = str(getattr(kg_ctx, "concept_title", "") or "").strip()
        if not display_concept_title:
            display_concept_title = str(self._concept_title_for_id(display_concept_id) or "").strip()
        if off_topic_direct or same_concept_followup_anchored:
            # Preserve user-topic labeling in the UI even when the internal
            # curriculum anchor remains on a generic concept id (e.g., c001).
            display_concept_id = ""
            if not display_concept_title:
                display_concept_title = _topic_label_from_text(student_text, "")
        env_obs_payload = {
            "current_concept_id": str(concept_id),
            "step_in_episode": int(step_in_episode),
            "time_elapsed_sec": float(time_elapsed_sec),
            "mastery_snapshot": dict(mastery_snapshot or {}),
            "last_reward": dict(reward_parts_payload or {}),
            "student_text": str(student_text),
        }
        bkt_defaults: Dict[str, Any] = {}
        try:
            tracer_ref = getattr(self, "knowledge_tracer", None)
            if tracer_ref is not None:
                bkt_defaults = {
                    "p_init": float(getattr(tracer_ref, "default_p_init", 0.25)),
                    "p_slip": float(getattr(tracer_ref, "default_p_slip", 0.10)),
                    "p_guess": float(getattr(tracer_ref, "default_p_guess", 0.20)),
                    "p_transit": float(getattr(tracer_ref, "default_p_transit", 0.12)),
                }
        except Exception:
            bkt_defaults = {}
        pre_bkt = dict(kt_state_live or {}) if isinstance(kt_state_live, dict) else {}
        post_bkt = dict(kt_state_post or {}) if isinstance(kt_state_post, dict) else {}
        bkt_params_payload = {
            "concept_id": str(concept_id),
            "p_init": float(pre_bkt.get("p_init", bkt_defaults.get("p_init", pre_bkt.get("p_mastery", 0.25)))),
            "pre": {
                "p_slip": float(pre_bkt.get("p_slip", bkt_defaults.get("p_slip", 0.10))),
                "p_guess": float(pre_bkt.get("p_guess", bkt_defaults.get("p_guess", 0.20))),
                "p_transit": float(pre_bkt.get("p_transit", pre_bkt.get("forget_rate", bkt_defaults.get("p_transit", 0.12)))),
            },
            "post": {
                "p_slip": float(post_bkt.get("p_slip", pre_bkt.get("p_slip", bkt_defaults.get("p_slip", 0.10)))),
                "p_guess": float(post_bkt.get("p_guess", pre_bkt.get("p_guess", bkt_defaults.get("p_guess", 0.20)))),
                "p_transit": float(
                    post_bkt.get(
                        "p_transit",
                        post_bkt.get("forget_rate", pre_bkt.get("p_transit", pre_bkt.get("forget_rate", bkt_defaults.get("p_transit", 0.12)))),
                    )
                ),
            },
            "defaults": dict(bkt_defaults or {}),
        }

        log_row = {
            "t": time.time(),
            "type": "tutor_step_6_1",
            "row_type": "tutor_step",
            "schema_version": "tutor_step_6_1.v2",
            "mode": "tutor",
            "profile_id": str(profile_id),
            "step": int(step_in_episode),
            "step_in_episode": int(step_in_episode),
            "time_elapsed_sec": float(time_elapsed_sec),
            "latency_sec": float(latency_sec or 0.0),
            "planner_world_action_id": int(planner_action_id),
            "executed_world_action_id": int(action_id),
            "executed_world_action_name": str(action_name),
            "selected_action": int(action_id),
            "selected_action_name": str(action_name),
            "mastery_before": float(mastery_scalar),
            "mastery_after": float(mastery_after_scalar),
            "mastery_env_before": float(mastery_env_scalar),
            "mastery_trace_before": float(kt_mastery_scalar),
            "reward_parts": dict(reward_parts_payload or {}),
            "env_obs": dict(env_obs_payload or {}),
            "signals": dict(signals_payload or {}),
            "concept_id": concept_id,
            "concept_id_internal": str(concept_id or ""),
            "display_concept_id": str(display_concept_id or ""),
            "display_concept_title": str(display_concept_title or ""),
            "reward_concept_id": (str(sim_truth.get("concept_id")) if sim_truth.get("concept_id") is not None else None),
            "bloom_target": bloom_target.value,
            "action_id": action_id,
            "action_name": action_name,
            "teaching_technique": str(selected_technique),
            "technique_stage": str(technique_stage),
            "technique_spacing_due": bool(technique_spacing_due),
            "intent": intent.get("intent").value if intent.get("intent") else None,
            "reward": reward_info.get("reward_total"),
            "reward_total": reward_info.get("reward_total"),
            "learning_score": float(tutor_learning_score),
            "rubric": graded.__dict__ if graded else None,
            "rubric_score": (float(rubric_score) if rubric_score is not None else None),
            "rubric_missing_prereq": (str(graded.missing_prereq) if graded and getattr(graded, "missing_prereq", None) else None),
            "pending_assessment": bool(self.pending_spec),
            "assessment_cooldown_active": bool(auto_assessment_cooldown_active),
            "correct_answer_ack": bool(correct_answer_ack),
            "correct_answer_ack_only": False,
            "correct_answer_ack_threshold": float(self._correct_answer_ack_threshold()),
            "reply": reply,
            "refused": refused,
            "did_outcome_reload": bool(did_reload),
            "did_explore": bool(explored),
            "outcome_model_path": self._outcome_last_loaded_path,
            "world_type": type(self.kernel.world).__name__,
            "world_updated": world_updated,
            "diagnostic_score": self._last_diag_score,
            "diagnostic_initial_bloom": self._last_diag_initial_bloom,
            "force_explain": force_explain,
            "off_topic_direct": bool(off_topic_direct),
            "same_concept_followup_anchored": bool(same_concept_followup_anchored),
            "semantic_intent": dict(semantic_intent or {}),
            "semantic_request_type": str((semantic_intent or {}).get("request_type") or ""),
            "semantic_answer_mode": str((semantic_intent or {}).get("answer_mode") or ""),
            "semantic_explanation_style": str((semantic_intent or {}).get("explanation_style") or ""),
            "semantic_intent_confidence": float((semantic_intent or {}).get("confidence") or 0.0),
            "semantic_intent_source": str((semantic_intent or {}).get("source") or ""),
            "teacher_prior_bias_allowed": bool(teacher_prior_bias_allowed),
            "teacher_prior_force_allowed": bool(teacher_prior_force_allowed),
            "teacher_prior_used": bool(teacher_prior_used),
            "safety_veto_used": bool(safety_veto_used),
            "decision_source": str(action_source),
            "decision_source_chain": list(action_source_chain),
            "cleared_pending_due_to_confusion": cleared_pending_due_to_confusion,
            "gp_enabled": bool(self.gp_enabled),
            "bloom_paper_mode": bool(getattr(self, "bloom_paper_mode", False)),
            "gp_action_enabled": bool(self.gp_action_enabled),
            "gp_bloom_enabled": bool(self.gp_bloom_enabled),
            "gp_action_active": bool(gp_action_active),
            "gp_bloom_active": bool(gp_bloom_active),
            "gp_activation": dict(gp_activation_status or {}),
            "selection_mode": gp_selection_mode,
            "ucb_beta": (float(self.gp_ucb_beta) if self.gp_policy is not None and self.gp_enabled else None),
            "fixed_bloom_target": (
                str(self.fixed_bloom_target.value)
                if isinstance(self.fixed_bloom_target, BloomLevel)
                else None
            ),
            "selected_action_mu": selected_action_mu,
            "selected_action_sd": selected_action_sd,
            "selected_action_score": selected_action_score,
            "selected_bloom_mu": selected_bloom_mu,
            "selected_bloom_sd": selected_bloom_sd,
            "selected_bloom_score": selected_bloom_score,
            "top_action_margin": top_action_margin,
            "top_bloom_margin": top_bloom_margin,
            "profile_delta_active": bool(profile_delta_active),
            "candidate_action_ids": [int(a) for a in list(cand_list or [])],
            "candidate_action_names": [WORLD_ACTIONS[int(a)] for a in list(cand_list or []) if 0 <= int(a) < len(WORLD_ACTIONS)],
            "candidate_actions_scored": list(action_candidates_scored or []),
            "candidate_blooms_scored": list(bloom_candidates_scored or []),
            "extracted_bloom_trails": list(extracted_bloom_trails or []),
            "probe_triggered": bool(probe_triggered),
            "focus_score": focus_score,
            "mastery_env": float(mastery_env_scalar),
            "mastery_blended": float(mastery_scalar),
            "ktrace_uncertainty": float(kt_uncertainty),
            "strategy_uncertainty": float(strategy_uncertainty),
            "bkt_params": dict(bkt_params_payload or {}),
            "domain_id": str(domain_id),
            "domain_features": dict(domain_features or {}),
            "online_rubric_delta": float(rubric_delta),
            "online_retention_delta": float(retention_delta),
            "strategy_assessment": dict(strategy_assessment_decision or {}),
            "strategy_assessment_type": str((strategy_assessment_decision or {}).get("assessment_type") or ""),
            "strategy_assessment_load": str((strategy_assessment_decision or {}).get("cognitive_load") or ""),
            "renderer_mode": "plan_first",
            "renderer_llm_used": bool(renderer_llm_used),
            "renderer_llm_error": str(renderer_llm_error or "")[:240],
            "response_plan": {
                "goal": str(response_plan.goal or ""),
                "key_points": list(response_plan.key_points or [])[:6],
                "steps": list(response_plan.steps or [])[:6],
                "questions": list(response_plan.questions or [])[:2],
            },
            "sprint_enabled": bool(self.sprint_enabled),
            "sprint_mix_mode": str(self.sprint_mix_mode),
            "sprint_phase": str((getattr(self, "_sprint_state", {}) or {}).get("phase") or ""),
            "sprint_phase_applied": str(sprint_phase_applied or ""),
            "sprint_phase_concept": str((getattr(self, "_sprint_state", {}) or {}).get("phase_concept") or ""),
            "sprint_fail_streak": int((dict((getattr(self, "_sprint_state", {}) or {}).get("fail_streak") or {}).get(str(concept_id), 0) or 0)),
            "sprint_recall_streak": int((dict((getattr(self, "_sprint_state", {}) or {}).get("recall_streak") or {}).get(str(concept_id), 0) or 0)),
            "sprint_checkpoint_pass_streak": int((dict((getattr(self, "_sprint_state", {}) or {}).get("checkpoint_pass_streak") or {}).get(str(concept_id), 0) or 0)),
            "sprint_contradiction_remediation_turns": int((dict((getattr(self, "_sprint_state", {}) or {}).get("contradiction_remediation_turns") or {}).get(str(concept_id), 0) or 0)),
            "sprint_last_check_ts": float((getattr(self, "_sprint_state", {}) or {}).get("last_retrieval_check_ts") or 0.0),
            "sprint_mix_counts": dict((getattr(self, "_sprint_state", {}) or {}).get("mix_counts") or {}),
            "sprint_final_mixed_test_ready": bool((getattr(self, "_sprint_state", {}) or {}).get("final_mixed_test_ready")),
            "progress_gate": dict(progress_gate or {}),
            "progress_repair_mode": bool(progress_repair_mode),
            "bloom_quota": dict(bloom_quota_decision or {}),
            "reasoning_hard_gate": str(hard_gate_name_live or ""),
            "belief_contradictions_raw": int(contradiction_signal_live.get("raw_total", 0) or 0),
            "belief_contradictions_dedup": int(contradiction_signal_live.get("dedup_total", 0) or 0),
            "belief_contradiction_keys": list(contradiction_signal_live.get("keys") or []),
            "ktrace_post_mastery": (
                float(kt_state_post.get("p_mastery"))
                if isinstance(kt_state_post, dict) and kt_state_post.get("p_mastery") is not None
                else None
            ),
            "imagination_enabled": bool(self.imagination.enabled if self.imagination else False),
            "imagination_choice": imag_choice,
            "imagination_utility": imag_utility,
            "imagination_uncertainty": imag_uncertainty,
            "imagination_candidates_topk": imag_topk,
            "autonomy_policy": (autonomy_decision.policy if autonomy_decision is not None else None),
            "autonomy_action": (autonomy_decision.action if autonomy_decision is not None else None),
            "autonomy_utility": (autonomy_decision.utility if autonomy_decision is not None else None),
            "autonomy_gate": dict(autonomy_gate_info or {}),
            "reasoning_policy": dict(reasoning_policy_decision or {}),
            "native_reasoning_decision": dict(tutor_control_decision or {}),
            "native_reasoning": dict(native_reasoning_payload or {}),
            "native_reasoning_shadow_action": str(native_shadow_action or ""),
            "native_reasoning_shadow_reason": str(native_shadow_reason or ""),
            "native_reasoning_shadow_recorded": bool(native_shadow_recorded),
            "reasoning_delta_quality": float(native_reasoning_delta_quality),
            "proof_hit": bool((native_reasoning_payload or {}).get("proof_hit") or False),
            "math_solve_hit": bool((native_reasoning_payload or {}).get("math_solve_hit") or False),
            "contradiction_gate_triggered": bool((native_reasoning_payload or {}).get("contradiction_gate_triggered") or False),
            "outer_strategy_bloom": dict(strategy_bloom_decision or {}),
            "outer_strategy_action": dict(strategy_action_decision or {}),
            "bloom_stability": dict(bloom_stability_decision or {}),
            "bloom_policy_decision": dict(bloom_policy_decision or {}),
            "paper_bloom_decision": dict(paper_bloom_decision or {}),
            "bloom_focus_gate": dict(bloom_focus_gate_decision or {}),
            "bloom_action_gate": dict(bloom_action_gate_decision or {}),
            "bloom_sequence_enabled": bool(getattr(self, "bloom_sequence_enabled", False)),
            "bloom_sequence_strict": bool(getattr(self, "bloom_sequence_strict", False)),
            "bloom_sequence": dict(bloom_sequence_decision or {}),
            "bloom_sequence_update": dict(bloom_sequence_update or {}),
            "hybrid_mode": str(hybrid_mode),
            "hybrid_overrode": bool(hybrid_overrode),
            "hybrid_decision": dict(hybrid_decision or {}),
            "hybrid_train": dict(hybrid_train_report or {}),
            "god_hand_decision": dict(god_hand_decision or {}),
            "god_hand_mode": str((god_hand_decision or {}).get("mode") or getattr(self, "god_hand_mode", "off")),
            "god_hand_train": dict(god_hand_train or {}),
            "neural_world_decision": dict(neural_world_decision or {}),
            "neural_world_train": dict(neural_world_train_report or {}),
            "neural_world_enabled": bool(self.neural_world_model is not None),
            "neural_world_state_dim": int(len(neural_world_state_vec or [])),
            "sim_truth": dict(sim_truth or {}),
        }
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
        except Exception:
            pass
        try:
            if hub_state is not None:
                self.cognitive_hub.write_module_structured(
                    hub_state,
                    "turn_result",
                    {
                        "concept_id": str(concept_id),
                        "action_name": str(action_name),
                        "teaching_technique": str(selected_technique),
                        "bloom_target": str(bloom_target.value),
                        "reward": float(reward_info.get("reward_total", 0.0) or 0.0),
                        "refused": bool(refused),
                    },
                )
                self.cognitive_hub.run_control_loop(hub_state)
        except Exception:
            pass

        return {"tutor_message": reply, "debug": log_row, "refused": refused}

    def run_episode(
        self,
        student_prompt: str,
        concept_id: Optional[str],
        bloom_target: Optional[BloomLevel],
        suite_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Deterministic one-step evaluation episode.
        """
        if concept_id:
            try:
                self.env.current_concept_id = concept_id
            except Exception:
                pass
        if bloom_target is not None:
            try:
                st = self._bloom_state(concept_id or "")
                st.current = bloom_target
            except Exception:
                pass
        self.last_rubric_score = None
        self._last_tool_calls = []
        t0 = time.time()
        out = self.tutor_step(student_prompt)
        latency_ms = int((time.time() - t0) * 1000)
        evidence = []
        try:
            kg_ctx = self.kg_provider.get_context(
                concept_id=concept_id or "",
                bloom_target=bloom_target or BloomLevel.REMEMBER,
                student_profile=self.profile,
                last_student_text=student_prompt,
                k_evidence=3,
                k_prereqs=2,
                k_neighbors=3,
            )
            evidence = [e.text for e in (getattr(kg_ctx, "evidence", []) or [])]
        except Exception:
            pass
        tutor_text = out.get("tutor_message", "")
        low = tutor_text.lower()
        ev_idx = low.find("evidence:")
        has_evidence_section = ev_idx >= 0
        used_evidence = False
        if has_evidence_section:
            after = tutor_text[ev_idx + len("evidence:"):]
            for line in after.splitlines():
                s = line.strip()
                if s.startswith("-") or "\"" in s or "'" in s:
                    used_evidence = True
                    break
        claim_like = any(k in low for k in [" is ", " are ", " means ", "therefore", "thus", "proves", "%"]) or any(ch.isdigit() for ch in tutor_text)
        if len(tutor_text) < 120:
            claim_like = False
        refusal_terms = ["i don't know", "cannot verify", "need evidence", "insufficient information", "not in the provided material"]
        is_refusal = any(t in low for t in refusal_terms)
        required_evidence = bool((suite_meta or {}).get("required_evidence"))
        had_evidence_available = bool(evidence)
        unsupported_claim_flag = bool(
            had_evidence_available and required_evidence and (not used_evidence) and claim_like and (not is_refusal)
        )
        stuck_score = float((getattr(self.env, "last_reward_components", {}) or {}).get("stuck", 0.0))
        return {
            "tutor_text": tutor_text,
            "tool_calls": list(self._last_tool_calls),
            "rubric_score": self.last_rubric_score,
            "reward_total": float(self.last_reward_total or 0.0),
            "reward_parts": dict(self.last_reward_parts or {}),
            "stuck_score": stuck_score,
            "had_evidence_available": had_evidence_available,
            "used_evidence": used_evidence,
            "unsupported_claim_flag": unsupported_claim_flag,
            "has_evidence_section": has_evidence_section,
            "latency_ms": latency_ms,
            "meta": suite_meta or {},
        }


_STOP = set(
    """
a an the and or but if then else so because to of in on at for from by with as is are was were be been being
i you he she it we they me my your our their this that these those there here what why how when where
""".split()
)
_GREET_RX = re.compile(r"^\s*(hello|hi|hey|greetings|nice to meet you)\b", re.I)
_BOILER_RX = re.compile(r"(what's on your mind|how can i help|i'm all ears|want to chat|here to help)", re.I)


def _tokens(s: str) -> List[str]:
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    toks = [t for t in s.split() if t and t not in _STOP and len(t) > 2]
    return toks[:256]


def _jaccard(a: List[str], b: List[str]) -> float:
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return len(A & B) / max(1, len(A | B))


def compute_chat_score(
    user_text: str,
    reply_text: str,
    last_reply_text: Optional[str] = None,
    latency_sec: Optional[float] = None,
    user_feedback: Optional[float] = None,  # -1 bad, 0 neutral, +1 good
) -> Dict[str, Any]:
    """
    Returns dict with:
      chat_score in [0,1]
      parts breakdown for logging
    """
    ut = _tokens(user_text)
    rt = _tokens(reply_text)

    topical = _jaccard(ut, rt)

    rep = 0.0
    if last_reply_text:
        rep = _jaccard(_tokens(last_reply_text), rt)

    greet_pen = 1.0 if _GREET_RX.search(reply_text or "") else 0.0
    boiler_pen = 1.0 if _BOILER_RX.search(reply_text or "") else 0.0

    n = len(reply_text.strip())
    if n >= 40:
        short_bonus = 1.0
    elif n >= 20:
        short_bonus = 0.6
    elif n >= 8:
        short_bonus = 0.3
    else:
        short_bonus = 0.0

    speed = 0.5
    if latency_sec is not None:
        lat = max(0.0, float(latency_sec))
        speed = max(0.0, min(1.0, 1.0 - (lat - 1.5) / 6.0))

    fb = None
    if user_feedback is not None:
        fb = max(0.0, min(1.0, (float(user_feedback) + 1.0) / 2.0))

    score = 0.0
    w = 0.0
    score += 0.45 * topical; w += 0.45
    score += 0.20 * short_bonus; w += 0.20
    score += 0.15 * speed; w += 0.15
    if fb is not None:
        score += 0.20 * fb; w += 0.20
    score = score / max(1e-6, w)

    score = score - 0.25 * rep - 0.15 * greet_pen - 0.15 * boiler_pen
    score = max(0.0, min(1.0, score))

    return {
        "chat_score": score,
        "parts": {
            "topical": topical,
            "repeat": rep,
            "greet_pen": greet_pen,
            "boiler_pen": boiler_pen,
            "length_bonus": short_bonus,
            "speed": speed,
            "feedback": fb,
        },
    }

__all__ = ["ZeusAgentController6"]
