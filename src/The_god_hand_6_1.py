"this is the top level controller , it has the final say and its the final judge of all signals "
from __future__ import annotations

import hashlib
import json
import os
import random
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GodHandMode = Literal["off", "shadow", "advisory", "primary"]

DEFAULT_BLOOM_VOCAB: Tuple[str, ...] = (
    "remember",
    "understand",
    "apply",
    "analyze",
    "evaluate",
    "create",
)

DEFAULT_SEMANTIC_REQUEST_VOCAB: Tuple[str, ...] = (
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
)

DEFAULT_SEMANTIC_ANSWER_MODES: Tuple[str, ...] = (
    "direct_answer",
    "lesson_explain",
    "continue_lesson",
    "assessment",
)

DEFAULT_SEMANTIC_DEPTHS: Tuple[str, ...] = (
    "low",
    "medium",
    "high",
)

DEFAULT_ADVISOR_VOCAB: Tuple[str, ...] = (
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
)

_EPS = 1e-8


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _safe_mean(xs: Iterable[float], default: float = 0.0) -> float:
    vals = [float(x) for x in xs]
    if not vals:
        return float(default)
    return float(sum(vals) / max(1, len(vals)))


def _safe_max(xs: Iterable[float], default: float = 0.0) -> float:
    vals = [float(x) for x in xs]
    if not vals:
        return float(default)
    return float(max(vals))


def _safe_min(xs: Iterable[float], default: float = 0.0) -> float:
    vals = [float(x) for x in xs]
    if not vals:
        return float(default)
    return float(min(vals))


def _torch_load_compat(path: str, *, map_location: Any):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="You are using `torch.load` with `weights_only=False`",
                category=FutureWarning,
            )
            return torch.load(path, map_location=map_location, weights_only=False)


def _norm_count(x: float, scale: float) -> float:
    return _clamp(float(x) / max(1.0, float(scale)), 0.0, 1.0)


def _norm_signed(x: float, scale: float = 1.0) -> float:
    return _clamp(float(x) / max(1e-6, float(scale)), -1.0, 1.0)


def _normalize_score(raw: Any) -> float:
    try:
        v = float(raw)
    except Exception:
        return 0.0
    if -1.0 <= v <= 1.0:
        return float(v)
    return float(v / (1.0 + abs(v)))


def _stable_hash_bytes(text: str) -> bytes:
    s = str(text or "").strip().lower().encode("utf-8", errors="ignore")
    return hashlib.blake2b(s, digest_size=32).digest()


def _hash_features(text: str, dim: int) -> List[float]:
    raw = _stable_hash_bytes(text)
    if dim <= 0:
        return []
    vals: List[float] = []
    idx = 0
    while len(vals) < dim:
        if idx >= len(raw):
            raw = hashlib.blake2b(raw, digest_size=32).digest()
            idx = 0
        vals.append((float(raw[idx]) / 127.5) - 1.0)
        idx += 1
    return vals


def _aggregate_hash_features(items: Sequence[str], dim: int) -> List[float]:
    if dim <= 0:
        return []
    rows = [_hash_features(str(x), dim) for x in items if str(x).strip()]
    if not rows:
        return [0.0] * dim
    out = [0.0] * dim
    for row in rows:
        for i, v in enumerate(row):
            out[i] += float(v)
    inv = 1.0 / max(1.0, float(len(rows)))
    return [float(x * inv) for x in out]


def _one_hot(name: str, vocab: Sequence[str]) -> List[float]:
    key = str(name or "").strip().lower()
    return [1.0 if key == str(v).strip().lower() else 0.0 for v in vocab]


def _one_hot_index(index: int, size: int) -> List[float]:
    out = [0.0] * max(0, int(size))
    if 0 <= int(index) < len(out):
        out[int(index)] = 1.0
    return out


def _top_numeric_values(data: Optional[Dict[str, Any]], limit: int) -> List[float]:
    out: List[Tuple[str, float]] = []
    for k, v in sorted((data or {}).items(), key=lambda kv: str(kv[0])):
        if isinstance(v, bool):
            out.append((str(k), 1.0 if v else 0.0))
        elif isinstance(v, (int, float)):
            out.append((str(k), float(v)))
    vals = [float(v) for _, v in out[: max(0, int(limit))]]
    if len(vals) < limit:
        vals.extend([0.0] * (limit - len(vals)))
    return vals


def _dict_true_fraction(data: Optional[Dict[str, Any]]) -> float:
    if not data:
        return 0.0
    total = 0
    true_count = 0
    for v in data.values():
        if isinstance(v, bool):
            total += 1
            if v:
                true_count += 1
    if total <= 0:
        return 0.0
    return float(true_count / total)


def _softmax_probs(logits: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    x = logits
    if mask is not None:
        x = x.masked_fill(mask <= 0, -1e9)
    return torch.softmax(x, dim=-1)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError("expected [B, T, D] tensor")
    m = mask.to(dtype=x.dtype).unsqueeze(-1)
    num = (x * m).sum(dim=1)
    den = m.sum(dim=1).clamp_min(1.0)
    return num / den


@dataclass(slots=True)
class TutorHistoryTurn:
    ts: float
    action_id: int
    action_name: str
    concept_id: str
    bloom_target: str
    reward_total: float = 0.0
    rubric_score: float = 0.5
    mastery: float = 0.0
    uncertainty: float = 0.5
    stuck_score: float = 0.0
    latency_sec: float = 0.0
    pending_assessment: bool = False
    direct_question: bool = False
    semantic_request_type: str = "unknown"


@dataclass(slots=True)
class CandidateAction:
    action_id: int
    action_name: str
    base_score: float = 0.0
    allowed: bool = True
    assessment_mode: str = "none"
    response_style: str = "standard"
    retrieval_scope: str = "concept"
    source_tags: List[str] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CandidateBloom:
    bloom: str
    base_score: float = 0.0
    allowed: bool = True
    source_tags: List[str] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AdvisorVote:
    advisor_name: str
    action_scores: Dict[int, float] = field(default_factory=dict)
    bloom_scores: Dict[str, float] = field(default_factory=dict)
    action_uncertainty: Dict[int, float] = field(default_factory=dict)
    bloom_uncertainty: Dict[str, float] = field(default_factory=dict)
    preferred_action_ids: List[int] = field(default_factory=list)
    preferred_blooms: List[str] = field(default_factory=list)
    confidence: float = 0.5
    uncertainty: float = 0.5
    hard_constraints: Dict[str, Any] = field(default_factory=dict)
    aux_features: Dict[str, float] = field(default_factory=dict)
    rationale: List[str] = field(default_factory=list)


@dataclass(slots=True)
class RolloutEstimate:
    action_id: int
    bloom: str
    horizon_steps: int
    source_model: str
    expected_reward: float = 0.0
    expected_mastery_delta: float = 0.0
    expected_rubric_delta: float = 0.0
    expected_stuck_delta: float = 0.0
    expected_latency_sec: float = 0.0
    uncertainty: float = 0.5
    rollout_features: Dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class TutorDecisionState:
    ts: float
    profile_id: str
    session_id: str
    mode: str
    concept_id: str
    concept_title: str
    domain_id: str
    current_bloom: str
    semantic_request_type: str
    semantic_answer_mode: str
    semantic_depth: str
    explanation_style: str
    force_explain: bool
    pending_assessment: bool
    mastery: float
    uncertainty: float
    focus_score: float
    fatigue_score: float
    stuck_score: float
    reward_ema: float
    last_rubric_score: float
    prereq_gap_prob: float
    prereq_count: int
    evidence_count: int
    concept_depth: int
    step_in_episode: int
    time_in_session_min: float
    rag_score: float
    belief_confidence: float
    belief_contradictions_total: int
    reasoning_confidence: float
    tool_error_rate: float
    history: List[TutorHistoryTurn] = field(default_factory=list)
    dense_features: Dict[str, float] = field(default_factory=dict)
    sparse_features: Dict[str, str] = field(default_factory=dict)
    flags: Dict[str, bool] = field(default_factory=dict)


@dataclass(slots=True)
class RankedAction:
    action_id: int
    action_name: str
    score: float
    probability: float
    uncertainty: float


@dataclass(slots=True)
class RankedBloom:
    bloom: str
    score: float
    probability: float
    uncertainty: float


@dataclass(slots=True)
class DecisionOutcome:
    reward_total: float
    quality: float
    rubric_score: float
    mastery_after: float
    uncertainty_after: float
    stuck_after: float
    latency_sec: float
    grounded: bool = True
    unsupported: bool = False
    trap_hit: bool = False
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GodHandDecision:
    ts: float
    mode: GodHandMode
    baseline_action_id: int
    baseline_action_name: str
    baseline_bloom: str
    network_action_id: int
    network_action_name: str
    network_bloom: str
    final_action_id: int
    final_action_name: str
    final_bloom: str
    override_applied: bool
    policy_confidence: float
    uncertainty: float
    value_estimate: float
    advisor_weights: Dict[str, float] = field(default_factory=dict)
    ranked_actions: List[RankedAction] = field(default_factory=list)
    ranked_blooms: List[RankedBloom] = field(default_factory=list)
    gates: Dict[str, float] = field(default_factory=dict)
    rationale: List[str] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GodHandTrainingExample:
    state: TutorDecisionState
    action_candidates: List[CandidateAction]
    bloom_candidates: List[CandidateBloom]
    advisor_votes: List[AdvisorVote]
    rollout_estimates: List[RolloutEstimate]
    decision: GodHandDecision
    outcome: DecisionOutcome
    teacher_action_id: Optional[int] = None
    teacher_bloom: Optional[str] = None
    next_state: Optional[TutorDecisionState] = None
    weight: float = 1.0


@dataclass(slots=True)
class GodHandConfig:
    mode: GodHandMode = "shadow"
    history_len: int = 8
    hidden_dim: int = 384
    num_residual_blocks: int = 6
    dropout: float = 0.10
    replay_size: int = 32768
    batch_size: int = 64
    train_every: int = 2
    min_replay_to_train: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    override_confidence_min: float = 0.60
    override_uncertainty_max: float = 0.40
    action_margin_min: float = 0.04
    bloom_margin_min: float = 0.02
    save_every_steps: int = 50
    save_path: str = "models/The_god_hand_6_1.pt"
    replay_path: str = "models/The_god_hand_6_1_replay.pt"
    advisor_weight_default: float = 1.0
    advisor_weight_table: Dict[str, float] = field(default_factory=dict)
    arbitration_enabled: bool = True


@dataclass(slots=True)
class GodHandBatch:
    dense_state: torch.Tensor
    history_dense: torch.Tensor
    history_mask: torch.Tensor
    advisor_tensor: torch.Tensor
    advisor_mask: torch.Tensor
    action_tensor: torch.Tensor
    action_mask: torch.Tensor
    bloom_tensor: torch.Tensor
    bloom_mask: torch.Tensor


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.dropout(self.fc2(h))
        return x + h


class TheGodHandNet(nn.Module):
    def __init__(
        self,
        *,
        dense_state_dim: int,
        history_feature_dim: int,
        advisor_feature_dim: int,
        action_feature_dim: int,
        bloom_feature_dim: int,
        hidden_dim: int = 384,
        num_residual_blocks: int = 6,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.state_encoder = nn.Sequential(
            nn.Linear(int(dense_state_dim), self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.history_encoder = nn.Sequential(
            nn.Linear(int(history_feature_dim), self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.advisor_encoder = nn.Sequential(
            nn.Linear(int(advisor_feature_dim), self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(int(action_feature_dim), self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.bloom_encoder = nn.Sequential(
            nn.Linear(int(bloom_feature_dim), self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.advisor_query = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.advisor_gate = nn.Linear(self.hidden_dim, 1)
        self.fusion_in = nn.Linear(self.hidden_dim * 3, self.hidden_dim)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(self.hidden_dim, float(dropout)) for _ in range(max(1, int(num_residual_blocks)))]
        )
        self.action_fuse = nn.Linear(self.hidden_dim * 3, self.hidden_dim)
        self.action_out = nn.Linear(self.hidden_dim, 1)
        self.bloom_fuse = nn.Linear(self.hidden_dim * 3, self.hidden_dim)
        self.bloom_out = nn.Linear(self.hidden_dim, 1)
        self.value_head = nn.Linear(self.hidden_dim, 1)
        self.uncertainty_head = nn.Linear(self.hidden_dim, 1)

    def forward(self, batch: GodHandBatch) -> Dict[str, torch.Tensor]:
        state_repr = self.state_encoder(batch.dense_state)
        hist_seq = self.history_encoder(batch.history_dense)
        hist_repr = _masked_mean(hist_seq, batch.history_mask)

        advisor_seq = self.advisor_encoder(batch.advisor_tensor)
        query = self.advisor_query(state_repr).unsqueeze(1)
        advisor_gate_logits = self.advisor_gate(torch.tanh(advisor_seq + query)).squeeze(-1)
        advisor_gate_logits = advisor_gate_logits.masked_fill(batch.advisor_mask <= 0, -1e9)
        advisor_weights = torch.softmax(advisor_gate_logits, dim=-1)
        advisor_weights = advisor_weights * batch.advisor_mask
        advisor_den = advisor_weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        advisor_weights = advisor_weights / advisor_den
        advisor_repr = torch.sum(advisor_seq * advisor_weights.unsqueeze(-1), dim=1)

        fused = self.fusion_in(torch.cat([state_repr, hist_repr, advisor_repr], dim=-1))
        fused = F.gelu(fused)
        for block in self.blocks:
            fused = block(fused)

        action_repr = self.action_encoder(batch.action_tensor)
        action_global = fused.unsqueeze(1).expand(-1, action_repr.size(1), -1)
        action_joint = torch.cat([action_repr, action_global, action_repr * action_global], dim=-1)
        action_hidden = F.gelu(self.action_fuse(action_joint))
        action_logits = self.action_out(action_hidden).squeeze(-1)
        action_logits = action_logits.masked_fill(batch.action_mask <= 0, -1e9)

        bloom_repr = self.bloom_encoder(batch.bloom_tensor)
        bloom_global = fused.unsqueeze(1).expand(-1, bloom_repr.size(1), -1)
        bloom_joint = torch.cat([bloom_repr, bloom_global, bloom_repr * bloom_global], dim=-1)
        bloom_hidden = F.gelu(self.bloom_fuse(bloom_joint))
        bloom_logits = self.bloom_out(bloom_hidden).squeeze(-1)
        bloom_logits = bloom_logits.masked_fill(batch.bloom_mask <= 0, -1e9)

        value = self.value_head(fused).squeeze(-1)
        uncertainty = torch.sigmoid(self.uncertainty_head(fused).squeeze(-1))
        return {
            "action_logits": action_logits,
            "bloom_logits": bloom_logits,
            "value": value,
            "uncertainty": uncertainty,
            "advisor_weights": advisor_weights,
        }

class TheGodHand61:
    """
    Learned executive controller that arbitrates between Zeus advisor modules.

    It consumes structured tutoring state, advisor votes, and rollout estimates,
    then returns a final action/Bloom decision under one of:
    - shadow: observe only
    - advisory: override only when confidence gates pass
    - primary: prefer network decision when ready, still subject to gates
    """

    _STATE_HASH_DIM = 6
    _TEXT_HASH_DIM = 4
    _DENSE_EXTRA_LIMIT = 12
    _ACTION_NUMERIC_LIMIT = 12
    _BLOOM_NUMERIC_LIMIT = 8
    _ADVISOR_NUMERIC_LIMIT = 8

    def __init__(
        self,
        *,
        action_vocab_size: int,
        bloom_vocab: Sequence[str],
        advisor_vocab: Sequence[str],
        device: str = "cpu",
        config: Optional[GodHandConfig] = None,
    ) -> None:
        self.device = torch.device(device)
        self.config = config or GodHandConfig()
        self.mode: GodHandMode = str(self.config.mode)
        self.action_vocab_size = max(1, int(action_vocab_size))
        self.bloom_vocab = tuple(str(x).strip().lower() for x in (bloom_vocab or DEFAULT_BLOOM_VOCAB))
        self.advisor_vocab = tuple(str(x).strip().lower() for x in (advisor_vocab or DEFAULT_ADVISOR_VOCAB))
        self._advisor_index = {name: i for i, name in enumerate(self.advisor_vocab)}
        self.profile_id = "default"
        self.rng = random.Random(0)
        self.total_observations = 0
        self.total_train_steps = 0
        self.total_updates = 0
        self.last_train_report: Dict[str, float] = {}
        self._loaded_checkpoint = False
        self._last_save_step = 0
        self.replay: List[GodHandTrainingExample] = []

        self.semantic_request_vocab = DEFAULT_SEMANTIC_REQUEST_VOCAB
        self.semantic_answer_vocab = DEFAULT_SEMANTIC_ANSWER_MODES
        self.semantic_depth_vocab = DEFAULT_SEMANTIC_DEPTHS

        self.dense_state_dim = (
            24
            + len(self.bloom_vocab)
            + len(self.semantic_request_vocab)
            + len(self.semantic_answer_vocab)
            + len(self.semantic_depth_vocab)
            + (self._STATE_HASH_DIM * 6)
            + self._DENSE_EXTRA_LIMIT
            + 4
        )
        self.history_feature_dim = (
            10
            + self.action_vocab_size
            + len(self.bloom_vocab)
            + len(self.semantic_request_vocab)
            + (self._TEXT_HASH_DIM * 2)
        )
        self.advisor_feature_dim = (
            len(self.advisor_vocab) + 1 + 14 + self._ADVISOR_NUMERIC_LIMIT
        )
        self.action_feature_dim = (
            self.action_vocab_size
            + 14
            + (self._TEXT_HASH_DIM * 5)
            + self._ACTION_NUMERIC_LIMIT
        )
        self.bloom_feature_dim = (
            len(self.bloom_vocab)
            + 13
            + self._TEXT_HASH_DIM
            + self._BLOOM_NUMERIC_LIMIT
        )

        self.net = TheGodHandNet(
            dense_state_dim=self.dense_state_dim,
            history_feature_dim=self.history_feature_dim,
            advisor_feature_dim=self.advisor_feature_dim,
            action_feature_dim=self.action_feature_dim,
            bloom_feature_dim=self.bloom_feature_dim,
            hidden_dim=int(self.config.hidden_dim),
            num_residual_blocks=int(self.config.num_residual_blocks),
            dropout=float(self.config.dropout),
        ).to(self.device)
        self.opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=float(self.config.learning_rate),
            weight_decay=float(self.config.weight_decay),
        )

        self.arbitration_enabled = bool(self.config.arbitration_enabled)
        try:
            self._arb_default_weight = float(os.environ.get("THRONGLET_GODHAND_ADVISOR_WEIGHT_DEFAULT", self.config.advisor_weight_default))
        except Exception:
            self._arb_default_weight = float(self.config.advisor_weight_default)
        self._arb_weights = self._load_arbitration_weights()

        self.load(self.config.save_path)

    def set_profile_id(self, profile_id: str) -> None:
        self.profile_id = str(profile_id or "default")

    def is_ready(self) -> bool:
        if self._loaded_checkpoint:
            return True
        return bool(self.total_train_steps > 0 or len(self.replay) >= max(64, int(self.config.min_replay_to_train)))

    def _load_arbitration_weights(self) -> Dict[str, float]:
        weights: Dict[str, float] = {}
        for k, v in (self.config.advisor_weight_table or {}).items():
            try:
                weights[str(k).strip().lower()] = float(v)
            except Exception:
                continue
        raw = str(os.environ.get("THRONGLET_GODHAND_ADVISOR_WEIGHTS", "") or "").strip()
        if raw:
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict):
                    for k, v in payload.items():
                        try:
                            weights[str(k).strip().lower()] = float(v)
                        except Exception:
                            continue
            except Exception:
                pass
        return weights

    def _arb_weight(self, advisor_name: str) -> float:
        key = str(advisor_name or "").strip().lower()
        if key in self._arb_weights:
            return float(self._arb_weights.get(key, self._arb_default_weight))
        return float(self._arb_default_weight)

    def _ensure_action_candidates(self, candidates: Sequence[CandidateAction]) -> List[CandidateAction]:
        rows = [c for c in candidates if isinstance(c, CandidateAction)]
        if rows:
            return rows
        return [CandidateAction(action_id=0, action_name="ACTION_0", allowed=True)]

    def _ensure_bloom_candidates(self, candidates: Sequence[CandidateBloom]) -> List[CandidateBloom]:
        rows = [c for c in candidates if isinstance(c, CandidateBloom)]
        if rows:
            return rows
        default_bloom = self.bloom_vocab[0] if self.bloom_vocab else "remember"
        return [CandidateBloom(bloom=default_bloom, allowed=True)]

    def _rollout_maps(
        self,
        rollout_estimates: Sequence[RolloutEstimate],
    ) -> Tuple[Dict[int, Dict[str, float]], Dict[str, Dict[str, float]]]:
        by_action: Dict[int, List[RolloutEstimate]] = {}
        by_bloom: Dict[str, List[RolloutEstimate]] = {}
        for row in rollout_estimates:
            if not isinstance(row, RolloutEstimate):
                continue
            by_action.setdefault(int(row.action_id), []).append(row)
            by_bloom.setdefault(str(row.bloom or "").strip().lower(), []).append(row)

        def _agg(rows: List[RolloutEstimate]) -> Dict[str, float]:
            if not rows:
                return {
                    "reward": 0.0,
                    "mastery": 0.0,
                    "rubric": 0.0,
                    "stuck": 0.0,
                    "latency": 0.0,
                    "uncertainty": 0.5,
                    "count": 0.0,
                }
            return {
                "reward": _safe_mean(r.expected_reward for r in rows),
                "mastery": _safe_mean(r.expected_mastery_delta for r in rows),
                "rubric": _safe_mean(r.expected_rubric_delta for r in rows),
                "stuck": _safe_mean(r.expected_stuck_delta for r in rows),
                "latency": _safe_mean(r.expected_latency_sec for r in rows),
                "uncertainty": _safe_mean((r.uncertainty for r in rows), default=0.5),
                "count": float(len(rows)),
            }

        return (
            {k: _agg(v) for k, v in by_action.items()},
            {k: _agg(v) for k, v in by_bloom.items()},
        )

    def _arbitrate(
        self,
        *,
        action_candidates: Sequence[CandidateAction],
        bloom_candidates: Sequence[CandidateBloom],
        advisor_votes: Sequence[AdvisorVote],
        rollout_estimates: Sequence[RolloutEstimate],
    ) -> Dict[str, Any]:
        if not self.arbitration_enabled:
            return {"enabled": False}
        actions = self._ensure_action_candidates(action_candidates)
        blooms = self._ensure_bloom_candidates(bloom_candidates)
        rollouts_by_action, rollouts_by_bloom = self._rollout_maps(rollout_estimates)

        def _agg_action(cand: CandidateAction) -> Dict[str, Any]:
            total = 0.0
            weight_sum = 0.0
            sources: Dict[str, Dict[str, float]] = {}
            # Optional baseline hint if provided.
            if float(cand.base_score or 0.0) != 0.0:
                score = _normalize_score(float(cand.base_score))
                w = self._arb_weight("baseline")
                if w != 0.0:
                    total += w * score
                    weight_sum += abs(w)
                    sources["baseline"] = {"score": score, "weight": w, "weighted": w * score}
            for vote in advisor_votes:
                if not isinstance(vote, AdvisorVote):
                    continue
                score = None
                if int(cand.action_id) in vote.action_scores:
                    score = _normalize_score(vote.action_scores.get(int(cand.action_id), 0.0))
                elif int(cand.action_id) in set(int(x) for x in vote.preferred_action_ids):
                    score = 1.0
                if score is None:
                    continue
                w = self._arb_weight(vote.advisor_name) * _clamp(float(vote.confidence), 0.0, 1.0)
                if w == 0.0:
                    continue
                total += w * float(score)
                weight_sum += abs(w)
                sources[str(vote.advisor_name)] = {"score": float(score), "weight": float(w), "weighted": float(w * score)}
            ro = rollouts_by_action.get(int(cand.action_id), {})
            if ro:
                score = _normalize_score(float(ro.get("reward", 0.0)))
                w = self._arb_weight("rollout")
                if w != 0.0:
                    total += w * score
                    weight_sum += abs(w)
                    sources["rollout"] = {"score": score, "weight": w, "weighted": w * score}
            agg = float(total / max(_EPS, weight_sum)) if weight_sum > 0.0 else 0.0
            return {"score": agg, "sources": sources, "weight_sum": weight_sum}

        def _agg_bloom(cand: CandidateBloom) -> Dict[str, Any]:
            total = 0.0
            weight_sum = 0.0
            sources: Dict[str, Dict[str, float]] = {}
            if float(cand.base_score or 0.0) != 0.0:
                score = _normalize_score(float(cand.base_score))
                w = self._arb_weight("baseline")
                if w != 0.0:
                    total += w * score
                    weight_sum += abs(w)
                    sources["baseline"] = {"score": score, "weight": w, "weighted": w * score}
            bloom_key = str(cand.bloom or "").strip().lower()
            for vote in advisor_votes:
                if not isinstance(vote, AdvisorVote):
                    continue
                score = None
                if bloom_key in {str(k).strip().lower() for k in vote.bloom_scores.keys()}:
                    for k, v in vote.bloom_scores.items():
                        if str(k).strip().lower() == bloom_key:
                            score = _normalize_score(v)
                            break
                elif bloom_key in {str(x).strip().lower() for x in vote.preferred_blooms}:
                    score = 1.0
                if score is None:
                    continue
                w = self._arb_weight(vote.advisor_name) * _clamp(float(vote.confidence), 0.0, 1.0)
                if w == 0.0:
                    continue
                total += w * float(score)
                weight_sum += abs(w)
                sources[str(vote.advisor_name)] = {"score": float(score), "weight": float(w), "weighted": float(w * score)}
            ro = rollouts_by_bloom.get(bloom_key, {})
            if ro:
                score = _normalize_score(float(ro.get("reward", 0.0)))
                w = self._arb_weight("rollout")
                if w != 0.0:
                    total += w * score
                    weight_sum += abs(w)
                    sources["rollout"] = {"score": score, "weight": w, "weighted": w * score}
            agg = float(total / max(_EPS, weight_sum)) if weight_sum > 0.0 else 0.0
            return {"score": agg, "sources": sources, "weight_sum": weight_sum}

        action_rows = {int(c.action_id): _agg_action(c) for c in actions}
        bloom_rows = {str(c.bloom or "").strip().lower(): _agg_bloom(c) for c in blooms}

        def _top_source(row: Dict[str, Any]) -> str:
            sources = row.get("sources") or {}
            if not sources:
                return ""
            best = max(sources.items(), key=lambda kv: float(kv[1].get("weighted", 0.0)))
            return str(best[0])

        chosen_action_id = None
        if action_rows:
            chosen_action_id = max(action_rows.items(), key=lambda kv: float(kv[1].get("score", 0.0)))[0]
        chosen_bloom = None
        if bloom_rows:
            chosen_bloom = max(bloom_rows.items(), key=lambda kv: float(kv[1].get("score", 0.0)))[0]

        action_name_map = {int(c.action_id): str(c.action_name) for c in actions}
        return {
            "enabled": True,
            "weights": {"default": float(self._arb_default_weight), "table": dict(self._arb_weights)},
            "actions": action_rows,
            "blooms": bloom_rows,
            "action_choice": {
                "action_id": (int(chosen_action_id) if chosen_action_id is not None else None),
                "action_name": action_name_map.get(int(chosen_action_id), "") if chosen_action_id is not None else "",
                "score": (float(action_rows.get(int(chosen_action_id), {}).get("score", 0.0)) if chosen_action_id is not None else 0.0),
                "top_source": _top_source(action_rows.get(int(chosen_action_id), {})) if chosen_action_id is not None else "",
            },
            "bloom_choice": {
                "bloom": (str(chosen_bloom) if chosen_bloom is not None else ""),
                "score": (float(bloom_rows.get(str(chosen_bloom), {}).get("score", 0.0)) if chosen_bloom is not None else 0.0),
                "top_source": _top_source(bloom_rows.get(str(chosen_bloom), {})) if chosen_bloom is not None else "",
            },
        }

    def _advisor_action_stats(
        self,
        action_id: int,
        advisor_votes: Sequence[AdvisorVote],
    ) -> Dict[str, float]:
        scores: List[float] = []
        weighted_scores: List[float] = []
        uncs: List[float] = []
        pref = 0.0
        total = 0.0
        conf_total = 0.0
        for vote in advisor_votes:
            if not isinstance(vote, AdvisorVote):
                continue
            total += 1.0
            conf_total += float(vote.confidence)
            if int(action_id) in set(int(x) for x in vote.preferred_action_ids):
                pref += 1.0
            if int(action_id) in vote.action_scores:
                sc = float(vote.action_scores.get(int(action_id), 0.0) or 0.0)
                scores.append(sc)
                weighted_scores.append(sc * float(vote.confidence))
            if int(action_id) in vote.action_uncertainty:
                uncs.append(float(vote.action_uncertainty.get(int(action_id), 0.5) or 0.5))
            else:
                uncs.append(float(vote.uncertainty))
        mean_score = _safe_mean(scores, default=0.0)
        top_score = _safe_max(scores, default=0.0)
        low_score = _safe_min(scores, default=0.0)
        return {
            "mean_score": mean_score,
            "top_score": top_score,
            "score_gap": top_score - low_score,
            "mean_uncertainty": _safe_mean(uncs, default=0.5),
            "preference_rate": (pref / total) if total > 0.0 else 0.0,
            "weighted_mean_score": (float(sum(weighted_scores) / max(_EPS, conf_total)) if weighted_scores else 0.0),
        }

    def _advisor_bloom_stats(
        self,
        bloom: str,
        advisor_votes: Sequence[AdvisorVote],
    ) -> Dict[str, float]:
        key = str(bloom or "").strip().lower()
        scores: List[float] = []
        weighted_scores: List[float] = []
        uncs: List[float] = []
        pref = 0.0
        total = 0.0
        conf_total = 0.0
        for vote in advisor_votes:
            if not isinstance(vote, AdvisorVote):
                continue
            total += 1.0
            conf_total += float(vote.confidence)
            if key in {str(x).strip().lower() for x in vote.preferred_blooms}:
                pref += 1.0
            if key in vote.bloom_scores:
                sc = float(vote.bloom_scores.get(key, 0.0) or 0.0)
                scores.append(sc)
                weighted_scores.append(sc * float(vote.confidence))
            else:
                for raw_key, raw_value in vote.bloom_scores.items():
                    if str(raw_key).strip().lower() == key:
                        sc = float(raw_value or 0.0)
                        scores.append(sc)
                        weighted_scores.append(sc * float(vote.confidence))
                        break
            if key in vote.bloom_uncertainty:
                uncs.append(float(vote.bloom_uncertainty.get(key, 0.5) or 0.5))
            else:
                for raw_key, raw_value in vote.bloom_uncertainty.items():
                    if str(raw_key).strip().lower() == key:
                        uncs.append(float(raw_value or 0.5))
                        break
                else:
                    uncs.append(float(vote.uncertainty))
        mean_score = _safe_mean(scores, default=0.0)
        top_score = _safe_max(scores, default=0.0)
        low_score = _safe_min(scores, default=0.0)
        return {
            "mean_score": mean_score,
            "top_score": top_score,
            "score_gap": top_score - low_score,
            "mean_uncertainty": _safe_mean(uncs, default=0.5),
            "preference_rate": (pref / total) if total > 0.0 else 0.0,
            "weighted_mean_score": (float(sum(weighted_scores) / max(_EPS, conf_total)) if weighted_scores else 0.0),
        }

    def _encode_state_dense(self, state: TutorDecisionState) -> List[float]:
        dense = [
            _clamp(state.mastery, 0.0, 1.0),
            _clamp(state.uncertainty, 0.0, 1.0),
            _clamp(state.focus_score, 0.0, 1.0),
            _clamp(state.fatigue_score, 0.0, 1.0),
            _clamp(state.stuck_score, 0.0, 1.0),
            _norm_signed(state.reward_ema, 1.0),
            _clamp(state.last_rubric_score, 0.0, 1.0),
            _clamp(state.prereq_gap_prob, 0.0, 1.0),
            _norm_count(state.prereq_count, 12.0),
            _norm_count(state.evidence_count, 20.0),
            _norm_count(state.concept_depth, 12.0),
            _norm_count(state.step_in_episode, 60.0),
            _norm_count(state.time_in_session_min, 180.0),
            _clamp(state.rag_score, 0.0, 1.0),
            _clamp(state.belief_confidence, 0.0, 1.0),
            _norm_count(state.belief_contradictions_total, 8.0),
            _clamp(state.reasoning_confidence, 0.0, 1.0),
            _clamp(state.tool_error_rate, 0.0, 1.0),
            1.0 if state.force_explain else 0.0,
            1.0 if state.pending_assessment else 0.0,
            _norm_count(len(state.history), max(1, int(self.config.history_len))),
            _dict_true_fraction(state.flags),
            _safe_mean(state.dense_features.values(), default=0.0) if state.dense_features else 0.0,
            _norm_count(sum(1 for v in state.flags.values() if bool(v)), 8.0),
        ]
        dense.extend(_one_hot(state.current_bloom, self.bloom_vocab))
        dense.extend(_one_hot(state.semantic_request_type, self.semantic_request_vocab))
        dense.extend(_one_hot(state.semantic_answer_mode, self.semantic_answer_vocab))
        dense.extend(_one_hot(state.semantic_depth, self.semantic_depth_vocab))
        dense.extend(_hash_features(state.profile_id, self._STATE_HASH_DIM))
        dense.extend(_hash_features(state.session_id, self._STATE_HASH_DIM))
        dense.extend(_hash_features(state.concept_id, self._STATE_HASH_DIM))
        dense.extend(_hash_features(state.concept_title, self._STATE_HASH_DIM))
        dense.extend(_hash_features(state.domain_id, self._STATE_HASH_DIM))
        dense.extend(_hash_features(state.explanation_style, self._STATE_HASH_DIM))
        dense.extend(_top_numeric_values(state.dense_features, self._DENSE_EXTRA_LIMIT))
        dense.extend(_aggregate_hash_features(list((state.sparse_features or {}).values())[:4], 4))
        if len(dense) != self.dense_state_dim:
            raise ValueError(f"dense_state_dim mismatch: got {len(dense)} expected {self.dense_state_dim}")
        return dense

    def _encode_history_turn(self, turn: TutorHistoryTurn, order_idx: int) -> List[float]:
        feats = [
            _norm_count(order_idx + 1, max(1, int(self.config.history_len))),
            _norm_signed(turn.reward_total, 1.0),
            _clamp(turn.rubric_score, 0.0, 1.0),
            _clamp(turn.mastery, 0.0, 1.0),
            _clamp(turn.uncertainty, 0.0, 1.0),
            _clamp(turn.stuck_score, 0.0, 1.0),
            _norm_count(turn.latency_sec, 15.0),
            1.0 if turn.pending_assessment else 0.0,
            1.0 if turn.direct_question else 0.0,
            _norm_count(max(0.0, time.time() - float(turn.ts or 0.0)), 600.0),
        ]
        feats.extend(_one_hot_index(int(turn.action_id), self.action_vocab_size))
        feats.extend(_one_hot(turn.bloom_target, self.bloom_vocab))
        feats.extend(_one_hot(turn.semantic_request_type, self.semantic_request_vocab))
        feats.extend(_hash_features(turn.concept_id, self._TEXT_HASH_DIM))
        feats.extend(_hash_features(turn.action_name, self._TEXT_HASH_DIM))
        if len(feats) != self.history_feature_dim:
            raise ValueError(f"history_feature_dim mismatch: got {len(feats)} expected {self.history_feature_dim}")
        return feats
    
    def _encode_advisor(self, vote: AdvisorVote) -> List[float]:
        vocab_size = len(self.advisor_vocab) + 1
        idx = self._advisor_index.get(str(vote.advisor_name or "").strip().lower(), len(self.advisor_vocab))
        action_scores = [float(v) for v in (vote.action_scores or {}).values()]
        bloom_scores = [float(v) for v in (vote.bloom_scores or {}).values()]
        feats = _one_hot_index(idx, vocab_size)
        feats.extend(
            [
                _clamp(vote.confidence, 0.0, 1.0),
                _clamp(vote.uncertainty, 0.0, 1.0),
                _safe_mean(action_scores, default=0.0),
                _safe_max(action_scores, default=0.0),
                _safe_max(action_scores, default=0.0) - _safe_min(action_scores, default=0.0),
                _safe_mean((float(v) for v in (vote.action_uncertainty or {}).values()), default=vote.uncertainty),
                _norm_count(len(vote.preferred_action_ids), 4.0),
                _norm_count(len(vote.preferred_blooms), 3.0),
                _safe_mean(bloom_scores, default=0.0),
                _safe_max(bloom_scores, default=0.0),
                _safe_max(bloom_scores, default=0.0) - _safe_min(bloom_scores, default=0.0),
                _norm_count(len(vote.aux_features), 8.0),
                _norm_count(len(vote.hard_constraints), 8.0),
                _norm_count(len(vote.rationale), 6.0),
            ]
        )
        feats.extend(_top_numeric_values(vote.aux_features, self._ADVISOR_NUMERIC_LIMIT))
        if len(feats) != self.advisor_feature_dim:
            raise ValueError(f"advisor_feature_dim mismatch: got {len(feats)} expected {self.advisor_feature_dim}")
        return feats

    def _encode_action_candidate(
        self,
        cand: CandidateAction,
        advisor_votes: Sequence[AdvisorVote],
        rollout_by_action: Dict[int, Dict[str, float]],
    ) -> Tuple[List[float], float]:
        aid = int(max(0, min(self.action_vocab_size - 1, int(cand.action_id))))
        adv = self._advisor_action_stats(aid, advisor_votes)
        ro = rollout_by_action.get(aid, {})
        uncertainty = float(_clamp(0.55 * float(adv.get("mean_uncertainty", 0.5)) + 0.45 * float(ro.get("uncertainty", 0.5)), 0.0, 1.0))
        feats = _one_hot_index(aid, self.action_vocab_size)
        feats.extend(
            [
                1.0 if cand.allowed else 0.0,
                _norm_signed(cand.base_score, 1.0),
                _norm_count(aid, max(1.0, float(self.action_vocab_size - 1))),
                _norm_signed(float(adv.get("mean_score", 0.0)), 1.0),
                _norm_signed(float(adv.get("top_score", 0.0)), 1.0),
                _clamp(float(adv.get("score_gap", 0.0)), 0.0, 2.0),
                _clamp(float(adv.get("mean_uncertainty", 0.5)), 0.0, 1.0),
                _clamp(float(adv.get("preference_rate", 0.0)), 0.0, 1.0),
                _norm_signed(float(ro.get("reward", 0.0)), 1.0),
                _norm_signed(float(ro.get("mastery", 0.0)), 1.0),
                _norm_signed(float(ro.get("rubric", 0.0)), 1.0),
                _norm_signed(float(ro.get("stuck", 0.0)), 1.0),
                _norm_count(float(ro.get("latency", 0.0)), 15.0),
                _clamp(float(ro.get("uncertainty", 0.5)), 0.0, 1.0),
            ]
        )
        feats.extend(_hash_features(cand.action_name, self._TEXT_HASH_DIM))
        feats.extend(_hash_features(cand.assessment_mode, self._TEXT_HASH_DIM))
        feats.extend(_hash_features(cand.response_style, self._TEXT_HASH_DIM))
        feats.extend(_hash_features(cand.retrieval_scope, self._TEXT_HASH_DIM))
        feats.extend(_aggregate_hash_features(cand.source_tags, self._TEXT_HASH_DIM))
        merged = dict(cand.features or {})
        for k, v in (cand.extras or {}).items():
            if isinstance(v, (int, float, bool)) and k not in merged:
                merged[k] = float(v)
        feats.extend(_top_numeric_values(merged, self._ACTION_NUMERIC_LIMIT))
        if len(feats) != self.action_feature_dim:
            raise ValueError(f"action_feature_dim mismatch: got {len(feats)} expected {self.action_feature_dim}")
        return feats, uncertainty

    def _encode_bloom_candidate(
        self,
        cand: CandidateBloom,
        advisor_votes: Sequence[AdvisorVote],
        rollout_by_bloom: Dict[str, Dict[str, float]],
    ) -> Tuple[List[float], float]:
        bloom_key = str(cand.bloom or "").strip().lower()
        adv = self._advisor_bloom_stats(bloom_key, advisor_votes)
        ro = rollout_by_bloom.get(bloom_key, {})
        uncertainty = float(_clamp(0.55 * float(adv.get("mean_uncertainty", 0.5)) + 0.45 * float(ro.get("uncertainty", 0.5)), 0.0, 1.0))
        feats = _one_hot(bloom_key, self.bloom_vocab)
        feats.extend(
            [
                1.0 if cand.allowed else 0.0,
                _norm_signed(cand.base_score, 1.0),
                _norm_signed(float(adv.get("mean_score", 0.0)), 1.0),
                _norm_signed(float(adv.get("top_score", 0.0)), 1.0),
                _clamp(float(adv.get("score_gap", 0.0)), 0.0, 2.0),
                _clamp(float(adv.get("mean_uncertainty", 0.5)), 0.0, 1.0),
                _clamp(float(adv.get("preference_rate", 0.0)), 0.0, 1.0),
                _norm_signed(float(ro.get("reward", 0.0)), 1.0),
                _norm_signed(float(ro.get("mastery", 0.0)), 1.0),
                _norm_signed(float(ro.get("rubric", 0.0)), 1.0),
                _norm_signed(float(ro.get("stuck", 0.0)), 1.0),
                _norm_count(float(ro.get("latency", 0.0)), 15.0),
                _clamp(float(ro.get("uncertainty", 0.5)), 0.0, 1.0),
            ]
        )
        feats.extend(_aggregate_hash_features(cand.source_tags, self._TEXT_HASH_DIM))
        merged = dict(cand.features or {})
        for k, v in (cand.extras or {}).items():
            if isinstance(v, (int, float, bool)) and k not in merged:
                merged[k] = float(v)
        feats.extend(_top_numeric_values(merged, self._BLOOM_NUMERIC_LIMIT))
        if len(feats) != self.bloom_feature_dim:
            if len(feats) < self.bloom_feature_dim:
                feats.extend([0.0] * (self.bloom_feature_dim - len(feats)))
            else:
                feats = feats[: self.bloom_feature_dim]
        return feats, uncertainty

    def _encode_sample(
        self,
        state: TutorDecisionState,
        *,
        action_candidates: Sequence[CandidateAction],
        bloom_candidates: Sequence[CandidateBloom],
        advisor_votes: Sequence[AdvisorVote],
        rollout_estimates: Sequence[RolloutEstimate],
    ) -> Dict[str, Any]:
        actions = self._ensure_action_candidates(action_candidates)
        blooms = self._ensure_bloom_candidates(bloom_candidates)
        rollouts_by_action, rollouts_by_bloom = self._rollout_maps(rollout_estimates)
        dense_state = self._encode_state_dense(state)

        hist_rows = list(state.history or [])[-int(self.config.history_len) :]
        history_vecs = [self._encode_history_turn(turn, idx) for idx, turn in enumerate(hist_rows)]
        history_mask = [1.0] * len(history_vecs)
        if not history_vecs:
            history_vecs = [[0.0] * self.history_feature_dim]
            history_mask = [0.0]

        advisor_vecs = [self._encode_advisor(vote) for vote in advisor_votes if isinstance(vote, AdvisorVote)]
        advisor_mask = [1.0] * len(advisor_vecs)
        if not advisor_vecs:
            advisor_vecs = [[0.0] * self.advisor_feature_dim]
            advisor_mask = [0.0]

        action_vecs: List[List[float]] = []
        action_mask: List[float] = []
        action_unc_map: Dict[int, float] = {}
        for cand in actions:
            vec, unc = self._encode_action_candidate(cand, advisor_votes, rollouts_by_action)
            action_vecs.append(vec)
            action_unc_map[int(cand.action_id)] = float(unc)
            action_mask.append(1.0 if cand.allowed else 0.0)
        if sum(action_mask) <= 0.0:
            action_mask = [1.0] * len(action_mask)

        bloom_vecs: List[List[float]] = []
        bloom_mask: List[float] = []
        bloom_unc_map: Dict[str, float] = {}
        for cand in blooms:
            vec, unc = self._encode_bloom_candidate(cand, advisor_votes, rollouts_by_bloom)
            bloom_vecs.append(vec)
            bloom_unc_map[str(cand.bloom).strip().lower()] = float(unc)
            bloom_mask.append(1.0 if cand.allowed else 0.0)
        if sum(bloom_mask) <= 0.0:
            bloom_mask = [1.0] * len(bloom_mask)

        return {
            "dense_state": dense_state,
            "history_dense": history_vecs,
            "history_mask": history_mask,
            "advisor_tensor": advisor_vecs,
            "advisor_mask": advisor_mask,
            "action_tensor": action_vecs,
            "action_mask": action_mask,
            "bloom_tensor": bloom_vecs,
            "bloom_mask": bloom_mask,
            "action_unc_map": action_unc_map,
            "bloom_unc_map": bloom_unc_map,
        }

    def _pad_and_stack(self, rows: List[Dict[str, Any]]) -> GodHandBatch:
        max_hist = max(len(row["history_dense"]) for row in rows)
        max_adv = max(len(row["advisor_tensor"]) for row in rows)
        max_actions = max(len(row["action_tensor"]) for row in rows)
        max_blooms = max(len(row["bloom_tensor"]) for row in rows)

        dense_state = []
        history_dense = []
        history_mask = []
        advisor_tensor = []
        advisor_mask = []
        action_tensor = []
        action_mask = []
        bloom_tensor = []
        bloom_mask = []

        for row in rows:
            dense_state.append(row["dense_state"])

            hist = list(row["history_dense"])
            hm = list(row["history_mask"])
            while len(hist) < max_hist:
                hist.append([0.0] * self.history_feature_dim)
                hm.append(0.0)
            history_dense.append(hist)
            history_mask.append(hm)

            adv = list(row["advisor_tensor"])
            am = list(row["advisor_mask"])
            while len(adv) < max_adv:
                adv.append([0.0] * self.advisor_feature_dim)
                am.append(0.0)
            advisor_tensor.append(adv)
            advisor_mask.append(am)

            acts = list(row["action_tensor"])
            amask = list(row["action_mask"])
            while len(acts) < max_actions:
                acts.append([0.0] * self.action_feature_dim)
                amask.append(0.0)
            action_tensor.append(acts)
            action_mask.append(amask)

            blooms = list(row["bloom_tensor"])
            bmask = list(row["bloom_mask"])
            while len(blooms) < max_blooms:
                blooms.append([0.0] * self.bloom_feature_dim)
                bmask.append(0.0)
            bloom_tensor.append(blooms)
            bloom_mask.append(bmask)

        return GodHandBatch(
            dense_state=torch.tensor(dense_state, dtype=torch.float32, device=self.device),
            history_dense=torch.tensor(history_dense, dtype=torch.float32, device=self.device),
            history_mask=torch.tensor(history_mask, dtype=torch.float32, device=self.device),
            advisor_tensor=torch.tensor(advisor_tensor, dtype=torch.float32, device=self.device),
            advisor_mask=torch.tensor(advisor_mask, dtype=torch.float32, device=self.device),
            action_tensor=torch.tensor(action_tensor, dtype=torch.float32, device=self.device),
            action_mask=torch.tensor(action_mask, dtype=torch.float32, device=self.device),
            bloom_tensor=torch.tensor(bloom_tensor, dtype=torch.float32, device=self.device),
            bloom_mask=torch.tensor(bloom_mask, dtype=torch.float32, device=self.device),
        )

    def build_batch(
        self,
        state: TutorDecisionState,
        *,
        action_candidates: Sequence[CandidateAction],
        bloom_candidates: Sequence[CandidateBloom],
        advisor_votes: Sequence[AdvisorVote],
        rollout_estimates: Sequence[RolloutEstimate] = (),
    ) -> GodHandBatch:
        row = self._encode_sample(
            state,
            action_candidates=action_candidates,
            bloom_candidates=bloom_candidates,
            advisor_votes=advisor_votes,
            rollout_estimates=rollout_estimates,
        )
        return self._pad_and_stack([row])

    def infer(
        self,
        state: TutorDecisionState,
        *,
        action_candidates: Sequence[CandidateAction],
        bloom_candidates: Sequence[CandidateBloom],
        advisor_votes: Sequence[AdvisorVote],
        rollout_estimates: Sequence[RolloutEstimate] = (),
        baseline_action_id: int,
        baseline_action_name: str,
        baseline_bloom: str,
    ) -> GodHandDecision:
        actions = self._ensure_action_candidates(action_candidates)
        blooms = self._ensure_bloom_candidates(bloom_candidates)
        encoded = self._encode_sample(
            state,
            action_candidates=actions,
            bloom_candidates=blooms,
            advisor_votes=advisor_votes,
            rollout_estimates=rollout_estimates,
        )
        batch = self._pad_and_stack([encoded])
        self.net.eval()
        with torch.no_grad():
            out = self.net(batch)
        action_logits = out["action_logits"][0]
        bloom_logits = out["bloom_logits"][0]
        action_probs = _softmax_probs(action_logits, batch.action_mask[0]).cpu()
        bloom_probs = _softmax_probs(bloom_logits, batch.bloom_mask[0]).cpu()
        advisor_weights = out["advisor_weights"][0].cpu()
        value_estimate = float(out["value"][0].item())
        uncertainty = float(out["uncertainty"][0].item())

        action_rows: List[RankedAction] = []
        for idx, cand in enumerate(actions):
            prob = float(action_probs[idx].item()) if idx < action_probs.numel() else 0.0
            score = float(action_logits[idx].item()) if idx < action_logits.numel() else -1e9
            action_unc = float(encoded["action_unc_map"].get(int(cand.action_id), uncertainty))
            action_rows.append(
                RankedAction(
                    action_id=int(cand.action_id),
                    action_name=str(cand.action_name),
                    score=float(score),
                    probability=float(prob),
                    uncertainty=float(_clamp(0.5 * uncertainty + 0.5 * action_unc, 0.0, 1.0)),
                )
            )
        action_rows.sort(key=lambda r: (r.probability, r.score, -r.action_id), reverse=True)

        bloom_rows: List[RankedBloom] = []
        for idx, cand in enumerate(blooms):
            prob = float(bloom_probs[idx].item()) if idx < bloom_probs.numel() else 0.0
            score = float(bloom_logits[idx].item()) if idx < bloom_logits.numel() else -1e9
            bloom_unc = float(encoded["bloom_unc_map"].get(str(cand.bloom).strip().lower(), uncertainty))
            bloom_rows.append(
                RankedBloom(
                    bloom=str(cand.bloom),
                    score=float(score),
                    probability=float(prob),
                    uncertainty=float(_clamp(0.5 * uncertainty + 0.5 * bloom_unc, 0.0, 1.0)),
                )
            )
        bloom_rows.sort(key=lambda r: (r.probability, r.score, r.bloom), reverse=True)

        network_action = action_rows[0] if action_rows else RankedAction(int(baseline_action_id), str(baseline_action_name), 0.0, 1.0, uncertainty)
        network_bloom = bloom_rows[0] if bloom_rows else RankedBloom(str(baseline_bloom), 0.0, 1.0, uncertainty)
        action_margin = 0.0
        bloom_margin = 0.0
        if len(action_rows) >= 2:
            action_margin = float(action_rows[0].probability - action_rows[1].probability)
        if len(bloom_rows) >= 2:
            bloom_margin = float(bloom_rows[0].probability - bloom_rows[1].probability)

        advisor_weight_map: Dict[str, float] = {}
        for idx, vote in enumerate([v for v in advisor_votes if isinstance(v, AdvisorVote)]):
            if idx >= advisor_weights.numel():
                break
            advisor_weight_map[str(vote.advisor_name)] = float(advisor_weights[idx].item())

        policy_confidence = float(_clamp(0.60 * float(network_action.probability) + 0.40 * float(network_bloom.probability), 0.0, 1.0))
        decision = GodHandDecision(
            ts=float(time.time()),
            mode=str(self.mode),
            baseline_action_id=int(baseline_action_id),
            baseline_action_name=str(baseline_action_name),
            baseline_bloom=str(baseline_bloom),
            network_action_id=int(network_action.action_id),
            network_action_name=str(network_action.action_name),
            network_bloom=str(network_bloom.bloom),
            final_action_id=int(baseline_action_id),
            final_action_name=str(baseline_action_name),
            final_bloom=str(baseline_bloom),
            override_applied=False,
            policy_confidence=float(policy_confidence),
            uncertainty=float(uncertainty),
            value_estimate=float(value_estimate),
            advisor_weights=advisor_weight_map,
            ranked_actions=action_rows,
            ranked_blooms=bloom_rows,
            gates={
                "action_margin": float(action_margin),
                "bloom_margin": float(bloom_margin),
                "ready": 1.0 if self.is_ready() else 0.0,
                "override_confidence_min": float(self.config.override_confidence_min),
                "override_uncertainty_max": float(self.config.override_uncertainty_max),
            },
            rationale=[],
            debug={
                "baseline_action_id": int(baseline_action_id),
                "baseline_bloom": str(baseline_bloom),
                "candidate_actions": [int(c.action_id) for c in actions],
                "candidate_blooms": [str(c.bloom) for c in blooms],
            },
        )
        if network_action.action_id != int(baseline_action_id):
            decision.rationale.append(f"network_prefers_action:{network_action.action_name}")
        if str(network_bloom.bloom).strip().lower() != str(baseline_bloom).strip().lower():
            decision.rationale.append(f"network_prefers_bloom:{network_bloom.bloom}")
        if advisor_weight_map:
            top_adv = max(advisor_weight_map.items(), key=lambda kv: float(kv[1]))
            decision.rationale.append(f"top_advisor:{top_adv[0]}")
        arb = self._arbitrate(
            action_candidates=actions,
            bloom_candidates=blooms,
            advisor_votes=advisor_votes,
            rollout_estimates=rollout_estimates,
        )
        decision.debug["arbitration"] = arb
        if arb.get("enabled"):
            arb_action = (arb.get("action_choice") or {}).get("action_name")
            arb_bloom = (arb.get("bloom_choice") or {}).get("bloom")
            if arb_action and str(arb_action) != str(decision.network_action_name):
                decision.rationale.append(f"arb_prefers_action:{arb_action}")
            if arb_bloom and str(arb_bloom).strip().lower() != str(decision.network_bloom).strip().lower():
                decision.rationale.append(f"arb_prefers_bloom:{arb_bloom}")
        return decision

    def should_override(self, decision: GodHandDecision) -> bool:
        ready = bool(decision.gates.get("ready", 0.0) >= 0.5) and self.is_ready()
        if not ready:
            return False
        action_changed = int(decision.network_action_id) != int(decision.baseline_action_id)
        bloom_changed = str(decision.network_bloom).strip().lower() != str(decision.baseline_bloom).strip().lower()
        if not action_changed and not bloom_changed:
            return False
        conf_ok = float(decision.policy_confidence) >= float(self.config.override_confidence_min)
        unc_ok = float(decision.uncertainty) <= float(self.config.override_uncertainty_max)
        action_margin = float(decision.gates.get("action_margin", 0.0) or 0.0)
        bloom_margin = float(decision.gates.get("bloom_margin", 0.0) or 0.0)
        margin_ok = bool(
            (action_changed and action_margin >= float(self.config.action_margin_min))
            or (bloom_changed and bloom_margin >= float(self.config.bloom_margin_min))
        )
        return bool(conf_ok and unc_ok and margin_ok)

    def select_decision(
        self,
        state: TutorDecisionState,
        *,
        action_candidates: Sequence[CandidateAction],
        bloom_candidates: Sequence[CandidateBloom],
        advisor_votes: Sequence[AdvisorVote],
        rollout_estimates: Sequence[RolloutEstimate] = (),
        baseline_action_id: int,
        baseline_action_name: str,
        baseline_bloom: str,
        mode: Optional[GodHandMode] = None,
    ) -> GodHandDecision:
        active_mode = str(mode or self.mode)
        decision = self.infer(
            state,
            action_candidates=action_candidates,
            bloom_candidates=bloom_candidates,
            advisor_votes=advisor_votes,
            rollout_estimates=rollout_estimates,
            baseline_action_id=baseline_action_id,
            baseline_action_name=baseline_action_name,
            baseline_bloom=baseline_bloom,
        )
        decision.mode = active_mode  # type: ignore[assignment]
        if active_mode == "off":
            return decision
        if active_mode == "shadow":
            return decision
        override = self.should_override(decision)
        if active_mode == "primary" and self.is_ready():
            override = override or (
                int(decision.network_action_id) != int(decision.baseline_action_id)
                and float(decision.policy_confidence) >= float(self.config.override_confidence_min)
            )
        if override:
            decision.final_action_id = int(decision.network_action_id)
            decision.final_action_name = str(decision.network_action_name)
            decision.final_bloom = str(decision.network_bloom)
            decision.override_applied = True
            decision.rationale.append("override_applied")
        return decision

    def build_training_example(
        self,
        *,
        state: TutorDecisionState,
        action_candidates: Sequence[CandidateAction],
        bloom_candidates: Sequence[CandidateBloom],
        advisor_votes: Sequence[AdvisorVote],
        rollout_estimates: Sequence[RolloutEstimate],
        decision: GodHandDecision,
        outcome: DecisionOutcome,
        teacher_action_id: Optional[int] = None,
        teacher_bloom: Optional[str] = None,
        next_state: Optional[TutorDecisionState] = None,
        weight: float = 1.0,
    ) -> GodHandTrainingExample:
        return GodHandTrainingExample(
            state=state,
            action_candidates=list(action_candidates),
            bloom_candidates=list(bloom_candidates),
            advisor_votes=list(advisor_votes),
            rollout_estimates=list(rollout_estimates),
            decision=decision,
            outcome=outcome,
            teacher_action_id=int(
                decision.network_action_id
                if float(decision.policy_confidence) >= float(self.config.override_confidence_min)
                else decision.baseline_action_id
            ),
            teacher_bloom=str(
                decision.network_bloom
                if float(decision.policy_confidence) >= float(self.config.override_confidence_min)
                else decision.baseline_bloom
            ),
            next_state=next_state,
            weight=float(max(0.0, weight)),
        )

    def _value_target(self, example: GodHandTrainingExample) -> float:
        state = example.state
        outcome = example.outcome
        mastery_delta = float(outcome.mastery_after) - float(state.mastery)
        unc_delta = float(state.uncertainty) - float(outcome.uncertainty_after)
        stuck_delta = float(state.stuck_score) - float(outcome.stuck_after)
        latency_pen = _norm_count(outcome.latency_sec, 20.0)
        value = (
            0.45 * _norm_signed(outcome.reward_total, 1.0)
            + 0.22 * _norm_signed(mastery_delta, 1.0)
            + 0.18 * _norm_signed((float(outcome.rubric_score) - 0.5) * 2.0, 1.0)
            + 0.10 * _norm_signed(unc_delta, 1.0)
            + 0.08 * _norm_signed(stuck_delta, 1.0)
            + 0.08 * _clamp(outcome.quality, 0.0, 1.0)
            - 0.08 * latency_pen
        )
        if outcome.grounded:
            value += 0.04
        if outcome.unsupported:
            value -= 0.12
        if outcome.trap_hit:
            value -= 0.12
        return float(_clamp(value, -1.0, 1.0))

    def _uncertainty_target(self, example: GodHandTrainingExample) -> float:
        outcome = example.outcome
        quality = _clamp(outcome.quality, 0.0, 1.0)
        grounded = 1.0 if outcome.grounded else 0.0
        unsupported = 1.0 if outcome.unsupported else 0.0
        trap = 1.0 if outcome.trap_hit else 0.0
        latency_pen = _norm_count(outcome.latency_sec, 20.0)
        good = (0.50 * quality) + (0.20 * grounded) + (0.15 * (1.0 - unsupported)) + (0.15 * (1.0 - trap))
        target = 1.0 - (0.85 * good) + (0.10 * latency_pen)
        return float(_clamp(target, 0.0, 1.0))

    def _collate_training_examples(
        self,
        examples: Sequence[GodHandTrainingExample],
    ) -> Tuple[GodHandBatch, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows: List[Dict[str, Any]] = []
        action_targets: List[int] = []
        bloom_targets: List[int] = []
        value_targets: List[float] = []
        weights: List[float] = []

        for ex in examples:
            row = self._encode_sample(
                ex.state,
                action_candidates=ex.action_candidates,
                bloom_candidates=ex.bloom_candidates,
                advisor_votes=ex.advisor_votes,
                rollout_estimates=ex.rollout_estimates,
            )
            rows.append(row)

            teacher_action = int(ex.teacher_action_id if ex.teacher_action_id is not None else ex.decision.baseline_action_id)
            teacher_bloom = str(ex.teacher_bloom if ex.teacher_bloom is not None else ex.decision.baseline_bloom).strip().lower()

            action_index = 0
            for idx, cand in enumerate(self._ensure_action_candidates(ex.action_candidates)):
                if int(cand.action_id) == teacher_action:
                    action_index = idx
                    break
            bloom_index = 0
            for idx, cand in enumerate(self._ensure_bloom_candidates(ex.bloom_candidates)):
                if str(cand.bloom).strip().lower() == teacher_bloom:
                    bloom_index = idx
                    break

            action_targets.append(int(action_index))
            bloom_targets.append(int(bloom_index))
            value_targets.append(self._value_target(ex))
            weights.append(float(max(0.05, ex.weight)))

        batch = self._pad_and_stack(rows)
        return (
            batch,
            torch.tensor(action_targets, dtype=torch.long, device=self.device),
            torch.tensor(bloom_targets, dtype=torch.long, device=self.device),
            torch.tensor(value_targets, dtype=torch.float32, device=self.device),
            torch.tensor(weights, dtype=torch.float32, device=self.device),
        )

    def observe_outcome(self, example: GodHandTrainingExample, *, train: bool = True) -> Dict[str, float]:
        self.total_observations += 1
        self.total_updates += 1
        self.replay.append(example)
        if len(self.replay) > int(self.config.replay_size):
            self.replay = self.replay[-int(self.config.replay_size) :]
        report = {
            "observed": 1.0,
            "replay_size": float(len(self.replay)),
            "trained": 0.0,
        }
        if bool(train) and len(self.replay) >= int(self.config.min_replay_to_train) and (self.total_updates % max(1, int(self.config.train_every)) == 0):
            train_report = self.train_step(steps=1)
            report.update(train_report)
        if bool(train) and (self.total_updates - self._last_save_step) >= int(self.config.save_every_steps):
            self.save()
            self._last_save_step = self.total_updates
        return report

    def train_step(
        self,
        *,
        steps: int = 1,
        batch_size: Optional[int] = None,
    ) -> Dict[str, float]:
        if len(self.replay) < max(8, int(self.config.min_replay_to_train)):
            return {"trained": 0.0, "replay_size": float(len(self.replay))}
        bs = int(batch_size or self.config.batch_size)
        self.net.train()
        agg: Dict[str, float] = {
            "trained": 0.0,
            "loss": 0.0,
            "action_loss": 0.0,
            "bloom_loss": 0.0,
            "value_loss": 0.0,
            "uncertainty_loss": 0.0,
            "replay_size": float(len(self.replay)),
        }
        for _ in range(max(1, int(steps))):
            sample = self.rng.sample(self.replay, k=min(bs, len(self.replay)))
            batch, action_targets, bloom_targets, value_targets, weights = self._collate_training_examples(sample)
            out = self.net(batch)

            action_logp = torch.log_softmax(out["action_logits"], dim=-1)
            bloom_logp = torch.log_softmax(out["bloom_logits"], dim=-1)

            action_ce = -action_logp.gather(1, action_targets.view(-1, 1)).squeeze(-1)
            bloom_ce = -bloom_logp.gather(1, bloom_targets.view(-1, 1)).squeeze(-1)
            value_loss_vec = (out["value"] - value_targets) ** 2
            unc_targets = torch.tensor(
                [self._uncertainty_target(ex) for ex in sample],
                dtype=torch.float32,
                device=self.device,
            )
            unc_loss_vec = F.binary_cross_entropy(out["uncertainty"], unc_targets, reduction="none")

            w = weights / weights.mean().clamp_min(1e-6)
            action_loss = (action_ce * w).mean()
            bloom_loss = (bloom_ce * w).mean()
            value_loss = (value_loss_vec * w).mean()
            uncertainty_loss = (unc_loss_vec * w).mean()
            loss = action_loss + (0.65 * bloom_loss) + (0.65 * value_loss) + (0.20 * uncertainty_loss)

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()

            self.total_train_steps += 1
            self._loaded_checkpoint = True
            agg["trained"] += 1.0
            agg["loss"] += float(loss.item())
            agg["action_loss"] += float(action_loss.item())
            agg["bloom_loss"] += float(bloom_loss.item())
            agg["value_loss"] += float(value_loss.item())
            agg["uncertainty_loss"] += float(uncertainty_loss.item())

        inv = 1.0 / max(1.0, agg["trained"])
        for key in ("loss", "action_loss", "bloom_loss", "value_loss", "uncertainty_loss"):
            agg[key] *= inv
        self.last_train_report = dict(agg)
        return agg

    def payload(self) -> Dict[str, Any]:
        return {
            "mode": str(self.mode),
            "profile_id": str(self.profile_id),
            "ready": bool(self.is_ready()),
            "action_vocab_size": int(self.action_vocab_size),
            "bloom_vocab": list(self.bloom_vocab),
            "advisor_vocab": list(self.advisor_vocab),
            "replay_size": int(len(self.replay)),
            "total_observations": int(self.total_observations),
            "total_updates": int(self.total_updates),
            "total_train_steps": int(self.total_train_steps),
            "last_train_report": dict(self.last_train_report),
            "config": asdict(self.config),
        }

    def save(self, path: Optional[str] = None) -> str:
        model_path = str(path or self.config.save_path)
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        payload = {
            "version": "The_god_hand_6_1",
            "saved_at": float(time.time()),
            "profile_id": str(self.profile_id),
            "payload": self.payload(),
            "model_state": self.net.state_dict(),
            "optimizer_state": self.opt.state_dict(),
        }
        torch.save(payload, model_path)
        replay_path = str(self.config.replay_path)
        os.makedirs(os.path.dirname(replay_path) or ".", exist_ok=True)
        torch.save(
            {
                "saved_at": float(time.time()),
                "replay": self.replay[-int(self.config.replay_size) :],
            },
            replay_path,
        )
        return model_path

    def load(self, path: Optional[str] = None) -> bool:
        model_path = str(path or self.config.save_path)
        ok = False
        if os.path.exists(model_path):
            try:
                data = _torch_load_compat(model_path, map_location=self.device)
                state = data.get("model_state")
                opt_state = data.get("optimizer_state")
                if isinstance(state, dict):
                    self.net.load_state_dict(state)
                    ok = True
                if isinstance(opt_state, dict):
                    try:
                        self.opt.load_state_dict(opt_state)
                    except Exception:
                        pass
                payload = dict(data.get("payload") or {})
                self.total_observations = int(payload.get("total_observations") or 0)
                self.total_updates = int(payload.get("total_updates") or 0)
                self.total_train_steps = int(payload.get("total_train_steps") or 0)
                self.last_train_report = dict(payload.get("last_train_report") or {})
            except Exception:
                ok = False
        replay_path = str(self.config.replay_path)
        if os.path.exists(replay_path):
            try:
                replay_data = _torch_load_compat(replay_path, map_location="cpu")
                rows = replay_data.get("replay") or []
                if isinstance(rows, list):
                    self.replay = [row for row in rows if isinstance(row, GodHandTrainingExample)][-int(self.config.replay_size) :]
            except Exception:
                self.replay = self.replay[-int(self.config.replay_size) :]
        self._loaded_checkpoint = bool(ok)
        return bool(ok)
