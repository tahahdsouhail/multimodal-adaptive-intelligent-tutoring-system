"""
gp_policy_6_1.py
GP-driven action and Bloom selection with hierarchical personalization and fallbacks.

Quick run notes:
- Normal interactive mode: `python kindergarden_6_1.py --kg_dir <path>`
- Force DMN training: enter `:rest` in the REPL
- Toggle GP on/off: set `THRONGLET_GP_ENABLED=1` or `0`
"""

from __future__ import annotations

import math
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from contracts_6_1 import BloomLevel
from gp_models_6_1 import SVGPRewardModel, MultiTaskSVGPModel, SimpleExactGPWindow


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def build_context_vector(ctx: Dict[str, Any]) -> torch.Tensor:
    """
    Context vector x_t used for all GP models.
    Only includes signals available in Zeus 6.1 runtime.
    """
    mastery = float(ctx.get("mastery", 0.0) or 0.0)
    stuck = float(ctx.get("stuck_score", 0.0) or 0.0)
    focus = float(ctx.get("focus_score", 0.5) or 0.5)
    step = float(ctx.get("step_norm", 0.0) or 0.0)
    time_norm = float(ctx.get("time_norm", 0.0) or 0.0)
    reward_ema = float(ctx.get("reward_ema", 0.0) or 0.0)
    last_assessment = float(ctx.get("last_assessment_score", 0.5) or 0.5)
    prereq_gap = float(ctx.get("prereq_gap_prob", 0.0) or 0.0)
    prereq_count = float(ctx.get("prereq_count", 0.0) or 0.0)
    evidence_count = float(ctx.get("evidence_count", 0.0) or 0.0)
    concept_depth = float(ctx.get("concept_depth", 0.0) or 0.0)

    return torch.tensor(
        [
            mastery,
            stuck,
            focus,
            step,
            time_norm,
            reward_ema,
            last_assessment,
            prereq_gap,
            prereq_count,
            evidence_count,
            concept_depth,
        ],
        dtype=torch.float32,
    )


def build_action_features(action_id: int, num_actions: int, bloom: BloomLevel) -> torch.Tensor:
    a_norm = float(action_id) / max(1.0, float(num_actions - 1))
    bloom_idx = float(list(BloomLevel).index(bloom)) / 5.0
    return torch.tensor([a_norm, bloom_idx], dtype=torch.float32)


def build_bloom_features(bloom: BloomLevel) -> torch.Tensor:
    idx = float(list(BloomLevel).index(bloom)) / 5.0
    return torch.tensor([idx], dtype=torch.float32)


def _scalarize_multi(
    delta_rubric: float,
    delta_mastery: float,
    stuck_penalty: float,
    ttc_penalty: float,
    *,
    w1: float = 0.45,
    w2: float = 0.35,
    w3: float = 0.10,
    w4: float = 0.10,
) -> float:
    r = (w1 * delta_rubric) + (w2 * delta_mastery) - (w3 * stuck_penalty) - (w4 * ttc_penalty)
    return _clamp(r, -1.0, 1.0)


class GPPolicy61:
    def __init__(
        self,
        *,
        ctx_dim: int,
        num_actions: int,
        gp_mode: str = "svgp",
        inducing: int = 128,
        enabled: bool = True,
    ):
        self.enabled = bool(enabled)
        self.num_actions = int(num_actions)
        self.rng = random.Random(0)
        self.mode = str(gp_mode or "svgp")
        self.device = torch.device(os.environ.get("THRONGLET_GP_DEVICE", "cpu"))
        self._inducing = int(inducing)
        self._max_points = int(os.environ.get("THRONGLET_GP_MAX_POINTS", "2000"))
        self.profile_delta_enabled = os.environ.get("THRONGLET_GP_PROFILE_DELTA", "1") == "1"

        if self.enabled:
            if self.mode == "exact_window":
                self.reward_model = SimpleExactGPWindow(ctx_dim + 2, device=str(self.device))
                self.bloom_model = SimpleExactGPWindow(ctx_dim + 1, device=str(self.device))
            else:
                self.reward_model = SVGPRewardModel(
                    ctx_dim + 2, inducing=self._inducing, max_points=self._max_points, device=str(self.device)
                )
                self.bloom_model = SVGPRewardModel(
                    ctx_dim + 1,
                    inducing=max(4, int(self._inducing // 2)),
                    max_points=self._max_points,
                    device=str(self.device),
                )
            self.multi_model = MultiTaskSVGPModel(
                ctx_dim + 2,
                output_dim=4,
                inducing=max(4, int(self._inducing // 2)),
                max_points=self._max_points,
                device=str(self.device),
            )
        else:
            self.reward_model = None
            self.bloom_model = None
            self.multi_model = None

        self.profile_delta_models: Dict[str, SVGPRewardModel] = {}
        self._calib_bins = max(4, int(os.environ.get("THRONGLET_GP_CALIB_BINS", "10")))
        self._calib_min_count = max(3, int(os.environ.get("THRONGLET_GP_CALIB_MIN_COUNT", "8")))
        self._calib_alpha = max(0.0, min(1.0, float(os.environ.get("THRONGLET_GP_CALIB_ALPHA", "0.45"))))
        self._action_calib = [{"n": 0.0, "obs_sum": 0.0} for _ in range(self._calib_bins)]
        self._bloom_calib = [{"n": 0.0, "obs_sum": 0.0} for _ in range(self._calib_bins)]
        self._action_eps_floor = max(0.0, min(0.35, float(os.environ.get("THRONGLET_GP_ACTION_EPS_FLOOR", "0.08"))))
        self._bloom_eps_floor = max(0.0, min(0.35, float(os.environ.get("THRONGLET_GP_BLOOM_EPS_FLOOR", "0.06"))))
        self._collapse_margin = max(0.0, float(os.environ.get("THRONGLET_GP_COLLAPSE_MARGIN", "0.05")))
        self._ready_min_points = max(0, int(os.environ.get("THRONGLET_GP_READY_MIN_POINTS", "0")))
        self._ucb_delta = max(1e-9, min(0.5, float(os.environ.get("THRONGLET_GP_UCB_DELTA", "0.10"))))
        self._ucb_use_theory = os.environ.get("THRONGLET_GP_UCB_USE_THEORY", "1").strip().lower() not in {"0", "off", "false", "no"}

    @staticmethod
    def _buffer_len(model: Optional[Any]) -> int:
        if model is None:
            return 0
        try:
            return int(len(getattr(model, "_buf_x", []) or []))
        except Exception:
            return 0

    def action_points(self) -> int:
        return self._buffer_len(self.reward_model)

    def bloom_points(self) -> int:
        return self._buffer_len(self.bloom_model)

    def is_action_ready(self, min_points: int = 0) -> bool:
        if not self.enabled or self.reward_model is None:
            return False
        return int(self.action_points()) >= max(0, int(min_points))

    def is_bloom_ready(self, min_points: int = 0) -> bool:
        if not self.enabled or self.bloom_model is None:
            return False
        return int(self.bloom_points()) >= max(0, int(min_points))

    def is_ready(self, min_points: Optional[int] = None) -> bool:
        if not self.enabled:
            return False
        mp = self._ready_min_points if min_points is None else max(0, int(min_points))
        return bool(self.is_action_ready(mp) or self.is_bloom_ready(mp))

    def ucb_beta_t(self, *, domain_size: int, t: Optional[int] = None) -> float:
        t_eff = max(1, int(t if t is not None else (self.action_points() + self.bloom_points() + 1)))
        d_eff = max(1, int(domain_size))
        beta_t = 2.0 * math.log((float(d_eff) * (float(t_eff) ** 2.0) * (math.pi ** 2.0)) / (6.0 * float(self._ucb_delta)))
        return float(max(1e-6, beta_t))

    def ucb_scale(self, *, domain_size: int, t: Optional[int] = None) -> float:
        return float(math.sqrt(self.ucb_beta_t(domain_size=int(domain_size), t=t)))

    def resolve_ucb_scale(self, *, requested_scale: float, domain_size: int, t: Optional[int] = None) -> float:
        if self._ucb_use_theory:
            return self.ucb_scale(domain_size=int(domain_size), t=t)
        return float(max(0.0, float(requested_scale)))

    def activation_status(
        self,
        *,
        action_min_points: int = 0,
        bloom_min_points: int = 0,
    ) -> Dict[str, Any]:
        ap = int(self.action_points())
        bp = int(self.bloom_points())
        action_min = max(0, int(action_min_points))
        bloom_min = max(0, int(bloom_min_points))
        return {
            "enabled": bool(self.enabled),
            "action_points": int(ap),
            "bloom_points": int(bp),
            "action_min_points": int(action_min),
            "bloom_min_points": int(bloom_min),
            "action_ready": bool(self.is_action_ready(action_min)),
            "bloom_ready": bool(self.is_bloom_ready(bloom_min)),
            "ready": bool(self.is_ready()),
        }

    def _profile_delta(self, profile_id: Optional[str]) -> Optional[SVGPRewardModel]:
        if not self.profile_delta_enabled:
            return None
        if not profile_id:
            return None
        if self.reward_model is None:
            return None
        if profile_id not in self.profile_delta_models:
            delta_inducing = max(4, int(self._inducing // 2))
            self.profile_delta_models[profile_id] = SVGPRewardModel(
                input_dim=self.reward_model.input_dim,
                inducing=delta_inducing,
                max_points=self._max_points,
                device=str(self.device),
            )
        return self.profile_delta_models.get(profile_id)

    def _combine(self, base: Tuple[torch.Tensor, torch.Tensor], delta: Optional[Tuple[torch.Tensor, torch.Tensor]]):
        mu, sd = base
        if delta is None:
            return mu, sd
        mu2, sd2 = delta
        return mu + mu2, (sd.pow(2) + sd2.pow(2)).sqrt()

    @staticmethod
    def _to_unit_pred(v: float) -> float:
        x = float(v)
        if x < 0.0 or x > 1.0:
            x = 0.5 * (x + 1.0)
        return max(0.0, min(1.0, x))

    @staticmethod
    def _to_unit_obs(v: float) -> float:
        x = float(v)
        if -1.0 <= x <= 1.0:
            x = 0.5 * (x + 1.0)
        return max(0.0, min(1.0, x))

    def _calib_index(self, pred_value: float) -> int:
        p = self._to_unit_pred(pred_value)
        return min(self._calib_bins - 1, max(0, int(p * self._calib_bins)))

    def _calib_update(self, table: List[Dict[str, float]], pred_value: float, obs_value: float) -> None:
        idx = self._calib_index(pred_value)
        row = table[idx]
        row["n"] = float(row.get("n", 0.0) or 0.0) + 1.0
        row["obs_sum"] = float(row.get("obs_sum", 0.0) or 0.0) + float(self._to_unit_obs(obs_value))

    def _calib_apply(self, table: List[Dict[str, float]], pred_value: float) -> float:
        idx = self._calib_index(pred_value)
        row = table[idx]
        n = float(row.get("n", 0.0) or 0.0)
        if n < float(self._calib_min_count):
            return float(pred_value)
        obs_mean = float(row.get("obs_sum", 0.0) or 0.0) / max(1.0, n)
        p = self._to_unit_pred(pred_value)
        p_cal = ((1.0 - self._calib_alpha) * p) + (self._calib_alpha * obs_mean)
        if pred_value < 0.0 or pred_value > 1.0:
            return float((2.0 * p_cal) - 1.0)
        return float(max(0.0, min(1.0, p_cal)))

    def _predict_action_raw(self, ctx_vec: torch.Tensor, action_id: int, bloom: BloomLevel, profile_id: Optional[str]):
        if not self.enabled or self.reward_model is None:
            return 0.0, 1.0
        ctx_vec = torch.as_tensor(ctx_vec, device=self.device, dtype=torch.float32).view(-1)
        feat = build_action_features(action_id, self.num_actions, bloom).to(self.device)
        x = torch.cat([ctx_vec, feat], dim=0)
        mu, sd = self.reward_model.predict_mean_std(x)
        delta_model = self._profile_delta(profile_id)
        if delta_model is not None:
            dmu, dsd = delta_model.predict_mean_std(x)
            mu, sd = self._combine((mu, sd), (dmu, dsd))
        return float(mu.item()), float(sd.item())

    def _predict_bloom_raw(self, ctx_vec: torch.Tensor, bloom: BloomLevel):
        if not self.enabled or self.bloom_model is None:
            return 0.0, 1.0
        ctx_vec = torch.as_tensor(ctx_vec, device=self.device, dtype=torch.float32).view(-1)
        feat = build_bloom_features(bloom).to(self.device)
        x = torch.cat([ctx_vec, feat], dim=0)
        mu, sd = self.bloom_model.predict_mean_std(x)
        return float(mu.item()), float(sd.item())

    def predict_action(self, ctx_vec: torch.Tensor, action_id: int, bloom: BloomLevel, profile_id: Optional[str]):
        mu_raw, sd = self._predict_action_raw(ctx_vec, action_id, bloom, profile_id)
        mu = self._calib_apply(self._action_calib, mu_raw)
        return float(mu), float(sd)

    def predict_bloom(self, ctx_vec: torch.Tensor, bloom: BloomLevel):
        mu_raw, sd = self._predict_bloom_raw(ctx_vec, bloom)
        mu = self._calib_apply(self._bloom_calib, mu_raw)
        return float(mu), float(sd)

    def select_action(
        self,
        candidates: Iterable[int],
        ctx_vec: torch.Tensor,
        bloom: BloomLevel,
        *,
        profile_id: Optional[str],
        mode: str = "thompson",
        ucb_beta: float = 1.5,
    ) -> int:
        candidates = list(candidates)
        if not candidates:
            return 0
        if not self.enabled or self.reward_model is None:
            return candidates[0]
        ucb_scale = self.resolve_ucb_scale(
            requested_scale=float(ucb_beta),
            domain_size=len(candidates),
            t=max(1, int(self.action_points()) + 1),
        )
        scored: List[Tuple[int, float, float, float]] = []
        for aid in candidates:
            mu, sd = self.predict_action(ctx_vec, aid, bloom, profile_id)
            if mode == "ucb":
                score = mu + float(ucb_scale) * sd
            else:
                score = mu + sd * self.rng.gauss(0, 1)
            scored.append((int(aid), float(mu), float(sd), float(score)))
        scored.sort(key=lambda r: (r[3], r[1], -r[0]), reverse=True)
        best = int(scored[0][0])
        if len(scored) >= 2:
            top_margin = float(scored[0][1] - scored[1][1])
            if top_margin <= float(self._collapse_margin) and self.rng.random() < float(self._action_eps_floor):
                pool = [int(r[0]) for r in scored[: min(3, len(scored))]]
                best = int(self.rng.choice(pool))
        return best

    def select_bloom(
        self,
        choices: Iterable[BloomLevel],
        ctx_vec: torch.Tensor,
        *,
        mode: str = "thompson",
        ucb_beta: float = 1.5,
    ) -> BloomLevel:
        choices = list(choices)
        if not choices:
            return BloomLevel.REMEMBER
        if not self.enabled or self.bloom_model is None:
            return choices[0]
        ucb_scale = self.resolve_ucb_scale(
            requested_scale=float(ucb_beta),
            domain_size=len(choices),
            t=max(1, int(self.bloom_points()) + 1),
        )
        scored: List[Tuple[BloomLevel, float, float, float]] = []
        for lv in choices:
            mu, sd = self.predict_bloom(ctx_vec, lv)
            if mode == "ucb":
                score = mu + float(ucb_scale) * sd
            else:
                score = mu + sd * self.rng.gauss(0, 1)
            scored.append((lv, float(mu), float(sd), float(score)))
        scored.sort(key=lambda r: (r[3], r[1], r[0].value), reverse=True)
        best = scored[0][0]
        if len(scored) >= 2:
            top_margin = float(scored[0][1] - scored[1][1])
            if top_margin <= float(self._collapse_margin) and self.rng.random() < float(self._bloom_eps_floor):
                pool = [r[0] for r in scored[: min(3, len(scored))]]
                best = self.rng.choice(pool)
        return best

    def should_probe(self, choices: Iterable[BloomLevel], ctx_vec: torch.Tensor, threshold: float) -> bool:
        if not self.enabled or self.bloom_model is None:
            return False
        stds = []
        for lv in choices:
            _mu, sd = self.predict_bloom(ctx_vec, lv)
            stds.append(sd)
        return any(sd >= float(threshold) for sd in stds)

    def add_checkpoint(
        self,
        ctx_vec: torch.Tensor,
        action_id: int,
        bloom: BloomLevel,
        *,
        reward: float,
        multi: Optional[Dict[str, float]] = None,
        profile_id: Optional[str] = None,
    ) -> None:
        if not self.enabled or self.reward_model is None:
            return
        mu_a_raw, _sd_a = self._predict_action_raw(ctx_vec, int(action_id), bloom, profile_id)
        mu_b_raw, _sd_b = self._predict_bloom_raw(ctx_vec, bloom)
        feat = build_action_features(action_id, self.num_actions, bloom).to(self.device)
        ctx_vec = torch.as_tensor(ctx_vec, device=self.device, dtype=torch.float32).view(-1)
        x_action = torch.cat([ctx_vec, feat], dim=0)
        bloom_feat = build_bloom_features(bloom).to(self.device)
        x_bloom = torch.cat([ctx_vec, bloom_feat], dim=0)
        reward = _clamp(float(reward), -1.0, 1.0)
        self.reward_model.online_buffer_add(x_action, reward)
        if self.bloom_model is not None:
            self.bloom_model.online_buffer_add(x_bloom, reward)
        self._calib_update(self._action_calib, mu_a_raw, reward)
        self._calib_update(self._bloom_calib, mu_b_raw, reward)
        if self.multi_model is not None and multi is not None:
            y_vec = [
                _clamp(float(multi.get("delta_rubric", 0.0)), -1.0, 1.0),
                _clamp(float(multi.get("delta_mastery", 0.0)), -1.0, 1.0),
                _clamp(float(-multi.get("stuck_penalty", 0.0)), -1.0, 1.0),
                _clamp(float(-multi.get("ttc_penalty", 0.0)), -1.0, 1.0),
            ]
            self.multi_model.online_buffer_add(x_action, y_vec)
        delta_model = self._profile_delta(profile_id)
        if delta_model is not None:
            delta_model.online_buffer_add(x_action, reward)

    def train_in_dmn(self, steps: int = 25) -> Dict[str, Any]:
        if not self.enabled:
            return {"trained": False, "steps": 0, "n_points": 0}
        trained = 0
        if self.reward_model is not None:
            trained += self.reward_model.train_step(steps=steps)
        if self.bloom_model is not None:
            trained += self.bloom_model.train_step(steps=max(1, int(steps / 2)))
        if self.multi_model is not None:
            trained += self.multi_model.train_step(steps=max(1, int(steps / 2)))
        n_action_points = int(self.action_points())
        n_bloom_points = int(self.bloom_points())
        return {
            "trained": bool(trained),
            "steps": int(trained),
            "n_points": int(n_action_points),
            "n_action_points": int(n_action_points),
            "n_bloom_points": int(n_bloom_points),
            "ready": bool(self.is_ready()),
        }

    def save_state(self, paths: Dict[str, str]) -> None:
        if not self.enabled:
            return
        if self.reward_model is not None and paths.get("reward"):
            self.reward_model.save_state(paths["reward"])
        if self.bloom_model is not None and paths.get("bloom"):
            self.bloom_model.save_state(paths["bloom"])
        if self.multi_model is not None and paths.get("multi"):
            self.multi_model.save_state(paths["multi"])

    def load_state(self, paths: Dict[str, str]) -> Dict[str, bool]:
        result = {"reward": False, "bloom": False, "multi": False}
        if not self.enabled:
            return result
        if self.reward_model is not None and paths.get("reward"):
            result["reward"] = self.reward_model.load_state(paths["reward"])
        if self.bloom_model is not None and paths.get("bloom"):
            result["bloom"] = self.bloom_model.load_state(paths["bloom"])
        if self.multi_model is not None and paths.get("multi"):
            result["multi"] = self.multi_model.load_state(paths["multi"])
        return result
