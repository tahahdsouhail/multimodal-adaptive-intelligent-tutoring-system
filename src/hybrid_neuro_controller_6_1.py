from __future__ import annotations

import os
import random
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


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


@dataclass
class HybridDecision:
    action_id: int
    uncertainty: float
    policy_confidence: float
    scores: Dict[int, float]


class _GaussianMemory:
    """Distance-based gaussian uncertainty estimator (lightweight GP-like head)."""

    def __init__(self, *, num_actions: int, max_points_per_action: int = 256, bandwidth: float = 1.8):
        self.num_actions = int(num_actions)
        self.max_points_per_action = int(max_points_per_action)
        self.bandwidth = float(max(0.2, bandwidth))
        self.mem: Dict[int, List[torch.Tensor]] = {i: [] for i in range(self.num_actions)}

    def add(self, action_id: int, z: torch.Tensor) -> None:
        aid = int(action_id)
        if aid not in self.mem:
            return
        self.mem[aid].append(z.detach().cpu().view(-1))
        if len(self.mem[aid]) > self.max_points_per_action:
            self.mem[aid] = self.mem[aid][-self.max_points_per_action :]

    def uncertainty(self, action_id: int, z: torch.Tensor) -> float:
        aid = int(action_id)
        pts = self.mem.get(aid) or []
        if not pts:
            return 1.0
        x = z.detach().cpu().view(-1)
        d2 = [float(torch.sum((x - p) ** 2).item()) for p in pts]
        d2_min = min(d2) if d2 else 999.0
        sim = float(torch.exp(torch.tensor(-d2_min / (2.0 * self.bandwidth * self.bandwidth))).item())
        return float(_clamp(1.0 - sim, 0.0, 1.0))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_actions": self.num_actions,
            "max_points_per_action": self.max_points_per_action,
            "bandwidth": self.bandwidth,
            "mem": {
                str(k): [p.tolist() for p in (v or [])]
                for k, v in self.mem.items()
            },
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        self.bandwidth = float(state.get("bandwidth", self.bandwidth) or self.bandwidth)
        raw = state.get("mem") or {}
        mem: Dict[int, List[torch.Tensor]] = {i: [] for i in range(self.num_actions)}
        for k, arr in (raw.items() if isinstance(raw, dict) else []):
            try:
                aid = int(k)
            except Exception:
                continue
            if aid < 0 or aid >= self.num_actions:
                continue
            rows = []
            for row in (arr or [])[: self.max_points_per_action]:
                try:
                    rows.append(torch.tensor(row, dtype=torch.float32).view(-1))
                except Exception:
                    continue
            mem[aid] = rows
        self.mem = mem


class _HybridNet(nn.Module):
    def __init__(self, state_dim: int, latent_dim: int, num_actions: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU(),
        )
        self.policy = nn.Linear(latent_dim, num_actions)
        self.value = nn.Linear(latent_dim, 1)
        self.transition = nn.Sequential(
            nn.Linear(latent_dim + num_actions, 128),
            nn.ReLU(),
            nn.Linear(128, state_dim),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(state)
        logits = self.policy(z)
        value = self.value(z).squeeze(-1)
        return z, logits, value

    def predict_next_state(self, z: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, action_onehot], dim=-1)
        return self.transition(x)


class HybridNeuroController61:
    """
    Hybrid controller:
    - NN encoder + policy/value + transition model
    - Gaussian uncertainty memory for exploration/calibration
    - Online learning from tutor turn outcomes
    """

    def __init__(
        self,
        *,
        state_dim: int,
        num_actions: int,
        device: str = "cpu",
        latent_dim: int = 64,
        lr: float = 1e-3,
        batch_size: int = 32,
        train_every: int = 1,
        replay_size: int = 4096,
        save_path: str = "models/hybrid_controller_6_1.pt",
    ):
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.train_every = int(max(1, train_every))
        self.replay_size = int(max(128, replay_size))
        self.save_path = str(save_path)
        self.rng = random.Random(0)
        self.step = 0

        self.net = _HybridNet(self.state_dim, latent_dim, self.num_actions).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(lr))
        self.gauss = _GaussianMemory(num_actions=self.num_actions)
        self.replay: List[Tuple[torch.Tensor, int, float, Optional[torch.Tensor], float]] = []
        self.last_train: Dict[str, float] = {}

        self.load(self.save_path)

    def _to_state(self, state: Sequence[float]) -> torch.Tensor:
        vals = [float(v) for v in list(state)[: self.state_dim]]
        if len(vals) < self.state_dim:
            vals += [0.0] * (self.state_dim - len(vals))
        return torch.tensor(vals, dtype=torch.float32, device=self.device).view(1, -1)

    def select_action(
        self,
        state: Sequence[float],
        candidates: Sequence[int],
        *,
        epsilon: float = 0.04,
        ucb_beta: float = 0.35,
    ) -> HybridDecision:
        cand = [int(a) for a in candidates if 0 <= int(a) < self.num_actions]
        if not cand:
            cand = [0]
        s = self._to_state(state)
        with torch.no_grad():
            z, logits, _value = self.net(s)
            probs = torch.softmax(logits, dim=-1).view(-1)
        scores: Dict[int, float] = {}
        for aid in cand:
            unc = self.gauss.uncertainty(aid, z.view(-1))
            scores[aid] = float(probs[aid].item()) + float(ucb_beta) * float(unc)
        best = max(scores.items(), key=lambda kv: float(kv[1]))[0]
        if self.rng.random() < float(max(0.0, min(0.6, epsilon))):
            best = self.rng.choice(cand)
        uncertainty = self.gauss.uncertainty(best, z.view(-1))
        policy_conf = float(probs[best].item())
        return HybridDecision(
            action_id=int(best),
            uncertainty=float(uncertainty),
            policy_confidence=float(policy_conf),
            scores=scores,
        )

    def observe_transition(
        self,
        *,
        state: Sequence[float],
        action_id: int,
        reward: float,
        next_state: Optional[Sequence[float]] = None,
        quality: float = 0.5,
        train: bool = True,
    ) -> Dict[str, float]:
        self.step += 1
        s = self._to_state(state).detach().cpu().view(-1)
        ns = self._to_state(next_state).detach().cpu().view(-1) if next_state is not None else None
        aid = int(max(0, min(self.num_actions - 1, int(action_id))))
        r = float(_clamp(reward, -1.0, 1.0))
        q = float(_clamp(quality, 0.0, 1.0))

        self.replay.append((s, aid, r, ns, q))
        if len(self.replay) > self.replay_size:
            self.replay = self.replay[-self.replay_size :]

        with torch.no_grad():
            z, _logits, _v = self.net(s.to(self.device).view(1, -1))
            self.gauss.add(aid, z.view(-1))

        report = {"trained": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "transition_loss": 0.0}
        if bool(train) and self.step % self.train_every == 0 and len(self.replay) >= max(16, self.batch_size):
            report = self.train_step()
        if bool(train) and self.step % 20 == 0:
            self.save(self.save_path)
        return report

    def train_in_dmn(self, steps: int = 10) -> Dict[str, float]:
        if len(self.replay) < max(16, self.batch_size):
            return {"trained": 0.0, "replay": float(len(self.replay)), "ready": 0.0}
        agg = {"trained": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "transition_loss": 0.0, "entropy": 0.0}
        for _ in range(max(1, int(steps))):
            report = self.train_step()
            for key in agg:
                agg[key] += float(report.get(key, 0.0) or 0.0)
        inv = 1.0 / max(1.0, agg["trained"])
        for key in ("policy_loss", "value_loss", "transition_loss", "entropy"):
            agg[key] *= inv
        agg["replay"] = float(len(self.replay))
        agg["ready"] = 1.0
        try:
            self.save(self.save_path)
        except Exception:
            pass
        return agg

    def train_step(self) -> Dict[str, float]:
        batch = self.rng.sample(self.replay, k=min(self.batch_size, len(self.replay)))
        s = torch.stack([b[0] for b in batch], dim=0).to(self.device)
        a = torch.tensor([b[1] for b in batch], dtype=torch.long, device=self.device)
        r = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        ns_mask = torch.tensor([1.0 if b[3] is not None else 0.0 for b in batch], dtype=torch.float32, device=self.device)
        ns = torch.stack(
            [b[3] if b[3] is not None else b[0] for b in batch],
            dim=0,
        ).to(self.device)

        z, logits, value = self.net(s)
        logp = F.log_softmax(logits, dim=-1)
        sel_logp = logp.gather(1, a.view(-1, 1)).squeeze(-1)

        # actor-critic style objective from observed reward
        adv = (r - value.detach())
        policy_loss = -(sel_logp * adv).mean()
        value_loss = F.mse_loss(value, r)

        onehot = F.one_hot(a, num_classes=self.num_actions).to(dtype=torch.float32)
        ns_pred = self.net.predict_next_state(z, onehot)
        transition_loss = ((ns_pred - ns) ** 2).mean() * ns_mask.mean()

        entropy = -(torch.softmax(logits, dim=-1) * logp).sum(dim=-1).mean()
        loss = policy_loss + 0.6 * value_loss + 0.35 * transition_loss - 0.01 * entropy

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()

        out = {
            "trained": 1.0,
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "transition_loss": float(transition_loss.item()),
            "entropy": float(entropy.item()),
        }
        self.last_train = out
        return out

    def payload(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "replay": len(self.replay),
            "last_train": dict(self.last_train or {}),
            "gaussian_points": {str(k): len(v or []) for k, v in self.gauss.mem.items()},
        }

    def save(self, path: Optional[str] = None) -> None:
        p = str(path or self.save_path)
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        torch.save(
            {
                "state_dim": self.state_dim,
                "num_actions": self.num_actions,
                "step": self.step,
                "model": self.net.state_dict(),
                "opt": self.opt.state_dict(),
                "gauss": self.gauss.state_dict(),
                "last_train": self.last_train,
            },
            p,
        )

    def load(self, path: Optional[str] = None) -> bool:
        p = str(path or self.save_path)
        if not os.path.exists(p):
            return False
        try:
            data = _torch_load_compat(p, map_location=self.device)
            self.step = int(data.get("step") or 0)
            self.net.load_state_dict(data.get("model") or {})
            if data.get("opt"):
                self.opt.load_state_dict(data.get("opt"))
            self.gauss.load_state_dict(data.get("gauss") or {})
            self.last_train = dict(data.get("last_train") or {})
            return True
        except Exception:
            return False
