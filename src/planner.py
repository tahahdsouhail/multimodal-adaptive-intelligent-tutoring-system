"""
Planner over discrete tutoring world actions using beam search.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from tutor_env import WORLD_ACTIONS, NUM_WORLD_ACTIONS


class ActionEmbeddingWorld(nn.Module):
    """
    Continuous embeddings for world tutoring actions (plus a NOOP slot).
    """

    def __init__(self, num_actions: int, a_dim: int):
        super().__init__()
        self.emb = nn.Embedding(num_actions + 1, a_dim)  # last index = NOOP

    def forward(self, action_id: torch.Tensor) -> torch.Tensor:
        vec = self.emb(action_id)
        return torch.tanh(vec)

    def noop(self, device: Optional[torch.device] = None) -> torch.Tensor:
        aid = torch.tensor(self.emb.num_embeddings - 1, device=device or self.emb.weight.device, dtype=torch.long)
        return self.forward(aid).view(-1)


@dataclass
class PlannerResult:
    action_id: int
    sequence: List[int]
    score: float
    scores: List[float]


class BeamPlanner:
    """
    Simple beam search planner over discrete world actions.
    Score = value(mu) - beta_unc * unc + w_prog * progress_proxy.
    """

    def __init__(
        self,
        horizon: int = 4,
        beam_width: int = 8,
        gamma: float = 0.95,
        beta_unc: float = 0.1,
        w_prog: float = 0.5,
    ):
        self.horizon = int(horizon)
        self.beam_width = int(beam_width)
        self.gamma = float(gamma)
        self.beta_unc = float(beta_unc)
        self.w_prog = float(w_prog)

    @torch.no_grad()
    def _step_score(self, kernel, z: torch.Tensor, action_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        mu, var = kernel.world.predict(z, action_vec)
        value = kernel.value(mu.view(1, -1)).mean().item()
        unc = var.mean().item()
        progress_proxy = -unc
        s = value - self.beta_unc * unc + self.w_prog * progress_proxy
        return mu.detach(), var.detach(), float(s)

    @torch.no_grad()
    def choose_action(
        self,
        z0: torch.Tensor,
        kernel,
        action_embed: ActionEmbeddingWorld,
        tom_mu: Optional[torch.Tensor] = None,
        tom_var: Optional[torch.Tensor] = None,
        mastery_scalar: float = 0.0,
    ) -> PlannerResult:
        if z0 is None:
            return PlannerResult(action_id=0, sequence=[0], score=0.0, scores=[0.0])

        beam: List[Tuple[float, List[int], torch.Tensor]] = [(0.0, [], z0.detach())]
        best = beam[0]

        for depth in range(self.horizon):
            new_beam: List[Tuple[float, List[int], torch.Tensor]] = []
            for score, seq, z in beam:
                for aid in range(NUM_WORLD_ACTIONS):
                    avec = action_embed(torch.tensor(aid, device=z.device, dtype=torch.long)).view(-1)
                    mu, var, s = self._step_score(kernel, z, avec)
                    discount = self.gamma ** depth
                    total = score + discount * s
                    new_seq = seq + [aid]
                    new_beam.append((total, new_seq, mu))
                    if total > best[0]:
                        best = (total, new_seq, mu)
            new_beam.sort(key=lambda x: x[0], reverse=True)
            beam = new_beam[: self.beam_width]

        best_score, best_seq, _ = best
        return PlannerResult(
            action_id=int(best_seq[0]) if best_seq else 0,
            sequence=best_seq,
            score=float(best_score),
            scores=[float(b[0]) for b in beam],
        )
