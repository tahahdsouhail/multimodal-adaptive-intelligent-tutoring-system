"""
outcome_model_6_1.py

Model-based learner for Zeus 6.1:
- Predicts outcome of taking a candidate action in a given state.

Inputs (vector):
- mastery_scalar
- step_frac
- bloom_level_id (optional onehot-ish)
- action_id (onehot-ish via embedding)
- signals: salience, surprise, uncertainty, novelty, max_sim
- (optional) text embedding projection if you pass it

Outputs:
- score_pred in [0,1]
- missing_prereq_prob in [0,1] (binary proxy)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List
import warnings

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None


@dataclass
class OutcomePred:
    score_pred: float
    missing_prereq_prob: float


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


class OutcomeModel61(nn.Module):
    def __init__(self, in_dim: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_actions = int(num_actions)
        self.action_emb = nn.Embedding(self.num_actions, 16)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim + 16, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head_score = nn.Linear(hidden, 1)
        self.head_prereq = nn.Linear(hidden, 1)

    def forward(self, x: "torch.Tensor", action_id: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
        a = self.action_emb(action_id.long())
        h = self.net(torch.cat([x, a], dim=-1))
        score = torch.sigmoid(self.head_score(h)).squeeze(-1)
        prereq = torch.sigmoid(self.head_prereq(h)).squeeze(-1)
        return score, prereq


class OutcomePredictor:
    """
    Lightweight wrapper: load/save, predict, and planner scoring.
    """
    def __init__(self, model: OutcomeModel61, device: Optional[str] = None):
        self.model = model
        self.device = torch.device(device or "cpu")
        self.model.to(self.device)
        self.model.eval()

    def predict(self, x_vec: List[float], action_id: int) -> OutcomePred:
        x = torch.tensor([x_vec], dtype=torch.float32, device=self.device)
        a = torch.tensor([action_id], dtype=torch.long, device=self.device)
        with torch.no_grad():
            s, p = self.model(x, a)
        return OutcomePred(score_pred=float(s.item()), missing_prereq_prob=float(p.item()))

    def score_actions(self, x_vec: List[float], candidate_action_ids: List[int]) -> Dict[int, float]:
        """
        Returns expected utility score per action.
        You can combine this with planner score.
        """
        scores = {}
        for aid in candidate_action_ids:
            pred = self.predict(x_vec, aid)
            # utility: score minus prereq-risk penalty
            util = pred.score_pred - 0.25 * pred.missing_prereq_prob
            scores[aid] = float(util)
        return scores

    def save(self, path: str):
        torch.save({"state_dict": self.model.state_dict(), "in_dim": self.model.in_dim, "num_actions": self.model.num_actions}, path)

    @staticmethod
    def load(path: str, device: Optional[str] = None) -> "OutcomePredictor":
        blob = _torch_load_compat(path, map_location="cpu")
        model = OutcomeModel61(in_dim=int(blob["in_dim"]), num_actions=int(blob["num_actions"]))
        model.load_state_dict(blob["state_dict"])
        return OutcomePredictor(model=model, device=device)
