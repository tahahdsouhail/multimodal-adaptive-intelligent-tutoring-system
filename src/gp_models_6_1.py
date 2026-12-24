"""
gp_models_6_1.py
Strict GP models for reward prediction (gpytorch required).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import math
import random
import warnings

import gpytorch
import torch
import torch.nn as nn


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _safe_var(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.clamp(x, min=eps)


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


class _SVGPBase(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points: torch.Tensor, input_dim: int):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        base_kernel = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=input_dim)
        self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)

    def forward(self, x: torch.Tensor):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


class SVGPRewardModel(nn.Module):
    """
    Variational GP for scalar reward prediction with buffer + train_step.
    Requires gpytorch; no fallbacks.
    """

    def __init__(
        self,
        input_dim: int,
        inducing: int = 128,
        max_points: int = 2000,
        device: str = "cpu",
        jitter: float = 1e-3,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.max_points = int(max_points)
        self.device = torch.device(device)
        self.jitter = float(jitter)

        self._buf_x: List[torch.Tensor] = []
        self._buf_y: List[torch.Tensor] = []

        self._n_stats: int = 0
        self._x_mean = torch.zeros(self.input_dim, device=self.device, dtype=torch.float32)
        self._x_M2 = torch.zeros(self.input_dim, device=self.device, dtype=torch.float32)
        self._x_var = torch.ones(self.input_dim, device=self.device, dtype=torch.float32)
        self._y_mean = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._y_M2 = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._y_var = torch.ones(1, device=self.device, dtype=torch.float32)

        Z = torch.randn(int(inducing), self.input_dim, device=self.device)
        self._model = _SVGPBase(Z, self.input_dim).to(self.device)
        self._likelihood = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
        self._mll = gpytorch.mlls.VariationalELBO(self._likelihood, self._model, num_data=1)
        self._opt = torch.optim.Adam(
            list(self._model.parameters()) + list(self._likelihood.parameters()),
            lr=1e-3,
        )

    def _update_stats(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self._n_stats += 1
        n = float(self._n_stats)
        dx = x - self._x_mean
        self._x_mean = self._x_mean + dx / n
        dx2 = x - self._x_mean
        self._x_M2 = self._x_M2 + dx * dx2
        if self._n_stats > 1:
            self._x_var = self._x_M2 / (self._n_stats - 1)
        dy = y - self._y_mean
        self._y_mean = self._y_mean + dy / n
        dy2 = y - self._y_mean
        self._y_M2 = self._y_M2 + dy * dy2
        if self._n_stats > 1:
            self._y_var = self._y_M2 / (self._n_stats - 1)

    def _norm_x(self, x: torch.Tensor) -> torch.Tensor:
        if self._n_stats < 2:
            return x - self._x_mean
        return (x - self._x_mean) / torch.sqrt(_safe_var(self._x_var))

    def _norm_y(self, y: torch.Tensor) -> torch.Tensor:
        if self._n_stats < 2:
            return y - self._y_mean
        return (y - self._y_mean) / torch.sqrt(_safe_var(self._y_var))

    def _denorm_y(self, y: torch.Tensor) -> torch.Tensor:
        if self._n_stats < 2:
            return y + self._y_mean
        return y * torch.sqrt(_safe_var(self._y_var)) + self._y_mean

    def online_buffer_add(self, x: torch.Tensor, y: float, meta: Optional[Dict[str, Any]] = None) -> None:
        x = torch.as_tensor(x, device=self.device, dtype=torch.float32).view(-1)
        if x.numel() != self.input_dim:
            raise ValueError(f"input_dim mismatch: expected {self.input_dim}, got {x.numel()}")
        y_t = torch.tensor([float(y)], device=self.device, dtype=torch.float32)
        self._update_stats(x, y_t)
        self._buf_x.append(x.detach())
        self._buf_y.append(y_t.detach())
        if len(self._buf_x) > self.max_points:
            drop = len(self._buf_x) - self.max_points
            del self._buf_x[:drop]
            del self._buf_y[:drop]

    def predict_mean_std(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.as_tensor(x, device=self.device, dtype=torch.float32).view(-1, self.input_dim)
        if x.shape[1] != self.input_dim:
            raise ValueError(f"input_dim mismatch: expected {self.input_dim}, got {x.shape[1]}")
        self._model.eval()
        self._likelihood.eval()
        with torch.no_grad(), gpytorch.settings.cholesky_jitter(self.jitter):
            xn = self._norm_x(x)
            post = self._likelihood(self._model(xn))
            mu = self._denorm_y(post.mean.view(-1))
            std = post.variance.clamp_min(1e-6).sqrt().view(-1)
            std = std * torch.sqrt(_safe_var(self._y_var))
        return mu, std

    def train_step(self, steps: int = 10, batch_size: int = 32) -> int:
        if not self._buf_x:
            return 0
        steps = int(max(1, steps))
        batch_size = int(max(1, batch_size))
        n = len(self._buf_x)
        self._model.train()
        self._likelihood.train()
        warned = False
        for _ in range(steps):
            idx = [random.randrange(0, n) for _ in range(min(batch_size, n))]
            xb = torch.stack([self._buf_x[i] for i in idx], dim=0)
            yb = torch.stack([self._buf_y[i] for i in idx], dim=0).view(-1)
            xb = self._norm_x(xb)
            yb = self._norm_y(yb).view(-1)
            self._mll.num_data = len(self._buf_x)
            self._opt.zero_grad(set_to_none=True)
            with gpytorch.settings.cholesky_jitter(self.jitter):
                out = self._model(xb)
                loss = -self._mll(out, yb)
            if not torch.isfinite(loss):
                if not warned:
                    print("[gp] non-finite loss; skipping step")
                    warned = True
                continue
            loss.backward()
            self._opt.step()
        return steps

    def _pack_state(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "max_points": self.max_points,
            "jitter": self.jitter,
            "buf_x": self._buf_x,
            "buf_y": self._buf_y,
            "model_state": self._model.state_dict(),
            "likelihood_state": self._likelihood.state_dict(),
            "opt_state": self._opt.state_dict(),
            "x_mean": self._x_mean,
            "x_var": self._x_var,
            "x_M2": self._x_M2,
            "y_mean": self._y_mean,
            "y_var": self._y_var,
            "y_M2": self._y_M2,
            "n_stats": self._n_stats,
        }

    def save_state(self, path: str) -> None:
        torch.save(self._pack_state(), path)

    def load_state(self, path: str) -> bool:
        try:
            data = _torch_load_compat(path, map_location=self.device)
        except Exception:
            return False
        if int(data.get("input_dim", -1)) != self.input_dim:
            return False
        try:
            self._buf_x = list(data.get("buf_x", []))
            self._buf_y = list(data.get("buf_y", []))
            self._model.load_state_dict(data["model_state"])
            self._likelihood.load_state_dict(data["likelihood_state"])
            self._opt.load_state_dict(data["opt_state"])
            self._x_mean = torch.as_tensor(data.get("x_mean", self._x_mean), device=self.device)
            self._x_var = torch.as_tensor(data.get("x_var", self._x_var), device=self.device)
            self._x_M2 = torch.as_tensor(data.get("x_M2", self._x_M2), device=self.device)
            self._y_mean = torch.as_tensor(data.get("y_mean", self._y_mean), device=self.device)
            self._y_var = torch.as_tensor(data.get("y_var", self._y_var), device=self.device)
            self._y_M2 = torch.as_tensor(data.get("y_M2", self._y_M2), device=self.device)
            self._n_stats = int(data.get("n_stats", 0))
        except Exception:
            return False
        return True


class MultiTaskSVGPModel(nn.Module):
    """
    Multi-output GP using independent SVGP heads per output dimension.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 4,
        inducing: int = 64,
        max_points: int = 2000,
        device: str = "cpu",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.device = torch.device(device)
        self.models = nn.ModuleList(
            [
                SVGPRewardModel(
                    input_dim=self.input_dim,
                    inducing=inducing,
                    max_points=max_points,
                    device=str(self.device),
                )
                for _ in range(self.output_dim)
            ]
        )

    def online_buffer_add(self, x: torch.Tensor, y_vec: List[float], meta: Optional[Dict[str, Any]] = None) -> None:
        for i, m in enumerate(self.models):
            y = float(y_vec[i]) if i < len(y_vec) else 0.0
            m.online_buffer_add(x, y, meta=meta)

    def predict_mean_std(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        means = []
        stds = []
        for m in self.models:
            mu, sd = m.predict_mean_std(x)
            means.append(mu)
            stds.append(sd)
        return torch.stack(means, dim=-1), torch.stack(stds, dim=-1)

    def train_step(self, steps: int = 10) -> int:
        total = 0
        for m in self.models:
            total += m.train_step(steps=steps)
        return total

    def save_state(self, path: str) -> None:
        payload = {"output_dim": self.output_dim, "states": []}
        for m in self.models:
            payload["states"].append(m._pack_state())
        torch.save(payload, path)

    def load_state(self, path: str) -> bool:
        try:
            data = _torch_load_compat(path, map_location=self.device)
        except Exception:
            return False
        states = data.get("states") or []
        if not states:
            return False
        for m, s in zip(self.models, states):
            try:
                if int(s.get("input_dim", -1)) != m.input_dim:
                    continue
                m._buf_x = list(s.get("buf_x", []))
                m._buf_y = list(s.get("buf_y", []))
                m._model.load_state_dict(s["model_state"])
                m._likelihood.load_state_dict(s["likelihood_state"])
                m._opt.load_state_dict(s["opt_state"])
                m._x_mean = torch.as_tensor(s.get("x_mean", m._x_mean), device=m.device)
                m._x_var = torch.as_tensor(s.get("x_var", m._x_var), device=m.device)
                m._x_M2 = torch.as_tensor(s.get("x_M2", m._x_M2), device=m.device)
                m._y_mean = torch.as_tensor(s.get("y_mean", m._y_mean), device=m.device)
                m._y_var = torch.as_tensor(s.get("y_var", m._y_var), device=m.device)
                m._y_M2 = torch.as_tensor(s.get("y_M2", m._y_M2), device=m.device)
                m._n_stats = int(s.get("n_stats", 0))
            except Exception:
                continue
        return True


class SimpleExactGPWindow(nn.Module):
    """
    Optional exact GP for sliding-window experiments (gpytorch required).
    """

    def __init__(self, input_dim: int, window: int = 256, device: str = "cpu"):
        super().__init__()
        self.input_dim = int(input_dim)
        self.window = int(window)
        self.device = torch.device(device)
        self._buf_x: List[torch.Tensor] = []
        self._buf_y: List[torch.Tensor] = []
        self._model = None
        self._likelihood = None
        self._n_stats: int = 0
        self._x_mean = torch.zeros(self.input_dim, device=self.device, dtype=torch.float32)
        self._x_M2 = torch.zeros(self.input_dim, device=self.device, dtype=torch.float32)
        self._x_var = torch.ones(self.input_dim, device=self.device, dtype=torch.float32)

        class _ExactGP(gpytorch.models.ExactGP):
            def __init__(self, train_x, train_y, likelihood):
                super().__init__(train_x, train_y, likelihood)
                self.mean_module = gpytorch.means.ConstantMean()
                base_kernel = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=input_dim)
                self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)

            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(
                    self.mean_module(x), self.covar_module(x)
                )

        self._ExactGP = _ExactGP

    def _update_x_stats(self, x: torch.Tensor) -> None:
        self._n_stats += 1
        n = float(self._n_stats)
        dx = x - self._x_mean
        self._x_mean = self._x_mean + dx / n
        dx2 = x - self._x_mean
        self._x_M2 = self._x_M2 + dx * dx2
        if self._n_stats > 1:
            self._x_var = self._x_M2 / (self._n_stats - 1)

    def _norm_x(self, x: torch.Tensor) -> torch.Tensor:
        if self._n_stats < 2:
            return x - self._x_mean
        return (x - self._x_mean) / torch.sqrt(_safe_var(self._x_var))

    def online_buffer_add(self, x: torch.Tensor, y: float, meta: Optional[Dict[str, Any]] = None) -> None:
        x = torch.as_tensor(x, device=self.device, dtype=torch.float32).view(-1)
        if x.numel() != self.input_dim:
            raise ValueError(f"input_dim mismatch: expected {self.input_dim}, got {x.numel()}")
        y_t = torch.tensor([float(y)], device=self.device, dtype=torch.float32)
        self._update_x_stats(x)
        self._buf_x.append(x.detach())
        self._buf_y.append(y_t.detach())
        if len(self._buf_x) > self.window:
            drop = len(self._buf_x) - self.window
            del self._buf_x[:drop]
            del self._buf_y[:drop]

    def train_step(self) -> int:
        if not self._buf_x:
            return 0
        train_x = self._norm_x(torch.stack(self._buf_x, dim=0))
        train_y = torch.stack(self._buf_y, dim=0).view(-1)
        self._likelihood = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
        self._model = self._ExactGP(train_x, train_y, self._likelihood).to(self.device)
        return 1

    def predict_mean_std(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.as_tensor(x, device=self.device, dtype=torch.float32).view(-1, self.input_dim)
        if x.shape[1] != self.input_dim:
            raise ValueError(f"input_dim mismatch: expected {self.input_dim}, got {x.shape[1]}")
        if self._model is None or self._likelihood is None:
            raise RuntimeError("Exact GP model is not trained yet.")
        self._model.eval()
        self._likelihood.eval()
        with torch.no_grad(), gpytorch.settings.cholesky_jitter(1e-3):
            post = self._likelihood(self._model(self._norm_x(x)))
            mu = post.mean.view(-1)
            std = post.variance.clamp_min(1e-6).sqrt().view(-1)
        return mu, std

    def save_state(self, path: str) -> None:
        payload = {
            "input_dim": self.input_dim,
            "window": self.window,
            "buf_x": self._buf_x,
            "buf_y": self._buf_y,
            "model_state": self._model.state_dict() if self._model is not None else None,
            "likelihood_state": self._likelihood.state_dict() if self._likelihood is not None else None,
            "x_mean": self._x_mean,
            "x_var": self._x_var,
            "x_M2": self._x_M2,
            "n_stats": self._n_stats,
        }
        torch.save(payload, path)

    def load_state(self, path: str) -> bool:
        try:
            data = _torch_load_compat(path, map_location=self.device)
        except Exception:
            return False
        if int(data.get("input_dim", -1)) != self.input_dim:
            return False
        try:
            self._buf_x = list(data.get("buf_x", []))
            self._buf_y = list(data.get("buf_y", []))
            self._x_mean = torch.as_tensor(data.get("x_mean", self._x_mean), device=self.device)
            self._x_var = torch.as_tensor(data.get("x_var", self._x_var), device=self.device)
            self._x_M2 = torch.as_tensor(data.get("x_M2", self._x_M2), device=self.device)
            self._n_stats = int(data.get("n_stats", 0))
            if data.get("model_state") is not None:
                train_x = self._norm_x(torch.stack(self._buf_x, dim=0)) if self._buf_x else torch.zeros(1, self.input_dim, device=self.device)
                train_y = torch.stack(self._buf_y, dim=0).view(-1) if self._buf_y else torch.zeros(1, device=self.device)
                self._likelihood = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
                self._model = self._ExactGP(train_x, train_y, self._likelihood).to(self.device)
                self._model.load_state_dict(data["model_state"])
                if data.get("likelihood_state") is not None:
                    self._likelihood.load_state_dict(data["likelihood_state"])
        except Exception:
            return False
        return True
