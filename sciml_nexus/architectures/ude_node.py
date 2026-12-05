"""UDE and Neural ODE backbone with torchdiffeq + pure-PyTorch RK4 fallback."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sciml_nexus.architectures.base import BaseBackbone

try:
    from torchdiffeq import odeint as _torchdiffeq_odeint  # type: ignore

    HAS_TORCHDIFFEQ = True
except ImportError:
    _torchdiffeq_odeint = None
    HAS_TORCHDIFFEQ = False


def rk4_integrate(
    rhs_fn: Callable[[Tensor, Tensor], Tensor],
    y0: Tensor,
    t_grid: Tensor,
) -> Tensor:
    """Differentiable fixed-step RK4 ODE integrator returning shape (T, B, state_dim)."""
    ys = [y0]
    y = y0
    for i in range(t_grid.shape[0] - 1):
        t = t_grid[i]
        dt = t_grid[i + 1] - t_grid[i]
        k1 = rhs_fn(t, y)
        k2 = rhs_fn(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = rhs_fn(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = rhs_fn(t + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        ys.append(y)
    return torch.stack(ys, dim=0)


class UDENeuralODEBackbone(BaseBackbone):
    """Unified UDE (mechanistic f_known + NN closure) and Neural ODE backbone."""

    backbone_name = "ude_node"

    def __init__(
        self,
        spec: Any,
        hidden_dim: int = 48,
        depth: int = 3,
        known_rhs_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ):
        super().__init__(spec)
        self.state_dim = spec.output_dim
        self.is_ude = spec.backbone == "ude"
        self.known_rhs_fn = known_rhs_fn

        # Input is [state, t_normalized]
        layers: list[nn.Module] = [nn.Linear(self.state_dim + 1, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, self.state_dim))
        self.closure_net = nn.Sequential(*layers)

        # Small final layer init for UDE stability
        if self.is_ude:
            nn.init.normal_(self.closure_net[-1].weight, std=1e-2)
            nn.init.zeros_(self.closure_net[-1].bias)

        t_lo, t_hi = spec.bounds.get("t", (0.0, 1.0))
        self.register_buffer("t_lo", torch.tensor(float(t_lo)))
        self.register_buffer("t_span", torch.tensor(max(float(t_hi - t_lo), 1e-6)))

    def rhs(
        self,
        t: Tensor,
        y: Tensor,
        known_rhs_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> Tensor:
        t_norm = ((t - self.t_lo) / self.t_span).expand(y.shape[0], 1)
        nn_term = self.closure_net(torch.cat([y, t_norm], dim=-1))
        fn = known_rhs_fn if known_rhs_fn is not None else self.known_rhs_fn
        if self.is_ude and fn is not None:
            return fn(t, y) + nn_term
        return nn_term

    def forward(self, y0: Tensor, t_grid: Tensor) -> Tensor:
        """Integrate from y0 (B, state_dim) over t_grid (T,) -> (T, B, state_dim)."""
        return rk4_integrate(lambda t, y: self.rhs(t, y), y0, t_grid)

    def integrate(
        self,
        y0: Tensor,
        t_grid: Tensor,
        known_rhs_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        use_torchdiffeq: bool = True,
    ) -> Tensor:
        def fn(t: Tensor, y: Tensor) -> Tensor:
            return self.rhs(t, y, known_rhs_fn=known_rhs_fn)

        if use_torchdiffeq and HAS_TORCHDIFFEQ and _torchdiffeq_odeint is not None:
            return _torchdiffeq_odeint(fn, y0, t_grid, method="rk4")
        return rk4_integrate(fn, y0, t_grid)

    def sample_export_input(self) -> tuple[Tensor, Tensor]:
        y0 = torch.ones(2, self.state_dim, dtype=torch.float32)
        t_lo, t_hi = self.spec.bounds.get("t", (0.0, 1.0))
        t_grid = torch.linspace(float(t_lo), float(t_hi), 10, dtype=torch.float32)
        return (y0, t_grid)

    def compute_loss(self, problem: Any, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        y0 = batch["y0"]
        t_grid = batch["t_grid"]
        y_true = batch["y_true"]  # (T, B, state_dim)

        known_fn = getattr(problem, "known_rhs", None) if self.is_ude else None
        y_pred = self.integrate(y0, t_grid, known_rhs_fn=known_fn)
        data_loss = F.mse_loss(y_pred, y_true)
        reg = 1e-4 * sum(p.pow(2).mean() for p in self.closure_net.parameters())
        loss = data_loss + reg
        return loss, {
            "data": float(data_loss.detach().item()),
            "reg": float(reg.detach().item()),
            "total": float(loss.detach().item()),
        }
