"""T12: Mechanistic ODE system supporting PINN/PI-KAN autodiff and UDE/Neural-ODE trajectories."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.core.datagen import solve_ode_rk4


class MechanisticODEProblem(PhysicsProblem):
    """T12: dy/dt = f_known(t, y) [+ f_closure(t, y)] with PINN and UDE/NODE support."""

    def __init__(
        self,
        spec: ProblemSpec,
        rhs_torch_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        known_rhs_torch_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        y0_default: list[float] | None = None,
        second_order: bool = False,
    ):
        super().__init__(spec)
        self.rhs_torch_fn = rhs_torch_fn
        self.known_rhs_torch_fn = known_rhs_torch_fn
        self.y0_default = y0_default or [1.0] * spec.output_dim
        self.second_order = second_order

    def known_rhs(self, t: Tensor, y: Tensor) -> Tensor:
        if self.known_rhs_torch_fn is not None:
            return self.known_rhs_torch_fn(t, y)
        if self.rhs_torch_fn is not None:
            return self.rhs_torch_fn(t, y)
        return torch.zeros_like(y)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        if hasattr(model_fn, "rhs"):
            y_sample = torch.tensor(self.y0_default, dtype=x.dtype, device=x.device).unsqueeze(0).expand(x.shape[0], -1)
            pred_rhs = model_fn.rhs(x[:, 0:1], y_sample)
            true_rhs = self.known_rhs(x[:, 0:1], y_sample)
            return {"ode_closure": pred_rhs - true_rhs}

        y = model_fn(x)
        if self.second_order:
            d2y = ad.second_partial(y, x, 0, 0, component=0)
            dy = ad.partial(y, x, dim=0, component=0)
            if self.rhs_torch_fn is not None:
                return {"ode": d2y - self.rhs_torch_fn(x, torch.cat([y, dy], dim=-1))}
            return {"ode": d2y + y}

        cols = [ad.partial(y, x, dim=0, component=c) for c in range(y.shape[-1])]
        dy_dt = torch.cat(cols, dim=-1)
        t_col = x[:, 0:1]
        rhs = self.rhs_torch_fn(t_col, y) if self.rhs_torch_fn is not None else -y
        return {"ode": dy_dt - rhs}

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        t_lo = float(self.spec.bounds[self.spec.coord_keys[0]][0])
        x0 = torch.full_like(x_ic, t_lo)
        y0 = torch.tensor(self.y0_default, dtype=x_ic.dtype, device=x_ic.device).unsqueeze(0)
        return torch.mean((model_fn(x0) - y0) ** 2)

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return self.ic_loss(model_fn, x_bc)

    def _np_rhs(self, t: float, y_np: np.ndarray) -> np.ndarray:
        t_t = torch.tensor(t, dtype=torch.float64)
        y_t = torch.tensor(y_np, dtype=torch.float64).unsqueeze(0)
        with torch.no_grad():
            fn = self.rhs_torch_fn if self.rhs_torch_fn is not None else self.known_rhs_torch_fn
            out = fn(t_t, y_t) if fn is not None else -y_t
        return out.squeeze(0).numpy()

    def reference(self, x: Tensor) -> Tensor | None:
        if self.second_order or (self.rhs_torch_fn is None and self.known_rhs_torch_fn is None):
            return None
        t_lo, t_hi = self.spec.bounds[self.spec.coord_keys[0]]
        t_grid = np.linspace(float(t_lo), float(t_hi), 101)
        traj = solve_ode_rk4(self._np_rhs, np.array(self.y0_default, dtype=np.float64), t_grid)
        t_req = x[:, 0].detach().cpu().numpy()
        cols = [np.interp(t_req, t_grid, traj[:, c]) for c in range(traj.shape[1])]
        return torch.tensor(np.stack(cols, axis=-1), dtype=x.dtype, device=x.device)

    def make_batch(self, n_colloc: int = 128, **kwargs) -> dict[str, Any]:
        if self.spec.backbone in {"ude", "neural_ode"}:
            steps = 12 if n_colloc <= 48 else 25
            if self.spec.datagen and "steps" in self.spec.datagen and n_colloc > 48:
                steps = min(int(self.spec.datagen["steps"]), 30)
            t_key = self.spec.coord_keys[0]
            t_lo, t_hi = self.spec.bounds[t_key]
            t_np = np.linspace(float(t_lo), float(t_hi), steps)
            y0_np = np.array(self.y0_default, dtype=np.float64)
            traj_list = []
            y0_list = []
            for s in [1.0, 0.9, 1.1, 0.95]:
                y0_s = y0_np * s
                y0_list.append(y0_s)
                traj_list.append(solve_ode_rk4(self._np_rhs, y0_s, t_np))
            y0_t = torch.tensor(np.stack(y0_list, axis=0), dtype=torch.float32)
            y_true = torch.tensor(np.stack(traj_list, axis=1), dtype=torch.float32)  # (T, B, D)
            t_grid = torch.tensor(t_np, dtype=torch.float32)
            return {"y0": y0_t, "t_grid": t_grid, "y_true": y_true}
        return super().make_batch(**kwargs)

    def verify_datagen_invariant(self) -> tuple[float, float]:
        """Verify RK4 reference trajectory satisfies 4th-order FD ODE residual."""
        t_key = self.spec.coord_keys[0]
        t_lo, t_hi = self.spec.bounds[t_key]
        t_np = np.linspace(float(t_lo), float(t_hi), 201)
        traj = solve_ode_rk4(self._np_rhs, np.array(self.y0_default, dtype=np.float64), t_np)
        dt = t_np[1] - t_np[0]
        # 4th-order central finite difference: (-f_{i+2} + 8 f_{i+1} - 8 f_{i-1} + f_{i-2}) / (12*dt)
        dydt_fd = (-traj[4:] + 8.0 * traj[3:-1] - 8.0 * traj[1:-3] + traj[:-4]) / (12.0 * dt)
        rhs_vals = np.stack([self._np_rhs(t_np[i], traj[i]) for i in range(2, len(t_np) - 2)], axis=0)
        res_ok = float(np.mean(np.abs(dydt_fd - rhs_vals)) / (np.mean(np.abs(rhs_vals)) + 1e-8))
        perturbed = traj * 1.5 + 0.5
        dydt_bad = (-perturbed[4:] + 8.0 * perturbed[3:-1] - 8.0 * perturbed[1:-3] + perturbed[:-4]) / (12.0 * dt)
        rhs_bad = np.stack([self._np_rhs(t_np[i], perturbed[i]) for i in range(2, len(t_np) - 2)], axis=0)
        res_bad = float(np.mean(np.abs(dydt_bad - rhs_bad)) / (np.mean(np.abs(rhs_vals)) + 1e-8))
        return res_ok, res_bad
