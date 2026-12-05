"""T11: Fokker-Planck / Ornstein-Uhlenbeck probability density evolution template."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class FokkerPlanckProblem(PhysicsProblem):
    """T11: p_t + d/dx(drift(x,t)*p) - 0.5 * d^2/dx^2(diff^2 * p) = 0."""

    def __init__(
        self,
        spec: ProblemSpec,
        drift_fn: Callable[[Tensor], Tensor] | None = None,
        diffusion: float = 1.0,
    ):
        super().__init__(spec)
        self.drift_fn = drift_fn
        self.diffusion = diffusion

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        p = model_fn(x)
        t_dim = self.spec.coord_keys.index("t") if "t" in self.spec.coord_keys else 1
        p_t = ad.partial(p, x, dim=t_dim, component=0)
        drift = self.drift_fn(x) if self.drift_fn is not None else -x[:, 0:1]
        flux_adv = drift * p
        d_adv = ad.partial(flux_adv, x, dim=0, component=0)
        p_xx = ad.second_partial(p, x, 0, 0, component=0)
        pde = p_t + d_adv - 0.5 * (self.diffusion ** 2) * p_xx
        return {"fokker_planck": pde}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        ref = self.reference(x_bc)
        if ref is not None:
            return torch.mean((model_fn(x_bc) - ref) ** 2)
        return torch.mean(model_fn(x_bc) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        ref = self.reference(x_ic)
        if ref is not None:
            return torch.mean((model_fn(x_ic) - ref) ** 2)
        return torch.zeros((), dtype=x_ic.dtype, device=x_ic.device)
