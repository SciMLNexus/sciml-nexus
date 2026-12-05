"""T9: Black-Scholes family and parabolic quant-finance PDE template."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class BlackScholesTemplateProblem(PhysicsProblem):
    """T9: V_t + 0.5*sigma^2*S^2*V_SS + r*S*V_S - r*V = 0 (supports 1D/2D/custom)."""

    def __init__(self, spec: ProblemSpec, r: float = 0.05, sigma: float = 0.2):
        super().__init__(spec)
        self.r = r
        self.sigma = sigma

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        V = model_fn(x)
        S = x[:, 0:1]
        t_dim = self.spec.coord_keys.index("t") if "t" in self.spec.coord_keys else x.shape[-1] - 1
        V_t = ad.partial(V, x, dim=t_dim, component=0)
        V_S = ad.partial(V, x, dim=0, component=0)
        V_SS = ad.second_partial(V, x, 0, 0, component=0)
        pde = V_t + 0.5 * (self.sigma ** 2) * (S ** 2) * V_SS + self.r * S * V_S - self.r * V
        return {"bs_pde": pde}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        ref = self.reference(x_bc)
        if ref is not None:
            return torch.mean((model_fn(x_bc) - ref) ** 2)
        return torch.zeros((), dtype=x_bc.dtype, device=x_bc.device)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        ref = self.reference(x_ic)
        if ref is not None:
            return torch.mean((model_fn(x_ic) - ref) ** 2)
        return torch.zeros((), dtype=x_ic.dtype, device=x_ic.device)
