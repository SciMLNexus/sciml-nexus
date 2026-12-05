"""T5: Poisson, Helmholtz, eigenvalue, Eikonal, and Grad-Shafranov template."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class PoissonHelmholtzProblem(PhysicsProblem):
    """T5: -coeff * Lap(u) - k2 * u - rhs(u, x) = 0 (real or complex split)."""

    def __init__(
        self,
        spec: ProblemSpec,
        coeff: float = 1.0,
        k_squared: float = 0.0,
        rhs_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ):
        super().__init__(spec)
        self.coeff = coeff
        self.k_squared = k_squared
        self.rhs_fn = rhs_fn
        self.spatial_dims = list(range(len(spec.coord_keys)))

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        u = model_fn(x)
        cols = []
        for c in range(u.shape[-1]):
            lap = ad.laplacian(u, x, dims=self.spatial_dims, component=c)
            cols.append(-self.coeff * lap - self.k_squared * u[:, c : c + 1])
        res = torch.cat(cols, dim=-1)
        if self.rhs_fn is not None:
            res = res - self.rhs_fn(u, x)
        return {"elliptic": res}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        ref = self.reference(x_bc)
        if ref is not None:
            return torch.mean((model_fn(x_bc) - ref) ** 2)
        return torch.mean(model_fn(x_bc) ** 2)
