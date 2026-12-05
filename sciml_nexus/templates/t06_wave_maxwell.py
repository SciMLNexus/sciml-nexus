"""T6: Wave, telegraph, Maxwell, and Sine-Gordon template."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class WaveTelegraphProblem(PhysicsProblem):
    """T6: tau * u_tt + damp * u_t - c^2 * Lap(u) + nonlinear(u) - f = 0."""

    def __init__(
        self,
        spec: ProblemSpec,
        c_speed: float = 1.0,
        tau: float = 1.0,
        damp: float = 0.0,
        nonlinear_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ):
        super().__init__(spec)
        self.c_speed = c_speed
        self.tau = tau
        self.damp = damp
        self.nonlinear_fn = nonlinear_fn
        self.time_dim = spec.coord_keys.index("t") if "t" in spec.coord_keys else None
        self.spatial_dims = [i for i, k in enumerate(spec.coord_keys) if k != "t"]

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        u = model_fn(x)
        cols = []
        for c in range(u.shape[-1]):
            term = -(self.c_speed ** 2) * ad.laplacian(u, x, dims=self.spatial_dims, component=c)
            if self.time_dim is not None:
                if self.tau != 0.0:
                    term = term + self.tau * ad.second_partial(u, x, self.time_dim, self.time_dim, component=c)
                if self.damp != 0.0:
                    term = term + self.damp * ad.partial(u, x, dim=self.time_dim, component=c)
            cols.append(term)
        res = torch.cat(cols, dim=-1)
        if self.nonlinear_fn is not None:
            res = res + self.nonlinear_fn(u, x)
        return {"wave": res}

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
