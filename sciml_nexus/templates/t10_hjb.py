"""T10: Hamilton-Jacobi-Bellman (HJB) / optimal control value PDE template."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class HJBControlProblem(PhysicsProblem):
    """T10: V_t + H(x, t, V, V_x, V_xx) = 0 with pluggable Hamiltonian."""

    def __init__(
        self,
        spec: ProblemSpec,
        hamiltonian_fn: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor] | None = None,
    ):
        super().__init__(spec)
        self.hamiltonian_fn = hamiltonian_fn

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        V = model_fn(x)
        t_dim = self.spec.coord_keys.index("t") if "t" in self.spec.coord_keys else 1
        V_t = ad.partial(V, x, dim=t_dim, component=0)
        V_x = ad.partial(V, x, dim=0, component=0)
        V_xx = ad.second_partial(V, x, 0, 0, component=0)
        if self.hamiltonian_fn is not None:
            ham = self.hamiltonian_fn(x, V, V_x, V_xx)
        else:
            ham = -0.5 * (V_x ** 2) + 0.5 * V_xx
        return {"hjb": V_t + ham}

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
