"""T8: Linear and Nonlinear Schrodinger template (steady eigenstate & complex split)."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class SchrodingerProblem(PhysicsProblem):
    """T8: Steady (-0.5*psi_xx + (V - E)*psi = 0) or transient NLS (i*psi_t + 0.5*psi_xx + beta*|psi|^2*psi = 0)."""

    def __init__(
        self,
        spec: ProblemSpec,
        potential_fn: Callable[[Tensor], Tensor] | None = None,
        energy: float = 0.5,
        beta: float = 1.0,
        steady: bool | None = None,
    ):
        super().__init__(spec)
        self.potential_fn = potential_fn
        self.energy = energy
        self.beta = beta
        if steady is None:
            steady = "t" not in spec.coord_keys
        self.steady = steady

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        V = self.potential_fn(x) if self.potential_fn is not None else torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)

        if self.steady:
            psi = out[:, 0:1]
            psi_xx = ad.second_partial(out, x, 0, 0, component=0)
            return {"schrodinger": -0.5 * psi_xx + (V - self.energy) * psi}

        t_dim = self.spec.coord_keys.index("t")
        u, v = out[:, 0:1], out[:, 1:2]
        u_t = ad.partial(out, x, t_dim, 0)
        v_t = ad.partial(out, x, t_dim, 1)
        u_xx = ad.second_partial(out, x, 0, 0, 0)
        v_xx = ad.second_partial(out, x, 0, 0, 1)
        amp2 = u * u + v * v
        # i*(u_t + i v_t) + 0.5*(u_xx + i v_xx) + (beta*|psi|^2 - V)*(u + i v) = 0
        res_re = -v_t + 0.5 * u_xx + (self.beta * amp2 - V) * u
        res_im = u_t + 0.5 * v_xx + (self.beta * amp2 - V) * v
        return {"nls_re": res_re, "nls_im": res_im}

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
