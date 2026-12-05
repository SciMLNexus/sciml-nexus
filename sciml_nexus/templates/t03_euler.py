"""T3: Compressible Euler 1D / quasi-1D template in primitive variables (rho, u, p)."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class CompressibleEuler1DProblem(PhysicsProblem):
    """T3: 1D transient or quasi-1D steady Euler equations with ideal-gas EOS."""

    def __init__(
        self,
        spec: ProblemSpec,
        gamma: float = 1.4,
        nu_art: float = 0.0,
        area_fn: Callable[[Tensor], Tensor] | None = None,
        steady: bool = False,
    ):
        super().__init__(spec)
        self.gamma = gamma
        self.nu_art = nu_art
        self.area_fn = area_fn
        self.steady = steady

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        rho = out[:, 0:1]
        u = out[:, 1:2]
        p = out[:, 2:3]

        rho_x = ad.partial(out, x, dim=0, component=0)
        u_x = ad.partial(out, x, dim=0, component=1)
        p_x = ad.partial(out, x, dim=0, component=2)

        E = p / (self.gamma - 1.0) + 0.5 * rho * (u ** 2)
        E_x = p_x / (self.gamma - 1.0) + 0.5 * rho_x * (u ** 2) + rho * u * u_x

        mass = rho * u_x + u * rho_x
        mom = rho * u * u_x + p_x
        energy = (E + p) * u_x + u * (E_x + p_x)

        if not self.steady and "t" in self.spec.coord_keys:
            t_dim = self.spec.coord_keys.index("t")
            rho_t = ad.partial(out, x, dim=t_dim, component=0)
            u_t = ad.partial(out, x, dim=t_dim, component=1)
            p_t = ad.partial(out, x, dim=t_dim, component=2)
            E_t = p_t / (self.gamma - 1.0) + 0.5 * rho_t * (u ** 2) + rho * u * u_t
            mass = mass + rho_t
            mom = mom + rho * u_t + u * rho_t - (u * rho_t + rho * u_t) * 0.0  # rho_t*u + rho*u_t + (rho*u^2+p)_x
            # Wait: conservative momentum is (rho*u)_t + (rho*u^2 + p)_x = rho_t*u + rho*u_t + 2*rho*u*u_x + rho_x*u^2 + p_x
            mom = rho_t * u + rho * u_t + 2.0 * rho * u * u_x + rho_x * (u ** 2) + p_x
            mass = rho_t + rho * u_x + u * rho_x
            energy = E_t + (E + p) * u_x + u * (E_x + p_x)

        if self.area_fn is not None:
            area = self.area_fn(x[:, 0:1])
            dA_dx = ad.partial(area, x, dim=0, component=0) if area.requires_grad else (
                torch.autograd.grad(area.sum(), x, create_graph=True, retain_graph=True)[0][:, 0:1]
            )
            a_ratio = dA_dx / area
            mass = mass + rho * u * a_ratio
            mom = rho * u * u_x + p_x
            energy = energy + u * (E + p) * a_ratio

        if self.nu_art > 0.0:
            mass = mass - self.nu_art * ad.second_partial(out, x, 0, 0, component=0)
            mom = mom - self.nu_art * ad.second_partial(out, x, 0, 0, component=1)
            energy = energy - self.nu_art * ad.second_partial(out, x, 0, 0, component=2)

        return {"mass": mass, "momentum": mom, "energy": energy}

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
