"""T7: Elasticity, Euler-Bernoulli / Timoshenko beams, Kirchhoff plate, and 2D plane stress."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class ElasticityBeamProblem(PhysicsProblem):
    """T7: Supports 'euler_bernoulli', 'kirchhoff_plate', or 'plane_stress' modes."""

    def __init__(
        self,
        spec: ProblemSpec,
        mode: str = "euler_bernoulli",
        stiffness: float = 1.0,
        load_fn: Callable[[Tensor], Tensor] | None = None,
        nu: float = 0.3,
    ):
        super().__init__(spec)
        self.mode = mode
        self.stiffness = stiffness
        self.load_fn = load_fn
        self.nu = nu

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        u = model_fn(x)
        q = self.load_fn(x) if self.load_fn is not None else torch.zeros_like(u)

        if self.mode == "euler_bernoulli":
            w_xxxx = ad.nth_partial(u, x, dim=0, order=4, component=0)
            return {"beam": self.stiffness * w_xxxx - q}

        if self.mode == "kirchhoff_plate":
            w_xxxx = ad.nth_partial(u, x, dim=0, order=4, component=0)
            w_yyyy = ad.nth_partial(u, x, dim=1, order=4, component=0)
            w_xx = ad.second_partial(u, x, 0, 0, component=0)
            w_xxyy = ad.second_partial(w_xx, x, 1, 1, component=0)
            biharm = w_xxxx + 2.0 * w_xxyy + w_yyyy
            return {"plate": self.stiffness * biharm - q}

        if self.mode == "plane_stress":
            # Navier-Cauchy plane stress with Lame-like stiffness E/(1-nu^2)
            E = self.stiffness
            nu = self.nu
            c_fac = E / (1.0 - nu * nu)
            u_x = ad.partial(u, x, 0, 0)
            u_y = ad.partial(u, x, 1, 0)
            v_x = ad.partial(u, x, 0, 1)
            v_y = ad.partial(u, x, 1, 1)
            eps_xx = u_x
            eps_yy = v_y
            gamma_xy = u_y + v_x
            s_xx = c_fac * (eps_xx + nu * eps_yy)
            s_yy = c_fac * (eps_yy + nu * eps_xx)
            s_xy = c_fac * 0.5 * (1.0 - nu) * gamma_xy
            eq_x = ad.partial(s_xx, x, 0, 0) + ad.partial(s_xy, x, 1, 0) + q[:, 0:1]
            eq_y = ad.partial(s_xy, x, 0, 0) + ad.partial(s_yy, x, 1, 0) + q[:, 1:2]
            return {"eq_x": eq_x, "eq_y": eq_y}

        raise ValueError(f"Unknown T7 mode: {self.mode}")

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        ref = self.reference(x_bc)
        if ref is not None:
            return torch.mean((model_fn(x_bc) - ref) ** 2)
        return torch.mean(model_fn(x_bc) ** 2)
