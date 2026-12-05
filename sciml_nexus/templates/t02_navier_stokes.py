"""T2: 2D Incompressible Navier-Stokes (steady/transient, optional Boussinesq coupling)."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class IncompressibleNS2DProblem(PhysicsProblem):
    """T2: Continuity + x/y momentum in primitive variables (u, v, p[, T])."""

    def __init__(
        self,
        spec: ProblemSpec,
        nu: float = 0.01,
        transient: bool = False,
        boussinesq_buoyancy: float = 0.0,
        thermal_alpha: float = 0.0,
        body_force_fn: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None,
    ):
        super().__init__(spec)
        self.nu = nu
        self.transient = transient
        self.boussinesq_buoyancy = boussinesq_buoyancy
        self.thermal_alpha = thermal_alpha
        self.body_force_fn = body_force_fn

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]

        u_x = ad.partial(out, x, dim=0, component=0)
        u_y = ad.partial(out, x, dim=1, component=0)
        v_x = ad.partial(out, x, dim=0, component=1)
        v_y = ad.partial(out, x, dim=1, component=1)
        p_x = ad.partial(out, x, dim=0, component=2)
        p_y = ad.partial(out, x, dim=1, component=2)

        lap_u = ad.laplacian(out, x, dims=[0, 1], component=0)
        lap_v = ad.laplacian(out, x, dims=[0, 1], component=1)

        mom_x = u * u_x + v * u_y + p_x - self.nu * lap_u
        mom_y = u * v_x + v * v_y + p_y - self.nu * lap_v
        cont = u_x + v_y

        if self.transient and "t" in self.spec.coord_keys:
            t_dim = self.spec.coord_keys.index("t")
            mom_x = mom_x + ad.partial(out, x, dim=t_dim, component=0)
            mom_y = mom_y + ad.partial(out, x, dim=t_dim, component=1)

        if self.body_force_fn is not None:
            fx, fy = self.body_force_fn(x)
            mom_x = mom_x - fx
            mom_y = mom_y - fy

        res = {"continuity": cont, "mom_x": mom_x, "mom_y": mom_y}

        if self.boussinesq_buoyancy != 0.0 and out.shape[-1] >= 4:
            temp = out[:, 3:4]
            mom_y = mom_y - self.boussinesq_buoyancy * temp
            res["mom_y"] = mom_y
            t_x = ad.partial(out, x, dim=0, component=3)
            t_y = ad.partial(out, x, dim=1, component=3)
            lap_t = ad.laplacian(out, x, dims=[0, 1], component=3)
            energy = u * t_x + v * t_y - self.thermal_alpha * lap_t
            if self.transient and "t" in self.spec.coord_keys:
                t_dim = self.spec.coord_keys.index("t")
                energy = energy + ad.partial(out, x, dim=t_dim, component=3)
            res["energy"] = energy

        return res

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        ref = self.reference(x_bc)
        if ref is not None:
            return torch.mean((model_fn(x_bc) - ref) ** 2)
        return torch.mean(model_fn(x_bc)[:, :2] ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        ref = self.reference(x_ic)
        if ref is not None:
            return torch.mean((model_fn(x_ic) - ref) ** 2)
        return torch.zeros((), dtype=x_ic.dtype, device=x_ic.device)
