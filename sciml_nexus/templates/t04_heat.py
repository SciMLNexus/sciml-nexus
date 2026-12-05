"""T4: Heat & diffusion template (1D/2D/radial/spherical, nonlinear, radiative, source)."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class HeatDiffusionProblem(PhysicsProblem):
    """T4: u_t - div(alpha(u,x) grad u) - source(u,x) = 0 (or steady)."""

    def __init__(
        self,
        spec: ProblemSpec,
        alpha: float | Callable[[Tensor, Tensor], Tensor] = 1.0,
        source_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        radial_power: int = 0,
        transient: bool | None = None,
    ):
        super().__init__(spec)
        self.alpha = alpha
        self.source_fn = source_fn
        self.radial_power = radial_power
        if transient is None:
            transient = "t" in spec.coord_keys
        self.transient = transient
        self.spatial_dims = [i for i, k in enumerate(spec.coord_keys) if k != "t"]

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        u = model_fn(x)
        diff = self.alpha(u, x) if callable(self.alpha) else self.alpha
        cols = []
        for c in range(u.shape[-1]):
            term = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
            if self.transient and "t" in self.spec.coord_keys:
                t_dim = self.spec.coord_keys.index("t")
                term = term + ad.partial(u, x, dim=t_dim, component=c)

            if callable(self.alpha):
                g = ad.grad(u, x, component=c)
                div_term = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
                for d in self.spatial_dims:
                    flux_d = diff * g[:, d : d + 1]
                    (d_flux,) = torch.autograd.grad(
                        flux_d, x, grad_outputs=torch.ones_like(flux_d), create_graph=True, retain_graph=True
                    )
                    div_term = div_term + d_flux[:, d : d + 1]
                lap = div_term
            else:
                lap = diff * ad.laplacian(u, x, dims=self.spatial_dims, component=c)

            if self.radial_power > 0:
                r = x[:, self.spatial_dims[0] : self.spatial_dims[0] + 1].clamp(min=1e-4)
                u_r = ad.partial(u, x, dim=self.spatial_dims[0], component=c)
                lap = lap + diff * (self.radial_power / r) * u_r

            cols.append(term - lap)

        res = torch.cat(cols, dim=-1)
        if self.source_fn is not None:
            res = res - self.source_fn(u, x)
        return {"heat": res}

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
