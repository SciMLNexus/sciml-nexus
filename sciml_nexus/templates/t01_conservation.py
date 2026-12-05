"""T1: Scalar/system conservation and advection-diffusion-reaction template."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class ConservationADRProblem(PhysicsProblem):
    """T1: u_t + d(flux(u))/dx = D * Lap(u) + reaction(u, x, t) + dispersion * u_xxx."""

    def __init__(
        self,
        spec: ProblemSpec,
        flux_fn: Callable[[Tensor], Tensor] | None = None,
        diffusivity: float | Callable[[Tensor, Tensor], Tensor] = 0.0,
        reaction_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        dispersion: float = 0.0,
        spatial_dims: list[int] | None = None,
        time_dim: int | None = None,
    ):
        super().__init__(spec)
        self.flux_fn = flux_fn
        self.diffusivity = diffusivity
        self.reaction_fn = reaction_fn
        self.dispersion = dispersion
        if time_dim is None and "t" in spec.coord_keys:
            time_dim = spec.coord_keys.index("t")
        self.time_dim = time_dim
        if spatial_dims is None:
            spatial_dims = [i for i, k in enumerate(spec.coord_keys) if k != "t"]
        self.spatial_dims = spatial_dims

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        u = model_fn(x)
        n_comp = u.shape[-1]
        flux = self.flux_fn(u) if self.flux_fn is not None else None
        diff = self.diffusivity(u, x) if callable(self.diffusivity) else self.diffusivity
        x_dim = self.spatial_dims[0]

        cols = []
        for c in range(n_comp):
            term = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
            if self.time_dim is not None:
                term = term + ad.partial(u, x, dim=self.time_dim, component=c)
            if flux is not None and c < flux.shape[-1]:
                term = term + ad.partial(flux, x, dim=x_dim, component=c)
            if isinstance(diff, Tensor) or diff != 0.0:
                lap = ad.laplacian(u, x, dims=self.spatial_dims, component=c)
                d_c = diff[:, c : c + 1] if isinstance(diff, Tensor) and diff.shape[-1] > 1 else diff
                term = term - d_c * lap
            if self.dispersion != 0.0:
                term = term + self.dispersion * ad.nth_partial(u, x, dim=x_dim, order=3, component=c)
            cols.append(term)

        res = torch.cat(cols, dim=-1)
        if self.reaction_fn is not None:
            res = res - self.reaction_fn(u, x)
        return {"pde": res}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        ref = self.reference(x_bc)
        if ref is not None:
            return torch.mean((model_fn(x_bc) - ref) ** 2)
        return torch.mean(model_fn(x_bc) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        ref = self.reference(x_ic)
        if ref is not None:
            return torch.mean((model_fn(x_ic) - ref) ** 2)
        return torch.mean(model_fn(x_ic) ** 2)
