"""Energy, batteries, and grid PINN models (076, 083, 084, 088)."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.core.datagen import solve_heat_1d_fd
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t01_conservation import ConservationADRProblem
from sciml_nexus.templates.t04_heat import HeatDiffusionProblem


@register_problem("076")
class SingleParticleModelDiffusion(HeatDiffusionProblem):
    """076: Spherical Li-ion Single Particle Model c_t = D_s*(c_rr + (2/r)*c_r)."""

    def __init__(self, spec: ProblemSpec):
        d_s = float(spec.params["D_s"].value)
        super().__init__(spec, alpha=d_s, radial_power=2, transient=True)
        self.d_s = d_s

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact radial spherical diffusion eigenmode: sin(pi*r)/r * exp(-D_s * pi^2 * t)
        rr = x[:, 0:1].clamp(min=1e-4)
        tt = x[:, 1:2]
        return (torch.sin(math.pi * rr) / rr) * torch.exp(-self.d_s * (math.pi ** 2) * tt)


@register_problem("083")
class SolarPVDriftDiffusion(PhysicsProblem):
    """083: 1D solar PV pn-junction drift-diffusion (phi, n, p)."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.lam_d = float(spec.params["lambda_D"].value)
        self.n_i = float(spec.params["n_i"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        n, p = out[:, 1:2], out[:, 2:3]
        phi_x = ad.partial(out, x, dim=0, component=0)
        phi_xx = ad.second_partial(out, x, 0, 0, component=0)
        n_x = ad.partial(out, x, dim=0, component=1)
        p_x = ad.partial(out, x, dim=0, component=2)
        doping = torch.tanh(5.0 * x[:, 0:1])
        pois = -(self.lam_d ** 2) * phi_xx - (p - n + doping)
        jn_div = ad.partial(n_x - n * phi_x, x, dim=0, component=0)
        jp_div = ad.partial(-p_x - p * phi_x, x, dim=0, component=0)
        return {"poisson": pois, "electron": jn_div, "hole": jp_div}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx = x[:, 0:1]
        phi = 0.5 * torch.tanh(3.0 * xx)
        n = 0.5 + 0.4 * torch.tanh(3.0 * xx)
        p = 0.5 - 0.4 * torch.tanh(3.0 * xx)
        return torch.cat([phi, n, p], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        u_m = self.reference(x)
        res = self.residuals(lambda _pts: u_m, x)
        return u_m, {k: v.detach() for k, v in res.items()}


@register_problem("084")
class PEMFuelCellMembrane(ConservationADRProblem):
    """084: 1D PEM fuel-cell membrane water transport lambda_t + n_d*lambda_x - D_w*lambda_xx = 0."""

    def __init__(self, spec: ProblemSpec):
        d_w = float(spec.params["D_w"].value)
        n_d = float(spec.params["n_d"].value)
        super().__init__(
            spec,
            flux_fn=lambda lam: n_d * lam,
            diffusivity=d_w,
        )
        self.d_w = d_w
        self.n_d = n_d

    def reference(self, x: Tensor) -> Tensor | None:
        # Offline 1D FD reference for IC lam(x,0) = 5 + 3*sin(pi*x)
        nx = 41
        xs = np.linspace(0.0, 1.0, nx)
        dx = xs[1] - xs[0]
        u0 = 5.0 + 3.0 * np.sin(math.pi * xs)
        u_end = solve_heat_1d_fd(u0, self.d_w, dx, dt=0.05, steps=20, bc_left=5.0, bc_right=5.0)
        x_np = x[:, 0].detach().cpu().numpy()
        t_np = np.clip(x[:, 1].detach().cpu().numpy(), 0.0, 1.0)
        vals = (1.0 - t_np) * np.interp(x_np, xs, u0) + t_np * np.interp(x_np, xs, u_end)
        return torch.tensor(vals, dtype=x.dtype, device=x.device).unsqueeze(-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Exact traveling exponential-decay mode of lam_t + n_d*lam_x - D_w*lam_xx = 0
        xx, tt = x[:, 0:1], x[:, 1:2]
        k = math.pi
        u = torch.exp(-self.d_w * (k ** 2) * tt) * torch.sin(k * (xx - self.n_d * tt))
        return u, {}


@register_problem("088")
class SupercapacitorTransmissionLine(HeatDiffusionProblem):
    """088: 1D RC diffusive supercapacitor transmission line RC*V_t - V_xx = 0."""

    def __init__(self, spec: ProblemSpec):
        rc = float(spec.params["RC"].value)
        super().__init__(spec, alpha=1.0 / rc, transient=True)
        self.rc = rc

    def reference(self, x: Tensor) -> Tensor | None:
        xx, tt = x[:, 0:1], x[:, 1:2]
        k = 0.5 * math.pi
        return torch.sin(k * xx) * torch.exp(-(k ** 2) * tt / self.rc)
