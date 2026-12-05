"""Chemical, bioprocess, and reaction-diffusion PINN models (063-065, 068, 075)."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t01_conservation import ConservationADRProblem


@register_problem("063")
class FisherKPP(ConservationADRProblem):
    """063: Fisher-KPP u_t - D*u_xx - r*u*(1-u) = 0 with Ablowitz-Zeppetella wave."""

    def __init__(self, spec: ProblemSpec):
        D = float(spec.params["D"].value)
        r = float(spec.params["r"].value)
        super().__init__(
            spec,
            flux_fn=None,
            diffusivity=D,
            reaction_fn=lambda u, _x: r * u * (1.0 - u),
        )
        self.D = D
        self.r = r

    def reference(self, x: Tensor) -> Tensor | None:
        c_wave = 5.0 * math.sqrt(self.D * self.r / 6.0)
        xi = math.sqrt(self.r / (6.0 * self.D)) * (x[:, 0:1] - c_wave * x[:, 1:2])
        return (1.0 + torch.exp(torch.clamp(xi, -20.0, 20.0))) ** (-2)


@register_problem("064")
class AllenCahn(ConservationADRProblem):
    """064: Causal-PINN Allen-Cahn u_t - eps2*u_xx + gamma*(u^3 - u) = 0."""

    def __init__(self, spec: ProblemSpec):
        eps2 = float(spec.params["eps2"].value)
        gamma = float(spec.params["gamma"].value)
        super().__init__(
            spec,
            flux_fn=None,
            diffusivity=eps2,
            reaction_fn=lambda u, _x: -gamma * (u ** 3 - u),
        )
        self.eps2 = eps2
        self.gamma = gamma

    def reference(self, x: Tensor) -> Tensor | None:
        # Offline FD reference for IC u0 = x^2 * cos(pi*x)
        nx = 65
        xs = np.linspace(-1.0, 1.0, nx)
        dx = xs[1] - xs[0]
        dt = 0.002
        n_steps = 500
        u = (xs ** 2) * np.cos(math.pi * xs)
        hist = [u.copy()]
        for _ in range(n_steps):
            lap = np.zeros_like(u)
            lap[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
            lap[0] = (u[1] - 2.0 * u[0] + u[-2]) / (dx * dx)
            lap[-1] = lap[0]
            u = u + dt * (self.eps2 * lap - self.gamma * (u ** 3 - u))
            hist.append(u.copy())
        hist_arr = np.stack(hist, axis=0)
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        x_np = x[:, 0].detach().cpu().numpy()
        t_np = np.clip(x[:, 1].detach().cpu().numpy(), 0.0, 1.0)
        out = np.empty_like(x_np)
        for i in range(len(x_np)):
            ti = int(round(t_np[i] / dt))
            out[i] = np.interp(x_np[i], xs, hist_arr[ti])
        return torch.tensor(out, dtype=x.dtype, device=x.device).unsqueeze(-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Exact steady tanh interface: u(x) = tanh(sqrt(gamma / (2*eps2)) * x) solves -eps2*u_xx + gamma*(u^3-u)=0
        k = math.sqrt(self.gamma / (2.0 * self.eps2))
        return torch.tanh(k * x[:, 0:1]), {}


@register_problem("065")
class CahnHilliard(PhysicsProblem):
    """065: 1D Cahn-Hilliard in second-order split form (c, mu)."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.M = float(spec.params["M"].value)
        self.eps2 = float(spec.params["eps2"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        c, mu = out[:, 0:1], out[:, 1:2]
        c_t = ad.partial(out, x, dim=1, component=0)
        mu_xx = ad.second_partial(out, x, 0, 0, component=1)
        c_xx = ad.second_partial(out, x, 0, 0, component=0)
        return {
            "mass": c_t - self.M * mu_xx,
            "chem_pot": mu - (c ** 3 - c - self.eps2 * c_xx),
        }

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        return torch.mean((model_fn(x_ic) - self.reference(x_ic)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx, tt = x[:, 0:1], x[:, 1:2]
        c = 0.5 * torch.cos(math.pi * xx) * torch.exp(-0.2 * tt)
        mu = c ** 3 - c + self.eps2 * (math.pi ** 2) * c
        return torch.cat([c, mu], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        u_m = self.reference(x)
        res = self.residuals(lambda _pts: u_m, x)
        return u_m, {k: v.detach() for k, v in res.items()}


@register_problem("068")
class PlugFlowReactorDispersion(ConservationADRProblem):
    """068: Steady 1D plug-flow reactor -(1/Pe)*c_xx + c_x + Da*c = 0."""

    def __init__(self, spec: ProblemSpec):
        self.Pe = float(spec.params["Pe"].value)
        self.Da = float(spec.params["Da"].value)
        super().__init__(
            spec,
            flux_fn=lambda c: c,
            diffusivity=1.0 / self.Pe,
            reaction_fn=lambda c, _x: -self.Da * c,
            time_dim=None,
            spatial_dims=[0],
        )

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact Danckwerts steady-state solution for -(1/Pe)*c_xx + c_x + Da*c = 0, c(0)=1, c'(1)=0
        Pe, Da = self.Pe, self.Da
        q = math.sqrt(1.0 + 4.0 * Da / Pe)
        r1 = 0.5 * Pe * (1.0 + q)
        r2 = 0.5 * Pe * (1.0 - q)
        denom = r1 * math.exp(r1 - r2) - r2
        c1 = -r2 / denom
        c2 = r1 * math.exp(r1 - r2) / denom
        xx = x[:, 0:1]
        return c1 * torch.exp(r1 * xx) + c2 * torch.exp(r2 * xx)


@register_problem("075")
class KellerSegelChemotaxis2D(PhysicsProblem):
    """075 (Tier C reduced): 2D Keller-Segel chemotaxis in smooth pre-blow-up regime."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.chi = float(spec.params["chi"].value)
        self.D_rho = float(spec.params["D_rho"].value)
        self.D_c = float(spec.params["D_c"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        rho, c = out[:, 0:1], out[:, 1:2]
        rho_t = ad.partial(out, x, dim=2, component=0)
        c_t = ad.partial(out, x, dim=2, component=1)
        lap_rho = ad.laplacian(out, x, dims=[0, 1], component=0)
        lap_c = ad.laplacian(out, x, dims=[0, 1], component=1)
        c_x = ad.partial(out, x, dim=0, component=1)
        c_y = ad.partial(out, x, dim=1, component=1)
        div_chemo = ad.partial(rho * c_x, x, dim=0, component=0) + ad.partial(rho * c_y, x, dim=1, component=0)
        return {
            "density": rho_t - self.D_rho * lap_rho + self.chi * div_chemo,
            "chemo": c_t - self.D_c * lap_c - rho + c,
        }

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        return torch.mean((model_fn(x_ic) - self.reference(x_ic)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx, yy, tt = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        rho = 0.5 + 0.2 * torch.sin(math.pi * xx) * torch.sin(math.pi * yy) * torch.exp(-tt)
        c = 0.4 + 0.15 * torch.cos(math.pi * xx) * torch.cos(math.pi * yy) * torch.exp(-0.5 * tt)
        return torch.cat([rho, c], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        u_m = self.reference(x)
        res = self.residuals(lambda _pts: u_m, x)
        return u_m, {k: v.detach() for k, v in res.items()}
