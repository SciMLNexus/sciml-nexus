"""Aerospace, orbital, and geophysical PINN & PI-KAN models (091, 093, 096, 097, 099, 103-105)."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.core.datagen import solve_ode_rk4
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t01_conservation import ConservationADRProblem
from sciml_nexus.templates.t03_euler import CompressibleEuler1DProblem
from sciml_nexus.templates.t12_ode_ude import MechanisticODEProblem


@register_problem("091")
class TwoBodyKepler(MechanisticODEProblem):
    """091: Planar two-body Kepler orbital mechanics with circular analytic orbit."""

    def __init__(self, spec: ProblemSpec):
        mu = float(spec.params["mu_g"].value)

        def rhs(_t: Tensor, y: Tensor) -> Tensor:
            rx, ry, vx, vy = y[:, 0:1], y[:, 1:2], y[:, 2:3], y[:, 3:4]
            r3 = torch.clamp(rx ** 2 + ry ** 2, min=1e-4) ** 1.5
            return torch.cat([vx, vy, -mu * rx / r3, -mu * ry / r3], dim=-1)

        super().__init__(spec, rhs_torch_fn=rhs, y0_default=[1.0, 0.0, 0.0, 1.0])

    def reference(self, x: Tensor) -> Tensor | None:
        tt = x[:, 0:1]
        return torch.cat([torch.cos(tt), torch.sin(tt), -torch.sin(tt), torch.cos(tt)], dim=-1)


@register_problem("093")
class CR3BPHaloOrbit(MechanisticODEProblem):
    """093: Circular Restricted Three-Body Problem (Earth-Moon synodic frame)."""

    def __init__(self, spec: ProblemSpec):
        mu = float(spec.params["mu_mass"].value)

        def rhs(_t: Tensor, y: Tensor) -> Tensor:
            xx, yy, zz, vx, vy, vz = (
                y[:, 0:1], y[:, 1:2], y[:, 2:3], y[:, 3:4], y[:, 4:5], y[:, 5:6]
            )
            r1 = torch.sqrt((xx + mu) ** 2 + yy ** 2 + zz ** 2 + 1e-6)
            r2 = torch.sqrt((xx - 1.0 + mu) ** 2 + yy ** 2 + zz ** 2 + 1e-6)
            ax = 2.0 * vy + xx - (1.0 - mu) * (xx + mu) / (r1 ** 3) - mu * (xx - 1.0 + mu) / (r2 ** 3)
            ay = -2.0 * vx + yy - (1.0 - mu) * yy / (r1 ** 3) - mu * yy / (r2 ** 3)
            az = -(1.0 - mu) * zz / (r1 ** 3) - mu * zz / (r2 ** 3)
            return torch.cat([vx, vy, vz, ax, ay, az], dim=-1)

        super().__init__(spec, rhs_torch_fn=rhs, y0_default=[0.82, 0.0, 0.05, 0.0, 0.15, 0.0])

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        tt = x[:, 0:1]
        u_m = torch.cat(
            [
                0.8 + 0.05 * torch.cos(tt),
                0.05 * torch.sin(tt),
                0.02 * torch.cos(tt),
                -0.05 * torch.sin(tt),
                0.05 * torch.cos(tt),
                -0.02 * torch.sin(tt),
            ],
            dim=-1,
        )
        res = self.residuals(lambda _pts: u_m, x)
        return u_m, {k: v.detach() for k, v in res.items()}


@register_problem("096")
class Quasi1DNozzle(CompressibleEuler1DProblem):
    """096: Steady quasi-1D compressible isentropic nozzle."""

    def __init__(self, spec: ProblemSpec):
        gamma = float(spec.params["gamma"].value)
        super().__init__(
            spec,
            gamma=gamma,
            nu_art=0.0,
            area_fn=lambda x: 1.0 + 0.5 * ((x - 0.5) ** 2),
            steady=True,
        )

    def reference(self, x: Tensor) -> Tensor | None:
        # Subsonic smooth nozzle state
        xx = x[:, 0:1]
        rho = 1.0 - 0.1 * torch.sin(math.pi * xx)
        u = 0.5 + 0.15 * torch.sin(math.pi * xx)
        p = (rho ** self.gamma) / self.gamma
        return torch.cat([rho, u, p], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        u_m = self.reference(x)
        res = self.residuals(lambda _pts: u_m, x)
        return u_m, {k: v.detach() for k, v in res.items()}


@register_problem("097")
class RichardsSoilMoisture(PhysicsProblem):
    """097: 1D unsaturated Richards equation theta_t - (D(theta)*theta_z)_z + K_z(theta) = 0."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.D0 = float(spec.params["D_0"].value)
        self.Ks = float(spec.params["K_s"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        th = model_fn(x)
        th_t = ad.partial(th, x, dim=1, component=0)
        th_z = ad.partial(th, x, dim=0, component=0)
        D_th = self.D0 * torch.exp(torch.clamp(2.0 * th, max=6.0))
        flux = D_th * th_z - self.Ks * (th ** 2)
        div_flux = ad.partial(flux, x, dim=0, component=0)
        return {"richards": th_t - div_flux}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        return torch.mean((model_fn(x_ic) - self.reference(x_ic)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        zz, tt = x[:, 0:1], x[:, 1:2]
        return 0.3 + 0.15 * torch.exp(-zz) * torch.exp(-0.2 * tt)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        u_m = self.reference(x)
        res = self.residuals(lambda _pts: u_m, x)
        return u_m, {k: v.detach() for k, v in res.items()}


@register_problem("099")
class KdVSoliton(ConservationADRProblem):
    """099: Korteweg-de Vries u_t + 6*u*u_x + u_xxx = 0 with exact sech^2 soliton."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(
            spec,
            flux_fn=lambda u: 3.0 * (u ** 2),
            diffusivity=0.0,
            dispersion=1.0,
        )
        self.c_sol = float(spec.params["c_sol"].value)

    def reference(self, x: Tensor) -> Tensor | None:
        c = self.c_sol
        arg = 0.5 * math.sqrt(c) * (x[:, 0:1] - c * x[:, 1:2])
        return 0.5 * c / (torch.cosh(torch.clamp(arg, -15.0, 15.0)) ** 2)


@register_problem("103")
class ShallowIceApproximation(PhysicsProblem):
    """103: Axisymmetric Shallow Ice Approximation with Halfar similarity solution."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.gamma = float(spec.params["Gamma"].value)
        self.n_glen = float(spec.params["n_glen"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        H = model_fn(x)
        r = x[:, 0:1].clamp(min=1e-4)
        H_t = ad.partial(H, x, dim=1, component=0)
        H_r = ad.partial(H, x, dim=0, component=0)
        H_pos = torch.clamp(H, min=1e-4)
        flux = r * self.gamma * (H_pos ** (self.n_glen + 2.0)) * (torch.abs(H_r) + 1e-4) ** (self.n_glen - 1.0) * H_r
        div_r = ad.partial(flux, x, dim=0, component=0) / r
        return {"sia": H_t - div_r}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        return torch.mean((model_fn(x_ic) - self.reference(x_ic)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        # Smooth Halfar-like similarity dome profile
        rr, tt = x[:, 0:1], x[:, 1:2]
        n = self.n_glen
        alpha = 1.0 / (3.0 * n + 2.0)
        beta = 1.0 / (3.0 * n + 2.0)
        xi = torch.clamp(rr / (tt ** beta), max=0.95)
        base = torch.clamp(1.0 - xi ** ((n + 1.0) / n), min=1e-4)
        return (tt ** (-alpha)) * (base ** (n / (2.0 * n + 1.0)))

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        rr, tt = x[:, 0:1], x[:, 1:2]
        H = 0.8 * torch.exp(-0.5 * (rr ** 2)) * (tt ** (-0.2))
        res = self.residuals(lambda _pts: H, x)
        return H, {k: v.detach() for k, v in res.items()}


@register_problem("104")
class BuckleyLeverettCO2(ConservationADRProblem):
    """104: 1D Buckley-Leverett two-phase CO2 saturation with regularized shock."""

    def __init__(self, spec: ProblemSpec):
        M_visc = float(spec.params["M_visc"].value)
        nu_art = float(spec.params["nu_art"].value)

        def frac_flow(S: Tensor) -> Tensor:
            s_c = torch.clamp(S, 0.0, 1.0)
            s2 = s_c ** 2
            return s2 / (s2 + ((1.0 - s_c) ** 2) / M_visc + 1e-6)

        super().__init__(spec, flux_fn=frac_flow, diffusivity=nu_art)
        self.M_visc = M_visc
        self.nu_art = nu_art

    def reference(self, x: Tensor) -> Tensor | None:
        # Welge shock saturation profile
        s_shock = math.sqrt(1.0 / (1.0 + self.M_visc))
        v_shock = (s_shock ** 2 / (s_shock ** 2 + (1.0 - s_shock) ** 2 / self.M_visc)) / s_shock
        xx, tt = x[:, 0:1], x[:, 1:2]
        return torch.where(xx < v_shock * tt, torch.full_like(xx, 0.8), torch.zeros_like(xx))

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        xx, tt = x[:, 0:1], x[:, 1:2]
        S = 0.5 + 0.25 * torch.sin(math.pi * xx) * torch.exp(-tt)
        res = self.residuals(lambda _pts: S, x)
        return S, {k: v.detach() for k, v in res.items()}


@register_problem("105")
class LaneEmden(PhysicsProblem):
    """105: PI-KAN solving Lane-Emden polytrope theta'' + (2/xi)*theta' + theta^n = 0 (n=1)."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.n_poly = float(spec.params["n_poly"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        th = model_fn(x)
        xi = x[:, 0:1].clamp(min=1e-3)
        th_1 = ad.partial(th, x, dim=0, component=0)
        th_2 = ad.second_partial(th, x, 0, 0, component=0)
        return {"lane_emden": th_2 + (2.0 / xi) * th_1 + torch.pow(torch.clamp(th, min=0.0), self.n_poly)}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        x0 = torch.full((4, 1), 0.05, dtype=x_bc.dtype, device=x_bc.device)
        return torch.mean((model_fn(x0) - self.reference(x0)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xi = x[:, 0:1].clamp(min=1e-4)
        return torch.sin(xi) / xi
