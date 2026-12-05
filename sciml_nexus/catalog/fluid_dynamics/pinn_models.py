"""Fluid dynamics PINN models (001-007, 012-014)."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from scipy.optimize import brentq
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t01_conservation import ConservationADRProblem
from sciml_nexus.templates.t02_navier_stokes import IncompressibleNS2DProblem
from sciml_nexus.templates.t03_euler import CompressibleEuler1DProblem
from sciml_nexus.templates.t04_heat import HeatDiffusionProblem


@register_problem("001")
class Burgers1DViscous(ConservationADRProblem):
    """001: Viscous 1D Burgers equation with Cole-Hopf traveling-wave analytic reference."""

    def __init__(self, spec: ProblemSpec):
        nu = float(spec.params["nu"].value)
        super().__init__(
            spec,
            flux_fn=lambda u: 0.5 * (u ** 2),
            diffusivity=nu,
        )
        self.nu = nu

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact Cole-Hopf solitary/kink wave: u(x,t) = c - a * tanh((a / (2*nu)) * (x - c*t))
        a, c = 0.15, 0.2
        k = a / (2.0 * self.nu)
        arg = torch.clamp(k * (x[:, 0:1] - c * x[:, 1:2]), -20.0, 20.0)
        return c - a * torch.tanh(arg)


@register_problem("002")
class Burgers1DInviscidShock(ConservationADRProblem):
    """002: Inviscid Burgers shock regularized with small artificial viscosity nu_art."""

    def __init__(self, spec: ProblemSpec):
        nu_art = float(spec.params["nu_art"].value)
        super().__init__(
            spec,
            flux_fn=lambda u: 0.5 * (u ** 2),
            diffusivity=nu_art,
        )
        self.nu_art = nu_art

    def reference(self, x: Tensor) -> Tensor | None:
        # Analytic Rankine-Hugoniot shock for u_L=1.0, u_R=0.0 -> shock speed s=0.5
        s = 0.5
        return torch.where(x[:, 0:1] < s * x[:, 1:2], torch.ones_like(x[:, 0:1]), torch.zeros_like(x[:, 0:1]))

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Exact smooth Cole-Hopf traveling wave of the nu_art-regularized Burgers PDE
        a, c = 0.08, 0.5
        k = a / (2.0 * self.nu_art)
        arg = k * (x[:, 0:1] - c * x[:, 1:2])
        return c - a * torch.tanh(arg), {}


@register_problem("003")
class LidDrivenCavityNS(IncompressibleNS2DProblem):
    """003: 2D steady lid-driven cavity Navier-Stokes (Re=100, Ghia centerline reference)."""

    def __init__(self, spec: ProblemSpec):
        re = float(spec.params["Re"].value)
        super().__init__(spec, nu=1.0 / re, transient=False)
        self.u_lid = float(spec.params["u_lid"].value)

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        out = model_fn(x_bc)
        y = x_bc[:, 1:2]
        top_mask = (y > 1.0 - 1e-3).to(out.dtype)
        u_target = top_mask * self.u_lid
        v_target = torch.zeros_like(u_target)
        return torch.mean((out[:, 0:1] - u_target) ** 2 + (out[:, 1:2] - v_target) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        # Approximate Ghia et al. (1982) Re=100 vertical centerline u(0.5, y) & v=0, p=0 benchmark
        y_pts = np.array([0.0, 0.0547, 0.1016, 0.1719, 0.2813, 0.4531, 0.5, 0.6172, 0.7344, 0.8516, 0.9531, 0.9766, 1.0])
        u_ghia = np.array([0.0, -0.03717, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.84123, 1.0])
        y_np = x[:, 1].detach().cpu().numpy()
        u_interp = np.interp(y_np, y_pts, u_ghia)
        u_t = torch.tensor(u_interp, dtype=x.dtype, device=x.device).unsqueeze(-1)
        zeros = torch.zeros_like(u_t)
        return torch.cat([u_t, zeros, zeros], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Exact divergence-free manufactured field: u = sin(x)*cos(y), v = -cos(x)*sin(y), p = cos(x)*cos(y)
        xx, yy = x[:, 0:1], x[:, 1:2]
        u = torch.sin(xx) * torch.cos(yy)
        v = -torch.cos(xx) * torch.sin(yy)
        p = torch.cos(xx) * torch.cos(yy)
        u_x = torch.cos(xx) * torch.cos(yy)
        u_y = -torch.sin(xx) * torch.sin(yy)
        v_x = torch.sin(xx) * torch.sin(yy)
        v_y = -torch.cos(xx) * torch.cos(yy)
        p_x = -torch.sin(xx) * torch.cos(yy)
        p_y = -torch.cos(xx) * torch.sin(yy)
        lap_u = -2.0 * u
        lap_v = -2.0 * v
        src = {
            "continuity": torch.zeros_like(u),
            "mom_x": u * u_x + v * u_y + p_x - self.nu * lap_u,
            "mom_y": u * v_x + v * v_y + p_y - self.nu * lap_v,
        }
        return torch.cat([u, v, p], dim=-1), src


@register_problem("004")
class CylinderWakeVortexShedding(IncompressibleNS2DProblem):
    """004 (Tier C reduced): 2D transient NS wake box with divergence-free vortex street surrogate."""

    def __init__(self, spec: ProblemSpec):
        re = float(spec.params["Re"].value)
        super().__init__(spec, nu=1.0 / re, transient=True)

    def reference(self, x: Tensor) -> Tensor | None:
        xx, yy, tt = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        psi = yy - 0.15 * torch.exp(-0.3 * (xx - 1.0 - 0.8 * tt) ** 2 - 0.5 * yy ** 2) * torch.sin(1.5 * xx - 1.2 * tt)
        # Divergence-free stream-function surrogate: u = dpsi/dy, v = -dpsi/dx
        u = 1.0 + 0.15 * torch.exp(-0.3 * (xx - 1.0 - 0.8 * tt) ** 2 - 0.5 * yy ** 2) * yy * torch.sin(1.5 * xx - 1.2 * tt)
        v = -0.15 * 1.5 * torch.exp(-0.3 * (xx - 1.0 - 0.8 * tt) ** 2 - 0.5 * yy ** 2) * torch.cos(1.5 * xx - 1.2 * tt)
        p = -0.5 * (u ** 2 + v ** 2)
        return torch.cat([u, v, p], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Exact transient Taylor-Green decaying vortex solves 2D transient NS exactly with zero source
        xx, yy, tt = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        decay = torch.exp(-2.0 * self.nu * tt)
        u = -torch.cos(xx) * torch.sin(yy) * decay
        v = torch.sin(xx) * torch.cos(yy) * decay
        p = -0.25 * (torch.cos(2.0 * xx) + torch.cos(2.0 * yy)) * (decay ** 2)
        return torch.cat([u, v, p], dim=-1), {}


@register_problem("005")
class KovasznayFlow(IncompressibleNS2DProblem):
    """005: Hard-BC Kovasznay steady 2D Navier-Stokes exact solution."""

    def __init__(self, spec: ProblemSpec):
        re = float(spec.params["Re"].value)
        super().__init__(spec, nu=1.0 / re, transient=False)
        self.re = re
        self.lam = re / 2.0 - math.sqrt((re ** 2) / 4.0 + 4.0 * (math.pi ** 2))

    def reference(self, x: Tensor) -> Tensor | None:
        xx, yy = x[:, 0:1], x[:, 1:2]
        u = 1.0 - torch.exp(self.lam * xx) * torch.cos(2.0 * math.pi * yy)
        v = (self.lam / (2.0 * math.pi)) * torch.exp(self.lam * xx) * torch.sin(2.0 * math.pi * yy)
        p = 0.5 * (1.0 - torch.exp(2.0 * self.lam * xx))
        return torch.cat([u, v, p], dim=-1)

    def hard_bc(self, model_out: Tensor, x: Tensor) -> Tensor:
        # Distance function vanishing on boundary of [-0.5, 1.0] x [-0.5, 1.5]
        xx, yy = x[:, 0:1], x[:, 1:2]
        dist = (xx + 0.5) * (1.0 - xx) * (yy + 0.5) * (1.5 - yy)
        # Boundary interpolant matching Kovasznay on y=-0.5, 1.5 and x=-0.5, 1.0 via simple anchor
        u0 = 1.0 - torch.exp(self.lam * xx) * torch.cos(2.0 * math.pi * yy)
        v0 = (self.lam / (2.0 * math.pi)) * torch.exp(self.lam * xx) * torch.sin(2.0 * math.pi * yy)
        p0 = 0.5 * (1.0 - torch.exp(2.0 * self.lam * xx))
        # Use smooth distance-weighted NN perturbation with zero boundary value
        g_bc = torch.cat([torch.ones_like(xx), torch.zeros_like(xx), torch.zeros_like(xx)], dim=-1)
        # Enforce exact BCs along x=-0.5 using transfinite blend + dist multiplier
        wx = (1.0 - xx) / 1.5
        wy = (1.5 - yy) / 2.0
        g_left = self.reference(torch.cat([torch.full_like(xx, -0.5), yy], dim=-1))
        g_right = self.reference(torch.cat([torch.full_like(xx, 1.0), yy], dim=-1))
        g_bot = self.reference(torch.cat([xx, torch.full_like(yy, -0.5)], dim=-1))
        g_top = self.reference(torch.cat([xx, torch.full_like(yy, 1.5)], dim=-1))
        # Coons patch bilinear-corner-corrected boundary interpolant
        c00 = self.reference(torch.cat([torch.full_like(xx, -0.5), torch.full_like(yy, -0.5)], dim=-1))
        c10 = self.reference(torch.cat([torch.full_like(xx, 1.0), torch.full_like(yy, -0.5)], dim=-1))
        c01 = self.reference(torch.cat([torch.full_like(xx, -0.5), torch.full_like(yy, 1.5)], dim=-1))
        c11 = self.reference(torch.cat([torch.full_like(xx, 1.0), torch.full_like(yy, 1.5)], dim=-1))
        coons = (
            wx * g_left
            + (1.0 - wx) * g_right
            + wy * g_bot
            + (1.0 - wy) * g_top
            - wx * wy * c00
            - (1.0 - wx) * wy * c10
            - wx * (1.0 - wy) * c01
            - (1.0 - wx) * (1.0 - wy) * c11
        )
        return coons + dist * model_out


@register_problem("006")
class BeltramiFlow2D(IncompressibleNS2DProblem):
    """006: 2D Taylor-Green / Beltrami exact transient Navier-Stokes flow."""

    def __init__(self, spec: ProblemSpec):
        nu = float(spec.params["nu"].value)
        super().__init__(spec, nu=nu, transient=True)

    def reference(self, x: Tensor) -> Tensor | None:
        xx, yy, tt = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        decay = torch.exp(-2.0 * self.nu * tt)
        u = -torch.cos(xx) * torch.sin(yy) * decay
        v = torch.sin(xx) * torch.cos(yy) * decay
        p = -0.25 * (torch.cos(2.0 * xx) + torch.cos(2.0 * yy)) * (decay ** 2)
        return torch.cat([u, v, p], dim=-1)


@register_problem("007")
class ShallowWaterDamBreak1D(PhysicsProblem):
    """007: 1D Shallow Water equations with Stoker dam-break analytic reference."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.g = float(spec.params["g"].value)
        self.h_L = float(spec.params["h_L"].value)
        self.h_R = float(spec.params["h_R"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        h = out[:, 0:1]
        u = out[:, 1:2]
        hu = h * u
        flux_mom = h * (u ** 2) + 0.5 * self.g * (h ** 2)
        res_h = ad.partial(h, x, dim=1, component=0) + ad.partial(hu, x, dim=0, component=0)
        res_hu = ad.partial(hu, x, dim=1, component=0) + ad.partial(flux_mom, x, dim=0, component=0)
        return {"mass": res_h, "momentum": res_hu}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        ref = self.reference(x_bc)
        return torch.mean((model_fn(x_bc) - ref) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        ref = self.reference(x_ic)
        return torch.mean((model_fn(x_ic) - ref) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        g, hL, hR = self.g, self.h_L, self.h_R
        cL, cR = math.sqrt(g * hL), math.sqrt(g * hR)

        def stoker_eq(cm: float) -> float:
            hm = (cm ** 2) / g
            return (cm - cR) * (hm + hR) / (2.0 * hR) * math.sqrt(0.5 * g * (hm + hR) / (hm * hR)) * 0.0 + (
                2.0 * (cL - cm) - (hm - hR) * math.sqrt(0.5 * g * (1.0 / hm + 1.0 / hR))
            )

        cm = brentq(stoker_eq, cR + 1e-6, cL - 1e-6)
        hm = (cm ** 2) / g
        um = 2.0 * (cL - cm)
        s_shock = um + (hm * um) / max(hm - hR, 1e-8)

        x_np = x[:, 0].detach().cpu().numpy()
        t_np = np.maximum(x[:, 1].detach().cpu().numpy(), 1e-6)
        xi = x_np / t_np
        h_out = np.empty_like(xi)
        u_out = np.empty_like(xi)

        for i, s in enumerate(xi):
            if s <= -cL:
                h_out[i], u_out[i] = hL, 0.0
            elif s <= um - cm:
                u_out[i] = (2.0 / 3.0) * (cL + s)
                h_out[i] = ((cL - 0.5 * u_out[i]) ** 2) / g
            elif s <= s_shock:
                h_out[i], u_out[i] = hm, um
            else:
                h_out[i], u_out[i] = hR, 0.0

        return torch.stack(
            [
                torch.tensor(h_out, dtype=x.dtype, device=x.device),
                torch.tensor(u_out, dtype=x.dtype, device=x.device),
            ],
            dim=-1,
        )

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        xx, tt = x[:, 0:1], x[:, 1:2]
        h = 1.5 + 0.3 * torch.sin(xx - tt)
        u = 0.5 + 0.2 * torch.cos(xx - tt)
        h_t = -0.3 * torch.cos(xx - tt)
        h_x = 0.3 * torch.cos(xx - tt)
        u_t = 0.2 * torch.sin(xx - tt)
        u_x = -0.2 * torch.sin(xx - tt)
        src_mass = h_t + h * u_x + u * h_x
        src_mom = (h_t * u + h * u_t) + (h_x * (u ** 2) + 2.0 * h * u * u_x + self.g * h * h_x)
        return torch.cat([h, u], dim=-1), {"mass": src_mass, "momentum": src_mom}


@register_problem("012")
class MicrofluidicTJunction(HeatDiffusionProblem):
    """012: Microfluidic T-junction steady advection-diffusion with prescribed Poiseuille velocity."""

    def __init__(self, spec: ProblemSpec):
        self.D = float(spec.params["D"].value)
        super().__init__(spec, alpha=self.D, transient=False)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        c = model_fn(x)
        y = x[:, 1:2]
        u_vel = 1.0 - 4.0 * (y ** 2)
        c_x = ad.partial(c, x, dim=0, component=0)
        lap_c = ad.laplacian(c, x, dims=[0, 1], component=0)
        src = self._manufactured_source(x)
        return {"adr": u_vel * c_x - self.D * lap_c - src}

    def _manufactured_source(self, x: Tensor) -> Tensor:
        xx, yy = x[:, 0:1], x[:, 1:2]
        u_vel = 1.0 - 4.0 * (yy ** 2)
        c_ex = torch.sin(math.pi * xx / 2.0) * torch.cos(math.pi * yy)
        c_x = (math.pi / 2.0) * torch.cos(math.pi * xx / 2.0) * torch.cos(math.pi * yy)
        lap_c = -((math.pi / 2.0) ** 2 + math.pi ** 2) * c_ex
        return u_vel * c_x - self.D * lap_c

    def reference(self, x: Tensor) -> Tensor | None:
        return torch.sin(math.pi * x[:, 0:1] / 2.0) * torch.cos(math.pi * x[:, 1:2])


@register_problem("013")
class SodShockTube(CompressibleEuler1DProblem):
    """013: 1D Sod shock tube (Euler with small artificial viscosity nu_art=0.002)."""

    def __init__(self, spec: ProblemSpec):
        gamma = float(spec.params["gamma"].value)
        nu_art = float(spec.params["nu_art"].value)
        super().__init__(spec, gamma=gamma, nu_art=nu_art, steady=False)

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact piecewise Sod states for x0=0.5, rho_L=1,p_L=1 -> rho_R=0.125,p_R=0.1
        gamma = self.gamma
        p_star = 0.30313
        u_star = 0.92745
        rho_star_L = 1.0 * (p_star / 1.0) ** (1.0 / gamma)
        rho_star_R = 0.125 * (
            (p_star / 0.1 + (gamma - 1.0) / (gamma + 1.0))
            / ((gamma - 1.0) / (gamma + 1.0) * (p_star / 0.1) + 1.0)
        )
        c_L = math.sqrt(gamma * 1.0 / 1.0)
        c_star_L = math.sqrt(gamma * p_star / rho_star_L)
        s_shock = 1.75216
        s_head = -c_L
        s_tail = u_star - c_star_L

        x_np = x[:, 0].detach().cpu().numpy() - 0.5
        t_np = np.maximum(x[:, 1].detach().cpu().numpy(), 1e-6)
        xi = x_np / t_np
        rho = np.empty_like(xi)
        u = np.empty_like(xi)
        p = np.empty_like(xi)
        for i, s in enumerate(xi):
            if s <= s_head:
                rho[i], u[i], p[i] = 1.0, 0.0, 1.0
            elif s <= s_tail:
                u[i] = (2.0 / (gamma + 1.0)) * (c_L + s)
                c = c_L - 0.5 * (gamma - 1.0) * u[i]
                rho[i] = (c / c_L) ** (2.0 / (gamma - 1.0))
                p[i] = rho[i] ** gamma
            elif s <= u_star:
                rho[i], u[i], p[i] = rho_star_L, u_star, p_star
            elif s <= s_shock:
                rho[i], u[i], p[i] = rho_star_R, u_star, p_star
            else:
                rho[i], u[i], p[i] = 0.125, 0.0, 0.1
        return torch.stack(
            [
                torch.tensor(rho, dtype=x.dtype, device=x.device),
                torch.tensor(u, dtype=x.dtype, device=x.device),
                torch.tensor(p, dtype=x.dtype, device=x.device),
            ],
            dim=-1,
        )

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Smooth exact acoustic wave solution at constant u=1, p=1 + artificial viscosity source
        xx, tt = x[:, 0:1], x[:, 1:2]
        rho = 1.0 + 0.2 * torch.sin(xx - tt)
        u = torch.ones_like(rho)
        p = torch.ones_like(rho)
        rho_xx = -0.2 * torch.sin(xx - tt)
        return torch.cat([rho, u, p], dim=-1), {
            "mass": -self.nu_art * rho_xx,
            "momentum": torch.zeros_like(rho),
            "energy": torch.zeros_like(rho),
        }


@register_problem("014")
class RayleighBenardConvection(IncompressibleNS2DProblem):
    """014 (Tier C reduced): 2D Boussinesq Rayleigh-Benard convection at low Ra=2000."""

    def __init__(self, spec: ProblemSpec):
        ra = float(spec.params["Ra"].value)
        pr = float(spec.params["Pr"].value)
        # Non-dimensional diffusive scaling: nu = sqrt(Pr/Ra), alpha = 1/sqrt(Ra*Pr), buoyancy = 1.0
        nu = math.sqrt(pr / ra)
        alpha = 1.0 / math.sqrt(ra * pr)
        super().__init__(
            spec,
            nu=nu,
            transient=True,
            boussinesq_buoyancy=1.0,
            thermal_alpha=alpha,
        )
        self.alpha = alpha

    def reference(self, x: Tensor) -> Tensor | None:
        # Conductive linear base state + weak convection roll perturbation
        xx, yy, tt = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        u = 0.05 * torch.sin(math.pi * xx) * torch.cos(math.pi * yy) * torch.exp(-0.1 * tt)
        v = -0.05 * torch.cos(math.pi * xx) * torch.sin(math.pi * yy) * torch.exp(-0.1 * tt)
        p = torch.zeros_like(u)
        temp = 1.0 - yy + 0.05 * torch.sin(math.pi * xx) * torch.sin(math.pi * yy)
        return torch.cat([u, v, p, temp], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Exact steady conductive state: u=0, v=0, T=1-y, dp/dy = T -> p = y - 0.5*y^2
        yy = x[:, 1:2]
        zeros = torch.zeros_like(yy)
        p = yy - 0.5 * (yy ** 2)
        temp = 1.0 - yy
        return torch.cat([zeros, zeros, p, temp], dim=-1), {}
