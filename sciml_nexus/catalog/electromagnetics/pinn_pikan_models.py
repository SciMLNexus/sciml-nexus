"""Electromagnetics and photonics PINN & PI-KAN models (046-048, 050-052, 055-059)."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t05_poisson_helmholtz import PoissonHelmholtzProblem
from sciml_nexus.templates.t06_wave_maxwell import WaveTelegraphProblem
from sciml_nexus.templates.t08_schrodinger import SchrodingerProblem


@register_problem("046")
class Electrostatics2DDipole(PoissonHelmholtzProblem):
    """046: 2D electrostatics softened dipole -Lap(phi) = rho_soft(x, y)."""

    def __init__(self, spec: ProblemSpec):
        eps = float(spec.params["eps_soft"].value)
        q = float(spec.params["q"].value)
        self.eps_soft = eps
        self.q = q

        def rhs(_u: Tensor, x: Tensor) -> Tensor:
            xx, yy = x[:, 0:1], x[:, 1:2]
            d_plus = (xx - 0.3) ** 2 + yy ** 2 + eps ** 2
            d_minus = (xx + 0.3) ** 2 + yy ** 2 + eps ** 2
            return (q / math.pi) * (eps ** 2) * (1.0 / (d_plus ** 2) - 1.0 / (d_minus ** 2))

        super().__init__(spec, coeff=1.0, k_squared=0.0, rhs_fn=rhs)

    def reference(self, x: Tensor) -> Tensor | None:
        xx, yy = x[:, 0:1], x[:, 1:2]
        e2 = self.eps_soft ** 2
        d_plus = (xx - 0.3) ** 2 + yy ** 2 + e2
        d_minus = (xx + 0.3) ** 2 + yy ** 2 + e2
        return -(self.q / (4.0 * math.pi)) * (torch.log(d_plus) - torch.log(d_minus))


@register_problem("047")
class Maxwell1DTEM(PhysicsProblem):
    """047: 1D transverse electromagnetic (E_y, H_z) curl system."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.eps = float(spec.params["eps"].value)
        self.mu = float(spec.params["mu"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        eh = model_fn(x)
        ey_t = ad.partial(eh, x, dim=1, component=0)
        ey_x = ad.partial(eh, x, dim=0, component=0)
        hz_t = ad.partial(eh, x, dim=1, component=1)
        hz_x = ad.partial(eh, x, dim=0, component=1)
        return {
            "ampere": self.eps * ey_t + hz_x,
            "faraday": self.mu * hz_t + ey_x,
        }

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        return torch.mean((model_fn(x_ic) - self.reference(x_ic)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx, tt = x[:, 0:1], x[:, 1:2]
        c = 1.0 / math.sqrt(self.eps * self.mu)
        z_imp = math.sqrt(self.eps / self.mu)
        ey = torch.sin(math.pi * xx) * torch.cos(math.pi * c * tt)
        hz = -z_imp * torch.cos(math.pi * xx) * torch.sin(math.pi * c * tt)
        return torch.cat([ey, hz], dim=-1)


@register_problem("048")
class TMzDielectricWaveguide(WaveTelegraphProblem):
    """048: 2D TMz dielectric waveguide Helmholtz eigenvalue -Lap(E_z) - k0^2*n^2*E_z = 0."""

    def __init__(self, spec: ProblemSpec):
        k0 = float(spec.params["k_0"].value)
        n_core = float(spec.params["n_core"].value)
        super().__init__(
            spec,
            c_speed=1.0,
            tau=0.0,
            damp=0.0,
            nonlinear_fn=lambda ez, _x: -((k0 * n_core) ** 2) * ez,
        )

    def reference(self, x: Tensor) -> Tensor | None:
        return torch.sin(math.pi * x[:, 0:1]) * torch.sin(math.pi * x[:, 1:2])


@register_problem("050")
class SchrodingerHarmonicOscillator(SchrodingerProblem):
    """050: PI-KAN solving 1D quantum harmonic oscillator ground state."""

    def __init__(self, spec: ProblemSpec):
        self.omega = float(spec.params["omega"].value)
        energy = float(spec.params["E_n"].value)
        super().__init__(
            spec,
            potential_fn=lambda x: 0.5 * (self.omega ** 2) * (x[:, 0:1] ** 2),
            energy=energy,
            steady=True,
        )

    def reference(self, x: Tensor) -> Tensor | None:
        return torch.exp(-0.5 * self.omega * (x[:, 0:1] ** 2))

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        x_zero = torch.zeros((4, 1), dtype=x_bc.dtype, device=x_bc.device)
        return super().bc_loss(model_fn, x_bc) + torch.mean((model_fn(x_zero) - 1.0) ** 2)


@register_problem("051")
class NLSSoliton(SchrodingerProblem):
    """051: 1D focusing Nonlinear Schrodinger equation with sech bright soliton."""

    def __init__(self, spec: ProblemSpec):
        beta = float(spec.params["beta"].value)
        super().__init__(spec, potential_fn=None, beta=beta, steady=False)
        self.beta_val = beta

    def reference(self, x: Tensor) -> Tensor | None:
        xx, tt = x[:, 0:1], x[:, 1:2]
        amp = (1.0 / math.sqrt(self.beta_val)) / torch.cosh(xx)
        phase = 0.5 * tt
        return torch.cat([amp * torch.cos(phase), amp * torch.sin(phase)], dim=-1)


@register_problem("052")
class MagnetostaticsVectorPotential(PoissonHelmholtzProblem):
    """052: 2D magnetostatics vector potential -Lap(A_z) = mu_0 * J_z(x, y)."""

    def __init__(self, spec: ProblemSpec):
        mu0 = float(spec.params["mu_0"].value)
        r_w = float(spec.params["r_wire"].value)
        j0 = float(spec.params["J_0"].value)
        self.mu0, self.r_w, self.j0 = mu0, r_w, j0

        def rhs(_u: Tensor, x: Tensor) -> Tensor:
            r2 = x[:, 0:1] ** 2 + x[:, 1:2] ** 2
            return (mu0 * j0 / math.pi) * (r_w ** 2) / ((r2 + r_w ** 2) ** 2)

        super().__init__(spec, coeff=1.0, k_squared=0.0, rhs_fn=rhs)

    def reference(self, x: Tensor) -> Tensor | None:
        r2 = x[:, 0:1] ** 2 + x[:, 1:2] ** 2
        return -(self.mu0 * self.j0 / (4.0 * math.pi)) * torch.log(r2 + self.r_w ** 2)


@register_problem("055")
class PlasmaDriftDiffusionSheath(PhysicsProblem):
    """055: 1D plasma drift-diffusion sheath (n_e, n_i, phi) + Poisson."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.lam_d = float(spec.params["lambda_D"].value)
        self.mu_e = float(spec.params["mu_e"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        ne, ni, _phi = out[:, 0:1], out[:, 1:2], out[:, 2:3]
        ne_x = ad.partial(out, x, dim=0, component=0)
        ne_xx = ad.second_partial(out, x, 0, 0, component=0)
        ni_x = ad.partial(out, x, dim=0, component=1)
        phi_x = ad.partial(out, x, dim=0, component=2)
        phi_xx = ad.second_partial(out, x, 0, 0, component=2)
        pois = -(self.lam_d ** 2) * phi_xx - (ni - ne)
        e_flux_div = ad.partial(-self.mu_e * ne * phi_x - ne_x, x, dim=0, component=0)
        i_flux_div = ni_x
        return {"poisson": pois, "electron": e_flux_div, "ion": i_flux_div}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx = x[:, 0:1]
        ne = 1.0 - 0.5 * torch.exp(-xx / self.lam_d)
        ni = torch.ones_like(xx)
        phi = -0.3 * torch.exp(-xx / self.lam_d)
        return torch.cat([ne, ni, phi], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        u_m = self.reference(x)
        res = self.residuals(lambda _pts: u_m, x)
        return u_m, {k: v.detach() for k, v in res.items()}


@register_problem("056")
class EikonalTraveltime(PoissonHelmholtzProblem):
    """056: 2D Eikonal equation |grad(T)|^2 - 1/v0^2 = 0."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec, coeff=1.0, k_squared=0.0)
        self.v0 = float(spec.params["v_0"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        T = model_fn(x)
        g = ad.grad(T, x, component=0)
        return {"eikonal": torch.sum(g ** 2, dim=-1, keepdim=True) - (1.0 / (self.v0 ** 2))}

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact traveltime from source at (-1.5, -1.5) outside [-1, 1]^2
        return torch.sqrt((x[:, 0:1] + 1.5) ** 2 + (x[:, 1:2] + 1.5) ** 2) / self.v0


@register_problem("057")
class InversePermittivityTomography(WaveTelegraphProblem):
    """057: Inverse PINN recovering relative permittivity eps_r from 2D Helmholtz sensors."""

    def __init__(self, spec: ProblemSpec):
        self.k0 = float(spec.params["k_0"].value)
        self.eps_true = float(spec.params["eps_true"].value)
        super().__init__(spec, c_speed=1.0, tau=0.0, damp=0.0)
        self._inv = None

    def bind_inverse_params(self, inv_params) -> None:
        self._inv = inv_params

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        eps_val = self._inv["eps"] if (self._inv is not None and "eps" in self._inv) else self.eps_true
        e_field = model_fn(x)
        lap_re = ad.laplacian(e_field, x, dims=[0, 1], component=0)
        lap_im = ad.laplacian(e_field, x, dims=[0, 1], component=1)
        k2 = (self.k0 ** 2) * eps_val
        return {
            "helmholtz_re": -lap_re - k2 * e_field[:, 0:1],
            "helmholtz_im": -lap_im - k2 * e_field[:, 1:2],
        }

    def reference(self, x: Tensor) -> Tensor | None:
        k_eff = self.k0 * math.sqrt(self.eps_true)
        arg = k_eff * x[:, 0:1]
        return torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)

    def make_batch(self, n_colloc: int = 48, n_bc: int = 16, n_ic: int = 16, seed: int = 42, **kwargs) -> dict[str, Any]:
        batch = super().make_batch(n_colloc=n_colloc, n_bc=n_bc, n_ic=n_ic, seed=seed)
        x_data = self.sample(32, kind="data", seed=seed + 10)
        torch.manual_seed(seed)
        batch["x_data"] = x_data
        batch["y_data"] = self.reference(x_data) + 0.005 * torch.randn_like(x_data)
        return batch


@register_problem("058")
class SineGordonJosephson(WaveTelegraphProblem):
    """058: 1D Sine-Gordon Josephson junction phi_tt - phi_xx + sin(phi) = 0."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(
            spec,
            c_speed=1.0,
            tau=1.0,
            damp=0.0,
            nonlinear_fn=lambda phi, _x: torch.sin(phi),
        )
        self.v = float(spec.params["v"].value)

    def reference(self, x: Tensor) -> Tensor | None:
        gamma = 1.0 / math.sqrt(1.0 - self.v ** 2)
        xi = gamma * (x[:, 0:1] - self.v * x[:, 1:2])
        return 4.0 * torch.atan(torch.exp(xi))


@register_problem("059")
class GradShafranovEquilibrium(PoissonHelmholtzProblem):
    """059 (Tier C reduced): Grad-Shafranov axisymmetric Solov'ev equilibrium."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec, coeff=1.0, k_squared=0.0)
        self.R0 = float(spec.params["R_0"].value)
        self.F0 = float(spec.params["F_0"].value)
        self.p0 = float(spec.params["p_0"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        psi = model_fn(x)
        R = x[:, 0:1].clamp(min=1e-4)
        psi_R = ad.partial(psi, x, dim=0, component=0)
        psi_RR = ad.second_partial(psi, x, 0, 0, component=0)
        psi_ZZ = ad.second_partial(psi, x, 1, 1, component=0)
        delta_star = psi_RR - (1.0 / R) * psi_R + psi_ZZ
        rhs = self.p0 * (R ** 2) + self.F0
        return {"grad_shafranov": delta_star - rhs}

    def reference(self, x: Tensor) -> Tensor | None:
        R, Z = x[:, 0:1], x[:, 1:2]
        return (self.p0 / 8.0) * ((R ** 2 - self.R0 ** 2) ** 2) + 0.5 * self.F0 * (Z ** 2)
