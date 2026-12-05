"""Solid mechanics and acoustics PINN & PI-KAN models (031-037, 041-045)."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
from scipy.special import hankel1, jv
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.core.datagen import solve_ode_rk4
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t05_poisson_helmholtz import PoissonHelmholtzProblem
from sciml_nexus.templates.t06_wave_maxwell import WaveTelegraphProblem
from sciml_nexus.templates.t07_elasticity_beams import ElasticityBeamProblem
from sciml_nexus.templates.t12_ode_ude import MechanisticODEProblem


@register_problem("031")
class CantileverEulerBernoulli(ElasticityBeamProblem):
    """031: Hard-BC cantilever Euler-Bernoulli beam EI * w_xxxx = q_0."""

    def __init__(self, spec: ProblemSpec):
        ei = float(spec.params["EI"].value)
        self.q_0 = float(spec.params["q_0"].value)
        super().__init__(
            spec,
            mode="euler_bernoulli",
            stiffness=ei,
            load_fn=lambda x: torch.full((x.shape[0], 1), self.q_0, dtype=x.dtype, device=x.device),
        )
        self.ei = ei
        self.apply_soft_bc = True

    def hard_bc(self, model_out: Tensor, x: Tensor) -> Tensor:
        # Enforces w(0) = 0 and w'(0) = 0 identically
        return (x[:, 0:1] ** 2) * model_out

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        x1 = torch.ones((4, 1), dtype=x_bc.dtype, device=x_bc.device, requires_grad=True)
        w1 = model_fn(x1)
        m1 = ad.second_partial(w1, x1, 0, 0, component=0)
        v1 = ad.nth_partial(w1, x1, dim=0, order=3, component=0)
        return torch.mean(m1 ** 2) + torch.mean(v1 ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx = x[:, 0:1]
        return (self.q_0 / (24.0 * self.ei)) * (xx ** 4 - 4.0 * xx ** 3 + 6.0 * xx ** 2)


@register_problem("032")
class TimoshenkoBeam(PhysicsProblem):
    """032: Timoshenko beam coupled (w, phi) system."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.ei = float(spec.params["EI"].value)
        self.kga = float(spec.params["kGA"].value)
        self.q_0 = float(spec.params["q_0"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        w_x = ad.partial(out, x, dim=0, component=0)
        w_xx = ad.second_partial(out, x, 0, 0, component=0)
        phi = out[:, 1:2]
        phi_x = ad.partial(out, x, dim=0, component=1)
        phi_xx = ad.second_partial(out, x, 0, 0, component=1)
        shear = self.kga * (w_xx - phi_x) + self.q_0
        moment = self.ei * phi_xx + self.kga * (w_x - phi)
        return {"shear": shear, "moment": moment}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        x0 = torch.zeros((4, 1), dtype=x_bc.dtype, device=x_bc.device)
        x1 = torch.ones((4, 1), dtype=x_bc.dtype, device=x_bc.device)
        return torch.mean(model_fn(x0) ** 2) + torch.mean((model_fn(x1) - self.reference(x1)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx = x[:, 0:1]
        phi = (self.q_0 / (6.0 * self.ei)) * (xx ** 3 - 3.0 * xx ** 2 + 3.0 * xx)
        w = (self.q_0 / (24.0 * self.ei)) * (xx ** 4 - 4.0 * xx ** 3 + 6.0 * xx ** 2) - (
            self.q_0 / (2.0 * self.kga)
        ) * (xx ** 2 - 2.0 * xx)
        return torch.cat([w, phi], dim=-1)


@register_problem("033")
class KirchhoffLovePlate(ElasticityBeamProblem):
    """033: Simply supported Kirchhoff-Love plate D * biharmonic(w) = q(x,y)."""

    def __init__(self, spec: ProblemSpec):
        d_flex = float(spec.params["D_flex"].value)
        q_0 = float(spec.params["q_0"].value)
        super().__init__(
            spec,
            mode="kirchhoff_plate",
            stiffness=d_flex,
            load_fn=lambda x: (4.0 * (math.pi ** 4) * d_flex * q_0) * torch.sin(math.pi * x[:, 0:1]) * torch.sin(math.pi * x[:, 1:2]),
        )
        self.q_0 = q_0

    def reference(self, x: Tensor) -> Tensor | None:
        return self.q_0 * torch.sin(math.pi * x[:, 0:1]) * torch.sin(math.pi * x[:, 1:2])


@register_problem("034")
class KirschPlateHole(ElasticityBeamProblem):
    """034: 2D Kirsch plate with circular hole plane-stress elasticity."""

    def __init__(self, spec: ProblemSpec):
        e_mod = float(spec.params["E"].value)
        nu = float(spec.params["nu"].value)
        self.a = float(spec.params["a"].value)
        self.sigma_inf = float(spec.params["sigma_inf"].value)
        super().__init__(spec, mode="plane_stress", stiffness=e_mod, nu=nu)
        self.e_mod = e_mod
        self.nu_val = nu

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact Timoshenko-Goodier plane-stress Kirsch solution around hole of radius a
        xx, yy = x[:, 0:1], x[:, 1:2]
        r2 = xx ** 2 + yy ** 2
        r = torch.sqrt(r2)
        theta = torch.atan2(yy, xx)
        a = self.a
        nu = self.nu_val
        pref = self.sigma_inf / (2.0 * self.e_mod)
        a2_r = (a ** 2) / r
        a4_r3 = (a ** 4) / (r ** 3)
        u_r = pref * (
            r * (1.0 - nu)
            + a2_r * (1.0 + nu)
            + (r * (1.0 + nu) + 4.0 * a2_r - a4_r3 * (1.0 + nu)) * torch.cos(2.0 * theta)
        )
        u_t = pref * (
            -(1.0 + nu) * r - 2.0 * (1.0 - nu) * a2_r - (1.0 + nu) * a4_r3
        ) * torch.sin(2.0 * theta)
        ux = u_r * torch.cos(theta) - u_t * torch.sin(theta)
        uy = u_r * torch.sin(theta) + u_t * torch.cos(theta)
        return torch.cat([ux, uy], dim=-1)


@register_problem("035")
class NeoHookeanMembrane(PhysicsProblem):
    """035 (Tier C reduced): 2D finite-strain Neo-Hookean hyperelastic membrane equilibrium."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.mu = float(spec.params["mu"].value)
        self.lam = float(spec.params["lam"].value)

    def _first_piola(self, u: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u_x = ad.partial(u, x, 0, 0)
        u_y = ad.partial(u, x, 1, 0)
        v_x = ad.partial(u, x, 0, 1)
        v_y = ad.partial(u, x, 1, 1)
        f11, f12 = 1.0 + u_x, u_y
        f21, f22 = v_x, 1.0 + v_y
        j = (f11 * f22 - f12 * f21).clamp(min=0.1)
        # F^{-T} = (1/J) * [[f22, -f21], [-f12, f11]]
        coeff = self.lam * torch.log(j) - self.mu
        p11 = self.mu * f11 + coeff * (f22 / j)
        p12 = self.mu * f12 + coeff * (-f21 / j)
        p21 = self.mu * f21 + coeff * (-f12 / j)
        p22 = self.mu * f22 + coeff * (f11 / j)
        return p11, p12, p21, p22

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        u = model_fn(x)
        p11, p12, p21, p22 = self._first_piola(u, x)
        div1 = ad.partial(p11, x, 0, 0) + ad.partial(p12, x, 1, 0)
        div2 = ad.partial(p21, x, 0, 0) + ad.partial(p22, x, 1, 0)
        return {"eq_x": div1, "eq_y": div2}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx, yy = x[:, 0:1], x[:, 1:2]
        ux = 0.08 * torch.sin(math.pi * xx) * torch.sin(math.pi * yy)
        uy = 0.06 * torch.sin(math.pi * xx) * torch.cos(0.5 * math.pi * yy)
        return torch.cat([ux, uy], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        u_m = self.reference(x)
        res = self.residuals(lambda _pts: u_m, x)
        return u_m, {"eq_x": res["eq_x"].detach(), "eq_y": res["eq_y"].detach()}


@register_problem("036")
class VibratingString(WaveTelegraphProblem):
    """036: 1D vibrating string wave equation u_tt - c^2 * u_xx = 0."""

    def __init__(self, spec: ProblemSpec):
        c = float(spec.params["c"].value)
        super().__init__(spec, c_speed=c, tau=1.0, damp=0.0)
        self.c_val = c

    def reference(self, x: Tensor) -> Tensor | None:
        return torch.sin(math.pi * x[:, 0:1]) * torch.cos(math.pi * self.c_val * x[:, 1:2])


@register_problem("037")
class AcousticHelmholtzScattering(PoissonHelmholtzProblem):
    """037: 2D acoustic Helmholtz scattering around rigid cylinder (p_re, p_im)."""

    def __init__(self, spec: ProblemSpec):
        k_wave = float(spec.params["k_wave"].value)
        self.r_cyl = float(spec.params["r_cyl"].value)
        super().__init__(spec, coeff=1.0, k_squared=k_wave ** 2)
        self.k_wave = k_wave

    def reference(self, x: Tensor) -> Tensor | None:
        x_np = x[:, 0].detach().cpu().numpy()
        y_np = x[:, 1].detach().cpu().numpy()
        r = np.maximum(np.sqrt(x_np ** 2 + y_np ** 2), self.r_cyl)
        theta = np.arctan2(y_np, x_np)
        ka = self.k_wave * self.r_cyl
        p_tot = np.exp(1j * self.k_wave * x_np)
        for n in range(-4, 5):
            jn_p = 0.5 * (jv(n - 1, ka) - jv(n + 1, ka))
            hn_p = 0.5 * (hankel1(n - 1, ka) - hankel1(n + 1, ka))
            coeff = -(1j ** n) * (jn_p / hn_p)
            p_tot = p_tot + coeff * hankel1(n, self.k_wave * r) * np.exp(1j * n * theta)
        return torch.stack(
            [
                torch.tensor(p_tot.real, dtype=x.dtype, device=x.device),
                torch.tensor(p_tot.imag, dtype=x.dtype, device=x.device),
            ],
            dim=-1,
        )

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Exact incident Helmholtz plane wave exp(i*k*x) = (cos(kx), sin(kx))
        kx = self.k_wave * x[:, 0:1]
        return torch.cat([torch.cos(kx), torch.sin(kx)], dim=-1), {}


@register_problem("041")
class ElastoPlasticBar(PhysicsProblem):
    """041: 1D elasto-plastic bar with isotropic hardening return-mapping reference."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.E = float(spec.params["E"].value)
        self.H = float(spec.params["H_iso"].value)
        self.sigma_y = float(spec.params["sigma_y"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        u_x = ad.partial(out, x, dim=0, component=0)
        eps_p = out[:, 1:2]
        sigma = self.E * (u_x - eps_p)
        eq = ad.partial(sigma, x, dim=0, component=0)
        # Hardening consistency residual: |sigma| - (sigma_y + H * |eps_p|) clamped on plastic flow
        yield_gap = torch.relu(torch.abs(sigma) - (self.sigma_y + self.H * torch.abs(eps_p)))
        return {"equilibrium": eq, "yield": yield_gap}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        # 1D bar under linear ramp strain eps(x, t) = 0.25 * t
        xx, tt = x[:, 0:1], x[:, 1:2]
        eps = 0.25 * tt
        sig_trial = self.E * eps
        excess = torch.relu(torch.abs(sig_trial) - self.sigma_y)
        eps_p = excess / (self.E + self.H)
        u = eps * xx
        return torch.cat([u, eps_p], dim=-1)


@register_problem("042")
class InverseYoungsModulus(ElasticityBeamProblem):
    """042: Inverse PINN recovering Young's modulus E from synthetic 2D displacements."""

    def __init__(self, spec: ProblemSpec):
        self.E_true = float(spec.params["E_true"].value)
        self.nu_val = float(spec.params["nu"].value)
        super().__init__(spec, mode="plane_stress", stiffness=self.E_true, nu=self.nu_val)
        self._inv = None

    def bind_inverse_params(self, inv_params) -> None:
        self._inv = inv_params

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        e_val = self._inv["E"] if (self._inv is not None and "E" in self._inv) else self.E_true
        self.stiffness = e_val
        u = model_fn(x)
        # Zero body force equilibrium for linear-quadratic Airy-derived displacement
        return super().residuals(lambda _pts: u, x)

    def reference(self, x: Tensor) -> Tensor | None:
        # Pure shear + uniaxial linear displacement: zero divergence of stress for any E
        xx, yy = x[:, 0:1], x[:, 1:2]
        return torch.cat([0.1 * xx - 0.03 * yy, -0.03 * xx - self.nu_val * 0.1 * yy], dim=-1)

    def make_batch(self, n_colloc: int = 48, n_bc: int = 16, n_ic: int = 16, seed: int = 42, **kwargs) -> dict[str, Any]:
        batch = super().make_batch(n_colloc=n_colloc, n_bc=n_bc, n_ic=n_ic, seed=seed)
        x_data = self.sample(32, kind="data", seed=seed + 10)
        torch.manual_seed(seed)
        batch["x_data"] = x_data
        batch["y_data"] = self.reference(x_data) + 0.002 * torch.randn_like(x_data)
        return batch


@register_problem("043")
class PhaseFieldBrittleFracture(PhysicsProblem):
    """043 (Tier C reduced): 1D AT2 phase-field brittle fracture bar (u, d)."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.l_c = float(spec.params["l_c"].value)
        self.G_c = float(spec.params["G_c"].value)
        self.E = float(spec.params["E"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        u_x = ad.partial(out, x, dim=0, component=0)
        d = out[:, 1:2]
        d_xx = ad.second_partial(out, x, 0, 0, component=1)
        deg = (1.0 - d) ** 2 + 1e-3
        stress = deg * self.E * u_x
        eq_u = ad.partial(stress, x, dim=0, component=0)
        eq_d = (self.G_c / self.l_c) * (d - (self.l_c ** 2) * d_xx) - (1.0 - d) * self.E * (u_x ** 2)
        return {"mech": eq_u, "damage": eq_d}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        xx = x[:, 0:1]
        d = torch.exp(-torch.abs(xx) / self.l_c)
        u = 0.05 * xx
        return torch.cat([u, d], dim=-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        xx = x[:, 0:1]
        u = 0.05 * xx
        d = 0.2 * torch.exp(-(xx ** 2))
        u_x = 0.05 * torch.ones_like(xx)
        d_x = -2.0 * xx * d
        d_xx = (-2.0 + 4.0 * (xx ** 2)) * d
        eq_u = -2.0 * (1.0 - d) * d_x * self.E * u_x
        eq_d = (self.G_c / self.l_c) * (d - (self.l_c ** 2) * d_xx) - (1.0 - d) * self.E * (u_x ** 2)
        return torch.cat([u, d], dim=-1), {"mech": eq_u, "damage": eq_d}


@register_problem("044")
class DrumheadEigenvalue(PoissonHelmholtzProblem):
    """044: Circular drumhead Helmholtz eigenvalue -Lap(u) - k_eig^2*u = 0."""

    def __init__(self, spec: ProblemSpec):
        k_eig = float(spec.params["k_eig"].value)
        super().__init__(spec, coeff=1.0, k_squared=k_eig ** 2)
        self.k_eig = k_eig

    def reference(self, x: Tensor) -> Tensor | None:
        r = torch.sqrt(x[:, 0:1] ** 2 + x[:, 1:2] ** 2).detach().cpu().numpy()
        u_np = jv(0, self.k_eig * r)
        return torch.tensor(u_np, dtype=x.dtype, device=x.device)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        return torch.cos(self.k_eig * x[:, 0:1]), {}


@register_problem("045")
class DuffingOscillator(MechanisticODEProblem):
    """045: PI-KAN solving Duffing nonlinear oscillator x' = v, v' = -delta*v - alpha*x - beta*x^3."""

    def __init__(self, spec: ProblemSpec):
        alpha = float(spec.params["alpha"].value)
        beta = float(spec.params["beta"].value)
        delta = float(spec.params["delta"].value)

        def rhs(_t: Tensor, y: Tensor) -> Tensor:
            x_pos, vel = y[:, 0:1], y[:, 1:2]
            dv = -delta * vel - alpha * x_pos - beta * (x_pos ** 3)
            return torch.cat([vel, dv], dim=-1)

        super().__init__(spec, rhs_torch_fn=rhs, y0_default=[1.0, 0.0])

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        tt = x[:, 0:1]
        x_pos = torch.cos(tt)
        vel = -torch.sin(tt)
        dx_dt = -torch.sin(tt)
        dv_dt = -torch.cos(tt)
        rhs = self.rhs_torch_fn(tt, torch.cat([x_pos, vel], dim=-1))
        src = torch.cat([dx_dt, dv_dt], dim=-1) - rhs
        return torch.cat([x_pos, vel], dim=-1), {"ode": src}
