"""Heat transfer and thermodynamics PINN models (016, 017, 019-021, 025, 027-030)."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
from scipy.integrate import solve_bvp
from scipy.special import kn as bessel_k0
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t04_heat import HeatDiffusionProblem
from sciml_nexus.templates.t05_poisson_helmholtz import PoissonHelmholtzProblem
from sciml_nexus.templates.t06_wave_maxwell import WaveTelegraphProblem


@register_problem("016")
class TransientHeatRod1D(HeatDiffusionProblem):
    """016: 1D transient heat conduction with hard Dirichlet BCs T(0,t)=T(1,t)=0."""

    def __init__(self, spec: ProblemSpec):
        alpha = float(spec.params["alpha"].value)
        super().__init__(spec, alpha=alpha, transient=True)
        self.alpha_val = alpha

    def hard_bc(self, model_out: Tensor, x: Tensor) -> Tensor:
        xx = x[:, 0:1]
        return xx * (1.0 - xx) * model_out

    def reference(self, x: Tensor) -> Tensor | None:
        xx, tt = x[:, 0:1], x[:, 1:2]
        return torch.sin(math.pi * xx) * torch.exp(-self.alpha_val * (math.pi ** 2) * tt)


@register_problem("017")
class SteadyPlateDirichletNeumann(PoissonHelmholtzProblem):
    """017: 2D steady Laplace equation with Dirichlet/Neumann boundary conditions."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec, coeff=1.0, k_squared=0.0)

    def reference(self, x: Tensor) -> Tensor | None:
        xx, yy = x[:, 0:1], x[:, 1:2]
        return torch.sin(math.pi * xx) * torch.sinh(math.pi * yy) / math.sinh(math.pi)

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        ref = self.reference(x_bc)
        return torch.mean((model_fn(x_bc) - ref) ** 2)


@register_problem("019")
class StefanMeltingFront(HeatDiffusionProblem):
    """019: 1D Stefan melting problem with Neumann similarity analytic solution."""

    def __init__(self, spec: ProblemSpec):
        alpha = float(spec.params["alpha"].value)
        super().__init__(spec, alpha=alpha, transient=True)
        self.alpha_val = alpha
        self.lam = 0.62006  # Similarity root for Ste=0.5: sqrt(pi)*lam*exp(lam^2)*erf(lam) = Ste

    def reference(self, x: Tensor) -> Tensor | None:
        xx = x[:, 0:1]
        tt = x[:, 1:2].clamp(min=1e-4)
        eta = xx / torch.sqrt(4.0 * self.alpha_val * tt)
        return 1.0 - torch.erf(eta) / math.erf(self.lam)


@register_problem("020")
class RadiativeConductiveFin(HeatDiffusionProblem):
    """020: 1D steady radiative-conductive fin -T_xx + N_rad*(T^4 - T_inf^4) = 0."""

    def __init__(self, spec: ProblemSpec):
        self.n_rad = float(spec.params["N_rad"].value)
        self.T_b = float(spec.params["T_b"].value)
        self.T_inf = float(spec.params["T_inf"].value)
        super().__init__(
            spec,
            alpha=1.0,
            source_fn=lambda T, _x: -self.n_rad * (T ** 4 - self.T_inf ** 4),
            transient=False,
        )

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        x0 = torch.zeros((4, 1), dtype=x_bc.dtype, device=x_bc.device)
        x1 = torch.ones((4, 1), dtype=x_bc.dtype, device=x_bc.device, requires_grad=True)
        t0 = model_fn(x0) - self.T_b
        t1_x = ad.partial(model_fn(x1), x1, dim=0, component=0)
        return torch.mean(t0 ** 2) + torch.mean(t1_x ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        def ode(xs, y):
            return np.vstack([y[1], self.n_rad * (y[0] ** 4 - self.T_inf ** 4)])

        def bc(ya, yb):
            return np.array([ya[0] - self.T_b, yb[1]])

        xs = np.linspace(0.0, 1.0, 41)
        y_init = np.vstack([np.linspace(self.T_b, self.T_inf + 0.1, xs.size), np.zeros_like(xs)])
        sol = solve_bvp(ode, bc, xs, y_init)
        x_np = x[:, 0].detach().cpu().numpy()
        return torch.tensor(sol.sol(x_np)[0], dtype=x.dtype, device=x.device).unsqueeze(-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        xx = x[:, 0:1]
        T = 1.0 - 0.3 * (xx ** 2)
        T_xx = -0.6 * torch.ones_like(xx)
        src = -T_xx + self.n_rad * (T ** 4 - self.T_inf ** 4)
        return T, {"heat": src}


@register_problem("021")
class InverseThermalConductivity(HeatDiffusionProblem):
    """021: Inverse PINN recovering thermal conductivity k from noisy interior sensors."""

    def __init__(self, spec: ProblemSpec):
        self.k_true = float(spec.params["k_true"].value)
        super().__init__(spec, alpha=self.k_true, transient=True)
        self._inv = None

    def bind_inverse_params(self, inv_params) -> None:
        self._inv = inv_params

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        k_val = self._inv["k"] if (self._inv is not None and "k" in self._inv) else self.k_true
        T = model_fn(x)
        T_t = ad.partial(T, x, dim=1, component=0)
        T_xx = ad.second_partial(T, x, 0, 0, component=0)
        return {"heat": T_t - k_val * T_xx}

    def reference(self, x: Tensor) -> Tensor | None:
        return torch.sin(math.pi * x[:, 0:1]) * torch.exp(-self.k_true * (math.pi ** 2) * x[:, 1:2])

    def make_batch(self, n_colloc: int = 48, n_bc: int = 16, n_ic: int = 16, seed: int = 42, **kwargs) -> dict[str, Any]:
        batch = super().make_batch(n_colloc=n_colloc, n_bc=n_bc, n_ic=n_ic, seed=seed)
        x_data = self.sample(32, kind="data", seed=seed + 10)
        torch.manual_seed(seed)
        y_data = self.reference(x_data) + 0.005 * torch.randn_like(x_data[:, 0:1])
        batch["x_data"] = x_data
        batch["y_data"] = y_data
        return batch


@register_problem("025")
class LaserWeldingMovingSource(HeatDiffusionProblem):
    """025: Quasi-steady Rosenthal moving heat source -v*T_x - alpha*Lap(T) = 0."""

    def __init__(self, spec: ProblemSpec):
        self.v = float(spec.params["v"].value)
        self.alpha_val = float(spec.params["alpha"].value)
        self.q_pow = float(spec.params["q_pow"].value)
        super().__init__(spec, alpha=self.alpha_val, transient=False)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        T = model_fn(x)
        T_x = ad.partial(T, x, dim=0, component=0)
        lap_T = ad.laplacian(T, x, dims=[0, 1], component=0)
        return {"rosenthal": -self.v * T_x - self.alpha_val * lap_T}

    def reference(self, x: Tensor) -> Tensor | None:
        x_np = x[:, 0].detach().cpu().numpy()
        y_np = x[:, 1].detach().cpu().numpy()
        r = np.sqrt(x_np ** 2 + y_np ** 2)
        kappa = self.v / (2.0 * self.alpha_val)
        T_np = (self.q_pow / (2.0 * math.pi)) * np.exp(-kappa * x_np) * bessel_k0(0, kappa * r)
        return torch.tensor(T_np, dtype=x.dtype, device=x.device).unsqueeze(-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        xx, yy = x[:, 0:1], x[:, 1:2]
        T = torch.exp(-0.5 * xx) * torch.sin(math.pi * yy)
        T_x = -0.5 * T
        T_xx = 0.25 * T
        T_yy = -(math.pi ** 2) * T
        src = -self.v * T_x - self.alpha_val * (T_xx + T_yy)
        return T, {"rosenthal": src}


@register_problem("027")
class CounterFlowHeatExchanger(HeatDiffusionProblem):
    """027: 1D steady counter-flow heat exchanger ODE system (T_h, T_c)."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec, alpha=0.0, transient=False)
        self.ntu_h = float(spec.params["ntu_h"].value)
        self.ntu_c = float(spec.params["ntu_c"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        out = model_fn(x)
        Th, Tc = out[:, 0:1], out[:, 1:2]
        dTh = ad.partial(out, x, dim=0, component=0)
        dTc = ad.partial(out, x, dim=0, component=1)
        return {
            "hot": dTh + self.ntu_h * (Th - Tc),
            "cold": dTc + self.ntu_c * (Th - Tc),
        }

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        x0 = torch.zeros((4, 1), dtype=x_bc.dtype, device=x_bc.device)
        x1 = torch.ones((4, 1), dtype=x_bc.dtype, device=x_bc.device)
        return torch.mean((model_fn(x0)[:, 0:1] - 1.0) ** 2) + torch.mean(model_fn(x1)[:, 1:2] ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact analytic solution for Th(0)=1, Tc(1)=0
        nh, nc = self.ntu_h, self.ntu_c
        beta = nh - nc
        xx = x[:, 0:1]
        denom = nh - nc * math.exp(-beta)
        Th = (nh * torch.exp(-beta * xx) - nc * math.exp(-beta)) / denom
        Tc = nc * (torch.exp(-beta * xx) - math.exp(-beta)) / denom
        return torch.cat([Th, Tc], dim=-1)


@register_problem("028")
class InverseBoundaryHeatFlux(HeatDiffusionProblem):
    """028: Inverse PINN reconstructing unknown boundary heat flux q at x=0."""

    def __init__(self, spec: ProblemSpec):
        self.alpha_val = float(spec.params["alpha"].value)
        self.q_true = float(spec.params["q_true"].value)
        super().__init__(spec, alpha=self.alpha_val, transient=True)
        self._inv = None

    def bind_inverse_params(self, inv_params) -> None:
        self._inv = inv_params

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        q_val = self._inv["q"] if (self._inv is not None and "q" in self._inv) else self.q_true
        t_vals = x_bc[:, 1:2]
        x0 = torch.cat([torch.zeros_like(t_vals), t_vals], dim=-1).requires_grad_(True)
        x1 = torch.cat([torch.ones_like(t_vals), t_vals], dim=-1)
        flux_left = -ad.partial(model_fn(x0), x0, dim=0, component=0)
        return torch.mean((flux_left - q_val) ** 2) + torch.mean((model_fn(x1) - 0.0) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        # Smooth exact solution satisfying T_t = alpha*T_xx with -T_x(0,t)=q_true at t-independent steady limit + transient mode
        xx, tt = x[:, 0:1], x[:, 1:2]
        return self.q_true * (1.0 - xx) + 0.2 * torch.cos(0.5 * math.pi * xx) * torch.exp(-self.alpha_val * (0.5 * math.pi) ** 2 * tt)

    def make_batch(self, n_colloc: int = 48, n_bc: int = 16, n_ic: int = 16, seed: int = 42, **kwargs) -> dict[str, Any]:
        batch = super().make_batch(n_colloc=n_colloc, n_bc=n_bc, n_ic=n_ic, seed=seed)
        x_data = self.sample(32, kind="data", seed=seed + 10)
        torch.manual_seed(seed)
        y_data = self.reference(x_data) + 0.005 * torch.randn_like(x_data[:, 0:1])
        batch["x_data"] = x_data
        batch["y_data"] = y_data
        return batch


@register_problem("029")
class TelegraphHyperbolicHeat(WaveTelegraphProblem):
    """029: Cattaneo-Vernotte hyperbolic heat wave tau_q*T_tt + T_t - alpha*T_xx = 0."""

    def __init__(self, spec: ProblemSpec):
        tau_q = float(spec.params["tau_q"].value)
        alpha = float(spec.params["alpha"].value)
        super().__init__(spec, c_speed=math.sqrt(alpha), tau=tau_q, damp=1.0)
        self.tau_q = tau_q
        self.alpha_val = alpha

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact damped standing mode for k=1: tau*lam^2 + lam + alpha = 0 -> lam = (-1 +/- sqrt(1-4*tau*alpha))/(2*tau)
        xx, tt = x[:, 0:1], x[:, 1:2]
        disc = 1.0 - 4.0 * self.tau_q * self.alpha_val
        if disc >= 0:
            lam = (-1.0 + math.sqrt(disc)) / (2.0 * self.tau_q)
            return torch.sin(xx) * torch.exp(lam * tt)
        omega = math.sqrt(-disc) / (2.0 * self.tau_q)
        sigma = -1.0 / (2.0 * self.tau_q)
        return torch.sin(xx) * torch.exp(sigma * tt) * torch.cos(omega * tt)


@register_problem("030")
class FrankKamenetskiiIgnition(HeatDiffusionProblem):
    """030: 1D Frank-Kamenetskii thermal ignition slab -theta_xx - delta*exp(theta) = 0."""

    def __init__(self, spec: ProblemSpec):
        self.delta_fk = float(spec.params["delta_fk"].value)
        super().__init__(
            spec,
            alpha=1.0,
            source_fn=lambda theta, _x: self.delta_fk * torch.exp(torch.clamp(theta, max=10.0)),
            transient=False,
        )

    def reference(self, x: Tensor) -> Tensor | None:
        # Exact 1D slab solution: theta(x) = 2 * ln(cosh(sigma) / cosh(sigma * x)) with sqrt(delta/2)*cosh(sigma)=sigma (Wait: theta_xx = -2*sigma^2*sech^2(sigma*x), exp(theta) = cosh^2(sigma)/cosh^2(sigma*x) -> delta*cosh^2(sigma) = 2*sigma^2)
        from scipy.optimize import brentq

        s = brentq(lambda sig: sig - math.sqrt(0.5 * self.delta_fk) * math.cosh(sig), 0.01, 1.19)
        return 2.0 * torch.log(math.cosh(s) / torch.cosh(s * x[:, 0:1]))
