"""Quant finance and stochastic control PINN & PI-KAN models (106-110, 112-118)."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t09_black_scholes import BlackScholesTemplateProblem
from sciml_nexus.templates.t10_hjb import HJBControlProblem
from sciml_nexus.templates.t11_fokker_planck import FokkerPlanckProblem


def _norm_cdf(x: Tensor) -> Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


@register_problem("106")
class BlackScholesVanilla(BlackScholesTemplateProblem):
    """106: Hard-BC 1D Black-Scholes European call PDE."""

    def __init__(self, spec: ProblemSpec):
        r = float(spec.params["r"].value)
        sigma = float(spec.params["sigma"].value)
        self.K = float(spec.params["K"].value)
        super().__init__(spec, r=r, sigma=sigma)

    def hard_bc(self, model_out: Tensor, x: Tensor) -> Tensor:
        S, t = x[:, 0:1], x[:, 1:2]
        payoff = torch.relu(S - self.K)
        return payoff + (1.0 - t) * (S / self.K) * model_out

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        S = x[:, 0:1].clamp(min=1e-4)
        tau = (1.0 - x[:, 1:2]).clamp(min=1e-5)
        vol_sqrt = self.sigma * torch.sqrt(tau)
        d1 = (torch.log(S / self.K) + (self.r + 0.5 * self.sigma ** 2) * tau) / vol_sqrt
        d2 = d1 - vol_sqrt
        return S * _norm_cdf(d1) - self.K * torch.exp(-self.r * tau) * _norm_cdf(d2)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # V(S, t) = S satisfies Black-Scholes PDE identically
        return x[:, 0:1], {}


@register_problem("107")
class BasketOption2D(PhysicsProblem):
    """107: 2D correlated geometric-basket Black-Scholes PDE."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.r = float(spec.params["r"].value)
        self.s1 = float(spec.params["sigma1"].value)
        self.s2 = float(spec.params["sigma2"].value)
        self.rho = float(spec.params["rho"].value)
        self.K = float(spec.params["K"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        V = model_fn(x)
        S1, S2 = x[:, 0:1], x[:, 1:2]
        V_t = ad.partial(V, x, 2, 0)
        V_1 = ad.partial(V, x, 0, 0)
        V_2 = ad.partial(V, x, 1, 0)
        V_11 = ad.second_partial(V, x, 0, 0, 0)
        V_22 = ad.second_partial(V, x, 1, 1, 0)
        V_12 = ad.second_partial(V, x, 0, 1, 0)
        pde = (
            V_t
            + 0.5 * (self.s1 ** 2) * (S1 ** 2) * V_11
            + 0.5 * (self.s2 ** 2) * (S2 ** 2) * V_22
            + self.rho * self.s1 * self.s2 * S1 * S2 * V_12
            + self.r * (S1 * V_1 + S2 * V_2 - V)
        )
        return {"basket_bs": pde}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        return torch.mean((model_fn(x_ic) - self.reference(x_ic)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        G = torch.sqrt(x[:, 0:1].clamp(min=1e-4) * x[:, 1:2].clamp(min=1e-4))
        tau = (1.0 - x[:, 2:3]).clamp(min=1e-5)
        sig_eff = math.sqrt(0.25 * (self.s1 ** 2 + self.s2 ** 2 + 2.0 * self.rho * self.s1 * self.s2))
        q_eff = self.r - 0.5 * (0.25 * (self.s1 ** 2 + self.s2 ** 2) - 0.5 * sig_eff ** 2)
        d1 = (torch.log(G / self.K) + (self.r - q_eff + 0.5 * sig_eff ** 2) * tau) / (sig_eff * torch.sqrt(tau))
        d2 = d1 - sig_eff * torch.sqrt(tau)
        return G * torch.exp(-q_eff * tau) * _norm_cdf(d1) - self.K * torch.exp(-self.r * tau) * _norm_cdf(d2)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        return x[:, 0:1] + x[:, 1:2], {}


@register_problem("108")
class AmericanOptionFreeBoundary(BlackScholesTemplateProblem):
    """108 (Tier C reduced): American put with smooth penalty method."""

    def __init__(self, spec: ProblemSpec):
        r = float(spec.params["r"].value)
        sigma = float(spec.params["sigma"].value)
        self.K = float(spec.params["K"].value)
        self.rho_pen = float(spec.params["rho_pen"].value)
        super().__init__(spec, r=r, sigma=sigma)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        V = model_fn(x)
        base = super().residuals(lambda _pts: V, x)["bs_pde"]
        intrinsic = torch.relu(self.K - x[:, 0:1])
        pen = self.rho_pen * torch.relu(intrinsic - V)
        return {"american_pen": base + pen}

    def reference(self, x: Tensor) -> Tensor | None:
        # Binomial CRR American put approximation
        S_vals = x[:, 0].detach().cpu().numpy()
        t_vals = x[:, 1].detach().cpu().numpy()
        n_steps = 25
        out = np.empty_like(S_vals)
        for i, (S0, t0) in enumerate(zip(S_vals, t_vals)):
            tau = max(1.0 - float(t0), 1e-4)
            dt = tau / n_steps
            u = math.exp(self.sigma * math.sqrt(dt))
            d = 1.0 / u
            p = (math.exp(self.r * dt) - d) / (u - d)
            disc = math.exp(-self.r * dt)
            vals = np.maximum(self.K - S0 * (u ** np.arange(n_steps, -1, -1)) * (d ** np.arange(0, n_steps + 1)), 0.0)
            for step in range(n_steps - 1, -1, -1):
                S_layer = S0 * (u ** np.arange(step, -1, -1)) * (d ** np.arange(0, step + 1))
                cont = disc * (p * vals[:-1] + (1.0 - p) * vals[1:])
                vals = np.maximum(cont, self.K - S_layer)
            out[i] = vals[0]
        return torch.tensor(out, dtype=x.dtype, device=x.device).unsqueeze(-1)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Above intrinsic (K - S) so penalty = 0, and V = S solves BS PDE identically
        return x[:, 0:1] + self.K * torch.exp(self.r * x[:, 1:2]) * 0.0 + self.K, {
            "american_pen": -self.r * torch.full_like(x[:, 0:1], self.K)
        }


@register_problem("109")
class HestonPDE(PhysicsProblem):
    """109: Heston 2D stochastic volatility PDE."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.r = float(spec.params["r"].value)
        self.kappa = float(spec.params["kappa"].value)
        self.theta = float(spec.params["theta"].value)
        self.xi = float(spec.params["xi"].value)
        self.rho = float(spec.params["rho"].value)
        self.K = float(spec.params["K"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        V = model_fn(x)
        S, v = x[:, 0:1], x[:, 1:2]
        V_t = ad.partial(V, x, 2, 0)
        V_S = ad.partial(V, x, 0, 0)
        V_v = ad.partial(V, x, 1, 0)
        V_SS = ad.second_partial(V, x, 0, 0, 0)
        V_vv = ad.second_partial(V, x, 1, 1, 0)
        V_Sv = ad.second_partial(V, x, 0, 1, 0)
        pde = (
            V_t
            + 0.5 * v * (S ** 2) * V_SS
            + self.rho * self.xi * v * S * V_Sv
            + 0.5 * (self.xi ** 2) * v * V_vv
            + self.r * S * V_S
            + self.kappa * (self.theta - v) * V_v
            - self.r * V
        )
        return {"heston": pde}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        return torch.mean((model_fn(x_ic) - self.reference(x_ic)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        # Moment-matched BS approximation using expected integrated variance
        S, v, t = x[:, 0:1].clamp(min=1e-4), x[:, 1:2], x[:, 2:3]
        tau = (1.0 - t).clamp(min=1e-5)
        v_bar = self.theta + (v - self.theta) * (1.0 - torch.exp(-self.kappa * tau)) / (self.kappa * tau)
        sig_eff = torch.sqrt(torch.clamp(v_bar, min=1e-4))
        d1 = (torch.log(S / self.K) + (self.r + 0.5 * sig_eff ** 2) * tau) / (sig_eff * torch.sqrt(tau))
        d2 = d1 - sig_eff * torch.sqrt(tau)
        return S * _norm_cdf(d1) - self.K * torch.exp(-self.r * tau) * _norm_cdf(d2)

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        return x[:, 0:1], {}


@register_problem("110")
class DupireLocalVol(PhysicsProblem):
    """110: Inverse PINN recovering local volatility from Dupire forward PDE."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.r = float(spec.params["r"].value)
        self.sigma_true = float(spec.params["sigma_0"].value)
        self.S0 = 100.0
        self._inv = None

    def bind_inverse_params(self, inv_params) -> None:
        self._inv = inv_params

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        sig = self._inv["sigma"] if (self._inv is not None and "sigma" in self._inv) else self.sigma_true
        C = model_fn(x)
        K = x[:, 0:1]
        C_T = ad.partial(C, x, 1, 0)
        C_K = ad.partial(C, x, 0, 0)
        C_KK = ad.second_partial(C, x, 0, 0, 0)
        return {"dupire": C_T + self.r * K * C_K - 0.5 * (sig ** 2) * (K ** 2) * C_KK}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        K = x[:, 0:1].clamp(min=1e-4)
        T = x[:, 1:2].clamp(min=1e-4)
        vol = self.sigma_true * torch.sqrt(T)
        d1 = (torch.log(self.S0 / K) + (self.r + 0.5 * self.sigma_true ** 2) * T) / vol
        d2 = d1 - vol
        return self.S0 * _norm_cdf(d1) - K * torch.exp(-self.r * T) * _norm_cdf(d2)

    def make_batch(self, n_colloc: int = 48, n_bc: int = 16, n_ic: int = 16, seed: int = 42, **kwargs) -> dict[str, Any]:
        batch = super().make_batch(n_colloc=n_colloc, n_bc=n_bc, n_ic=n_ic, seed=seed)
        x_data = self.sample(32, kind="data", seed=seed + 10)
        torch.manual_seed(seed)
        batch["x_data"] = x_data
        batch["y_data"] = self.reference(x_data) + 0.02 * torch.randn_like(x_data[:, 0:1])
        return batch


@register_problem("112")
class MertonJumpDiffusionPIDE(BlackScholesTemplateProblem):
    """112 (Tier C reduced): Merton jump-diffusion PIDE with 5-pt Gauss-Hermite quadrature."""

    def __init__(self, spec: ProblemSpec):
        r = float(spec.params["r"].value)
        sigma = float(spec.params["sigma"].value)
        super().__init__(spec, r=r, sigma=sigma)
        self.lam_j = float(spec.params["lam_j"].value)
        self.mu_j = float(spec.params["mu_j"].value)
        self.delta_j = float(spec.params["delta_j"].value)
        self.K = float(spec.params["K"].value)
        pts, wts = np.polynomial.hermite.hermgauss(5)
        self._gh_y = self.mu_j + math.sqrt(2.0) * self.delta_j * pts
        self._gh_w = wts / math.sqrt(math.pi)
        self.kappa_j = math.exp(self.mu_j + 0.5 * self.delta_j ** 2) - 1.0

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        V = model_fn(x)
        S, t = x[:, 0:1], x[:, 1:2]
        V_t = ad.partial(V, x, 1, 0)
        V_S = ad.partial(V, x, 0, 0)
        V_SS = ad.second_partial(V, x, 0, 0, 0)
        # Quadrature jump integral over exp(y) shifts
        jump_int = torch.zeros_like(V)
        for y_val, w_val in zip(self._gh_y, self._gh_w):
            S_shift = S * math.exp(float(y_val))
            x_shift = torch.cat([S_shift, t], dim=-1)
            jump_int = jump_int + float(w_val) * (model_fn(x_shift) - V)
        pide = (
            V_t
            + 0.5 * (self.sigma ** 2) * (S ** 2) * V_SS
            + (self.r - self.lam_j * self.kappa_j) * S * V_S
            - self.r * V
            + self.lam_j * jump_int
        )
        return {"merton_pide": pide}

    def reference(self, x: Tensor) -> Tensor | None:
        S = x[:, 0:1].clamp(min=1e-4)
        tau = (1.0 - x[:, 1:2]).clamp(min=1e-5)
        total = torch.zeros_like(S)
        lam_p = self.lam_j * (1.0 + self.kappa_j)
        for n in range(5):
            r_n = self.r - self.lam_j * self.kappa_j + n * math.log(1.0 + self.kappa_j) / tau
            sig_n = torch.sqrt(self.sigma ** 2 + n * (self.delta_j ** 2) / tau)
            vol = sig_n * torch.sqrt(tau)
            d1 = (torch.log(S / self.K) + (r_n + 0.5 * sig_n ** 2) * tau) / vol
            d2 = d1 - vol
            bs_n = S * _norm_cdf(d1) - self.K * torch.exp(-r_n * tau) * _norm_cdf(d2)
            w_n = torch.exp(-lam_p * tau) * ((lam_p * tau) ** n) / math.factorial(n)
            total = total + w_n * bs_n
        return total

    def manufactured_callable(self, pts: Tensor) -> Tensor:
        return pts[:, 0:1]

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        return x[:, 0:1], {}


@register_problem("113")
class FokkerPlanckOU(FokkerPlanckProblem):
    """113: Transient Ornstein-Uhlenbeck Fokker-Planck density evolution."""

    def __init__(self, spec: ProblemSpec):
        theta = float(spec.params["theta"].value)
        mu = float(spec.params["mu"].value)
        sigma = float(spec.params["sigma"].value)
        super().__init__(
            spec,
            drift_fn=lambda xt: theta * (mu - xt[:, 0:1]),
            diffusion=sigma,
        )
        self.theta, self.mu, self.sigma = theta, mu, sigma

    def reference(self, x: Tensor) -> Tensor | None:
        xx, tt = x[:, 0:1], x[:, 1:2]
        v_stat = (self.sigma ** 2) / (2.0 * self.theta)
        v_t = v_stat * (1.0 - torch.exp(-2.0 * self.theta * tt)) + 0.25 * torch.exp(-2.0 * self.theta * tt)
        m_t = self.mu + 0.5 * torch.exp(-self.theta * tt)
        return torch.exp(-((xx - m_t) ** 2) / (2.0 * v_t)) / torch.sqrt(2.0 * math.pi * v_t)


@register_problem("114")
class OUSpreadDensity(FokkerPlanckOU):
    """114: PI-KAN solving transient Ornstein-Uhlenbeck spread Fokker-Planck density."""


@register_problem("115")
class MertonPortfolioHJB(HJBControlProblem):
    """115: Merton portfolio power-utility HJB PDE with closed-form solution."""

    def __init__(self, spec: ProblemSpec):
        self.r = float(spec.params["r"].value)
        self.mu = float(spec.params["mu"].value)
        self.sigma = float(spec.params["sigma"].value)
        self.gamma_c = float(spec.params["gamma_crra"].value)
        self.rho_d = float(spec.params["rho_disc"].value)

        def ham(x: Tensor, V: Tensor, V_W: Tensor, V_WW: Tensor) -> Tensor:
            W = x[:, 0:1]
            sr2 = ((self.mu - self.r) / self.sigma) ** 2
            denom = torch.where(torch.abs(V_WW) > 1e-6, V_WW, -torch.ones_like(V_WW))
            return -self.rho_d * V + self.r * W * V_W - 0.5 * sr2 * (V_W ** 2) / denom

        super().__init__(spec, hamiltonian_fn=ham)

    def reference(self, x: Tensor) -> Tensor | None:
        W, t = x[:, 0:1].clamp(min=0.1), x[:, 1:2]
        g = self.gamma_c
        sr2 = ((self.mu - self.r) / self.sigma) ** 2
        nu_m = -self.rho_d + (1.0 - g) * (self.r + 0.5 * sr2 / g)
        return (W ** (1.0 - g)) / (1.0 - g) * torch.exp(nu_m * (1.0 - t))


@register_problem("116")
class AlmgrenChrissExecution(HJBControlProblem):
    """116: Almgren-Chriss optimal execution HJB with closed-form Riccati value function."""

    def __init__(self, spec: ProblemSpec):
        self.eta = float(spec.params["eta"].value)
        self.lam = float(spec.params["lam_risk"].value)
        self.sigma = float(spec.params["sigma"].value)

        def ham(x: Tensor, _V: Tensor, V_q: Tensor, _V_qq: Tensor) -> Tensor:
            q = x[:, 0:1]
            return self.lam * (self.sigma ** 2) * (q ** 2) - (V_q ** 2) / (4.0 * self.eta)

        super().__init__(spec, hamiltonian_fn=ham)

    def reference(self, x: Tensor) -> Tensor | None:
        q = x[:, 0:1]
        tau = torch.clamp(1.05 - x[:, 1:2], min=0.05)
        kappa = self.sigma * math.sqrt(self.lam / self.eta)
        coth = torch.cosh(kappa * tau) / torch.sinh(kappa * tau)
        return self.eta * kappa * coth * (q ** 2)


@register_problem("117")
class KyleBackEquilibrium(HJBControlProblem):
    """117 (Tier C reduced): Kyle-Back Gaussian-bridge equilibrium PDE H_t + 0.5*sigma_u^2*H_yy = 0."""

    def __init__(self, spec: ProblemSpec):
        self.sigma_v = float(spec.params["sigma_v"].value)
        self.sigma_u = float(spec.params["sigma_u"].value)
        super().__init__(
            spec,
            hamiltonian_fn=lambda _x, _H, _H_y, H_yy: 0.5 * (self.sigma_u ** 2) * H_yy,
        )

    def reference(self, x: Tensor) -> Tensor | None:
        y, t = x[:, 0:1], x[:, 1:2]
        return (y ** 2) - (self.sigma_u ** 2) * t


@register_problem("118")
class VasicekCIRBondPDE(PhysicsProblem):
    """118: Vasicek affine term-structure bond pricing PDE."""

    def __init__(self, spec: ProblemSpec):
        super().__init__(spec)
        self.kappa = float(spec.params["kappa"].value)
        self.theta = float(spec.params["theta"].value)
        self.sigma = float(spec.params["sigma"].value)

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        P = model_fn(x)
        r = x[:, 0:1]
        P_t = ad.partial(P, x, 1, 0)
        P_r = ad.partial(P, x, 0, 0)
        P_rr = ad.second_partial(P, x, 0, 0, 0)
        return {"vasicek": P_t + self.kappa * (self.theta - r) * P_r + 0.5 * (self.sigma ** 2) * P_rr - r * P}

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        return torch.mean((model_fn(x_bc) - self.reference(x_bc)) ** 2)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        return torch.mean((model_fn(x_ic) - self.reference(x_ic)) ** 2)

    def reference(self, x: Tensor) -> Tensor | None:
        r, t = x[:, 0:1], x[:, 1:2]
        tau = 1.0 - t
        k, th, sig = self.kappa, self.theta, self.sigma
        B = (1.0 - torch.exp(-k * tau)) / k
        A = torch.exp((th - (sig ** 2) / (2.0 * k ** 2)) * (B - tau) - (sig ** 2) * (B ** 2) / (4.0 * k))
        return A * torch.exp(-B * r)
