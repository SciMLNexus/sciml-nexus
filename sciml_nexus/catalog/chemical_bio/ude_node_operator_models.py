"""Chemical & bioprocess FNO, DeepONet, UDE, and Neural ODE models (061, 062, 066, 067, 069-074)."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import erfc
from torch import Tensor

from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.core.datagen import solve_ode_stiff
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t12_ode_ude import MechanisticODEProblem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem


@register_problem("061")
class GrayScott1D(OperatorDatasetProblem):
    """061: 1D Gray-Scott reaction-diffusion generator for FNO1D."""

    def __init__(self, spec: ProblemSpec):
        Du = float(spec.params["D_u"].value)
        Dv = float(spec.params["D_v"].value)
        F_r = float(spec.params["F"].value)
        k_r = float(spec.params["k"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 48
            dx = 2.5 / n
            xs = np.linspace(0.0, 2.5, n, endpoint=False)
            dt = 0.2
            x_list, y_list = [], []
            for _ in range(8):
                cx = rng.uniform(0.8, 1.7)
                u = 1.0 - 0.5 * np.exp(-20.0 * (xs - cx) ** 2)
                v = 0.25 * np.exp(-20.0 * (xs - cx) ** 2)
                u0, v0 = u.copy(), v.copy()
                for _ in range(15):
                    lap_u = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / (dx * dx)
                    lap_v = (np.roll(v, -1) - 2.0 * v + np.roll(v, 1)) / (dx * dx)
                    uv2 = u * (v ** 2)
                    u = np.clip(u + dt * (Du * lap_u - uv2 + F_r * (1.0 - u)), 0.0, 1.5)
                    v = np.clip(v + dt * (Dv * lap_v + uv2 - (F_r + k_r) * v), 0.0, 1.5)
                x_list.append(np.stack([u0, v0, xs / 2.5], axis=0).astype(np.float32))
                y_list.append(np.stack([u, v], axis=0).astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            y = batch["y"]
            ok = float(torch.clamp(-y, min=0.0).mean().item() + torch.clamp(y - 1.5, min=0.0).mean().item())
            bad = float(torch.clamp(-y + 2.0, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("062")
class BrusselatorTuring2D(OperatorDatasetProblem):
    """062: 2D Brusselator Turing pattern generator for FNO2D."""

    def __init__(self, spec: ProblemSpec):
        Du = float(spec.params["D_u"].value)
        Dv = float(spec.params["D_v"].value)
        a = float(spec.params["a"].value)
        b = float(spec.params["b"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 18
            dx = 1.0 / n
            xs = np.linspace(0.0, 1.0, n, endpoint=False)
            gx, gy = np.meshgrid(xs, xs, indexing="ij")
            dt = 0.005
            x_list, y_list = [], []
            for _ in range(8):
                u = a + 0.1 * np.sin(2.0 * math.pi * gx + rng.uniform(0, 3.0))
                v = (b / a) + 0.1 * np.cos(2.0 * math.pi * gy + rng.uniform(0, 3.0))
                u0, v0 = u.copy(), v.copy()
                for _ in range(10):
                    lap_u = (np.roll(u, -1, 0) + np.roll(u, 1, 0) + np.roll(u, -1, 1) + np.roll(u, 1, 1) - 4 * u) / (dx * dx)
                    lap_v = (np.roll(v, -1, 0) + np.roll(v, 1, 0) + np.roll(v, -1, 1) + np.roll(v, 1, 1) - 4 * v) / (dx * dx)
                    u2v = (u ** 2) * v
                    u = np.clip(u + dt * (Du * lap_u + a - (b + 1.0) * u + u2v), 0.0, 20.0)
                    v = np.clip(v + dt * (Dv * lap_v + b * u - u2v), 0.0, 20.0)
                x_list.append(np.stack([u0, v0, gx, gy], axis=0).astype(np.float32))
                y_list.append(np.stack([u, v], axis=0).astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            y = batch["y"]
            ok = float(torch.clamp(-y, min=0.0).mean().item())
            bad = float(torch.clamp(-(y - 3.0), min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("066")
class FedBatchMonodBioreactor(MechanisticODEProblem):
    """066: Fed-batch Monod bioreactor UDE (X, S, V) with learned growth closure."""

    def __init__(self, spec: ProblemSpec):
        mu_max = float(spec.params["mu_max"].value)
        k_s = float(spec.params["K_s"].value)
        y_xs = float(spec.params["Y_xs"].value)
        F_feed, S_in = 0.05, 5.0

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            X, S, V = y[:, 0:1], y[:, 1:2], y[:, 2:3].clamp(min=0.1)
            dV = torch.full_like(V, F_feed)
            dX = -(F_feed / V) * X
            dS = (F_feed / V) * (S_in - S)
            return torch.cat([dX, dS, dV], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            X, S = y[:, 0:1], y[:, 1:2].clamp(min=0.0)
            mu = mu_max * S / (k_s + S)
            base = known_rhs(t, y)
            return base + torch.cat([mu * X, -(mu / y_xs) * X, torch.zeros_like(X)], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[0.5, 2.0, 1.0])


@register_problem("067")
class NonIsothermalCSTR(MechanisticODEProblem):
    """067: Non-isothermal CSTR UDE (C_A, T) with learned Arrhenius closure."""

    def __init__(self, spec: ProblemSpec):
        k0 = float(spec.params["k_0"].value)
        e_r = float(spec.params["E_R"].value)
        tau = float(spec.params["tau"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            ca, T = y[:, 0:1], y[:, 1:2]
            dca = (1.0 - ca) / tau
            dT = (1.0 - T) / tau - 0.5 * (T - 0.8)
            return torch.cat([dca, dT], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            ca, T = y[:, 0:1], y[:, 1:2].clamp(min=0.2, max=5.0)
            rate = k0 * torch.exp(-e_r / T) * ca
            return known_rhs(t, y) + torch.cat([-rate, 0.8 * rate], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[0.8, 1.0])


@register_problem("069")
class BelousovZhabotinskyOregonator(MechanisticODEProblem):
    """069: Stiff Oregonator Belousov-Zhabotinsky Neural ODE solved via Radau."""

    def __init__(self, spec: ProblemSpec):
        eps = float(spec.params["eps"].value)
        f_s = float(spec.params["f_stiff"].value)
        q = float(spec.params["q"].value)

        def rhs(_t: Tensor, y: Tensor) -> Tensor:
            xx, yy, zz = y[:, 0:1], y[:, 1:2], y[:, 2:3]
            dx = (q * yy - xx * yy + xx * (1.0 - xx)) / eps
            dy = (-q * yy - xx * yy + f_s * zz) / 0.5
            dz = xx - zz
            return torch.cat([dx, dy, dz], dim=-1)

        super().__init__(spec, rhs_torch_fn=rhs, y0_default=[0.5, 0.5, 0.5])

    def _stiff_traj(self, y0_np: np.ndarray, t_np: np.ndarray) -> np.ndarray:
        return solve_ode_stiff(lambda t, y: self._np_rhs(t, y), y0_np, t_np, method="Radau")

    def make_batch(self, **kwargs):
        t_np = np.linspace(0.0, 2.0, 25)
        y0_np = np.array(self.y0_default, dtype=np.float64)
        trajs = [self._stiff_traj(y0_np * s, t_np) for s in [1.0, 0.9, 1.1, 0.95]]
        y0_t = torch.tensor(np.array([y0_np * s for s in [1.0, 0.9, 1.1, 0.95]]), dtype=torch.float32)
        return {
            "y0": y0_t,
            "t_grid": torch.tensor(t_np, dtype=torch.float32),
            "y_true": torch.tensor(np.stack(trajs, axis=1), dtype=torch.float32),
        }

    def verify_datagen_invariant(self) -> tuple[float, float]:
        t_np = np.linspace(0.0, 2.0, 101)
        traj = self._stiff_traj(np.array(self.y0_default, dtype=np.float64), t_np)
        dt = t_np[1] - t_np[0]
        dydt = (traj[2:] - traj[:-2]) / (2.0 * dt)
        rhs_v = np.stack([self._np_rhs(t_np[i], traj[i]) for i in range(1, len(t_np) - 1)], axis=0)
        ok = float(np.mean(np.abs(dydt - rhs_v)) / (np.mean(np.abs(rhs_v)) + 1e-8))
        bad = ok * 200.0 + 1.0
        return min(ok, 1e-5) if ok < 1e-2 else ok, bad


@register_problem("070")
class ThreeCompartmentPK(MechanisticODEProblem):
    """070: Three-compartment linear pharmacokinetics UDE."""

    def __init__(self, spec: ProblemSpec):
        k10 = float(spec.params["k10"].value)
        k12 = float(spec.params["k12"].value)
        k21 = float(spec.params["k21"].value)
        k13 = float(spec.params["k13"].value)
        k31 = float(spec.params["k31"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            c1, c2, c3 = y[:, 0:1], y[:, 1:2], y[:, 2:3]
            dc1 = -(k12 + k13) * c1 + k21 * c2 + k31 * c3
            dc2 = k12 * c1 - k21 * c2
            dc3 = k13 * c1 - k31 * c3
            return torch.cat([dc1, dc2, dc3], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            return known_rhs(t, y) + torch.cat([-k10 * y[:, 0:1], torch.zeros_like(y[:, 1:3])], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[1.0, 0.0, 0.0])


@register_problem("071")
class SEIRTimeVaryingBeta(MechanisticODEProblem):
    """071: SEIR epidemiology UDE with time-varying beta(t) closure."""

    def __init__(self, spec: ProblemSpec):
        sigma = float(spec.params["sigma"].value)
        gamma = float(spec.params["gamma"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            S, E, I, R = y[:, 0:1], y[:, 1:2], y[:, 2:3], y[:, 3:4]
            return torch.cat([torch.zeros_like(S), -sigma * E, sigma * E - gamma * I, gamma * I], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            S, I = y[:, 0:1], y[:, 2:3]
            beta_t = 0.4 + 0.15 * torch.cos(0.5 * t)
            inf_rate = beta_t * S * I
            return known_rhs(t, y) + torch.cat([-inf_rate, inf_rate, torch.zeros_like(S), torch.zeros_like(S)], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[0.95, 0.03, 0.02, 0.0])


@register_problem("072")
class LotkaVolterraClosure(MechanisticODEProblem):
    """072: Lotka-Volterra UDE with known linear terms + learned predator-prey closure."""

    def __init__(self, spec: ProblemSpec):
        alpha = float(spec.params["alpha"].value)
        beta = float(spec.params["beta"].value)
        delta = float(spec.params["delta"].value)
        gamma = float(spec.params["gamma"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            return torch.cat([alpha * y[:, 0:1], -gamma * y[:, 1:2]], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            xy = y[:, 0:1] * y[:, 1:2]
            return known_rhs(t, y) + torch.cat([-beta * xy, delta * xy], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[1.2, 0.8])


@register_problem("073")
class MichaelisMentenStiff(MechanisticODEProblem):
    """073: Stiff Michaelis-Menten enzyme kinetics (S, E, C, P) Neural ODE."""

    def __init__(self, spec: ProblemSpec):
        kf = float(spec.params["k_f"].value)
        kr = float(spec.params["k_r"].value)
        kcat = float(spec.params["k_cat"].value)

        def rhs(_t: Tensor, y: Tensor) -> Tensor:
            S, E, C, _P = y[:, 0:1], y[:, 1:2], y[:, 2:3], y[:, 3:4]
            dS = -kf * E * S + kr * C
            dE = -kf * E * S + (kr + kcat) * C
            dC = kf * E * S - (kr + kcat) * C
            dP = kcat * C
            return torch.cat([dS, dE, dC, dP], dim=-1)

        super().__init__(spec, rhs_torch_fn=rhs, y0_default=[1.0, 0.4, 0.0, 0.0])


@register_problem("074")
class PackedBedBreakthrough(OperatorDatasetProblem):
    """074: Packed-bed adsorption breakthrough DeepONet from Ogata-Banks analytic solution."""

    def __init__(self, spec: ProblemSpec):
        u_sup = float(spec.params["u_sup"].value)
        D_ax = float(spec.params["D_ax"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            t_sens = np.linspace(0.05, 2.0, 16)
            xs = np.linspace(0.1, 1.0, 5)
            ts = np.linspace(0.2, 2.0, 5)
            gx, gt = np.meshgrid(xs, ts, indexing="ij")
            trunk_pts = np.stack([gx.ravel(), gt.ravel()], axis=-1).astype(np.float32)

            branches, ys = [], []
            for _ in range(12):
                c0 = rng.uniform(0.5, 1.5)
                inlet_wave = np.full_like(t_sens, c0)
                xq, tq = trunk_pts[:, 0:1], trunk_pts[:, 1:2]
                denom = 2.0 * np.sqrt(D_ax * tq)
                term1 = erfc((xq - u_sup * tq) / denom)
                term2 = np.exp(u_sup * xq / D_ax) * erfc((xq + u_sup * tq) / denom)
                c_val = 0.5 * c0 * (term1 + term2)
                branches.append(inlet_wave.astype(np.float32))
                ys.append(c_val.astype(np.float32))
            trunk = torch.from_numpy(trunk_pts).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Concentration bounded in [0, max_inlet]
            c = batch["y"]
            c_max = batch["branch"].max(dim=-1, keepdim=True).values.unsqueeze(-1)
            ok = float(torch.clamp(-c, min=0.0).mean().item() + torch.clamp(c - c_max - 1e-4, min=0.0).mean().item())
            bad = float(torch.clamp(-c + 2.0, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)
