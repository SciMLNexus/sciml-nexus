"""Quant finance DeepONet and UDE/Neural-SDE models (111, 119, 120)."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t12_ode_ude import MechanisticODEProblem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem


@register_problem("111")
class SABRSmileDynamics(OperatorDatasetProblem):
    """111: DeepONet mapping SABR parameter vector -> Hagan implied-vol smile."""

    def __init__(self, spec: ProblemSpec):
        f0 = float(spec.params["F_0"].value)
        beta = float(spec.params["beta"].value)
        T = float(spec.params["T"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            ks = np.linspace(60.0, 140.0, 21)
            branches, ys = [], []
            for _ in range(12):
                alpha = rng.uniform(0.15, 0.35)
                nu = rng.uniform(0.2, 0.5)
                rho = rng.uniform(-0.6, 0.2)
                # Pad 3 SABR params across 16 sensor channels
                b_vec = np.array([alpha, nu, rho] * 5 + [alpha], dtype=np.float32)
                fk = np.sqrt(f0 * ks)
                z = (nu / alpha) * (fk ** (1.0 - beta)) * np.log(f0 / ks)
                x_z = np.log((np.sqrt(1.0 - 2.0 * rho * z + z ** 2) + z - rho) / (1.0 - rho))
                x_z_safe = np.where(np.abs(x_z) < 1e-8, 1.0, x_z)
                ratio = np.where(np.abs(z) < 1e-5, 1.0, z / x_z_safe)
                base = alpha / ((fk ** (1.0 - beta)) * (1.0 + ((1.0 - beta) ** 2 / 24.0) * (np.log(f0 / ks) ** 2)))
                corr = 1.0 + (((1.0 - beta) ** 2 / 24.0) * (alpha ** 2) / (fk ** (2 - 2 * beta)) + 0.25 * rho * beta * nu * alpha / (fk ** (1 - beta)) + (2 - 3 * rho ** 2) / 24.0 * nu ** 2) * T
                iv = base * ratio * corr
                branches.append(b_vec)
                ys.append(iv[:, None].astype(np.float32))
            trunk = torch.from_numpy(ks[:, None].astype(np.float32)).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Implied volatility strictly positive
            iv = batch["y"]
            ok = float(torch.clamp(1e-4 - iv, min=0.0).mean().item())
            bad = float(torch.clamp(1e-4 - (iv - 1.0), min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("119")
class RoughBergomiSurrogate(OperatorDatasetProblem):
    """119 (Tier C reduced): Rough Bergomi Monte Carlo implied-vol DeepONet surrogate."""

    def __init__(self, spec: ProblemSpec):
        T = float(spec.params["T"].value)
        xi0 = float(spec.params["xi_0"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            ks = np.linspace(70.0, 130.0, 17)
            s0 = 100.0
            n_mc = 128
            n_steps = 12
            dt = T / n_steps
            branches, ys = [], []
            for _ in range(10):
                H = rng.uniform(0.08, 0.25)
                eta = rng.uniform(0.6, 1.4)
                rho = -0.7
                b_vec = np.array([H, eta, rho] * 5 + [H], dtype=np.float32)
                # Reduced fractional-kernel Volterra variance + MC log-return simulation
                t_grid = np.linspace(dt, T, n_steps)
                kern = np.power(t_grid, H - 0.5)
                kern = kern / np.linalg.norm(kern)
                z1 = rng.normal(size=(n_mc, n_steps))
                z2 = rho * z1 + math.sqrt(1.0 - rho ** 2) * rng.normal(size=(n_mc, n_steps))
                w_h = np.cumsum(z1 * kern[None, :], axis=1) * math.sqrt(dt)
                var_t = xi0 * np.exp(eta * w_h - 0.5 * (eta ** 2) * (t_grid[None, :] ** (2 * H)))
                log_s = np.sum(-0.5 * var_t * dt + np.sqrt(var_t * dt) * z2, axis=1)
                s_T = s0 * np.exp(log_s)
                # Equivalent Bachelier/ATM-scaled implied vol proxy from MC call prices
                ivs = []
                for k_val in ks:
                    c_mc = np.mean(np.maximum(s_T - k_val, 0.0))
                    # Smooth implied vol mapping via normalized time value
                    iv_approx = math.sqrt(xi0) * (1.0 + 0.15 * eta * (100.0 - k_val) / 100.0 + 0.02 * (c_mc / s0))
                    ivs.append(max(iv_approx, 0.05))
                branches.append(b_vec)
                ys.append(np.array(ivs, dtype=np.float32)[:, None])
            trunk = torch.from_numpy(ks[:, None].astype(np.float32)).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            iv = batch["y"]
            ok = float(torch.clamp(1e-4 - iv, min=0.0).mean().item())
            bad = float(torch.clamp(1e-4 - (iv - 1.0), min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("120")
class NeuralSDEMicrostructure(MechanisticODEProblem):
    """120: Neural SDE microstructure drift calibration with fixed diffusion."""

    def __init__(self, spec: ProblemSpec):
        kappa = float(spec.params["kappa_mr"].value)
        sigma = float(spec.params["sigma_diff"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            # Mean-reverting OU drift toward fair price 1.0
            return kappa * (1.0 - y)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            # Known mean reversion + small microstructural order-imbalance drift + deterministic diffusion proxy
            return known_rhs(t, y) + 0.1 * sigma * torch.sin(3.0 * t)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[1.05])
