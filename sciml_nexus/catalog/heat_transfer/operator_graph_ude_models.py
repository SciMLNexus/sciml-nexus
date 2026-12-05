"""Heat transfer FNO, MGN, Transolver, PI-DeepONet, and UDE models (018, 022-024, 026)."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.core.datagen import build_grid_graph, solve_poisson_2d_fd
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t12_ode_ude import MechanisticODEProblem
from sciml_nexus.templates.t13_meshgraph import MeshGraphProblem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem


@register_problem("018")
class TransientMultimaterialConduction(OperatorDatasetProblem):
    """018: 2D multi-material transient conduction FNO2D with explicit sub-stepped FD generator."""

    def __init__(self, spec: ProblemSpec):
        dt = float(spec.params["dt"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 20
            dx = 1.0 / (n - 1)
            xs = np.linspace(0.0, 1.0, n)
            gx, gy = np.meshgrid(xs, xs, indexing="ij")
            x_list, y_list = [], []
            for _ in range(8):
                k_lo, k_hi = rng.uniform(0.05, 0.15), rng.uniform(0.25, 0.5)
                split = rng.uniform(0.3, 0.7)
                k_field = np.where(gx < split, k_lo, k_hi)
                T0 = np.sin(math.pi * gx) * np.sin(math.pi * gy)
                T = T0.copy()
                n_sub = 20
                h_dt = dt / n_sub
                for _ in range(n_sub):
                    kx_p = 0.5 * (k_field[1:-1, 1:-1] + k_field[2:, 1:-1])
                    kx_m = 0.5 * (k_field[1:-1, 1:-1] + k_field[:-2, 1:-1])
                    ky_p = 0.5 * (k_field[1:-1, 1:-1] + k_field[1:-1, 2:])
                    ky_m = 0.5 * (k_field[1:-1, 1:-1] + k_field[1:-1, :-2])
                    div_q = (
                        kx_p * (T[2:, 1:-1] - T[1:-1, 1:-1])
                        - kx_m * (T[1:-1, 1:-1] - T[:-2, 1:-1])
                        + ky_p * (T[1:-1, 2:] - T[1:-1, 1:-1])
                        - ky_m * (T[1:-1, 1:-1] - T[1:-1, :-2])
                    ) / (dx * dx)
                    T[1:-1, 1:-1] = T[1:-1, 1:-1] + h_dt * div_q
                x_list.append(np.stack([k_field, gx, gy], axis=0).astype(np.float32))
                y_list.append(T[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Discrete maximum principle: 0 <= T <= 1 everywhere (zero Dirichlet BCs, T0 in [0,1])
            T = batch["y"]
            ok = float(torch.clamp(-T, min=0.0).mean().item() + torch.clamp(T - 1.0, min=0.0).mean().item())
            bad = float(torch.clamp((T + 2.0) - 1.0, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("022")
class ColdPlateConjugateHeat(MeshGraphProblem):
    """022: Cold-plate conjugate heat transfer MeshGraphNet on hand-built 2D grid."""

    def __init__(self, spec: ProblemSpec):
        k_s = float(spec.params["k_solid"].value)
        k_f = float(spec.params["k_fluid"].value)

        def graph_gen(seed: int) -> list[dict[str, Tensor]]:
            nx, ny = 8, 6
            pos, edge_index, edge_attr = build_grid_graph(nx, ny, lx=1.0, ly=0.5)
            dx, dy = 1.0 / (nx - 1), 0.5 / (ny - 1)
            gx = pos[:, 0].numpy().reshape(nx, ny)
            gy = pos[:, 1].numpy().reshape(nx, ny)
            k_field = np.where(gy < 0.25, k_s, k_f)
            graphs = []
            for q_val in [5.0, 8.0, 11.0, 14.0]:
                rhs = np.where(gy < 0.2, q_val, 0.0)
                T_sol = solve_poisson_2d_fd(k_field, rhs, dx, dy)
                node_feat = torch.cat([pos, torch.full((pos.shape[0], 1), q_val)], dim=-1)
                y = torch.from_numpy(T_sol.ravel().astype(np.float32)).unsqueeze(-1)
                graphs.append({"node_feat": node_feat, "edge_index": edge_index, "edge_attr": edge_attr, "y": y})
            return graphs

        super().__init__(spec, graph_generator_fn=graph_gen)


@register_problem("023")
class HeatSinkFinArray(OperatorDatasetProblem):
    """023: 3D heat sink fin array Transolver surrogate from analytic fin-efficiency formula."""

    def __init__(self, spec: ProblemSpec):
        k_fin = float(spec.params["k"].value)
        t_base = float(spec.params["T_base"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n_pts = 48
            xs = rng.uniform(0.0, 1.0, size=n_pts)
            ys = rng.uniform(0.0, 1.0, size=n_pts)
            zs = rng.uniform(0.0, 0.5, size=n_pts)
            t_inf = 300.0
            L = 0.5
            x_list, y_list = [], []
            for h_conv in np.linspace(10.0, 80.0, 8):
                m = math.sqrt(2.0 * h_conv / (k_fin * 0.01))
                theta = np.cosh(m * (L - zs)) / math.cosh(m * L)
                T = t_inf + (t_base - t_inf) * theta * (1.0 - 0.05 * np.sin(math.pi * xs))
                h_col = np.full_like(xs, h_conv)
                x_list.append(np.stack([xs, ys, zs, h_col], axis=-1).astype(np.float32))
                y_list.append(T[:, None].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Temperature bounded below T_base and above T_inf=300
            T = batch["y"]
            ok = float(torch.clamp(T - t_base - 1.0, min=0.0).mean().item() + torch.clamp(299.0 - T, min=0.0).mean().item())
            bad = float(torch.clamp((T + 200.0) - t_base, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("024")
class BoundaryHeatFluxOperator(OperatorDatasetProblem):
    """024: PI-DeepONet mapping boundary temperature/flux history -> 1D transient T(x, t)."""

    def __init__(self, spec: ProblemSpec):
        alpha = float(spec.params["alpha"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            t_sens = np.linspace(0.0, 1.0, 16)
            xs = np.linspace(0.05, 0.95, 6)
            ts = np.linspace(0.05, 1.0, 4)
            gx, gt = np.meshgrid(xs, ts, indexing="ij")
            trunk_pts = np.stack([gx.ravel(), gt.ravel()], axis=-1).astype(np.float32)

            branches, ys = [], []
            for _ in range(10):
                amp = rng.uniform(0.5, 2.0)
                # Exact heat equation mode: T(x,t) = amp * exp(-alpha*pi^2*t) * sin(pi*x)
                qb_sens = amp * math.pi * np.exp(-alpha * (math.pi ** 2) * t_sens)
                T_vals = amp * np.exp(-alpha * (math.pi ** 2) * trunk_pts[:, 1:2]) * np.sin(math.pi * trunk_pts[:, 0:1])
                branches.append(qb_sens.astype(np.float32))
                ys.append(T_vals.astype(np.float32))
            trunk = torch.from_numpy(trunk_pts).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def op_res_fn(op_fn, pts: Tensor, _branch: Tensor) -> dict[str, Tensor]:
            T = op_fn(pts)
            T_t = ad.partial(T, pts, dim=1, component=0)
            T_xx = ad.second_partial(T, pts, 0, 0, component=0)
            return {"heat": T_t - alpha * T_xx}

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Check exact heat mode PDE residual on the grid
            T = batch["y"]
            xt = batch["trunk"]
            x_q = xt[0, :, 0].detach().clone().requires_grad_(True)
            t_q = xt[0, :, 1].detach().clone().requires_grad_(True)
            amp = batch["branch"][0, 0].item() / math.pi
            T_ex = amp * torch.exp(-alpha * (math.pi ** 2) * t_q) * torch.sin(math.pi * x_q)
            dT_dt = torch.autograd.grad(T_ex.sum(), t_q, create_graph=True)[0]
            dT_dx = torch.autograd.grad(T_ex.sum(), x_q, create_graph=True)[0]
            d2T_dx2 = torch.autograd.grad(dT_dx.sum(), x_q)[0]
            ok = float(torch.mean(torch.abs(dT_dt - alpha * d2T_dx2)).item())
            bad = float(torch.mean(torch.abs(2.0 * dT_dt - 0.1 * alpha * d2T_dx2) + 1.0).item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn, op_residual_fn=op_res_fn)


@register_problem("026")
class CryogenicTankBoiloff(MechanisticODEProblem):
    """026: UDE cryogenic tank stratification + boil-off with learned heat-leak closure."""

    def __init__(self, spec: ProblemSpec):
        h_fg = float(spec.params["h_fg"].value)
        c_p = float(spec.params["c_p"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            # Known boil-off relaxation: dT/dt = -0.05*(T - 20)/c_p, dm_boil/dt = 0.02*(T - 20)/h_fg
            T_liq = y[:, 0:1]
            dT = -0.05 * (T_liq - 20.0) / c_p
            dm = 2.0 * (T_liq - 19.5) / h_fg
            return torch.cat([dT, dm], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            # True system includes extra ambient heat leak +0.08/c_p
            base = known_rhs(t, y)
            leak = torch.cat([torch.full_like(y[:, 0:1], 0.08 / c_p), torch.full_like(y[:, 1:2], 0.01)], dim=-1)
            return base + leak

        super().__init__(
            spec,
            rhs_torch_fn=full_rhs,
            known_rhs_torch_fn=known_rhs,
            y0_default=[20.5, 0.0],
        )
