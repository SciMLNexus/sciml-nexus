"""Solid mechanics FNO, DeepONet, and MeshGraphNet models (038-040)."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t13_meshgraph import MeshGraphProblem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem


@register_problem("038")
class ElasticWavesHeterogeneous(OperatorDatasetProblem):
    """038: 2D heterogeneous wave equation FNO2D with explicit leapfrog FD generator."""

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
                cx, cy = rng.uniform(0.3, 0.7, size=2)
                c_field = 1.0 + 0.4 * np.sin(math.pi * gx) * np.sin(math.pi * gy)
                bc_win = np.sin(math.pi * gx) * np.sin(math.pi * gy)
                u_prev = bc_win * np.exp(-20.0 * ((gx - cx) ** 2 + (gy - cy) ** 2))
                u_curr = u_prev.copy()
                n_sub = 10
                h_dt = dt / n_sub
                for _ in range(n_sub):
                    lap = (
                        u_curr[2:, 1:-1]
                        + u_curr[:-2, 1:-1]
                        + u_curr[1:-1, 2:]
                        + u_curr[1:-1, :-2]
                        - 4.0 * u_curr[1:-1, 1:-1]
                    ) / (dx * dx)
                    u_next = u_curr.copy()
                    u_next[1:-1, 1:-1] = (
                        2.0 * u_curr[1:-1, 1:-1]
                        - u_prev[1:-1, 1:-1]
                        + (h_dt ** 2) * (c_field[1:-1, 1:-1] ** 2) * lap
                    )
                    u_prev, u_curr = u_curr, u_next
                x_list.append(np.stack([c_field, gx, gy], axis=0).astype(np.float32))
                y_list.append(u_curr[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Zero Dirichlet boundary condition preserved
            u = batch["y"][:, 0]
            b_err = float(
                (u[:, 0, :].abs().mean() + u[:, -1, :].abs().mean() + u[:, :, 0].abs().mean() + u[:, :, -1].abs().mean()).item()
            )
            bad = float((u[:, 0, :] + 1.5).abs().mean().item())
            return b_err, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("039")
class BeamLoadToDeflection(OperatorDatasetProblem):
    """039: DeepONet mapping distributed beam load q(x) -> deflection w(x) via Green's function."""

    def __init__(self, spec: ProblemSpec):
        ei = float(spec.params["EI"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            xi = np.linspace(0.0, 1.0, 16)
            x_q = np.linspace(0.0, 1.0, 21)
            # Simply supported Euler-Bernoulli Green's function on [0, 1]
            G = np.zeros((len(x_q), len(xi)))
            for i, xv in enumerate(x_q):
                for j, siv in enumerate(xi):
                    if xv <= siv:
                        G[i, j] = xv * (1.0 - siv) * (1.0 - (1.0 - siv) ** 2 - xv ** 2) / (6.0 * ei)
                    else:
                        G[i, j] = siv * (1.0 - xv) * (1.0 - siv ** 2 - (1.0 - xv) ** 2) / (6.0 * ei)
            dxi = xi[1] - xi[0]

            branches, ys = [], []
            for _ in range(12):
                a1, a2 = rng.uniform(-2.0, 2.0, size=2)
                q_vals = a1 * np.sin(math.pi * xi) + a2 * np.sin(2.0 * math.pi * xi)
                w_vals = (G @ q_vals) * dxi
                branches.append(q_vals.astype(np.float32))
                ys.append(w_vals[:, None].astype(np.float32))
            trunk = torch.from_numpy(x_q[:, None].astype(np.float32)).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Simply supported boundary deflection w(0)=w(1)=0
            w = batch["y"]
            ok = float((w[:, 0, :].abs().mean() + w[:, -1, :].abs().mean()).item())
            bad = float((w[:, 0, :] + 1.5).abs().mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("040")
class TrussFrameStressMesh(MeshGraphProblem):
    """040: 2D truss mesh solved by direct stiffness method K*u = f."""

    def __init__(self, spec: ProblemSpec):
        ea = float(spec.params["EA"].value)

        def graph_gen(seed: int) -> list[dict[str, Tensor]]:
            # 6-node 2-bay Warren-like truss
            coords = np.array(
                [
                    [0.0, 0.0],
                    [2.0, 0.0],
                    [4.0, 0.0],
                    [1.0, 1.0],
                    [3.0, 1.0],
                    [2.0, 1.0],
                ],
                dtype=np.float64,
            )
            bars = [(0, 1), (1, 2), (0, 3), (3, 1), (1, 5), (5, 4), (4, 2), (1, 4), (3, 5)]
            n_nodes = len(coords)
            K = np.zeros((2 * n_nodes, 2 * n_nodes), dtype=np.float64)
            src, dst, e_attr = [], [], []
            for i, j in bars:
                dx = coords[j] - coords[i]
                L = np.linalg.norm(dx)
                c, s = dx[0] / L, dx[1] / L
                k_loc = (ea / L) * np.array(
                    [
                        [c * c, c * s, -c * c, -c * s],
                        [c * s, s * s, -c * s, -s * s],
                        [-c * c, -c * s, c * c, c * s],
                        [-c * s, -s * s, c * s, s * s],
                    ]
                )
                dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
                for a_idx, da in enumerate(dofs):
                    for b_idx, db in enumerate(dofs):
                        K[da, db] += k_loc[a_idx, b_idx]
                src.extend([i, j])
                dst.extend([j, i])
                e_attr.append([dx[0], dx[1], L])
                e_attr.append([-dx[0], -dx[1], L])

            edge_index = torch.tensor([src, dst], dtype=torch.long)
            edge_attr_t = torch.tensor(e_attr, dtype=torch.float32)

            # Pin node 0 (ux, uy) and roller node 2 (uy)
            fixed = {0, 1, 5}
            free = [d for d in range(2 * n_nodes) if d not in fixed]
            K_ff = K[np.ix_(free, free)]

            graphs = []
            for load_y in [-1.0, -2.0, -3.0, -4.0]:
                f = np.zeros(2 * n_nodes, dtype=np.float64)
                f[3] = load_y  # vertical load at bottom center node 1
                u_free = np.linalg.solve(K_ff, f[free])
                u = np.zeros(2 * n_nodes, dtype=np.float64)
                u[free] = u_free
                ux = u[0::2]
                uy = u[1::2]
                sig = np.sqrt(ux ** 2 + uy ** 2) * (ea / 10.0)
                f_feat = np.zeros((n_nodes, 1), dtype=np.float32)
                f_feat[1, 0] = load_y
                node_feat = torch.cat([torch.from_numpy(coords.astype(np.float32)), torch.from_numpy(f_feat)], dim=-1)
                y = torch.from_numpy(np.stack([ux, uy, sig], axis=-1).astype(np.float32))
                graphs.append({"node_feat": node_feat, "edge_index": edge_index, "edge_attr": edge_attr_t, "y": y})
            return graphs

        super().__init__(spec, graph_generator_fn=graph_gen)
