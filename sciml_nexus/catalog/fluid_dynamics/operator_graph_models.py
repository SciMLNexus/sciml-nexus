"""Fluid dynamics FNO, DeepONet, MeshGraphNet, and Transolver models (008-011, 015)."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.core.datagen import build_grid_graph, solve_poisson_2d_fd
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t13_meshgraph import MeshGraphProblem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem


@register_problem("008")
class DarcyFlow2D(OperatorDatasetProblem):
    """008: 2D Darcy flow -div(k(x,y) grad p) = f using offline 2D FD solver."""

    def __init__(self, spec: ProblemSpec):
        f_src = float(spec.params["f_src"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 24
            dx = 1.0 / (n - 1)
            xs = np.linspace(0.0, 1.0, n)
            ys = np.linspace(0.0, 1.0, n)
            gx, gy = np.meshgrid(xs, ys, indexing="ij")
            rhs = np.full((n, n), f_src, dtype=np.float64)

            x_list, y_list = [], []
            for _ in range(8):
                a1, a2 = rng.uniform(0.5, 2.0, size=2)
                k_field = np.exp(0.5 * np.sin(math.pi * a1 * gx) * np.cos(math.pi * a2 * gy))
                p_field = solve_poisson_2d_fd(k_field, rhs, dx, dx, max_iter=350)
                x_in = np.stack([k_field, gx, gy], axis=0).astype(np.float32)
                x_list.append(x_in)
                y_list.append(p_field[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Verify boundary p=0 and interior PDE residual -div(k grad p) = f_src
            k = batch["x"][0, 0].double().numpy()
            p = batch["y"][0, 0].double().numpy()
            n = p.shape[0]
            dx = 1.0 / (n - 1)

            def fd_res(p_arr: np.ndarray) -> float:
                kx_p = 0.5 * (k[1:-1, 1:-1] + k[2:, 1:-1])
                kx_m = 0.5 * (k[1:-1, 1:-1] + k[:-2, 1:-1])
                ky_p = 0.5 * (k[1:-1, 1:-1] + k[1:-1, 2:])
                ky_m = 0.5 * (k[1:-1, 1:-1] + k[1:-1, :-2])
                div_flux = (
                    kx_p * (p_arr[2:, 1:-1] - p_arr[1:-1, 1:-1])
                    - kx_m * (p_arr[1:-1, 1:-1] - p_arr[:-2, 1:-1])
                    + ky_p * (p_arr[1:-1, 2:] - p_arr[1:-1, 1:-1])
                    - ky_m * (p_arr[1:-1, 1:-1] - p_arr[1:-1, :-2])
                ) / (dx * dx)
                return float(np.mean(np.abs(-div_flux - f_src)))

            return fd_res(p), fd_res(p * 3.0 + 1.0)

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("009")
class KolmogorovTurbulence2D(OperatorDatasetProblem):
    """009: 2D Kolmogorov vorticity short-horizon pseudo-spectral generator."""

    def __init__(self, spec: ProblemSpec):
        nu = float(spec.params["nu"].value)
        k_f = float(spec.params["k_f"].value)
        dt = float(spec.params["dt"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 24
            xs = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
            gx, gy = np.meshgrid(xs, xs, indexing="ij")
            kx = np.fft.fftfreq(n, d=1.0 / n)
            ky = np.fft.rfftfreq(n, d=1.0 / n)
            kx_g, ky_g = np.meshgrid(kx, ky, indexing="ij")
            k2 = kx_g ** 2 + ky_g ** 2
            k2_safe = np.where(k2 == 0, 1.0, k2)
            forcing = k_f * np.cos(k_f * gy)
            f_hat = np.fft.rfft2(forcing)

            x_list, y_list = [], []
            n_steps = 5
            h_dt = dt / n_steps
            for _ in range(8):
                w = (
                    rng.normal(0, 0.5) * np.sin(gx + gy)
                    + rng.normal(0, 0.5) * np.cos(2 * gx - gy)
                )
                w -= w.mean()
                w0 = w.copy()
                for _ in range(n_steps):
                    w_hat = np.fft.rfft2(w)
                    psi_hat = w_hat / k2_safe
                    psi_hat[0, 0] = 0.0
                    u = np.fft.irfft2(1j * ky_g * psi_hat, s=(n, n))
                    v = np.fft.irfft2(-1j * kx_g * psi_hat, s=(n, n))
                    wx = np.fft.irfft2(1j * kx_g * w_hat, s=(n, n))
                    wy = np.fft.irfft2(1j * ky_g * w_hat, s=(n, n))
                    adv_hat = np.fft.rfft2(u * wx + v * wy)
                    w_hat = (w_hat + h_dt * (-adv_hat + f_hat)) / (1.0 + h_dt * nu * k2)
                    w = np.fft.irfft2(w_hat, s=(n, n))
                x_in = np.stack([w0, gx, gy], axis=0).astype(np.float32)
                x_list.append(x_in)
                y_list.append(w[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Periodic vorticity zero-mean conservation
            w_t = batch["y"][:, 0]
            ok = float(torch.abs(w_t.mean()).item())
            bad = float(torch.abs((w_t + 2.5).mean()).item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("010")
class PoiseuilleWomersleyFlow(OperatorDatasetProblem):
    """010: Pulsatile pipe flow DeepONet mapping pressure-gradient waveform -> u(r, t)."""

    def __init__(self, spec: ProblemSpec):
        nu = float(spec.params["nu"].value)
        R = float(spec.params["R"].value)
        omega = float(spec.params["omega"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n_sensors = 16
            t_sens = np.linspace(0.0, 1.0, n_sensors)
            r_pts = np.linspace(0.0, R, 8)
            t_pts = np.linspace(0.0, 1.0, 4)
            gr, gt = np.meshgrid(r_pts, t_pts, indexing="ij")
            trunk_pts = np.stack([gr.ravel(), gt.ravel()], axis=-1).astype(np.float32)

            branches, ys = [], []
            for _ in range(12):
                p0 = rng.uniform(0.5, 2.0)
                p1 = rng.uniform(0.1, 0.8)
                dp_wave = p0 + p1 * np.cos(omega * t_sens)
                # Steady Poiseuille + damped first Womersley-like radial mode
                r_q, t_q = trunk_pts[:, 0:1], trunk_pts[:, 1:2]
                u_steady = (p0 / (4.0 * nu)) * (R ** 2 - r_q ** 2)
                u_osc = (p1 / (4.0 * nu)) * (R ** 2 - r_q ** 2) * np.cos(omega * t_q)
                branches.append(dp_wave.astype(np.float32))
                ys.append((u_steady + 0.5 * u_osc).astype(np.float32))

            trunk = torch.from_numpy(trunk_pts).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # No-slip boundary at r = R
            r_vals = batch["trunk"][0, :, 0]
            mask = r_vals >= (R - 1e-4)
            u_wall = batch["y"][:, mask, :]
            ok = float(torch.mean(torch.abs(u_wall)).item())
            bad = float(torch.mean(torch.abs(u_wall + 1.5)).item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("011")
class NACA0012SubsonicPressure(MeshGraphProblem):
    """011: NACA-0012 potential-flow pressure mesh with Bernoulli physics invariant."""

    def __init__(self, spec: ProblemSpec):
        u_inf = float(spec.params["U_inf"].value)

        def graph_gen(seed: int) -> list[dict[str, Tensor]]:
            pos, edge_index, edge_attr = build_grid_graph(6, 6, lx=2.0, ly=1.5)
            pos_shifted = pos + torch.tensor([-0.5, -0.75])
            graphs = []
            for aoa in [-0.08, 0.0, 0.08, 0.14]:
                x_c, y_c = pos_shifted[:, 0:1], pos_shifted[:, 1:2]
                r2 = (x_c - 0.3) ** 2 + y_c ** 2 + 0.25
                u = u_inf * (1.0 - 0.2 * (x_c - 0.3) / r2 + aoa * y_c / r2)
                v = u_inf * (0.15 * y_c / r2 + aoa * (1.0 - (x_c - 0.3) / r2))
                cp = 1.0 - (u ** 2 + v ** 2) / (u_inf ** 2)
                aoa_col = torch.full_like(x_c, aoa)
                node_feat = torch.cat([pos_shifted, aoa_col], dim=-1)
                y = torch.cat([cp, u, v], dim=-1)
                graphs.append({"node_feat": node_feat, "edge_index": edge_index, "edge_attr": edge_attr, "y": y})
            return graphs

        def phys_loss(pred: Tensor, _graph: dict[str, Tensor]) -> Tensor:
            cp, u, v = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
            return torch.mean((cp - (1.0 - (u ** 2 + v ** 2) / (u_inf ** 2))) ** 2)

        super().__init__(spec, graph_generator_fn=graph_gen, physics_loss_fn=phys_loss)


@register_problem("015")
class Aero3DPointCloud(OperatorDatasetProblem):
    """015 (Tier C reduced): 3D ellipsoid potential-flow surface Cp surrogate via Transolver."""

    def __init__(self, spec: ProblemSpec):
        u_inf = float(spec.params["U_inf"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n_pts = 48
            # Sample points on unit sphere/ellipsoid surface
            phi = rng.uniform(0.0, 2.0 * math.pi, size=n_pts)
            costh = rng.uniform(-1.0, 1.0, size=n_pts)
            sinth = np.sqrt(1.0 - costh ** 2)
            xs = 1.5 * sinth * np.cos(phi)
            ys = 0.8 * sinth * np.sin(phi)
            zs = 0.6 * costh

            x_list, y_list = [], []
            for aoa in np.linspace(-0.2, 0.2, 8):
                # Potential flow past sphere/ellipsoid: Cp = 1 - (9/4)*sin^2(theta_eff)
                u_dir = np.array([math.cos(aoa), 0.0, math.sin(aoa)])
                n_vec = np.stack([xs / 1.5, ys / 0.8, zs / 0.6], axis=-1)
                n_vec /= np.linalg.norm(n_vec, axis=-1, keepdims=True)
                cos_th = n_vec @ u_dir
                sin2_th = 1.0 - cos_th ** 2
                cp = 1.0 - 2.25 * (u_inf ** 2) * sin2_th
                aoa_col = np.full_like(xs, aoa)
                x_list.append(np.stack([xs, ys, zs, aoa_col], axis=-1).astype(np.float32))
                y_list.append(cp[:, None].astype(np.float32))

            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Potential flow Cp <= 1.0 everywhere (stagnation limit)
            cp = batch["y"]
            ok = float(torch.clamp(cp - 1.0, min=0.0).mean().item())
            bad = float(torch.clamp((cp + 2.0) - 1.0, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)
