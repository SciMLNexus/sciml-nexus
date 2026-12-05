"""Electromagnetics FNO, DeepONet, and Transolver models (049, 053, 054, 060)."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import spsolve
from torch import Tensor

from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem


@register_problem("049")
class PhotonicCrystalScattering(OperatorDatasetProblem):
    """049: 2D photonic crystal dielectric scattering (-Lap - k0^2*eps) E_z = f via FD solver."""

    def __init__(self, spec: ProblemSpec):
        k0 = float(spec.params["k_0"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 20
            dx = 1.0 / (n - 1)
            xs = np.linspace(0.0, 1.0, n)
            gx, gy = np.meshgrid(xs, xs, indexing="ij")
            ix_n = n - 2
            n_int = ix_n * ix_n
            idx = np.arange(n_int).reshape(ix_n, ix_n)

            x_list, y_list = [], []
            src_field = np.sin(math.pi * gx) * np.sin(math.pi * gy)
            for _ in range(8):
                cx, cy = rng.uniform(0.35, 0.65, size=2)
                eps_field = 1.0 + 1.5 * (((gx - cx) ** 2 + (gy - cy) ** 2) < 0.04)
                diag = (4.0 / (dx * dx)) - (k0 ** 2) * eps_field[1:-1, 1:-1].ravel()
                rows, cols, vals = [np.arange(n_int)], [np.arange(n_int)], [diag]
                off = -1.0 / (dx * dx)
                for a, b in [
                    (idx[:-1, :].ravel(), idx[1:, :].ravel()),
                    (idx[1:, :].ravel(), idx[:-1, :].ravel()),
                    (idx[:, :-1].ravel(), idx[:, 1:].ravel()),
                    (idx[:, 1:].ravel(), idx[:, :-1].ravel()),
                ]:
                    rows.append(a); cols.append(b); vals.append(np.full_like(a, off, dtype=np.float64))
                A = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_int, n_int)).tocsc()
                Ez = np.zeros((n, n), dtype=np.float64)
                Ez[1:-1, 1:-1] = spsolve(A, src_field[1:-1, 1:-1].ravel()).reshape(ix_n, ix_n)
                x_list.append(np.stack([eps_field, gx, gy], axis=0).astype(np.float32))
                y_list.append(Ez[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Verify boundary condition Ez = 0 on outer PEC boundary
            Ez = batch["y"][:, 0]
            ok = float((Ez[:, 0, :].abs().mean() + Ez[:, -1, :].abs().mean() + Ez[:, :, 0].abs().mean() + Ez[:, :, -1].abs().mean()).item())
            bad = float((Ez[:, 0, :] + 1.5).abs().mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("053")
class TelegrapherTransmissionLine(OperatorDatasetProblem):
    """053: DeepONet mapping input voltage pulse V_in(t) -> (V(x, t), I(x, t))."""

    def __init__(self, spec: ProblemSpec):
        L = float(spec.params["L"].value)
        C = float(spec.params["C"].value)
        R = float(spec.params["R"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            t_sens = np.linspace(0.0, 1.0, 16)
            xs = np.linspace(0.0, 1.0, 6)
            ts = np.linspace(0.0, 1.0, 5)
            gx, gt = np.meshgrid(xs, ts, indexing="ij")
            trunk_pts = np.stack([gx.ravel(), gt.ravel()], axis=-1).astype(np.float32)
            v_speed = 1.0 / math.sqrt(L * C)
            z_0 = math.sqrt(L / C)
            alpha_att = 0.5 * R / z_0

            branches, ys = [], []
            for _ in range(12):
                freq = rng.uniform(1.0, 3.0) * math.pi
                amp = rng.uniform(0.5, 1.5)
                v_pulse = amp * np.sin(freq * t_sens)
                tau = np.maximum(trunk_pts[:, 1:2] - trunk_pts[:, 0:1] / v_speed, 0.0)
                V = amp * np.exp(-alpha_att * trunk_pts[:, 0:1]) * np.sin(freq * tau)
                I = V / z_0
                branches.append(v_pulse.astype(np.float32))
                ys.append(np.concatenate([V, I], axis=-1).astype(np.float32))
            trunk = torch.from_numpy(trunk_pts).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Characteristic impedance ratio V / I == Z_0 for forward-propagating wave
            V = batch["y"][:, :, 0]
            I = batch["y"][:, :, 1]
            z_0 = math.sqrt(L / C)
            ok = float(torch.mean(torch.abs(V - z_0 * I)).item())
            bad = float(torch.mean(torch.abs(V - 5.0 * z_0 * I + 1.0)).item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("054")
class MetasurfaceScattering(OperatorDatasetProblem):
    """054 (Tier C reduced): 2D metasurface Born/Mie scatterer field via Transolver."""

    def __init__(self, spec: ProblemSpec):
        k0 = float(spec.params["k_0"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n_pts = 48
            xs = rng.uniform(-1.0, 1.0, size=n_pts)
            ys = rng.uniform(-1.0, 1.0, size=n_pts)
            r = np.sqrt(xs ** 2 + ys ** 2 + 0.1)
            x_list, y_list = [], []
            for eps_m in np.linspace(1.5, 4.0, 8):
                # Incident plane wave + first-Born cylindrical scattered wave
                scatt = (eps_m - 1.0) * 0.15 / np.sqrt(r)
                e_re = np.cos(k0 * xs) + scatt * np.cos(k0 * r)
                e_im = np.sin(k0 * xs) + scatt * np.sin(k0 * r)
                eps_col = np.full_like(xs, eps_m)
                x_list.append(np.stack([xs, ys, eps_col], axis=-1).astype(np.float32))
                y_list.append(np.stack([e_re, e_im], axis=-1).astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Field amplitude bounded & finite near passive scatterer
            amp = torch.sqrt(batch["y"][..., 0] ** 2 + batch["y"][..., 1] ** 2)
            ok = float(torch.clamp(amp - 3.0, min=0.0).mean().item())
            bad = float(torch.clamp((amp + 5.0) - 3.0, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("060")
class FiberPulseNLSE(OperatorDatasetProblem):
    """060: 1D optical fiber NLSE using split-step Fourier method (FNO1D)."""

    def __init__(self, spec: ProblemSpec):
        beta2 = float(spec.params["beta2"].value)
        gamma = float(spec.params["gamma"].value)
        z_prop = float(spec.params["z_prop"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 64
            t_grid = np.linspace(-5.0, 5.0, n, endpoint=False)
            dt = t_grid[1] - t_grid[0]
            omega = 2.0 * math.pi * np.fft.fftfreq(n, d=dt)
            n_steps = 16
            dz = z_prop / n_steps
            disp = np.exp(0.5j * beta2 * (omega ** 2) * dz)

            x_list, y_list = [], []
            for _ in range(10):
                amp = rng.uniform(0.6, 1.4)
                width = rng.uniform(0.8, 1.3)
                A0 = amp / np.cosh(t_grid / width)
                A = A0.astype(np.complex128)
                for _ in range(n_steps):
                    A = A * np.exp(1j * gamma * (np.abs(A) ** 2) * dz)
                    A = np.fft.ifft(np.fft.fft(A) * disp)
                x_list.append(np.stack([A0, t_grid / 5.0], axis=0).astype(np.float32))
                y_list.append(np.stack([A.real, A.imag], axis=0).astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Exact L2 pulse-energy conservation under split-step unitary NLSE propagation
            e_in = torch.sum(batch["x"][:, 0, :] ** 2, dim=-1)
            e_out = torch.sum(batch["y"][:, 0, :] ** 2 + batch["y"][:, 1, :] ** 2, dim=-1)
            ok = float(torch.mean(torch.abs(e_out - e_in) / (e_in + 1e-8)).item())
            bad = float(torch.mean(torch.abs(3.0 * e_out - e_in) / (e_in + 1e-8)).item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)
