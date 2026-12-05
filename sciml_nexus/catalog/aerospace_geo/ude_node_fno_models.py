"""Aerospace, orbital, and geophysical UDE, Neural ODE, and FNO models (092, 094, 095, 098, 100-102)."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.core.datagen import solve_ode_rk4
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t12_ode_ude import MechanisticODEProblem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem


@register_problem("092")
class J2DragClosure(MechanisticODEProblem):
    """092: 6D orbital state (r, v) with known J2 gravity + learned atmospheric drag closure."""

    def __init__(self, spec: ProblemSpec):
        mu = float(spec.params["mu_g"].value)
        j2 = float(spec.params["J2"].value)
        c_drag = float(spec.params["c_drag"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            rx, ry, rz, vx, vy, vz = (
                y[:, 0:1], y[:, 1:2], y[:, 2:3], y[:, 3:4], y[:, 4:5], y[:, 5:6]
            )
            r2 = torch.clamp(rx ** 2 + ry ** 2 + rz ** 2, min=0.25)
            r5 = r2 ** 2.5
            r3 = r2 ** 1.5
            j2_fac = 1.5 * j2 / r5
            z2_r2 = 5.0 * (rz ** 2) / r2
            ax = -mu * rx / r3 + j2_fac * rx * (z2_r2 - 1.0)
            ay = -mu * ry / r3 + j2_fac * ry * (z2_r2 - 1.0)
            az = -mu * rz / r3 + j2_fac * rz * (z2_r2 - 3.0)
            return torch.cat([vx, vy, vz, ax, ay, az], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            vx, vy, vz = y[:, 3:4], y[:, 4:5], y[:, 5:6]
            speed = torch.sqrt(vx ** 2 + vy ** 2 + vz ** 2 + 1e-6)
            drag = -c_drag * speed * torch.cat([vx, vy, vz], dim=-1)
            return known_rhs(t, y) + torch.cat([torch.zeros_like(drag), drag], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[1.0, 0.0, 0.1, 0.0, 1.0, 0.0])


@register_problem("094")
class ReentryHeatingDeceleration(MechanisticODEProblem):
    """094: Re-entry Allen-Eggers deceleration & heating UDE (v, h, q_dot)."""

    def __init__(self, spec: ProblemSpec):
        beta_b = float(spec.params["beta_b"].value)
        h_scale = float(spec.params["H_scale"].value)
        gamma_flight = 0.25

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            v, _h, _q = y[:, 0:1], y[:, 1:2], y[:, 2:3]
            dh = -v * math.sin(gamma_flight)
            return torch.cat([torch.zeros_like(v), dh, torch.zeros_like(v)], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            v, h = y[:, 0:1].clamp(min=0.0), y[:, 1:2].clamp(min=0.0, max=10.0)
            rho = torch.exp(-h / h_scale)
            dv = -0.5 * rho * (v ** 2) / beta_b
            dq = 0.05 * torch.sqrt(rho + 1e-6) * (v ** 2) - 0.2 * y[:, 2:3]
            return known_rhs(t, y) + torch.cat([dv, torch.zeros_like(v), dq], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[2.0, 4.0, 0.0])


@register_problem("095")
class RigidBodyAttitudeEuler(MechanisticODEProblem):
    """095: Torque-free rigid-body attitude Euler equations Neural ODE."""

    def __init__(self, spec: ProblemSpec):
        i1 = float(spec.params["I1"].value)
        i2 = float(spec.params["I2"].value)
        i3 = float(spec.params["I3"].value)

        def rhs(_t: Tensor, y: Tensor) -> Tensor:
            w1, w2, w3 = y[:, 0:1], y[:, 1:2], y[:, 2:3]
            dw1 = ((i2 - i3) / i1) * w2 * w3
            dw2 = ((i3 - i1) / i2) * w3 * w1
            dw3 = ((i1 - i2) / i3) * w1 * w2
            return torch.cat([dw1, dw2, dw3], dim=-1)

        super().__init__(spec, rhs_torch_fn=rhs, y0_default=[1.0, 0.5, 0.3])


@register_problem("098")
class SeismicVelocityInversion(OperatorDatasetProblem):
    """098: 2D acoustic seismic wavefield generator for FNO2D."""

    def __init__(self, spec: ProblemSpec):
        f_peak = float(spec.params["f_peak"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 20
            dx = 1.0 / (n - 1)
            xs = np.linspace(0.0, 1.0, n)
            gx, gz = np.meshgrid(xs, xs, indexing="ij")
            dt = 0.01
            bc_win = np.sin(math.pi * gx) * np.sin(math.pi * gz)
            x_list, y_list = [], []
            for _ in range(8):
                z_if = rng.uniform(0.35, 0.65)
                v_mod = np.where(gz < z_if, 1.5, 2.5)
                u_prev = bc_win * np.exp(-50.0 * ((gx - 0.5) ** 2 + (gz - 0.2) ** 2)) * math.cos(0.1 * f_peak)
                u_curr = u_prev.copy()
                for _ in range(6):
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
                        + (dt ** 2) * (v_mod[1:-1, 1:-1] ** 2) * lap
                    )
                    u_prev, u_curr = u_curr, u_next
                x_list.append(np.stack([v_mod, gx, gz], axis=0).astype(np.float32))
                y_list.append(u_curr[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            u = batch["y"][:, 0]
            ok = float((u[:, 0, :].abs().mean() + u[:, -1, :].abs().mean() + u[:, :, 0].abs().mean() + u[:, :, -1].abs().mean()).item())
            bad = float((u[:, 0, :] + 1.5).abs().mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("100")
class Lorenz63Closure(MechanisticODEProblem):
    """100: Short-horizon Lorenz-63 chaotic system UDE with learned nonlinear coupling."""

    def __init__(self, spec: ProblemSpec):
        sigma = float(spec.params["sigma"].value)
        rho = float(spec.params["rho"].value)
        beta = float(spec.params["beta"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            xx, yy, zz = y[:, 0:1], y[:, 1:2], y[:, 2:3]
            return torch.cat([sigma * (yy - xx), rho * xx - yy, -beta * zz], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            xx, yy, zz = y[:, 0:1], y[:, 1:2], y[:, 2:3]
            return known_rhs(t, y) + torch.cat([torch.zeros_like(xx), -xx * zz, xx * yy], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[1.0, 1.0, 1.0])


@register_problem("101")
class Lorenz96Parameterization(OperatorDatasetProblem):
    """101: 1D periodic Lorenz-96 short-horizon RK4 generator for FNO1D."""

    def __init__(self, spec: ProblemSpec):
        F_forc = float(spec.params["F_forc"].value)
        dt = float(spec.params["dt"].value)

        def l96_rhs(_t: float, x: np.ndarray) -> np.ndarray:
            return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F_forc

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 32
            xs = np.linspace(0.0, 1.0, n, endpoint=False)
            t_eval = np.linspace(0.0, dt, 6)
            x_list, y_list = [], []
            for _ in range(10):
                x0 = F_forc * 0.5 + rng.normal(0.0, 0.5, size=n)
                traj = solve_ode_rk4(l96_rhs, x0, t_eval)
                x_list.append(np.stack([x0, xs], axis=0).astype(np.float32))
                y_list.append(traj[-1][None, :].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Short-horizon trajectory stays bounded within physical attractor radius
            y = batch["y"]
            ok = float(torch.clamp(y.abs() - 25.0, min=0.0).mean().item())
            bad = float(torch.clamp((y.abs() + 40.0) - 25.0, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("102")
class BarotropicVorticityJet(OperatorDatasetProblem):
    """102: 2D beta-plane barotropic vorticity jet pseudo-spectral generator for FNO2D."""

    def __init__(self, spec: ProblemSpec):
        beta_r = float(spec.params["beta_rossby"].value)
        nu = float(spec.params["nu"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 20
            xs = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
            gx, gy = np.meshgrid(xs, xs, indexing="ij")
            kx = np.fft.fftfreq(n, d=1.0 / n)
            ky = np.fft.rfftfreq(n, d=1.0 / n)
            kx_g, ky_g = np.meshgrid(kx, ky, indexing="ij")
            k2 = kx_g ** 2 + ky_g ** 2
            k2_safe = np.where(k2 == 0, 1.0, k2)
            dt = 0.02

            x_list, y_list = [], []
            for _ in range(8):
                zeta = np.sin(2.0 * gy) + rng.normal(0.0, 0.3) * np.cos(gx + gy)
                zeta -= zeta.mean()
                z0 = zeta.copy()
                for _ in range(5):
                    z_hat = np.fft.rfft2(zeta)
                    psi_hat = -z_hat / k2_safe
                    psi_hat[0, 0] = 0.0
                    u = np.fft.irfft2(-1j * ky_g * psi_hat, s=(n, n))
                    v = np.fft.irfft2(1j * kx_g * psi_hat, s=(n, n))
                    zx = np.fft.irfft2(1j * kx_g * z_hat, s=(n, n))
                    zy = np.fft.irfft2(1j * ky_g * z_hat, s=(n, n))
                    rhs_hat = np.fft.rfft2(-(u * zx + v * zy) - beta_r * v)
                    z_hat = (z_hat + dt * rhs_hat) / (1.0 + dt * nu * k2)
                    zeta = np.fft.irfft2(z_hat, s=(n, n))
                x_list.append(np.stack([z0, gx, gy], axis=0).astype(np.float32))
                y_list.append(zeta[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Zero domain-mean vorticity conservation on periodic beta-plane
            z = batch["y"][:, 0]
            ok = float(torch.abs(z.mean()).item())
            bad = float(torch.abs((z + 2.5).mean()).item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)
