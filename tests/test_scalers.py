"""Chain-rule scaler invariance and core feature/datagen tests."""

from __future__ import annotations

import numpy as np
import torch

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.datagen import solve_ode_rk4
from sciml_nexus.core.features import CoordinateEncoder
from sciml_nexus.core.scalers import AffineScaler, ScaledModelWrapper


def test_scaler_chain_rule_residual_invariance_float64():
    """Verify identical advection-diffusion PDE residuals before and after coordinate scaling."""
    bounds = {"x": (-2.0, 6.0), "t": (0.5, 2.5)}
    scaler = AffineScaler.from_bounds(bounds, ["x", "t"])

    c_vel = 1.5
    nu = 0.25

    def physical_fn(xt: torch.Tensor) -> torch.Tensor:
        x_phys, t_phys = xt[:, 0:1], xt[:, 1:2]
        return torch.sin(0.7 * x_phys) * torch.exp(-0.3 * t_phys) + 0.1 * (x_phys ** 2)

    def scaled_core_fn(xt_hat: torch.Tensor) -> torch.Tensor:
        return physical_fn(scaler.decode(xt_hat))

    wrapped = ScaledModelWrapper(scaled_core_fn, in_scaler=scaler)

    torch.manual_seed(7)
    x_phys = torch.rand(24, 2, dtype=torch.float64)
    x_phys[:, 0] = -2.0 + 8.0 * x_phys[:, 0]
    x_phys[:, 1] = 0.5 + 2.0 * x_phys[:, 1]
    x_phys = x_phys.requires_grad_(True)

    # 1. Direct physical residual
    u_dir = physical_fn(x_phys)
    res_dir = (
        ad.partial(u_dir, x_phys, dim=1)
        + c_vel * ad.partial(u_dir, x_phys, dim=0)
        - nu * ad.second_partial(u_dir, x_phys, dim1=0, dim2=0)
    )

    # 2. Wrapped model residual (encodes inside forward)
    u_wrap = wrapped(x_phys)
    res_wrap = (
        ad.partial(u_wrap, x_phys, dim=1)
        + c_vel * ad.partial(u_wrap, x_phys, dim=0)
        - nu * ad.second_partial(u_wrap, x_phys, dim1=0, dim2=0)
    )

    # 3. Explicit derivative computation in scaled coordinates + chain-rule rescaling
    x_hat = scaler.encode(x_phys.detach()).requires_grad_(True)
    u_hat = scaled_core_fn(x_hat)
    grad_hat = ad.grad(u_hat, x_hat)
    grad_phys = scaler.rescale_grad(grad_hat)
    d2_x_hat = ad.second_partial(u_hat, x_hat, dim1=0, dim2=0)
    d2_x_phys = scaler.rescale_nth_partial(d2_x_hat, dim=0, order=2)
    res_explicit = grad_phys[:, 1:2] + c_vel * grad_phys[:, 0:1] - nu * d2_x_phys

    assert torch.allclose(res_dir, res_wrap, atol=1e-10, rtol=1e-10)
    assert torch.allclose(res_dir, res_explicit, atol=1e-10, rtol=1e-10)


def test_coordinate_encoder_identity_vs_fourier():
    x = torch.randn(10, 3)
    enc_off = CoordinateEncoder(3, fourier_features=False)
    assert enc_off.out_dim == 3
    assert torch.equal(enc_off(x), x)

    enc_on = CoordinateEncoder(3, fourier_features=True, num_features=16)
    assert enc_on.out_dim == 3 + 32
    y = enc_on(x)
    assert y.shape == (10, 35)
    assert torch.isfinite(y).all()


def test_rk4_integrator_accuracy():
    t = np.linspace(0.0, 2.0, 201)
    y = solve_ode_rk4(lambda _t, state: -0.5 * state, np.array([2.0]), t)
    exact = 2.0 * np.exp(-0.5 * t)[:, None]
    assert np.max(np.abs(y - exact)) < 1e-8
