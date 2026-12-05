"""Closed-form float64 verification of vectorized autodiff operators."""

from __future__ import annotations

import torch

from sciml_nexus.core import autodiff as ad


def test_grad_and_partial_closed_form_float64():
    torch.manual_seed(0)
    x = torch.randn(32, 3, dtype=torch.float64, requires_grad=True)
    x0, x1, x2 = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = torch.sin(2.0 * x0) * torch.exp(0.5 * x1) + 3.0 * (x2 ** 3)

    g = ad.grad(y, x)
    expected = torch.cat(
        [
            2.0 * torch.cos(2.0 * x0) * torch.exp(0.5 * x1),
            0.5 * torch.sin(2.0 * x0) * torch.exp(0.5 * x1),
            9.0 * (x2 ** 2),
        ],
        dim=-1,
    )
    assert torch.allclose(g, expected, atol=1e-10, rtol=1e-10)
    assert torch.allclose(ad.partial(y, x, dim=0), expected[:, 0:1], atol=1e-10)


def test_higher_order_derivatives_float64():
    x = torch.linspace(-1.0, 1.0, 25, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    y = torch.sin(1.7 * x) + 0.25 * (x ** 4)

    d2 = ad.second_partial(y, x, 0, 0)
    d3 = ad.nth_partial(y, x, dim=0, order=3)
    d4 = ad.nth_partial(y, x, dim=0, order=4)

    exp_d2 = -(1.7 ** 2) * torch.sin(1.7 * x) + 3.0 * (x ** 2)
    exp_d3 = -(1.7 ** 3) * torch.cos(1.7 * x) + 6.0 * x
    exp_d4 = (1.7 ** 4) * torch.sin(1.7 * x) + 6.0

    assert torch.allclose(d2, exp_d2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(d3, exp_d3, atol=1e-5, rtol=1e-5)
    assert torch.allclose(d4, exp_d4, atol=1e-5, rtol=1e-5)


def test_jacobian_hessian_laplacian_div_curl_float64():
    torch.manual_seed(1)
    x = torch.randn(16, 3, dtype=torch.float64, requires_grad=True)
    u0 = torch.exp(x[:, 0:1]) * torch.sin(x[:, 1:2])
    u1 = (x[:, 1:2] ** 2) * x[:, 2:3]
    u2 = torch.cos(x[:, 0:1] + x[:, 2:3])
    vec = torch.cat([u0, u1, u2], dim=-1)

    jac = ad.jacobian(vec, x)
    assert jac.shape == (16, 3, 3)
    # Check div == trace(jac)
    div_val = ad.div(vec, x)
    trace_jac = (jac[:, 0, 0] + jac[:, 1, 1] + jac[:, 2, 2]).unsqueeze(-1)
    assert torch.allclose(div_val, trace_jac, atol=1e-10, rtol=1e-10)

    # Check Hessian & Laplacian on u0 = exp(x0)*sin(x1) -> d^2 u0/dx0^2 + d^2 u0/dx1^2 = 0
    hess = ad.hessian(vec, x, component=0)
    assert hess.shape == (16, 3, 3)
    lap_xy = ad.laplacian(vec, x, dims=[0, 1], component=0)
    assert torch.allclose(lap_xy, torch.zeros_like(lap_xy), atol=1e-10)

    # Check 3D curl: curl(grad(phi)) == 0
    phi = torch.sin(x[:, 0:1]) * torch.cos(x[:, 1:2]) * torch.exp(0.3 * x[:, 2:3])
    grad_phi = ad.grad(phi, x)
    curl_grad = ad.curl(grad_phi, x)
    assert curl_grad.shape == (16, 3)
    assert torch.allclose(curl_grad, torch.zeros_like(curl_grad), atol=1e-10)

    # Check 2D scalar curl
    x2 = x[:, :2].detach().clone().requires_grad_(True)
    v2 = torch.cat([-x2[:, 1:2], x2[:, 0:1]], dim=-1)
    c2 = ad.curl(v2, x2)
    assert torch.allclose(c2, torch.full_like(c2, 2.0), atol=1e-10)
