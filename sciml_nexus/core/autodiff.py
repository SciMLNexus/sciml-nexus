"""Vectorized PyTorch autodiff helpers with create_graph=True for higher-order PDEs."""

from __future__ import annotations

import torch
from torch import Tensor


def _ensure_2d_output(y: Tensor) -> Tensor:
    if y.ndim == 1:
        return y.unsqueeze(-1)
    return y


def grad(y: Tensor, x: Tensor, component: int | None = None) -> Tensor:
    """Compute dy/dx of shape (N, D) using create_graph=True.

    If y has shape (N, C) with C > 1, pass `component` to select y[:, component].
    """
    y2 = _ensure_2d_output(y)
    if component is not None:
        target = y2[:, component : component + 1]
    elif y2.shape[-1] == 1:
        target = y2
    else:
        raise ValueError(f"Expected scalar output or component index, got shape {y.shape}")

    if not target.requires_grad:
        return torch.zeros_like(x)

    (dy_dx,) = torch.autograd.grad(
        target,
        x,
        grad_outputs=torch.ones_like(target),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )
    if dy_dx is None:
        return torch.zeros_like(x)
    return dy_dx


def partial(y: Tensor, x: Tensor, dim: int, component: int = 0) -> Tensor:
    """Compute first partial derivative dy_component / dx_dim with shape (N, 1)."""
    return grad(y, x, component=component)[:, dim : dim + 1]


def second_partial(
    y: Tensor, x: Tensor, dim1: int, dim2: int, component: int = 0
) -> Tensor:
    """Compute second partial derivative d^2 y_component / (dx_dim1 dx_dim2) of shape (N, 1)."""
    first = partial(y, x, dim=dim1, component=component)
    if not first.requires_grad:
        return torch.zeros_like(first)
    (d2,) = torch.autograd.grad(
        first,
        x,
        grad_outputs=torch.ones_like(first),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )
    if d2 is None:
        return torch.zeros_like(first)
    return d2[:, dim2 : dim2 + 1]


def nth_partial(
    y: Tensor, x: Tensor, dim: int, order: int, component: int = 0
) -> Tensor:
    """Compute d^order y_component / dx_dim^order with shape (N, 1)."""
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    y2 = _ensure_2d_output(y)
    cur = y2[:, component : component + 1]
    for _ in range(order):
        if not cur.requires_grad:
            return torch.zeros_like(cur)
        (grads,) = torch.autograd.grad(
            cur,
            x,
            grad_outputs=torch.ones_like(cur),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )
        if grads is None:
            return torch.zeros_like(cur)
        cur = grads[:, dim : dim + 1]
    return cur


def jacobian(y: Tensor, x: Tensor) -> Tensor:
    """Compute batched Jacobian of shape (N, out_dim, in_dim). Loops only over out_dim."""
    y2 = _ensure_2d_output(y)
    out_dim = y2.shape[-1]
    cols = [grad(y2, x, component=c) for c in range(out_dim)]
    return torch.stack(cols, dim=1)


def hessian(y: Tensor, x: Tensor, component: int = 0) -> Tensor:
    """Compute batched Hessian of shape (N, in_dim, in_dim). Loops only over in_dim."""
    g = grad(y, x, component=component)
    in_dim = x.shape[-1]
    rows = []
    for i in range(in_dim):
        gi = g[:, i : i + 1]
        if not gi.requires_grad:
            rows.append(torch.zeros_like(x))
            continue
        (hi,) = torch.autograd.grad(
            gi,
            x,
            grad_outputs=torch.ones_like(gi),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )
        if hi is None:
            hi = torch.zeros_like(x)
        rows.append(hi)
    return torch.stack(rows, dim=1)


def laplacian(
    y: Tensor,
    x: Tensor,
    dims: list[int] | None = None,
    component: int = 0,
) -> Tensor:
    """Compute spatial Laplacian sum_{d in dims} d^2 y_component / dx_d^2 of shape (N, 1)."""
    if dims is None:
        dims = list(range(x.shape[-1]))
    g = grad(y, x, component=component)
    total = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
    for d in dims:
        gd = g[:, d : d + 1]
        if not gd.requires_grad:
            continue
        (d2,) = torch.autograd.grad(
            gd,
            x,
            grad_outputs=torch.ones_like(gd),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )
        if d2 is not None:
            total = total + d2[:, d : d + 1]
    return total


def div(vec: Tensor, x: Tensor, dims: list[int] | None = None) -> Tensor:
    """Compute divergence sum_k d(vec_k)/d(x_{dims[k]}) of shape (N, 1)."""
    if dims is None:
        dims = list(range(vec.shape[-1]))
    if len(dims) != vec.shape[-1]:
        raise ValueError(f"vec dim {vec.shape[-1]} != len(dims) {len(dims)}")
    total = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
    for k, d in enumerate(dims):
        total = total + partial(vec, x, dim=d, component=k)
    return total


def curl(vec: Tensor, x: Tensor, dims: list[int] | None = None) -> Tensor:
    """Compute 2D scalar curl (N, 1) or 3D vector curl (N, 3)."""
    if dims is None:
        dims = list(range(vec.shape[-1]))
    if len(dims) == 2 and vec.shape[-1] == 2:
        duy_dx = partial(vec, x, dim=dims[0], component=1)
        dux_dy = partial(vec, x, dim=dims[1], component=0)
        return duy_dx - dux_dy
    if len(dims) == 3 and vec.shape[-1] == 3:
        dx, dy, dz = dims
        cx = partial(vec, x, dim=dy, component=2) - partial(vec, x, dim=dz, component=1)
        cy = partial(vec, x, dim=dz, component=0) - partial(vec, x, dim=dx, component=2)
        cz = partial(vec, x, dim=dx, component=1) - partial(vec, x, dim=dy, component=0)
        return torch.cat([cx, cy, cz], dim=-1)
    raise ValueError(f"Unsupported curl dimensions: vec {vec.shape[-1]}, dims {dims}")
