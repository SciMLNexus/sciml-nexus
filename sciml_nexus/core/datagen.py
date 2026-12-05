"""Deterministic offline numerical & mesh data generators (no external downloads)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from scipy.integrate import solve_ivp
from torch import Tensor


def solve_ode_rk4(
    rhs_fn: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    t_eval: np.ndarray,
) -> np.ndarray:
    """Fixed-step classic RK4 integrator returning shape (len(t_eval), state_dim)."""
    y0_arr = np.asarray(y0, dtype=np.float64)
    out = np.zeros((len(t_eval), len(y0_arr)), dtype=np.float64)
    out[0] = y0_arr
    y = y0_arr.copy()
    for i in range(len(t_eval) - 1):
        t = float(t_eval[i])
        dt = float(t_eval[i + 1] - t_eval[i])
        k1 = np.asarray(rhs_fn(t, y), dtype=np.float64)
        k2 = np.asarray(rhs_fn(t + 0.5 * dt, y + 0.5 * dt * k1), dtype=np.float64)
        k3 = np.asarray(rhs_fn(t + 0.5 * dt, y + 0.5 * dt * k2), dtype=np.float64)
        k4 = np.asarray(rhs_fn(t + dt, y + dt * k3), dtype=np.float64)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[i + 1] = y
    return out


def solve_ode_stiff(
    rhs_fn: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    t_eval: np.ndarray,
    method: str = "Radau",
) -> np.ndarray:
    """Implicit stiff ODE solver wrapper around scipy.integrate.solve_ivp."""
    sol = solve_ivp(
        rhs_fn,
        (float(t_eval[0]), float(t_eval[-1])),
        np.asarray(y0, dtype=np.float64),
        method=method,
        t_eval=t_eval,
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"Stiff ODE integration failed: {sol.message}")
    return sol.y.T


def solve_poisson_2d_fd(
    k_field: np.ndarray,
    rhs_field: np.ndarray,
    dx: float,
    dy: float,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> np.ndarray:
    """Solve -div(k grad p) = rhs on a 2D uniform grid with zero Dirichlet BCs via sparse direct solve."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    nx, ny = k_field.shape
    ix_n, iy_n = nx - 2, ny - 2
    n_int = ix_n * iy_n
    if n_int <= 0:
        return np.zeros((nx, ny), dtype=np.float64)

    kx_p = 0.5 * (k_field[1:-1, 1:-1] + k_field[2:, 1:-1]) / (dx * dx)
    kx_m = 0.5 * (k_field[1:-1, 1:-1] + k_field[:-2, 1:-1]) / (dx * dx)
    ky_p = 0.5 * (k_field[1:-1, 1:-1] + k_field[1:-1, 2:]) / (dy * dy)
    ky_m = 0.5 * (k_field[1:-1, 1:-1] + k_field[1:-1, :-2]) / (dy * dy)
    diag = (kx_p + kx_m + ky_p + ky_m).ravel()

    rows, cols, vals = [np.arange(n_int)], [np.arange(n_int)], [diag]
    idx = np.arange(n_int).reshape(ix_n, iy_n)

    # +x neighbor
    r = idx[:-1, :].ravel()
    c = idx[1:, :].ravel()
    rows.append(r); cols.append(c); vals.append(-kx_p[:-1, :].ravel())
    # -x neighbor
    r = idx[1:, :].ravel()
    c = idx[:-1, :].ravel()
    rows.append(r); cols.append(c); vals.append(-kx_m[1:, :].ravel())
    # +y neighbor
    r = idx[:, :-1].ravel()
    c = idx[:, 1:].ravel()
    rows.append(r); cols.append(c); vals.append(-ky_p[:, :-1].ravel())
    # -y neighbor
    r = idx[:, 1:].ravel()
    c = idx[:, :-1].ravel()
    rows.append(r); cols.append(c); vals.append(-ky_m[:, 1:].ravel())

    A = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_int, n_int),
    ).tocsc()
    b = rhs_field[1:-1, 1:-1].ravel()
    p = np.zeros((nx, ny), dtype=np.float64)
    p[1:-1, 1:-1] = spsolve(A, b).reshape(ix_n, iy_n)
    return p


def solve_heat_1d_fd(
    u0: np.ndarray,
    alpha: float,
    dx: float,
    dt: float,
    steps: int,
    bc_left: float = 0.0,
    bc_right: float = 0.0,
) -> np.ndarray:
    """Crank-Nicolson / sub-stepped explicit 1D heat solver with Dirichlet BCs."""
    u = np.asarray(u0, dtype=np.float64).copy()
    sub = max(1, int(np.ceil(4.0 * alpha * dt / (dx * dx))))
    dt_sub = dt / sub
    r = alpha * dt_sub / (dx * dx)
    for _ in range(steps * sub):
        u_next = u.copy()
        u_next[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        u_next[0] = bc_left
        u_next[-1] = bc_right
        u = u_next
    return u


def build_grid_graph(nx: int, ny: int, lx: float = 1.0, ly: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
    """Build a 2D regular grid graph: returns (pos [N, 2], edge_index [2, E], edge_attr [E, 3])."""
    xs = np.linspace(0.0, lx, nx, dtype=np.float32)
    ys = np.linspace(0.0, ly, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pos = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    src, dst = [], []
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    v = ni * ny + nj
                    src.append(u)
                    dst.append(v)

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    pos_t = torch.from_numpy(pos)
    rel = pos_t[edge_index[1]] - pos_t[edge_index[0]]
    dist = torch.norm(rel, dim=-1, keepdim=True)
    edge_attr = torch.cat([rel, dist], dim=-1)
    return pos_t, edge_index, edge_attr
