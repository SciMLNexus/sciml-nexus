"""Physics-Informed Kolmogorov-Arnold Network (PI-KAN) using smooth Chebyshev basis."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sciml_nexus.architectures.base import BaseBackbone
from sciml_nexus.core.losses import aggregate_losses, reduce_residuals


class ChebyKANLayer(nn.Module):
    """Smooth Chebyshev KAN layer: base SiLU linear + Chebyshev polynomial expansion over tanh(x)."""

    def __init__(self, in_dim: int, out_dim: int, degree: int = 4):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.degree = degree
        self.base_weight = nn.Parameter(torch.randn(out_dim, in_dim) * (1.0 / (in_dim ** 0.5)))
        self.cheby_coeffs = nn.Parameter(
            torch.randn(out_dim, in_dim, degree + 1) * (1.0 / (in_dim * (degree + 1)) ** 0.5)
        )
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: Tensor) -> Tensor:
        base = F.linear(F.silu(x), self.base_weight, self.bias)
        z = torch.tanh(x)
        # Build Chebyshev polynomials T_0..T_degree without in-place ops
        polys = [torch.ones_like(z)]
        if self.degree >= 1:
            polys.append(z)
        for _ in range(2, self.degree + 1):
            polys.append(2.0 * z * polys[-1] - polys[-2])
        basis = torch.stack(polys, dim=-1)  # (N, in_dim, degree+1)
        cheb = torch.einsum("nik,oik->no", basis, self.cheby_coeffs)
        return base + cheb


class PIKANBackbone(BaseBackbone):
    """Physics-Informed KAN backbone supporting higher-order autodiff and L-BFGS."""

    backbone_name = "pikan"

    def __init__(
        self,
        spec: Any,
        hidden_dim: int = 24,
        depth: int = 2,
        degree: int = 4,
    ):
        super().__init__(spec)
        self.in_scaler = spec.scaling
        in_dim = len(spec.coord_keys)
        out_dim = spec.output_dim

        layers: list[nn.Module] = [ChebyKANLayer(in_dim, hidden_dim, degree=degree)]
        for _ in range(depth - 1):
            layers.append(ChebyKANLayer(hidden_dim, hidden_dim, degree=degree))
        layers.append(ChebyKANLayer(hidden_dim, out_dim, degree=degree))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: Tensor) -> Tensor:
        h = self.in_scaler.encode(x)
        for layer in self.layers:
            h = layer(h)
        return h

    def sample_export_input(self) -> Tensor:
        keys = self.spec.coord_keys
        mids = [0.5 * (self.spec.bounds[k][0] + self.spec.bounds[k][1]) for k in keys]
        return torch.tensor([mids] * 4, dtype=torch.float32)

    def compute_loss(self, problem: Any, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        x_colloc = batch["x_colloc"].detach().clone().requires_grad_(True)
        res_dict = problem.residuals(self.forward, x_colloc)
        terms = reduce_residuals(res_dict)

        if "x_bc" in batch and batch["x_bc"].numel() > 0:
            x_bc = batch["x_bc"].detach().clone().requires_grad_(True)
            terms["bc"] = problem.bc_loss(self.forward, x_bc)

        if "x_ic" in batch and batch["x_ic"].numel() > 0 and "t" in self.spec.coord_keys:
            x_ic = batch["x_ic"].detach().clone().requires_grad_(True)
            terms["ic"] = problem.ic_loss(self.forward, x_ic)

        shared = list(self.parameters()) if len(terms) >= 3 else None
        return aggregate_losses(terms, adaptive=(len(terms) >= 3), shared_params=shared)
