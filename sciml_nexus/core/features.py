"""Coordinate feature encodings (Random Fourier Features and periodic embeddings)."""

from __future__ import annotations

import math
import torch
from torch import Tensor, nn


class RandomFourierFeatures(nn.Module):
    """Fixed Gaussian Random Fourier Features: [cos(2*pi*B*x), sin(2*pi*B*x)]."""

    B: Tensor
    _B_scaled: Tensor

    def __init__(self, in_dim: int, num_features: int = 32, sigma: float = 1.0, seed: int = 42):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        B = torch.randn(in_dim, num_features, generator=gen, dtype=torch.float32) * sigma
        self.register_buffer("B", B)
        self.register_buffer("_B_scaled", 2.0 * math.pi * B, persistent=False)
        self.in_dim = in_dim
        self.out_dim = 2 * num_features

    def forward(self, x: Tensor) -> Tensor:
        if x.dtype == torch.float32 and x.device == self._B_scaled.device:
            proj = x @ self._B_scaled
        else:
            B = self.B.to(dtype=x.dtype, device=x.device)
            proj = 2.0 * math.pi * (x @ B)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class PeriodicEmbedding(nn.Module):
    """Exact periodic embedding [cos(2*pi*x/P), sin(2*pi*x/P)] for selected coordinate dims."""

    periods: Tensor

    def __init__(self, in_dim: int, periods: dict[int, float]):
        super().__init__()
        self.in_dim = in_dim
        self.dims = sorted(periods.keys())
        p_vals = [float(periods[d]) for d in self.dims]
        self.register_buffer("periods", torch.tensor(p_vals, dtype=torch.float32))
        self.non_periodic = [d for d in range(in_dim) if d not in self.dims]
        self.out_dim = len(self.non_periodic) + 2 * len(self.dims)

    def forward(self, x: Tensor) -> Tensor:
        parts = []
        if self.non_periodic:
            parts.append(x[:, self.non_periodic])
        if self.dims:
            p = self.periods.to(dtype=x.dtype, device=x.device)
            ang = 2.0 * math.pi * x[:, self.dims] / p
            parts.extend([torch.cos(ang), torch.sin(ang)])
        return torch.cat(parts, dim=-1)


class CoordinateEncoder(nn.Module):
    """Optional feature expansion; pure identity when fourier_features=False."""

    def __init__(
        self,
        in_dim: int,
        fourier_features: bool = False,
        num_features: int = 32,
        sigma: float = 1.0,
        seed: int = 42,
    ):
        super().__init__()
        self.fourier_features = fourier_features
        self.rff: RandomFourierFeatures | None
        if fourier_features:
            self.rff = RandomFourierFeatures(in_dim, num_features=num_features, sigma=sigma, seed=seed)
            self.out_dim = in_dim + self.rff.out_dim
        else:
            self.rff = None
            self.out_dim = in_dim

    def forward(self, x: Tensor) -> Tensor:
        if self.rff is None:
            return x
        return torch.cat([x, self.rff(x)], dim=-1)
