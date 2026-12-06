"""Affine coordinate and field scalers with exact chain-rule derivative rescaling."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor, nn


class AffineScaler(nn.Module):
    """Affine mapping x_hat = (x - offset) / scale with exact chain-rule helpers."""

    offset: Tensor
    scale: Tensor
    _offset_f32: Tensor
    _scale_f32: Tensor

    def __init__(self, offset: Tensor | list[float], scale: Tensor | list[float]):
        super().__init__()
        off_t = torch.as_tensor(offset, dtype=torch.float64)
        scl_t = torch.as_tensor(scale, dtype=torch.float64)
        if torch.any(scl_t == 0):
            raise ValueError("Scale entries must be non-zero")
        self.register_buffer("offset", off_t)
        self.register_buffer("scale", scl_t)
        self.register_buffer("_offset_f32", off_t.to(torch.float32), persistent=False)
        self.register_buffer("_scale_f32", scl_t.to(torch.float32), persistent=False)

    @classmethod
    def from_bounds(cls, bounds: dict[str, tuple[float, float]], keys: list[str]) -> AffineScaler:
        """Build scaler mapping each [lo, hi] to [-1, 1]."""
        offsets = []
        scales = []
        for k in keys:
            lo, hi = bounds[k]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            offsets.append(mid)
            scales.append(half if half > 0 else 1.0)
        return cls(offsets, scales)

    def encode(self, x: Tensor) -> Tensor:
        """Map physical coordinates x -> scaled x_hat."""
        if x.dtype == torch.float32 and x.device == self._offset_f32.device:
            return (x - self._offset_f32) / self._scale_f32
        off = self.offset.to(dtype=x.dtype, device=x.device)
        scl = self.scale.to(dtype=x.dtype, device=x.device)
        return (x - off) / scl

    def decode(self, x_hat: Tensor) -> Tensor:
        """Map scaled coordinates x_hat -> physical x."""
        if x_hat.dtype == torch.float32 and x_hat.device == self._offset_f32.device:
            return x_hat * self._scale_f32 + self._offset_f32
        off = self.offset.to(dtype=x_hat.dtype, device=x_hat.device)
        scl = self.scale.to(dtype=x_hat.dtype, device=x_hat.device)
        return x_hat * scl + off

    def rescale_grad(self, grad_hat: Tensor, out_scale: Tensor | float = 1.0) -> Tensor:
        """Rescale df_hat/dx_hat -> df/dx = out_scale * (df_hat/dx_hat) / scale."""
        scl = self.scale.to(dtype=grad_hat.dtype, device=grad_hat.device)
        return (grad_hat / scl) * out_scale

    def rescale_hessian(self, hess_hat: Tensor, out_scale: Tensor | float = 1.0) -> Tensor:
        """Rescale d^2 f_hat / (dx_hat_i dx_hat_j) -> d^2 f / (dx_i dx_j)."""
        scl = self.scale.to(dtype=hess_hat.dtype, device=hess_hat.device)
        denom = scl.unsqueeze(-1) * scl.unsqueeze(-2)
        return (hess_hat / denom) * out_scale

    def rescale_nth_partial(
        self, deriv_hat: Tensor, dim: int, order: int, out_scale: Tensor | float = 1.0
    ) -> Tensor:
        """Rescale d^order f_hat / dx_hat_dim^order -> d^order f / dx_dim^order."""
        scl = self.scale[dim].to(dtype=deriv_hat.dtype, device=deriv_hat.device)
        return (deriv_hat / (scl ** order)) * out_scale

    def rescale_laplacian(
        self, second_partials_hat: Tensor, dims: list[int] | None = None, out_scale: Tensor | float = 1.0
    ) -> Tensor:
        """Rescale per-dim second partials d^2 f_hat / dx_hat_i^2 into physical Laplacian."""
        if dims is None:
            dims = list(range(second_partials_hat.shape[-1]))
        scl = self.scale[dims].to(dtype=second_partials_hat.dtype, device=second_partials_hat.device)
        return torch.sum(second_partials_hat[:, dims] / (scl ** 2), dim=-1, keepdim=True) * out_scale


class ScaledModelWrapper(nn.Module):
    """Wraps a normalized model fn(x_hat) -> y_hat so calling wrapper(x) accepts physical x."""

    def __init__(
        self,
        core_model: nn.Module | Callable[[Tensor], Tensor],
        in_scaler: AffineScaler,
        out_scaler: AffineScaler | None = None,
    ):
        super().__init__()
        self.core_model = core_model if isinstance(core_model, nn.Module) else None
        self._callable = core_model
        self.in_scaler = in_scaler
        self.out_scaler = out_scaler

    def forward(self, x: Tensor) -> Tensor:
        x_hat = self.in_scaler.encode(x)
        y_hat = cast(Tensor, self._callable(x_hat))
        if self.out_scaler is not None:
            return self.out_scaler.decode(y_hat)
        return y_hat
