"""Fourier Neural Operator (FNO 1D and 2D) backbone using pure PyTorch FFT."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sciml_nexus.architectures.base import BaseBackbone


class SpectralConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes: int):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        self.weight_re = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))
        self.weight_im = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))

    def forward(self, x: Tensor) -> Tensor:
        batch, _, n = x.shape
        x_ft = torch.fft.rfft(x, norm="ortho")
        m = min(self.modes, x_ft.shape[-1])
        w = torch.complex(self.weight_re[:, :, :m], self.weight_im[:, :, :m])
        out_ft = torch.zeros(batch, self.out_ch, x_ft.shape[-1], dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], w)
        return torch.fft.irfft(out_ft, n=n, norm="ortho")


class SpectralConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_ch * out_ch)
        self.w1_re = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w1_im = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w2_re = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w2_im = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))

    def forward(self, x: Tensor) -> Tensor:
        batch, _, h, w_dim = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, x_ft.shape[-1])
        w1 = torch.complex(self.w1_re[:, :, :m1, :m2], self.w1_im[:, :, :m1, :m2])
        w2 = torch.complex(self.w2_re[:, :, :m1, :m2], self.w2_im[:, :, :m1, :m2])
        out_ft = torch.zeros(
            batch, self.out_ch, h, x_ft.shape[-1], dtype=torch.cfloat, device=x.device
        )
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], w1)
        out_ft[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], w2)
        return torch.fft.irfft2(out_ft, s=(h, w_dim), norm="ortho")


class FNOBackbone(BaseBackbone):
    """Unified 1D/2D Fourier Neural Operator."""

    backbone_name = "fno"

    def __init__(
        self,
        spec: Any,
        dim: int = 2,
        width: int = 16,
        modes: int = 6,
        n_layers: int = 2,
    ):
        super().__init__(spec)
        self.dim = dim
        in_ch = spec.input_dim
        out_ch = spec.output_dim

        if dim == 1:
            self.lift = nn.Conv1d(in_ch, width, 1)
            self.spectral = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
            self.bypass = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
            self.proj = nn.Sequential(nn.Conv1d(width, width * 2, 1), nn.GELU(), nn.Conv1d(width * 2, out_ch, 1))
        elif dim == 2:
            self.lift = nn.Conv2d(in_ch, width, 1)
            self.spectral = nn.ModuleList(
                [SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)]
            )
            self.bypass = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
            self.proj = nn.Sequential(nn.Conv2d(width, width * 2, 1), nn.GELU(), nn.Conv2d(width * 2, out_ch, 1))
        else:
            raise ValueError(f"FNO dim must be 1 or 2, got {dim}")

    def forward(self, x: Tensor) -> Tensor:
        h = self.lift(x)
        for spec_conv, bp in zip(self.spectral, self.bypass):
            h = F.gelu(spec_conv(h) + bp(h))
        return self.proj(h)

    def sample_export_input(self) -> Tensor:
        in_ch = self.spec.input_dim
        if self.dim == 1:
            return torch.randn(2, in_ch, 32, dtype=torch.float32)
        return torch.randn(2, in_ch, 32, 32, dtype=torch.float32)

    def compute_loss(self, problem: Any, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        x = batch["x"]
        y_true = batch["y"]
        y_pred = self.forward(x)
        mse = F.mse_loss(y_pred, y_true)
        rel_l2 = torch.mean(
            torch.norm((y_pred - y_true).flatten(1), dim=1)
            / (torch.norm(y_true.flatten(1), dim=1) + 1e-6)
        )
        loss = mse + 0.1 * rel_l2
        scalars = {
            "mse": float(mse.detach().item()),
            "rel_l2": float(rel_l2.detach().item()),
            "total": float(loss.detach().item()),
        }
        return loss, scalars
