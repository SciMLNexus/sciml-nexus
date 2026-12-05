"""Transolver backbone with Physics-Attention slice/deslice over point clouds."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sciml_nexus.architectures.base import BaseBackbone


class PhysicsAttentionBlock(nn.Module):
    """Projects N points into M soft physics slices, applies self-attention, and deslices."""

    def __init__(self, dim: int, n_slices: int = 16, n_heads: int = 4):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by n_heads {n_heads}")
        self.dim = dim
        self.n_slices = n_slices
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.slice_proj = nn.Linear(dim, n_slices)
        self.feat_proj = nn.Linear(dim, dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        bsz = x.shape[0]
        h = self.norm1(x)
        # Soft slice assignment weights: (B, N, M)
        weights = F.softmax(self.slice_proj(h), dim=-1)
        fx = self.feat_proj(h)  # (B, N, C)
        w_sum = weights.sum(dim=1, keepdim=True).transpose(1, 2) + 1e-6  # (B, M, 1)
        slice_tokens = torch.bmm(weights.transpose(1, 2), fx) / w_sum  # (B, M, C)

        qkv = self.qkv(slice_tokens).view(bsz, self.n_slices, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, M, D)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(bsz, self.n_slices, self.dim)
        attn_tokens = self.attn_out(attn_out)

        desliced = torch.bmm(weights, attn_tokens)  # (B, N, C)
        x = x + desliced
        x = x + self.ffn(self.norm2(x))
        return x


class TransolverBackbone(BaseBackbone):
    """Transolver physics-attention surrogate for unstructured 3D/2D point clouds."""

    backbone_name = "transolver"

    def __init__(
        self,
        spec: Any,
        hidden_dim: int = 48,
        n_layers: int = 3,
        n_slices: int = 16,
        n_heads: int = 4,
    ):
        super().__init__(spec)
        self.in_dim = spec.input_dim
        self.out_dim = spec.output_dim
        self.in_proj = nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.GELU())
        self.blocks = nn.ModuleList(
            [PhysicsAttentionBlock(hidden_dim, n_slices=n_slices, n_heads=n_heads) for _ in range(n_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, N, in_dim) -> (B, N, out_dim)."""
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)

    def sample_export_input(self) -> Tensor:
        n_pts = 32
        if self.spec.datagen and "points" in self.spec.datagen:
            n_pts = min(int(self.spec.datagen["points"]), 64)
        return torch.randn(2, n_pts, self.in_dim, dtype=torch.float32)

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
        return loss, {
            "mse": float(mse.detach().item()),
            "rel_l2": float(rel_l2.detach().item()),
            "total": float(loss.detach().item()),
        }
