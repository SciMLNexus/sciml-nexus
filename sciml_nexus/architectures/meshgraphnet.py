"""Pure-PyTorch MeshGraphNet (Encode-Process-Decode with index_add_ message passing)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sciml_nexus.architectures.base import BaseBackbone


def _mlp(in_dim: int, hidden: int, out_dim: int, norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    ]
    if norm:
        layers.append(nn.LayerNorm(out_dim))
    return nn.Sequential(*layers)


class GraphNetBlock(nn.Module):
    """Pure-PyTorch message passing block using index_add_ (no torch-geometric)."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.edge_mlp = _mlp(3 * latent_dim, latent_dim, latent_dim)
        self.node_mlp = _mlp(2 * latent_dim, latent_dim, latent_dim)

    def forward(self, node_feat: Tensor, edge_index: Tensor, edge_feat: Tensor) -> tuple[Tensor, Tensor]:
        src = edge_index[0]
        dst = edge_index[1]
        e_in = torch.cat([node_feat[src], node_feat[dst], edge_feat], dim=-1)
        e_upd = edge_feat + self.edge_mlp(e_in)

        agg = torch.zeros_like(node_feat)
        agg.index_add_(0, dst, e_upd)
        n_upd = node_feat + self.node_mlp(torch.cat([node_feat, agg], dim=-1))
        return n_upd, e_upd


class MeshGraphNetBackbone(BaseBackbone):
    """MeshGraphNet operating on node features, edge_index [2, E], and edge_attr [E, edge_dim]."""

    backbone_name = "mgn"

    def __init__(
        self,
        spec: Any,
        node_in_dim: int | None = None,
        edge_in_dim: int = 3,
        latent_dim: int = 48,
        n_layers: int = 4,
    ):
        super().__init__(spec)
        self.node_in_dim = node_in_dim or spec.input_dim
        self.edge_in_dim = edge_in_dim
        self.out_dim = spec.output_dim

        self.node_enc = _mlp(self.node_in_dim, latent_dim, latent_dim)
        self.edge_enc = _mlp(edge_in_dim, latent_dim, latent_dim)
        self.blocks = nn.ModuleList([GraphNetBlock(latent_dim) for _ in range(n_layers)])
        self.node_dec = _mlp(latent_dim, latent_dim, self.out_dim, norm=False)

    def forward(self, node_feat: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        h = self.node_enc(node_feat)
        e = self.edge_enc(edge_attr)
        for blk in self.blocks:
            h, e = blk(h, edge_index, e)
        return self.node_dec(h)

    def sample_export_input(self) -> tuple[Tensor, Tensor, Tensor]:
        n_nodes = 8
        node_feat = torch.randn(n_nodes, self.node_in_dim, dtype=torch.float32)
        src = torch.arange(0, n_nodes - 1, dtype=torch.long)
        dst = torch.arange(1, n_nodes, dtype=torch.long)
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        edge_attr = torch.randn(edge_index.shape[1], self.edge_in_dim, dtype=torch.float32)
        return (node_feat, edge_index, edge_attr)

    def compute_loss(self, problem: Any, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        graphs = batch["graphs"] if "graphs" in batch else [batch]
        losses = []
        phys_losses = []
        for g in graphs:
            pred = self.forward(g["node_feat"], g["edge_index"], g["edge_attr"])
            losses.append(F.mse_loss(pred, g["y"]))
            if hasattr(problem, "graph_physics_loss"):
                phys_losses.append(problem.graph_physics_loss(pred, g))

        mse = torch.stack(losses).mean()
        if phys_losses:
            phys = torch.stack(phys_losses).mean()
            total = mse + 0.1 * phys
            return total, {
                "mse": float(mse.detach().item()),
                "physics": float(phys.detach().item()),
                "total": float(total.detach().item()),
            }
        return mse, {"mse": float(mse.detach().item()), "total": float(mse.detach().item())}
