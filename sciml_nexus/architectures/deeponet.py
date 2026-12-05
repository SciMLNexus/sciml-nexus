"""DeepONet and Physics-Informed DeepONet (PI-DeepONet) backbone."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sciml_nexus.architectures.base import BaseBackbone
from sciml_nexus.core.losses import aggregate_losses, reduce_residuals


class DeepONetBackbone(BaseBackbone):
    """Branch-Trunk Deep Operator Network supporting pure data and PI-DeepONet modes."""

    backbone_name = "deeponet"

    def __init__(
        self,
        spec: Any,
        n_sensors: int = 16,
        latent_dim: int = 32,
        hidden_dim: int = 64,
        depth: int = 3,
    ):
        super().__init__(spec)
        if spec.datagen and "sensors" in spec.datagen:
            n_sensors = int(spec.datagen["sensors"])
        self.n_sensors = n_sensors
        self.trunk_dim = max(len(spec.coord_keys), 1)
        self.out_dim = spec.output_dim
        self.latent_dim = latent_dim
        self.in_scaler = spec.scaling

        b_layers: list[nn.Module] = [nn.Linear(n_sensors, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            b_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        b_layers.append(nn.Linear(hidden_dim, latent_dim * self.out_dim))
        self.branch = nn.Sequential(*b_layers)

        t_layers: list[nn.Module] = [nn.Linear(self.trunk_dim, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            t_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        t_layers.append(nn.Linear(hidden_dim, latent_dim * self.out_dim))
        self.trunk = nn.Sequential(*t_layers)

        self.bias = nn.Parameter(torch.zeros(self.out_dim))

    def forward(self, branch_in: Tensor, trunk_in: Tensor) -> Tensor:
        """Evaluate operator G(u)(y).

        branch_in: (B, n_sensors)
        trunk_in:  (B, M, trunk_dim) or (M, trunk_dim) -> returns (B, M, out_dim)
        """
        b_feat = self.branch(branch_in).view(branch_in.shape[0], self.out_dim, self.latent_dim)
        if trunk_in.ndim == 2:
            t_norm = self.in_scaler.encode(trunk_in)
            t_feat = self.trunk(t_norm).view(trunk_in.shape[0], self.out_dim, self.latent_dim)
            out = torch.einsum("bop,mop->bmo", b_feat, t_feat) + self.bias
        else:
            bsz, m_pts, _ = trunk_in.shape
            t_norm = self.in_scaler.encode(trunk_in.reshape(-1, self.trunk_dim))
            t_feat = self.trunk(t_norm).view(bsz, m_pts, self.out_dim, self.latent_dim)
            out = torch.einsum("bop,bmop->bmo", b_feat, t_feat) + self.bias
        return out

    def sample_export_input(self) -> tuple[Tensor, Tensor]:
        branch = torch.randn(2, self.n_sensors, dtype=torch.float32)
        keys = self.spec.coord_keys
        mids = [0.5 * (self.spec.bounds[k][0] + self.spec.bounds[k][1]) for k in keys]
        trunk = torch.tensor([mids] * 8, dtype=torch.float32).unsqueeze(0).expand(2, 8, -1).contiguous()
        return (branch, trunk)

    def compute_loss(self, problem: Any, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        branch_in = batch["branch"]
        trunk_in = batch["trunk"]
        y_true = batch["y"]
        y_pred = self.forward(branch_in, trunk_in)
        terms: dict[str, Tensor] = {"data": F.mse_loss(y_pred, y_true)}

        if self.spec.backbone == "pi_deeponet" and hasattr(problem, "operator_residuals"):
            t_col = batch.get("trunk_colloc", trunk_in).detach().clone().requires_grad_(True)
            b_sub = branch_in[: t_col.shape[0]]

            def op_fn(pts: Tensor) -> Tensor:
                # pts: (N_pts, trunk_dim) paired with b_sub[:1] or matching batch
                b_rep = b_sub[:1].expand(pts.shape[0], -1)
                return self.forward(b_rep, pts.unsqueeze(1)).squeeze(1)

            pts_flat = t_col.reshape(-1, self.trunk_dim).detach().clone().requires_grad_(True)
            res_dict = problem.operator_residuals(op_fn, pts_flat, b_sub)
            terms.update(reduce_residuals(res_dict))

        return aggregate_losses(terms, adaptive=(len(terms) >= 3))
