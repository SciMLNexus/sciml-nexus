"""PINN MLP backbone supporting pinn, pinn_hard, pinn_causal, and pinn_inverse."""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import Tensor, nn

from sciml_nexus.architectures.base import BaseBackbone
from sciml_nexus.core.features import CoordinateEncoder
from sciml_nexus.core.losses import aggregate_losses, causal_temporal_weights, reduce_residuals


class PINNMLP(BaseBackbone):
    """Smooth Tanh MLP with optional Fourier features, hard-BC hook, and inverse params."""

    backbone_name = "pinn"

    def __init__(
        self,
        spec: Any,
        hidden_dim: int = 64,
        depth: int = 4,
        hard_bc_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ):
        super().__init__(spec)
        self.in_scaler = spec.scaling
        in_dim = len(spec.coord_keys)
        out_dim = spec.output_dim

        self.encoder = CoordinateEncoder(
            in_dim=in_dim,
            fourier_features=bool(getattr(spec, "fourier_features", False)),
            num_features=16,
            sigma=0.35,
        )

        layers: list[nn.Module] = [nn.Linear(self.encoder.out_dim, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

        self.hard_bc_fn = hard_bc_fn
        self._step_counter = 0
        self._cached_weights: dict[str, float] | None = None
        # Learnable physical parameters for pinn_inverse (initialized slightly perturbed)
        self.inverse_params = nn.ParameterDict()
        if spec.backbone == "pinn_inverse":
            for pname, pspec in spec.params.items():
                if pname.endswith("_true"):
                    learn_name = pname[: -len("_true")]
                    init_val = float(pspec.value) * 0.5 + 0.1
                    self.inverse_params[learn_name] = nn.Parameter(
                        torch.tensor(init_val, dtype=torch.float32)
                    )

    def _init_weights(self) -> None:
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        x_hat = self.in_scaler.encode(x)
        feat = self.encoder(x_hat)
        out = self.net(feat)
        if self.spec.hard_bc and self.hard_bc_fn is not None:
            out = self.hard_bc_fn(out, x)
        return out

    def sample_export_input(self) -> Tensor:
        keys = self.spec.coord_keys
        mids = [0.5 * (self.spec.bounds[k][0] + self.spec.bounds[k][1]) for k in keys]
        return torch.tensor([mids] * 4, dtype=torch.float32)

    def compute_loss(self, problem: Any, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        x_colloc = batch["x_colloc"].detach().clone().requires_grad_(True)
        if hasattr(problem, "bind_inverse_params"):
            problem.bind_inverse_params(self.inverse_params)

        def model_fn(pts: Tensor) -> Tensor:
            raw = self.net(self.encoder(self.in_scaler.encode(pts)))
            if self.spec.hard_bc:
                return problem.hard_bc(raw, pts)
            return raw

        res_dict = problem.residuals(model_fn, x_colloc)
        terms: dict[str, Tensor] = {}

        if self.spec.backbone == "pinn_causal" and "t" in self.spec.coord_keys:
            t_idx = self.spec.coord_keys.index("t")
            t_col = x_colloc[:, t_idx : t_idx + 1]
            for name, r in res_dict.items():
                r_sq = r.pow(2).reshape(x_colloc.shape[0], -1).mean(dim=-1)
                w = causal_temporal_weights(r_sq, t_col, eps=1.0, num_chunks=8)
                terms[f"res_{name}"] = torch.mean(w * r_sq)
        else:
            terms.update(reduce_residuals(res_dict))

        if (not self.spec.hard_bc or getattr(problem, "apply_soft_bc", False)) and "x_bc" in batch and batch["x_bc"].numel() > 0:
            x_bc = batch["x_bc"].detach().clone().requires_grad_(True)
            bc = problem.bc_loss(model_fn, x_bc)
            if torch.is_tensor(bc):
                terms["bc"] = bc

        if "x_ic" in batch and batch["x_ic"].numel() > 0 and "t" in self.spec.coord_keys:
            x_ic = batch["x_ic"].detach().clone().requires_grad_(True)
            ic = problem.ic_loss(model_fn, x_ic)
            if torch.is_tensor(ic):
                terms["ic"] = ic

        if "x_data" in batch and "y_data" in batch:
            y_pred = model_fn(batch["x_data"])
            terms["data"] = torch.mean((y_pred - batch["y_data"]) ** 2)

        shared = list(self.net.parameters()) if len(terms) >= 3 else None
        if len(terms) >= 3 and shared is not None and (self._step_counter % 10 == 0 or self._cached_weights is None):
            from sciml_nexus.core.losses import gradnorm_balance

            self._cached_weights = gradnorm_balance(terms, shared)
        self._step_counter += 1
        return aggregate_losses(
            terms,
            adaptive=(len(terms) >= 3),
            shared_params=shared,
            cached_weights=self._cached_weights,
        )
