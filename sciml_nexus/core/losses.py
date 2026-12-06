"""Loss terms, causal temporal weights, GradNorm, and self-adaptive weighting."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def reduce_residuals(
    residuals: dict[str, Tensor],
    weights: dict[str, float] | None = None,
) -> dict[str, Tensor]:
    """Convert named residual tensors into scalar MSE terms."""
    out: dict[str, Tensor] = {}
    for name, r in residuals.items():
        w = 1.0 if weights is None else weights.get(name, 1.0)
        out[f"res_{name}"] = w * torch.mean(r.pow(2))
    return out


def causal_temporal_weights(
    residual_sq: Tensor,
    t: Tensor,
    eps: float = 1.0,
    num_chunks: int = 10,
) -> Tensor:
    """Compute Wang et al. causal weights w_i = exp(-eps * sum_{k < i} L_k) per point."""
    r = residual_sq.reshape(-1)
    t_flat = t.reshape(-1)
    t_min = t_flat.min()
    t_max = t_flat.max()
    if (t_max - t_min).abs() < 1e-12:
        return torch.ones_like(r)

    edges = torch.linspace(t_min.item(), t_max.item(), num_chunks + 1, device=t.device, dtype=t.dtype)
    chunk_idx = torch.clamp(torch.bucketize(t_flat, edges[1:-1]), 0, num_chunks - 1)
    chunk_losses = torch.zeros(num_chunks, device=t.device, dtype=t.dtype)
    for i in range(num_chunks):
        mask = chunk_idx == i
        if mask.any():
            chunk_losses[i] = r[mask].mean().detach()

    cum_losses = torch.cumsum(chunk_losses, dim=0) - chunk_losses
    chunk_w = torch.exp(-eps * cum_losses)
    return chunk_w[chunk_idx]


class SelfAdaptiveWeights(nn.Module):
    """Learnable positive weights (softplus) for balancing multi-term PINN losses."""

    def __init__(self, names: list[str], init_weight: float = 1.0):
        super().__init__()
        self.names = list(names)
        init_raw = float(torch.log(torch.expm1(torch.tensor(float(init_weight)))).item())
        self.raw_weights = nn.Parameter(torch.full((len(self.names),), init_raw))

    def forward(self, losses: dict[str, Tensor]) -> Tensor:
        weights = torch.nn.functional.softplus(self.raw_weights)
        total = torch.zeros((), dtype=next(iter(losses.values())).dtype, device=self.raw_weights.device)
        for idx, name in enumerate(self.names):
            if name in losses:
                total = total + weights[idx] * losses[name]
        return total


def gradnorm_balance(
    terms: dict[str, Tensor],
    params: list[Tensor] | None = None,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute inverse-gradient-norm balancing weights across >= 3 loss terms."""
    if not terms or params is None or len(params) == 0:
        return {k: 1.0 for k in terms}
    norms: dict[str, float] = {}
    for k, loss_val in terms.items():
        if not loss_val.requires_grad:
            norms[k] = 1.0
            continue
        grads = torch.autograd.grad(
            loss_val, params, retain_graph=True, allow_unused=True
        )
        sq = sum(g.detach().pow(2).sum().item() for g in grads if g is not None)
        norms[k] = max(sq ** 0.5, eps)

    mean_norm = sum(norms.values()) / max(len(norms), 1)
    raw = {k: min(max(mean_norm / n, 0.25), 4.0) for k, n in norms.items()}
    norm_factor = len(raw) / max(sum(raw.values()), 1e-8)
    return {k: v * norm_factor for k, v in raw.items()}


def aggregate_losses(
    terms: dict[str, Tensor],
    adaptive: bool = True,
    shared_params: list[Tensor] | None = None,
    cached_weights: dict[str, float] | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Aggregate named loss terms, enabling adaptive balancing when >= 3 active terms exist."""
    active = {k: v for k, v in terms.items() if torch.is_tensor(v)}
    if not active:
        zero = torch.zeros(())
        return zero, {}

    if cached_weights is not None and set(cached_weights.keys()) == set(active.keys()):
        weights = cached_weights
    elif adaptive and len(active) >= 3 and shared_params:
        weights = gradnorm_balance(active, shared_params)
    else:
        weights = {k: 1.0 for k in active}

    total = torch.zeros((), dtype=next(iter(active.values())).dtype, device=next(iter(active.values())).device)
    scalars: dict[str, float] = {}
    for k, val in active.items():
        total = total + weights[k] * val
        scalars[k] = float(val.detach().item())
    scalars["total"] = float(total.detach().item())
    return total, scalars
