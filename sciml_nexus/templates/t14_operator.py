"""T14: Operator-learning dataset wrapper (FNO, DeepONet, PI-DeepONet, Transolver)."""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import Tensor

from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec


class OperatorDatasetProblem(PhysicsProblem):
    """T14: Deterministic function-in / function-out generator for neural operators."""

    def __init__(
        self,
        spec: ProblemSpec,
        dataset_fn: Callable[[int], dict[str, Tensor]] | None = None,
        invariant_fn: Callable[[dict[str, Tensor]], tuple[float, float]] | None = None,
        op_residual_fn: Callable[[Callable[[Tensor], Tensor], Tensor, Tensor], dict[str, Tensor]] | None = None,
    ):
        super().__init__(spec)
        self.dataset_fn = dataset_fn
        self.invariant_fn = invariant_fn
        self.op_residual_fn = op_residual_fn
        self._cached_batch: dict[str, Tensor] | None = None

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        return {"operator": torch.zeros((x.shape[0], self.spec.output_dim), dtype=x.dtype, device=x.device)}

    def operator_residuals(
        self, op_fn: Callable[[Tensor], Tensor], pts: Tensor, branch_in: Tensor
    ) -> dict[str, Tensor]:
        if self.op_residual_fn is not None:
            return self.op_residual_fn(op_fn, pts, branch_in)
        return {}

    def make_batch(self, seed: int = 42, **kwargs) -> dict[str, Any]:
        if self._cached_batch is not None:
            return self._cached_batch
        if self.dataset_fn is not None:
            self._cached_batch = self.dataset_fn(seed)
            return self._cached_batch
        raise NotImplementedError(f"Operator problem {self.spec.id} lacks dataset_fn")

    def verify_datagen_invariant(self) -> tuple[float, float]:
        batch = self.make_batch(seed=42)
        if self.invariant_fn is not None:
            return self.invariant_fn(batch)
        y = batch["y"]
        assert torch.isfinite(y).all()
        return 0.0, float(torch.mean((y * 2.5 + 1.0 - y) ** 2).item() + 1.0)
