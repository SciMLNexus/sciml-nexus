"""Base contracts: ProblemSpec (Pydantic v2) and PhysicsProblem ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field
from scipy.stats import qmc
from torch import Tensor

from sciml_nexus.core.scalers import AffineScaler


class ParamSpec(BaseModel):
    value: float
    unit: str = "-"


class ReferenceSpec(BaseModel):
    kind: Literal["analytic", "manufactured", "numeric", "invariant"]
    method: str


class ExportSpec(BaseModel):
    torchscript: bool = True
    onnx: str = "expected"


class ProblemSpec(BaseModel):
    id: str
    name: str
    domain: str
    backbone: str
    template: str
    tier: Literal["A", "B", "C"]
    inputs: list[str]
    outputs: list[str]
    bounds: dict[str, tuple[float, float]]
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    hard_bc: bool = False
    fourier_features: bool = False
    target_rel_l2: float = 0.05
    reference: ReferenceSpec
    datagen: dict[str, Any] | None = None
    export: ExportSpec
    status: Literal["planned", "done", "reduced"] = "planned"
    release_status: Literal["production", "preview", "hidden"] = "preview"

    @property
    def input_dim(self) -> int:
        return len(self.inputs)

    @property
    def output_dim(self) -> int:
        return len(self.outputs)

    @property
    def coord_keys(self) -> list[str]:
        """Coordinate keys present in bounds (matches inputs for coordinate-based models)."""
        return [k for k in self.inputs if k in self.bounds] or list(self.bounds.keys())

    @property
    def scaling(self) -> AffineScaler:
        return AffineScaler.from_bounds(self.bounds, self.coord_keys)


class PhysicsProblem(ABC):
    """Abstract base class for all 120 declarative physics problems."""

    def __init__(self, spec: ProblemSpec):
        self.spec = spec
        self.scaler = spec.scaling
        self.apply_soft_bc: bool = False

    def param(self, name: str) -> float:
        return float(self.spec.params[name].value)

    @abstractmethod
    def residuals(
        self, model_fn: Callable[[Tensor], Tensor], x: Tensor
    ) -> dict[str, Tensor]:
        """Return named PDE/ODE residual tensors (never a single summed scalar)."""

    def bc_loss(self, model_fn: Callable[[Tensor], Tensor], x_bc: Tensor) -> Tensor:
        """Soft boundary condition loss (override in problem or template)."""
        return torch.zeros((), dtype=x_bc.dtype, device=x_bc.device)

    def ic_loss(self, model_fn: Callable[[Tensor], Tensor], x_ic: Tensor) -> Tensor:
        """Soft initial condition loss (override in problem or template)."""
        return torch.zeros((), dtype=x_ic.dtype, device=x_ic.device)

    def hard_bc(self, model_out: Tensor, x: Tensor) -> Tensor:
        """Hard-constraint BC ansatz applied when spec.hard_bc is True."""
        return model_out

    def sample(
        self,
        n: int,
        kind: str = "collocation",
        seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> Tensor:
        """Sample points in physical domain bounds using deterministic Sobol/LHS."""
        keys = self.spec.coord_keys
        dim = len(keys)
        lo = np.array([self.spec.bounds[k][0] for k in keys], dtype=np.float64)
        hi = np.array([self.spec.bounds[k][1] for k in keys], dtype=np.float64)

        if kind == "collocation":
            sampler = qmc.LatinHypercube(d=dim, seed=seed)
            u = sampler.random(n=n)
            pts = lo + u * (hi - lo)
        elif kind == "boundary":
            rng = np.random.default_rng(seed)
            pts = lo + rng.random((n, dim)) * (hi - lo)
            spatial_dims = [i for i, k in enumerate(keys) if k != "t"] or list(range(dim))
            face_dims = rng.choice(spatial_dims, size=n)
            face_side = rng.integers(0, 2, size=n)
            for idx in range(n):
                d = face_dims[idx]
                pts[idx, d] = lo[d] if face_side[idx] == 0 else hi[d]
        elif kind == "initial":
            rng = np.random.default_rng(seed)
            pts = lo + rng.random((n, dim)) * (hi - lo)
            if "t" in keys:
                t_idx = keys.index("t")
                pts[:, t_idx] = lo[t_idx]
        elif kind == "data":
            sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
            m = int(np.ceil(np.log2(max(n, 2))))
            u = sampler.random_base2(m=m)[:n]
            pts = lo + u * (hi - lo)
        else:
            raise ValueError(f"Unknown sampling kind: {kind}")

        return torch.tensor(pts, dtype=dtype, device=device)

    def resample_adaptive(
        self,
        model_fn: Callable[[Tensor], Tensor],
        n: int,
        seed: int = 42,
        pool_factor: int = 4,
    ) -> Tensor:
        """Residual-based adaptive refinement (RAR) sampling hook for PINNs."""
        x_pool = self.sample(n * pool_factor, kind="collocation", seed=seed).requires_grad_(True)
        res = self.residuals(model_fn, x_pool)
        mag = torch.zeros((x_pool.shape[0],), dtype=x_pool.dtype, device=x_pool.device)
        for v in res.values():
            mag = mag + v.detach().pow(2).reshape(x_pool.shape[0], -1).mean(dim=-1)
        topk = torch.topk(mag, k=min(n, x_pool.shape[0])).indices
        return x_pool.detach()[topk]

    def reference(self, x: Tensor) -> Tensor | None:
        """Return analytic, manufactured, or cached numerical reference solution at x."""
        return None

    def manufactured(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Return (u_exact, source_terms) for residual-sanity verification."""
        ref = self.reference(x)
        if ref is not None:
            return ref, {}
        raise NotImplementedError(
            f"Problem {self.spec.id} ({self.spec.name}) must implement reference() or manufactured()"
        )

    def make_batch(
        self,
        n_colloc: int = 128,
        n_bc: int = 32,
        n_ic: int = 32,
        seed: int = 42,
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, Any]:
        """Build a standard training batch for PDE/ODE or data-driven problems."""
        x_c = self.sample(n_colloc, kind="collocation", seed=seed, dtype=dtype)
        x_b = self.sample(n_bc, kind="boundary", seed=seed + 1, dtype=dtype)
        x_i = self.sample(n_ic, kind="initial", seed=seed + 2, dtype=dtype)
        return {"x_colloc": x_c, "x_bc": x_b, "x_ic": x_i}
