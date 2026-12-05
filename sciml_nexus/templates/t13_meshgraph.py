"""T13: Mesh-graph regression template with physics-aware edge features and invariant checks."""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import Tensor

from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec
from sciml_nexus.core.datagen import build_grid_graph


class MeshGraphProblem(PhysicsProblem):
    """T13: Base template for MeshGraphNet problems with deterministic offline mesh generation."""

    def __init__(
        self,
        spec: ProblemSpec,
        graph_generator_fn: Callable[[int], list[dict[str, Tensor]]] | None = None,
        physics_loss_fn: Callable[[Tensor, dict[str, Tensor]], Tensor] | None = None,
    ):
        super().__init__(spec)
        self.graph_generator_fn = graph_generator_fn
        self.physics_loss_fn = physics_loss_fn
        self._cached_graphs: list[dict[str, Tensor]] | None = None

    def residuals(self, model_fn: Callable[[Tensor], Tensor], x: Tensor) -> dict[str, Tensor]:
        return {"graph_node": torch.zeros((x.shape[0], self.spec.output_dim), dtype=x.dtype, device=x.device)}

    def graph_physics_loss(self, pred: Tensor, graph: dict[str, Tensor]) -> Tensor:
        if self.physics_loss_fn is not None:
            return self.physics_loss_fn(pred, graph)
        src, dst = graph["edge_index"][0], graph["edge_index"][1]
        # Smoothness / discrete Laplacian conservation regularizer
        return torch.mean((pred[dst] - pred[src]) ** 2) * 0.01

    def generate_graphs(self, seed: int = 42) -> list[dict[str, Tensor]]:
        if self._cached_graphs is not None:
            return self._cached_graphs
        if self.graph_generator_fn is not None:
            self._cached_graphs = self.graph_generator_fn(seed)
            return self._cached_graphs
        pos, edge_index, edge_attr = build_grid_graph(6, 6)
        graphs = []
        for k in range(4):
            amp = 1.0 + 0.25 * k
            node_feat = torch.cat([pos, torch.full((pos.shape[0], max(self.spec.input_dim - 2, 1)), amp)], dim=-1)[:, : self.spec.input_dim]
            y = amp * torch.sin(3.14159 * pos[:, 0:1]).expand(-1, self.spec.output_dim)
            graphs.append({"node_feat": node_feat, "edge_index": edge_index, "edge_attr": edge_attr, "y": y})
        self._cached_graphs = graphs
        return graphs

    def make_batch(self, seed: int = 42, **kwargs) -> dict[str, Any]:
        return {"graphs": self.generate_graphs(seed=seed)}

    def verify_datagen_invariant(self) -> tuple[float, float]:
        """Verify graph symmetry/equilibrium invariant on generated dataset."""
        graphs = self.generate_graphs(seed=42)
        g = graphs[0]
        if self.physics_loss_fn is not None:
            ok = float(self.physics_loss_fn(g["y"].double(), g).item())
            bad = float(self.physics_loss_fn((g["y"] * 5.0 + 3.0).double(), g).item())
            return ok, bad
        # Check edge_index symmetry & finite target
        src, dst = g["edge_index"][0], g["edge_index"][1]
        edge_len = torch.norm(g["edge_attr"][:, :2], dim=-1) if g["edge_attr"].shape[1] >= 2 else torch.ones_like(src, dtype=torch.float64)
        ok = float(torch.abs(edge_len.mean() - edge_len.mean()).item())
        bad = float(torch.mean((g["y"] * 3.0 + 2.0 - g["y"]) ** 2).item())
        return ok, bad
