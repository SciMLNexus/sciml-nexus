"""Architecture registry mapping all 13 manifest backbone codes to 7 PyTorch backbones."""

from __future__ import annotations

from typing import Any

from sciml_nexus.architectures.base import BaseBackbone
from sciml_nexus.architectures.deeponet import DeepONetBackbone
from sciml_nexus.architectures.fno import FNOBackbone
from sciml_nexus.architectures.meshgraphnet import MeshGraphNetBackbone
from sciml_nexus.architectures.pikan import PIKANBackbone
from sciml_nexus.architectures.pinn_mlp import PINNMLP
from sciml_nexus.architectures.transolver import TransolverBackbone
from sciml_nexus.architectures.ude_node import UDENeuralODEBackbone


def build_architecture(spec: Any, problem: Any = None) -> BaseBackbone:
    """Instantiate the backbone declared by spec.backbone."""
    b = spec.backbone
    if b in {"pinn", "pinn_hard", "pinn_causal", "pinn_inverse"}:
        hard_fn = getattr(problem, "hard_bc", None) if (problem is not None and spec.hard_bc) else None
        return PINNMLP(spec, hard_bc_fn=hard_fn)
    if b == "fno1d":
        return FNOBackbone(spec, dim=1)
    if b == "fno2d":
        return FNOBackbone(spec, dim=2)
    if b in {"deeponet", "pi_deeponet"}:
        return DeepONetBackbone(spec)
    if b in {"ude", "neural_ode"}:
        known_fn = getattr(problem, "known_rhs", None) if (problem is not None and b == "ude") else None
        return UDENeuralODEBackbone(spec, known_rhs_fn=known_fn)
    if b == "mgn":
        return MeshGraphNetBackbone(spec)
    if b == "pikan":
        return PIKANBackbone(spec)
    if b == "transolver":
        return TransolverBackbone(spec)
    raise ValueError(f"Unsupported backbone: {b}")


__all__ = [
    "BaseBackbone",
    "PINNMLP",
    "FNOBackbone",
    "DeepONetBackbone",
    "UDENeuralODEBackbone",
    "MeshGraphNetBackbone",
    "PIKANBackbone",
    "TransolverBackbone",
    "build_architecture",
]
