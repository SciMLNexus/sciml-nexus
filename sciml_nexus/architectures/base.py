"""Shared base class and factory interface for all 7 architecture backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from sciml_nexus.core.export import ExportReport, export_model


class BaseBackbone(nn.Module, ABC):
    """Uniform interface required by SPEC.md B4: forward, compute_loss, export."""

    backbone_name: str = "base"

    def __init__(self, spec: Any):
        super().__init__()
        self.spec = spec

    @abstractmethod
    def compute_loss(self, problem: Any, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        """Compute total scalar loss and named scalar loss components."""

    def sample_export_input(self) -> Tensor | tuple[Tensor, ...]:
        """Return a deterministic dummy input matching forward() signature."""
        return torch.zeros(4, self.spec.input_dim, dtype=torch.float32)

    def export(
        self,
        out_dir: str | Path,
        sample_input: Tensor | tuple[Tensor, ...] | None = None,
        try_onnx: bool = True,
    ) -> ExportReport:
        """Export model via TorchScript / torch.export and probe ONNX."""
        inp = self.sample_export_input() if sample_input is None else sample_input
        return export_model(
            self,
            inp,
            out_dir=out_dir,
            model_id=self.spec.id,
            try_onnx=try_onnx,
        )
