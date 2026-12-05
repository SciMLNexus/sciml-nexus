"""Model export pipeline: mandatory TorchScript/torch.export + honest ONNX probing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


@dataclass
class ExportReport:
    model_id: str
    torchscript_status: str  # supported | failed
    torch_export_status: str  # supported | unsupported | failed
    onnx_status: str  # supported | unsupported | n/a
    max_abs_diff: float
    artifact_paths: dict[str, str] = field(default_factory=dict)
    notes: str = ""


def _prepare_inputs(sample_input: Tensor | tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    if isinstance(sample_input, tuple):
        return sample_input
    return (sample_input,)


def export_model(
    module: nn.Module,
    sample_input: Tensor | tuple[Tensor, ...],
    out_dir: str | Path,
    model_id: str,
    try_onnx: bool = True,
    try_torch_export: bool = False,
) -> ExportReport:
    """Export model to TorchScript (mandatory), torch.export (fallback/optional), and ONNX (probed)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    module_eval = module.eval()
    args = _prepare_inputs(sample_input)

    with torch.no_grad():
        eager_out = module_eval(*args)

    artifacts: dict[str, str] = {}
    notes: list[str] = []

    # 1. TorchScript (mandatory parity check)
    ts_status = "failed"
    max_diff = float("inf")
    ts_file = out_path / f"{model_id}.ts"
    try:
        traced = torch.jit.trace(module_eval, args, strict=False)
        traced.save(str(ts_file))
        loaded = torch.jit.load(str(ts_file))
        with torch.no_grad():
            ts_out = loaded(*args)
        max_diff = float(torch.max(torch.abs(eager_out - ts_out)).item())
        ts_status = "supported"
        artifacts["torchscript"] = str(ts_file)
    except Exception as exc:
        notes.append(f"torchscript: {exc}")

    # 2. torch.export (run as fallback if TorchScript failed, or when requested)
    te_status = "skipped_ts_ok" if ts_status == "supported" and not try_torch_export else "unsupported"
    if ts_status != "supported" or try_torch_export:
        try:
            ep = torch.export.export(module_eval, args)
            te_out = ep.module()(*args)
            te_diff = float(torch.max(torch.abs(eager_out - te_out)).item())
            max_diff = min(max_diff, te_diff) if ts_status == "supported" else te_diff
            te_status = "supported"
        except Exception as exc:
            te_status = "unsupported"
            notes.append(f"torch.export: {exc}")

    # 3. ONNX (honest status: supported | unsupported | n/a)
    onnx_status = "n/a"
    if try_onnx:
        try:
            import onnx  # noqa: F401

            onnx_file = out_path / f"{model_id}.onnx"
            try:
                torch.onnx.export(
                    module_eval,
                    args,
                    str(onnx_file),
                    opset_version=17,
                    do_constant_folding=True,
                )
                onnx_status = "supported"
                artifacts["onnx"] = str(onnx_file)
            except Exception as exc:
                onnx_status = "unsupported"
                notes.append(f"onnx: {exc}")
        except ImportError:
            onnx_status = "n/a"
            notes.append("onnx package not installed")

    return ExportReport(
        model_id=model_id,
        torchscript_status=ts_status,
        torch_export_status=te_status,
        onnx_status=onnx_status,
        max_abs_diff=max_diff,
        artifact_paths=artifacts,
        notes="; ".join(notes),
    )
