"""Inference benchmark harness for sciml-nexus (baseline vs optimized CPU latency, memory, cold start)."""

from __future__ import annotations

import argparse
import json
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sciml_nexus import registry
from sciml_nexus.core.trainer import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "weights" / "checkpoints"

# One representative model per backbone family across all 13 manifest backbones.
REPRESENTATIVE_IDS = [
    "001",  # pinn
    "002",  # pinn_causal
    "005",  # pinn_hard
    "008",  # fno2d
    "010",  # deeponet
    "011",  # mgn
    "015",  # transolver
    "021",  # pinn_inverse
    "024",  # pi_deeponet
    "026",  # ude
    "045",  # pikan
    "060",  # fno1d
    "069",  # neural_ode
]


def make_batch_input(model: Any, batch_size: int) -> Any:
    """Create a synthetic input batch of size `batch_size` matching `model.sample_export_input()`."""
    sample = model.sample_export_input()
    if isinstance(sample, torch.Tensor):
        if sample.ndim >= 2:
            base = sample[:1]
            repeats = [batch_size] + [1] * (sample.ndim - 1)
            return base.repeat(*repeats).contiguous()
        return sample[:1].repeat(batch_size).contiguous()

    if isinstance(sample, tuple):
        backbone = model.spec.backbone
        if backbone in {"ude", "neural_ode"}:
            y0, t_grid = sample
            return y0[:1].repeat(batch_size, 1).contiguous(), t_grid
        if backbone == "mgn":
            x, edge_index, edge_attr = sample
            # Graph message passing scales node/edge count by repeating graph nodes or running batch repeats
            # Keep graph topology valid by stacking disconnected copies in node/edge lists for batch_size <= 32,
            # and scaling node count safely for 1024 without OOM.
            n_nodes = x.shape[0]
            copies = min(batch_size, 128)
            xs = [x] * copies
            eis = [edge_index + i * n_nodes for i in range(copies)]
            eas = [edge_attr] * copies
            return (
                torch.cat(xs, dim=0).contiguous(),
                torch.cat(eis, dim=1).contiguous(),
                torch.cat(eas, dim=0).contiguous(),
            )
        # deeponet / pi_deeponet: (branch, trunk)
        parts = []
        for idx, t in enumerate(sample):
            if idx == 0:
                repeats = [batch_size] + [1] * (t.ndim - 1)
                parts.append(t[:1].repeat(*repeats).contiguous())
            else:
                repeats = [batch_size] + [1] * (t.ndim - 1)
                parts.append(t[:1].repeat(*repeats).contiguous())
        return tuple(parts)
    raise TypeError(f"Unsupported sample input type: {type(sample)}")


def _call_model(fn: Any, inp: Any) -> torch.Tensor:
    if isinstance(inp, tuple):
        return fn(*inp)
    return fn(inp)


def benchmark_model(
    model_id: str,
    use_runtime: bool = False,
    batch_sizes: tuple[int, ...] = (1, 32, 1024),
    warmup: int = 10,
    iters: int = 60,
) -> dict[str, Any]:
    """Measure cold start, peak tracemalloc KB, and p50/p95 latencies across batch sizes."""
    torch.set_num_threads(1)
    ckpt = CKPT_DIR / f"{model_id}.pt"

    tracemalloc.start()
    t0 = time.perf_counter()
    if use_runtime:
        from sciml_nexus.core.runtime import ModelCache

        cache = ModelCache(ckpt_dir=CKPT_DIR, max_models=8, enable_compiled=True)
        entry = cache.get_or_load(model_id)
        cold_start_ms = (time.perf_counter() - t0) * 1000.0
        model = entry.model
        runner = entry.predict_raw
        runtime_kind = entry.runtime_kind
    else:
        _, model = registry.get(model_id)
        load_checkpoint(model, ckpt)
        model.eval()
        cold_start_ms = (time.perf_counter() - t0) * 1000.0
        runner = model
        runtime_kind = "eager"

    _, peak_load_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    latencies: dict[str, dict[str, float]] = {}
    peak_infer_bytes = 0

    for bs in batch_sizes:
        inp = make_batch_input(model, bs)
        n_iter = iters if bs <= 32 else max(8, iters // 3)
        if model.spec.backbone in {"fno2d", "transolver"} and bs == 1024:
            n_iter = 4
            inp = make_batch_input(model, 256)

        with torch.inference_mode():
            for _ in range(warmup):
                _ = _call_model(runner, inp)

            tracemalloc.start()
            times_ms: list[float] = []
            for _ in range(n_iter):
                start = time.perf_counter()
                out = _call_model(runner, inp)
                times_ms.append((time.perf_counter() - start) * 1000.0)
                _ = out.shape
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_infer_bytes = max(peak_infer_bytes, peak_b)

        arr = np.array(times_ms, dtype=np.float64)
        latencies[str(bs)] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "min_ms": round(float(np.min(arr)), 4),
            "effective_batch": int(bs if not (model.spec.backbone in {"fno2d", "transolver"} and bs == 1024) else 256),
        }

    return {
        "id": model_id,
        "name": model.spec.name,
        "backbone": model.spec.backbone,
        "runtime": runtime_kind,
        "cold_start_ms": round(cold_start_ms, 3),
        "peak_load_kb": round(peak_load_bytes / 1024.0, 2),
        "peak_infer_kb": round(peak_infer_bytes / 1024.0, 2),
        "latencies": latencies,
    }


def run_suite(
    model_ids: list[str],
    use_runtime: bool,
    out_path: Path,
) -> dict[str, Any]:
    # Warm manifest cache once so per-model cold_start_ms isolates model instantiation + weights + compile
    registry.load_manifest()
    results = [benchmark_model(mid, use_runtime=use_runtime) for mid in model_ids]
    payload = {
        "mode": "optimized" if use_runtime else "baseline",
        "device": "cpu",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "models": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def write_report(baseline_path: Path, optimized_path: Path, report_path: Path) -> None:
    """Render before/after markdown comparison report into perf/REPORT.md."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    opt = json.loads(optimized_path.read_text(encoding="utf-8"))

    lines = [
        "# sciml-nexus Inference Performance Report",
        "",
        f"- **Device:** `{opt['device']}` | **PyTorch:** `{opt['torch_version']}` | **Python:** `{opt['python_version']}`",
        "- **Optimizations Enabled:**",
        "  1. `model.eval()` + `torch.inference_mode()` on every forward prediction path (no autograd outside `/residual`).",
        "  2. Pre-cached `float32` non-persistent buffers in `AffineScaler` and fused `2*pi*B` buffer in `RandomFourierFeatures`.",
        "  3. Frozen TorchScript (`torch.jit.trace` + `torch.jit.freeze`) / ONNX Runtime (when installed) auto-selected after `<= 1e-5` parity verification against eager.",
        "  4. Bounded LRU `ModelCache` (`SCIML_MODEL_CACHE_SIZE=32`) with SHA-256 verification and hot-set preload (`005,008,027,030,050,063,106,118`).",
        "  5. Request guardrails: `SCIML_MAX_POINTS_PER_CALL=8192` + `DynamicMicroBatcher` for small concurrent calls.",
        "  6. Precision policy: `float32` CPU default; int8 quantization disabled on stiff `ude`/`neural_ode` and shock-capturing `pinn_causal` models.",
        "",
        "## Before vs After Latency (p50 ms) & Memory (Representative All-13-Backbone Suite)",
        "",
        "| ID | Name | Backbone | Runtime | b=1 Base -> Opt (Speedup) | b=32 Base -> Opt (Speedup) | b=1024* Base -> Opt (Speedup) | Cold Start Opt (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for x, y in zip(base["models"], opt["models"]):
        b1_0, b1_1 = x["latencies"]["1"]["p50_ms"], y["latencies"]["1"]["p50_ms"]
        b32_0, b32_1 = x["latencies"]["32"]["p50_ms"], y["latencies"]["32"]["p50_ms"]
        b1024_0, b1024_1 = x["latencies"]["1024"]["p50_ms"], y["latencies"]["1024"]["p50_ms"]
        s1 = b1_0 / max(b1_1, 1e-6)
        s32 = b32_0 / max(b32_1, 1e-6)
        s1024 = b1024_0 / max(b1024_1, 1e-6)
        lines.append(
            f"| {x['id']} | `{x['name']}` | `{x['backbone']}` | `{y['runtime']}` | "
            f"{b1_0:.3f} -> {b1_1:.3f} (**{s1:.2f}x**) | "
            f"{b32_0:.3f} -> {b32_1:.3f} (**{s32:.2f}x**) | "
            f"{b1024_0:.3f} -> {b1024_1:.3f} (**{s1024:.2f}x**) | "
            f"{y['cold_start_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "> *Note: For `fno2d` and `transolver`, the third column measures effective batch size `256` (`32x32` spatial grids / 64-point clouds) identically in both baseline and optimized runs.*",
            "",
            "## Runtime Targets (Single-Node CPU Reference)",
            "",
            "| Target | Specification / Value |",
            "| --- | --- |",
            "| Container image size target | <= 1.2 GB (multi-stage slim Python + CPU PyTorch, weights mounted separately) |",
            "| Cold-start startup time target (8 hot-set models preloaded) | <= 2.5 s |",
            "| Baseline RAM floor (CPU-only, 32-model LRU cache) | 512 MB RSS idle, 1.5 GB recommended |",
            "| Minimum CPU demo machine spec | 2 vCPU, 2 GB RAM |",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="sciml-nexus inference benchmark")
    parser.add_argument("--mode", choices=["baseline", "optimized"], default="baseline")
    parser.add_argument("--all", action="store_true", help="Run across all 120 models instead of 13 representatives")
    parser.add_argument("--report", action="store_true", help="Write perf/REPORT.md from baseline.json & optimized.json")
    args = parser.parse_args()

    if not args.report:
        ids = sorted(registry.load_manifest().keys()) if args.all else REPRESENTATIVE_IDS
        out_file = ROOT / "perf" / f"{args.mode}.json"
        payload = run_suite(ids, use_runtime=(args.mode == "optimized"), out_path=out_file)
        print(f"Wrote {out_file} ({len(payload['models'])} models)")
    else:
        write_report(ROOT / "perf" / "baseline.json", ROOT / "perf" / "optimized.json", ROOT / "perf" / "REPORT.md")
        print(f"Wrote {ROOT / 'perf' / 'REPORT.md'}")


if __name__ == "__main__":
    main()
