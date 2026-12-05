"""Gate 2 convergence benchmark runner producing convergence_report.json."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from sciml_nexus import registry
from sciml_nexus.core.trainer import TrainConfig, Trainer

TIER_A_BENCHMARK_IDS = [
    "001", "005", "006", "012", "016",
    "017", "027", "029", "030", "031",
    "033", "036", "046", "047", "050",
    "052", "063", "068", "076", "088",
    "091", "099", "106", "113", "118",
]


def run_convergence_suite(
    model_ids: list[str] | None = None,
    steps: int = 450,
    lbfgs_steps: int = 30,
    out_path: str | Path = "convergence_report.json",
) -> dict[str, Any]:
    """Train Tier A benchmark models and record honest relative L2 errors against reference."""
    torch.set_num_threads(1)
    ids = model_ids or TIER_A_BENCHMARK_IDS
    results: list[dict[str, Any]] = []
    t_start = time.time()

    for pid in ids:
        t0 = time.time()
        problem, model = registry.get(pid)
        cfg = TrainConfig(
            steps=steps,
            lr=3e-3,
            lbfgs_steps=lbfgs_steps,
            seed=42,
            batch_kwargs={"n_colloc": 128, "n_bc": 48, "n_ic": 48},
        )
        hist = Trainer(model, problem, cfg).fit()
        model.eval()
        x_eval = problem.sample(256, kind="data", seed=999, dtype=torch.float32)
        with torch.no_grad():
            pred = model(x_eval)
            ref = problem.reference(x_eval)
        assert ref is not None, f"Model {pid} lacks reference()"
        rel_l2 = float((torch.norm(pred - ref) / torch.norm(ref).clamp(min=1e-8)).item())
        target = float(problem.spec.target_rel_l2)
        results.append(
            {
                "id": pid,
                "name": problem.spec.name,
                "backbone": problem.spec.backbone,
                "tier": problem.spec.tier,
                "target_rel_l2": target,
                "achieved_rel_l2": round(rel_l2, 6),
                "met_target": rel_l2 <= target,
                "final_loss": round(hist.best_loss, 6),
                "elapsed_sec": round(time.time() - t0, 2),
            }
        )

    met_count = sum(1 for r in results if r["met_target"])
    report = {
        "total_models": len(results),
        "met_target_count": met_count,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "results": results,
    }
    Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_convergence_suite()
    print(f"Convergence suite finished: {rep['met_target_count']}/{rep['total_models']} met target in {rep['total_elapsed_sec']}s")
