"""Phase 1 correctness freeze: validation JSONs, model cards, golden outputs, release_status."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from sciml_nexus import registry
from sciml_nexus.core.trainer import TrainConfig, Trainer, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "sciml_nexus" / "manifest" / "MANIFEST.yaml"

TIER_A_HIGH_BUDGET_IDS = {
    "005", "012", "016", "027", "030", "031", "047",
    "050", "063", "076", "099", "106", "118",
}

TEMPLATE_DESCRIPTIONS = {
    "T1": "Scalar/system conservation and advection-diffusion-reaction PDE",
    "T2": "2D Incompressible Navier-Stokes equations in primitive variables",
    "T3": "Compressible Euler 1D / quasi-1D gas dynamics",
    "T4": "Heat conduction / diffusion PDE (steady, transient, or radial)",
    "T5": "Elliptic Poisson, Helmholtz, Eikonal, or Grad-Shafranov PDE",
    "T6": "Wave, telegraph, Maxwell, or Sine-Gordon hyperbolic PDE",
    "T7": "Elasticity, Euler-Bernoulli/Timoshenko beam, plate, or fracture mechanics",
    "T8": "Linear or nonlinear Schrodinger equation",
    "T9": "Black-Scholes family parabolic option/bond pricing PDE",
    "T10": "Hamilton-Jacobi-Bellman (HJB) optimal control value PDE",
    "T11": "Fokker-Planck probability density evolution PDE",
    "T12": "Mechanistic ODE system (PINN, UDE, or Neural ODE)",
    "T13": "Mesh-graph regression with physics-aware edge features",
    "T14": "Operator-learning function-to-function surrogate",
}


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
        return out.decode().strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _golden_inputs_and_outputs(problem: Any, model: Any) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Generate 32 deterministic inputs (or fixed batch) and freeze outputs."""
    model.eval()
    bb = problem.spec.backbone
    if bb.startswith("pinn") or bb == "pikan":
        x = problem.sample(32, kind="data", seed=777, dtype=torch.float32)
        with torch.no_grad():
            y = model(x)
        return {"x": x.cpu().numpy()}, y.cpu().numpy()

    if bb in {"fno1d", "fno2d", "transolver"}:
        batch = problem.make_batch(seed=777)
        x = batch["x"][:4].contiguous()
        with torch.no_grad():
            y = model(x)
        return {"x": x.cpu().numpy()}, y.cpu().numpy()

    if bb in {"deeponet", "pi_deeponet"}:
        batch = problem.make_batch(seed=777)
        branch = batch["branch"][:4].contiguous()
        trunk = batch["trunk"][:4].contiguous()
        with torch.no_grad():
            y = model(branch, trunk)
        return {"branch": branch.cpu().numpy(), "trunk": trunk.cpu().numpy()}, y.cpu().numpy()

    if bb in {"ude", "neural_ode"}:
        batch = problem.make_batch(seed=777)
        y0 = batch["y0"][:4].contiguous()
        t_grid = batch["t_grid"].contiguous()
        with torch.no_grad():
            y = model(y0, t_grid)
        return {"y0": y0.cpu().numpy(), "t_grid": t_grid.cpu().numpy()}, y.cpu().numpy()

    if bb == "mgn":
        batch = problem.make_batch(seed=777)
        g = batch["graphs"][0]
        nf, ei, ea = g["node_feat"], g["edge_index"], g["edge_attr"]
        with torch.no_grad():
            y = model(nf, ei, ea)
        return {
            "node_feat": nf.cpu().numpy(),
            "edge_index": ei.cpu().numpy(),
            "edge_attr": ea.cpu().numpy(),
        }, y.cpu().numpy()

    raise ValueError(f"Unsupported backbone for golden generation: {bb}")


def _evaluate_model(problem: Any, model: Any) -> tuple[float | None, float]:
    """Return (rel_l2_vs_reference_or_heldout, residual_norm)."""
    model.eval()
    bb = problem.spec.backbone

    x_res = problem.sample(32, kind="collocation", seed=999, dtype=torch.float32).requires_grad_(True)
    res_dict = problem.residuals(model, x_res)
    res_norm = float(sum(torch.mean(v.detach().abs()).item() for v in res_dict.values()) / max(len(res_dict), 1))

    rel_l2: float | None = None
    if bb.startswith("pinn") or bb == "pikan":
        x_eval = problem.sample(128, kind="data", seed=999, dtype=torch.float32)
        with torch.no_grad():
            pred = model(x_eval)
            ref = problem.reference(x_eval)
        if ref is not None:
            rel_l2 = float((torch.norm(pred - ref) / torch.norm(ref).clamp(min=1e-8)).item())
    elif bb in {"fno1d", "fno2d", "transolver"}:
        batch = problem.make_batch(seed=999)
        with torch.no_grad():
            pred = model(batch["x"])
            target = batch["y"]
        rel_l2 = float((torch.norm(pred - target) / torch.norm(target).clamp(min=1e-8)).item())
    elif bb in {"deeponet", "pi_deeponet"}:
        batch = problem.make_batch(seed=999)
        with torch.no_grad():
            pred = model(batch["branch"], batch["trunk"])
            target = batch["y"]
        rel_l2 = float((torch.norm(pred - target) / torch.norm(target).clamp(min=1e-8)).item())
    elif bb in {"ude", "neural_ode"}:
        batch = problem.make_batch(n_colloc=128, seed=999)
        with torch.no_grad():
            pred = model(batch["y0"], batch["t_grid"])
            target = batch["y_true"]
        rel_l2 = float((torch.norm(pred - target) / torch.norm(target).clamp(min=1e-8)).item())
    elif bb == "mgn":
        batch = problem.make_batch(seed=999)
        preds = []
        trues = []
        with torch.no_grad():
            for g in batch["graphs"]:
                preds.append(model(g["node_feat"], g["edge_index"], g["edge_attr"]))
                trues.append(g["y"])
        pred_cat = torch.cat(preds, dim=0)
        true_cat = torch.cat(trues, dim=0)
        rel_l2 = float((torch.norm(pred_cat - true_cat) / torch.norm(true_cat).clamp(min=1e-8)).item())

    return rel_l2, res_norm


def _render_model_card(spec: Any, val: dict[str, Any]) -> str:
    bounds_lines = "\n".join(f"- `{k}`: `[{v[0]}, {v[1]}]`" for k, v in spec.bounds.items())
    params_lines = "\n".join(
        f"- `{k}`: `{p.value}` ({p.unit})" for k, p in spec.params.items()
    ) or "- *(none)*"
    tmpl_desc = TEMPLATE_DESCRIPTIONS.get(spec.template, spec.template)
    disclaimer = (
        "Not for safety-critical engineering sign-off, regulatory compliance, medical diagnosis, "
        "or live financial trading/investment advice without independent solver verification."
    )
    if spec.domain == "quant_finance":
        disclaimer += " Quantitative finance models are research surrogates only and do not constitute financial advice."
    reduced_note = (
        "\n> **Research Preview (Reduced Fidelity):** This Tier C model uses a documented scope reduction; see `REDUCTIONS.md` for exact simplifications.\n"
        if spec.status == "reduced"
        else ""
    )
    rel_str = f"{val['rel_l2']:.6f}" if val["rel_l2"] is not None else "N/A"
    return f"""# Model Card: {spec.id} — `{spec.name}`

- **Release Status:** `{val['release_status']}`
- **Tier:** `{spec.tier}` (`{spec.status}`)
- **Domain:** `{spec.domain}`
- **Backbone:** `{spec.backbone}`
- **Equation Template:** `{spec.template}` — {tmpl_desc}
{reduced_note}
## Domain of Validity & Inputs

**Inputs:** `{', '.join(spec.inputs)}`  
{bounds_lines}

**Outputs:** `{', '.join(spec.outputs)}`

**Physical Parameters:**
{params_lines}

## Validation Summary

- **Reference Method:** `{spec.reference.kind}` (`{spec.reference.method}`)
- **Target Relative L2:** `{spec.target_rel_l2}`
- **Measured Relative L2:** `{rel_str}`
- **Mean Residual Norm:** `{val['residual_norm']:.6e}`
- **Met Target:** `{val['met_target']}`
- **Git Commit:** `{val['git_commit']}`
- **Validation Date:** `{val['date']}`
- **Seed:** `{val['seed']}`

## Known Limitations & Do Not Use For

- **Extrapolation:** Predictions outside the declared input bounds above are not validated.
- **Do Not Use For:** {disclaimer}
"""


def run_correctness_freeze(seed: int = 42, resume: bool = True) -> dict[str, Any]:
    torch.set_num_threads(1)
    val_dir = ROOT / "validation"
    card_dir = ROOT / "modelcards"
    gold_dir = ROOT / "golden"
    ckpt_dir = ROOT / "weights" / "checkpoints"
    for d in (val_dir, card_dir, gold_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    commit = _git_commit()
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    raw_manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    counts = {"production": 0, "preview": 0, "hidden": 0}
    bundle_entries = []

    for row in raw_manifest["models"]:
        pid = row["id"]
        val_file = val_dir / f"{pid}.json"
        ckpt_path = ckpt_dir / f"{pid}.pt"
        if resume and val_file.exists() and (gold_dir / f"{pid}.npz").exists() and (card_dir / f"{pid}.md").exists() and ckpt_path.exists():
            val_payload = json.loads(val_file.read_text(encoding="utf-8"))
            rel_status = val_payload["release_status"]
            counts[rel_status] += 1
            row["release_status"] = rel_status
            bundle_entries.append(
                {
                    "id": pid,
                    "name": row["name"],
                    "version": "0.1.0",
                    "file": f"checkpoints/{pid}.pt",
                    "sha256": val_payload["checkpoint_sha256"],
                    "size_bytes": ckpt_path.stat().st_size,
                    "release_status": rel_status,
                }
            )
            continue

        problem, model = registry.get(pid)
        spec = problem.spec

        if pid in TIER_A_HIGH_BUDGET_IDS:
            cfg = TrainConfig(
                steps=250,
                lr=3e-3,
                lbfgs_steps=10,
                seed=seed,
                batch_kwargs={"n_colloc": 64, "n_bc": 24, "n_ic": 24},
            )
        else:
            cfg = TrainConfig(
                steps=25,
                lr=3e-3,
                lbfgs_steps=0,
                seed=seed,
                batch_kwargs={"n_colloc": 32, "n_bc": 12, "n_ic": 12},
            )

        Trainer(model, problem, cfg).fit()
        rel_l2, res_norm = _evaluate_model(problem, model)

        ckpt_path = save_checkpoint(
            model,
            ckpt_dir / f"{pid}.pt",
            metadata={"id": pid, "name": spec.name, "tier": spec.tier, "status": spec.status},
        )
        ckpt_sha = _sha256_file(ckpt_path)

        g_inputs, g_outputs = _golden_inputs_and_outputs(problem, model)
        finite_ok = bool(np.isfinite(g_outputs).all()) and (rel_l2 is None or np.isfinite(rel_l2)) and np.isfinite(res_norm)
        met_target = bool(rel_l2 is not None and rel_l2 <= spec.target_rel_l2)

        if not finite_ok:
            rel_status = "hidden"
        elif spec.tier in {"A", "B"} and spec.status != "reduced" and met_target:
            rel_status = "production"
        else:
            rel_status = "preview"

        counts[rel_status] += 1
        row["release_status"] = rel_status
        spec_updated = spec.model_copy(update={"release_status": rel_status})

        val_payload = {
            "model_id": pid,
            "name": spec.name,
            "domain": spec.domain,
            "backbone": spec.backbone,
            "template": spec.template,
            "tier": spec.tier,
            "status": spec.status,
            "release_status": rel_status,
            "target_rel_l2": spec.target_rel_l2,
            "rel_l2": round(rel_l2, 6) if rel_l2 is not None else None,
            "residual_norm": round(res_norm, 8),
            "met_target": met_target,
            "git_commit": commit,
            "seed": seed,
            "date": date_str,
            "checkpoint_sha256": ckpt_sha,
        }
        (val_dir / f"{pid}.json").write_text(json.dumps(val_payload, indent=2), encoding="utf-8")
        np.savez(gold_dir / f"{pid}.npz", expected=g_outputs, **g_inputs)
        (card_dir / f"{pid}.md").write_text(_render_model_card(spec_updated, val_payload), encoding="utf-8")

        bundle_entries.append(
            {
                "id": pid,
                "name": spec.name,
                "version": "0.1.0",
                "file": f"checkpoints/{pid}.pt",
                "sha256": ckpt_sha,
                "size_bytes": ckpt_path.stat().st_size,
                "release_status": rel_status,
            }
        )
        if int(pid) % 20 == 0:
            print(f"[{pid}/120] {counts}", flush=True)

    MANIFEST_PATH.write_text(yaml.safe_dump(raw_manifest, sort_keys=False), encoding="utf-8")
    registry.load_manifest.cache_clear()
    (ROOT / "weights" / "bundle.json").write_text(
        json.dumps({"version": "0.1.0", "git_commit": commit, "models": bundle_entries}, indent=2),
        encoding="utf-8",
    )
    return counts


if __name__ == "__main__":
    summary = run_correctness_freeze()
    print("Freeze complete:", json.dumps(summary))
