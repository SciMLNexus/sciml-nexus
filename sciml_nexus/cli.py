"""Typer CLI for sciml-nexus (list, info, train, eval, export, serve)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import typer

from sciml_nexus import registry
from sciml_nexus.core.trainer import TrainConfig, Trainer, load_checkpoint, save_checkpoint

app = typer.Typer(name="sciml", help="sciml-nexus: 120 declarative SciML models CLI")


@app.command("list")
def cmd_list(
    domain: Optional[str] = typer.Option(None, help="Filter by domain"),
    backbone: Optional[str] = typer.Option(None, help="Filter by backbone"),
    tier: Optional[str] = typer.Option(None, help="Filter by tier (A|B|C)"),
) -> None:
    """List registered models with backbone, tier, and status."""
    specs = registry.list_specs(domain=domain, backbone=backbone, tier=tier)
    for s in specs:
        typer.echo(
            f"{s.id} | {s.name:34s} | {s.domain:16s} | {s.backbone:12s} | tier={s.tier} | status={s.status} | release={s.release_status}"
        )
    typer.echo(f"Total: {len(specs)}")


@app.command("info")
def cmd_info(model_id: str) -> None:
    """Show full manifest metadata for a model ID."""
    spec = registry.get_spec(model_id)
    typer.echo(json.dumps(spec.model_dump(), indent=2))


@app.command("train")
def cmd_train(
    model_id: str,
    steps: int = typer.Option(100, help="Number of AdamW steps"),
    lr: float = typer.Option(2e-3, help="Learning rate"),
    seed: int = typer.Option(42, help="Random seed"),
    out: Path = typer.Option(Path("checkpoints"), help="Checkpoint output directory"),
) -> None:
    """Train a model and save its checkpoint."""
    problem, model = registry.get(model_id)
    trainer = Trainer(model, problem, TrainConfig(steps=steps, lr=lr, seed=seed))
    hist = trainer.fit()
    ckpt_path = save_checkpoint(
        model,
        out / f"{problem.spec.id}.pt",
        metadata={
            "id": problem.spec.id,
            "name": problem.spec.name,
            "tier": problem.spec.tier,
            "status": problem.spec.status,
            "best_loss": hist.best_loss,
            "steps": len(hist.losses),
        },
    )
    typer.echo(
        json.dumps(
            {
                "id": problem.spec.id,
                "name": problem.spec.name,
                "tier": problem.spec.tier,
                "status": problem.spec.status,
                "best_loss": hist.best_loss,
                "checkpoint": str(ckpt_path),
            }
        )
    )


@app.command("eval")
def cmd_eval(
    model_id: str,
    ckpt: Path = typer.Option(..., exists=True, help="Path to saved checkpoint"),
) -> None:
    """Evaluate a trained checkpoint against reference or data batch."""
    problem, model = registry.get(model_id)
    load_checkpoint(model, ckpt)
    model.eval()

    rel_l2 = None
    mse = None
    if problem.spec.backbone.startswith("pinn") or problem.spec.backbone == "pikan":
        x = problem.sample(64, kind="data", seed=99, dtype=torch.float32)
        with torch.no_grad():
            pred = model(x)
            ref = problem.reference(x)
        if ref is not None:
            mse = float(torch.mean((pred - ref) ** 2).item())
            denom = float(torch.norm(ref).item())
            rel_l2 = float((torch.norm(pred - ref) / max(denom, 1e-8)).item())
    else:
        batch = problem.make_batch(seed=99)
        with torch.no_grad():
            loss, _ = model.compute_loss(problem, batch)
        mse = float(loss.item())

    typer.echo(
        json.dumps(
            {
                "id": problem.spec.id,
                "name": problem.spec.name,
                "tier": problem.spec.tier,
                "status": problem.spec.status,
                "mse": mse,
                "rel_l2": rel_l2,
            }
        )
    )


@app.command("export")
def cmd_export(
    model_id: str,
    format: str = typer.Option("torchscript", help="torchscript|onnx"),
    ckpt: Optional[Path] = typer.Option(None, help="Optional checkpoint to load"),
    out: Path = typer.Option(Path("exports"), help="Export directory"),
) -> None:
    """Export model to TorchScript or probe ONNX."""
    problem, model = registry.get(model_id)
    if ckpt is not None:
        load_checkpoint(model, ckpt)
    report = model.export(out, try_onnx=(format.lower() == "onnx" or True))
    typer.echo(
        json.dumps(
            {
                "id": problem.spec.id,
                "tier": problem.spec.tier,
                "status": problem.spec.status,
                "torchscript_status": report.torchscript_status,
                "onnx_status": report.onnx_status,
                "max_abs_diff": report.max_abs_diff,
                "artifacts": report.artifact_paths,
                "notes": report.notes,
            }
        )
    )


@app.command("serve")
def cmd_serve(
    port: int = typer.Option(8000, help="Port to serve FastAPI"),
    host: str = typer.Option("127.0.0.1", help="Host address"),
    ckpt_dir: Path = typer.Option(Path("checkpoints"), help="Checkpoint directory"),
) -> None:
    """Start the FastAPI inference and residual service."""
    import os
    import uvicorn

    os.environ["SCIML_CKPT_DIR"] = str(ckpt_dir)
    uvicorn.run("sciml_nexus.api:app", host=host, port=port, reload=False)
