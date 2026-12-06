"""FastAPI service for sciml-nexus with bounds validation and lazy checkpoint loading."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from sciml_nexus import registry
from sciml_nexus.core.runtime import ModelCache, parse_hot_set_env

MAX_POINTS_PER_CALL = int(os.environ.get("SCIML_MAX_POINTS_PER_CALL", "8192"))


@asynccontextmanager
async def _lifespan(application: FastAPI):
    ckpt_dir = Path(getattr(application.state, "ckpt_dir", Path("checkpoints")))
    cache: ModelCache = getattr(application.state, "model_cache", None)
    if cache is None or cache.ckpt_dir != ckpt_dir:
        cache = ModelCache(
            ckpt_dir=ckpt_dir,
            max_models=int(os.environ.get("SCIML_MODEL_CACHE_SIZE", "32")),
        )
        application.state.model_cache = cache
    if os.environ.get("SCIML_PRELOAD_ON_STARTUP", "1") == "1":
        cache.preload(parse_hot_set_env())
    yield


app = FastAPI(title="sciml-nexus API", version="0.1.0", lifespan=_lifespan)
app.state.ckpt_dir = Path(os.environ.get("SCIML_CKPT_DIR", "checkpoints"))
app.state.model_cache = ModelCache(
    ckpt_dir=app.state.ckpt_dir,
    max_models=int(os.environ.get("SCIML_MODEL_CACHE_SIZE", "32")),
)
_MODEL_CACHE = app.state.model_cache


class PointsRequest(BaseModel):
    points: list[list[float]]


def _ckpt_path(model_id: str) -> Path:
    ckpt_dir = Path(getattr(app.state, "ckpt_dir", Path("checkpoints")))
    return ckpt_dir / f"{model_id}.pt"


def _get_cache() -> ModelCache:
    global _MODEL_CACHE
    ckpt_dir = Path(getattr(app.state, "ckpt_dir", Path("checkpoints")))
    cache = getattr(app.state, "model_cache", None)
    if cache is None or cache.ckpt_dir != ckpt_dir:
        cache = ModelCache(
            ckpt_dir=ckpt_dir,
            max_models=int(os.environ.get("SCIML_MODEL_CACHE_SIZE", "32")),
        )
        app.state.model_cache = cache
        _MODEL_CACHE = cache
    return cache


def _load_trained(model_id: str) -> tuple[Any, Any]:
    try:
        spec = registry.get_spec(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown model id: {model_id}") from exc

    ckpt = _ckpt_path(spec.id)
    if not ckpt.exists():
        raise HTTPException(
            status_code=409,
            detail={
                "error": "not_trained",
                "id": spec.id,
                "tier": spec.tier,
                "status": spec.status,
                "message": f"Model {spec.id} has no checkpoint at {ckpt}",
            },
        )
    entry = _get_cache().get_or_load(spec.id)
    return entry.problem, entry


def _validate_points(spec: Any, points: list[list[float]]) -> torch.Tensor:
    if not points:
        raise HTTPException(status_code=422, detail="points must be non-empty")
    if len(points) > MAX_POINTS_PER_CALL:
        raise HTTPException(
            status_code=422,
            detail=f"points count {len(points)} exceeds max allowed {MAX_POINTS_PER_CALL}",
        )
    keys = spec.coord_keys
    expected_dim = len(keys)
    for row_idx, row in enumerate(points):
        if len(row) != expected_dim:
            raise HTTPException(
                status_code=422,
                detail=f"Row {row_idx} has dim {len(row)}, expected {expected_dim} ({keys})",
            )
        for col_idx, k in enumerate(keys):
            lo, hi = spec.bounds[k]
            val = row[col_idx]
            if val < lo - 1e-6 or val > hi + 1e-6:
                raise HTTPException(
                    status_code=422,
                    detail=f"Coordinate '{k}'={val} at row {row_idx} outside bounds [{lo}, {hi}]",
                )
    return torch.tensor(points, dtype=torch.float32)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models")
def list_models(
    domain: str | None = None,
    backbone: str | None = None,
    tier: str | None = None,
) -> list[dict[str, Any]]:
    specs = registry.list_specs(domain=domain, backbone=backbone, tier=tier)
    return [
        {
            "id": s.id,
            "name": s.name,
            "domain": s.domain,
            "backbone": s.backbone,
            "tier": s.tier,
            "status": s.status,
            "release_status": s.release_status,
            "trained": _ckpt_path(s.id).exists(),
        }
        for s in specs
    ]


@app.get("/models/{model_id}")
def get_model_info(model_id: str) -> dict[str, Any]:
    try:
        spec = registry.get_spec(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown model id: {model_id}") from exc
    data = spec.model_dump()
    data["trained"] = _ckpt_path(spec.id).exists()
    return data


@app.post("/predict/{model_id}")
def predict(model_id: str, req: PointsRequest) -> dict[str, Any]:
    problem, entry = _load_trained(model_id)
    x = _validate_points(problem.spec, req.points)
    preds = entry.predict_raw(x)
    return {
        "id": problem.spec.id,
        "name": problem.spec.name,
        "tier": problem.spec.tier,
        "status": problem.spec.status,
        "release_status": problem.spec.release_status,
        "runtime": entry.runtime_kind,
        "outputs": problem.spec.outputs,
        "predictions": preds.tolist(),
    }


@app.post("/residual/{model_id}")
def residual(model_id: str, req: PointsRequest) -> dict[str, Any]:
    problem, entry = _load_trained(model_id)
    x = _validate_points(problem.spec, req.points).requires_grad_(True)
    res_dict = problem.residuals(entry.model, x)
    return {
        "id": problem.spec.id,
        "name": problem.spec.name,
        "tier": problem.spec.tier,
        "status": problem.spec.status,
        "release_status": problem.spec.release_status,
        "residuals": {k: v.detach().tolist() for k, v in res_dict.items()},
    }
