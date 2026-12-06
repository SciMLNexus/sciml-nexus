"""FastAPI product monolith for sciml-nexus: /v1 product API, legacy endpoints, static UI, worker."""

from __future__ import annotations

import os
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sciml_nexus import registry
from sciml_nexus.core.runtime import ModelCache, parse_hot_set_env
from sciml_nexus.product.billing import billing_router
from sciml_nexus.product.config import Settings, load_settings
from sciml_nexus.product.db import build_engine, init_db, seed_demo_data
from sciml_nexus.product.license import verify_license_file
from sciml_nexus.product.metrics import API_ERRORS, metrics_router, setup_otel
from sciml_nexus.product.security import (
    ApiError,
    BodySizeLimitMiddleware,
    RequestContextAndSecurityMiddleware,
    TokenBucketLimiter,
    emit_json_log,
)
from sciml_nexus.product.v1_router import v1_router
from sciml_nexus.product.worker import run_worker_loop

MAX_POINTS_PER_CALL = int(os.environ.get("SCIML_MAX_POINTS_PER_CALL", "8192"))


class PointsRequest(BaseModel):
    points: list[list[float]]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build configured FastAPI monolith instance cleanly for serving or isolated testing."""
    cfg = settings or load_settings()
    engine = build_engine(cfg.database_url)
    session_factory = init_db(engine)
    if cfg.seed_demo:
        seed_demo_data(session_factory, cfg.api_key_pepper)

    stop_worker = threading.Event()
    worker_thread: threading.Thread | None = None

    @asynccontextmanager
    async def _lifespan(application: FastAPI):
        nonlocal worker_thread
        torch.set_num_threads(int(os.environ.get("SCIML_TORCH_THREADS", "1")))
        ckpt_dir = Path(getattr(application.state, "ckpt_dir", cfg.ckpt_dir))
        existing_cache = getattr(application.state, "model_cache", None)
        if not isinstance(existing_cache, ModelCache) or existing_cache.ckpt_dir != ckpt_dir:
            cache = ModelCache(
                ckpt_dir=ckpt_dir,
                max_models=cfg.model_cache_size,
                bundle_path=cfg.bundle_path,
                exported_dir=cfg.exported_dir,
                strict_hash=cfg.strict_checkpoint_hash,
            )
            application.state.model_cache = cache
        else:
            cache = existing_cache
        if cfg.preload_on_startup:
            cache.preload(parse_hot_set_env())
        if cfg.embedded_worker and os.environ.get("SCIML_DISABLE_EMBEDDED_WORKER_FOR_TESTS", "0") != "1":
            worker_thread = threading.Thread(
                target=run_worker_loop,
                args=(session_factory, cache, cfg, stop_worker, 0.25),
                daemon=True,
                name="sciml-embedded-worker",
            )
            worker_thread.start()
        yield
        stop_worker.set()
        if worker_thread is not None and worker_thread.is_alive():
            worker_thread.join(timeout=2.0)

    application = FastAPI(title="sciml-nexus Product API", version="0.1.0", lifespan=_lifespan)
    application.state.settings = cfg
    application.state.engine = engine
    application.state.session_factory = session_factory
    application.state.ckpt_dir = cfg.ckpt_dir
    application.state.license_status = verify_license_file(cfg.license_file, cfg.secret_key)
    application.state.otel_active = setup_otel(cfg.otel_enabled)
    application.state.rate_limiter = TokenBucketLimiter(rate_per_minute=cfg.rate_limit_rpm)
    application.state.infer_semaphore = threading.BoundedSemaphore(cfg.max_concurrent_infer)
    application.state.model_cache = ModelCache(
        ckpt_dir=cfg.ckpt_dir,
        max_models=cfg.model_cache_size,
        bundle_path=cfg.bundle_path,
        exported_dir=cfg.exported_dir,
        strict_hash=cfg.strict_checkpoint_hash,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "X-API-Key", "Content-Type", "Idempotency-Key", "X-Request-Id"],
    )
    application.add_middleware(BodySizeLimitMiddleware, max_bytes=cfg.max_body_bytes)
    application.add_middleware(RequestContextAndSecurityMiddleware, cookie_secure=cfg.cookie_secure)

    @application.exception_handler(ApiError)
    async def _handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        rid = getattr(request.state, "request_id", uuid.uuid4().hex)
        detail = exc.detail if isinstance(exc.detail, dict) else {"code": "API_ERROR", "message": str(exc.detail)}
        API_ERRORS.labels(code=str(detail.get("code", "API_ERROR")), model_id=str(getattr(request.state, "model_id", "none"))).inc()
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {**detail, "request_id": rid}},
            headers=exc.headers,
        )

    @application.exception_handler(HTTPException)
    async def _handle_http_exc(request: Request, exc: HTTPException) -> JSONResponse:
        if not request.url.path.startswith("/v1"):
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=exc.headers)
        rid = getattr(request.state, "request_id", uuid.uuid4().hex)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": f"HTTP_{exc.status_code}", "message": str(exc.detail), "request_id": rid}},
            headers=exc.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def _handle_validation_exc(request: Request, exc: RequestValidationError) -> JSONResponse:
        rid = getattr(request.state, "request_id", uuid.uuid4().hex)
        if not request.url.path.startswith("/v1"):
            return JSONResponse(status_code=422, content={"detail": exc.errors()})
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed",
                    "details": exc.errors(),
                    "request_id": rid,
                }
            },
        )

    @application.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        rid = getattr(request.state, "request_id", uuid.uuid4().hex)
        emit_json_log("unhandled_exception", request_id=rid, path=request.url.path, exc_type=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "INTERNAL_ERROR", "message": "Internal server error", "request_id": rid}},
        )

    application.include_router(v1_router)
    application.include_router(billing_router)
    application.include_router(metrics_router)

    # Legacy compatibility routes preserved for CLI/Phase-1/Phase-2 tests
    def _ckpt_path(model_id: str) -> Path:
        ckpt_dir = Path(getattr(application.state, "ckpt_dir", Path("checkpoints")))
        return ckpt_dir / f"{model_id}.pt"

    def _get_cache() -> ModelCache:
        ckpt_dir = Path(getattr(application.state, "ckpt_dir", Path("checkpoints")))
        cache = getattr(application.state, "model_cache", None)
        if cache is None or cache.ckpt_dir != ckpt_dir:
            cache = ModelCache(ckpt_dir=ckpt_dir, max_models=cfg.model_cache_size)
            application.state.model_cache = cache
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

    def _validate_legacy_points(spec: Any, points: list[list[float]]) -> torch.Tensor:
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

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/models")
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

    @application.get("/models/{model_id}")
    def get_model_info(model_id: str) -> dict[str, Any]:
        try:
            spec = registry.get_spec(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown model id: {model_id}") from exc
        data = spec.model_dump()
        data["trained"] = _ckpt_path(spec.id).exists()
        return data

    @application.post("/predict/{model_id}")
    def predict(model_id: str, req: PointsRequest) -> dict[str, Any]:
        problem, entry = _load_trained(model_id)
        x = _validate_legacy_points(problem.spec, req.points)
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

    @application.post("/residual/{model_id}")
    def residual(model_id: str, req: PointsRequest) -> dict[str, Any]:
        problem, entry = _load_trained(model_id)
        x = _validate_legacy_points(problem.spec, req.points).requires_grad_(True)
        res_dict = problem.residuals(entry.model, x)
        return {
            "id": problem.spec.id,
            "name": problem.spec.name,
            "tier": problem.spec.tier,
            "status": problem.spec.status,
            "release_status": problem.spec.release_status,
            "residuals": {k: v.detach().tolist() for k, v in res_dict.items()},
        }

    if cfg.web_dist_dir.exists():
        application.mount("/", StaticFiles(directory=str(cfg.web_dist_dir), html=True), name="web-ui")

    return application


app = create_app()
_MODEL_CACHE = app.state.model_cache
