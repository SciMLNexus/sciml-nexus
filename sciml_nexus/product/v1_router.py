"""Versioned /v1 Product API router with multi-tenant isolation, RBAC, metering, and admin controls."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from sciml_nexus import registry
from sciml_nexus.core.runtime import ModelCache
from sciml_nexus.product.billing import enforce_free_tier_guards
from sciml_nexus.product.config import Settings, get_settings
from sciml_nexus.product.db import ModelOverride, Organization, TenantDAL, User, utcnow
from sciml_nexus.product.license import LicenseStatus, verify_license_file
from sciml_nexus.product.metrics import ORG_USAGE_UNITS, PREDICT_LATENCY, compute_business_metrics
from sciml_nexus.product.schemas import (
    ApiKeyCreateRequest,
    JobCreateRequest,
    ModelOverrideRequest,
    OidcSandboxLoginRequest,
    PredictRequest,
    build_input_schema_doc,
    validate_v1_points,
)
from sciml_nexus.product.security import (
    ApiError,
    Principal,
    authenticate_request,
    enforce_rate_limit,
    issue_session_token,
    require_role,
)

v1_router = APIRouter(prefix="/v1", tags=["v1"])


@lru_cache(maxsize=1)
def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _load_validation_summary(settings: Settings, model_id: str) -> dict[str, Any]:
    val_path = settings.validation_dir / f"{model_id}.json"
    if not val_path.exists():
        return {}
    try:
        return json.loads(val_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_model_card(settings: Settings, model_id: str) -> str:
    card_path = settings.modelcards_dir / f"{model_id}.md"
    if not card_path.exists():
        return ""
    return card_path.read_text(encoding="utf-8")


def _get_overrides_map(db: Session) -> dict[str, ModelOverride]:
    rows = db.scalars(select(ModelOverride)).all()
    return {r.model_id: r for r in rows}


def _effective_status(spec: Any, override: ModelOverride | None) -> tuple[str, bool]:
    rel = override.release_status if (override and override.release_status) else spec.release_status
    killed = bool(override.killed) if override else False
    return rel, killed


@v1_router.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "live"}


@v1_router.get("/health/ready")
def health_ready(request: Request) -> dict[str, Any]:
    session_factory = request.app.state.session_factory
    try:
        with session_factory() as db:
            db.execute(text("SELECT 1"))
    except Exception as exc:
        raise ApiError(503, "DB_UNAVAILABLE", f"Database readiness check failed: {exc}") from exc

    specs = registry.load_manifest()
    if len(specs) < 120:
        raise ApiError(503, "MANIFEST_INCOMPLETE", "Model manifest incomplete")

    cache: ModelCache = request.app.state.model_cache
    return {
        "status": "ready",
        "database": "ok",
        "models_registered": len(specs),
        "cache": cache.stats(),
    }


@v1_router.get("/version")
def version() -> dict[str, Any]:
    return {
        "name": "sciml-nexus",
        "version": "0.1.0",
        "api_version": "v1",
        "git_commit": _git_commit(),
        "model_count": len(registry.load_manifest()),
    }


@v1_router.get("/license")
def license_status_v1(request: Request) -> dict[str, Any]:
    lic: LicenseStatus = getattr(request.app.state, "license_status", verify_license_file(None, ""))
    return {
        "configured": lic.configured,
        "valid": lic.valid,
        "mode": lic.mode,
        "org": lic.org,
        "expires_at": lic.expires_at,
        "allowed_models": lic.allowed_models,
        "seat_count": lic.seat_count,
        "warning": lic.warning,
    }


def _ensure_license_writable(request: Request) -> None:
    lic: LicenseStatus | None = getattr(request.app.state, "license_status", None)
    if lic is not None and lic.configured and lic.mode == "read_only":
        raise ApiError(
            402,
            "LICENSE_READ_ONLY",
            lic.warning or "Self-hosted license expired or invalid; mutations disabled in read-only mode",
        )


@v1_router.post("/auth/oidc/login")
def oidc_login(request: Request, body: OidcSandboxLoginRequest, response: Response) -> dict[str, Any]:
    """OIDC login entrypoint; in local-sandbox issues a signed HttpOnly session cookie."""
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    if settings.oidc_issuer != "local-sandbox":
        return {
            "mode": "external_oidc",
            "authorize_url": f"{settings.oidc_issuer}/authorize?client_id={settings.oidc_client_id}&response_type=code",
        }

    with request.app.state.session_factory() as db:
        user = db.scalar(select(User).where(User.email == body.email))
        if user is None:
            org = db.scalar(select(Organization).where(Organization.id == body.org_id))
            if org is None:
                org = Organization(id=body.org_id, name=f"Org {body.org_id}", plan="free", status="active")
                db.add(org)
                db.flush()
            user = User(
                id=f"usr_{uuid.uuid4().hex[:12]}",
                org_id=org.id,
                email=body.email,
                name=body.email.split("@")[0],
                role=body.role,
                email_verified=True,
                oidc_sub=f"sandbox-{uuid.uuid4().hex[:8]}",
            )
            db.add(user)
            db.flush()
        token = issue_session_token(user, settings)
        TenantDAL(db, user.org_id).log_audit(
            actor_id=user.id,
            actor_type="user",
            action="auth.oidc_login",
            resource=f"user/{user.id}",
            ip_address=request.client.host if request.client else "unknown",
        )
        db.commit()

    response.set_cookie(
        key="sciml_session",
        value=token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=86400,
    )
    return {
        "mode": "local-sandbox",
        "user": {"id": user.id, "org_id": user.org_id, "email": user.email, "role": user.role},
        "access_token": token,
    }


@v1_router.post("/auth/oidc/callback")
def oidc_callback(request: Request, code: str = "sandbox-ok", response: Response = Response()) -> dict[str, Any]:
    """OIDC callback handler (sandbox mode exchanges code for demo user session)."""
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    if settings.oidc_issuer != "local-sandbox":
        raise ApiError(501, "OIDC_CALLBACK_EXTERNAL", "Configure OIDC token endpoint exchange for external IdP")
    with request.app.state.session_factory() as db:
        user = db.scalar(select(User).where(User.id == "usr_demo_owner"))
        if user is None:
            raise ApiError(404, "USER_NOT_FOUND", "Demo user missing")
        tok = issue_session_token(user, settings)
    response.set_cookie("sciml_session", tok, httponly=True, secure=settings.cookie_secure, samesite="lax", max_age=86400)
    return {"authenticated": True, "code": code, "user_id": user.id, "org_id": user.org_id}


@v1_router.post("/auth/logout")
def auth_logout(response: Response) -> dict[str, bool]:
    response.delete_cookie("sciml_session")
    return {"logged_out": True}


@v1_router.get("/auth/me")
def auth_me(principal: Principal = Depends(authenticate_request)) -> dict[str, Any]:
    return {
        "org_id": principal.org_id,
        "actor_id": principal.actor_id,
        "actor_type": principal.actor_type,
        "role": principal.role,
        "scopes": list(principal.scopes),
        "email": principal.email,
    }


@v1_router.get("/models")
def list_v1_models(
    request: Request,
    domain: str | None = None,
    backbone: str | None = None,
    tier: str | None = None,
    release_status: str | None = None,
    search: str | None = None,
    include_hidden: bool = False,
) -> dict[str, Any]:
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    ckpt_dir = Path(getattr(request.app.state, "ckpt_dir", settings.ckpt_dir))
    specs = registry.list_specs(domain=domain, backbone=backbone, tier=tier)
    with request.app.state.session_factory() as db:
        overrides = _get_overrides_map(db)

    items = []
    q = search.strip().lower() if search else None
    for s in specs:
        eff_rel, killed = _effective_status(s, overrides.get(s.id))
        if not include_hidden and (eff_rel == "hidden" or killed):
            continue
        if release_status and eff_rel != release_status:
            continue
        if q and (q not in s.id.lower() and q not in s.name.lower() and q not in s.domain.lower() and q not in s.backbone.lower()):
            continue
        val = _load_validation_summary(settings, s.id)
        items.append(
            {
                "id": s.id,
                "name": s.name,
                "domain": s.domain,
                "backbone": s.backbone,
                "template": s.template,
                "tier": s.tier,
                "status": s.status,
                "release_status": eff_rel,
                "killed": killed,
                "target_rel_l2": s.target_rel_l2,
                "rel_l2": val.get("rel_l2"),
                "met_target": val.get("met_target"),
                "inputs": s.inputs,
                "outputs": s.outputs,
                "trained": (ckpt_dir / f"{s.id}.pt").exists(),
            }
        )
    return {"models": items, "total": len(items)}


@v1_router.get("/models/{model_id}")
def get_v1_model(request: Request, model_id: str) -> dict[str, Any]:
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    ckpt_dir = Path(getattr(request.app.state, "ckpt_dir", settings.ckpt_dir))
    try:
        spec = registry.get_spec(model_id)
    except KeyError as exc:
        raise ApiError(404, "MODEL_NOT_FOUND", f"Unknown model id: {model_id}") from exc

    with request.app.state.session_factory() as db:
        override = db.scalar(select(ModelOverride).where(ModelOverride.model_id == spec.id))
    eff_rel, killed = _effective_status(spec, override)
    val = _load_validation_summary(settings, spec.id)
    card = _load_model_card(settings, spec.id)
    return {
        "model_id": spec.id,
        "model_version": "0.1.0",
        "spec": spec.model_dump(),
        "release_status": eff_rel,
        "killed": killed,
        "validation": val,
        "model_card": card,
        "input_schema": build_input_schema_doc(spec),
        "trained": (ckpt_dir / f"{spec.id}.pt").exists(),
    }


def _check_model_available(request: Request, model_id: str) -> tuple[Any, dict[str, Any], str]:
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    ckpt_dir = Path(getattr(request.app.state, "ckpt_dir", settings.ckpt_dir))
    try:
        spec = registry.get_spec(model_id)
    except KeyError as exc:
        raise ApiError(404, "MODEL_NOT_FOUND", f"Unknown model id: {model_id}") from exc

    request.state.model_id = spec.id
    with request.app.state.session_factory() as db:
        override = db.scalar(select(ModelOverride).where(ModelOverride.model_id == spec.id))
    eff_rel, killed = _effective_status(spec, override)
    if killed or eff_rel == "hidden":
        raise ApiError(
            503,
            "MODEL_DISABLED",
            f"Model {spec.id} is currently quarantined or disabled",
            details={"release_status": eff_rel, "killed": killed},
        )
    if not (ckpt_dir / f"{spec.id}.pt").exists():
        raise ApiError(409, "MODEL_NOT_TRAINED", f"Checkpoint missing for model {spec.id}")
    val = _load_validation_summary(settings, spec.id)
    return spec, val, eff_rel


@v1_router.post("/models/{model_id}/predict")
def predict_v1(
    request: Request,
    model_id: str,
    body: PredictRequest,
    principal: Principal = Depends(require_role({"owner", "admin", "member"}, required_scope="predict")),
) -> dict[str, Any]:
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    spec, val, eff_rel = _check_model_available(request, model_id)
    client_ip = request.client.host if request.client else None
    with request.app.state.session_factory() as db:
        org_pre = TenantDAL(db, principal.org_id).get_org()
        enforce_free_tier_guards(db, org_pre, principal.actor_id, len(body.points), client_ip)
    sem = request.app.state.infer_semaphore
    if not sem.acquire(blocking=False):
        raise ApiError(503, "SERVER_BUSY", "Inference concurrency capacity reached; retry shortly", headers={"Retry-After": "2"})

    t0 = time.perf_counter()
    try:
        x, extrapolating = validate_v1_points(
            spec,
            body.points,
            max_points=settings.max_points_per_call,
            allow_extrapolation=body.allow_extrapolation,
        )
        cache: ModelCache = request.app.state.model_cache
        try:
            entry = cache.get_or_load(spec.id)
        except ValueError as exc:
            raise ApiError(503, "CHECKPOINT_INTEGRITY_FAILED", str(exc)) from exc
        preds = entry.predict_raw(x)
    finally:
        sem.release()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    compute_s = latency_ms / 1000.0
    rid = getattr(request.state, "request_id", uuid.uuid4().hex)

    with request.app.state.session_factory() as db:
        dal = TenantDAL(db, principal.org_id)
        org = dal.get_org()
        plan = org.plan if org else "free"
        dal.record_usage(
            model_id=spec.id,
            event_type="predict",
            units=len(body.points),
            compute_seconds=compute_s,
            request_id=rid,
            user_id=principal.actor_id,
            api_key_id=principal.api_key_id,
            client_ip=request.client.host if request.client else None,
        )
        db.commit()

    PREDICT_LATENCY.labels(model_id=spec.id, runtime=entry.runtime_kind).observe(compute_s)
    ORG_USAGE_UNITS.labels(org_id=principal.org_id, plan=plan, model_id=spec.id).inc(len(body.points))

    return {
        "model_id": spec.id,
        "model_version": "0.1.0",
        "tier": spec.tier,
        "status": spec.status,
        "release_status": eff_rel,
        "request_id": rid,
        "latency_ms": latency_ms,
        "runtime": entry.runtime_kind,
        "extrapolating": extrapolating,
        "validity": {
            "in_domain": not extrapolating,
            "target_rel_l2": spec.target_rel_l2,
            "measured_rel_l2": val.get("rel_l2"),
            "met_target": val.get("met_target"),
            "residual_norm": val.get("residual_norm"),
        },
        "outputs": spec.outputs,
        "predictions": preds.tolist(),
    }


@v1_router.post("/models/{model_id}/residual")
def residual_v1(
    request: Request,
    model_id: str,
    body: PredictRequest,
    principal: Principal = Depends(require_role({"owner", "admin", "member"}, required_scope="predict")),
) -> dict[str, Any]:
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    spec, val, eff_rel = _check_model_available(request, model_id)
    client_ip = request.client.host if request.client else None
    with request.app.state.session_factory() as db:
        org_pre = TenantDAL(db, principal.org_id).get_org()
        enforce_free_tier_guards(db, org_pre, principal.actor_id, len(body.points), client_ip)
    sem = request.app.state.infer_semaphore
    if not sem.acquire(blocking=False):
        raise ApiError(503, "SERVER_BUSY", "Inference concurrency capacity reached; retry shortly", headers={"Retry-After": "2"})

    t0 = time.perf_counter()
    try:
        x, extrapolating = validate_v1_points(
            spec,
            body.points,
            max_points=settings.max_points_per_call,
            allow_extrapolation=body.allow_extrapolation,
        )
        cache: ModelCache = request.app.state.model_cache
        entry = cache.get_or_load(spec.id)
        x_req = x.requires_grad_(True)
        res_dict = entry.problem.residuals(entry.model, x_req)
        res_out = {k: v.detach().tolist() for k, v in res_dict.items()}
    finally:
        sem.release()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    rid = getattr(request.state, "request_id", uuid.uuid4().hex)
    with request.app.state.session_factory() as db:
        TenantDAL(db, principal.org_id).record_usage(
            model_id=spec.id,
            event_type="residual",
            units=len(body.points),
            compute_seconds=latency_ms / 1000.0,
            request_id=rid,
            user_id=principal.actor_id,
            api_key_id=principal.api_key_id,
            client_ip=request.client.host if request.client else None,
        )
        db.commit()

    return {
        "model_id": spec.id,
        "model_version": "0.1.0",
        "tier": spec.tier,
        "status": spec.status,
        "release_status": eff_rel,
        "request_id": rid,
        "latency_ms": latency_ms,
        "extrapolating": extrapolating,
        "validity": {"in_domain": not extrapolating, "measured_rel_l2": val.get("rel_l2")},
        "residuals": res_out,
    }


@v1_router.post("/jobs", status_code=202)
def create_job_v1(
    request: Request,
    body: JobCreateRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    principal: Principal = Depends(require_role({"owner", "admin", "member"}, required_scope="jobs")),
) -> dict[str, Any]:
    _ensure_license_writable(request)
    spec, _, _ = _check_model_available(request, body.model_id)
    idem = idempotency_key or body.idempotency_key
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    if body.job_type == "predict_batch":
        validate_v1_points(
            spec,
            body.points,
            max_points=max(settings.max_points_per_call, 50_000),
            allow_extrapolation=body.allow_extrapolation,
        )

    with request.app.state.session_factory() as db:
        dal = TenantDAL(db, principal.org_id)
        job, created = dal.create_job(
            created_by=principal.actor_id,
            model_id=spec.id,
            job_type=body.job_type,
            payload={
                "points": body.points,
                "allow_extrapolation": body.allow_extrapolation,
                "steps": body.steps,
            },
            idempotency_key=idem,
            webhook_url=body.webhook_url,
            webhook_secret=body.webhook_secret,
            timeout_s=settings.job_timeout_s,
        )
        if created:
            dal.log_audit(
                actor_id=principal.actor_id,
                actor_type=principal.actor_type,
                action="job.created",
                resource=f"job/{job.id}",
                ip_address=request.client.host if request.client else "unknown",
                metadata={"model_id": spec.id, "job_type": body.job_type, "idempotency_key": idem},
            )
        db.commit()

    return {
        "job_id": job.id,
        "org_id": job.org_id,
        "model_id": job.model_id,
        "job_type": job.job_type,
        "status": job.status,
        "idempotent_replay": not created,
        "created_at": job.created_at.isoformat(),
    }


@v1_router.get("/jobs")
def list_jobs_v1(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(enforce_rate_limit),
) -> dict[str, Any]:
    with request.app.state.session_factory() as db:
        jobs = TenantDAL(db, principal.org_id).list_jobs(limit=limit)
    return {
        "jobs": [
            {
                "job_id": j.id,
                "model_id": j.model_id,
                "job_type": j.job_type,
                "status": j.status,
                "compute_seconds": j.compute_seconds,
                "created_at": j.created_at.isoformat(),
                "finished_at": j.finished_at.isoformat() if j.finished_at else None,
                "error": j.error,
            }
            for j in jobs
        ]
    }


@v1_router.get("/jobs/{job_id}")
def get_job_v1(
    request: Request,
    job_id: str,
    principal: Principal = Depends(enforce_rate_limit),
) -> dict[str, Any]:
    with request.app.state.session_factory() as db:
        job = TenantDAL(db, principal.org_id).get_job(job_id)
    if job is None:
        raise ApiError(404, "JOB_NOT_FOUND", f"Job {job_id} not found for organization")
    return {
        "job_id": job.id,
        "org_id": job.org_id,
        "model_id": job.model_id,
        "job_type": job.job_type,
        "status": job.status,
        "attempts": job.attempts,
        "compute_seconds": job.compute_seconds,
        "result": json.loads(job.result_json) if job.result_json else None,
        "error": job.error,
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


@v1_router.get("/usage")
def get_usage_v1(
    request: Request,
    principal: Principal = Depends(enforce_rate_limit),
) -> dict[str, Any]:
    with request.app.state.session_factory() as db:
        summary = TenantDAL(db, principal.org_id).usage_summary()
        org = TenantDAL(db, principal.org_id).get_org()
    summary["plan"] = org.plan if org else "free"
    return summary


@v1_router.get("/keys")
def list_keys_v1(
    request: Request,
    principal: Principal = Depends(enforce_rate_limit),
) -> dict[str, Any]:
    with request.app.state.session_factory() as db:
        keys = TenantDAL(db, principal.org_id).list_api_keys()
    return {
        "keys": [
            {
                "id": k.id,
                "name": k.name,
                "key_prefix": k.key_prefix,
                "scopes": json.loads(k.scopes_json or "[]"),
                "revoked_at": k.revoked_at.isoformat() if k.revoked_at else None,
                "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
                "created_at": k.created_at.isoformat(),
            }
            for k in keys
        ]
    }


@v1_router.post("/keys", status_code=201)
def create_key_v1(
    request: Request,
    body: ApiKeyCreateRequest,
    principal: Principal = Depends(require_role({"owner", "admin", "member"})),
) -> dict[str, Any]:
    _ensure_license_writable(request)
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    with request.app.state.session_factory() as db:
        dal = TenantDAL(db, principal.org_id)
        row, raw_secret = dal.create_api_key(
            user_id=principal.actor_id,
            name=body.name,
            scopes=body.scopes,
            pepper=settings.api_key_pepper,
        )
        dal.log_audit(
            actor_id=principal.actor_id,
            actor_type=principal.actor_type,
            action="api_key.created",
            resource=f"api_key/{row.id}",
            ip_address=request.client.host if request.client else "unknown",
            metadata={"name": body.name, "scopes": body.scopes},
        )
        db.commit()
    return {
        "id": row.id,
        "name": row.name,
        "key_prefix": row.key_prefix,
        "secret_key": raw_secret,  # Shown once!
        "scopes": json.loads(row.scopes_json),
        "created_at": row.created_at.isoformat(),
    }


@v1_router.delete("/keys/{key_id}")
def revoke_key_v1(
    request: Request,
    key_id: str,
    principal: Principal = Depends(require_role({"owner", "admin", "member"})),
) -> dict[str, Any]:
    with request.app.state.session_factory() as db:
        dal = TenantDAL(db, principal.org_id)
        row = dal.revoke_api_key(key_id)
        if row is None:
            raise ApiError(404, "KEY_NOT_FOUND", f"API key {key_id} not found for organization")
        dal.log_audit(
            actor_id=principal.actor_id,
            actor_type=principal.actor_type,
            action="api_key.revoked",
            resource=f"api_key/{row.id}",
            ip_address=request.client.host if request.client else "unknown",
        )
        db.commit()
    return {"id": row.id, "revoked_at": row.revoked_at.isoformat() if row.revoked_at else None}


@v1_router.get("/audit")
def list_audit_v1(
    request: Request,
    format: str = Query(default="json", pattern="^(json|csv)$"),
    limit: int = Query(default=100, ge=1, le=500),
    principal: Principal = Depends(require_role({"owner", "admin"})),
) -> Any:
    with request.app.state.session_factory() as db:
        rows = TenantDAL(db, principal.org_id).list_audit_logs(limit=limit)

    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "org_id", "actor_id", "actor_type", "action", "resource", "ip_address", "created_at"])
        for r in rows:
            writer.writerow([r.id, r.org_id, r.actor_id, r.actor_type, r.action, r.resource, r.ip_address, r.created_at.isoformat()])
        return Response(content=buf.getvalue(), media_type="text/csv")

    return {
        "audit_logs": [
            {
                "id": r.id,
                "actor_id": r.actor_id,
                "actor_type": r.actor_type,
                "action": r.action,
                "resource": r.resource,
                "ip_address": r.ip_address,
                "metadata": json.loads(r.metadata_json or "{}"),
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


@v1_router.post("/data/delete")
def delete_customer_data_v1(
    request: Request,
    principal: Principal = Depends(require_role({"owner", "admin"})),
) -> dict[str, Any]:
    """Delete tenant job inputs/results and webhook records on request per docs/DATA_POLICY.md."""
    with request.app.state.session_factory() as db:
        dal = TenantDAL(db, principal.org_id)
        counts = dal.delete_tenant_operational_data()
        dal.log_audit(
            actor_id=principal.actor_id,
            actor_type=principal.actor_type,
            action="data.deleted",
            resource=f"org/{principal.org_id}",
            ip_address=request.client.host if request.client else "unknown",
            metadata=counts,
        )
        db.commit()
    return {"org_id": principal.org_id, **counts, "status": "deleted"}


@v1_router.post("/admin/models/{model_id}/status")
def admin_update_model_status(
    request: Request,
    model_id: str,
    body: ModelOverrideRequest,
    principal: Principal = Depends(require_role({"owner", "admin"})),
) -> dict[str, Any]:
    """Admin kill switch & release_status quarantine control without redeploying."""
    try:
        spec = registry.get_spec(model_id)
    except KeyError as exc:
        raise ApiError(404, "MODEL_NOT_FOUND", f"Unknown model id: {model_id}") from exc

    with request.app.state.session_factory() as db:
        row = db.scalar(select(ModelOverride).where(ModelOverride.model_id == spec.id))
        if row is None:
            row = ModelOverride(model_id=spec.id, release_status=spec.release_status, killed=False)
            db.add(row)
        if body.release_status is not None:
            row.release_status = body.release_status
        if body.killed is not None:
            row.killed = body.killed
        if body.reason is not None:
            row.reason = body.reason
        row.updated_by = principal.actor_id
        row.updated_at = utcnow()
        TenantDAL(db, principal.org_id).log_audit(
            actor_id=principal.actor_id,
            actor_type=principal.actor_type,
            action="admin.model_status_changed",
            resource=f"model/{spec.id}",
            ip_address=request.client.host if request.client else "unknown",
            metadata={"release_status": row.release_status, "killed": row.killed, "reason": row.reason},
        )
        db.commit()

    return {
        "model_id": spec.id,
        "release_status": row.release_status,
        "killed": row.killed,
        "reason": row.reason,
        "updated_at": row.updated_at.isoformat(),
    }


@v1_router.get("/admin/business-metrics")
def admin_business_metrics(
    request: Request,
    principal: Principal = Depends(require_role({"owner", "admin"})),
) -> dict[str, Any]:
    """Return plan, unit-cost, top-model, and error-rate business telemetry."""
    return compute_business_metrics(request.app.state.session_factory)
