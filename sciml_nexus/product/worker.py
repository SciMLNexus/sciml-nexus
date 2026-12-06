"""Async resumable job worker backed by SQLite/Postgres with signed webhook delivery."""

from __future__ import annotations

import hashlib
import hmac
import json
import signal
import threading
import time
import uuid
from datetime import timedelta
from typing import Any

import httpx
import torch
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from sciml_nexus import registry
from sciml_nexus.core.runtime import ModelCache
from sciml_nexus.core.trainer import TrainConfig, Trainer
from sciml_nexus.product.config import Settings
from sciml_nexus.product.db import Job, TenantDAL, WebhookDelivery, utcnow
from sciml_nexus.product.schemas import validate_v1_points
from sciml_nexus.product.security import emit_json_log


def sign_webhook_payload(secret: str, body_bytes: bytes) -> str:
    """Compute HMAC-SHA256 webhook signature header value."""
    digest = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def deliver_webhook(
    session_factory: sessionmaker[Session],
    job: Job,
    result_summary: dict[str, Any],
) -> None:
    """Send signed JSON completion webhook and record delivery attempt."""
    if not job.webhook_url:
        return
    payload = {
        "event": f"job.{job.status}",
        "job_id": job.id,
        "org_id": job.org_id,
        "model_id": job.model_id,
        "status": job.status,
        "compute_seconds": job.compute_seconds,
        "finished_at": job.finished_at.isoformat() if job.finished_at else utcnow().isoformat(),
        "result": result_summary,
        "error": job.error,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    sig = sign_webhook_payload(job.webhook_secret or "sciml_default_webhook_secret", raw)
    headers = {
        "Content-Type": "application/json",
        "X-SciML-Signature": sig,
        "X-SciML-Event": f"job.{job.status}",
        "X-SciML-Job-Id": job.id,
    }

    status_code: int | None = None
    err_msg: str | None = None
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(job.webhook_url, content=raw, headers=headers)
            status_code = resp.status_code
    except Exception as exc:
        err_msg = str(exc)

    with session_factory() as db:
        db.add(
            WebhookDelivery(
                id=f"whd_{uuid.uuid4().hex[:16]}",
                org_id=job.org_id,
                job_id=job.id,
                url=job.webhook_url,
                status_code=status_code,
                payload_sha256=hashlib.sha256(raw).hexdigest(),
                error=err_msg,
            )
        )
        db.commit()


def requeue_stale_jobs(session_factory: sessionmaker[Session], stale_after_seconds: int = 30) -> int:
    """Reset jobs interrupted while 'running' back to 'queued' (worker crash recovery)."""
    cutoff = utcnow() - timedelta(seconds=stale_after_seconds)
    recovered = 0
    with session_factory() as db:
        rows = list(
            db.scalars(
                select(Job).where(Job.status == "running", Job.started_at != None, Job.started_at < cutoff)  # noqa: E711
            )
        )
        for job in rows:
            if job.attempts >= 3:
                job.status = "failed"
                job.error = "Exceeded max retry attempts after worker interruption"
                job.finished_at = utcnow()
            else:
                job.status = "queued"
                job.error = "Requeued after previous worker interruption"
            recovered += 1
        if recovered:
            db.commit()
    return recovered


def _execute_job_payload(job: Job, cache: ModelCache, settings: Settings) -> tuple[dict[str, Any], int]:
    payload = json.loads(job.payload_json)
    allow_extrap = bool(payload.get("allow_extrapolation", False))
    spec = registry.get_spec(job.model_id)

    if job.job_type == "predict_batch":
        points = payload.get("points") or []
        entry = cache.get_or_load(spec.id)
        x, extrapolating = validate_v1_points(
            spec,
            points,
            max_points=max(settings.max_points_per_call, 50_000),
            allow_extrapolation=allow_extrap,
        )
        preds = entry.predict_raw(x)
        return (
            {
                "model_id": spec.id,
                "outputs": spec.outputs,
                "extrapolating": extrapolating,
                "count": len(points),
                "predictions": preds.tolist(),
            },
            len(points),
        )

    if job.job_type == "sweep":
        entry = cache.get_or_load(spec.id)
        points = payload.get("points")
        if not points:
            # Generate deterministic midpoint sweep across first coordinate
            keys = spec.coord_keys
            mids = [0.5 * (spec.bounds[k][0] + spec.bounds[k][1]) for k in keys]
            n_pts = min(max(2, int(payload.get("steps", 16))), 256)
            lo0, hi0 = spec.bounds[keys[0]]
            points = [[lo0 + (hi0 - lo0) * i / (n_pts - 1), *mids[1:]] for i in range(n_pts)]
        x, extrapolating = validate_v1_points(spec, points, max_points=50_000, allow_extrapolation=allow_extrap)
        preds = entry.predict_raw(x)
        return (
            {
                "model_id": spec.id,
                "outputs": spec.outputs,
                "extrapolating": extrapolating,
                "points": points,
                "predictions": preds.tolist(),
            },
            len(points),
        )

    if job.job_type == "finetune":
        problem, model = registry.get(spec.id)
        steps = min(max(1, int(payload.get("steps", 5))), 50)
        cfg = TrainConfig(steps=steps, lr=1e-3, lbfgs_steps=0, seed=42, batch_kwargs={"n_colloc": 16, "n_bc": 8, "n_ic": 8})
        hist = Trainer(model, problem, cfg).fit()
        return (
            {
                "model_id": spec.id,
                "steps": steps,
                "final_loss": round(float(hist.losses[-1]), 6) if hist.losses else None,
            },
            steps,
        )

    raise ValueError(f"Unsupported job_type: {job.job_type}")


def process_next_job(session_factory: sessionmaker[Session], cache: ModelCache, settings: Settings) -> Job | None:
    """Claim one queued job, execute it with timing & metering, and trigger webhook delivery."""
    with session_factory() as db:
        job = db.scalar(
            select(Job).where(Job.status == "queued").order_by(Job.created_at.asc()).limit(1)
        )
        if job is None:
            return None
        job.status = "running"
        job.started_at = utcnow()
        job.attempts += 1
        db.commit()
        job_id = job.id

    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    units = 0
    err: str | None = None
    try:
        with session_factory() as db:
            job = db.scalar(select(Job).where(Job.id == job_id))
            if job is None:
                return None
            result, units = _execute_job_payload(job, cache, settings)
            elapsed = round(time.perf_counter() - t0, 6)
            if elapsed > job.timeout_s:
                raise TimeoutError(f"Job exceeded timeout {job.timeout_s}s ({elapsed:.2f}s)")
            job.status = "succeeded"
            job.result_json = json.dumps(result)
            job.compute_seconds = elapsed
            job.finished_at = utcnow()
            dal = TenantDAL(db, job.org_id)
            dal.record_usage(
                model_id=job.model_id,
                event_type="job",
                units=units,
                compute_seconds=elapsed,
                request_id=job.id,
                user_id=job.created_by,
                idempotency_key=job.idempotency_key,
            )
            dal.log_audit(
                actor_id=job.created_by,
                actor_type="user",
                action="job.succeeded",
                resource=f"job/{job.id}",
                metadata={"model_id": job.model_id, "units": units, "compute_seconds": elapsed},
            )
            db.commit()
            summary = {"units": units, "job_type": job.job_type}
    except Exception as exc:
        err = str(exc)
        elapsed = round(time.perf_counter() - t0, 6)
        with session_factory() as db:
            job = db.scalar(select(Job).where(Job.id == job_id))
            if job is not None:
                job.status = "failed"
                job.error = err
                job.compute_seconds = elapsed
                job.finished_at = utcnow()
                TenantDAL(db, job.org_id).log_audit(
                    actor_id=job.created_by,
                    actor_type="user",
                    action="job.failed",
                    resource=f"job/{job.id}",
                    metadata={"error": err},
                )
                db.commit()
            summary = {}

    with session_factory() as db:
        done_job = db.scalar(select(Job).where(Job.id == job_id))
    if done_job is not None:
        emit_json_log(
            "job_completed",
            job_id=done_job.id,
            org_id=done_job.org_id,
            model_id=done_job.model_id,
            status=done_job.status,
            compute_seconds=done_job.compute_seconds,
        )
        deliver_webhook(session_factory, done_job, summary)
    return done_job


def run_worker_loop(
    session_factory: sessionmaker[Session],
    cache: ModelCache,
    settings: Settings,
    stop_event: threading.Event | None = None,
    poll_interval_s: float = 0.25,
) -> None:
    """Run blocking worker loop polling Postgres/SQLite queue until stop_event is set."""
    torch.set_num_threads(1)
    requeue_stale_jobs(session_factory, stale_after_seconds=max(5, settings.job_timeout_s))
    stop = stop_event or threading.Event()
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())

    while not stop.is_set():
        processed = process_next_job(session_factory, cache, settings)
        if processed is None:
            stop.wait(poll_interval_s)
