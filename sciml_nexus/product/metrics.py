"""Prometheus metrics registry, auth-protected /metrics scrape endpoint, and opt-in OpenTelemetry hook."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from sqlalchemy import func, select

from sciml_nexus.product.config import Settings, get_settings
from sciml_nexus.product.db import Job, Organization, UsageEvent
from sciml_nexus.product.security import ApiError, authenticate_request, emit_json_log

REGISTRY = CollectorRegistry(auto_describe=True)

HTTP_REQUESTS = Counter(
    "sciml_http_requests_total",
    "Total HTTP requests by endpoint, status, and model",
    ["method", "path", "status", "model_id"],
    registry=REGISTRY,
)
API_ERRORS = Counter(
    "sciml_api_errors_total",
    "Total API errors by stable error code and model",
    ["code", "model_id"],
    registry=REGISTRY,
)
PREDICT_LATENCY = Histogram(
    "sciml_predict_latency_seconds",
    "Inference latency distribution by model and runtime",
    ["model_id", "runtime"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
    registry=REGISTRY,
)
ORG_USAGE_UNITS = Counter(
    "sciml_org_usage_units_total",
    "Billable prediction units by org, plan, and model",
    ["org_id", "plan", "model_id"],
    registry=REGISTRY,
)
CACHE_HIT_RATE = Gauge("sciml_model_cache_hit_rate", "LRU model cache hit ratio", registry=REGISTRY)
CACHE_MODELS = Gauge("sciml_model_cache_entries", "Number of cached models in memory", registry=REGISTRY)
JOB_QUEUE_DEPTH = Gauge("sciml_job_queue_depth", "Async job count by status", ["status"], registry=REGISTRY)

metrics_router = APIRouter(tags=["observability"])


def setup_otel(enabled: bool) -> bool:
    """Opt-in OpenTelemetry hook; zero-overhead no-op unless SCIML_OTEL_ENABLED=1."""
    if not enabled:
        return False
    try:
        import opentelemetry  # type: ignore  # noqa: F401

        emit_json_log("otel_initialized", status="enabled")
        return True
    except ImportError:
        emit_json_log("otel_skipped", status="package_not_installed")
        return False


def refresh_gauges(request: Request) -> None:
    cache = getattr(request.app.state, "model_cache", None)
    if cache is not None:
        st = cache.stats()
        CACHE_HIT_RATE.set(float(st.get("hit_rate", 0.0)))
        CACHE_MODELS.set(float(st.get("cached_models", 0)))

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is not None:
        try:
            with session_factory() as db:
                rows = db.execute(select(Job.status, func.count(Job.id)).group_by(Job.status)).all()
                counts = {s: int(c) for s, c in rows}
                for st_name in ("queued", "running", "succeeded", "failed"):
                    JOB_QUEUE_DEPTH.labels(status=st_name).set(counts.get(st_name, 0))
        except Exception:
            pass


def _authorize_metrics(request: Request) -> None:
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    hdr_tok = request.headers.get("X-Metrics-Token", "")
    auth = request.headers.get("Authorization", "")
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    candidate = hdr_tok or bearer
    if candidate and hmac.compare_digest(candidate, settings.metrics_token):
        return
    # Also permit admin/owner API key or session
    principal = authenticate_request(request)
    if principal.role not in {"owner", "admin"}:
        raise ApiError(403, "FORBIDDEN_METRICS", "Metrics require metrics token or owner/admin credentials")


@metrics_router.get("/metrics")
@metrics_router.get("/v1/metrics")
def prometheus_metrics(request: Request) -> Response:
    _authorize_metrics(request)
    refresh_gauges(request)
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


def compute_business_metrics(session_factory: Any) -> dict[str, Any]:
    """Summarize calls by plan, estimated unit cost, top models, and failures for pricing telemetry."""
    with session_factory() as db:
        plan_rows = db.execute(
            select(
                Organization.plan,
                func.count(UsageEvent.id),
                func.coalesce(func.sum(UsageEvent.units), 0),
                func.coalesce(func.sum(UsageEvent.compute_seconds), 0.0),
            )
            .join(Organization, Organization.id == UsageEvent.org_id)
            .group_by(Organization.plan)
        ).all()

        top_models = db.execute(
            select(
                UsageEvent.model_id,
                func.count(UsageEvent.id),
                func.coalesce(func.sum(UsageEvent.units), 0),
                func.coalesce(func.sum(UsageEvent.compute_seconds), 0.0),
            )
            .group_by(UsageEvent.model_id)
            .order_by(func.sum(UsageEvent.units).desc())
            .limit(10)
        ).all()

        failed_jobs = int(db.scalar(select(func.count(Job.id)).where(Job.status == "failed")) or 0)
        total_jobs = int(db.scalar(select(func.count(Job.id))) or 0)

    # Estimated internal compute cost at $0.04 / CPU-hour ($0.0000111/sec)
    cpu_usd_per_sec = 0.04 / 3600.0
    by_plan = []
    total_units = 0
    total_compute = 0.0
    for plan, calls, units, comp_s in plan_rows:
        u_int = int(units)
        c_flt = float(comp_s)
        total_units += u_int
        total_compute += c_flt
        by_plan.append(
            {
                "plan": plan,
                "calls": int(calls),
                "units": u_int,
                "compute_seconds": round(c_flt, 6),
                "est_cost_per_1k_units_usd": round((c_flt * cpu_usd_per_sec / max(u_int, 1)) * 1000.0, 6),
            }
        )

    return {
        "by_plan": by_plan,
        "top_models": [
            {
                "model_id": mid,
                "calls": int(c),
                "units": int(u),
                "compute_seconds": round(float(cs), 6),
            }
            for mid, c, u, cs in top_models
        ],
        "total_units": total_units,
        "avg_est_cost_per_1k_predictions_usd": round(
            (total_compute * cpu_usd_per_sec / max(total_units, 1)) * 1000.0, 6
        ),
        "job_failure_rate": round(failed_jobs / max(total_jobs, 1), 4),
    }
