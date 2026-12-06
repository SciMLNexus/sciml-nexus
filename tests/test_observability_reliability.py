"""Phase 5 tests: Prometheus /metrics auth, business metrics, 503 backpressure, and 3 failure drills."""

from __future__ import annotations

import json
import shutil
from datetime import timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from sciml_nexus.api import create_app
from sciml_nexus.product.config import Settings
from sciml_nexus.product.db import DEMO_API_KEY, Job, utcnow
from sciml_nexus.product.worker import process_next_job, requeue_stale_jobs

ROOT = Path(__file__).resolve().parent.parent


def _cfg(tmp_path: Path, **overrides) -> Settings:
    data = {
        "env": "development",
        "database_url": f"sqlite:///{(tmp_path / 'obs.db').as_posix()}",
        "redis_url": "",
        "ckpt_dir": ROOT / "weights" / "checkpoints",
        "bundle_path": ROOT / "weights" / "bundle.json",
        "validation_dir": ROOT / "validation",
        "modelcards_dir": ROOT / "modelcards",
        "exported_dir": ROOT / "weights" / "exported",
        "web_dist_dir": tmp_path / "no_web",
        "secret_key": "obs-secret-key-at-least-32-bytes-long!!",
        "api_key_pepper": "obs-pepper",
        "cors_origins": ("http://localhost:8000",),
        "max_body_bytes": 1024 * 1024,
        "max_points_per_call": 1000,
        "model_cache_size": 8,
        "preload_on_startup": False,
        "rate_limit_rpm": 1000,
        "max_concurrent_infer": 2,
        "strict_checkpoint_hash": True,
        "metrics_token": "obs-metrics-secret-tok",
        "otel_enabled": True,
        "embedded_worker": False,
        "job_timeout_s": 30,
        "data_retention_days": 30,
        "oidc_issuer": "local-sandbox",
        "oidc_client_id": "ui",
        "stripe_webhook_secret": "whsec_obs",
        "license_file": "",
        "seed_demo": True,
        "cookie_secure": False,
    }
    data.update(overrides)
    return Settings(**data)


def test_metrics_auth_and_business_metrics(tmp_path: Path) -> None:
    app = create_app(_cfg(tmp_path))
    c = TestClient(app)

    # /metrics requires auth token or admin key
    assert c.get("/metrics").status_code == 401
    assert c.get("/metrics", headers={"X-Metrics-Token": "wrong"}).status_code == 401

    # Generate predict traffic
    r = c.post("/v1/models/001/predict", headers={"X-API-Key": DEMO_API_KEY}, json={"points": [[0.0, 0.1]]})
    assert r.status_code == 200

    # Scrape Prometheus metrics cleanly
    m = c.get("/metrics", headers={"X-Metrics-Token": "obs-metrics-secret-tok"})
    assert m.status_code == 200
    assert "sciml_http_requests_total" in m.text
    assert "sciml_predict_latency_seconds" in m.text
    assert "sciml_org_usage_units_total" in m.text

    # Admin business telemetry
    biz = c.get("/v1/admin/business-metrics", headers={"X-API-Key": DEMO_API_KEY})
    assert biz.status_code == 200
    assert biz.json()["total_units"] >= 1
    assert "avg_est_cost_per_1k_predictions_usd" in biz.json()


def test_backpressure_503_and_retry_after(tmp_path: Path) -> None:
    app = create_app(_cfg(tmp_path, max_concurrent_infer=1))
    c = TestClient(app)
    # Hold the single inference slot manually to trigger deterministic overload 503
    assert app.state.infer_semaphore.acquire(blocking=False)
    try:
        busy = c.post("/v1/models/001/predict", headers={"X-API-Key": DEMO_API_KEY}, json={"points": [[0.0, 0.1]]})
        assert busy.status_code == 503
        assert busy.json()["error"]["code"] == "SERVER_BUSY"
        assert int(busy.headers["Retry-After"]) >= 1
    finally:
        app.state.infer_semaphore.release()


def test_three_failure_drills(tmp_path: Path) -> None:
    # Drill 1: Kill worker mid-job -> job recovers cleanly without corruption
    app = create_app(_cfg(tmp_path))
    with app.state.session_factory() as db:
        db.add(
            Job(
                id="job_drill_killed",
                org_id="org_demo",
                created_by="usr_demo_owner",
                model_id="001",
                job_type="predict_batch",
                status="running",
                payload_json=json.dumps({"points": [[0.0, 0.1]]}),
                attempts=1,
                started_at=utcnow() - timedelta(seconds=90),
            )
        )
        db.commit()
    assert requeue_stale_jobs(app.state.session_factory, stale_after_seconds=30) == 1
    resumed = process_next_job(app.state.session_factory, app.state.model_cache, app.state.settings)
    assert resumed is not None and resumed.status == "succeeded"

    # Drill 2: Lose database briefly -> readiness fails 503, then recovers 200
    c = TestClient(app)
    orig_sf = app.state.session_factory

    def _broken_sf():
        raise RuntimeError("simulated database outage")

    app.state.session_factory = _broken_sf
    bad_ready = c.get("/v1/health/ready")
    assert bad_ready.status_code == 503
    assert bad_ready.json()["error"]["code"] == "DB_UNAVAILABLE"
    app.state.session_factory = orig_sf
    assert c.get("/v1/health/ready").status_code == 200

    # Drill 3: Corrupt checkpoint file -> SHA-256 rejects and quarantines with 503
    bad_ckpts = tmp_path / "corrupt_ckpts"
    bad_ckpts.mkdir()
    shutil.copy2(ROOT / "weights" / "checkpoints" / "001.pt", bad_ckpts / "001.pt")
    with (bad_ckpts / "001.pt").open("ab") as fh:
        fh.write(b"CORRUPTED_BYTES")

    app_bad = create_app(_cfg(tmp_path, ckpt_dir=bad_ckpts, strict_checkpoint_hash=True, database_url=f"sqlite:///{(tmp_path / 'bad.db').as_posix()}"))
    c_bad = TestClient(app_bad)
    rej = c_bad.post("/v1/models/001/predict", headers={"X-API-Key": DEMO_API_KEY}, json={"points": [[0.0, 0.1]]})
    assert rej.status_code == 503
    assert rej.json()["error"]["code"] == "CHECKPOINT_INTEGRITY_FAILED"
