"""Comprehensive Phase 3 tests: /v1 API, cross-tenant isolation, RBAC, rate limits, jobs, webhooks, SDK."""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from sciml_nexus.api import create_app
from sciml_nexus.product.config import Settings
from sciml_nexus.product.db import Job, Organization, TenantDAL, User, utcnow
from sciml_nexus.product.worker import process_next_job, requeue_stale_jobs, sign_webhook_payload

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sdk" / "sciml-nexus-client"))
from sciml_nexus_client import ScimlNexusClient, ScimlNexusError  # noqa: E402


def _make_test_settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(
        env="development",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        redis_url="",
        ckpt_dir=ROOT / "weights" / "checkpoints",
        bundle_path=ROOT / "weights" / "bundle.json",
        validation_dir=ROOT / "validation",
        modelcards_dir=ROOT / "modelcards",
        exported_dir=ROOT / "weights" / "exported",
        web_dist_dir=tmp_path / "no_web_dist",
        secret_key="test-secret-key-at-least-32-bytes-long!",
        api_key_pepper="test-pepper",
        cors_origins=("http://localhost:8000",),
        max_body_bytes=4096,
        max_points_per_call=100,
        model_cache_size=8,
        preload_on_startup=False,
        rate_limit_rpm=30,
        max_concurrent_infer=4,
        strict_checkpoint_hash=True,
        metrics_token="test-metrics-tok",
        otel_enabled=False,
        embedded_worker=False,
        job_timeout_s=30,
        data_retention_days=30,
        oidc_issuer="local-sandbox",
        oidc_client_id="test-client",
        stripe_webhook_secret="whsec_test",
        license_file="",
        seed_demo=True,
        cookie_secure=False,
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture()
def isolated_env(tmp_path: Path, test_ckpts: tuple[Path, Path]):
    ckpt_dir, bundle_path = test_ckpts
    cfg = _make_test_settings(tmp_path, ckpt_dir=ckpt_dir, bundle_path=bundle_path)
    app = create_app(cfg)
    sf = app.state.session_factory
    with sf() as db:
        for oid in ("org_alpha", "org_beta"):
            db.add(Organization(id=oid, name=f"Org {oid}", plan="pro"))
        db.flush()
        db.add(User(id="usr_a_owner", org_id="org_alpha", email="a@alpha.io", name="A", role="owner"))
        db.add(User(id="usr_a_ro", org_id="org_alpha", email="ro@alpha.io", name="RO", role="read_only"))
        db.add(User(id="usr_a_mem", org_id="org_alpha", email="mem@alpha.io", name="Mem", role="member"))
        db.add(User(id="usr_b_owner", org_id="org_beta", email="b@beta.io", name="B", role="owner"))
        db.flush()

        dal_a = TenantDAL(db, "org_alpha")
        k_a_row, key_a = dal_a.create_api_key(
            user_id="usr_a_owner", name="AlphaOwner", scopes=["predict", "jobs", "usage", "admin"], pepper=cfg.api_key_pepper
        )
        _, key_a_ro = dal_a.create_api_key(
            user_id="usr_a_ro", name="AlphaRO", scopes=["usage"], pepper=cfg.api_key_pepper
        )
        _, key_a_mem = dal_a.create_api_key(
            user_id="usr_a_mem", name="AlphaMem", scopes=["predict", "jobs", "usage"], pepper=cfg.api_key_pepper
        )
        dal_b = TenantDAL(db, "org_beta")
        _, key_b = dal_b.create_api_key(
            user_id="usr_b_owner", name="BetaOwner", scopes=["predict", "jobs", "usage", "admin"], pepper=cfg.api_key_pepper
        )
        db.commit()

    client = TestClient(app)
    return {
        "app": app,
        "client": client,
        "cfg": cfg,
        "key_a": key_a,
        "key_a_id": k_a_row.id,
        "key_a_ro": key_a_ro,
        "key_a_mem": key_a_mem,
        "key_b": key_b,
    }


def test_v1_catalog_predict_extrapolation_and_headers(isolated_env) -> None:
    c: TestClient = isolated_env["client"]
    h = {"X-API-Key": isolated_env["key_a"]}

    assert c.get("/v1/health/live").json()["status"] == "live"
    rdy = c.get("/v1/health/ready").json()
    assert rdy["models_registered"] == 120
    assert c.get("/v1/version").json()["api_version"] == "v1"

    mods = c.get("/v1/models", params={"tier": "A"}).json()
    assert mods["total"] == 59
    detail = c.get("/v1/models/001").json()
    assert "Do Not Use For" in detail["model_card"]
    assert detail["input_schema"]["coord_keys"] == ["x", "t"]

    # Normal prediction + security headers
    pred = c.post("/v1/models/001/predict", headers=h, json={"points": [[0.0, 0.1]]})
    assert pred.status_code == 200
    body = pred.json()
    assert body["model_id"] == "001"
    assert body["extrapolating"] is False
    assert body["validity"]["in_domain"] is True
    assert pred.headers["X-Content-Type-Options"] == "nosniff"
    assert pred.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in pred.headers

    # Bound violation vs allow_extrapolation=True
    bad = c.post("/v1/models/001/predict", headers=h, json={"points": [[5.0, 0.1]]})
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "BOUND_VIOLATION"
    assert "request_id" in bad.json()["error"]

    extrap = c.post(
        "/v1/models/001/predict",
        headers=h,
        json={"points": [[5.0, 0.1]], "allow_extrapolation": True},
    )
    assert extrap.status_code == 200
    assert extrap.json()["extrapolating"] is True
    assert extrap.json()["validity"]["in_domain"] is False

    # Reject non-finite JSON / oversized payload
    bad_dim = c.post("/v1/models/001/predict", headers=h, json={"points": [[0.0]]})
    assert bad_dim.status_code == 422
    assert bad_dim.json()["error"]["code"] == "DIMENSION_MISMATCH"

    too_many = c.post("/v1/models/001/predict", headers=h, json={"points": [[0.0, 0.1]] * 150})
    assert too_many.status_code == 422
    assert too_many.json()["error"]["code"] == "TOO_MANY_POINTS"

    too_big = c.post("/v1/models/001/predict", headers=h, json={"points": [[0.0, 0.1]] * 600})
    assert too_big.status_code == 413


def test_cross_tenant_isolation_and_rbac(isolated_env) -> None:
    c: TestClient = isolated_env["client"]
    h_a = {"X-API-Key": isolated_env["key_a"]}
    h_b = {"X-API-Key": isolated_env["key_b"]}
    h_ro = {"X-API-Key": isolated_env["key_a_ro"]}
    h_mem = {"X-API-Key": isolated_env["key_a_mem"]}

    # Alpha creates a job and a new key
    job_resp = c.post(
        "/v1/jobs",
        headers={**h_a, "Idempotency-Key": "idem-alpha-1"},
        json={"model_id": "001", "job_type": "predict_batch", "points": [[0.0, 0.1]]},
    )
    assert job_resp.status_code == 202
    job_id = job_resp.json()["job_id"]

    # Idempotent replay returns exact same job_id
    replay = c.post(
        "/v1/jobs",
        headers={**h_a, "Idempotency-Key": "idem-alpha-1"},
        json={"model_id": "001", "job_type": "predict_batch", "points": [[0.0, 0.1]]},
    )
    assert replay.json()["job_id"] == job_id
    assert replay.json()["idempotent_replay"] is True

    # Beta tries to read Alpha's job or list Alpha's jobs -> isolated!
    assert c.get(f"/v1/jobs/{job_id}", headers=h_b).status_code == 404
    assert c.get("/v1/jobs", headers=h_b).json()["jobs"] == []

    # Beta tries to revoke Alpha's API key -> 404
    assert c.delete(f"/v1/keys/{isolated_env['key_a_id']}", headers=h_b).status_code == 404

    # Alpha predicts, Beta usage stays 0
    c.post("/v1/models/001/predict", headers=h_a, json={"points": [[0.0, 0.1], [0.1, 0.2]]})
    assert c.get("/v1/usage", headers=h_a).json()["total_units"] == 2
    assert c.get("/v1/usage", headers=h_b).json()["total_units"] == 0

    # RBAC: read_only cannot predict, create job, or create key
    assert c.post("/v1/models/001/predict", headers=h_ro, json={"points": [[0.0, 0.1]]}).status_code == 403
    assert c.post("/v1/jobs", headers=h_ro, json={"model_id": "001", "points": [[0.0, 0.1]]}).status_code == 403
    assert c.post("/v1/keys", headers=h_ro, json={"name": "forbidden"}).status_code == 403

    # RBAC: member cannot read audit logs or flip admin kill switch
    assert c.get("/v1/audit", headers=h_mem).status_code == 403
    assert c.post("/v1/admin/models/001/status", headers=h_mem, json={"killed": True}).status_code == 403

    # Owner creates and revokes a key; revoked key immediately fails 401
    new_k = c.post("/v1/keys", headers=h_a, json={"name": "temp"}).json()
    assert c.get("/v1/auth/me", headers={"X-API-Key": new_k["secret_key"]}).status_code == 200
    assert c.delete(f"/v1/keys/{new_k['id']}", headers=h_a).status_code == 200
    assert c.get("/v1/auth/me", headers={"X-API-Key": new_k["secret_key"]}).status_code == 401


def test_rate_limit_kill_switch_oidc_and_data_delete(isolated_env) -> None:
    c: TestClient = isolated_env["client"]
    h_a = {"X-API-Key": isolated_env["key_a"]}

    # Kill switch quarantines model without redeploying
    k_resp = c.post("/v1/admin/models/001/status", headers=h_a, json={"killed": True, "reason": "drill"})
    assert k_resp.status_code == 200
    assert c.post("/v1/models/001/predict", headers=h_a, json={"points": [[0.0, 0.1]]}).status_code == 503
    c.post("/v1/admin/models/001/status", headers=h_a, json={"killed": False, "release_status": "preview"})
    assert c.post("/v1/models/001/predict", headers=h_a, json={"points": [[0.0, 0.1]]}).status_code == 200

    # OIDC sandbox sets HttpOnly cookie & works on /v1/auth/me
    login = c.post("/v1/auth/oidc/login", json={"email": "a@alpha.io", "org_id": "org_alpha", "role": "owner"})
    assert login.status_code == 200
    assert "sciml_session" in login.cookies
    assert c.get("/v1/auth/me").json()["org_id"] == "org_alpha"

    # Export CSV audit log + delete data on request
    csv_resp = c.get("/v1/audit?format=csv", headers=h_a)
    assert csv_resp.status_code == 200
    assert "admin.model_status_changed" in csv_resp.text
    del_resp = c.post("/v1/data/delete", headers=h_a)
    assert del_resp.json()["status"] == "deleted"

    # Rate limit triggers 429 with Retry-After when capacity depleted
    isolated_env["app"].state.rate_limiter.capacity = 2.0
    isolated_env["app"].state.rate_limiter.reset()
    assert c.get("/v1/usage", headers=h_a).status_code == 200
    assert c.get("/v1/usage", headers=h_a).status_code == 200
    limited = c.get("/v1/usage", headers=h_a)
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1


def test_async_worker_webhooks_crash_recovery_and_sdk(isolated_env, monkeypatch) -> None:
    app = isolated_env["app"]
    c: TestClient = isolated_env["client"]

    captured_webhooks = []

    def _fake_post(self, url, content=b"", headers=None, **kwargs):
        captured_webhooks.append((url, content, headers))
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", _fake_post)

    class _SyncTestTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            r = c.request(
                request.method,
                str(request.url.raw_path, "ascii"),
                headers=dict(request.headers),
                content=request.read(),
            )
            return httpx.Response(r.status_code, headers=r.headers, content=r.content, request=request)

    # Submit job via SDK
    with ScimlNexusClient(
        base_url="http://testserver",
        api_key=isolated_env["key_a"],
        transport=_SyncTestTransport(),
    ) as sdk:
        pred = sdk.predict("001", [[0.0, 0.1]])
        assert pred.model_id == "001"

        job_meta = sdk.submit_job(
            "001",
            job_type="predict_batch",
            points=[[0.0, 0.1], [0.2, 0.3]],
            webhook_url="https://hooks.example.test/sciml",
        )
        # Process synchronously as worker would
        done = process_next_job(app.state.session_factory, app.state.model_cache, app.state.settings)
        assert done is not None and done.status == "succeeded"

        fetched = sdk.get_job(job_meta["job_id"])
        assert fetched.status == "succeeded"
        assert fetched.result["count"] == 2

        with pytest.raises(ScimlNexusError) as err_info:
            sdk.predict("001", [[999.0, 0.1]])
        assert err_info.value.code == "BOUND_VIOLATION"

    # Verify HMAC-SHA256 webhook signature matches
    assert len(captured_webhooks) == 1
    _, raw_bytes, hdrs = captured_webhooks[0]
    assert hdrs["X-SciML-Signature"] == sign_webhook_payload("sciml_default_webhook_secret", raw_bytes)

    # Simulate stale crashed worker job -> requeue_stale_jobs rescues it
    with app.state.session_factory() as db:
        stale = Job(
            id="job_stale_crash",
            org_id="org_alpha",
            created_by="usr_a_owner",
            model_id="001",
            job_type="sweep",
            status="running",
            payload_json=json.dumps({"steps": 4}),
            attempts=1,
            started_at=utcnow() - timedelta(seconds=120),
        )
        db.add(stale)
        db.commit()

    recovered = requeue_stale_jobs(app.state.session_factory, stale_after_seconds=30)
    assert recovered == 1
    resumed = process_next_job(app.state.session_factory, app.state.model_cache, app.state.settings)
    assert resumed is not None and resumed.id == "job_stale_crash" and resumed.status == "succeeded"
