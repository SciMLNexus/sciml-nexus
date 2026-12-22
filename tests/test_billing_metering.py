"""Phase 7 tests: config-driven billing plans, free-tier abuse controls, Stripe webhooks, reconciliation."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from sciml_nexus.api import create_app
from sciml_nexus.product.billing import (
    calculate_estimated_bill_usd,
    get_plan_spec,
    reconcile_usage_and_billing,
    sign_stripe_webhook,
)
from sciml_nexus.product.config import Settings
from sciml_nexus.product.db import Organization, TenantDAL, UsageEvent, User

ROOT = Path(__file__).resolve().parent.parent


def _billing_cfg(tmp_path: Path, ckpt_dir: Path, bundle_path: Path) -> Settings:
    return Settings(
        env="development",
        database_url=f"sqlite:///{(tmp_path / 'billing.db').as_posix()}",
        redis_url="",
        ckpt_dir=ckpt_dir,
        bundle_path=bundle_path,
        validation_dir=ROOT / "validation",
        modelcards_dir=ROOT / "modelcards",
        exported_dir=ROOT / "weights" / "exported",
        web_dist_dir=tmp_path / "no_web",
        secret_key="billing-secret-key-at-least-32-bytes!!",
        api_key_pepper="billing-pepper",
        cors_origins=("http://localhost:8000",),
        max_body_bytes=1024 * 1024,
        max_points_per_call=20_000,
        model_cache_size=4,
        preload_on_startup=False,
        rate_limit_rpm=500,
        max_concurrent_infer=4,
        strict_checkpoint_hash=False,
        metrics_token="tok",
        otel_enabled=False,
        embedded_worker=False,
        job_timeout_s=30,
        data_retention_days=30,
        oidc_issuer="local-sandbox",
        oidc_client_id="ui",
        stripe_webhook_secret="whsec_billing_test_secret",
        license_file="",
        seed_demo=True,
        cookie_secure=False,
    )


def test_plans_config_and_free_tier_abuse_controls(tmp_path: Path, test_ckpts: tuple[Path, Path]) -> None:
    ckpt_dir, bundle_path = test_ckpts
    cfg = _billing_cfg(tmp_path, ckpt_dir, bundle_path)
    app = create_app(cfg)
    with app.state.session_factory() as db:
        db.add(Organization(id="org_free", name="Free Org", plan="free"))
        db.flush()
        db.add(
            User(
                id="usr_unverified",
                org_id="org_free",
                email="unver@free.io",
                name="Unver",
                role="owner",
                email_verified=False,
            )
        )
        db.add(
            User(
                id="usr_verified",
                org_id="org_free",
                email="ver@free.io",
                name="Ver",
                role="owner",
                email_verified=True,
            )
        )
        db.flush()
        dal = TenantDAL(db, "org_free")
        _, key_unver = dal.create_api_key(user_id="usr_unverified", name="U", scopes=["predict"], pepper=cfg.api_key_pepper)
        _, key_ver = dal.create_api_key(user_id="usr_verified", name="V", scopes=["predict"], pepper=cfg.api_key_pepper)
        db.commit()

    c = TestClient(app)

    # 1. Unverified email blocked on free tier -> 403 EMAIL_NOT_VERIFIED
    r1 = c.post("/v1/models/001/predict", headers={"X-API-Key": key_unver}, json={"points": [[0.0, 0.1]]})
    assert r1.status_code == 403
    assert r1.json()["error"]["code"] == "EMAIL_NOT_VERIFIED"

    # 2. Verified user succeeds until daily IP / quota cap
    r2 = c.post("/v1/models/001/predict", headers={"X-API-Key": key_ver}, json={"points": [[0.0, 0.1]]})
    assert r2.status_code == 200

    # Inject 9999 units -> quota exceeded (402 QUOTA_EXCEEDED) on next request
    with app.state.session_factory() as db:
        db.add(
            UsageEvent(
                id="usg_seed_cap",
                org_id="org_free",
                user_id="usr_verified",
                model_id="001",
                event_type="predict",
                units=9999,
                compute_seconds=0.1,
                request_id="req_cap",
            )
        )
        db.commit()

    r3 = c.post("/v1/models/001/predict", headers={"X-API-Key": key_ver}, json={"points": [[0.0, 0.1]] * 5})
    assert r3.status_code == 402
    assert r3.json()["error"]["code"] == "QUOTA_EXCEEDED"


def test_stripe_webhook_signature_idempotency_checkout_and_reconciliation(
    tmp_path: Path, test_ckpts: tuple[Path, Path]
) -> None:
    ckpt_dir, bundle_path = test_ckpts
    cfg = _billing_cfg(tmp_path, ckpt_dir, bundle_path)
    app = create_app(cfg)
    with app.state.session_factory() as db:
        db.add(Organization(id="org_acme", name="Acme Physics", plan="free"))
        db.flush()
        db.add(User(id="usr_acme", org_id="org_acme", email="pay@acme.io", name="Acme", role="owner", email_verified=True))
        db.flush()
        _, key_acme = TenantDAL(db, "org_acme").create_api_key(
            user_id="usr_acme", name="Pay", scopes=["predict", "admin"], pepper=cfg.api_key_pepper
        )
        db.commit()

    c = TestClient(app)

    # Overview reflects config-driven plans
    ov = c.get("/v1/billing/overview", headers={"X-API-Key": key_acme})
    assert ov.status_code == 200
    assert ov.json()["current_plan"] == "free"
    assert len(ov.json()["plans"]) == 3

    # Reject forged webhook signature -> 400
    event_body = json.dumps(
        {
            "id": "evt_upgrade_pro_1",
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "client_reference_id": "org_acme",
                    "customer": "cus_123",
                    "subscription": "sub_123",
                    "metadata": {"org_id": "org_acme", "plan": "pro"},
                }
            },
        }
    ).encode("utf-8")
    bad_wh = c.post("/v1/billing/webhook", content=event_body, headers={"Stripe-Signature": "t=1,v1=deadbeef"})
    assert bad_wh.status_code == 400

    # Valid signed webhook upgrades plan free -> pro
    sig = sign_stripe_webhook(cfg.stripe_webhook_secret, event_body)
    ok_wh = c.post("/v1/billing/webhook", content=event_body, headers={"Stripe-Signature": sig})
    assert ok_wh.status_code == 200
    assert ok_wh.json()["duplicate"] is False

    # Replay same event_id -> idempotent duplicate=True
    dup_wh = c.post("/v1/billing/webhook", content=event_body, headers={"Stripe-Signature": sig})
    assert dup_wh.status_code == 200
    assert dup_wh.json()["duplicate"] is True

    # Verify plan upgraded & overage calculation accurate
    assert c.get("/v1/billing/overview", headers={"X-API-Key": key_acme}).json()["current_plan"] == "pro"
    pro_spec = get_plan_spec("pro")
    assert calculate_estimated_bill_usd(pro_spec, 260_000) == 51.5  # $49 base + 10k * $0.25/1k

    # Portal & Checkout work in sandbox without storing card data
    assert c.post("/v1/billing/portal", headers={"X-API-Key": key_acme}).status_code == 200
    assert c.post("/v1/billing/checkout", headers={"X-API-Key": key_acme}, json={"plan": "enterprise"}).status_code == 200

    # Nightly reconciliation passes cleanly, and flags mismatch when reported billed differs
    clean_rec = reconcile_usage_and_billing(app.state.session_factory)
    assert clean_rec["status"] == "reconciled"
    mismatch_rec = reconcile_usage_and_billing(
        app.state.session_factory,
        reported_billed_by_org={"org_acme": 0.0},
    )
    assert mismatch_rec["status"] == "mismatch_detected"
    assert mismatch_rec["mismatches"][0]["org_id"] == "org_acme"
