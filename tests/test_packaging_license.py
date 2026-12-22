"""Phase 4 tests: offline license verification, Alembic migration, CycloneDX SBOM, packaging checks."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from sciml_nexus.api import create_app
from sciml_nexus.product.config import Settings
from sciml_nexus.product.license import sign_license_payload, verify_license_file
from sciml_nexus.product.sbom import generate_cyclonedx_sbom
from tests.conftest import make_demo_key

ROOT = Path(__file__).resolve().parent.parent


def test_offline_license_valid_and_expired_degrades_gracefully(tmp_path: Path, test_ckpts: tuple[Path, Path]) -> None:
    ckpt_dir, bundle_path = test_ckpts
    secret = "license-signing-key-32-bytes-minimum!"
    valid_path = tmp_path / "valid.lic.json"
    future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
    valid_path.write_text(
        json.dumps(sign_license_payload({"org": "Acme", "expires_at": future, "seat_count": 10}, secret)),
        encoding="utf-8",
    )
    ok = verify_license_file(valid_path, secret)
    assert ok.valid is True and ok.mode == "full" and ok.org == "Acme"

    # Expired license degrades gracefully to read-only instead of crashing
    exp_path = tmp_path / "expired.lic.json"
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    exp_path.write_text(
        json.dumps(sign_license_payload({"org": "Acme", "expires_at": past, "seat_count": 10}, secret)),
        encoding="utf-8",
    )
    expired = verify_license_file(exp_path, secret)
    assert expired.valid is False and expired.mode == "read_only" and expired.warning

    # Wire expired license into app -> GET /v1/license & /v1/models succeed, POST /v1/jobs returns 402
    cfg = Settings(
        env="development",
        database_url=f"sqlite:///{(tmp_path / 'lic.db').as_posix()}",
        redis_url="",
        ckpt_dir=ckpt_dir,
        bundle_path=bundle_path,
        validation_dir=ROOT / "validation",
        modelcards_dir=ROOT / "modelcards",
        exported_dir=ROOT / "weights" / "exported",
        web_dist_dir=tmp_path / "no_web",
        secret_key=secret,
        api_key_pepper=secret,
        cors_origins=("http://localhost:8000",),
        max_body_bytes=1024 * 1024,
        max_points_per_call=100,
        model_cache_size=4,
        preload_on_startup=False,
        rate_limit_rpm=60,
        max_concurrent_infer=4,
        strict_checkpoint_hash=False,
        metrics_token="tok",
        otel_enabled=False,
        embedded_worker=False,
        job_timeout_s=30,
        data_retention_days=30,
        oidc_issuer="local-sandbox",
        oidc_client_id="ui",
        stripe_webhook_secret="whsec_test",
        license_file=str(exp_path),
        seed_demo=True,
        cookie_secure=False,
    )
    app = create_app(cfg)
    demo_key = make_demo_key(app)
    c = TestClient(app)
    assert c.get("/v1/license").json()["mode"] == "read_only"
    assert c.get("/v1/models").status_code == 200
    resp = c.post(
        "/v1/jobs",
        headers={"X-API-Key": demo_key},
        json={"model_id": "001", "points": [[0.0, 0.1]]},
    )
    assert resp.status_code == 402
    assert resp.json()["error"]["code"] == "LICENSE_READ_ONLY"


def test_alembic_upgrade_head_on_clean_sqlite(tmp_path: Path) -> None:
    db_file = tmp_path / "alembic_test.db"
    alembic_cfg = Config(str(ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(ROOT / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")
    command.upgrade(alembic_cfg, "head")
    assert db_file.exists() and db_file.stat().st_size > 0


def test_cyclonedx_sbom_and_compose_files_exist(tmp_path: Path) -> None:
    bom = generate_cyclonedx_sbom(tmp_path / "sbom.cdx.json")
    assert bom["bomFormat"] == "CycloneDX"
    assert len(bom["components"]) >= 10
    assert (ROOT / "Dockerfile").exists()
    assert (ROOT / "compose.yaml").exists()
    assert (ROOT / ".env.example").exists()
    assert (ROOT / "requirements.lock").exists()
    assert (ROOT / "THIRD_PARTY_NOTICES").exists()
