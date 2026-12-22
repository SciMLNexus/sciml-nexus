"""12-factor environment-driven settings with startup validation."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    env: str
    database_url: str
    redis_url: str
    ckpt_dir: Path
    bundle_path: Path
    validation_dir: Path
    modelcards_dir: Path
    exported_dir: Path
    web_dist_dir: Path
    secret_key: str
    api_key_pepper: str
    cors_origins: tuple[str, ...]
    max_body_bytes: int
    max_points_per_call: int
    model_cache_size: int
    preload_on_startup: bool
    rate_limit_rpm: int
    max_concurrent_infer: int
    strict_checkpoint_hash: bool
    metrics_token: str
    otel_enabled: bool
    embedded_worker: bool
    job_timeout_s: int
    data_retention_days: int
    oidc_issuer: str
    oidc_client_id: str
    stripe_webhook_secret: str
    license_file: str
    seed_demo: bool
    cookie_secure: bool


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


_EPHEMERAL_DEV_SECRET = secrets.token_hex(32)
_EPHEMERAL_METRICS_TOKEN = secrets.token_hex(16)
_EPHEMERAL_STRIPE_SECRET = f"whsec_dev_{secrets.token_hex(16)}"


def load_settings() -> Settings:
    """Parse environment variables into immutable Settings."""
    env = os.environ.get("SCIML_ENV", "development").strip().lower()
    root = Path(__file__).resolve().parent.parent.parent
    cors_raw = os.environ.get(
        "SCIML_CORS_ORIGINS", "http://localhost:8000,http://localhost:5173,http://127.0.0.1:8000"
    )
    cors_origins = tuple(o.strip() for o in cors_raw.split(",") if o.strip())

    secret_key = os.environ.get("SCIML_SECRET_KEY", "").strip()
    if not secret_key:
        if env == "production":
            raise RuntimeError("SCIML_SECRET_KEY must be set in production")
        secret_key = _EPHEMERAL_DEV_SECRET

    pepper = os.environ.get("SCIML_API_KEY_PEPPER", "").strip() or secret_key

    s = Settings(
        env=env,
        database_url=os.environ.get("DATABASE_URL", f"sqlite:///{(root / 'sciml_nexus.db').as_posix()}"),
        redis_url=os.environ.get("REDIS_URL", "").strip(),
        ckpt_dir=Path(os.environ.get("SCIML_CKPT_DIR", str(root / "weights" / "checkpoints"))),
        bundle_path=Path(os.environ.get("SCIML_BUNDLE_PATH", str(root / "weights" / "bundle.json"))),
        validation_dir=Path(os.environ.get("SCIML_VALIDATION_DIR", str(root / "validation"))),
        modelcards_dir=Path(os.environ.get("SCIML_MODELCARDS_DIR", str(root / "modelcards"))),
        exported_dir=Path(os.environ.get("SCIML_EXPORTED_DIR", str(root / "weights" / "exported"))),
        web_dist_dir=Path(os.environ.get("SCIML_WEB_DIST_DIR", str(root / "web" / "dist"))),
        secret_key=secret_key,
        api_key_pepper=pepper,
        cors_origins=cors_origins,
        max_body_bytes=max(1024, int(os.environ.get("SCIML_MAX_BODY_BYTES", str(2 * 1024 * 1024)))),
        max_points_per_call=max(1, int(os.environ.get("SCIML_MAX_POINTS_PER_CALL", "8192"))),
        model_cache_size=max(1, int(os.environ.get("SCIML_MODEL_CACHE_SIZE", "32"))),
        preload_on_startup=_bool_env("SCIML_PRELOAD_ON_STARTUP", False),
        rate_limit_rpm=max(1, int(os.environ.get("SCIML_RATE_LIMIT_RPM", "120"))),
        max_concurrent_infer=max(1, int(os.environ.get("SCIML_MAX_CONCURRENT_INFER", "32"))),
        strict_checkpoint_hash=_bool_env("SCIML_STRICT_CHECKPOINT_HASH", env == "production"),
        metrics_token=os.environ.get("SCIML_METRICS_TOKEN", "").strip() or _EPHEMERAL_METRICS_TOKEN,
        otel_enabled=_bool_env("SCIML_OTEL_ENABLED", False),
        embedded_worker=_bool_env("SCIML_EMBEDDED_WORKER", True),
        job_timeout_s=max(5, int(os.environ.get("SCIML_JOB_TIMEOUT_S", "120"))),
        data_retention_days=max(1, int(os.environ.get("SCIML_DATA_RETENTION_DAYS", "30"))),
        oidc_issuer=os.environ.get("SCIML_OIDC_ISSUER", "local-sandbox").strip(),
        oidc_client_id=os.environ.get("SCIML_OIDC_CLIENT_ID", "sciml-nexus-ui").strip(),
        stripe_webhook_secret=os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip() or _EPHEMERAL_STRIPE_SECRET,
        license_file=os.environ.get("SCIML_LICENSE_FILE", "").strip(),
        seed_demo=_bool_env("SCIML_SEED_DEMO", env != "production"),
        cookie_secure=_bool_env("SCIML_COOKIE_SECURE", env == "production"),
    )
    validate_settings(s)
    return s


def validate_settings(s: Settings) -> None:
    """Validate critical 12-factor configuration constraints."""
    if not s.database_url:
        raise RuntimeError("DATABASE_URL cannot be empty")
    if s.env == "production" and s.database_url.startswith("sqlite"):
        raise RuntimeError("SQLite is permitted for demo/development mode only; configure PostgreSQL DATABASE_URL")
    if s.max_points_per_call > 200_000:
        raise RuntimeError("SCIML_MAX_POINTS_PER_CALL cannot exceed 200000")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
