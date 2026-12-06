"""Offline signed self-hosted license verification with graceful read-only degradation."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LicenseStatus:
    configured: bool
    valid: bool
    mode: str  # full | read_only
    org: str | None
    expires_at: str | None
    allowed_models: list[str]
    seat_count: int
    warning: str | None = None


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    clean = {k: v for k, v in payload.items() if k != "signature"}
    return json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_license_payload(payload: dict[str, Any], signing_key: str) -> dict[str, Any]:
    """Sign an offline self-hosted license payload using HMAC-SHA256."""
    signed = {k: v for k, v in payload.items() if k != "signature"}
    sig = hmac.new(signing_key.encode("utf-8"), _canonical_bytes(signed), hashlib.sha256).hexdigest()
    signed["signature"] = sig
    return signed


def verify_license_file(license_path: str | Path | None, signing_key: str) -> LicenseStatus:
    """Verify signed license file offline. Degrades gracefully to read-only if expired/invalid."""
    if not license_path:
        return LicenseStatus(
            configured=False,
            valid=True,
            mode="full",
            org=None,
            expires_at=None,
            allowed_models=["*"],
            seat_count=9999,
            warning=None,
        )

    p = Path(license_path)
    if not p.exists():
        return LicenseStatus(
            configured=True,
            valid=False,
            mode="read_only",
            org=None,
            expires_at=None,
            allowed_models=[],
            seat_count=0,
            warning=f"License file missing at {p}; running in read-only degraded mode.",
        )

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        sig = str(data.get("signature", ""))
        expected = hmac.new(signing_key.encode("utf-8"), _canonical_bytes(data), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return LicenseStatus(
                configured=True,
                valid=False,
                mode="read_only",
                org=data.get("org"),
                expires_at=data.get("expires_at"),
                allowed_models=[],
                seat_count=0,
                warning="License signature verification failed; running in read-only degraded mode.",
            )
        exp_raw = str(data["expires_at"]).replace("Z", "+00:00")
        exp_dt = datetime.fromisoformat(exp_raw)
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        if exp_dt < datetime.now(timezone.utc):
            return LicenseStatus(
                configured=True,
                valid=False,
                mode="read_only",
                org=data.get("org"),
                expires_at=data.get("expires_at"),
                allowed_models=list(data.get("allowed_models", ["*"])),
                seat_count=int(data.get("seat_count", 1)),
                warning=f"License expired at {data['expires_at']}; degraded to read-only mode.",
            )
        return LicenseStatus(
            configured=True,
            valid=True,
            mode="full",
            org=data.get("org"),
            expires_at=data.get("expires_at"),
            allowed_models=list(data.get("allowed_models", ["*"])),
            seat_count=int(data.get("seat_count", 1)),
            warning=None,
        )
    except Exception as exc:
        return LicenseStatus(
            configured=True,
            valid=False,
            mode="read_only",
            org=None,
            expires_at=None,
            allowed_models=[],
            seat_count=0,
            warning=f"Invalid license format ({exc}); running in read-only degraded mode.",
        )
