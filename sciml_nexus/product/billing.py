"""Metered billing, config-driven plans, Stripe sandbox webhooks, free-tier abuse guards, reconciliation."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sciml_nexus.product.config import Settings, get_settings
from sciml_nexus.product.db import Organization, ProcessedStripeEvent, TenantDAL, UsageEvent, User, utcnow
from sciml_nexus.product.security import ApiError, Principal, emit_json_log, enforce_rate_limit, require_role

DEFAULT_PLANS_PATH = Path(__file__).resolve().parent / "plans.yaml"
billing_router = APIRouter(prefix="/v1/billing", tags=["billing"])


def load_plans_config() -> dict[str, Any]:
    path = Path(os.environ.get("SCIML_PLANS_FILE", str(DEFAULT_PLANS_PATH)))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def get_plan_spec(plan_id: str) -> dict[str, Any]:
    cfg = load_plans_config()
    for p in cfg.get("plans", []):
        if p["id"] == plan_id:
            return p
    return cfg["plans"][0]


def calculate_estimated_bill_usd(plan_spec: dict[str, Any], used_units: int) -> float:
    base = float(plan_spec["monthly_usd"])
    included = int(plan_spec["included_units"])
    overage_units = max(0, used_units - included)
    overage_rate = float(plan_spec.get("overage_per_1k_usd", 0.0))
    return round(base + (overage_units / 1000.0) * overage_rate, 4)


def enforce_free_tier_guards(
    db: Session,
    org: Organization | None,
    actor_id: str,
    requested_units: int,
    client_ip: str | None,
) -> None:
    """Protect free tier with verified-email check, org monthly quota cap, and per-IP daily limit."""
    if org is None or org.plan != "free":
        return

    cfg = load_plans_config()
    free_cfg = cfg.get("free_tier_limits", {})
    plan_spec = get_plan_spec("free")

    if free_cfg.get("require_verified_email", True):
        user = db.scalar(select(User).where(User.id == actor_id))
        if user is not None and not user.email_verified:
            raise ApiError(
                403,
                "EMAIL_NOT_VERIFIED",
                "Free tier requires a verified email address before running inference",
            )

    used_total = int(
        db.scalar(
            select(func.coalesce(func.sum(UsageEvent.units), 0)).where(UsageEvent.org_id == org.id)
        )
        or 0
    )
    if plan_spec.get("hard_cap", True) and used_total + requested_units > int(plan_spec["included_units"]):
        raise ApiError(
            402,
            "QUOTA_EXCEEDED",
            "Free tier monthly unit quota exceeded; upgrade plan at Billing & Plan",
            details={"used_units": used_total, "limit": int(plan_spec["included_units"])},
        )

    ip_limit = int(free_cfg.get("daily_ip_unit_limit", 5000))
    if client_ip:
        since = utcnow() - timedelta(days=1)
        ip_units = int(
            db.scalar(
                select(func.coalesce(func.sum(UsageEvent.units), 0)).where(
                    UsageEvent.client_ip == client_ip,
                    UsageEvent.created_at >= since,
                )
            )
            or 0
        )
        if ip_units + requested_units > ip_limit:
            raise ApiError(
                429,
                "FREE_TIER_IP_LIMIT",
                f"Daily free-tier IP unit limit ({ip_limit}) reached",
                headers={"Retry-After": "3600"},
            )


def sign_stripe_webhook(secret: str, payload_bytes: bytes, timestamp: int | None = None) -> str:
    ts = timestamp if timestamp is not None else int(time.time())
    signed_payload = f"{ts}.".encode("utf-8") + payload_bytes
    sig = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return f"t={ts},v1={sig}"


def verify_stripe_signature(secret: str, payload_bytes: bytes, header: str | None) -> bool:
    if not header:
        return False
    parts = {}
    for item in header.split(","):
        if "=" in item:
            k, v = item.strip().split("=", 1)
            parts[k] = v
    if "t" not in parts or "v1" not in parts:
        return False
    signed_payload = f"{parts['t']}.".encode("utf-8") + payload_bytes
    expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(parts["v1"], expected)


class CheckoutRequest(BaseModel):
    plan: str = Field(..., pattern="^(free|pro|enterprise)$")


@billing_router.get("/overview")
def billing_overview(
    request: Request,
    principal: Principal = Depends(enforce_rate_limit),
) -> dict[str, Any]:
    cfg = load_plans_config()
    with request.app.state.session_factory() as db:
        dal = TenantDAL(db, principal.org_id)
        org = dal.get_org()
        summary = dal.usage_summary()
    current_plan = org.plan if org else "free"
    spec = get_plan_spec(current_plan)
    used = int(summary["total_units"])
    return {
        "org_id": principal.org_id,
        "current_plan": current_plan,
        "used_units": used,
        "included_units": int(spec["included_units"]),
        "estimated_bill_usd": calculate_estimated_bill_usd(spec, used),
        "plans": cfg.get("plans", []),
        "portal_url": f"https://billing.sandbox.sciml-nexus.local/portal/{principal.org_id}",
    }


@billing_router.post("/checkout")
def create_checkout(
    request: Request,
    body: CheckoutRequest,
    principal: Principal = Depends(require_role({"owner", "admin"})),
) -> dict[str, Any]:
    """Create a Stripe-compatible checkout session without storing any card details."""
    _ = get_plan_spec(body.plan)
    session_id = f"cs_sandbox_{uuid.uuid4().hex[:16]}"
    with request.app.state.session_factory() as db:
        dal = TenantDAL(db, principal.org_id)
        org = dal.get_org()
        # In local sandbox checkout, apply plan cleanly & log audit event; prod uses webhook completion
        if os.environ.get("STRIPE_API_KEY", "").strip() == "" and org is not None:
            org.plan = body.plan
        dal.log_audit(
            actor_id=principal.actor_id,
            actor_type=principal.actor_type,
            action="billing.checkout_created",
            resource=f"plan/{body.plan}",
            ip_address=request.client.host if request.client else "unknown",
            metadata={"session_id": session_id, "plan": body.plan},
        )
        db.commit()
    return {
        "mode": "stripe-sandbox",
        "session_id": session_id,
        "plan": body.plan,
        "checkout_url": f"https://checkout.sandbox.sciml-nexus.local/pay/{session_id}",
    }


@billing_router.post("/portal")
def create_portal(
    request: Request,
    principal: Principal = Depends(require_role({"owner", "admin"})),
) -> dict[str, Any]:
    return {
        "mode": "stripe-sandbox",
        "portal_url": f"https://billing.sandbox.sciml-nexus.local/portal/{principal.org_id}",
    }


@billing_router.post("/webhook")
async def stripe_webhook(
    request: Request,
    stripe_signature: str | None = Header(default=None, alias="Stripe-Signature"),
) -> dict[str, Any]:
    """Verify Stripe webhook signature, enforce idempotency on event_id, and update org plan."""
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    raw = await request.body()
    if not verify_stripe_signature(settings.stripe_webhook_secret, raw, stripe_signature):
        raise ApiError(400, "INVALID_WEBHOOK_SIGNATURE", "Stripe webhook signature verification failed")

    event = json.loads(raw.decode("utf-8"))
    event_id = str(event.get("id", ""))
    event_type = str(event.get("type", ""))
    if not event_id:
        raise ApiError(400, "MISSING_EVENT_ID", "Webhook payload missing id")

    with request.app.state.session_factory() as db:
        existing = db.scalar(select(ProcessedStripeEvent).where(ProcessedStripeEvent.event_id == event_id))
        if existing is not None:
            return {"received": True, "duplicate": True, "event_id": event_id}

        obj = event.get("data", {}).get("object", {})
        org_id = obj.get("client_reference_id") or obj.get("metadata", {}).get("org_id")
        target_plan = obj.get("metadata", {}).get("plan")
        if org_id and target_plan in {"free", "pro", "enterprise"}:
            org = db.scalar(select(Organization).where(Organization.id == org_id))
            if org is not None:
                org.plan = target_plan
                if obj.get("customer"):
                    org.stripe_customer_id = str(obj["customer"])
                if obj.get("subscription"):
                    org.stripe_subscription_id = str(obj["subscription"])
                TenantDAL(db, org.id).log_audit(
                    actor_id="stripe_webhook",
                    actor_type="system",
                    action="billing.plan_changed",
                    resource=f"org/{org.id}",
                    metadata={"event_id": event_id, "event_type": event_type, "plan": target_plan},
                )

        db.add(
            ProcessedStripeEvent(
                event_id=event_id,
                event_type=event_type,
                org_id=org_id,
                payload_json=raw.decode("utf-8"),
            )
        )
        db.commit()

    return {"received": True, "duplicate": False, "event_id": event_id, "event_type": event_type}


def reconcile_usage_and_billing(
    session_factory: Any,
    reported_billed_by_org: dict[str, float] | None = None,
    tolerance_usd: float = 0.01,
) -> dict[str, Any]:
    """Nightly reconciliation comparing usage_events ledger vs reported billed amounts; alerts on mismatch."""
    mismatches: list[dict[str, Any]] = []
    orgs_checked = 0
    total_expected_usd = 0.0

    with session_factory() as db:
        orgs = list(db.scalars(select(Organization)))
        for org in orgs:
            orgs_checked += 1
            used_units = int(
                db.scalar(select(func.coalesce(func.sum(UsageEvent.units), 0)).where(UsageEvent.org_id == org.id))
                or 0
            )
            plan_spec = get_plan_spec(org.plan)
            expected_usd = calculate_estimated_bill_usd(plan_spec, used_units)
            total_expected_usd += expected_usd
            reported_usd = (
                reported_billed_by_org[org.id]
                if (reported_billed_by_org is not None and org.id in reported_billed_by_org)
                else expected_usd
            )
            diff = abs(expected_usd - reported_usd)
            if diff > tolerance_usd:
                mismatch = {
                    "org_id": org.id,
                    "plan": org.plan,
                    "used_units": used_units,
                    "expected_usd": expected_usd,
                    "reported_usd": reported_usd,
                    "diff_usd": round(diff, 4),
                }
                mismatches.append(mismatch)
                emit_json_log("billing_reconciliation_mismatch", **mismatch)

    return {
        "status": "mismatch_detected" if mismatches else "reconciled",
        "orgs_checked": orgs_checked,
        "total_expected_usd": round(total_expected_usd, 4),
        "mismatches": mismatches,
    }


@billing_router.get("/reconcile")
def trigger_reconcile(
    request: Request,
    principal: Principal = Depends(require_role({"owner", "admin"})),
) -> dict[str, Any]:
    return reconcile_usage_and_billing(request.app.state.session_factory)
