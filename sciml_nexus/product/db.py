"""SQLAlchemy database engine, multi-tenant ORM schema, and strict org_id Data Access Layer."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Organization(Base):
    __tablename__ = "organizations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    plan: Mapped[str] = mapped_column(String(32), default="free", nullable=False)
    stripe_customer_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    stripe_subscription_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(64), ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    email: Mapped[str] = mapped_column(String(256), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="member", nullable=False)  # owner|admin|member|read_only
    email_verified: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    oidc_sub: Mapped[str | None] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class APIKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(64), ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(32), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    scopes_json: Mapped[str] = mapped_column(Text, default='["predict","jobs","usage"]', nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (UniqueConstraint("org_id", "idempotency_key", name="uq_jobs_org_idempotency"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(64), ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    created_by: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)  # predict_batch|sweep|finetune
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True, nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    webhook_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    webhook_secret: Mapped[str | None] = mapped_column(String(128), nullable=True)
    timeout_s: Mapped[int] = mapped_column(Integer, default=120, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    compute_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class UsageEvent(Base):
    """Append-only metering ledger."""

    __tablename__ = "usage_events"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(64), ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    api_key_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_id: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)  # predict|residual|job
    units: Mapped[int] = mapped_column(Integer, default=0, nullable=False)  # prediction points
    compute_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    client_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)


class AuditLog(Base):
    """Append-only security & administrative audit log."""

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(64), ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    actor_id: Mapped[str] = mapped_column(String(64), nullable=False)
    actor_type: Mapped[str] = mapped_column(String(32), nullable=False)  # user|api_key|system
    action: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    resource: Mapped[str] = mapped_column(String(128), nullable=False)
    ip_address: Mapped[str] = mapped_column(String(64), default="unknown", nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)


class WebhookDelivery(Base):
    __tablename__ = "webhook_deliveries"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    job_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    url: Mapped[str] = mapped_column(String(512), nullable=False)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    delivered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ModelOverride(Base):
    """Runtime model kill switch and release_status override (no redeploy needed)."""

    __tablename__ = "model_overrides"

    model_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    release_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    killed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_by: Mapped[str] = mapped_column(String(64), default="system", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ProcessedStripeEvent(Base):
    __tablename__ = "processed_stripe_events"

    event_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    org_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


def hash_api_key(raw_key: str, pepper: str) -> str:
    """Compute keyed HMAC-SHA256 hash of a raw API key for storage."""
    return hmac.new(pepper.encode("utf-8"), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()


def build_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, future=True, pool_pre_ping=True, connect_args=connect_args)


def init_db(engine: Engine) -> sessionmaker[Session]:
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class TenantDAL:
    """Single Data Access Layer enforcing strict org_id tenant isolation on all tenant resources."""

    def __init__(self, session: Session, org_id: str):
        if not org_id:
            raise ValueError("TenantDAL requires a non-empty org_id")
        self.session = session
        self.org_id = org_id

    def get_org(self) -> Organization | None:
        return self.session.scalar(select(Organization).where(Organization.id == self.org_id))

    def list_users(self) -> list[User]:
        return list(self.session.scalars(select(User).where(User.org_id == self.org_id).order_by(User.created_at)))

    def list_api_keys(self) -> list[APIKey]:
        return list(
            self.session.scalars(
                select(APIKey).where(APIKey.org_id == self.org_id).order_by(APIKey.created_at.desc())
            )
        )

    def create_api_key(
        self,
        *,
        user_id: str,
        name: str,
        scopes: list[str],
        pepper: str,
        raw_override: str | None = None,
    ) -> tuple[APIKey, str]:
        prefix = f"sciml_{secrets.token_hex(4)}"
        raw = raw_override or f"{prefix}_{secrets.token_urlsafe(24)}"
        row = APIKey(
            id=f"key_{uuid.uuid4().hex[:16]}",
            org_id=self.org_id,
            user_id=user_id,
            name=name,
            key_prefix=raw[:14],
            key_hash=hash_api_key(raw, pepper),
            scopes_json=json.dumps(scopes),
        )
        self.session.add(row)
        return row, raw

    def get_api_key(self, key_id: str) -> APIKey | None:
        return self.session.scalar(
            select(APIKey).where(APIKey.org_id == self.org_id, APIKey.id == key_id)
        )

    def revoke_api_key(self, key_id: str) -> APIKey | None:
        row = self.get_api_key(key_id)
        if row is None:
            return None
        row.revoked_at = utcnow()
        return row

    def create_job(
        self,
        *,
        created_by: str,
        model_id: str,
        job_type: str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        timeout_s: int = 120,
    ) -> tuple[Job, bool]:
        if idempotency_key:
            existing = self.session.scalar(
                select(Job).where(Job.org_id == self.org_id, Job.idempotency_key == idempotency_key)
            )
            if existing is not None:
                return existing, False

        job = Job(
            id=f"job_{uuid.uuid4().hex[:16]}",
            org_id=self.org_id,
            created_by=created_by,
            model_id=model_id,
            job_type=job_type,
            status="queued",
            payload_json=json.dumps(payload),
            idempotency_key=idempotency_key,
            webhook_url=webhook_url,
            webhook_secret=webhook_secret,
            timeout_s=timeout_s,
        )
        self.session.add(job)
        return job, True

    def get_job(self, job_id: str) -> Job | None:
        return self.session.scalar(select(Job).where(Job.org_id == self.org_id, Job.id == job_id))

    def list_jobs(self, limit: int = 50) -> list[Job]:
        return list(
            self.session.scalars(
                select(Job)
                .where(Job.org_id == self.org_id)
                .order_by(Job.created_at.desc())
                .limit(limit)
            )
        )

    def record_usage(
        self,
        *,
        model_id: str,
        event_type: str,
        units: int,
        compute_seconds: float,
        request_id: str,
        user_id: str | None = None,
        api_key_id: str | None = None,
        idempotency_key: str | None = None,
        client_ip: str | None = None,
    ) -> UsageEvent:
        ev = UsageEvent(
            id=f"usg_{uuid.uuid4().hex[:16]}",
            org_id=self.org_id,
            user_id=user_id,
            api_key_id=api_key_id,
            model_id=model_id,
            event_type=event_type,
            units=units,
            compute_seconds=compute_seconds,
            request_id=request_id,
            idempotency_key=idempotency_key,
            client_ip=client_ip,
        )
        self.session.add(ev)
        return ev

    def usage_summary(self) -> dict[str, Any]:
        totals = self.session.execute(
            select(
                func.coalesce(func.sum(UsageEvent.units), 0),
                func.coalesce(func.sum(UsageEvent.compute_seconds), 0.0),
                func.count(UsageEvent.id),
            ).where(UsageEvent.org_id == self.org_id)
        ).one()
        by_model_rows = self.session.execute(
            select(
                UsageEvent.model_id,
                func.coalesce(func.sum(UsageEvent.units), 0),
                func.coalesce(func.sum(UsageEvent.compute_seconds), 0.0),
                func.count(UsageEvent.id),
            )
            .where(UsageEvent.org_id == self.org_id)
            .group_by(UsageEvent.model_id)
            .order_by(func.sum(UsageEvent.units).desc())
        ).all()
        return {
            "org_id": self.org_id,
            "total_units": int(totals[0]),
            "total_compute_seconds": round(float(totals[1]), 6),
            "total_calls": int(totals[2]),
            "by_model": [
                {
                    "model_id": r[0],
                    "units": int(r[1]),
                    "compute_seconds": round(float(r[2]), 6),
                    "calls": int(r[3]),
                }
                for r in by_model_rows
            ],
        }

    def log_audit(
        self,
        *,
        actor_id: str,
        actor_type: str,
        action: str,
        resource: str,
        ip_address: str = "unknown",
        metadata: dict[str, Any] | None = None,
    ) -> AuditLog:
        entry = AuditLog(
            id=f"aud_{uuid.uuid4().hex[:16]}",
            org_id=self.org_id,
            actor_id=actor_id,
            actor_type=actor_type,
            action=action,
            resource=resource,
            ip_address=ip_address,
            metadata_json=json.dumps(metadata or {}),
        )
        self.session.add(entry)
        return entry

    def list_audit_logs(self, limit: int = 100) -> list[AuditLog]:
        return list(
            self.session.scalars(
                select(AuditLog)
                .where(AuditLog.org_id == self.org_id)
                .order_by(AuditLog.created_at.desc())
                .limit(limit)
            )
        )

    def delete_tenant_operational_data(self) -> dict[str, int]:
        """Honor customer delete-on-request policy for jobs and webhook payloads."""
        jobs_res: Any = self.session.execute(delete(Job).where(Job.org_id == self.org_id))
        wh_res: Any = self.session.execute(delete(WebhookDelivery).where(WebhookDelivery.org_id == self.org_id))
        return {
            "deleted_jobs": int(getattr(jobs_res, "rowcount", 0) or 0),
            "deleted_webhook_deliveries": int(getattr(wh_res, "rowcount", 0) or 0),
        }


DEMO_API_KEY = "sciml_demo_local_dev_key_do_not_use_in_prod"


def seed_demo_data(session_factory: sessionmaker[Session], pepper: str) -> dict[str, str]:
    """Idempotently seed a demo organization, owner user, and demo API key for local/compose demo."""
    with session_factory() as session:
        org = session.scalar(select(Organization).where(Organization.id == "org_demo"))
        if org is None:
            org = Organization(id="org_demo", name="Nexi Research Demo Org", plan="pro", status="active")
            session.add(org)
            session.flush()

        user = session.scalar(select(User).where(User.id == "usr_demo_owner"))
        if user is None:
            user = User(
                id="usr_demo_owner",
                org_id="org_demo",
                email="demo@sciml-nexus.local",
                name="Nexi Operator",
                role="owner",
                email_verified=True,
                oidc_sub="sandbox-demo-owner",
            )
            session.add(user)
            session.flush()

        demo_hash = hash_api_key(DEMO_API_KEY, pepper)
        existing_key = session.scalar(select(APIKey).where(APIKey.key_hash == demo_hash))
        if existing_key is None:
            dal = TenantDAL(session, "org_demo")
            dal.create_api_key(
                user_id="usr_demo_owner",
                name="Demo Operator Key",
                scopes=["predict", "jobs", "usage", "admin"],
                pepper=pepper,
                raw_override=DEMO_API_KEY,
            )
            dal.log_audit(
                actor_id="system",
                actor_type="system",
                action="demo.seeded",
                resource="org/org_demo",
                metadata={"note": "Seeded initial demo organization"},
            )
        session.commit()
    return {"org_id": "org_demo", "user_id": "usr_demo_owner", "api_key": DEMO_API_KEY}
