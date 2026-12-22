"""Security layer: API keys, OIDC/JWT sessions, RBAC, token-bucket rate limits, headers, JSON logging."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import jwt
from fastapi import Depends, HTTPException, Request
from starlette.datastructures import MutableHeaders

from sciml_nexus.product.config import Settings, get_settings
from sciml_nexus.product.db import APIKey, User, hash_api_key, utcnow

logger = logging.getLogger("sciml_nexus.access")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def emit_json_log(event: str, **fields: Any) -> None:
    """Emit structured JSON log line without raw customer payloads."""
    payload = {"event": event, "ts": utcnow().isoformat(), **fields}
    logger.info(json.dumps(payload, default=str))


class ApiError(HTTPException):
    """Consistent structured API error carrying stable error code."""

    def __init__(self, status_code: int, code: str, message: str, details: Any = None, headers: dict[str, str] | None = None):
        super().__init__(
            status_code=status_code,
            detail={"code": code, "message": message, "details": details},
            headers=headers,
        )


@dataclass(frozen=True)
class Principal:
    org_id: str
    actor_id: str
    actor_type: str  # user | api_key
    role: str  # owner | admin | member | read_only
    scopes: tuple[str, ...]
    api_key_id: str | None = None
    email: str | None = None


class TokenBucketLimiter:
    """Thread-safe per-tenant / per-key token-bucket rate limiter."""

    def __init__(self, rate_per_minute: int = 120, burst: int | None = None):
        self.capacity = float(burst if burst is not None else max(5, rate_per_minute))
        self.refill_per_sec = float(rate_per_minute) / 60.0
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)

    def allow(self, key: str, cost: float = 1.0) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            elapsed = max(0.0, now - last)
            tokens = min(self.capacity, tokens + elapsed * self.refill_per_sec)
            if tokens >= cost:
                self._buckets[key] = (tokens - cost, now)
                return True, 0
            deficit = cost - tokens
            retry_after = max(1, int(math.ceil(deficit / max(self.refill_per_sec, 1e-6))))
            self._buckets[key] = (tokens, now)
            return False, retry_after

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def issue_session_token(user: User, settings: Settings, ttl_seconds: int = 86400) -> str:
    now = int(time.time())
    payload = {
        "sub": user.id,
        "org_id": user.org_id,
        "role": user.role,
        "email": user.email,
        "name": user.name,
        "iat": now,
        "exp": now + ttl_seconds,
        "iss": "sciml-nexus",
    }
    return jwt.encode(payload, settings.secret_key, algorithm="HS256")


def decode_session_token(token: str, settings: Settings) -> Principal | None:
    try:
        claims = jwt.decode(token, settings.secret_key, algorithms=["HS256"], options={"require": ["sub", "org_id", "exp"]})
    except Exception:
        return None
    role = str(claims.get("role", "member"))
    scopes = ("predict", "jobs", "usage", "admin") if role in {"owner", "admin"} else ("predict", "jobs", "usage")
    return Principal(
        org_id=str(claims["org_id"]),
        actor_id=str(claims["sub"]),
        actor_type="user",
        role=role,
        scopes=scopes,
        email=claims.get("email"),
    )


def authenticate_request(request: Request) -> Principal:
    """Resolve authenticated Principal from X-API-Key, Bearer token, or signed session cookie."""
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    session_factory = request.app.state.session_factory

    raw_key = request.headers.get("X-API-Key")
    auth_hdr = request.headers.get("Authorization", "")
    bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
    cookie_tok = request.cookies.get("sciml_session", "")

    token = raw_key or bearer or cookie_tok
    if not token:
        raise ApiError(401, "UNAUTHORIZED", "Missing authentication credentials")

    # 1. Session JWT (starts with eyJ or failed API key lookup fallback)
    if not token.startswith("sciml_"):
        principal = decode_session_token(token, settings)
        if principal is not None:
            request.state.principal = principal
            return principal
        if not raw_key and not bearer.startswith("sciml_"):
            raise ApiError(401, "INVALID_TOKEN", "Invalid or expired session token")

    # 2. Hashed API key lookup
    key_hash = hash_api_key(token, settings.api_key_pepper)
    with session_factory() as db:
        row: APIKey | None = db.query(APIKey).filter(APIKey.key_hash == key_hash).first()
        if row is None or row.revoked_at is not None:
            raise ApiError(401, "INVALID_API_KEY", "Invalid or revoked API key")
        user: User | None = db.query(User).filter(User.id == row.user_id).first()
        row.last_used_at = utcnow()
        db.commit()
        scopes = tuple(json.loads(row.scopes_json or "[]"))
        role = user.role if user is not None else "member"
        principal = Principal(
            org_id=row.org_id,
            actor_id=row.user_id,
            actor_type="api_key",
            role=role,
            scopes=scopes,
            api_key_id=row.id,
            email=user.email if user else None,
        )
        request.state.principal = principal
        return principal


def enforce_rate_limit(request: Request, principal: Principal = Depends(authenticate_request)) -> Principal:
    """Check token-bucket quota per org & key; raise 429 with Retry-After on burst exhaustion."""
    limiter: TokenBucketLimiter = request.app.state.rate_limiter
    bucket_key = f"{principal.org_id}:{principal.api_key_id or principal.actor_id}"
    ok, retry_after = limiter.allow(bucket_key)
    if not ok:
        raise ApiError(
            429,
            "RATE_LIMITED",
            "Rate limit exceeded for tenant or API key",
            details={"retry_after_seconds": retry_after},
            headers={"Retry-After": str(retry_after)},
        )
    return principal


def require_role(allowed_roles: set[str], required_scope: str | None = None) -> Callable[[Request, Principal], Principal]:
    def _dep(request: Request, principal: Principal = Depends(enforce_rate_limit)) -> Principal:
        if principal.role not in allowed_roles:
            raise ApiError(403, "FORBIDDEN_ROLE", f"Role '{principal.role}' lacks permission for this action")
        if required_scope and required_scope not in principal.scopes and principal.role not in {"owner", "admin"}:
            raise ApiError(403, "FORBIDDEN_SCOPE", f"Missing required scope '{required_scope}'")
        return principal

    return _dep


class BodySizeLimitMiddleware:
    """Pure ASGI middleware rejecting oversized HTTP bodies early with 413."""

    def __init__(self, app: Any, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        cl_raw = headers.get(b"content-length")
        if cl_raw is not None and cl_raw.isdigit() and int(cl_raw) > self.max_bytes:
            rid = uuid.uuid4().hex
            payload = json.dumps(
                {"error": {"code": "PAYLOAD_TOO_LARGE", "message": f"Body exceeds {self.max_bytes} bytes", "request_id": rid}}
            ).encode("utf-8")
            await send({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": payload})
            return

        if scope.get("method", "GET").upper() in {"GET", "HEAD", "OPTIONS"} and b"content-length" not in headers and b"transfer-encoding" not in headers:
            await self.app(scope, receive, send)
            return

        total = 0
        chunks: list[bytes] = []
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > self.max_bytes:
                    rid = uuid.uuid4().hex
                    payload = json.dumps(
                        {"error": {"code": "PAYLOAD_TOO_LARGE", "message": f"Body exceeds {self.max_bytes} bytes", "request_id": rid}}
                    ).encode("utf-8")
                    await send({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json")]})
                    await send({"type": "http.response.body", "body": payload})
                    return
                chunks.append(chunk)
                more = message.get("more_body", False)
            else:
                more = False

        buffered = b"".join(chunks)
        sent = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, _replay_receive, send)


class RequestContextAndSecurityMiddleware:
    """Pure ASGI middleware attaching request_id, structured JSON logs, and security headers."""

    def __init__(self, app: Any, cookie_secure: bool = False):
        self.app = app
        self.cookie_secure = cookie_secure

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        req_headers = dict(scope.get("headers", []))
        raw_rid = req_headers.get(b"x-request-id")
        rid = raw_rid.decode("latin-1") if raw_rid else uuid.uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = rid

        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET"))
        t0 = time.perf_counter()

        async def _send_wrapper(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                hdrs = MutableHeaders(scope=message)
                hdrs["X-Request-Id"] = rid
                hdrs["X-Content-Type-Options"] = "nosniff"
                hdrs["X-Frame-Options"] = "DENY"
                hdrs["Referrer-Policy"] = "strict-origin-when-cross-origin"
                hdrs["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
                hdrs["Content-Security-Policy"] = (
                    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; font-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
                )
                if self.cookie_secure:
                    hdrs["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"

                if path.startswith("/v1"):
                    from sciml_nexus.product.metrics import HTTP_REQUESTS

                    status_code = int(message.get("status", 500))
                    principal: Principal | None = state.get("principal")
                    model_id = state.get("model_id")
                    HTTP_REQUESTS.labels(
                        method=method,
                        path=path,
                        status=str(status_code),
                        model_id=str(model_id or "none"),
                    ).inc()
                    emit_json_log(
                        "http_request",
                        request_id=rid,
                        method=method,
                        path=path,
                        status_code=status_code,
                        latency_ms=latency_ms,
                        org_id=principal.org_id if principal else None,
                        model_id=model_id,
                    )
            await send(message)

        await self.app(scope, receive, _send_wrapper)
