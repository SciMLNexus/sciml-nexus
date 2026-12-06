# sciml-nexus Security Architecture

## 1. Multi-Tenant Isolation
- Every tenant-scoped database table (`users`, `api_keys`, `jobs`, `usage_events`, `audit_logs`) is keyed by `org_id`.
- All tenant queries flow through `TenantDAL(session, org_id)` (`sciml_nexus/product/db.py`), which enforces `org_id == self.org_id` filters on reads, mutations, and deletions. Cross-tenant ID probes return `404` and leak zero metadata.

## 2. Authentication, RBAC & Rate Limiting
- **Machine API Keys:** Random tokens prefixed `sciml_...`, stored strictly as keyed HMAC-SHA256 digests (`api_key_pepper`), shown once at creation, scoped (`predict`, `jobs`, `usage`, `admin`), revocable immediately, and tracking `last_used_at`.
- **UI Sessions:** OIDC flow issuing signed `HttpOnly; SameSite=Lax` (`Secure` when HTTPS) JWT cookies.
- **RBAC:** `owner`, `admin`, `member`, `read_only` enforced per route (`require_role`).
- **Rate Limits:** Per-org / per-key token bucket returning `429 RATE_LIMITED` + `Retry-After`.

## 3. Input & Checkpoint Integrity
- Strict HTTP body size enforcement (`413 PAYLOAD_TOO_LARGE` via pure-ASGI `BodySizeLimitMiddleware`).
- Per-call point cap (`SCIML_MAX_POINTS_PER_CALL`, default `8192`), NaN/Inf rejection (`422 INVALID_NUMBER`), coordinate dimensionality check, and manifest domain bounds enforcement.
- Zero pickle loading of user uploads. Model weights loaded strictly via `torch.load(..., map_location="cpu", weights_only=True)` and validated against `weights/bundle.json` SHA-256 digests before caching (`503 CHECKPOINT_INTEGRITY_FAILED` on tamper).

## 4. Container, Web & Supply Chain Hardening
- Multi-stage non-root image (`uid=10001`), `read_only: true` root filesystem, `cap_drop: [ALL]`, `no-new-privileges: true`, `/tmp` tmpfs only, and Docker `HEALTHCHECK`.
- Strict CORS allowlist, CSP (`default-src 'self'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, HSTS in HTTPS production, and TLS/headers at Caddy reverse proxy.
- Locked dependencies (`requirements.lock`), CycloneDX SBOM (`sbom.cdx.json`), `ruff`, `mypy`, `pip-audit`, `gitleaks`, and Trivy scans in [ci.yml](../.github/workflows/ci.yml).
