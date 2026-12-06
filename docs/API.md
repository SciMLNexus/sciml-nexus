# sciml-nexus Product API Guide (`/v1`)

## Authentication
All write and inference `/v1` routes authenticate via one of:
- **Machine API Key:** `X-API-Key: <secret>` or `Authorization: Bearer <secret>` (hashed with HMAC-SHA256 + server pepper at rest; shown once on `POST /v1/keys`).
- **OIDC Session Cookie:** `POST /v1/auth/oidc/login` sets an `HttpOnly; SameSite=Lax` (`Secure` in production) JWT session cookie `sciml_session`.

Role model (`owner`, `admin`, `member`, `read_only`):
- `read_only`: read catalog, jobs, usage, billing overview.
- `member`: synchronous `/predict`, `/residual`, async `/jobs`, own API keys.
- `admin` / `owner`: kill switch, business telemetry, `/v1/audit`, `/v1/data/delete`, billing changes.

## Core Endpoints

| Method & Path | Purpose | Auth / Notes |
| --- | --- | --- |
| `GET /v1/health/live` | Liveness probe | Public |
| `GET /v1/health/ready` | Readiness (DB + 120-model manifest + cache stats) | Public (`503 DB_UNAVAILABLE` on DB outage) |
| `GET /v1/version` | API version, git commit, model count | Public |
| `GET /v1/license` | Self-hosted license status (`full` or `read_only`) | Public |
| `GET /v1/models` | Catalog (`domain`, `backbone`, `tier`, `release_status`, `search`) | Public; excludes `hidden`/killed by default |
| `GET /v1/models/{id}` | Spec, validation JSON, model card, input bounds/units schema | Public |
| `POST /v1/models/{id}/predict` | Inference (`points`, optional `allow_extrapolation`) | Auth + `predict` scope + quota + rate limit |
| `POST /v1/models/{id}/residual` | Physics PDE residual evaluation via autograd | Auth + `predict` scope |
| `POST /v1/jobs` | Async batch predict / sweep / finetune (`Idempotency-Key` + signed `webhook_url`) | Auth + `jobs` scope (`202 Accepted`) |
| `GET /v1/jobs/{job_id}` | Tenant-isolated job state & result | Auth (`404` across tenants) |
| `GET /v1/usage` | Org unit & compute telemetry | Auth |
| `GET/POST/DELETE /v1/keys` | Create (shown once) and revoke org API keys | Auth |
| `GET /v1/audit?format=csv` | Append-only audit log (`json` or `csv`) | `owner` / `admin` |
| `POST /v1/data/delete` | Delete org job payloads & webhooks immediately | `owner` / `admin` |
| `POST /v1/admin/models/{id}/status` | Zero-redeploy kill switch / `release_status` override | `owner` / `admin` |
| `GET /v1/admin/business-metrics` | Calls per plan, cost per 1k predicts, top models | `owner` / `admin` |
| `GET /v1/billing/overview` | Current plan, quota usage, estimated invoice | Auth |
| `POST /v1/billing/checkout` & `/portal` | Stripe-compatible checkout & customer portal | `owner` / `admin` |
| `POST /v1/billing/webhook` | Signed (`Stripe-Signature`) & idempotent webhook receiver | Signature-verified |
| `GET /metrics` | Prometheus scrape (`X-Metrics-Token` or admin key) | Auth-protected |

## Consistent Errors & Extrapolation
- All `/v1` errors return `{"error": {"code": "...", "message": "...", "request_id": "...", "details": ...}}` with no stack traces.
- Out-of-bounds inputs return `422 BOUND_VIOLATION` unless `allow_extrapolation: true`, in which case response sets `"extrapolating": true` and `"validity": {"in_domain": false, ...}`.

## Typed Python SDK (`sciml-nexus-client`)
```python
from sciml_nexus_client import ScimlNexusClient

with ScimlNexusClient("http://localhost:8000", api_key="sciml_...") as client:
    res = client.predict("005", [[0.25, 0.5]])
    print(res.predictions, res.latency_ms, res.runtime, res.extrapolating)

    job = client.submit_job("001", job_type="predict_batch", points=[[0.0, 0.1], [0.2, 0.3]])
    print(client.get_job(job["job_id"]).status)
```
