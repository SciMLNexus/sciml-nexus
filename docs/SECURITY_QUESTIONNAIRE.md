# sciml-nexus One-Page Enterprise Security Questionnaire

| Topic | Control / Implementation | Evidence |
| --- | --- | --- |
| **Deployment Model** | Single-unit Docker container (`serve` / `worker` / `migrate`) deployable in customer VPC or self-hosted air-gapped with offline signed license. | [Dockerfile](../Dockerfile), [compose.yaml](../compose.yaml), [license.py](../sciml_nexus/product/license.py) |
| **Tenant Data Isolation** | Strict `org_id` partitioning enforced via centralized `TenantDAL`; automated cross-tenant access tests fail closed (`404`). | [db.py](../sciml_nexus/product/db.py), [test_product_v1.py](../tests/test_product_v1.py) |
| **Customer Training Policy** | Customer coordinates & outputs are **never** used to train shared weights and are **never** written to logs or training stores. | [DATA_POLICY.md](DATA_POLICY.md) |
| **Data Retention & Deletion** | Configurable retention (`SCIML_DATA_RETENTION_DAYS`, default 30d); immediate self-serve purge via `POST /v1/data/delete`. | [v1_router.py](../sciml_nexus/product/v1_router.py) |
| **Authentication & RBAC** | OIDC SSO for UI (`HttpOnly; SameSite` cookies), hashed/scoped/revocable API keys for automation, 4 roles (`owner`, `admin`, `member`, `read_only`). | [security.py](../sciml_nexus/product/security.py) |
| **Encryption & Secrets** | TLS terminated at reverse proxy (Caddy/LB); HSTS enabled in prod; secrets injected strictly via env/secrets manager (`gitleaks` scanned in CI). | [Caddyfile](../deploy/Caddyfile), [.env.example](../.env.example) |
| **Artifact & Model Integrity** | No user pickle uploads; weights loaded with `weights_only=True` and SHA-256 verified against `weights/bundle.json`. | [runtime.py](../sciml_nexus/core/runtime.py) |
| **Audit Logging** | Immutable append-only `audit_logs` capturing auth, key changes, jobs, plan changes, model quarantines, and deletions; CSV/JSON exportable. | [v1_router.py](../sciml_nexus/product/v1_router.py) |
| **Payment & Card Data** | **Zero card data stored.** All checkout/portal/tax flows delegated to Stripe with signed idempotent webhooks. | [billing.py](../sciml_nexus/product/billing.py) |
| **Container & Supply Chain** | Non-root uid `10001`, read-only rootfs, dropped Linux caps, locked deps (`requirements.lock`), CycloneDX SBOM (`sbom.cdx.json`), Trivy & `pip-audit` in CI. | [ci.yml](../.github/workflows/ci.yml), [sbom.cdx.json](../sbom.cdx.json) |
| **Availability & Incidents** | Defined SLOs, `503` backpressure, auth-protected `/metrics` + Grafana dashboard, zero-redeploy model kill switch, tested runbook drills. | [SLO.md](SLO.md), [RUNBOOK.md](RUNBOOK.md), [LOAD.md](../perf/LOAD.md) |
