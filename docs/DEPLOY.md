# sciml-nexus Deployment Guide

## Single-Unit Architecture
One container image (`sciml-nexus:0.1.0`) executes all three runtime roles via its command flag:
- `serve`: FastAPI `/v1` + legacy API + pre-built static Nexi React UI (`web/dist`)
- `worker`: Resumable PostgreSQL async job worker + HMAC-SHA256 webhook delivery
- `migrate`: Alembic database schema migration + optional demo org seeding

Model weights (`weights/checkpoints/*.pt` + `weights/bundle.json`) are mounted as a separate versioned read-only bundle (`/app/weights:ro`), verified by SHA-256 on load.

## Quickstart (`docker compose up`)
Zero configuration edits needed for local evaluation:
```bash
docker compose up -d --wait
```
This launches PostgreSQL 16, runs Alembic migrations (`migrate`), starts `app` (port `8000`, uid `10001`, read-only rootfs, all Linux capabilities dropped), starts `worker`, and routes through Caddy reverse proxy on port `8080`.

Open `http://localhost:8080` for the Nexi UI or inspect `http://localhost:8080/v1/health/ready`.

## Production Configuration (`.env`)
Copy `.env.example` to `.env` and set strong values before production launch:
1. `SCIML_ENV=production` (enforces PostgreSQL `DATABASE_URL` and explicit `SCIML_SECRET_KEY`).
2. `SCIML_SECRET_KEY`, `SCIML_API_KEY_PEPPER`, `SCIML_METRICS_TOKEN`, `STRIPE_WEBHOOK_SECRET` from a secrets manager.
3. `SCIML_CORS_ORIGINS` set strictly to your production domain(s) and `SCIML_COOKIE_SECURE=1`.
4. `SCIML_SEED_DEMO=0` in production environments.
5. `SCIML_OIDC_ISSUER` & `SCIML_OIDC_CLIENT_ID` pointed to Google / Microsoft / Okta OIDC.
6. Optional Redis caching profile (`docker compose --profile cache up -d`).

## Self-Hosted Offline Licensing
Generate and sign an offline license JSON via `sciml_nexus.product.license.sign_license_payload` and set `SCIML_LICENSE_FILE=/path/to/license.json`. If expired or invalid, the server degrades gracefully into `read_only` mode (`X-SciML-License-Warning` / `/v1/license`), preserving read access without abrupt outage.

## Kubernetes (Helm) & Cloud (Terraform)
- Helm chart: [deploy/helm/](../deploy/helm/Chart.yaml) uses the exact same image, flags (`serve`/`worker`), non-root security context, and env variables.
- Reference AWS ECS Fargate + Secrets Manager Terraform: [deploy/terraform/main.tf](../deploy/terraform/main.tf).
