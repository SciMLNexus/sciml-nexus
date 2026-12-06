# sciml-nexus Product Specification (SPEC_PRODUCT.md)

## B0. Role and rules

You are a principal platform engineer, security engineer and product designer. Take the existing `sciml-nexus` repository (120 models, CLI, FastAPI) and turn it into a hardened, observable, single-unit deployable product with a minimalist web UI. **Do not rewrite model math.** Do not change model behavior except to fix proven bugs, and record every such fix in `CHANGELOG.md`. Never fake results, skip tests, or weaken a gate to pass it. Commit and update `PROGRESS_PRODUCT.md` after every phase.

**Architecture principle: a modular monolith.** One codebase, one container image, one command to run. Do not introduce microservices, Kubernetes-only features, or message brokers unless a measured need appears. Simplicity is an enterprise feature.

## B1. Hardening phase 1: correctness freeze

1. Run the full 120-model suite and the convergence suite. Produce `validation/<id>.json` per model: rel-L2 error vs reference, residual norms, test date, git commit, seed, tier, status.
2. Generate a **Model Card** per model (`modelcards/<id>.md`) from the manifest plus the validation JSON: equation, assumptions, input bounds, units, output meaning, measured error, known limits, and a plain-language "do not use for" line. Reduced models must state exactly what was simplified.
3. **Golden-output regression:** for each model save 32 fixed input points and their expected outputs from the frozen checkpoint (`golden/<id>.npz`). A test fails if outputs drift beyond tolerance. This protects customers from silent changes.
4. **Release gating:** a model is `production` only if validation exists, error is within its declared target, and the golden test passes. Otherwise it is `preview` or hidden. Encode this in `release_status` in the manifest; the API and UI read it.

## B2. Hardening phase 2: performance optimization

Optimize **inference** first (customers pay for latency); training speed is secondary. Measure before and after every change and record in `perf/REPORT.md`.

1. **Baseline:** per model, p50/p95 latency at batch sizes 1, 32, 1024 on CPU and (if available) GPU; peak memory; cold-start time. Use `torch.inference_mode()` everywhere.
2. **Cheap wins, in order:** eval mode and `inference_mode`; fuse and cache Fourier feature matrices and constant tensors; avoid autograd in prediction (it is needed only for `/residual`); `torch.compile` where it gives a measured gain and does not break outputs; float32 default, bf16/fp16 only on GPU and only if golden tests still pass; dynamic batching in the server for small requests.
3. **Export-based runtimes:** where a model exports cleanly, use ONNX Runtime or TorchScript for serving, with an automatic fallback to eager PyTorch. Quantization (int8) only if golden-output error stays within tolerance; never quantize the model types sensitive to precision (stiff UDE/Neural ODE, shock-capturing PINNs) without validation.
4. **Lazy loading with an LRU cache:** load model weights on first request; keep the N most-used in memory (configurable); preload a configured "hot set" at startup. Target a total image size and startup time you can state (measure, then set targets).
5. **Training/long jobs go async** (B3), never on the request thread. Cap request sizes (points per call) to protect the server.
6. **Acceptance:** documented speedup, zero golden-test regressions, no model slower than baseline.

## B3. Product API

Keep FastAPI. Make it a real product API:

- **Versioned:** `/v1/...`. Never break v1; add v2 instead.
- **Endpoints:** `GET /v1/models` (filter by domain, backbone, tier, status), `GET /v1/models/{id}` (spec, model card, validation summary), `POST /v1/models/{id}/predict`, `POST /v1/models/{id}/residual`, `POST /v1/jobs` (async: batch prediction, fine-tune, large sweep), `GET /v1/jobs/{job_id}`, `GET /v1/usage`, `GET /v1/health/live`, `GET /v1/health/ready`, `GET /v1/version`.
- **Input validation:** pydantic schemas generated from each model's manifest (names, units, bounds). Reject out-of-domain inputs with a clear error, or flag extrapolation in the response (`"extrapolating": true`) according to a per-model setting.
- **Response envelope:** always include `model_id`, `model_version`, `tier`, `status`, `request_id`, `latency_ms`, and an `uncertainty` or `validity` field where available.
- **Errors:** one consistent JSON error format with stable error codes; no stack traces to clients.
- **Idempotency keys** on job creation and anything billable; **webhooks** on job completion with signed payloads.
- **OpenAPI docs** published, plus a small typed Python SDK (`sciml-nexus-client`) with retries and timeouts.
- **Async jobs:** a simple in-process worker pool backed by Postgres (job table) or Redis. Start with Postgres only if possible. Jobs are resumable and have timeouts.

## B4. Security and multi-tenancy (non-negotiable)

1. **Auth:** API keys (hashed at rest, shown once, scoped, revocable, with last-used time) for machines; OIDC login (Google/Microsoft/generic OIDC) for the UI; SSO/SAML only in the Enterprise tier. Role model: owner, admin, member, read-only.
2. **Tenant isolation:** every row and every file belongs to an `org_id`; every query is filtered by it through one data-access layer; add tests that try cross-tenant access and must fail.
3. **Rate limiting and quotas** per key and per org (token bucket in Redis, or in-memory for single node), with `429` and `Retry-After`.
4. **Input hardening:** body size limits, point-count limits, finite-number checks (reject NaN/Inf), timeouts, no pickle loading of user files, safe checkpoint loading (`weights_only=True`), checksum verification of every weight file on load.
5. **Secrets:** only from environment or a secrets manager; none in images, repo or logs. Add a secret scanner to CI.
6. **Container hardening:** multi-stage build, non-root user, read-only root filesystem, dropped capabilities, no shell tools in the final image if feasible, pinned base image digest, `HEALTHCHECK`.
7. **Web:** strict CORS allowlist, security headers (CSP, HSTS, X-Content-Type-Options, frame protections), cookies `HttpOnly; Secure; SameSite`, TLS terminated at the proxy.
8. **Audit log:** who did what, when, from where (login, key created, job run, plan change); append-only table; exportable for enterprise.
9. **Data policy:** customer inputs are not used for training by default; configurable retention; delete-on-request endpoint. Document it in `docs/DATA_POLICY.md`.

## B5. Supply-chain and quality gates

- Lock dependencies (`uv.lock` or hashed `requirements.lock`); no floating versions in the image.
- CI must run: lint (ruff), types (mypy on `core/` and `api/`), unit and 120-model tests, coverage threshold, `pip-audit`, container scan (Trivy), secret scan (gitleaks), license scan, and generate an **SBOM** (Syft, CycloneDX format). Fail the build on high or critical findings that have a fix.
- Sign release images (cosign) and publish the SBOM with each release.
- Reproducible builds: the same commit produces the same image digest as far as practical.

## B6. Packaging: the single unit

**Deliverable: `docker compose up` brings up the entire product.**

```text
sciml-nexus-product/
  Dockerfile                 # multi-stage; targets: cpu, gpu
  compose.yaml               # app + postgres + redis (optional) + reverse proxy
  .env.example               # every setting documented
  deploy/
    helm/                    # optional Helm chart (same image, same env vars)
    terraform/               # optional: one reference cloud example
  weights/                   # versioned model bundle (not baked into code)
    bundle.json              # model ids, versions, sha256, sizes, release_status
  web/                       # the UI (B10), built into static files
  docs/                      # runbook, data policy, security, API guide
```

- **One image runs three roles via a flag:** `serve` (API plus static UI), `worker` (async jobs), `migrate` (database migrations). Same image everywhere.
- **Weights are a separate versioned bundle**, verified by checksum, mounted or pulled at startup.
- **License enforcement for self-hosted:** a signed license file (expiry, org, allowed models, seat count) verified offline; the app degrades gracefully (read-only, warning banner) when expired, not abruptly.
- **Config:** 12-factor, environment variables only, validated at startup with clear failure messages. Provide sane defaults so `docker compose up` works with zero edits for a demo.
- **Database:** Postgres (SQLite allowed for demo mode only), migrations via Alembic, automated backup instructions.
- **Zero-downtime upgrades:** health/readiness endpoints; migrations are backward-compatible for one version.
- **Targets to define after baseline (write them in the README):** image size, cold-start time, memory floor, minimum machine spec for CPU-only demo.

## B7. Observability and operations

- **Structured JSON logs** with `request_id`, `org_id`, `model_id`, latency; never log input payload values by default.
- **Metrics (Prometheus `/metrics`, auth-protected):** requests, errors, latency histograms by model, queue depth, cache hit rate, GPU/CPU use, per-org usage. Ship a Grafana dashboard JSON.
- **Tracing:** OpenTelemetry, off by default, one env var to enable.
- **Business metrics:** calls per plan, cost per 1,000 predictions, top models, error rate per model. These feed pricing decisions.
- **Runbook (`docs/RUNBOOK.md`):** start/stop, upgrade, rollback, backup/restore, key rotation, "service is slow", "model returns wrong answer" (how to quarantine a model: flip `release_status` to hidden without redeploying).
- **Kill switch per model** via config or API (admin only).

## B8. Reliability and load testing

- Define SLOs after baseline (for example availability and p95 latency for predict). Write them in `docs/SLO.md`.
- Load test with k6 or Locust: steady load, spike, soak (1 hour), and a mixed-model profile. Record results in `perf/LOAD.md`.
- Failure drills: kill the worker mid-job (job must resume or fail cleanly), lose the database briefly (readiness fails, no corruption), corrupt a weight file (checksum rejects it and the model is quarantined).
- Backpressure: when overloaded return `503` with `Retry-After`, never hang.

## B9. CI/CD

```text
PR:       lint > types > unit > smoke(120) > security scans > build image > integration (compose up + API tests + UI e2e)
main:     all of the above > push image > sign > SBOM > deploy to staging > staging smoke > manual approval > production
rollback: redeploy previous image digest; weights bundle is versioned separately
```

## B10. The UI: minimalist and cute

**Feel:** calm, friendly, tiny delight. Think soft paper, rounded shapes, one little mascot. Zero clutter.

**Stack:** Vite + React + TypeScript + Tailwind CSS, built to static files and served by the same FastAPI container. No CDN dependencies (fonts and assets self-hosted). Charts with **uPlot** or Recharts.

**Design tokens (`tokens.css`):**

| Token | Light | Dark |
| --- | --- | --- |
| Background | `#FFF9F2` | `#1B1A22` |
| Surface (cards) | `#FFFFFF` | `#25242E` |
| Text | `#2B2833` | `#F3EFF8` |
| Muted text | `#7A7585` | `#A39FB0` |
| Primary | `#8B7CFF` | `#A89CFF` |
| Success | `#6BCB9B` | `#7DDBAB` |
| Warning | `#FFC970` | `#FFD28A` |
| Error | `#FF8A9B` | `#FF9FAD` |

- **Radius:** 20px cards, 14px inputs, full-pill buttons and badges. **Shadows:** one soft shadow, low contrast. **Spacing:** 8px grid, generous whitespace.
- **Domain colors:** fluids `#9ADCFF`, heat `#FFB39A`, solids `#B7D9A8`, EM/optics `#CDB8FF`, chemistry `#9AE6D0`, energy `#FFE08A`, aerospace `#A9B8FF`, finance `#FFB8D2`.
- **Mascot:** **Nexi** inline SVG blob (happy, thinking, oops, sleepy), gentle bounce respecting `prefers-reduced-motion`.
- **Screens:** (1) Home / Catalog, (2) Model page, (3) Compare, (4) Usage & Keys, (5) Billing & Plan, (6) Admin + Settings.

## B11. Billing and metering

- Meter every billable call in an append-only usage table (`org_id`, `model_id`, `units`, `timestamp`, `request_id`). Units: predict points, job compute seconds.
- Stripe or equivalent for subscriptions, usage-based billing, invoices, tax and customer portal. **Never store card data.** Verify webhooks by signature; handle retries idempotently.
- Plans, quotas and prices live in config or database, not in code.
- Free tier abuse controls: per-IP and per-account limits, email verification.
- Reconcile usage table totals against billed amounts in a nightly check; alert on mismatch.

## B12. Documentation to ship

`README.md`, `docs/API.md`, `docs/DEPLOY.md`, `docs/RUNBOOK.md`, `docs/SECURITY.md`, `docs/DATA_POLICY.md`, `docs/SLO.md`, `modelcards/`, `THIRD_PARTY_NOTICES`, `CHANGELOG.md`, and one-page `docs/SECURITY_QUESTIONNAIRE.md`.

## B13. Definition of Done

1. `docker compose up` on a clean machine yields a working UI and API in one step, with seeded demo data.
2. All 120 models pass tests; every `production` model has a validation JSON, model card and golden test.
3. Performance report shows measured improvement; no golden regressions.
4. Security gates pass: no unresolved high/critical findings; cross-tenant tests pass; secrets scan clean; image runs non-root.
5. Load, soak and failure drills completed and documented.
6. UI meets B10, including accessibility and Lighthouse targets; Playwright suite green.
7. Billing works end to end in sandbox with correct metering and reconciliation.
8. CI/CD builds, scans, signs and deploys to staging automatically; rollback tested once.
9. All docs in B12 exist.
10. A final `LAUNCH_CHECKLIST.md` lists every item with pass or fail and evidence links. Report any item not met honestly.
