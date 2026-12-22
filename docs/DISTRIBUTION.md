# sciml-nexus Distribution Plan & Release Guide

This document defines the commercial distribution architecture, release artifacts, target registries, and step-by-step publishing workflow for **sciml-nexus**.

---

## 1. Distribution Channels & Artifact Matrix

| Channel / System | What Gets Published | Target Audience | Access / Licensing |
| --- | --- | --- | --- |
| **1. GitHub Repository + Releases** | Full source (or private Enterprise repo), [ci.yml](../.github/workflows/ci.yml), release notes, [sbom.cdx.json](../sbom.cdx.json), signed checksums ([weights/bundle.json](../weights/bundle.json)), and versioned checkpoint archives | Engineering teams, CI/CD, enterprise security reviewers | Private/Public GitHub repo + GitHub Releases for model weights bundles |
| **2. Container Registry (GHCR & Docker Hub)** | Single hardened multi-role image (`ghcr.io/<owner>/sciml-nexus:0.1.0` & `:latest`) running `serve`, `worker`, or `migrate` | Cloud SaaS, Self-Hosted VPC (`docker compose up`), Kubernetes (`deploy/helm/`) | Public or token-gated (`GHCR` / `docker.io`); signed with `cosign` in CI |
| **3. PyPI (`sciml-nexus-client` & `sciml-nexus`)** | Lightweight typed Python SDK (`sdk/sciml-nexus-client/`) for API customers + full library package (`pyproject.toml`) | Data scientists, simulation engineers, CAE pipelines | Public PyPI (`pip install sciml-nexus-client`) |
| **4. Cloud SaaS (`app.sciml-nexus.com`)** | Hosted API + Nexi Studio UI (`Free` sandbox & metered `Pro` plans backed by Stripe + Postgres + Redis) | Startups, researchers, SMB engineering teams, evaluation pilots | Self-serve signup + OIDC + Stripe subscriptions |
| **5. Enterprise Air-Gapped / VPC Kit** | Offline bundle: `sciml-nexus-0.1.0-oci.tar.gz` + `weights-bundle-0.1.0.tar.gz` + `compose.yaml` / Helm chart + signed `license.json` | Aerospace, defense, automotive, pharma, energy, quant funds | Annual Enterprise contract; offline license enforced via [license.py](../sciml_nexus/product/license.py) |

---

## 2. Three-Tier Packaging Architecture

1. **Code + Nexi UI Image (`sciml-nexus:<version>`) — ~370–450 MB OCI compressed**
   - Built via multi-stage [Dockerfile](../Dockerfile): `web-builder` compiles React/Tailwind/uPlot static assets (`web/dist`), `py-builder` installs locked `requirements.lock` + CPU PyTorch, runtime runs as non-root `uid=10001`.
2. **Versioned Weights Bundle (`weights/`) — Mounted Read-Only External Volume**
   - Decoupled from the application image (`weights/bundle.json` + `weights/checkpoints/*.pt`) so model weight updates, hotfixes, or customer-specific fine-tunes can be rolled out independently and verified via SHA-256 on load.
3. **Typed Client SDK (`sciml-nexus-client`) — ~4 KB wheel**
   - Zero PyTorch dependency; requires only `httpx` and `pydantic` for calling `/v1` APIs with retries, timeouts, and idempotency keys.

---

## 3. Exact Commands to Push & Publish

> **Pre-check:** Never commit `.env`, API secrets, private signing keys, or `weights/checkpoints/*.pt` into git. Check `git status` is clean before tagging a release.

### A. Push Repository to GitHub
Create an empty repository on GitHub (e.g., `https://github.com/SciMLNexus/sciml-nexus.git`), then link and push:

```bash
git branch -M main
git remote add origin https://github.com/SciMLNexus/sciml-nexus.git
git push -u origin main
git tag -a v0.1.0 -m "sciml-nexus v0.1.0 initial product release"
git push origin v0.1.0
```
Once pushed, [.github/workflows/ci.yml](../.github/workflows/ci.yml) automatically runs `ruff`, `mypy`, `pytest`, `pip-audit`, `gitleaks`, Docker build, **Trivy**, **Syft SBOM**, and **Playwright E2E**.

### B. Push Container Image to GitHub Container Registry (GHCR) & Docker Hub
Authenticate once with a GitHub PAT (`write:packages` scope) or Docker Hub token:

```bash
# 1. Build final production CPU image (includes web/dist UI & locked Python deps)
docker build --target cpu -t sciml-nexus:0.1.0 .

# 2A. Push to GitHub Container Registry (GHCR)
echo "$GITHUB_PAT" | docker login ghcr.io -u raja1802 --password-stdin
docker tag sciml-nexus:0.1.0 ghcr.io/scimlnexus/sciml-nexus:0.1.0
docker tag sciml-nexus:0.1.0 ghcr.io/scimlnexus/sciml-nexus:latest
docker push ghcr.io/scimlnexus/sciml-nexus:0.1.0
docker push ghcr.io/scimlnexus/sciml-nexus:latest

# 2B. (Optional) Push to Docker Hub
docker login
docker tag sciml-nexus:0.1.0 docker.io/scimlnexus/sciml-nexus:0.1.0
docker tag sciml-nexus:0.1.0 docker.io/scimlnexus/sciml-nexus:latest
docker push docker.io/scimlnexus/sciml-nexus:0.1.0
docker push docker.io/scimlnexus/sciml-nexus:latest
```

### C. Publish Python SDK (`sciml-nexus-client`) to PyPI
```bash
python -m pip wheel --no-deps ./sdk/sciml-nexus-client -w dist/
# Optional: also build core package wheel
python -m pip wheel --no-deps . -w dist/

pip install twine
twine upload dist/sciml_nexus_client-0.1.0-*.whl
```

### D. Package Weights & Offline Enterprise Release Kit
Bundle the verified frozen checkpoints + SHA-256 manifest separately for GitHub Releases / S3 / air-gapped customers:

```bash
# Weights bundle archive
tar -czf dist/sciml-nexus-weights-0.1.0.tar.gz weights/bundle.json weights/checkpoints validation modelcards

# Offline Docker image archive (for air-gapped VPCs)
docker save sciml-nexus:0.1.0 | gzip > dist/sciml-nexus-image-0.1.0.tar.gz

# Generate customer offline license file
python -c "import json; from sciml_nexus.product.license import sign_license_payload; print(json.dumps(sign_license_payload({'org':'AcmeCorp','expires_at':'2027-12-31T00:00:00Z','allowed_models':['*'],'seat_count':50}, '<CUSTOMER_SIGNING_SECRET>'), indent=2))" > acme.lic.json
```

---

## 4. Phased Commercial Rollout Plan

1. **Week 1 — Repository & Staging Live:** Push to GitHub, verify green CI (`Trivy`, `pip-audit`, `gitleaks`), push `ghcr.io` image, deploy staging via [deploy/terraform/main.tf](../deploy/terraform/main.tf) or single VM `compose.yaml` behind TLS, and run `python perf/load_test.py --soak-seconds 3600`.
2. **Weeks 2–4 — Design Partner Pilots (Self-Hosted & Cloud Sandbox):** Publish `sciml-nexus-client` to PyPI, onboard 3–5 design partners (`Free` sandbox for labs/startups; `Enterprise` offline Docker kit for IP-sensitive OEMs), and collect latency/accuracy feedback.
3. **Month 2+ — Self-Serve Paid SaaS Launch:** Enable live `STRIPE_API_KEY` + real OIDC IdP (`Okta` / `Google` / `Entra ID`) + shared Redis rate limiting (`REDIS_URL`), curate additional `preview` models into `production`, and open `Pro` self-serve subscriptions.
4. **ARR-Triggered Compliance:** Trigger third-party penetration test and automated **SOC 2 Type I** once Cloud SaaS pipeline covers compliance cost; keep ITAR/HIPAA workloads strictly on the air-gapped Self-Hosted kit.
