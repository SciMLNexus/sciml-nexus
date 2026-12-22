# sciml-nexus Distribution & Release Guide

Every push to `main` and every version tag (`v*`) automatically runs tests, security scans, container builds, SBOM generation, and multi-channel publishing through [.github/workflows/ci.yml](../.github/workflows/ci.yml).

---

## 1. Automated GitHub CI/CD Distribution Channels

| Channel | Trigger | Auth Needed in GitHub Settings | Output |
| --- | --- | --- | --- |
| **GitHub Container Registry (GHCR)** | Every `main` push & `v*` tag | Built-in `GITHUB_TOKEN` *(enabled automatically)* | `ghcr.io/scimlnexus/sciml-nexus:edge` (`main`), `:<ver>` & `:latest` (`v*`), signed with **Cosign** |
| **Helm OCI Registry (GHCR)** | Every `main` push & `v*` tag | Built-in `GITHUB_TOKEN` *(enabled automatically)* | `oci://ghcr.io/scimlnexus/sciml-nexus/charts/sciml-nexus` |
| **GitHub Releases** | Every `v*` tag | Built-in `GITHUB_TOKEN` *(enabled automatically)* | Wheels, sdists, Helm `.tgz`, self-hosted zip, `SHA256SUMS.txt`, and `sbom.cdx.json` |
| **Docker Hub** *(optional)* | Every `main` push & `v*` tag | Add repo secret `DOCKERHUB_TOKEN` (+ optional var `DOCKERHUB_USERNAME`) | `docker.io/<user>/sciml-nexus:edge` / `:<ver>` / `:latest` |
| **PyPI** *(optional)* | Every `v*` tag | Add repo secret `PYPI_API_TOKEN` (`pypi-...`) | Publishes `sciml-nexus` and `sciml-nexus-client` |

### One-Time GitHub Setup for Docker Hub & PyPI (Optional)
In GitHub → **Settings → Secrets and variables → Actions**:
1. **Docker Hub:** Add Secret `DOCKERHUB_TOKEN` (Docker Hub Access Token) and Variable `DOCKERHUB_USERNAME` (e.g. `scimlnexus`).
2. **PyPI:** Add Secret `PYPI_API_TOKEN` (PyPI scoped API token).

Trigger a full multi-channel release anytime by pushing a version tag:
```bash
git tag -a v0.1.1 -m "Release v0.1.1"
git push origin v0.1.1
```

---

## 2. Manual / Offline Release Packaging

Run `python scripts/package_release.py` (or `--skip-docker-export` if exporting without local Docker daemon) to build every release bundle and `dist/SHA256SUMS.txt`:

- **Python packages (`dist/*.whl`, `dist/*.tar.gz`):** `sciml-nexus` and lightweight `sciml-nexus-client`
- **Model weights archive (`dist/sciml-nexus-weights-<ver>.tar.gz`):** 120 frozen checkpoints, `bundle.json`, `validation/`, and `modelcards/`
- **Self-hosted customer kit (`dist/sciml-nexus-selfhosted-<ver>.zip`):** `compose.yaml`, `.env.example`, `deploy/`, `docs/`, `sbom.cdx.json`, `THIRD_PARTY_NOTICES`
- **Offline OCI container tarball (`dist/sciml-nexus-image-<ver>.tar.gz`):** Loadable in air-gapped networks via `docker load`

### Generating an Offline Customer License (Enterprise)
```bash
python -c "import json; from sciml_nexus.product.license import sign_license_payload; print(json.dumps(sign_license_payload({'org':'CustomerOrg','expires_at':'2027-12-31T00:00:00Z','allowed_models':['*'],'seat_count':50}, '<SIGNING_SECRET>'), indent=2))" > customer.lic.json
```
