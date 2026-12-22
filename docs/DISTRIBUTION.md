# sciml-nexus Distribution & Release Guide

Clean, repeatable guide for building and publishing **sciml-nexus** artifacts across GitHub, container registries, PyPI, and self-hosted environments.

---

## 1. Release Artifacts

| Artifact | Location / Registry | Contents |
| --- | --- | --- |
| **Container Image** | `ghcr.io/scimlnexus/sciml-nexus` | Hardened non-root image (`uid=10001`) running `serve`, `worker`, or `migrate`, bundling the API, worker, and compiled Nexi web UI (`web/dist`). |
| **Python Client SDK** | `sdk/sciml-nexus-client/` (PyPI: `sciml-nexus-client`) | Lightweight typed client (`httpx` + `pydantic`) with retries, timeouts, and idempotency keys. |
| **Model Weights Bundle** | `weights/` (`bundle.json` + `checkpoints/*.pt`) | Versioned model weights verified by SHA-256 on load, mounted read-only (`/app/weights:ro`). |
| **SBOM & Notices** | `sbom.cdx.json`, `THIRD_PARTY_NOTICES` | CycloneDX 1.5 dependency inventory and open-source license notices. |

---

## 2. Publishing Steps

### A. Container Image (GHCR or Docker Hub)
```bash
docker build --target cpu -t sciml-nexus:0.1.0 .

# GitHub Container Registry
echo "$GITHUB_PAT" | docker login ghcr.io -u <github-username> --password-stdin
docker tag sciml-nexus:0.1.0 ghcr.io/scimlnexus/sciml-nexus:0.1.0
docker tag sciml-nexus:0.1.0 ghcr.io/scimlnexus/sciml-nexus:latest
docker push ghcr.io/scimlnexus/sciml-nexus:0.1.0
docker push ghcr.io/scimlnexus/sciml-nexus:latest
```

### B. Python SDK & Package Wheels (PyPI)
```bash
python -m pip wheel --no-deps ./sdk/sciml-nexus-client -w dist/
python -m pip wheel --no-deps . -w dist/
pip install twine
twine upload dist/sciml_nexus_client-0.1.0-*.whl
```

### C. Self-Hosted Offline / Air-Gapped Kit
Run `python scripts/package_release.py` (or `--skip-docker-export` if building only Python wheels, weights, and deployment kits) to generate all release bundles and `dist/SHA256SUMS.txt`, or build manually:
```bash
# Export container image & verified model bundle
docker save sciml-nexus:0.1.0 | gzip > sciml-nexus-image-0.1.0.tar.gz
tar -czf sciml-nexus-weights-0.1.0.tar.gz weights/bundle.json weights/checkpoints validation modelcards

# Sign an offline customer license (requires a private signing key)
python -c "import json; from sciml_nexus.product.license import sign_license_payload; print(json.dumps(sign_license_payload({'org':'CustomerOrg','expires_at':'2027-12-31T00:00:00Z','allowed_models':['*'],'seat_count':50}, '<SIGNING_SECRET>'), indent=2))" > customer.lic.json
```
