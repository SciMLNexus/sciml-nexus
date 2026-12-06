"""CycloneDX 1.5 SBOM generator from active Python environment metadata."""

from __future__ import annotations

import importlib.metadata as meta
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_cyclonedx_sbom(out_path: str | Path = "sbom.cdx.json") -> dict[str, Any]:
    components = []
    for dist in sorted(meta.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        name = dist.metadata.get("Name")
        version = dist.version
        if not name:
            continue
        lic = dist.metadata.get("License-Expression") or dist.metadata.get("License") or "UNKNOWN"
        lic_clean = lic.splitlines()[0].strip()[:120]
        purl = f"pkg:pypi/{name.lower().replace('_', '-')}@{version}"
        components.append(
            {
                "type": "library",
                "name": name,
                "version": version,
                "purl": purl,
                "licenses": [{"license": {"name": lic_clean}}],
            }
        )

    bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "component": {"type": "application", "name": "sciml-nexus", "version": "0.1.0"},
        },
        "components": components,
    }
    Path(out_path).write_text(json.dumps(bom, indent=2), encoding="utf-8")
    return bom


if __name__ == "__main__":
    out = generate_cyclonedx_sbom()
    print(f"Wrote sbom.cdx.json with {len(out['components'])} components")
