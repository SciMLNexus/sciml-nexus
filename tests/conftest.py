"""Pytest configuration and shared CI-safe checkpoint fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from sciml_nexus import registry
from sciml_nexus.core.runtime import sha256_file
from sciml_nexus.core.trainer import save_checkpoint
from sciml_nexus.product.db import TenantDAL

ROOT = Path(__file__).resolve().parent.parent
REP_IDS = ["001", "002", "005", "008", "010", "011", "015", "021", "024", "026", "045", "060", "069"]


def pytest_configure(config):
    torch.set_num_threads(1)


@pytest.fixture(scope="session")
def test_ckpts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Return (ckpt_dir, bundle_path) using frozen weights if present, or fast synthesized checkpoints in CI."""
    real_dir = ROOT / "weights" / "checkpoints"
    real_bundle = ROOT / "weights" / "bundle.json"
    if real_bundle.exists() and all((real_dir / f"{mid}.pt").exists() for mid in REP_IDS):
        return real_dir, real_bundle

    ckpt_dir = tmp_path_factory.mktemp("ci_ckpts")
    entries = []
    for mid in REP_IDS:
        _, model = registry.get(mid)
        p = save_checkpoint(model, ckpt_dir / f"{mid}.pt", metadata={"id": mid, "ci": True})
        entries.append(
            {
                "id": mid,
                "name": model.spec.name,
                "version": "0.1.0",
                "file": f"{mid}.pt",
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
                "release_status": model.spec.release_status,
            }
        )
    bundle_path = ckpt_dir / "bundle.json"
    bundle_path.write_text(json.dumps({"version": "0.1.0", "models": entries}, indent=2), encoding="utf-8")
    return ckpt_dir, bundle_path


def make_demo_key(app) -> str:
    """Mint an ephemeral owner API key for org_demo inside a test app instance."""
    with app.state.session_factory() as db:
        _, raw = TenantDAL(db, "org_demo").create_api_key(
            user_id="usr_demo_owner",
            name="TestKey",
            scopes=["predict", "jobs", "usage", "admin"],
            pepper=app.state.settings.api_key_pepper,
        )
        db.commit()
    return raw
