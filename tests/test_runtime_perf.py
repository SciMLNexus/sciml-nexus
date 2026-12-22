"""Tests for Phase 2 inference optimization: ModelCache LRU, SHA-256 verification, parity, micro-batching."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from sciml_nexus import api, registry
from sciml_nexus.core.runtime import DynamicMicroBatcher, ModelCache

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = ROOT / "golden"


def test_lru_cache_eviction_and_metrics(test_ckpts: tuple[Path, Path]) -> None:
    ckpt_dir, bundle_path = test_ckpts
    cache = ModelCache(ckpt_dir=ckpt_dir, bundle_path=bundle_path, max_models=2, enable_compiled=True)
    e1 = cache.get_or_load("001")
    assert e1.runtime_kind in {"eager", "torchscript", "onnxruntime"}
    _ = cache.get_or_load("001")  # hit
    _ = cache.get_or_load("002")  # miss
    _ = cache.get_or_load("005")  # triggers eviction of 001
    stats = cache.stats()
    assert stats["cached_models"] == 2
    assert stats["hits"] == 1
    assert stats["misses"] == 3
    assert stats["evictions"] == 1


def test_checkpoint_sha256_integrity_check(tmp_path: Path, test_ckpts: tuple[Path, Path]) -> None:
    ckpt_dir, bundle_path = test_ckpts
    tmp_ckpt_dir = tmp_path / "ckpts"
    tmp_ckpt_dir.mkdir()
    shutil.copy2(ckpt_dir / "001.pt", tmp_ckpt_dir / "001.pt")
    cache = ModelCache(ckpt_dir=tmp_ckpt_dir, bundle_path=bundle_path, max_models=4, strict_hash=True)
    with (tmp_ckpt_dir / "001.pt").open("ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ValueError, match="integrity mismatch"):
        cache.get_or_load("001")


def test_optimized_runtime_matches_golden_all_backbones(test_ckpts: tuple[Path, Path]) -> None:
    ckpt_dir, bundle_path = test_ckpts
    has_frozen = ckpt_dir == ROOT / "weights" / "checkpoints"
    cache = ModelCache(ckpt_dir=ckpt_dir, bundle_path=bundle_path, max_models=16, enable_compiled=True)
    reps = ["001", "002", "005", "008", "010", "011", "015", "021", "024", "026", "045", "060", "069"]
    for mid in reps:
        entry = cache.get_or_load(mid)
        g = np.load(GOLDEN_DIR / f"{mid}.npz")
        bb = entry.problem.spec.backbone
        if bb in {"deeponet", "pi_deeponet"}:
            args = (torch.from_numpy(g["branch"]), torch.from_numpy(g["trunk"]))
        elif bb in {"ude", "neural_ode"}:
            args = (torch.from_numpy(g["y0"]), torch.from_numpy(g["t_grid"]))
        elif bb == "mgn":
            args = (torch.from_numpy(g["node_feat"]), torch.from_numpy(g["edge_index"]), torch.from_numpy(g["edge_attr"]))
        else:
            args = (torch.from_numpy(g["x"]),)

        pred = entry.predict_raw(*args).numpy()
        if has_frozen:
            ref = g["expected"]
        else:
            with torch.inference_mode():
                ref = entry.model(*args).numpy()
        diff = float(np.max(np.abs(pred - ref)))
        assert diff <= 1e-5, f"Model {mid} runtime {entry.runtime_kind} parity diff {diff}"


def test_dynamic_micro_batcher() -> None:
    _, model = registry.get("001")
    model.eval()
    batcher = DynamicMicroBatcher(model, max_batch=4, window_ms=20.0)
    f1 = batcher.submit(torch.zeros(2, 2, dtype=torch.float32))
    f2 = batcher.submit(torch.ones(2, 2, dtype=torch.float32))
    assert f1.result(timeout=2.0).shape[0] == 2
    assert f2.result(timeout=2.0).shape[0] == 2


def test_api_max_points_cap_and_runtime_field(test_ckpts: tuple[Path, Path]) -> None:
    ckpt_dir, bundle_path = test_ckpts
    prev_dir = api.app.state.ckpt_dir
    prev_cache = api.app.state.model_cache
    api.app.state.ckpt_dir = ckpt_dir
    api.app.state.model_cache = ModelCache(ckpt_dir=ckpt_dir, bundle_path=bundle_path, max_models=4)
    try:
        client = TestClient(api.app)
        resp = client.post("/predict/001", json={"points": [[0.0, 0.0]] * (api.MAX_POINTS_PER_CALL + 1)})
        assert resp.status_code == 422
        ok = client.post("/predict/001", json={"points": [[0.0, 0.1]]})
        assert ok.status_code == 200
        assert ok.json()["runtime"] in {"eager", "torchscript", "onnxruntime"}
    finally:
        api.app.state.ckpt_dir = prev_dir
        api.app.state.model_cache = prev_cache
