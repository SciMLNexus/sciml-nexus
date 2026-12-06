"""Phase 1 golden-output regression, validation JSON, and model card checks for all 120 models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sciml_nexus import registry
from sciml_nexus.core.trainer import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
ALL_IDS = [f"{i:03d}" for i in range(1, 121)]


@pytest.mark.parametrize("model_id", ALL_IDS)
def test_golden_and_artifacts(model_id: str):
    spec = registry.get_spec(model_id)
    val_file = ROOT / "validation" / f"{model_id}.json"
    card_file = ROOT / "modelcards" / f"{model_id}.md"
    gold_file = ROOT / "golden" / f"{model_id}.npz"
    ckpt_file = ROOT / "weights" / "checkpoints" / f"{model_id}.pt"

    assert val_file.exists(), f"Missing validation JSON for {model_id}"
    assert card_file.exists(), f"Missing model card for {model_id}"
    assert gold_file.exists(), f"Missing golden npz for {model_id}"

    val = json.loads(val_file.read_text(encoding="utf-8"))
    assert val["model_id"] == model_id
    assert val["release_status"] == spec.release_status
    if spec.release_status == "production":
        assert spec.tier in {"A", "B"}
        assert spec.status != "reduced"
        assert val["met_target"] is True
        assert val["rel_l2"] <= spec.target_rel_l2

    card_text = card_file.read_text(encoding="utf-8")
    assert "Do Not Use For" in card_text

    gold = np.load(gold_file)
    expected = gold["expected"]
    assert np.isfinite(expected).all()

    if ckpt_file.exists():
        problem, model = registry.get(model_id)
        load_checkpoint(model, ckpt_file)
        model.eval()
        bb = spec.backbone
        with torch.no_grad():
            if bb in {"deeponet", "pi_deeponet"}:
                actual = model(torch.from_numpy(gold["branch"]), torch.from_numpy(gold["trunk"])).numpy()
            elif bb in {"ude", "neural_ode"}:
                actual = model(torch.from_numpy(gold["y0"]), torch.from_numpy(gold["t_grid"])).numpy()
            elif bb == "mgn":
                actual = model(
                    torch.from_numpy(gold["node_feat"]),
                    torch.from_numpy(gold["edge_index"]),
                    torch.from_numpy(gold["edge_attr"]),
                ).numpy()
            else:
                actual = model(torch.from_numpy(gold["x"])).numpy()
        max_diff = float(np.max(np.abs(actual - expected)))
        assert max_diff <= 1e-5, f"Golden regression failed for {model_id}: max_diff={max_diff}"
