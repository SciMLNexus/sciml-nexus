"""Gate 3 tests: Typer CLI and FastAPI TestClient end-to-end checks."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from sciml_nexus import api
from sciml_nexus.cli import app as cli_app


def test_cli_end_to_end(tmp_path: Path):
    runner = CliRunner()

    res_list = runner.invoke(cli_app, ["list", "--domain", "fluid_dynamics"])
    assert res_list.exit_code == 0
    assert "burgers_1d_viscous" in res_list.stdout
    assert "Total: 15" in res_list.stdout

    res_info = runner.invoke(cli_app, ["info", "001"])
    assert res_info.exit_code == 0
    info_data = json.loads(res_info.stdout)
    assert info_data["id"] == "001"
    assert info_data["tier"] == "A"

    ckpt_dir = tmp_path / "ckpts"
    res_train = runner.invoke(cli_app, ["train", "001", "--steps", "20", "--out", str(ckpt_dir)])
    assert res_train.exit_code == 0
    train_data = json.loads(res_train.stdout)
    assert train_data["tier"] == "A"
    ckpt_file = Path(train_data["checkpoint"])
    assert ckpt_file.exists()

    res_eval = runner.invoke(cli_app, ["eval", "001", "--ckpt", str(ckpt_file)])
    assert res_eval.exit_code == 0
    eval_data = json.loads(res_eval.stdout)
    assert eval_data["rel_l2"] is not None

    exp_dir = tmp_path / "exports"
    res_exp = runner.invoke(cli_app, ["export", "001", "--ckpt", str(ckpt_file), "--out", str(exp_dir)])
    assert res_exp.exit_code == 0
    exp_data = json.loads(res_exp.stdout)
    assert exp_data["torchscript_status"] == "supported"


def test_api_endpoints_and_untrained_409(tmp_path: Path):
    api.app.state.ckpt_dir = tmp_path / "api_ckpts"
    api._MODEL_CACHE.clear()
    client = TestClient(api.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/models")
    assert r_models.status_code == 200
    models = r_models.json()
    assert len(models) == 120
    assert all("tier" in m and "status" in m for m in models)

    r_detail = client.get("/models/004")
    assert r_detail.status_code == 200
    assert r_detail.json()["tier"] == "C"
    assert r_detail.json()["status"] == "reduced"

    # Untrained model must return 409 not_trained
    r_409 = client.post("/predict/001", json={"points": [[0.0, 0.5]]})
    assert r_409.status_code == 409
    assert r_409.json()["detail"]["error"] == "not_trained"

    # Train 001 into api_ckpts
    runner = CliRunner()
    res_train = runner.invoke(cli_app, ["train", "001", "--steps", "20", "--out", str(api.app.state.ckpt_dir)])
    assert res_train.exit_code == 0

    # Out-of-bounds check -> 422
    r_422 = client.post("/predict/001", json={"points": [[5.0, 0.5]]})
    assert r_422.status_code == 422

    # Valid predict -> 200
    r_pred = client.post("/predict/001", json={"points": [[0.0, 0.5], [0.2, 0.3]]})
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["tier"] == "A"
    assert len(body["predictions"]) == 2

    # Valid residual -> 200
    r_res = client.post("/residual/001", json={"points": [[0.0, 0.5], [0.2, 0.3]]})
    assert r_res.status_code == 200
    assert "pde" in r_res.json()["residuals"]
