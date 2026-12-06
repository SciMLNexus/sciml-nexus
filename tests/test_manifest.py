"""Manifest integrity and SPEC.md B8 backbone-count enforcement tests."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "sciml_nexus" / "manifest" / "MANIFEST.yaml"

REQUIRED_FIELDS = {
    "id",
    "name",
    "domain",
    "backbone",
    "template",
    "tier",
    "inputs",
    "outputs",
    "bounds",
    "params",
    "hard_bc",
    "reference",
    "datagen",
    "export",
    "status",
}

ALLOWED_BACKBONES = {
    "pinn",
    "pinn_hard",
    "pinn_causal",
    "pinn_inverse",
    "fno1d",
    "fno2d",
    "deeponet",
    "pi_deeponet",
    "ude",
    "neural_ode",
    "mgn",
    "pikan",
    "transolver",
}

DATA_DRIVEN_BACKBONES = {
    "fno1d",
    "fno2d",
    "deeponet",
    "pi_deeponet",
    "ude",
    "neural_ode",
    "mgn",
    "transolver",
}

EXPECTED_FNO_IDS = {"008", "009", "018", "038", "049", "060", "061", "062", "082", "086", "098", "101", "102"}
EXPECTED_DEEPONET_IDS = {"010", "024", "039", "053", "074", "077", "090", "111", "119"}
EXPECTED_UDE_IDS = {"026", "066", "067", "070", "071", "072", "078", "080", "087", "089", "092", "094", "100", "120"}
EXPECTED_NODE_IDS = {"069", "073", "079", "095"}
EXPECTED_MGN_IDS = {"011", "022", "040", "081", "085"}
EXPECTED_PIKAN_IDS = {"045", "050", "105", "114"}
EXPECTED_TRANSOLVER_IDS = {"015", "023", "054"}
EXPECTED_TIER_C_IDS = {"004", "014", "015", "035", "043", "054", "059", "075", "108", "112", "117", "119"}


def load_manifest() -> list[dict]:
    data = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and "models" in data
    return data["models"]


def test_manifest_has_120_unique_models():
    models = load_manifest()
    assert len(models) == 120
    ids = [m["id"] for m in models]
    assert len(set(ids)) == 120
    expected_ids = [f"{i:03d}" for i in range(1, 121)]
    assert ids == expected_ids


def test_manifest_schema_completeness():
    models = load_manifest()
    for row in models:
        missing = REQUIRED_FIELDS - set(row.keys())
        assert not missing, f"Model {row.get('id')} missing fields: {missing}"
        assert row["backbone"] in ALLOWED_BACKBONES, f"Invalid backbone on {row['id']}: {row['backbone']}"
        assert row["tier"] in {"A", "B", "C"}, f"Invalid tier on {row['id']}"
        assert row["template"].startswith("T") and 1 <= int(row["template"][1:]) <= 14
        assert row["status"] in {"planned", "done", "reduced"}
        if "release_status" in row:
            assert row["release_status"] in {"production", "preview", "hidden"}
        assert isinstance(row["inputs"], list) and len(row["inputs"]) >= 1
        assert isinstance(row["outputs"], list) and len(row["outputs"]) >= 1
        assert isinstance(row["bounds"], dict) and len(row["bounds"]) >= 1
        assert isinstance(row["params"], dict)
        assert isinstance(row["reference"], dict) and row["reference"]["kind"] in {
            "analytic",
            "manufactured",
            "numeric",
            "invariant",
        }
        if row["backbone"] in DATA_DRIVEN_BACKBONES:
            assert row["datagen"] is not None, f"Model {row['id']} ({row['backbone']}) requires datagen"
        if row["backbone"] == "pinn_hard":
            assert row["hard_bc"] is True, f"Model {row['id']} is pinn_hard so hard_bc must be true"


def test_manifest_backbone_counts_match_b8():
    models = load_manifest()
    by_id = {m["id"]: m for m in models}
    counts = Counter(m["backbone"] for m in models)

    pinn_count = counts["pinn"] + counts["pinn_hard"] + counts["pinn_causal"] + counts["pinn_inverse"]
    assert pinn_count == 68
    assert counts["fno1d"] == 3
    assert counts["fno2d"] == 10
    assert counts["deeponet"] + counts["pi_deeponet"] == 9
    assert counts["ude"] == 14
    assert counts["neural_ode"] == 4
    assert counts["mgn"] == 5
    assert counts["pikan"] == 4
    assert counts["transolver"] == 3

    assert {m["id"] for m in models if m["backbone"] in {"fno1d", "fno2d"}} == EXPECTED_FNO_IDS
    assert {m["id"] for m in models if m["backbone"] in {"deeponet", "pi_deeponet"}} == EXPECTED_DEEPONET_IDS
    assert {m["id"] for m in models if m["backbone"] == "ude"} == EXPECTED_UDE_IDS
    assert {m["id"] for m in models if m["backbone"] == "neural_ode"} == EXPECTED_NODE_IDS
    assert {m["id"] for m in models if m["backbone"] == "mgn"} == EXPECTED_MGN_IDS
    assert {m["id"] for m in models if m["backbone"] == "pikan"} == EXPECTED_PIKAN_IDS
    assert {m["id"] for m in models if m["backbone"] == "transolver"} == EXPECTED_TRANSOLVER_IDS
    assert {m["id"] for m in models if m["tier"] == "C"} == EXPECTED_TIER_C_IDS

    # Check domain distribution: 8 domains x 15 models each
    domain_counts = Counter(m["domain"] for m in models)
    assert len(domain_counts) == 8
    assert all(v == 15 for v in domain_counts.values()), f"Unexpected domain counts: {domain_counts}"
    assert by_id["001"]["name"] == "burgers_1d_viscous"
