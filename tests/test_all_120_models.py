"""Gate 1: Parametrized smoke verification for all 120 SciML models (SPEC B10)."""

from __future__ import annotations

import statistics
from pathlib import Path

import pytest
import torch

from sciml_nexus import registry
from sciml_nexus.core.trainer import TrainConfig, Trainer

ALL_MODEL_IDS = [f"{i:03d}" for i in range(1, 121)]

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


def _interior_sample_f64(problem, n: int = 24) -> torch.Tensor:
    keys = problem.spec.coord_keys
    torch.manual_seed(123)
    u = 0.1 + 0.8 * torch.rand(n, len(keys), dtype=torch.float64)
    cols = []
    for i, k in enumerate(keys):
        lo, hi = problem.spec.bounds[k]
        cols.append(lo + (hi - lo) * u[:, i : i + 1])
    return torch.cat(cols, dim=-1).requires_grad_(True)


@pytest.mark.parametrize("model_id", ALL_MODEL_IDS)
def test_model_gate1_smoke(model_id: str, tmp_path: Path):
    torch.manual_seed(42)

    # 7. Registry roundtrip
    spec_from_manifest = registry.get_spec(model_id)
    problem, model = registry.get(model_id)
    assert problem.spec == spec_from_manifest

    # 1. Forward check
    inp = model.sample_export_input()
    out = model(*inp) if isinstance(inp, tuple) else model(inp)
    assert torch.isfinite(out).all(), f"{model_id} forward produced non-finite values"
    if spec_from_manifest.backbone in {"fno1d", "fno2d"}:
        assert out.shape[1] == spec_from_manifest.output_dim
    else:
        assert out.shape[-1] == spec_from_manifest.output_dim

    # 2. Residual check
    x_res = problem.sample(16, kind="collocation", seed=42, dtype=torch.float32).requires_grad_(True)
    res_dict = problem.residuals(model, x_res)
    assert isinstance(res_dict, dict) and len(res_dict) >= 1
    for r_name, r_val in res_dict.items():
        assert torch.isfinite(r_val).all(), f"{model_id} residual '{r_name}' non-finite"
        assert r_val.shape[0] == x_res.shape[0]

    # 3. Residual-sanity (float64 manufactured/analytic or datagen invariant)
    if spec_from_manifest.backbone in DATA_DRIVEN_BACKBONES:
        ok_val, bad_val = problem.verify_datagen_invariant()
        assert ok_val < 1e-4, f"{model_id} datagen invariant failed: {ok_val}"
        assert bad_val >= 100.0 * max(ok_val, 1e-8), (
            f"{model_id} perturbed datagen invariant too small: {bad_val} vs {ok_val}"
        )
    else:
        x64 = _interior_sample_f64(problem, n=20)
        u_exact, src = problem.manufactured(x64)
        assert torch.isfinite(u_exact).all(), f"{model_id} manufactured solution non-finite"

        def _pert_offset(pts: torch.Tensor) -> torch.Tensor:
            off = 0.25 * (1.0 + torch.sin(1.7 * pts[:, 0:1]) + 0.3 * (pts[:, 0:1] ** 2))
            if pts.shape[1] > 1:
                off = off + 0.2 * torch.cos(1.3 * pts[:, 1:2])
            return off

        if hasattr(problem, "manufactured_callable"):
            def exact_fn(pts: torch.Tensor) -> torch.Tensor:
                return problem.manufactured_callable(pts)

            def pert_fn(pts: torch.Tensor) -> torch.Tensor:
                base = problem.manufactured_callable(pts)
                return base + _pert_offset(pts).expand_as(base)
        else:
            def exact_fn(_pts: torch.Tensor) -> torch.Tensor:
                return u_exact

            u_pert = u_exact + _pert_offset(x64).expand_as(u_exact)

            def pert_fn(_pts: torch.Tensor) -> torch.Tensor:
                return u_pert

        res_ex = problem.residuals(exact_fn, x64)
        res_pt = problem.residuals(pert_fn, x64)
        ex_norm = 0.0
        pt_norm = 0.0
        for k in res_ex:
            s = src.get(k, 0.0)
            ex_norm += float(torch.mean((res_ex[k] - s).abs()).item())
            pt_norm += float(torch.mean((res_pt[k] - s).abs()).item())

        ex_rel = ex_norm / max(pt_norm, 1.0)
        assert ex_rel < 1e-4, f"{model_id} manufactured residual too large: ex={ex_norm}, pt={pt_norm}"
        assert pt_norm >= 100.0 * max(ex_norm, 1e-12), (
            f"{model_id} perturbed residual not >=100x exact: ex={ex_norm}, pt={pt_norm}"
        )

    # 5. Gradient finiteness & non-zero check
    batch = problem.make_batch(n_colloc=32, n_bc=12, n_ic=12, seed=42)
    model.zero_grad()
    loss, _ = model.compute_loss(problem, batch)
    assert torch.isfinite(loss), f"{model_id} initial loss non-finite"
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is None or torch.isfinite(g).all() for g in grads), f"{model_id} non-finite gradients"
    assert any(g is not None and g.abs().sum().item() > 0 for g in grads), f"{model_id} all-zero gradients"

    # 4. 50-step seeded loss decrease
    lr = 2e-3 if spec_from_manifest.backbone.startswith("pinn") or spec_from_manifest.backbone == "pikan" else 5e-3
    trainer = Trainer(model, problem, TrainConfig(steps=50, lr=lr, seed=42))
    hist = trainer.fit(batch=batch)
    assert len(hist.losses) == 50
    first_med = statistics.median(hist.losses[:10])
    last_med = statistics.median(hist.losses[-10:])
    assert last_med <= 0.9 * first_med, (
        f"{model_id} ({spec_from_manifest.backbone}) loss did not drop <=0.9x: {first_med:.4e} -> {last_med:.4e}"
    )

    # 6. Export parity check (TorchScript mandatory <= 1e-4; ONNX status recorded)
    report = model.export(tmp_path)
    assert report.torchscript_status == "supported", f"{model_id} export failed: {report.notes}"
    assert report.max_abs_diff <= 1e-4, f"{model_id} export diff {report.max_abs_diff}"
    assert report.onnx_status in {"supported", "unsupported", "n/a"}
