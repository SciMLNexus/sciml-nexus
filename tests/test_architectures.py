"""Phase 2 tests for all 7 architecture backbones (shape, grad flow, 50-step loss drop, export)."""

from __future__ import annotations

import statistics
from pathlib import Path

import pytest
import torch

from sciml_nexus.architectures import build_architecture
from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import (
    ExportSpec,
    PhysicsProblem,
    ProblemSpec,
    ReferenceSpec,
)
from sciml_nexus.core.trainer import TrainConfig, Trainer


def _make_spec(
    pid: str,
    backbone: str,
    inputs: list[str],
    outputs: list[str],
    bounds: dict[str, tuple[float, float]],
    hard_bc: bool = False,
    datagen: dict | None = None,
) -> ProblemSpec:
    return ProblemSpec(
        id=pid,
        name=f"toy_{backbone}",
        domain="test",
        backbone=backbone,
        template="T1",
        tier="A",
        inputs=inputs,
        outputs=outputs,
        bounds=bounds,
        params={},
        hard_bc=hard_bc,
        fourier_features=False,
        reference=ReferenceSpec(kind="analytic", method="toy"),
        datagen=datagen,
        export=ExportSpec(torchscript=True, onnx="expected"),
        status="done",
    )


class _ToyPDEProblem(PhysicsProblem):
    """Toy Poisson/ODE residual u_x - 1 = 0, u(0) = 0 -> u = x."""

    def residuals(self, model_fn, x):
        u = model_fn(x)
        du_dx = ad.partial(u, x, dim=0)
        return {"ode": du_dx - 1.0}

    def bc_loss(self, model_fn, x_bc):
        x0 = torch.zeros_like(x_bc[:4])
        return torch.mean(model_fn(x0) ** 2)

    def hard_bc(self, model_out, x):
        return x[:, 0:1] * model_out


class _ToyFNOProblem(PhysicsProblem):
    def residuals(self, model_fn, x):
        return {"data": torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)}

    def make_batch(self, **kwargs):
        torch.manual_seed(42)
        if self.spec.backbone == "fno1d":
            x = torch.randn(8, self.spec.input_dim, 32)
            y = 0.5 * x[:, :1, :] + 0.1 * torch.sin(x[:, :1, :])
        else:
            x = torch.randn(6, self.spec.input_dim, 16, 16)
            y = 0.5 * x[:, :1, :, :] + 0.1 * torch.cos(x[:, :1, :, :])
        return {"x": x, "y": y}


class _ToyDeepONetProblem(PhysicsProblem):
    def residuals(self, model_fn, x):
        return {"ode": ad.partial(model_fn(x), x, dim=0)}

    def make_batch(self, **kwargs):
        torch.manual_seed(42)
        branch = torch.randn(8, 16)
        trunk = torch.linspace(0.0, 1.0, 10).unsqueeze(-1).unsqueeze(0).expand(8, 10, 1)
        y = (branch.mean(dim=-1, keepdim=True).unsqueeze(-1)) * trunk
        return {"branch": branch, "trunk": trunk, "y": y}


class _ToyUDEProblem(PhysicsProblem):
    def residuals(self, model_fn, x):
        return {"ode": torch.zeros_like(x)}

    def known_rhs(self, t, y):
        return -0.2 * y

    def make_batch(self, **kwargs):
        torch.manual_seed(42)
        t_grid = torch.linspace(0.0, 1.0, 11)
        y0 = torch.ones(4, 2)
        # Target decays faster than -0.2*y -> NN learns -0.3*y
        y_true = y0.unsqueeze(0) * torch.exp(-0.5 * t_grid).view(-1, 1, 1)
        return {"y0": y0, "t_grid": t_grid, "y_true": y_true}


class _ToyMGNProblem(PhysicsProblem):
    def residuals(self, model_fn, x):
        return {"node": torch.zeros_like(x)}

    def make_batch(self, **kwargs):
        torch.manual_seed(42)
        n = 10
        src = torch.arange(0, n - 1, dtype=torch.long)
        dst = torch.arange(1, n, dtype=torch.long)
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        node_feat = torch.randn(n, 2)
        edge_attr = torch.randn(edge_index.shape[1], 3)
        y = 2.0 * node_feat[:, :1] - 0.5 * node_feat[:, 1:2]
        return {"node_feat": node_feat, "edge_index": edge_index, "edge_attr": edge_attr, "y": y}


class _ToyTransolverProblem(PhysicsProblem):
    def residuals(self, model_fn, x):
        return {"pc": torch.zeros_like(x)}

    def make_batch(self, **kwargs):
        torch.manual_seed(42)
        x = torch.randn(4, 24, 3)
        y = (x[:, :, :1] ** 2) + 0.5 * x[:, :, 1:2]
        return {"x": x, "y": y}


def _assert_50_step_decrease(model, problem):
    trainer = Trainer(model, problem, TrainConfig(steps=50, lr=5e-3, seed=42))
    hist = trainer.fit()
    assert len(hist.losses) == 50
    first_med = statistics.median(hist.losses[:10])
    last_med = statistics.median(hist.losses[-10:])
    assert last_med <= 0.9 * first_med, f"Loss did not drop enough: {first_med:.4e} -> {last_med:.4e}"


@pytest.mark.parametrize(
    "backbone_name",
    ["pinn", "pinn_hard", "pikan", "fno1d", "fno2d", "deeponet", "ude", "neural_ode", "mgn", "transolver"],
)
def test_backbone_forward_grad_loss_and_export(backbone_name: str, tmp_path: Path):
    torch.manual_seed(42)
    if backbone_name in {"pinn", "pinn_hard", "pikan"}:
        spec = _make_spec(
            f"t_{backbone_name}",
            backbone_name,
            ["x"],
            ["u"],
            {"x": (0.0, 1.0)},
            hard_bc=(backbone_name == "pinn_hard"),
        )
        problem = _ToyPDEProblem(spec)
    elif backbone_name in {"fno1d", "fno2d"}:
        spec = _make_spec(
            f"t_{backbone_name}",
            backbone_name,
            ["a", "x"],
            ["u"],
            {"x": (0.0, 1.0)},
            datagen={"generator": "toy"},
        )
        problem = _ToyFNOProblem(spec)
    elif backbone_name == "deeponet":
        spec = _make_spec(
            "t_don",
            "deeponet",
            ["x"],
            ["u"],
            {"x": (0.0, 1.0)},
            datagen={"generator": "toy", "sensors": 16},
        )
        problem = _ToyDeepONetProblem(spec)
    elif backbone_name in {"ude", "neural_ode"}:
        spec = _make_spec(
            f"t_{backbone_name}",
            backbone_name,
            ["t"],
            ["y1", "y2"],
            {"t": (0.0, 1.0)},
            datagen={"generator": "toy"},
        )
        problem = _ToyUDEProblem(spec)
    elif backbone_name == "mgn":
        spec = _make_spec(
            "t_mgn",
            "mgn",
            ["x", "y"],
            ["u"],
            {"x": (0.0, 1.0), "y": (0.0, 1.0)},
            datagen={"generator": "toy"},
        )
        problem = _ToyMGNProblem(spec)
    else:
        spec = _make_spec(
            "t_trans",
            "transolver",
            ["x", "y", "z"],
            ["cp"],
            {"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)},
            datagen={"generator": "toy", "points": 24},
        )
        problem = _ToyTransolverProblem(spec)

    model = build_architecture(spec, problem=problem)

    # 1. Forward check
    inp = model.sample_export_input()
    out = model(*inp) if isinstance(inp, tuple) else model(inp)
    assert torch.isfinite(out).all()

    # 2. Gradient flow check
    batch = problem.make_batch()
    model.zero_grad()
    loss, _ = model.compute_loss(problem, batch)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is None or torch.isfinite(g).all() for g in grads)
    assert any(g is not None and g.abs().sum().item() > 0 for g in grads)

    # 3. 50-step loss decrease
    _assert_50_step_decrease(model, problem)

    # 4. Export check (TorchScript mandatory within 1e-4; ONNX status recorded)
    report = model.export(tmp_path)
    assert report.torchscript_status == "supported", report.notes
    assert report.max_abs_diff <= 1e-4
    assert report.onnx_status in {"supported", "unsupported", "n/a"}
