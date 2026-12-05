"""Phase 3 tests: manufactured-solution residual sanity checks for all 14 templates (T1-T14)."""

from __future__ import annotations

import torch

from sciml_nexus.core.base_problem import ExportSpec, ProblemSpec, ReferenceSpec
from sciml_nexus.templates import (
    BlackScholesTemplateProblem,
    CompressibleEuler1DProblem,
    ConservationADRProblem,
    ElasticityBeamProblem,
    FokkerPlanckProblem,
    HJBControlProblem,
    HeatDiffusionProblem,
    IncompressibleNS2DProblem,
    MechanisticODEProblem,
    MeshGraphProblem,
    OperatorDatasetProblem,
    PoissonHelmholtzProblem,
    SchrodingerProblem,
    WaveTelegraphProblem,
)


def _spec(pid: str, template: str, inputs: list[str], outputs: list[str], bounds: dict, backbone: str = "pinn") -> ProblemSpec:
    return ProblemSpec(
        id=pid,
        name=f"test_{template}",
        domain="test",
        backbone=backbone,
        template=template,
        tier="A",
        inputs=inputs,
        outputs=outputs,
        bounds=bounds,
        params={},
        hard_bc=False,
        reference=ReferenceSpec(kind="manufactured", method="exact"),
        datagen={"generator": "toy"} if backbone in {"mgn", "fno2d", "ude"} else None,
        export=ExportSpec(),
        status="done",
    )


def _assert_manufactured_sanity(problem, exact_fn, perturbed_fn, bounds_shape):
    torch.manual_seed(0)
    x = torch.rand(20, len(bounds_shape), dtype=torch.float64)
    for i, (lo, hi) in enumerate(bounds_shape):
        x[:, i] = lo + (hi - lo) * x[:, i]
    x = x.requires_grad_(True)

    res_exact = problem.residuals(exact_fn, x)
    res_pert = problem.residuals(perturbed_fn, x)

    norm_exact = sum(r.abs().mean().item() for r in res_exact.values())
    norm_pert = sum(r.abs().mean().item() for r in res_pert.values())
    assert norm_exact < 1e-8, f"Exact residual too large for {problem.spec.template}: {norm_exact}"
    assert norm_pert > 100.0 * max(norm_exact, 1e-12), f"Perturbed residual not >=100x: {norm_pert} vs {norm_exact}"


def test_t1_conservation_adr():
    # Heat/advection: u = sin(x) * exp(-nu*t) with flux=0, D=0.25 -> u_t - 0.25*u_xx = 0
    prob = ConservationADRProblem(
        _spec("t1", "T1", ["x", "t"], ["u"], {"x": (0.0, 3.14), "t": (0.0, 1.0)}),
        diffusivity=0.25,
    )
    _assert_manufactured_sanity(
        prob,
        lambda xt: torch.sin(xt[:, 0:1]) * torch.exp(-0.25 * xt[:, 1:2]),
        lambda xt: torch.sin(2.0 * xt[:, 0:1]) * torch.exp(0.3 * xt[:, 1:2]) + 1.0,
        [(0.1, 3.0), (0.0, 1.0)],
    )


def test_t2_navier_stokes_kovasznay():
    import math
    re = 20.0
    nu = 1.0 / re
    lam = re / 2.0 - math.sqrt((re ** 2) / 4.0 + 4.0 * (math.pi ** 2))
    prob = IncompressibleNS2DProblem(
        _spec("t2", "T2", ["x", "y"], ["u", "v", "p"], {"x": (-0.5, 1.0), "y": (-0.5, 1.5)}),
        nu=nu,
    )

    def exact(xy):
        x, y = xy[:, 0:1], xy[:, 1:2]
        u = 1.0 - torch.exp(lam * x) * torch.cos(2.0 * math.pi * y)
        v = (lam / (2.0 * math.pi)) * torch.exp(lam * x) * torch.sin(2.0 * math.pi * y)
        p = 0.5 * (1.0 - torch.exp(2.0 * lam * x))
        return torch.cat([u, v, p], dim=-1)

    def pert(xy):
        return exact(xy) + 0.5 * torch.sin(xy[:, 0:1] + xy[:, 1:2]).expand(-1, 3)

    _assert_manufactured_sanity(prob, exact, pert, [(-0.4, 0.9), (-0.4, 1.4)])


def test_t3_compressible_euler_uniform_and_isentropic():
    prob = CompressibleEuler1DProblem(
        _spec("t3", "T3", ["x", "t"], ["rho", "u", "p"], {"x": (0.0, 1.0), "t": (0.0, 0.2)}),
        gamma=1.4,
    )
    # Exact traveling wave at constant u=1, p=1, rho = 1 + 0.2*sin(x - t)
    def exact(xt):
        x, t = xt[:, 0:1], xt[:, 1:2]
        rho = 1.0 + 0.2 * torch.sin(x - t)
        u = torch.ones_like(rho)
        p = torch.ones_like(rho)
        return torch.cat([rho, u, p], dim=-1)

    def pert(xt):
        x, t = xt[:, 0:1], xt[:, 1:2]
        return torch.cat([1.0 + 0.2 * torch.sin(x + 2.0 * t), 1.0 + 0.3 * x, 1.0 + 0.2 * t], dim=-1)

    _assert_manufactured_sanity(prob, exact, pert, [(0.0, 1.0), (0.0, 0.2)])


def test_t4_heat_diffusion():
    prob = HeatDiffusionProblem(
        _spec("t4", "T4", ["x", "t"], ["T"], {"x": (0.0, 1.0), "t": (0.0, 1.0)}),
        alpha=0.1,
    )
    pi = torch.pi
    _assert_manufactured_sanity(
        prob,
        lambda xt: torch.sin(pi * xt[:, 0:1]) * torch.exp(-0.1 * (pi ** 2) * xt[:, 1:2]),
        lambda xt: torch.cos(pi * xt[:, 0:1]) * torch.exp(0.5 * xt[:, 1:2]) + 0.5,
        [(0.1, 0.9), (0.0, 1.0)],
    )


def test_t5_poisson_helmholtz():
    pi = torch.pi
    # -Lap(u) - 2*pi^2 * u = 0 for u = sin(pi*x)*sin(pi*y)
    prob = PoissonHelmholtzProblem(
        _spec("t5", "T5", ["x", "y"], ["u"], {"x": (0.0, 1.0), "y": (0.0, 1.0)}),
        coeff=1.0,
        k_squared=2.0 * (pi ** 2),
    )
    _assert_manufactured_sanity(
        prob,
        lambda xy: torch.sin(pi * xy[:, 0:1]) * torch.sin(pi * xy[:, 1:2]),
        lambda xy: (xy[:, 0:1] ** 2) + (xy[:, 1:2] ** 2) + 1.0,
        [(0.1, 0.9), (0.1, 0.9)],
    )


def test_t6_wave_telegraph():
    pi = torch.pi
    prob = WaveTelegraphProblem(
        _spec("t6", "T6", ["x", "t"], ["u"], {"x": (0.0, 1.0), "t": (0.0, 1.0)}),
        c_speed=2.0,
        tau=1.0,
    )
    _assert_manufactured_sanity(
        prob,
        lambda xt: torch.sin(pi * xt[:, 0:1]) * torch.cos(2.0 * pi * xt[:, 1:2]),
        lambda xt: torch.sin(pi * xt[:, 0:1]) * torch.cos(0.5 * pi * xt[:, 1:2]) + 0.4,
        [(0.1, 0.9), (0.0, 1.0)],
    )


def test_t7_elasticity_beam():
    # EI * w_xxxx = -1, cantilever w(x) = -1/24 * (x^4 - 4*x^3 + 6*x^2) -> w_xxxx = -1
    prob = ElasticityBeamProblem(
        _spec("t7", "T7", ["x"], ["w"], {"x": (0.0, 1.0)}),
        mode="euler_bernoulli",
        stiffness=1.0,
        load_fn=lambda x: -torch.ones_like(x[:, 0:1]),
    )
    _assert_manufactured_sanity(
        prob,
        lambda x: -(x[:, 0:1] ** 4 - 4.0 * x[:, 0:1] ** 3 + 6.0 * x[:, 0:1] ** 2) / 24.0,
        lambda x: (x[:, 0:1] ** 4) + 2.0 * x[:, 0:1] ** 2,
        [(0.1, 0.9)],
    )


def test_t8_schrodinger_harmonic_oscillator():
    # Ground state psi = exp(-0.5*x^2) with V = 0.5*x^2, E = 0.5
    prob = SchrodingerProblem(
        _spec("t8", "T8", ["x"], ["psi"], {"x": (-2.0, 2.0)}),
        potential_fn=lambda x: 0.5 * (x[:, 0:1] ** 2),
        energy=0.5,
        steady=True,
    )
    _assert_manufactured_sanity(
        prob,
        lambda x: torch.exp(-0.5 * (x[:, 0:1] ** 2)),
        lambda x: torch.exp(-0.2 * (x[:, 0:1] ** 2)) + 0.3 * x[:, 0:1],
        [(-2.0, 2.0)],
    )


def test_t9_black_scholes_discounted_asset():
    # V(S, t) = S satisfies V_t + 0.5*sigma^2*S^2*V_SS + r*S*V_S - r*V = 0 + r*S - r*S = 0!
    prob = BlackScholesTemplateProblem(
        _spec("t9", "T9", ["S", "t"], ["V"], {"S": (10.0, 100.0), "t": (0.0, 1.0)}),
        r=0.05,
        sigma=0.2,
    )
    _assert_manufactured_sanity(
        prob,
        lambda st: st[:, 0:1],
        lambda st: (st[:, 0:1] ** 2) * 0.01 + 5.0 * st[:, 1:2] + 10.0,
        [(20.0, 90.0), (0.0, 1.0)],
    )


def test_t10_hjb_control():
    # V_t - 0.5*V_x^2 + 0.5*V_xx = 0 -> Cole-Hopf / quadratic V = 0.5 * x^2 / (t + 1)
    # V_t = -0.5*x^2/(t+1)^2, V_x = x/(t+1), V_xx = 1/(t+1) -> need source or simpler V = x + 0.5*t -> V_t=0.5, V_x=1, V_xx=0 -> 0.5 - 0.5 = 0!
    prob = HJBControlProblem(
        _spec("t10", "T10", ["x", "t"], ["V"], {"x": (0.0, 1.0), "t": (0.0, 1.0)})
    )
    _assert_manufactured_sanity(
        prob,
        lambda xt: xt[:, 0:1] + 0.5 * xt[:, 1:2],
        lambda xt: (xt[:, 0:1] ** 2) + 2.0 * xt[:, 1:2],
        [(0.0, 1.0), (0.0, 1.0)],
    )


def test_t11_fokker_planck_stationary():
    # Stationary OU density: p = exp(-x^2) satisfies p_t + (-2*x*p)_x - p_xx = 0 with diff=sqrt(2), drift=-2*x
    prob = FokkerPlanckProblem(
        _spec("t11", "T11", ["x", "t"], ["p"], {"x": (-2.0, 2.0), "t": (0.0, 1.0)}),
        drift_fn=lambda xt: -2.0 * xt[:, 0:1],
        diffusion=2.0 ** 0.5,
    )
    _assert_manufactured_sanity(
        prob,
        lambda xt: torch.exp(-(xt[:, 0:1] ** 2)),
        lambda xt: torch.exp(-0.3 * (xt[:, 0:1] ** 2)) * (1.0 + xt[:, 1:2]),
        [(-1.5, 1.5), (0.0, 1.0)],
    )


def test_t12_ode_ude_and_invariant():
    prob = MechanisticODEProblem(
        _spec("t12", "T12", ["t"], ["y"], {"t": (0.0, 2.0)}, backbone="ude"),
        rhs_torch_fn=lambda t, y: -0.5 * y,
        y0_default=[2.0],
    )
    _assert_manufactured_sanity(
        prob,
        lambda t: 2.0 * torch.exp(-0.5 * t[:, 0:1]),
        lambda t: 2.0 * torch.exp(0.4 * t[:, 0:1]) + 0.5,
        [(0.0, 2.0)],
    )
    ok, bad = prob.verify_datagen_invariant()
    assert ok < 1e-4 and bad > 100.0 * ok


def test_t13_meshgraph_invariant():
    prob = MeshGraphProblem(
        _spec("t13", "T13", ["x", "y"], ["u"], {"x": (0.0, 1.0), "y": (0.0, 1.0)}, backbone="mgn")
    )
    ok, bad = prob.verify_datagen_invariant()
    assert ok < 1e-6 and bad > 1.0


def test_t14_operator_invariant():
    def ds(seed):
        torch.manual_seed(seed)
        x = torch.randn(4, 2, 16, 16)
        y = 2.0 * x[:, :1]
        return {"x": x, "y": y}

    prob = OperatorDatasetProblem(
        _spec("t14", "T14", ["a", "x"], ["u"], {"x": (0.0, 1.0)}, backbone="fno2d"),
        dataset_fn=ds,
        invariant_fn=lambda b: (
            float(torch.mean((b["y"] - 2.0 * b["x"][:, :1]) ** 2).item()),
            float(torch.mean((b["y"] * 3.0 - 2.0 * b["x"][:, :1]) ** 2).item()),
        ),
    )
    ok, bad = prob.verify_datagen_invariant()
    assert ok < 1e-10 and bad > 1.0
