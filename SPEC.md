# sciml-nexus Specification

## B1. Role and objective

You are a principal SciML architect and staff Python engineer. Build `sciml-nexus`: a PyTorch framework that separates **7 architecture backbones** from **120 declarative physics problems**, exposed through a Python SDK, a Typer CLI and a FastAPI server. Correctness, honesty about limitations, and verifiability outrank speed.

## B2. Non-negotiable rules

1. Never write 120 standalone scripts. Use the manifest-plus-templates design in B4.
2. Every model must have a **real governing equation**, real domain bounds, real parameters with units, and a reference check (analytic, manufactured, or numerical).
3. Never fake a pass. Forbidden: stub residuals, constant losses, shape-only tests, `skip`, `xfail`, or loosening tolerances to pass. If a model cannot meet its gate, mark it per the Reduced-Fidelity Policy (B9) and say so in `PROGRESS.md`.
4. Stack: Python 3.11+, PyTorch 2.4+, pydantic v2, typer, fastapi, uvicorn, pytest, numpy, scipy, pyyaml. Optional extras: `torchdiffeq`, `onnx`, `onnxruntime`. **No torch-geometric.**
5. Fixed seeds everywhere. CPU-only must work. Whole smoke suite must finish in under 15 minutes on a laptop CPU.
6. After each phase: run tests, commit, update `PROGRESS.md`. Do not start a phase until the previous gate is green.

## B3. Directory layout

```text
sciml-nexus/
  pyproject.toml  README.md  SPEC.md  PROGRESS.md
  sciml_nexus/
    registry.py            # loads MANIFEST.yaml, builds problems + models by id
    manifest/MANIFEST.yaml # 120 rows: single source of truth (see B6)
    core/
      base_problem.py      # PhysicsProblem ABC + ProblemSpec (pydantic)
      autodiff.py          # grad, jacobian, hessian, laplacian, div, curl (vectorized, create_graph)
      scalers.py           # affine scalers with chain-rule derivative rescaling
      features.py          # RandomFourierFeatures, periodic embeddings
      losses.py            # residual/BC/IC/data terms, causal weights, GradNorm, SA-weights
      trainer.py           # AdamW+cosine -> L-BFGS, checkpoints, early stop, NaN guard
      datagen.py           # spectral / FD / RK4 / mesh generators
      export.py            # torch.export, TorchScript, ONNX with status report
    architectures/         # pinn_mlp, fno, deeponet, ude_node, meshgraphnet, pikan, transolver
    templates/             # 14 equation templates (B5)
    catalog/               # 8 domain packages: only model-specific residuals/RHS/refs
    cli.py  api.py
  tests/
    test_autodiff.py  test_scalers.py  test_architectures.py
    test_templates.py  test_manifest.py  test_all_120_models.py
```

## B4. Core design contracts

**PhysicsProblem** (abstract) must provide:

- `spec: ProblemSpec` (id, name, family, tier, input_vars, output_vars, domain bounds, params with units, scaling).
- `residuals(model_fn, x) -> dict[str, Tensor]`: named PDE/ODE residuals. Never a single summed scalar.
- `bc_loss`, `ic_loss`: soft by default; hard-constraint ansatz via `hard_bc(model_out, x)` when the manifest says `hard_bc: true`.
- `sample(n, kind)`: collocation, boundary, initial, data points (Sobol or LHS; adaptive resampling hook for PINNs).
- `reference(x) -> Tensor | None`: analytic solution, manufactured solution, or cached numerical solution.
- `manufactured(x)`: returns a solution plus the source term that makes it exact (used by the residual-sanity test).

**Autodiff:** all derivatives through `torch.autograd.grad` with `create_graph=True`, batched, no Python loops over points. Higher-order helpers must be tested against closed-form derivatives (sin, polynomials, exp) to 1e-5 in float64.

**Scaling:** inputs and outputs are non-dimensionalized. When coordinates are scaled `x' = (x - a)/s`, derivatives are rescaled by the chain rule inside the residual, not approximately. The scaler test must show identical residuals before and after scaling on a known function.

**Trainer:** AdamW with cosine annealing, optional L-BFGS polish (PINN and PI-KAN only), gradient clipping, NaN/Inf guard that rolls back to the last good checkpoint, adaptive loss weights (GradNorm or self-adaptive), optional causal temporal weighting for time-dependent PDEs.

**Uniform backbone interface:** `forward`, `compute_loss(problem, batch)`, `export(path) -> ExportReport`. Backbones know nothing about specific equations.

## B5. The 14 equation templates (write once, reuse)

Each template implements the residual or RHS from coefficients in the manifest, so most catalog files are just parameters plus a custom term.

| # | Template | Used by (examples) |
| --- | --- | --- |
| T1 | Scalar conservation / advection-diffusion-reaction `u_t + f(u)_x = D u_xx + R(u)` | Burgers, Fisher-KPP, Allen-Cahn, Gray-Scott, Brusselator, KdV, Buckley-Leverett |
| T2 | Incompressible Navier-Stokes 2D (primitive or stream function) | cavity, cylinder, Kovasznay, Beltrami, T-junction, Rayleigh-Benard |
| T3 | Compressible Euler 1D/quasi-1D | Sod tube, rocket nozzle |
| T4 | Heat / diffusion (1D, 2D, nonlinear, with source or Stefan condition) | rod, plate, fin, laser, Frank-Kamenetskii, Stefan |
| T5 | Poisson / Helmholtz / eigenproblem | electrostatics, acoustics, drumhead, Darcy |
| T6 | Wave / telegraph / Maxwell 1D-2D | string, Maxwell, transmission line, Sine-Gordon |
| T7 | Elasticity and beams (Euler-Bernoulli, Timoshenko, Kirchhoff, plane stress) | beams, plate with hole, elastography |
| T8 | Schrodinger (linear, nonlinear) | oscillator, NLS soliton, fiber NLSE |
| T9 | Black-Scholes family and generic parabolic financial PDE | BS, basket, Heston, Dupire, bonds |
| T10 | HJB / optimal control value PDE | Merton portfolio, Almgren-Chriss |
| T11 | Fokker-Planck / density evolution | FP, OU density |
| T12 | Mechanistic ODE system with optional learned closure `dy/dt = f_known(y,p) + NN(y,t)` | all UDE and Neural-ODE models |
| T13 | Mesh-graph regression with physics-aware edge features and conservation penalty | MeshGraphNet models |
| T14 | Operator-learning dataset wrapper (function-in, function-out pairs from a generator) | FNO, DeepONet, Transolver models |

## B6. MANIFEST.yaml row schema

```yaml
- id: "001"
  name: burgers_1d_viscous
  domain: fluid_dynamics
  backbone: pinn            # pinn|pinn_hard|pinn_causal|pinn_inverse|fno1d|fno2d|deeponet|pi_deeponet|ude|neural_ode|mgn|pikan|transolver
  template: T1
  tier: A                   # A|B|C (see B9)
  inputs: [x, t]
  outputs: [u]
  bounds: {x: [-1, 1], t: [0, 1]}
  params: {nu: {value: 0.0031831, unit: "-"}}
  hard_bc: false
  reference: {kind: analytic, method: cole_hopf}   # analytic|manufactured|numeric|invariant
  datagen: null             # required for fno/deeponet/mgn/transolver/ude
  export: {torchscript: true, onnx: expected}
  status: planned           # planned|done|reduced
```

A test (`test_manifest.py`) must fail if there are not exactly 120 unique ids, if any field is missing, if a data-driven backbone lacks `datagen`, or if the backbone counts differ from the table in B8.

## B7. The 120-model catalog

Backbone codes: **P** PINN, **PH** hard-BC PINN, **PC** causal PINN, **PI** inverse PINN, **F1/F2** FNO 1D/2D, **D** DeepONet, **PD** physics-informed DeepONet, **U** UDE, **N** Neural ODE, **G** MeshGraphNet, **K** PI-KAN, **T** Transolver. Tier C models are marked **(C)**. Every model also needs the generic residual-sanity test.

### Fluid dynamics (001-015)

- 001 Viscous Burgers 1D: P, T1, Cole-Hopf reference
- 002 Inviscid Burgers shock: PC, T1, analytic shock/rarefaction
- 003 Lid-driven cavity NS: P, T2, Ghia benchmark centerline values
- 004 Cylinder wake vortex shedding: P, T2, generated Re=100 solver data **(C)**
- 005 Kovasznay flow: PH, T2, exact analytic
- 006 Beltrami flow 2D (Taylor-Green / Ethier-Steinman form): P, T2, exact
- 007 Shallow water dam break 1D: P, T1, Stoker analytic
- 008 Darcy flow 2D: F2, T5/T14, FD-generated permeability fields
- 009 Kolmogorov turbulence 2D: F2, T14, pseudo-spectral generator, short horizon
- 010 Poiseuille and Womersley pulsatile flow: D, T14, Womersley series analytic
- 011 NACA-0012 subsonic pressure: G, T13, generated panel-method or potential-flow data
- 012 Microfluidic T-junction advection-diffusion: P, T1/T4, prescribed velocity field
- 013 Sod shock tube: P, T3, exact Riemann solution
- 014 Rayleigh-Benard convection: P, T2+T4, Boussinesq, low Ra, generated data **(C)**
- 015 3D external aero point cloud: T, T14, analytic potential flow around ellipsoid/sphere surrogate **(C)**

### Heat transfer and thermodynamics (016-030)

- 016 Transient heat rod 1D: PH, T4, Fourier series analytic
- 017 Steady plate Dirichlet/Neumann: P, T5, analytic/manufactured
- 018 Transient multi-material conduction: F2, T14, FD generator
- 019 Stefan melting front: P, T4, Neumann similarity solution
- 020 Radiative-conductive fin (T^4): P, T4, shooting-method reference
- 021 Inverse thermal conductivity: PI, T4, synthetic noisy data, recovers k
- 022 Cold-plate conjugate heat transfer: G, T13, FD on hand-built mesh
- 023 Heat sink fin array: T, T14, analytic fin-efficiency based fields
- 024 Boundary heat-flux operator: PD, T4/T14, analytic series
- 025 Laser welding moving source: P, T4, Rosenthal quasi-steady analytic
- 026 Cryogenic tank boil-off: U, T12, lumped stratification model with learned heat leak
- 027 Counter-flow heat exchanger: P, T1/T4, analytic steady profile
- 028 Inverse boundary heat-flux reconstruction: PI, T4, synthetic sensors
- 029 Telegraph hyperbolic heat wave: P, T6, analytic
- 030 Frank-Kamenetskii ignition: P, T4, 1D slab analytic critical parameter

### Solid mechanics and acoustics (031-045)

- 031 Cantilever Euler-Bernoulli: PH, T7, analytic
- 032 Timoshenko beam: P, T7, analytic
- 033 Kirchhoff-Love plate: P, T7, Navier series analytic
- 034 Plate with circular hole (Kirsch): P, T7, analytic stress field
- 035 Neo-Hookean membrane: P, T7, manufactured **(C)**
- 036 Vibrating string: P, T6, d'Alembert analytic
- 037 Acoustic Helmholtz scattering: P, T5, cylinder scattering series analytic
- 038 Elastic waves heterogeneous: F2, T14, FD generator
- 039 Beam load-to-deflection: D, T14, analytic Green's function
- 040 Truss/frame stress mesh: G, T13, direct stiffness solver reference
- 041 Elasto-plastic bar: P, T7, 1D return-mapping reference
- 042 Inverse Young's modulus: PI, T7, synthetic displacement data
- 043 Phase-field brittle fracture: P, T7, 1D bar AT2 analytic profile first **(C)**
- 044 Drumhead eigenvalue: P, T5, Bessel zeros analytic
- 045 Duffing oscillator: K, T12, RK4 reference

### Electromagnetics and photonics (046-060)

- 046 2D electrostatics point/dipole: P, T5, analytic with softened sources
- 047 1D Maxwell TEM: P, T6, analytic
- 048 2D TMz dielectric waveguide: P, T6, analytic slab modes
- 049 Photonic crystal scattering: F2, T14, FD generator
- 050 Schrodinger harmonic oscillator: K, T8, Hermite analytic
- 051 NLS soliton: P, T8, sech analytic
- 052 Magnetostatics vector potential: P, T5, analytic wire/coil
- 053 Telegrapher transmission line: D, T14, FD/analytic
- 054 Metasurface scattering: T, T14, simplified 2D scatterer reference **(C)**
- 055 Plasma drift-diffusion sheath: P, T1+T5, FD reference
- 056 Eikonal traveltime: P, T5, analytic constant/linear velocity
- 057 Inverse permittivity tomography: PI, T6, synthetic data
- 058 Sine-Gordon Josephson: P, T6, kink analytic
- 059 Grad-Shafranov equilibrium: P, T5, Solov'ev analytic solution only **(C)**
- 060 Fiber pulse NLSE: F1, T8/T14, split-step Fourier generator

### Chemical, bioprocess and reaction-diffusion (061-075)

- 061 Gray-Scott 1D: F1, T1/T14, spectral/FD generator
- 062 Brusselator Turing 2D: F2, T14, spectral generator
- 063 Fisher-KPP: P, T1, traveling-wave analytic
- 064 Allen-Cahn: PC, T1, FD reference
- 065 Cahn-Hilliard: P, T1, FD/spectral reference, second-order split form
- 066 Fed-batch Monod bioreactor: U, T12, learned growth closure
- 067 Non-isothermal CSTR: U, T12, learned Arrhenius closure
- 068 Plug-flow reactor dispersion: P, T1, analytic steady state
- 069 Belousov-Zhabotinsky (Oregonator): N, T12, stiff solver reference
- 070 Three-compartment PK: U, T12, analytic exponentials
- 071 SEIR with time-varying beta: U, T12, learned beta(t)
- 072 Lotka-Volterra missing closure: U, T12, learned interaction term
- 073 Michaelis-Menten stiff system: N, T12, stiff solver reference
- 074 Packed-bed breakthrough: D, T14, analytic/FD generator
- 075 Keller-Segel chemotaxis 2D: P, T1, manufactured, pre-blow-up regime **(C)**

### Energy, batteries and grid (076-090)

- 076 Single Particle Model diffusion: P, T4, spherical diffusion series analytic
- 077 Reduced DFN electrolyte PDE: PD, T14, FD generator
- 078 Battery ECM plus thermal aging: U, T12, learned degradation term
- 079 State-of-health capacity fade: N, T12, synthetic fade curves
- 080 Swing equation transient stability: U, T12, learned damping/load
- 081 AC power-flow bus voltage: G, T13, Newton-Raphson on small IEEE-style graph
- 082 Wind-turbine wake deficit: F2, T14, Gaussian/Jensen wake generator
- 083 Solar PV drift-diffusion: P, T1+T5, 1D pn-junction reference
- 084 PEM fuel-cell membrane water transport: P, T1, FD reference
- 085 District heating thermal delay: G, T13, pipe-network plug-flow generator
- 086 Geothermal heat extraction: F2, T14, FD generator
- 087 Hydro surge tank oscillation: U, T12, analytic linear limit
- 088 Supercapacitor transmission line: P, T4, analytic RC line
- 089 Building multi-zone RC network: U, T12, learned gains
- 090 Transformer hotspot thermal: D, T14, analytic/lumped generator

### Aerospace, orbital and geophysical (091-105)

- 091 Two-body Kepler: P, T12, analytic orbit, energy/angular-momentum invariants
- 092 J2 plus drag closure: U, T12, learned density correction
- 093 CR3BP halo orbit: P, T12, Jacobi constant invariant, numerical differential-correction reference
- 094 Re-entry heating and deceleration: U, T12, Allen-Eggers analytic limit
- 095 Rigid-body attitude (Euler eqns): N, T12, analytic torque-free, invariants
- 096 Quasi-1D nozzle: P, T3, isentropic area-Mach analytic
- 097 Richards equation soil moisture: P, T4, FD reference
- 098 Seismic velocity inversion: F2, T14, FD wave generator
- 099 KdV soliton: P, T1, sech^2 analytic
- 100 Lorenz-63 closure: U, T12, short-horizon only, RK4 reference
- 101 Lorenz-96 parameterization: F1, T14, RK4 generator
- 102 Barotropic vorticity jet: F2, T14, pseudo-spectral generator
- 103 Shallow Ice Approximation: P, T4, Halfar analytic similarity solution
- 104 Buckley-Leverett CO2 two-phase: P, T1, Rankine-Hugoniot analytic
- 105 Lane-Emden: K, T12, analytic for n=0,1,5

### Quant finance and stochastic control (106-120)

- 106 Black-Scholes call/put: PH, T9, closed-form
- 107 Basket option 2D: P, T9, geometric-basket closed form
- 108 American option free boundary: P, T9, penalty method, binomial reference **(C)**
- 109 Heston PDE: P, T9, semi-analytic characteristic-function reference
- 110 Dupire local vol: PI, T9, synthetic surface from known sigma(S,t)
- 111 SABR smile dynamics: D, T14, Hagan expansion generator
- 112 Merton jump-diffusion PIDE: P, T9, series reference, quadrature jump integral **(C)**
- 113 Fokker-Planck stationary/transient: P, T11, analytic OU/Gaussian
- 114 OU spread density: K, T11, analytic Gaussian
- 115 Merton portfolio-consumption HJB: P, T10, closed-form power utility
- 116 Almgren-Chriss execution: P, T10, closed-form trajectory
- 117 Kyle-Back equilibrium: P, T10, reduced to stated ODE/PDE system with known solution **(C)**
- 118 Vasicek/CIR bond PDE: P, T9, closed-form bond price
- 119 Rough Bergomi surrogate: D, T14, Monte Carlo generator, H and eta as inputs **(C)**
- 120 Neural SDE microstructure calibration: U, T12, drift network with fixed diffusion, synthetic path likelihood

## B8. Required backbone counts (enforced by test_manifest.py)

| Backbone | Count | IDs by type |
| --- | --- | --- |
| PINN family (incl. hard-BC, causal, inverse) | 68 | rest |
| FNO (1D: 3, 2D: 10) | 13 | 008 009 018 038 049 060 061 062 082 086 098 101 102 |
| DeepONet / PI-DeepONet | 9 | 010 024 039 053 074 077 090 111 119 |
| UDE (14) + Neural ODE (4) | 18 | UDE: 026 066 067 070 071 072 078 080 087 089 092 094 100 120. NODE: 069 073 079 095 |
| MeshGraphNet | 5 | 011 022 040 081 085 |
| PI-KAN | 4 | 045 050 105 114 |
| Transolver | 3 | 015 023 054 |

## B9. Tiers and Reduced-Fidelity Policy

- **Tier A** (about 75 models): full equation, analytic or manufactured reference, must meet the convergence target.
- **Tier B** (about 30): full equation, numerical reference generated offline, target relaxed to the manifest value.
- **Tier C** (marked above): research-grade. Allowed to ship as a **documented reduced model**: lower dimension, restricted parameter regime, simplified closure, or smaller horizon. Requirements: set `status: reduced`, write a `REDUCTIONS.md` entry stating exactly what was simplified and why, and still pass every smoke gate. Never claim full fidelity for a reduced model, and never stub it.

## B10. Verification gates

**Gate 1: per-model smoke (CI, all 120, parametrized):**

1. `forward`: output shape and dtype correct, no NaN/Inf.
2. `residual`: all named residuals finite, correct shape.
3. `residual_sanity`: manufactured/analytic solution gives residual below tolerance (float64, 1e-4 relative); a perturbed solution gives at least 100x larger residual. For data-driven backbones, the dataset generator output must satisfy its own invariant (conservation, symmetry, or known value).
4. `loss_decrease`: 50 seeded steps; median of last 10 losses at most 0.9 times the median of the first 10.
5. `grad_finite`: all parameter gradients finite and not all zero.
6. `export`: `torch.export` or TorchScript succeeds and matches eager output within 1e-4. ONNX status recorded in the report.
7. `registry_roundtrip`: `registry.get(id)` builds the same spec as the manifest row.

**Gate 2: convergence tests (nightly, not in smoke):** at least 20 Tier A models trained to their declared `target_rel_l2` against reference (for example Burgers, Kovasznay, Poisson, heat rod, KdV, Black-Scholes, Kepler, Fisher-KPP). Produces `convergence_report.json` with achieved rel-L2 per model. Models that miss go in `PROGRESS.md` as `reduced` or `known_issue`.

**Gate 3: infrastructure:** autodiff derivatives match closed forms to 1e-5; scaler chain-rule test; CLI end-to-end (`list`, `train --steps 20`, `eval`, `serve` health check); FastAPI endpoints `/models`, `/predict/{id}`, `/residual/{id}` tested with `TestClient`.

## B11. Numerical stability requirements

- Non-dimensionalize inputs and outputs; rescale derivatives by the exact chain rule.
- Fourier features only where the manifest enables them (periodic, oscillatory, or high-frequency problems). Off by default for smooth low-frequency problems, since they can hurt.
- Adaptive loss weighting on by default for PINNs with 3 or more loss terms.
- Causal weighting for time-dependent PDEs flagged `pinn_causal` or stiff/shock problems.
- Use float64 for sanity tests and float32 for training.
- Shocks (002, 013): use a small artificial viscosity and report that choice in `REDUCTIONS.md` if applied.
- Stiff ODEs (069, 073): log-scale or normalized state variables; implicit or small-step reference.
- Chaotic systems (100, 101): train and evaluate on short horizons; never claim long-horizon accuracy.

## B12. Export, CLI and API

- CLI: `sciml list [--domain --backbone --tier]`, `sciml info ID`, `sciml train ID --steps N --out DIR`, `sciml eval ID --ckpt PATH`, `sciml export ID --format torchscript|onnx`, `sciml serve --port`.
- API: `GET /models`, `GET /models/{id}`, `POST /predict/{id}` (JSON points in, fields out, input validated against bounds), `POST /residual/{id}`. Models lazy-load from checkpoints; an untrained model must return a clear `409 not_trained` rather than random outputs.
- Every API and CLI response includes the model tier and `status` so reduced models are never presented as full-fidelity.

## B13. Definition of Done

1. 120 manifest rows, 120 registered problems, backbone counts match B8.
2. Gate 1 passes 120/120 with no skips or xfails.
3. Gate 2 report exists; honest rel-L2 numbers recorded.
4. Gate 3 passes.
5. `REDUCTIONS.md` lists every reduced model; `PROGRESS.md` is complete.
6. README with install, 5-minute quickstart, and a table of all 120 models with backbone, tier and status.
