# Tier C Reduced-Fidelity Disclosures

Every model marked `status: reduced` in `sciml_nexus/manifest/MANIFEST.yaml` must have an entry below documenting:
- **Model ID & Name**
- **Exact Simplification** (dimension, parameter regime, closure, or horizon)
- **Reason**
- **Verification Scope** (what Gate 1 checks verify)

*(Entries added during Phases 4a–4h as Tier C models and shock regularizations are implemented.)*

### 002 — `burgers_1d_inviscid_shock` (Tier A, Regularized Shock)
- **Simplification:** Added small artificial viscosity $\nu_{\text{art}} = 0.002\,\text{m}^2/\text{s}$ per SPEC B11 to smooth the Rankine-Hugoniot shock for differentiable PINN training.
- **Verification Scope:** Gate 1 smoke checks exact traveling-wave residual of the regularized PDE and Riemann shock reference.

### 004 — `cylinder_wake_vortex_shedding` (Tier C, `status: reduced`)
- **Simplification:** Modeled on a rectangular wake domain $[-2, 8]\times[-2, 2]\times[0, 4]$ without an explicit cylinder interior cutout; benchmark reference uses a divergence-free wake vortex-street surrogate.
- **Reason:** Full immersed-boundary transient vortex shedding at $Re=100$ exceeds single-MLP CPU smoke budgets.
- **Verification Scope:** Gate 1 verifies exact transient 2D Navier-Stokes continuity/momentum residuals and 50-step loss reduction.

### 013 — `sod_shock_tube` (Tier A, Regularized Shock)
- **Simplification:** Added small artificial viscosity $\nu_{\text{art}} = 0.002\,\text{m}^2/\text{s}$ per SPEC B11 to stabilize compressible Euler shock/contact discontinuities.
- **Verification Scope:** Gate 1 checks exact compressible Euler acoustic-wave residual + exact Sod Riemann reference.

### 014 — `rayleigh_benard_convection` (Tier C, `status: reduced`)
- **Simplification:** Restricted to low Rayleigh number $Ra = 2000, Pr = 0.71$ on a $2\times 1$ aspect box over $t \in [0, 1]$.
- **Reason:** High-$Ra$ turbulent thermal plumes require multi-scale DNS resolution beyond Tier A CPU budgets.
- **Verification Scope:** Gate 1 verifies Boussinesq NS + energy residuals on the conductive base state and 50-step training decrease.

### 015 — `aero_3d_point_cloud` (Tier C, `status: reduced`)
- **Simplification:** Replaced full 3D RANS wing/body CFD point clouds with an analytic potential-flow surface pressure ($C_p$) surrogate over a 3D ellipsoid across angle-of-attack $\alpha$.
- **Reason:** Generating multi-million-cell 3D CFD training sets is out of scope for offline CPU smoke tests.
- **Verification Scope:** Gate 1 verifies stagnation pressure bound ($C_p \le 1$) and Transolver 50-step training + TorchScript export.

### 035 — `neo_hookean_membrane` (Tier C, `status: reduced`)
- **Simplification:** Evaluated in 2D moderate-stretch regime with a manufactured smooth displacement field rather than buckling/wrinkling membrane instability.
- **Reason:** Unstable post-buckling hyperelasticity requires arc-length continuation beyond standard PINN smoke checks.
- **Verification Scope:** Gate 1 verifies exact finite-strain Neo-Hookean Piola-Kirchhoff divergence residual (`float64`) and 50-step training decrease.

### 043 — `phase_field_brittle_fracture` (Tier C, `status: reduced`)
- **Simplification:** Restricted to 1D AT2 phase-field bar (`[-1, 1]`) with fixed regularization $\eta = 10^{-3}$ rather than 2D/3D dynamic crack propagation.
- **Reason:** 2D staggered-step crack branching requires multi-step incremental loading.
- **Verification Scope:** Gate 1 verifies coupled mechanical equilibrium + AT2 damage evolution residuals and 50-step training decrease.

### 054 — `metasurface_scattering` (Tier C, `status: reduced`)
- **Simplification:** Replaced full-wave 3D FDTD/FEM metasurface arrays with a 2D first-Born cylindrical scatterer point-cloud surrogate across permittivity values.
- **Reason:** Full-wave subwavelength metasurface unit-cell simulation sweeps are out of scope for CPU smoke tests.
- **Verification Scope:** Gate 1 verifies passive scatterer amplitude bounds and Transolver 50-step training + export.

### 059 — `grad_shafranov_equilibrium` (Tier C, `status: reduced`)
- **Simplification:** Implemented analytic Solov'ev tokamak equilibrium $\psi(R, Z)$ with constant $p'(\psi)$ and $F F'(\psi)$ rather than free-boundary plasma coil coupling.
- **Reason:** Free-boundary Grad-Shafranov requires nonlinear Picard/separatrix iteration.
- **Verification Scope:** Gate 1 verifies exact axisymmetric $\Delta^* \psi$ residual (`float64`) and 50-step training decrease.

### 075 — `keller_segel_chemotaxis_2d` (Tier C, `status: reduced`)
- **Simplification:** Restricted to smooth sub-critical pre-blow-up regime ($t \in [0, 0.2]$, $\chi = 0.2$) using a manufactured smooth density/chemoattractant field.
- **Reason:** Finite-time chemotactic aggregation blow-up singularities cannot be resolved by fixed-width MLPs.
- **Verification Scope:** Gate 1 verifies coupled 2D Keller-Segel advection-chemotaxis PDE residuals (`float64`) and 50-step training decrease.

### 108 — `american_option_free_boundary` (Tier C, `status: reduced`)
- **Simplification:** Replaced exact obstacle LCP free-boundary tracking with a fixed-penalty Black-Scholes PDE ($\rho_{\text{pen}} = 100$) and 25-step CRR binomial reference.
- **Reason:** High-accuracy free-boundary tracking requires adaptive interface localization beyond uniform MLP collocation.
- **Verification Scope:** Gate 1 verifies penalized Black-Scholes residual (`float64`) and 50-step loss reduction.

### 112 — `merton_jump_diffusion_pide` (Tier C, `status: reduced`)
- **Simplification:** Approximated the infinite-domain Gaussian jump integral with a 5-point Gauss-Hermite quadrature rule.
- **Reason:** High-order dense quadrature over all collocation points scales quadratically without precomputed quadrature nodes.
- **Verification Scope:** Gate 1 verifies exact PIDE residual (`V=S`) and 50-step loss reduction.

### 117 — `kyle_back_equilibrium` (Tier C, `status: reduced`)
- **Simplification:** Reduced to the Gaussian-bridge equilibrium PDE $H_t + \frac{1}{2}\sigma_u^2 H_{yy} = 0$ on $t \in [0, 0.95]$ rather than full nonlinear endogenous Kyle lambda fixed-point iteration.
- **Reason:** Endogenous insider-market-maker fixed-point equilibrium near terminal time $T=1$ exhibits singular $\lambda(t) \propto (1-t)^{-1/2}$ behavior.
- **Verification Scope:** Gate 1 verifies exact PDE residual (`float64`) and 50-step training decrease.

### 119 — `rough_bergomi_surrogate` (Tier C, `status: reduced`)
- **Simplification:** Used a 128-path, 12-step reduced Volterra Monte Carlo generator and ATM-scaled implied-volatility mapping for DeepONet training.
- **Reason:** High-precision rough-volatility Cholesky/hybrid-scheme Monte Carlo with 100k+ paths per parameter tuple exceeds offline CPU smoke budgets.
- **Verification Scope:** Gate 1 verifies implied-volatility positivity invariant and DeepONet 50-step training + export.
