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
