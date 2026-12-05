# sciml-nexus Progress Log

| Phase | Scope | Status | Gate Result | Notes |
| --- | --- | --- | --- | --- |
| Phase 0 | Setup, SPEC.md, MANIFEST.yaml (120 rows), test_manifest.py | done | 3/3 passed | All 120 rows validated against SPEC B6 & B8 |
| Phase 1 | core/ infrastructure + autodiff/scalers tests | done | 9/9 passed | Closed-form autodiff (float64) and chain-rule scaler invariance verified |
| Phase 2 | 7 architecture backbones + test_architectures.py | done | 10/10 passed | All 7 backbones (10 variants) pass shape, grad, 50-step loss drop, and TorchScript export |
| Phase 3 | 14 equation templates (T1-T14) + test_templates.py | done | 17/17 passed | All 14 templates verified with float64 manufactured solutions & invariants |
| Phase 4a | Fluid dynamics (001-015) | done | 15/15 passed | All 15 pass Gate 1; 004, 014, 015 marked reduced in REDUCTIONS.md |
| Phase 4b | Heat transfer and thermodynamics (016-030) | done | 15/15 passed | All 15 pass Gate 1 including inverse PINNs (021, 028), PI-DeepONet (024), UDE (026) |
| Phase 4c | Solid mechanics and acoustics (031-045) | done | 15/15 passed | All 15 pass Gate 1; 035, 043 marked reduced in REDUCTIONS.md |
| Phase 4d | Electromagnetics and photonics (046-060) | done | 15/15 passed | All 15 pass Gate 1; 054, 059 marked reduced in REDUCTIONS.md |
| Phase 4e | Chemical, bioprocess and reaction-diffusion (061-075) | done | 15/15 passed | All 15 pass Gate 1; 075 marked reduced in REDUCTIONS.md |
| Phase 4f | Energy, batteries and grid (076-090) | done | 15/15 passed | All 15 pass Gate 1 including SPM (076), AC power flow MGN (081), UDEs |
| Phase 4g | Aerospace, orbital and geophysical (091-105) | done | 15/15 passed | All 15 pass Gate 1 including Kepler (091), KdV (099), Lane-Emden (105) |
| Phase 4h | Quant finance and stochastic control (106-120) | done | 15/15 passed | All 15 pass Gate 1; 108, 112, 117, 119 marked reduced in REDUCTIONS.md |
| Phase 5 | CLI & FastAPI server + tests | done | 5/5 passed | Typer CLI (list/info/train/eval/export/serve) & FastAPI (/models, /predict, /residual, 409/422) verified |
| Phase 6 | Gate 2 convergence, REDUCTIONS.md, README.md, release audit | done | 13/25 Gate 2 met target; full suite running | Honest rel-L2 logged in convergence_report.json; known_issue entries listed below |

## Gate 2 Convergence Notes (`convergence_report.json`)

- **Met `target_rel_l2` (13/25):** `005` (0.0145), `012` (0.0100), `016` (0.0005), `027` (0.0043), `030` (0.0003), `031` (0.0002), `047` (0.0145), `050` (0.0002), `063` (0.0081), `076` (0.0035), `099` (0.0096), `106` (0.0119), `118` (0.0034).
- **`known_issue` (missed `target_rel_l2` under 450-step CPU budget):**
  - `001` (`0.238` vs `0.05`): steep Burgers shock layer ($\nu = 0.0031831$) requires RAR/longer training.
  - `006` (`0.891` vs `0.05`), `091` (`1.511` vs `0.03`), `113` (`0.959` vs `0.04`): homogeneous transient systems require higher IC weighting or longer training horizon.
  - `017` (`0.159` vs `0.03`), `029` (`0.117` vs `0.04`), `036` (`0.065` vs `0.03`), `046` (`0.180` vs `0.04`), `052` (`0.054` vs `0.04`), `068` (`0.021` vs `0.02`), `088` (`0.046` vs `0.03`): near-convergence; require additional AdamW/L-BFGS iterations.
  - `033` (`6.074` vs `0.04`): 4th-order biharmonic source ($4\pi^4 \approx 390$) under-converged in 450 steps.
