# sciml-nexus

A hardened, observable, single-unit SciML platform combining **7 architecture backbones**, **14 equation templates**, and **120 validated physics problems** with a versioned FastAPI `/v1` product API, multi-tenant Postgres worker, metered billing, typed Python SDK, and the minimalist **Nexi** React Studio UI.

## Architecture Overview

- **Modular Monolith (One Codebase, One Image, Three Roles):** `serve` (API + static UI), `worker` (async Postgres jobs + signed webhooks), and `migrate` (Alembic migrations).
- **7 Backbones:** `PINNMLP` (`pinn`, `pinn_hard`, `pinn_causal`, `pinn_inverse`), `FNOBackbone` (`fno1d`, `fno2d`), `DeepONetBackbone` (`deeponet`, `pi_deeponet`), `UDENeuralODEBackbone` (`ude`, `neural_ode`), `MeshGraphNetBackbone` (`mgn`), `PIKANBackbone` (`pikan`), and `TransolverBackbone` (`transolver`).
- **14 Equation Templates (`T1`–`T14`) & 120 Models:** Validated with golden regression outputs (`golden/*.npz`), model cards (`modelcards/*.md`), validation JSONs (`validation/*.json`), and `release_status` (`51 production`, `69 preview`) in [`MANIFEST.yaml`](sciml_nexus/manifest/MANIFEST.yaml).

## Measured Runtime Targets (CPU Reference)

| Metric | Measured / Target |
| --- | --- |
| Container Image Size (`sciml-nexus:0.1.0`, CPU, weights mounted external) | **367 MB** OCI content size (`1.72 GB` unpacked on disk) |
| Cold-Start Target (8 hot-set models preloaded) | **<= 2.5 s** (`perf/REPORT.md`) |
| Memory Floor (CPU-only, 32-model LRU cache) | **512 MB** RSS idle · **1.5 GB** recommended |
| Minimum Machine Spec (CPU Demo Stack) | **2 vCPU, 2 GB RAM** |
| Cached Inference Speedups | Up to **45.75x** (`neural_ode`), **17.56x** (`pikan`), **16.94x** (`ude`) via `torch.inference_mode()` + cached buffers + frozen TorchScript |

## Single-Command Quickstart (`docker compose up`)

```bash
cp .env.example .env   # optional for local dev; required for production secrets
docker compose up -d --wait
```
- **Nexi Web Studio UI:** `http://localhost:8080` (click **Sign In** for local sandbox session or configure OIDC in `.env`)
- **API Readiness:** `http://localhost:8080/v1/health/ready`
- **API Keys:** Generate scoped org keys in **Usage & Keys** or via `POST /v1/keys`. In local development you can also pass `SCIML_DEMO_API_KEY` when seeding.

## Local Python Development, CLI & Client SDK

```bash
# Install core package + dev test suite
pip install -e ".[dev]"
pytest -v

# Install lightweight typed API client SDK only
pip install ./sdk/sciml-nexus-client
```

See [docs/API.md](docs/API.md) for `/v1` endpoint schemas and `ScimlNexusClient` Python examples.

## Documentation

- [API & Client SDK Guide](docs/API.md)
- [Deployment Guide (Docker Compose, Helm, Terraform)](docs/DEPLOY.md)
- [Distribution & Release Guide](docs/DISTRIBUTION.md)
- [Operations Runbook](docs/RUNBOOK.md) · [Service Level Objectives](docs/SLO.md)
- [Security Architecture](docs/SECURITY.md) · [Security Questionnaire](docs/SECURITY_QUESTIONNAIRE.md) · [Data Policy](docs/DATA_POLICY.md)
- [Inference Performance Report](perf/REPORT.md) · [Load & Failure Drills](perf/LOAD.md)
- [Changelog](CHANGELOG.md) · [Third-Party Notices](THIRD_PARTY_NOTICES)

## Catalog of All 120 Models

See [REDUCTIONS.md](REDUCTIONS.md) for documented scope reductions on Tier C (`status: reduced`) models and regularized shocks (`002`, `013`).

| ID | Name | Domain | Backbone | Template | Tier | Status |
| --- | --- | --- | --- | --- | :---: | --- |
| 001 | `burgers_1d_viscous` | fluid_dynamics | `pinn` | T1 | A | done |
| 002 | `burgers_1d_inviscid_shock` | fluid_dynamics | `pinn_causal` | T1 | A | done |
| 003 | `lid_driven_cavity_ns` | fluid_dynamics | `pinn` | T2 | B | done |
| 004 | `cylinder_wake_vortex_shedding` | fluid_dynamics | `pinn` | T2 | C | reduced |
| 005 | `kovasznay_flow` | fluid_dynamics | `pinn_hard` | T2 | A | done |
| 006 | `beltrami_flow_2d` | fluid_dynamics | `pinn` | T2 | A | done |
| 007 | `shallow_water_dam_break_1d` | fluid_dynamics | `pinn` | T1 | A | done |
| 008 | `darcy_flow_2d` | fluid_dynamics | `fno2d` | T14 | B | done |
| 009 | `kolmogorov_turbulence_2d` | fluid_dynamics | `fno2d` | T14 | B | done |
| 010 | `poiseuille_womersley_flow` | fluid_dynamics | `deeponet` | T14 | A | done |
| 011 | `naca0012_subsonic_pressure` | fluid_dynamics | `mgn` | T13 | B | done |
| 012 | `microfluidic_t_junction` | fluid_dynamics | `pinn` | T4 | A | done |
| 013 | `sod_shock_tube` | fluid_dynamics | `pinn` | T3 | A | done |
| 014 | `rayleigh_benard_convection` | fluid_dynamics | `pinn` | T2 | C | reduced |
| 015 | `aero_3d_point_cloud` | fluid_dynamics | `transolver` | T14 | C | reduced |
| 016 | `transient_heat_rod_1d` | heat_transfer | `pinn_hard` | T4 | A | done |
| 017 | `steady_plate_dirichlet_neumann` | heat_transfer | `pinn` | T5 | A | done |
| 018 | `transient_multimaterial_conduction` | heat_transfer | `fno2d` | T14 | B | done |
| 019 | `stefan_melting_front` | heat_transfer | `pinn` | T4 | A | done |
| 020 | `radiative_conductive_fin` | heat_transfer | `pinn` | T4 | B | done |
| 021 | `inverse_thermal_conductivity` | heat_transfer | `pinn_inverse` | T4 | B | done |
| 022 | `cold_plate_conjugate_heat` | heat_transfer | `mgn` | T13 | B | done |
| 023 | `heat_sink_fin_array` | heat_transfer | `transolver` | T14 | A | done |
| 024 | `boundary_heat_flux_operator` | heat_transfer | `pi_deeponet` | T4 | A | done |
| 025 | `laser_welding_moving_source` | heat_transfer | `pinn` | T4 | A | done |
| 026 | `cryogenic_tank_boiloff` | heat_transfer | `ude` | T12 | B | done |
| 027 | `counter_flow_heat_exchanger` | heat_transfer | `pinn` | T4 | A | done |
| 028 | `inverse_boundary_heat_flux` | heat_transfer | `pinn_inverse` | T4 | B | done |
| 029 | `telegraph_hyperbolic_heat` | heat_transfer | `pinn` | T6 | A | done |
| 030 | `frank_kamenetskii_ignition` | heat_transfer | `pinn` | T4 | A | done |
| 031 | `cantilever_euler_bernoulli` | solid_mechanics | `pinn_hard` | T7 | A | done |
| 032 | `timoshenko_beam` | solid_mechanics | `pinn` | T7 | A | done |
| 033 | `kirchhoff_love_plate` | solid_mechanics | `pinn` | T7 | A | done |
| 034 | `kirsch_plate_hole` | solid_mechanics | `pinn` | T7 | A | done |
| 035 | `neo_hookean_membrane` | solid_mechanics | `pinn` | T7 | C | reduced |
| 036 | `vibrating_string` | solid_mechanics | `pinn` | T6 | A | done |
| 037 | `acoustic_helmholtz_scattering` | solid_mechanics | `pinn` | T5 | A | done |
| 038 | `elastic_waves_heterogeneous` | solid_mechanics | `fno2d` | T14 | B | done |
| 039 | `beam_load_to_deflection` | solid_mechanics | `deeponet` | T14 | A | done |
| 040 | `truss_frame_stress_mesh` | solid_mechanics | `mgn` | T13 | B | done |
| 041 | `elasto_plastic_bar` | solid_mechanics | `pinn` | T7 | B | done |
| 042 | `inverse_youngs_modulus` | solid_mechanics | `pinn_inverse` | T7 | B | done |
| 043 | `phase_field_brittle_fracture` | solid_mechanics | `pinn` | T7 | C | reduced |
| 044 | `drumhead_eigenvalue` | solid_mechanics | `pinn` | T5 | A | done |
| 045 | `duffing_oscillator` | solid_mechanics | `pikan` | T12 | B | done |
| 046 | `electrostatics_2d_dipole` | electromagnetics | `pinn` | T5 | A | done |
| 047 | `maxwell_1d_tem` | electromagnetics | `pinn` | T6 | A | done |
| 048 | `tmz_dielectric_waveguide` | electromagnetics | `pinn` | T6 | A | done |
| 049 | `photonic_crystal_scattering` | electromagnetics | `fno2d` | T14 | B | done |
| 050 | `schrodinger_harmonic_oscillator` | electromagnetics | `pikan` | T8 | A | done |
| 051 | `nls_soliton` | electromagnetics | `pinn` | T8 | A | done |
| 052 | `magnetostatics_vector_potential` | electromagnetics | `pinn` | T5 | A | done |
| 053 | `telegrapher_transmission_line` | electromagnetics | `deeponet` | T14 | A | done |
| 054 | `metasurface_scattering` | electromagnetics | `transolver` | T14 | C | reduced |
| 055 | `plasma_drift_diffusion_sheath` | electromagnetics | `pinn` | T5 | B | done |
| 056 | `eikonal_traveltime` | electromagnetics | `pinn` | T5 | A | done |
| 057 | `inverse_permittivity_tomography` | electromagnetics | `pinn_inverse` | T6 | B | done |
| 058 | `sine_gordon_josephson` | electromagnetics | `pinn` | T6 | A | done |
| 059 | `grad_shafranov_equilibrium` | electromagnetics | `pinn` | T5 | C | reduced |
| 060 | `fiber_pulse_nlse` | electromagnetics | `fno1d` | T14 | B | done |
| 061 | `gray_scott_1d` | chemical_bio | `fno1d` | T14 | B | done |
| 062 | `brusselator_turing_2d` | chemical_bio | `fno2d` | T14 | B | done |
| 063 | `fisher_kpp` | chemical_bio | `pinn` | T1 | A | done |
| 064 | `allen_cahn` | chemical_bio | `pinn_causal` | T1 | B | done |
| 065 | `cahn_hilliard` | chemical_bio | `pinn` | T1 | B | done |
| 066 | `fed_batch_monod_bioreactor` | chemical_bio | `ude` | T12 | B | done |
| 067 | `non_isothermal_cstr` | chemical_bio | `ude` | T12 | B | done |
| 068 | `plug_flow_reactor_dispersion` | chemical_bio | `pinn` | T1 | A | done |
| 069 | `belousov_zhabotinsky_oregonator` | chemical_bio | `neural_ode` | T12 | B | done |
| 070 | `three_compartment_pk` | chemical_bio | `ude` | T12 | A | done |
| 071 | `seir_time_varying_beta` | chemical_bio | `ude` | T12 | B | done |
| 072 | `lotka_volterra_closure` | chemical_bio | `ude` | T12 | B | done |
| 073 | `michaelis_menten_stiff` | chemical_bio | `neural_ode` | T12 | B | done |
| 074 | `packed_bed_breakthrough` | chemical_bio | `deeponet` | T14 | A | done |
| 075 | `keller_segel_chemotaxis_2d` | chemical_bio | `pinn` | T1 | C | reduced |
| 076 | `single_particle_model_diffusion` | energy_grid | `pinn` | T4 | A | done |
| 077 | `reduced_dfn_electrolyte` | energy_grid | `pi_deeponet` | T14 | B | done |
| 078 | `battery_ecm_thermal_aging` | energy_grid | `ude` | T12 | B | done |
| 079 | `soh_capacity_fade` | energy_grid | `neural_ode` | T12 | B | done |
| 080 | `swing_equation_stability` | energy_grid | `ude` | T12 | B | done |
| 081 | `ac_power_flow_bus_voltage` | energy_grid | `mgn` | T13 | B | done |
| 082 | `wind_turbine_wake_deficit` | energy_grid | `fno2d` | T14 | B | done |
| 083 | `solar_pv_drift_diffusion` | energy_grid | `pinn` | T5 | B | done |
| 084 | `pem_fuel_cell_membrane` | energy_grid | `pinn` | T1 | B | done |
| 085 | `district_heating_thermal_delay` | energy_grid | `mgn` | T13 | B | done |
| 086 | `geothermal_heat_extraction` | energy_grid | `fno2d` | T14 | B | done |
| 087 | `hydro_surge_tank_oscillation` | energy_grid | `ude` | T12 | A | done |
| 088 | `supercapacitor_transmission_line` | energy_grid | `pinn` | T4 | A | done |
| 089 | `building_multizone_rc` | energy_grid | `ude` | T12 | B | done |
| 090 | `transformer_hotspot_thermal` | energy_grid | `deeponet` | T14 | A | done |
| 091 | `two_body_kepler` | aerospace_geo | `pinn` | T12 | A | done |
| 092 | `j2_drag_closure` | aerospace_geo | `ude` | T12 | B | done |
| 093 | `cr3bp_halo_orbit` | aerospace_geo | `pinn` | T12 | B | done |
| 094 | `reentry_heating_deceleration` | aerospace_geo | `ude` | T12 | A | done |
| 095 | `rigid_body_attitude_euler` | aerospace_geo | `neural_ode` | T12 | A | done |
| 096 | `quasi_1d_nozzle` | aerospace_geo | `pinn` | T3 | A | done |
| 097 | `richards_soil_moisture` | aerospace_geo | `pinn` | T4 | B | done |
| 098 | `seismic_velocity_inversion` | aerospace_geo | `fno2d` | T14 | B | done |
| 099 | `kdv_soliton` | aerospace_geo | `pinn` | T1 | A | done |
| 100 | `lorenz63_closure` | aerospace_geo | `ude` | T12 | B | done |
| 101 | `lorenz96_parameterization` | aerospace_geo | `fno1d` | T14 | B | done |
| 102 | `barotropic_vorticity_jet` | aerospace_geo | `fno2d` | T14 | B | done |
| 103 | `shallow_ice_approximation` | aerospace_geo | `pinn` | T4 | A | done |
| 104 | `buckley_leverett_co2` | aerospace_geo | `pinn` | T1 | A | done |
| 105 | `lane_emden` | aerospace_geo | `pikan` | T12 | A | done |
| 106 | `black_scholes_vanilla` | quant_finance | `pinn_hard` | T9 | A | done |
| 107 | `basket_option_2d` | quant_finance | `pinn` | T9 | A | done |
| 108 | `american_option_free_boundary` | quant_finance | `pinn` | T9 | C | reduced |
| 109 | `heston_pde` | quant_finance | `pinn` | T9 | A | done |
| 110 | `dupire_local_vol` | quant_finance | `pinn_inverse` | T9 | B | done |
| 111 | `sabr_smile_dynamics` | quant_finance | `deeponet` | T14 | A | done |
| 112 | `merton_jump_diffusion_pide` | quant_finance | `pinn` | T9 | C | reduced |
| 113 | `fokker_planck_ou` | quant_finance | `pinn` | T11 | A | done |
| 114 | `ou_spread_density` | quant_finance | `pikan` | T11 | A | done |
| 115 | `merton_portfolio_hjb` | quant_finance | `pinn` | T10 | A | done |
| 116 | `almgren_chriss_execution` | quant_finance | `pinn` | T10 | A | done |
| 117 | `kyle_back_equilibrium` | quant_finance | `pinn` | T10 | C | reduced |
| 118 | `vasicek_cir_bond_pde` | quant_finance | `pinn` | T9 | A | done |
| 119 | `rough_bergomi_surrogate` | quant_finance | `deeponet` | T14 | C | reduced |
| 120 | `neural_sde_microstructure` | quant_finance | `ude` | T12 | B | done |
