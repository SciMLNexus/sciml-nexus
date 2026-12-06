# sciml-nexus Inference Performance Report

- **Device:** `cpu` | **PyTorch:** `2.12.1+cpu` | **Python:** `3.12.10`
- **Optimizations Enabled:**
  1. `model.eval()` + `torch.inference_mode()` on every forward prediction path (no autograd outside `/residual`).
  2. Pre-cached `float32` non-persistent buffers in `AffineScaler` and fused `2*pi*B` buffer in `RandomFourierFeatures`.
  3. Frozen TorchScript (`torch.jit.trace` + `torch.jit.freeze`) / ONNX Runtime (when installed) auto-selected after `<= 1e-5` parity verification against eager.
  4. Bounded LRU `ModelCache` (`SCIML_MODEL_CACHE_SIZE=32`) with SHA-256 verification and hot-set preload (`005,008,027,030,050,063,106,118`).
  5. Request guardrails: `SCIML_MAX_POINTS_PER_CALL=8192` + `DynamicMicroBatcher` for small concurrent calls.
  6. Precision policy: `float32` CPU default; int8 quantization disabled on stiff `ude`/`neural_ode` and shock-capturing `pinn_causal` models.

## Before vs After Latency (p50 ms) & Memory (Representative All-13-Backbone Suite)

| ID | Name | Backbone | Runtime | b=1 Base -> Opt (Speedup) | b=32 Base -> Opt (Speedup) | b=1024* Base -> Opt (Speedup) | Cold Start Opt (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 001 | `burgers_1d_viscous` | `pinn` | `torchscript` | 0.306 -> 0.118 (**2.60x**) | 0.417 -> 0.224 (**1.86x**) | 2.905 -> 3.341 (**0.87x**) | 1336.7 |
| 002 | `burgers_1d_inviscid_shock` | `pinn_causal` | `torchscript` | 0.258 -> 0.128 (**2.02x**) | 0.606 -> 0.208 (**2.91x**) | 2.044 -> 2.170 (**0.94x**) | 210.2 |
| 005 | `kovasznay_flow` | `pinn_hard` | `torchscript` | 3.256 -> 1.134 (**2.87x**) | 3.848 -> 1.073 (**3.59x**) | 9.277 -> 3.502 (**2.65x**) | 614.2 |
| 008 | `darcy_flow_2d` | `fno2d` | `torchscript` | 5.110 -> 1.681 (**3.04x**) | 41.949 -> 27.044 (**1.55x**) | 292.394 -> 237.284 (**1.23x**) | 548.9 |
| 010 | `poiseuille_womersley_flow` | `deeponet` | `torchscript` | 0.604 -> 0.194 (**3.11x**) | 1.115 -> 0.673 (**1.66x**) | 25.104 -> 19.715 (**1.27x**) | 241.3 |
| 011 | `naca0012_subsonic_pressure` | `mgn` | `torchscript` | 5.790 -> 0.622 (**9.31x**) | 11.205 -> 4.234 (**2.65x**) | 44.107 -> 14.806 (**2.98x**) | 1171.3 |
| 015 | `aero_3d_point_cloud` | `transolver` | `eager` | 3.804 -> 3.237 (**1.18x**) | 30.760 -> 23.146 (**1.33x**) | 285.659 -> 227.645 (**1.25x**) | 788.5 |
| 021 | `inverse_thermal_conductivity` | `pinn_inverse` | `torchscript` | 0.571 -> 0.122 (**4.66x**) | 0.745 -> 0.187 (**3.98x**) | 2.384 -> 2.320 (**1.03x**) | 235.0 |
| 024 | `boundary_heat_flux_operator` | `pi_deeponet` | `torchscript` | 0.813 -> 0.212 (**3.83x**) | 1.459 -> 0.799 (**1.83x**) | 93.134 -> 15.522 (**6.00x**) | 315.4 |
| 026 | `cryogenic_tank_boiloff` | `ude` | `torchscript` | 78.489 -> 4.633 (**16.94x**) | 59.617 -> 7.239 (**8.24x**) | 225.933 -> 43.673 (**5.17x**) | 1583.7 |
| 045 | `duffing_oscillator` | `pikan` | `torchscript` | 5.433 -> 0.309 (**17.56x**) | 4.836 -> 0.364 (**13.30x**) | 14.348 -> 2.254 (**6.37x**) | 179.1 |
| 060 | `fiber_pulse_nlse` | `fno1d` | `torchscript` | 5.388 -> 0.820 (**6.57x**) | 11.674 -> 2.785 (**4.19x**) | 108.356 -> 27.751 (**3.90x**) | 331.7 |
| 069 | `belousov_zhabotinsky_oregonator` | `neural_ode` | `torchscript` | 138.918 -> 3.036 (**45.75x**) | 76.296 -> 3.850 (**19.82x**) | 189.998 -> 34.864 (**5.45x**) | 1010.7 |

> *Note: For `fno2d` and `transolver`, the third column measures effective batch size `256` (`32x32` spatial grids / 64-point clouds) identically in both baseline and optimized runs.*

## Runtime Targets (Single-Node CPU Reference)

| Target | Specification / Value |
| --- | --- |
| Container image size (CPU target, weights mounted separately) | 367 MB compressed OCI (1.72 GB unpacked on disk, multi-stage slim Python + CPU PyTorch) |
| Cold-start startup time target (8 hot-set models preloaded) | <= 2.5 s |
| Baseline RAM floor (CPU-only, 32-model LRU cache) | 512 MB RSS idle, 1.5 GB recommended |
| Minimum CPU demo machine spec | 2 vCPU, 2 GB RAM |
