# Service Level Objectives (SLO.md)

Grounded in Phase 2 single-node CPU measurements ([perf/REPORT.md](../perf/REPORT.md)) and Phase 5 load drills ([perf/LOAD.md](../perf/LOAD.md)).

## 1. Service Level Indicators & Objectives

| SLI | SLO Target | Measurement Window | Notes |
| --- | --- | --- | --- |
| API Availability (`/v1/models`, `/v1/models/{id}/predict`) | **99.9%** | 30-day rolling | Excludes planned maintenance & client `4xx` |
| Synchronous `/predict` Latency p95 (PINN / PIKAN / DeepONet, batch <= 32, warm cache) | **<= 15 ms** | 5-minute window | Baseline optimized p50 is `0.12 - 1.13 ms` |
| Synchronous `/predict` Latency p95 (FNO / UDE / Neural ODE / MGN / Transolver, warm cache) | **<= 150 ms** | 5-minute window | Heavy grids/clouds capped at `SCIML_MAX_POINTS_PER_CALL=8192` |
| Async Job Queue Pickup Latency p95 (`queued -> running`) | **<= 5 s** | 15-minute window | Separate `worker` service polling Postgres |
| Checkpoint Integrity & Golden Parity | **100%** | Every deploy + load | SHA-256 verified against `weights/bundle.json` |

## 2. Error Budget & Overload Policy
- Monthly `99.9%` availability provides `43.2 minutes` of error budget per 30-day window.
- If concurrent inference slots (`SCIML_MAX_CONCURRENT_INFER`) are exhausted, the server MUST fail fast with HTTP `503 SERVER_BUSY` + `Retry-After: 2` rather than queuing unbounded memory.
- If a specific model drifts or returns invalid values, operators quarantine it immediately via the admin kill switch without waiting for a full container redeploy.
