# sciml-nexus Load & Reliability Report

Measured in-process across multi-threaded HTTP requests (`TestClient` + SQLite WAL + warm `ModelCache`, CPU-only).
All automated failure drills (worker crash recovery, DB outage readiness `503`, corrupted weight SHA-256 quarantine) verified in `tests/test_observability_reliability.py`.

## Load Profiles

| Profile | Concurrency | Duration (s) | Requests | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| steady | 4 | 3.64 | 23 | 6.32 | 309.01 | 1369.26 | 1443.02 | 0 |
| spike | 12 | 4.46 | 31 | 6.95 | 961.65 | 3915.29 | 4045.92 | 0 |
| mixed_model | 6 | 6.88 | 29 | 4.21 | 606.91 | 3860.06 | 4476.22 | 0 |
| soak_sample | 4 | 6.13 | 68 | 11.09 | 274.2 | 702.33 | 1026.2 | 0 |

> Note: Run `python perf/load_test.py --soak-seconds 3600` in staging against PostgreSQL/Uvicorn for the 1-hour soak window.

## Failure Drills Summary

| Drill | Verification | Result |
| --- | --- | --- |
| 1. Kill worker mid-job | `Job(status='running')` stale recovery via `requeue_stale_jobs()` + worker resume | **PASS** (resumed cleanly -> `succeeded`, zero duplicates) |
| 2. Brief database outage | Engine execute error during `GET /v1/health/ready` | **PASS** (`503 DB_UNAVAILABLE`, immediate recovery to `200` on restore) |
| 3. Corrupted checkpoint file | Appended tamper bytes to checkpoint with `strict_checkpoint_hash=True` | **PASS** (`503 CHECKPOINT_INTEGRITY_FAILED`, SHA-256 quarantined corrupt file) |
| 4. Overload backpressure | Exhaust inference semaphore (`max_concurrent_infer=1`) | **PASS** (`503 SERVER_BUSY` + `Retry-After: 2`, never hangs) |
