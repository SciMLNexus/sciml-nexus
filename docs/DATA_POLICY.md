# sciml-nexus Data Policy

## 1. Training & Model Isolation Guarantee
- **Customer inputs are never used for model training or fine-tuning shared weights by default.**
- Synchronous `/v1/models/{id}/predict` and `/v1/models/{id}/residual` calls do not persist coordinate arrays or output predictions to disk, database tables, or structured JSON access logs. Logs emit only `request_id`, `org_id`, `model_id`, HTTP status, and `latency_ms`.

## 2. Asynchronous Job & Webhook Retention
- Asynchronous batch jobs (`POST /v1/jobs`) persist encrypted/scoped job inputs and outputs strictly partitioned by `org_id` in the application database.
- Default retention period is controlled by `SCIML_DATA_RETENTION_DAYS` (default: `30` days).
- Organizations can immediately purge all persisted job payloads, results, and webhook delivery records at any time via `POST /v1/data/delete` (`owner` or `admin` role required). The purge itself records an immutable metadata-only entry in `audit_logs`.

## 3. Metering & Audit Records
- Append-only `usage_events` store only aggregate counts (`units`, `compute_seconds`, `model_id`, `org_id`, `timestamp`, `request_id`) and never coordinate values.
- Append-only `audit_logs` record administrative and security events (login, API key lifecycle, job submission, model quarantine, plan changes, data deletion) and are exportable (`GET /v1/audit?format=csv`).

## 4. Checkpoint & Artifact Safety
- User-uploaded pickle files are never accepted or loaded anywhere in the API.
- All model checkpoints are loaded strictly with `torch.load(..., map_location="cpu", weights_only=True)` and verified against SHA-256 digests in `weights/bundle.json`.
