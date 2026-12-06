# sciml-nexus Operations Runbook

## 1. Start / Stop
```bash
# Start full stack (Postgres, Alembic migrate, serve, worker, Caddy proxy)
docker compose up -d --wait

# View service health & logs
docker compose ps
docker compose logs -f app worker

# Graceful stop
docker compose down
```

## 2. Zero-Downtime Upgrade & Rollback
1. Pull or build the signed release image tag (`sciml-nexus:<version>`).
2. Run backward-compatible Alembic migrations (`docker compose run --rm migrate`).
3. Roll `app` and `worker` services (`docker compose up -d --no-deps app worker`); readiness probes (`/v1/health/ready`) gate proxy traffic.
4. **Rollback:** re-pin `image: sciml-nexus:<previous-digest>` and run `docker compose up -d app worker`. Weights bundles under `weights/` are versioned independently via `bundle.json`.

## 3. PostgreSQL Backup & Restore
```bash
# Logical backup
docker compose exec -T postgres pg_dump -U sciml -Fc sciml_nexus > backup_$(date +%F).dump

# Restore
cat backup_2026-12-06.dump | docker compose exec -T postgres pg_restore -U sciml -d sciml_nexus --clean --if-exists
```

## 4. Secret & API Key Rotation
- Rotate `SCIML_SECRET_KEY` / `SCIML_METRICS_TOKEN` in secrets manager, deploy updated env, and restart `app` + `worker`.
- Customers rotate machine API keys self-serve via `POST /v1/keys` followed by `DELETE /v1/keys/{old_key_id}` (old key revokes immediately and returns `401`).

## 5. Incident: "Service Is Slow"
1. Check `GET /metrics` (with `X-Metrics-Token`) or Grafana dashboard: inspect `sciml_predict_latency_seconds`, `sciml_model_cache_hit_rate`, and `sciml_job_queue_depth`.
2. If cache thrashing (`hit_rate < 0.8`), increase `SCIML_MODEL_CACHE_SIZE` (default `32`) or add frequent models to `SCIML_PRELOAD_MODELS`.
3. If `503 SERVER_BUSY` spikes, scale `worker` / `app` replicas or tighten `SCIML_RATE_LIMIT_RPM`.

## 6. Incident: "Model Returns Wrong Answer" (Zero-Redeploy Quarantine)
1. **Quarantine immediately** via admin API without redeploying:
   ```bash
   curl -X POST http://localhost:8000/v1/admin/models/<id>/status \
     -H "X-API-Key: <admin-key>" \
     -H "Content-Type: application/json" \
     -d '{"killed": true, "release_status": "hidden", "reason": "Investigating residual drift"}'
   ```
2. Verify `POST /v1/models/<id>/predict` immediately returns `503 MODEL_DISABLED` and model disappears from `/v1/models`.
3. Inspect `validation/<id>.json`, `golden/<id>.npz`, and checkpoint SHA-256 (`weights/bundle.json`).
4. Re-enable only after golden tests pass cleanly (`{"killed": false, "release_status": "production"}`).
