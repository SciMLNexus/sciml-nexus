"""Typed Python SDK for sciml-nexus /v1 endpoints with idempotency, retries, and timeouts."""

from __future__ import annotations

import time
import uuid
from typing import Any

import httpx
from pydantic import BaseModel


class ScimlNexusError(RuntimeError):
    """Structured API error raised by ScimlNexusClient."""

    def __init__(self, status_code: int, code: str, message: str, request_id: str | None = None):
        self.status_code = status_code
        self.code = code
        self.message = message
        self.request_id = request_id
        super().__init__(f"[{status_code}] {code}: {message} (request_id={request_id})")


class PredictResult(BaseModel):
    model_id: str
    model_version: str
    tier: str
    status: str
    release_status: str
    request_id: str
    latency_ms: float
    runtime: str
    extrapolating: bool
    validity: dict[str, Any]
    outputs: list[str]
    predictions: list[list[float]]


class JobResult(BaseModel):
    job_id: str
    org_id: str
    model_id: str
    job_type: str
    status: str
    attempts: int = 0
    compute_seconds: float = 0.0
    result: dict[str, Any] | None = None
    error: str | None = None


class ScimlNexusClient:
    """Synchronous typed client with automatic retries on 429/503/5xx."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 15.0,
        max_retries: int = 3,
        backoff_base: float = 0.25,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "sciml-nexus-client/0.1.0"},
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ScimlNexusClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base * (2**attempt))
                    continue
                raise

            if resp.status_code in {429, 502, 503, 504} and attempt < self.max_retries:
                ra = resp.headers.get("Retry-After")
                delay = float(ra) if ra and ra.isdigit() else self.backoff_base * (2**attempt)
                time.sleep(min(delay, 5.0))
                continue

            if resp.status_code >= 400:
                payload = {}
                try:
                    payload = resp.json().get("error", {})
                except Exception:
                    pass
                raise ScimlNexusError(
                    status_code=resp.status_code,
                    code=str(payload.get("code", "HTTP_ERROR")),
                    message=str(payload.get("message", resp.text)),
                    request_id=payload.get("request_id"),
                )
            return resp.json()
        raise last_exc or RuntimeError("Request failed")

    def list_models(self, **filters: str) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/models", params=filters)["models"]

    def get_model(self, model_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/models/{model_id}")

    def predict(
        self, model_id: str, points: list[list[float]], allow_extrapolation: bool = False
    ) -> PredictResult:
        data = self._request(
            "POST",
            f"/v1/models/{model_id}/predict",
            json={"points": points, "allow_extrapolation": allow_extrapolation},
        )
        return PredictResult.model_validate(data)

    def submit_job(
        self,
        model_id: str,
        job_type: str = "predict_batch",
        points: list[list[float]] | None = None,
        steps: int = 10,
        idempotency_key: str | None = None,
        webhook_url: str | None = None,
    ) -> dict[str, Any]:
        key = idempotency_key or uuid.uuid4().hex
        return self._request(
            "POST",
            "/v1/jobs",
            headers={"Idempotency-Key": key},
            json={
                "model_id": model_id,
                "job_type": job_type,
                "points": points or [],
                "steps": steps,
                "webhook_url": webhook_url,
            },
        )

    def get_job(self, job_id: str) -> JobResult:
        return JobResult.model_validate(self._request("GET", f"/v1/jobs/{job_id}"))

    def get_usage(self) -> dict[str, Any]:
        return self._request("GET", "/v1/usage")
