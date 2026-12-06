"""Pydantic v2 request/response envelopes and manifest-driven coordinate validation."""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field

from sciml_nexus.product.security import ApiError


class PredictRequest(BaseModel):
    points: list[list[float]] = Field(..., min_length=1, description="List of coordinate vectors matching spec.coord_keys")
    allow_extrapolation: bool = Field(
        default=False,
        description="If false, out-of-bounds coordinates return 422. If true, predicts and sets extrapolating=true.",
    )


class JobCreateRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=16)
    job_type: Literal["predict_batch", "sweep", "finetune"] = "predict_batch"
    points: list[list[float]] = Field(default_factory=list)
    allow_extrapolation: bool = False
    steps: int = Field(default=10, ge=1, le=200)
    webhook_url: str | None = Field(default=None, max_length=512)
    webhook_secret: str | None = Field(default=None, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=128)


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    scopes: list[str] = Field(default_factory=lambda: ["predict", "jobs", "usage"])


class ModelOverrideRequest(BaseModel):
    release_status: Literal["production", "preview", "hidden"] | None = None
    killed: bool | None = None
    reason: str | None = Field(default=None, max_length=512)


class OidcSandboxLoginRequest(BaseModel):
    email: str = "demo@sciml-nexus.local"
    org_id: str = "org_demo"
    role: Literal["owner", "admin", "member", "read_only"] = "owner"


def build_input_schema_doc(spec: Any) -> dict[str, Any]:
    """Generate structured manifest schema metadata (names, units, bounds, dimensionality)."""
    coord_fields = []
    for k in spec.coord_keys:
        lo, hi = spec.bounds[k]
        unit = spec.params[k].unit if k in spec.params else "dimensionless"
        coord_fields.append({"name": k, "bounds": [lo, hi], "unit": unit, "dtype": "float32"})
    return {
        "input_dim": len(spec.coord_keys),
        "coord_keys": spec.coord_keys,
        "coordinates": coord_fields,
        "outputs": spec.outputs,
        "supports_extrapolation_flag": True,
    }


def validate_v1_points(
    spec: Any,
    points: list[list[float]],
    max_points: int,
    allow_extrapolation: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Validate points against manifest bounds, finite numbers, and size cap.

    Returns (tensor, extrapolating_flag).
    """
    if not points:
        raise ApiError(422, "EMPTY_POINTS", "points must be non-empty")
    if len(points) > max_points:
        raise ApiError(
            422,
            "TOO_MANY_POINTS",
            f"Requested {len(points)} points exceeds limit {max_points}; submit an async job via POST /v1/jobs",
            details={"count": len(points), "max_points": max_points},
        )

    keys = spec.coord_keys
    expected_dim = len(keys)
    extrapolating = False

    for row_idx, row in enumerate(points):
        if len(row) != expected_dim:
            raise ApiError(
                422,
                "DIMENSION_MISMATCH",
                f"Row {row_idx} has dim {len(row)}, expected {expected_dim} ({keys})",
                details={"row": row_idx, "expected_keys": keys},
            )
        for col_idx, k in enumerate(keys):
            val = row[col_idx]
            if not math.isfinite(val):
                raise ApiError(
                    422,
                    "INVALID_NUMBER",
                    f"Non-finite value at row {row_idx}, coordinate '{k}'",
                    details={"row": row_idx, "coordinate": k},
                )
            lo, hi = spec.bounds[k]
            if val < lo - 1e-6 or val > hi + 1e-6:
                if not allow_extrapolation:
                    raise ApiError(
                        422,
                        "BOUND_VIOLATION",
                        f"Coordinate '{k}'={val} at row {row_idx} outside domain bounds [{lo}, {hi}]",
                        details={"row": row_idx, "coordinate": k, "bounds": [lo, hi], "value": val},
                    )
                extrapolating = True

    return torch.tensor(points, dtype=torch.float32), extrapolating
