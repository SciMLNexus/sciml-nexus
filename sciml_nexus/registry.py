"""Problem & backbone registry backed by MANIFEST.yaml."""

from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from sciml_nexus.core.base_problem import PhysicsProblem, ProblemSpec

MANIFEST_PATH = Path(__file__).resolve().parent / "manifest" / "MANIFEST.yaml"

_PROBLEM_CLASSES: dict[str, type[PhysicsProblem]] = {}

_CATALOG_MODULES = [
    "sciml_nexus.catalog.fluid_dynamics",
    "sciml_nexus.catalog.heat_transfer",
    "sciml_nexus.catalog.solid_mechanics",
    "sciml_nexus.catalog.electromagnetics",
    "sciml_nexus.catalog.chemical_bio",
    "sciml_nexus.catalog.energy_grid",
    "sciml_nexus.catalog.aerospace_geo",
    "sciml_nexus.catalog.quant_finance",
]


def register_problem(problem_id: str):
    """Class decorator registering a PhysicsProblem implementation for manifest ID."""
    pid = f"{int(problem_id):03d}" if problem_id.isdigit() else problem_id

    def _wrap(cls: type[PhysicsProblem]) -> type[PhysicsProblem]:
        _PROBLEM_CLASSES[pid] = cls
        return cls

    return _wrap


@lru_cache(maxsize=1)
def load_manifest() -> dict[str, ProblemSpec]:
    raw = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    specs: dict[str, ProblemSpec] = {}
    for row in raw["models"]:
        spec = ProblemSpec(**row)
        specs[spec.id] = spec
    return specs


def list_specs(
    domain: str | None = None,
    backbone: str | None = None,
    tier: str | None = None,
) -> list[ProblemSpec]:
    specs = list(load_manifest().values())
    if domain:
        specs = [s for s in specs if s.domain == domain]
    if backbone:
        specs = [s for s in specs if s.backbone == backbone]
    if tier:
        specs = [s for s in specs if s.tier == tier]
    return specs


def get_spec(problem_id: str) -> ProblemSpec:
    pid = f"{int(problem_id):03d}" if problem_id.isdigit() else problem_id
    specs = load_manifest()
    if pid not in specs:
        raise KeyError(f"Unknown model id: {problem_id}")
    return specs[pid]


def _ensure_catalog_imported() -> None:
    for mod_name in _CATALOG_MODULES:
        try:
            importlib.import_module(mod_name)
        except ImportError:
            pass


def build_backbone(spec: ProblemSpec, problem: PhysicsProblem | None = None) -> Any:
    """Instantiate the architecture backbone declared in spec.backbone."""
    from sciml_nexus.architectures import build_architecture

    return build_architecture(spec, problem=problem)


def get(problem_id: str) -> tuple[PhysicsProblem, Any]:
    """Build (PhysicsProblem, backbone_model) from MANIFEST.yaml for a model ID."""
    _ensure_catalog_imported()
    spec = get_spec(problem_id)
    if spec.id not in _PROBLEM_CLASSES:
        raise KeyError(
            f"Problem class for id '{spec.id}' ({spec.name}) is not yet registered."
        )
    problem = _PROBLEM_CLASSES[spec.id](spec)
    model = build_backbone(spec, problem=problem)
    return problem, model
