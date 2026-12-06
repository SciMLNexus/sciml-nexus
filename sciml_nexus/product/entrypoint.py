"""Single-image CLI entrypoint supporting roles: serve | worker | migrate."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn
from alembic import command
from alembic.config import Config

from sciml_nexus.core.runtime import ModelCache
from sciml_nexus.product.config import load_settings
from sciml_nexus.product.db import build_engine, init_db, seed_demo_data
from sciml_nexus.product.worker import run_worker_loop

ROOT = Path(__file__).resolve().parent.parent.parent


def run_migrate(seed: bool = True) -> None:
    """Execute Alembic migrations to head and optionally seed demo organization."""
    cfg = load_settings()
    alembic_ini = ROOT / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("script_location", str(ROOT / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", cfg.database_url)
    command.upgrade(alembic_cfg, "head")
    if seed and cfg.seed_demo:
        engine = build_engine(cfg.database_url)
        sf = init_db(engine)
        info = seed_demo_data(sf, cfg.api_key_pepper)
        print(f"Migrations complete; seeded demo org={info['org_id']}")
    else:
        print("Migrations complete")


def main() -> None:
    parser = argparse.ArgumentParser(description="sciml-nexus single-unit container entrypoint")
    parser.add_argument("role", choices=["serve", "worker", "migrate"], default="serve", nargs="?")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    if args.role == "migrate":
        run_migrate(seed=True)
        return

    if args.role == "worker":
        cfg = load_settings()
        engine = build_engine(cfg.database_url)
        sf = init_db(engine)
        cache = ModelCache(
            ckpt_dir=cfg.ckpt_dir,
            max_models=cfg.model_cache_size,
            bundle_path=cfg.bundle_path,
            exported_dir=cfg.exported_dir,
            strict_hash=cfg.strict_checkpoint_hash,
        )
        run_worker_loop(sf, cache, cfg)
        return

    uvicorn.run("sciml_nexus.api:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
