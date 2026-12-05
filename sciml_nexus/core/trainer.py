"""Training loop with AdamW + cosine annealing, optional L-BFGS polish, and NaN rollback."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    steps: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lbfgs_steps: int = 0
    grad_clip: float = 1.0
    seed: int = 42
    patience: int = 0
    min_delta: float = 1e-7
    batch_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainHistory:
    losses: list[float] = field(default_factory=list)
    best_loss: float = float("inf")
    rollbacks: int = 0
    stopped_early: bool = False
    terms_last: dict[str, float] = field(default_factory=dict)


class Trainer:
    """Unified trainer for all 7 SciML backbones."""

    def __init__(self, model: nn.Module, problem: Any, config: TrainConfig | None = None):
        self.model = model
        self.problem = problem
        self.config = config or TrainConfig()

    def fit(self, batch: dict[str, Any] | None = None) -> TrainHistory:
        set_seed(self.config.seed)
        self.model.train()
        history = TrainHistory()

        if batch is None:
            batch = self.problem.make_batch(seed=self.config.seed, **self.config.batch_kwargs)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(self.config.steps, 1), eta_min=self.config.lr * 0.05
        )

        last_good_state = copy.deepcopy(self.model.state_dict())
        best_state = copy.deepcopy(self.model.state_dict())
        no_improve = 0

        for step in range(self.config.steps):
            optimizer.zero_grad(set_to_none=True)
            loss, terms = self.model.compute_loss(self.problem, batch)

            if not torch.isfinite(loss):
                self.model.load_state_dict(last_good_state)
                history.rollbacks += 1
                for pg in optimizer.param_groups:
                    pg["lr"] *= 0.5
                continue

            loss.backward()
            bad_grad = any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in self.model.parameters()
            )
            if bad_grad:
                optimizer.zero_grad(set_to_none=True)
                self.model.load_state_dict(last_good_state)
                history.rollbacks += 1
                for pg in optimizer.param_groups:
                    pg["lr"] *= 0.5
                continue

            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

            optimizer.step()
            scheduler.step()

            loss_val = float(loss.detach().item())
            history.losses.append(loss_val)
            history.terms_last = terms
            last_good_state = copy.deepcopy(self.model.state_dict())

            if loss_val < history.best_loss - self.config.min_delta:
                history.best_loss = loss_val
                best_state = copy.deepcopy(self.model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if self.config.patience > 0 and no_improve >= self.config.patience:
                history.stopped_early = True
                break

        backbone_name = getattr(self.problem.spec, "backbone", "")
        if self.config.lbfgs_steps > 0 and (
            backbone_name.startswith("pinn") or backbone_name == "pikan"
        ):
            lbfgs = torch.optim.LBFGS(
                self.model.parameters(),
                lr=0.5,
                max_iter=self.config.lbfgs_steps,
                line_search_fn="strong_wolfe",
            )

            def closure():
                lbfgs.zero_grad()
                l_val, _ = self.model.compute_loss(self.problem, batch)
                if torch.isfinite(l_val):
                    l_val.backward()
                return l_val

            try:
                l_final = lbfgs.step(closure)
                if torch.isfinite(l_final):
                    val = float(l_final.detach().item())
                    history.losses.append(val)
                    if val < history.best_loss:
                        history.best_loss = val
                        best_state = copy.deepcopy(self.model.state_dict())
            except RuntimeError:
                self.model.load_state_dict(best_state)
                history.rollbacks += 1

        self.model.load_state_dict(best_state)
        return history


def save_checkpoint(model: nn.Module, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    """Persist model state_dict and metadata."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), "metadata": metadata or {}}
    torch.save(payload, p)
    return p


def load_checkpoint(model: nn.Module, path: str | Path) -> dict[str, Any]:
    """Load model weights from disk and return saved metadata."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    return payload.get("metadata", {})
