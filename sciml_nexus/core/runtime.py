"""Optimized inference runtime: TorchScript/ONNX compilation, LRU cache, hot-set preload, micro-batching."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from sciml_nexus import registry
from sciml_nexus.core.trainer import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_BUNDLE_PATH = ROOT / "weights" / "bundle.json"

try:
    import onnxruntime as ort  # type: ignore

    HAS_ORT = True
except ImportError:
    ort = None
    HAS_ORT = False


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class CachedModelEntry:
    model_id: str
    problem: Any
    model: torch.nn.Module
    runner: Any
    runtime_kind: str
    mtime: float
    sha256: str
    traced_shapes: tuple[tuple[int, ...], ...] | None = None

    def predict_raw(self, *args: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            if self.traced_shapes is not None and self.runtime_kind == "torchscript":
                # For grid/time-grid operators (FNO, UDE/NODE), fall back to eager if non-batch dims change
                for arg, expected in zip(args, self.traced_shapes):
                    if tuple(arg.shape[1:]) != tuple(expected[1:]) or (
                        len(expected) == 1 and arg.shape != expected
                    ):
                        return self.model(*args)
            return self.runner(*args)


def _compile_runner(
    model: torch.nn.Module,
    model_id: str,
    exported_dir: Path | None = None,
    prefer_runtime: str = "auto",
) -> tuple[Any, str]:
    """Compile model with ONNX Runtime or frozen TorchScript if faster/exact, falling back to eager."""
    model.eval()
    if prefer_runtime == "eager":
        return model, "eager"

    sample = model.sample_export_input()
    args = sample if isinstance(sample, tuple) else (sample,)

    with torch.inference_mode():
        eager_out = model(*args)

    # 1. Optional ONNX Runtime if pre-exported .onnx and onnxruntime available
    if prefer_runtime in {"auto", "onnx"} and HAS_ORT and exported_dir is not None:
        onnx_path = exported_dir / f"{model_id}.onnx"
        if onnx_path.exists():
            try:
                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                in_names = [i.name for i in sess.get_inputs()]
                feed = {n: a.detach().cpu().numpy() for n, a in zip(in_names, args)}
                ort_out = torch.from_numpy(sess.run(None, feed)[0])
                if torch.max(torch.abs(eager_out - ort_out)).item() <= 1e-5:
                    def _ort_run(*xs: torch.Tensor) -> torch.Tensor:
                        f = {n: t.detach().cpu().numpy() for n, t in zip(in_names, xs)}
                        return torch.from_numpy(sess.run(None, f)[0])
                    return _ort_run, "onnxruntime"
            except Exception:
                pass

    # 2. Frozen TorchScript trace with numerical parity verification & micro-benchmark check
    if prefer_runtime in {"auto", "torchscript"}:
        try:
            with torch.inference_mode():
                traced = torch.jit.trace(model, args, strict=False, check_trace=False)
                frozen = torch.jit.freeze(traced)
                # Warmup compiled graph beyond TorchScript profiling threshold
                for _ in range(4):
                    ts_out = frozen(*args)
                diff = float(torch.max(torch.abs(eager_out - ts_out)).item())
                if not torch.isfinite(ts_out).all() or diff > 1e-5:
                    return model, "eager"
                if prefer_runtime == "auto":
                    # Compare post-warmup steady-state latency (excluding tracing compile time)
                    for _ in range(3):
                        _ = model(*args)
                    t_e = 0.0
                    t_s = 0.0
                    for _ in range(10):
                        t0 = time.perf_counter()
                        _ = model(*args)
                        t_e += time.perf_counter() - t0
                        t0 = time.perf_counter()
                        _ = frozen(*args)
                        t_s += time.perf_counter() - t0
                    if t_s < t_e:
                        return frozen, "torchscript"
                    return model, "eager"
                return frozen, "torchscript"
        except Exception:
            pass

    return model, "eager"


class ModelCache:
    """Thread-safe bounded LRU cache for trained sciml-nexus models with hash check & hot preload."""

    def __init__(
        self,
        ckpt_dir: Path | str = Path("weights/checkpoints"),
        max_models: int = 32,
        bundle_path: Path | str | None = DEFAULT_BUNDLE_PATH,
        exported_dir: Path | str | None = None,
        enable_compiled: bool = True,
        strict_hash: bool = False,
    ):
        self.ckpt_dir = Path(ckpt_dir)
        self.max_models = max(1, int(max_models))
        self.bundle_path = Path(bundle_path) if bundle_path is not None else None
        self.exported_dir = Path(exported_dir) if exported_dir is not None else None
        self.enable_compiled = enable_compiled
        self.strict_hash = strict_hash
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, CachedModelEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._bundle_hashes: dict[str, str] = self._load_bundle_hashes()

    def _load_bundle_hashes(self) -> dict[str, str]:
        if self.bundle_path is None or not self.bundle_path.exists():
            return {}
        try:
            data = json.loads(self.bundle_path.read_text(encoding="utf-8"))
            return {m["id"]: m["sha256"] for m in data.get("models", []) if "id" in m and "sha256" in m}
        except Exception:
            return {}

    def verify_checkpoint(self, model_id: str, ckpt_path: Path) -> str:
        """Compute checkpoint SHA-256 and validate against bundle manifest if applicable."""
        digest = sha256_file(ckpt_path)
        expected = self._bundle_hashes.get(model_id)
        # Only verify against root bundle when loading from the repository bundle checkpoint dir or strict_hash=True
        if expected and (self.strict_hash or ckpt_path.resolve().parent == (ROOT / "weights" / "checkpoints").resolve()):
            if digest != expected:
                raise ValueError(
                    f"Checkpoint integrity mismatch for model {model_id}: expected {expected}, got {digest}"
                )
        return digest

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "cached_models": len(self._entries),
                "max_models": self.max_models,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            }

    def get_or_load(self, model_id: str) -> CachedModelEntry:
        spec = registry.get_spec(model_id)
        ckpt = self.ckpt_dir / f"{spec.id}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found at {ckpt}")
        mtime = ckpt.stat().st_mtime

        with self._lock:
            cached = self._entries.get(spec.id)
            if cached is not None and cached.mtime == mtime:
                self._entries.move_to_end(spec.id)
                self.hits += 1
                return cached
            self.misses += 1

        digest = self.verify_checkpoint(spec.id, ckpt)
        problem, model = registry.get(spec.id)
        load_checkpoint(model, ckpt)
        model.eval()
        prefer = "auto" if self.enable_compiled else "eager"
        runner, kind = _compile_runner(model, spec.id, exported_dir=self.exported_dir, prefer_runtime=prefer)
        sample = model.sample_export_input()
        sample_args = sample if isinstance(sample, tuple) else (sample,)
        traced_shapes = tuple(tuple(t.shape) for t in sample_args) if spec.backbone in {"fno1d", "fno2d", "ude", "neural_ode", "mgn"} else None
        entry = CachedModelEntry(
            model_id=spec.id,
            problem=problem,
            model=model,
            runner=runner,
            runtime_kind=kind,
            mtime=mtime,
            sha256=digest,
            traced_shapes=traced_shapes,
        )

        with self._lock:
            self._entries[spec.id] = entry
            self._entries.move_to_end(spec.id)
            while len(self._entries) > self.max_models:
                self._entries.popitem(last=False)
                self.evictions += 1
        return entry

    def preload(self, model_ids: list[str]) -> list[str]:
        """Preload configured hot-set model IDs that have checkpoints present."""
        loaded: list[str] = []
        for mid in model_ids:
            if (self.ckpt_dir / f"{mid}.pt").exists():
                self.get_or_load(mid)
                loaded.append(mid)
        return loaded


class DynamicMicroBatcher:
    """Thread-safe dynamic micro-batcher coalescing concurrent small tensor requests."""

    def __init__(self, runner: Callable[[torch.Tensor], torch.Tensor], max_batch: int = 64, window_ms: float = 2.0):
        self.runner = runner
        self.max_batch = max_batch
        self.window_s = window_ms / 1000.0
        self._lock = threading.Lock()
        self._queue: list[tuple[torch.Tensor, Future[torch.Tensor]]] = []
        self._timer: threading.Timer | None = None

    def submit(self, x: torch.Tensor) -> Future[torch.Tensor]:
        fut: Future[torch.Tensor] = Future()
        flush_now = False
        with self._lock:
            self._queue.append((x, fut))
            total_rows = sum(item[0].shape[0] for item in self._queue)
            if total_rows >= self.max_batch:
                flush_now = True
                if self._timer is not None:
                    self._timer.cancel()
                    self._timer = None
            elif self._timer is None:
                self._timer = threading.Timer(self.window_s, self.flush)
                self._timer.daemon = True
                self._timer.start()
        if flush_now:
            self.flush()
        return fut

    def flush(self) -> None:
        with self._lock:
            if not self._queue:
                self._timer = None
                return
            items = self._queue
            self._queue = []
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

        xs = [t for t, _ in items]
        sizes = [t.shape[0] for t in xs]
        try:
            batched = torch.cat(xs, dim=0)
            with torch.inference_mode():
                out = self.runner(batched)
            chunks = torch.split(out, sizes, dim=0)
            for (_, fut), chunk in zip(items, chunks):
                if not fut.done():
                    fut.set_result(chunk)
        except Exception as exc:
            for _, fut in items:
                if not fut.done():
                    fut.set_exception(exc)


def parse_hot_set_env() -> list[str]:
    """Read SCIML_PRELOAD_MODELS comma-separated IDs (defaults to top production models)."""
    raw = os.environ.get("SCIML_PRELOAD_MODELS", "005,008,027,030,050,063,106,118")
    return [tok.strip() for tok in raw.split(",") if tok.strip()]
