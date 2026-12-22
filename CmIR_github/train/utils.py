"""Small trainer-agnostic utilities: seeding, metering, early stopping, logs."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch


def resolve_device(device: Any = None) -> torch.device:
    """``None``/``"auto"`` -> CUDA if available, else CPU."""
    if device is None or (isinstance(device, str) and device.lower() == "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """Recursively move every tensor of a batch dict to ``device``."""
    moved: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        elif isinstance(value, Mapping):
            moved[key] = move_to_device(value, device)
        elif isinstance(value, (list, tuple)) and value and torch.is_tensor(value[0]):
            moved[key] = type(value)(
                v.to(device, non_blocking=True) for v in value
            )
        else:
            moved[key] = value
    return moved


class AverageMeter:
    """Running mean of scalar losses."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._sum: Dict[str, float] = {}
        self._count = 0

    def update(self, values: Mapping[str, Any], n: int = 1) -> None:
        for key, value in values.items():
            scalar = float(value.detach() if torch.is_tensor(value) else value)
            self._sum[key] = self._sum.get(key, 0.0) + scalar * n
        self._count += n

    def averages(self) -> Dict[str, float]:
        if self._count == 0:
            return {}
        return {k: v / self._count for k, v in self._sum.items()}


class EarlyStopping:
    """Stop when the monitored metric stops improving for ``patience`` epochs."""

    def __init__(self, patience: int = 10, mode: str = "min", min_delta: float = 0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best: float | None = None
        self.bad_epochs = 0

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def step(self, value: float) -> bool:
        """Return ``True`` when training should stop."""
        if self._improved(value):
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def to_jsonable(obj: Any) -> Any:
    """Recursively convert tensors / numpy scalars into JSON-serialisable data."""
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if torch.is_tensor(obj):
        data = obj.detach().cpu()
        return data.item() if data.numel() == 1 else data.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


class EpochRecorder:
    """Writes one JSON file per epoch (plus a ``history.json`` at the end).

    Every file contains the epoch/train/val/test losses, all metrics, the
    per-batch losses and the per-sample predictions, so experiments can be
    re-analysed and plotted afterwards without re-running training.
    """

    def __init__(self, log_dir: Optional[str] = None, enabled: bool = True) -> None:
        self.log_dir = Path(log_dir) if log_dir else None
        self.enabled = bool(enabled and log_dir)
        self.files: list[str] = []
        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def log_epoch(self, epoch: int, record: Mapping[str, Any]) -> Optional[Path]:
        if not self.enabled:
            return None
        path = self.log_dir / f"epoch_{epoch:04d}.json"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(to_jsonable(record), handle, ensure_ascii=False, indent=2)
        tmp.replace(path)
        self.files.append(str(path))
        return path

    def log_summary(self, summary: Mapping[str, Any]) -> Optional[Path]:
        if not self.enabled:
            return None
        path = self.log_dir / "history.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(to_jsonable(summary), handle, ensure_ascii=False, indent=2)
        return path


class Timer:
    """Tiny context manager returning the elapsed time in ``.seconds``."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self._start


__all__ = [
    "resolve_device",
    "set_seed",
    "move_to_device",
    "AverageMeter",
    "EarlyStopping",
    "to_jsonable",
    "EpochRecorder",
    "Timer",
]
