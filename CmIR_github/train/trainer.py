"""A generic, dataset/model/task-agnostic training loop.

The trainer only relies on a very small contract, which any model and any
multimodal dataset can satisfy:

* a **batch** is a ``Mapping[str, Any]`` whose values are tensors; the entry
  ``label_key`` (default ``"label"``) is the supervision signal, every other
  entry is forwarded to the model;
* the **model** is any ``nn.Module`` callable as ``model(inputs) -> output``
  where ``inputs`` is the batch without the label and ``output`` is either a
  tensor or a mapping (then ``prediction_key`` is used for metrics);
* the **loss function** is any callable ``loss_fn(batch, output) -> Mapping``
  whose ``"loss"`` entry is back-propagated (all other entries are only
  logged).  ``CmIRLoss`` from :mod:`train.losses` follows this contract.
* the **metric function** is any callable ``metrics_fn(preds, targets) -> dict``.

Logging / checkpointing
-----------------------
* every epoch writes ``<log_dir>/epoch_XXXX.json`` containing the epoch-level
  losses and metrics, the full per-batch loss records and the per-sample
  predictions (``uid``, ``label``, ``pred``, ``loss``) of every split;
* whenever a monitored validation/test metric improves, the weights are written
  to ``<checkpoint_dir>/best_<monitor>.pt`` *immediately* (not at the end), and
  ``last.pt`` is refreshed after every epoch, so a crash loses at most one
  epoch;
* ``<log_dir>/history.json`` summarises the run at the end.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import (
    MetricAccumulator,
    compute_metrics,
    format_metrics,
    per_sample_loss,
    per_sample_prediction,
)
from .utils import (
    AverageMeter,
    EarlyStopping,
    EpochRecorder,
    Timer,
    move_to_device,
    resolve_device,
)


class Trainer:
    """Epoch-based supervised trainer with logging and best-metric checkpointing.

    Parameters
    ----------
    model, loss_fn, optimizer:
        The three objects to train (see the module docstring for the contract).
    metrics_fn:
        ``(preds, targets) -> dict``; defaults to :func:`compute_metrics` with
        ``task_type``.
    monitors:
        Validation/test keys that trigger a checkpoint when they improve, e.g.
        ``("val_loss", "val_acc")``.  ``None`` -> ``val_loss`` plus the metric
        matching the task type (``val_acc``/``val_f1`` or ``val_mae``/``val_corr``).
    checkpoint_dir:
        Where ``best_<monitor>.pt`` / ``last.pt`` are written (预留位置).
    log_dir:
        Where the per-epoch JSON files are written (预留位置).
    log_per_sample / log_per_batch:
        Store the per-sample / per-batch records inside every epoch JSON.
    eval_test_each_epoch:
        Also evaluate (and log) the test loader every epoch.
    metadata:
        Free-form dict copied into every JSON (dataset name, config, ...).
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Optional[Callable[[Mapping[str, Any], Any], Mapping[str, Any]]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        *,
        metrics_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Dict[str, float]]] = None,
        metrics_kwargs: Optional[Mapping[str, Any]] = None,
        task_type: str = "regression",
        device: Any = None,
        epochs: int = 10,
        grad_clip: Optional[float] = 1.0,
        scheduler: Optional[Any] = None,
        label_key: str = "label",
        prediction_key: str = "pred",
        metadata_keys: Sequence[str] = ("uid",),
        monitor: Optional[str] = None,
        monitors: Optional[Sequence[str]] = None,
        patience: Optional[int] = None,
        min_delta: float = 0.0,
        checkpoint_dir: Optional[str] = None,
        log_dir: Optional[str] = None,
        save_last: bool = True,
        restore_best: bool = True,
        log_per_sample: bool = True,
        log_per_batch: bool = True,
        eval_test_each_epoch: bool = True,
        log_every: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
        logger: Optional[Callable[[str], None]] = print,
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        metric_kwargs = dict(metrics_kwargs or {})
        self.metrics_fn = metrics_fn or (
            lambda preds, targets: compute_metrics(
                preds, targets, task_type=task_type, **metric_kwargs
            )
        )
        self.task_type = task_type
        self.epochs = int(epochs)
        self.grad_clip = grad_clip
        self.scheduler = scheduler
        self.label_key = label_key
        self.prediction_key = prediction_key
        self.metadata_keys = tuple(metadata_keys)
        self.patience = patience
        self.min_delta = float(min_delta)

        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = log_dir
        self.save_last = save_last
        self.restore_best = restore_best
        self.log_per_sample = log_per_sample
        self.log_per_batch = log_per_batch
        self.eval_test_each_epoch = eval_test_each_epoch
        self.log_every = log_every
        self.metadata = dict(metadata or {})
        self.logger = logger

        self.monitors: Optional[List[str]] = list(monitors) if monitors else (
            [monitor] if monitor else None
        )
        self._best: Dict[str, Dict[str, float]] = {}
        self._modes: Dict[str, str] = {}
        self._best_state: Optional[Dict[str, Any]] = None
        self.primary_monitor: Optional[str] = self.monitors[0] if self.monitors else None
        self.early_stopping: Optional[EarlyStopping] = None

        self.recorder = EpochRecorder(log_dir)
        self.history: Dict[str, List[float]] = {}
        self.epoch_records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    # Small helpers
    # ------------------------------------------------------------------ #
    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(message)

    def _record(self, key: str, value: float) -> None:
        self.history.setdefault(key, []).append(float(value))

    def _model_inputs(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        """Batch entries forwarded to the model (label and metadata removed)."""
        return {
            k: v
            for k, v in batch.items()
            if k != self.label_key and k not in self.metadata_keys
        }

    def _current_lr(self) -> float:
        if self.optimizer is None:
            return float("nan")
        return float(self.optimizer.param_groups[0]["lr"])

    @staticmethod
    def _mode_of(metric: str) -> str:
        name = metric.lower()
        if any(token in name for token in ("loss", "mae", "mse", "rmse", "error")):
            return "min"
        return "max"

    def _resolve_monitors(self, stats: Mapping[str, float]) -> List[str]:
        """Pick the monitored metrics once the first validation ran."""
        if self.monitors:
            available = [m for m in self.monitors if m in stats]
            return available or [next(iter(stats))]
        if self.task_type == "regression":
            defaults = ["val_loss", "val_mae", "val_corr"]
        else:
            defaults = ["val_loss", "val_acc", "val_f1"]
        defaults += ["test_loss", "test_acc", "test_f1", "test_mae"]
        available = [m for m in defaults if m in stats]
        return available[:3] or [next(iter(stats))]

    def _improved(self, metric: str, value: float) -> bool:
        previous = self._best.get(metric)
        if previous is None:
            return True
        mode = self._modes.setdefault(metric, self._mode_of(metric))
        if mode == "min":
            return value < previous["value"] - self.min_delta
        return value > previous["value"] + self.min_delta

    # ------------------------------------------------------------------ #
    # Checkpointing (written as soon as a monitored metric improves)
    # ------------------------------------------------------------------ #
    def _checkpoint_path(self, metric: str) -> Path:
        assert self.checkpoint_dir is not None
        return self.checkpoint_dir / f"best_{metric.replace('/', '_')}.pt"

    def _write_weights(self, path: Path, epoch: int, metric: str, value: float) -> None:
        """Atomically persist model (+optimizer) weights."""
        state = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict() if self.optimizer else None,
            "monitor": metric,
            "value": value,
            "task_type": self.task_type,
            "metadata": self.metadata,
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def _checkpoint_epoch(
        self, epoch: int, stats: Mapping[str, float], monitors: Sequence[str]
    ) -> List[Dict[str, Any]]:
        """Save weights for every improved metric; returns the JSON entries."""
        saved: List[Dict[str, Any]] = []
        if self.checkpoint_dir is None:
            return saved
        for metric in monitors:
            if metric not in stats:
                continue
            value = float(stats[metric])
            improved = self._improved(metric, value)
            entry: Dict[str, Any] = {
                "monitor": metric,
                "value": value,
                "improved": improved,
            }
            if improved:
                self._best[metric] = {"value": value, "epoch": epoch}
                path = self._checkpoint_path(metric)
                self._write_weights(path, epoch, metric, value)
                entry["path"] = str(path)
                if metric == self.primary_monitor and self.restore_best:
                    self._best_state = copy.deepcopy(self.model.state_dict())
                mode = self._modes.setdefault(metric, self._mode_of(metric))
                self._log(
                    f"  [checkpoint] {metric}={value:.4f} ({mode}) "
                    f"-> {path.name} (epoch {epoch})"
                )
            saved.append(entry)
        if self.save_last:
            last = self.checkpoint_dir / "last.pt"
            primary = self.primary_monitor or (monitors[0] if monitors else "loss")
            self._write_weights(last, epoch, primary, float(stats.get(primary, 0.0)))
        return saved

    # ------------------------------------------------------------------ #
    # Per-batch / per-sample records
    # ------------------------------------------------------------------ #
    @staticmethod
    def _batch_record(
        split: str,
        epoch: int,
        batch_index: int,
        size: int,
        losses: Mapping[str, Any],
        seconds: float,
    ) -> Dict[str, Any]:
        return {
            "epoch": epoch,
            "split": split,
            "batch": batch_index,
            "size": size,
            "seconds": round(seconds, 5),
            "losses": {k: float(v) for k, v in losses.items()},
        }

    def _sample_rows(
        self,
        split: str,
        epoch: int,
        preds: torch.Tensor,
        targets: torch.Tensor,
        losses: torch.Tensor,
        uids: Optional[Sequence[str]],
        offset: int,
    ) -> List[Dict[str, Any]]:
        labels = targets.detach().float().cpu().reshape(-1)
        predictions = per_sample_prediction(preds, self.task_type).detach().cpu()
        errors = losses.detach().float().cpu().reshape(-1)
        rows: List[Dict[str, Any]] = []
        for i in range(labels.numel()):
            uid = str(uids[i]) if uids is not None else f"{split}-{offset + i:06d}"
            rows.append(
                {
                    "epoch": epoch,
                    "split": split,
                    "index": offset + i,
                    "uid": uid,
                    "label": float(labels[i]),
                    "pred": float(predictions[i]),
                    "loss": float(errors[i]),
                }
            )
        return rows

    # ------------------------------------------------------------------ #
    # One epoch / one evaluation pass
    # ------------------------------------------------------------------ #
    def train_epoch(
        self, loader: DataLoader, epoch: int = 0, collect: bool = True
    ) -> tuple[Dict[str, float], List[Dict[str, Any]], List[Dict[str, Any]]]:
        if self.optimizer is None:
            raise RuntimeError("An optimizer is required for training")
        self.model.train()
        meter = AverageMeter()
        batch_records: List[Dict[str, Any]] = []
        sample_records: List[Dict[str, Any]] = []
        offset = 0

        for step, batch in enumerate(loader):
            with Timer() as timer:
                batch = move_to_device(batch, self.device)
                self.optimizer.zero_grad(set_to_none=True)
                output = self.model(self._model_inputs(batch))
                losses = self.loss_fn(batch, output)
                loss = losses["loss"]
                if torch.isfinite(loss):
                    loss.backward()
                    if self.grad_clip is not None:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                else:
                    self._log(f"  [warn] non-finite loss at step {step}, batch skipped")

            size = int(batch[self.label_key].size(0)) if torch.is_tensor(batch[self.label_key]) else len(batch[self.label_key])
            meter.update(losses, n=size)
            if collect and self.log_per_batch:
                batch_records.append(
                    self._batch_record("train", epoch, step, size, losses, timer.seconds)
                )
            if collect and self.log_per_sample:
                preds = output[self.prediction_key] if isinstance(output, Mapping) else output
                rows = self._sample_rows(
                    "train",
                    epoch,
                    preds,
                    batch[self.label_key],
                    per_sample_loss(preds.detach(), batch[self.label_key], self.task_type),
                    batch.get("uid"),
                    offset,
                )
                sample_records.extend(rows)
                offset += size

            if self.log_every and (step + 1) % self.log_every == 0:
                summary = ", ".join(f"{k}={v:.4f}" for k, v in meter.averages().items())
                self._log(f"  epoch {epoch} step {step + 1}/{len(loader)} | {summary}")

        return meter.averages(), batch_records, sample_records

    @torch.no_grad()
    def evaluate(
        self, loader: DataLoader, split: str = "val", epoch: int = 0, collect: bool = True
    ) -> tuple[Dict[str, float], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Average losses, compute metrics and collect per-sample records."""
        self.model.eval()
        meter = AverageMeter()
        accumulator = MetricAccumulator()
        batch_records: List[Dict[str, Any]] = []
        sample_records: List[Dict[str, Any]] = []
        offset = 0

        for step, batch in enumerate(loader):
            with Timer() as timer:
                batch = move_to_device(batch, self.device)
                output = self.model(self._model_inputs(batch))
                n = int(batch[self.label_key].size(0))
                losses = None
                if self.loss_fn is not None:
                    eval_batch = getattr(self.loss_fn, "evaluate_batch", None)
                    losses = (
                        eval_batch(batch, output)
                        if callable(eval_batch)
                        else self.loss_fn(batch, output)
                    )
                    meter.update(losses, n=n)

            preds = output[self.prediction_key] if isinstance(output, Mapping) else output
            targets = batch[self.label_key]
            accumulator.update(preds, targets)
            if collect and self.log_per_batch:
                batch_records.append(
                    self._batch_record(
                        split, epoch, step, n, losses or {}, timer.seconds
                    )
                )
            if collect and self.log_per_sample:
                sample_records.extend(
                    self._sample_rows(
                        split,
                        epoch,
                        preds,
                        targets,
                        per_sample_loss(preds, targets, self.task_type),
                        batch.get("uid"),
                        offset,
                    )
                )
            offset += n

        results: Dict[str, float] = {}
        if self.loss_fn is not None:
            averages = meter.averages()
            results[f"{split}_loss"] = averages.get("loss", float("nan"))
            for key, value in averages.items():
                if key != "loss":
                    results[f"{split}_{key}"] = value
        if accumulator.has_data:
            for key, value in accumulator.compute(task_type=self.task_type).items():
                results[f"{split}_{key}"] = value
        return results, batch_records, sample_records

    # ------------------------------------------------------------------ #
    # Full training loop
    # ------------------------------------------------------------------ #
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
    ) -> Dict[str, List[float]]:
        """Train for ``epochs`` epochs and return the metric history."""
        self._log(
            f"training on {self.device} | epochs={self.epochs} | "
            f"train_batches={len(train_loader)} | log_dir={self.log_dir} | "
            f"ckpt_dir={self.checkpoint_dir}"
        )
        started = time.perf_counter()

        for epoch in range(1, self.epochs + 1):
            epoch_start = time.perf_counter()

            with Timer() as train_timer:
                train_stats, train_batches, train_samples = self.train_epoch(
                    train_loader, epoch
                )

            val_stats: Dict[str, float] = {}
            val_batches: List[Dict[str, Any]] = []
            val_samples: List[Dict[str, Any]] = []
            val_seconds = 0.0
            if val_loader is not None:
                with Timer() as timer:
                    val_stats, val_batches, val_samples = self.evaluate(
                        val_loader, split="val", epoch=epoch
                    )
                val_seconds = timer.seconds

            test_stats: Dict[str, float] = {}
            test_batches: List[Dict[str, Any]] = []
            test_samples: List[Dict[str, Any]] = []
            test_seconds = 0.0
            if test_loader is not None and self.eval_test_each_epoch:
                with Timer() as timer:
                    test_stats, test_batches, test_samples = self.evaluate(
                        test_loader, split="test", epoch=epoch
                    )
                test_seconds = timer.seconds

            combined = {**train_stats, **val_stats, **test_stats}
            for key, value in combined.items():
                self._record(key, value)
            self._record("lr", self._current_lr())

            if self.monitors is None:
                self.monitors = self._resolve_monitors(combined)
                self.primary_monitor = self.monitors[0]
                if self.patience:
                    self.early_stopping = EarlyStopping(
                        patience=self.patience,
                        mode=self._mode_of(self.primary_monitor),
                        min_delta=self.min_delta,
                    )
                self._log(f"monitoring: {self.monitors}")

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(combined.get(self.primary_monitor, 0.0))
                else:
                    self.scheduler.step()

            checkpoints = self._checkpoint_epoch(epoch, combined, self.monitors)
            epoch_seconds = time.perf_counter() - epoch_start

            record: Dict[str, Any] = {
                "epoch": epoch,
                "epochs_total": self.epochs,
                "task_type": self.task_type,
                "lr": self._current_lr(),
                "timing": {
                    "train_sec": round(train_timer.seconds, 3),
                    "val_sec": round(val_seconds, 3),
                    "test_sec": round(test_seconds, 3),
                    "epoch_sec": round(epoch_seconds, 3),
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                },
                "train": train_stats,
                "val": val_stats,
                "test": test_stats,
                "metrics": combined,
                "monitors": list(self.monitors),
                "checkpoints": checkpoints,
                "best": {k: dict(v) for k, v in self._best.items()},
                "batches": {"train": train_batches, "val": val_batches, "test": test_batches},
                "samples": {
                    "train": train_samples,
                    "val": val_samples,
                    "test": test_samples,
                },
                "metadata": self.metadata,
            }
            self.epoch_records.append(record)
            self.recorder.log_epoch(epoch, record)

            train_msg = ", ".join(
                f"{k}={v:.4f}" for k, v in train_stats.items() if "/" not in k
            )
            val_msg = ", ".join(
                f"{k}={v:.4f}"
                for k, v in val_stats.items()
                if "/" not in k and k.startswith(("val_loss", "val_acc", "val_f1", "val_mae", "val_corr"))
            )
            self._log(
                f"epoch {epoch}/{self.epochs} | train: {train_msg} | "
                f"val: {val_msg} | {epoch_seconds:.1f}s"
            )
            if test_stats:
                self._log(f"  test: {format_metrics(test_stats)}")

            if self.early_stopping is not None:
                score = combined.get(self.primary_monitor)
                if score is not None and self.early_stopping.step(float(score)):
                    self._log(f"early stopping at epoch {epoch}")
                    break

        if self.restore_best and self._best_state is not None:
            self.model.load_state_dict(self._best_state)
            best = self._best.get(self.primary_monitor or "", {})
            self._log(
                f"restored best weights ({self.primary_monitor}="
                f"{best.get('value', float('nan')):.4f} @ epoch {best.get('epoch')})"
            )

        if test_loader is not None and not self.eval_test_each_epoch:
            test_stats, _, _ = self.evaluate(test_loader, split="test")
            self._log(f"test: {format_metrics(test_stats)}")
            for key, value in test_stats.items():
                self._record(key, value)

        self.recorder.log_summary(
            {
                "history": self.history,
                "best": self._best,
                "primary_monitor": self.primary_monitor,
                "metadata": self.metadata,
            }
        )
        return self.history

    # ------------------------------------------------------------------ #
    # Manual checkpointing
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        self._write_weights(Path(path), len(self.history.get("lr", [])), "manual", float("nan"))

    def load(self, path: str, load_optimizer: bool = True) -> None:
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        if load_optimizer and self.optimizer is not None and state.get("optimizer"):
            self.optimizer.load_state_dict(state["optimizer"])


__all__ = ["Trainer"]
