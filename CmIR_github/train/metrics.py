"""Task-agnostic metric helpers used by the trainer.

Regression reports exactly the quantities used by the CmIR paper on CMU-MOSEI:
``MAE``, ``Corr`` (Pearson), ``Acc2``, ``F1`` and ``Acc7``.  The label range
that defines the Acc-N bins is supplied by the dataset (``DatasetSpec.
label_range``), so nothing here hard-codes a benchmark.

Classification reports accuracy and F1.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor


class MetricAccumulator:
    """Collect predictions/targets over an epoch, then compute metrics once."""

    def __init__(self) -> None:
        self._preds: List[Tensor] = []
        self._targets: List[Tensor] = []

    def update(self, preds: Tensor, targets: Tensor) -> None:
        self._preds.append(preds.detach().float().cpu().reshape(preds.size(0), -1))
        self._targets.append(
            targets.detach().float().cpu().reshape(targets.size(0), -1)
        )

    def reset(self) -> None:
        self._preds.clear()
        self._targets.clear()

    @property
    def has_data(self) -> bool:
        return len(self._preds) > 0

    @property
    def predictions(self) -> Tensor:
        if not self._preds:
            raise RuntimeError("MetricAccumulator is empty")
        return torch.cat(self._preds, dim=0)

    @property
    def targets(self) -> Tensor:
        if not self._targets:
            raise RuntimeError("MetricAccumulator is empty")
        return torch.cat(self._targets, dim=0)

    def compute(self, task_type: str = "regression", **kwargs) -> Dict[str, float]:
        return compute_metrics(
            self.predictions, self.targets, task_type=task_type, **kwargs
        )


def _pearson(preds: Tensor, targets: Tensor) -> float:
    x = preds.reshape(-1).double()
    y = targets.reshape(-1).double()
    if x.numel() < 2:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if denom < 1e-12:
        return 0.0
    return float((x * y).sum() / denom)


def _quantize(values: Tensor, label_range: Tuple[float, float], num_classes: int) -> Tensor:
    """Map a continuous score in ``label_range`` onto ``num_classes`` buckets.

    Used for the CMU-MOSEI style Acc-N metrics: the score is clipped to the
    label range and split into ``num_classes`` equally wide bins, e.g. Acc7 on
    [-3, 3] uses the bins {-3,-2,-1,0,1,2,3} of the original benchmark.
    """
    lo, hi = sorted(float(v) for v in label_range)
    if hi - lo < 1e-8:
        return torch.zeros_like(values, dtype=torch.long)
    scaled = (values.clamp(lo, hi) - lo) / (hi - lo) * (num_classes - 1)
    return scaled.round().long()


def regression_metrics(
    preds: Tensor,
    targets: Tensor,
    threshold: float = 0.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    label_range: Tuple[float, float] = (-3.0, 3.0),
    class_counts: Sequence[int] = (2, 7),
) -> Dict[str, float]:
    """MAE, Pearson correlation, Acc-2, F1 and Acc-7 (the paper's CMU-MOSEI set).

    ``acc2`` / ``f1`` come from the sign test (``pred > 0`` vs ``label > 0``,
    the standard positive/negative split).  ``acc7`` quantises both prediction
    and gold score into the seven bins of ``[-3, 3]`` ({-3,-2,-1,0,1,2,3}).
    Pass ``class_counts=()`` to disable Acc-N entirely.
    """
    preds = preds.reshape(-1).float()
    targets = targets.reshape(-1).float()
    diff = preds - targets
    metrics = {
        "mae": float(diff.abs().mean()),
        "corr": _pearson(preds, targets),
    }
    if clip_min is not None or clip_max is not None:
        preds = preds.clamp(min=clip_min, max=clip_max)
    metrics["acc2"] = float(((preds > threshold) == (targets > threshold)).float().mean())
    # binary F1 on the positive (sentiment > threshold) class, as reported by
    # most CMU-MOSEI papers next to Acc-2
    pos_pred = preds > threshold
    pos_true = targets > threshold
    tp = float((pos_pred & pos_true).sum())
    fp = float((pos_pred & ~pos_true).sum())
    fn = float((~pos_pred & pos_true).sum())
    metrics["f1"] = 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    for num_classes in class_counts:
        num_classes = int(num_classes)
        if num_classes < 2:
            continue
        key = f"acc{num_classes}"
        if key in metrics:
            continue
        pred_bins = _quantize(preds, label_range, num_classes)
        target_bins = _quantize(targets, label_range, num_classes)
        metrics[key] = float((pred_bins == target_bins).float().mean())
    return metrics


def classification_metrics(
    logits: Tensor,
    targets: Tensor,
    num_classes: Optional[int] = None,
) -> Dict[str, float]:
    """Accuracy and (binary/macro) F1 from logits."""
    logits = logits.float()
    targets = targets.reshape(logits.size(0), -1).squeeze(-1).long()

    if logits.dim() == 2 and logits.size(-1) > 1:
        preds = logits.argmax(dim=-1)
        num_classes = num_classes or logits.size(-1)
    else:  # single-logit binary head
        preds = (logits.reshape(-1) > 0).long()
        targets = (targets > 0).long()
        num_classes = 2

    acc = float((preds == targets).float().mean())

    f1_scores = []
    for c in range(int(num_classes)):
        tp = float(((preds == c) & (targets == c)).sum())
        fp = float(((preds == c) & (targets != c)).sum())
        fn = float(((preds != c) & (targets == c)).sum())
        denom = 2 * tp + fp + fn
        f1_scores.append(0.0 if denom == 0 else 2 * tp / denom)

    return {"acc": acc, "f1": sum(f1_scores) / len(f1_scores)}


def compute_metrics(
    preds: Tensor,
    targets: Tensor,
    task_type: str = "regression",
    **kwargs,
) -> Dict[str, float]:
    """Dispatch to the metric set matching ``task_type``."""
    if task_type.lower() == "regression":
        return regression_metrics(preds, targets, **kwargs)
    return classification_metrics(preds, targets, **kwargs)


def format_metrics(metrics: Mapping[str, float], precision: int = 4) -> str:
    return ", ".join(f"{k}={v:.{precision}f}" for k, v in metrics.items())


def per_sample_loss(
    preds: Tensor, targets: Tensor, task_type: str = "regression"
) -> Tensor:
    """Element-wise loss of every sample (used for the per-sample JSON logs).

    ``regression`` -> squared error; ``classification`` -> cross entropy
    (multi-class logits) or binary cross entropy (single logit).
    """
    if task_type.lower() == "regression":
        return (preds.reshape(-1).float() - targets.reshape(-1).float()) ** 2

    logits = preds.float()
    labels = targets.reshape(logits.size(0), -1).squeeze(-1)
    if logits.dim() == 2 and logits.size(-1) > 1:
        return torch.nn.functional.cross_entropy(logits, labels.long(), reduction="none")
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits.reshape(-1), (labels > 0).float(), reduction="none"
    )


def per_sample_prediction(preds: Tensor, task_type: str = "regression") -> Tensor:
    """Human-readable prediction (class id for classification)."""
    if task_type.lower() == "regression":
        return preds.reshape(-1).float()
    logits = preds.float()
    if logits.dim() == 2 and logits.size(-1) > 1:
        return logits.argmax(dim=-1).float()
    return (logits.reshape(-1) > 0).float()


__all__ = [
    "MetricAccumulator",
    "regression_metrics",
    "classification_metrics",
    "compute_metrics",
    "format_metrics",
    "per_sample_loss",
    "per_sample_prediction",
]
