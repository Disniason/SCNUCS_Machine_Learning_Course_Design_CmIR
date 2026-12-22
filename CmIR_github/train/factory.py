"""Factories for the optimisation side: loss, optimizer, scheduler, trainer.

Nothing here knows about a concrete model class or dataset: the model is passed
in as an ``nn.Module`` (any model exposing the contract used by the loss), and
the task/dataset information arrives as plain values (``task_type``, paths,
monitor names).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch
from torch import nn

from .losses import CmIRLoss
from .trainer import Trainer

LOSS_REGISTRY: Dict[str, Any] = {"cmir": CmIRLoss}
OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}


def build_loss(
    loss_name: str = "cmir",
    model: Optional[nn.Module] = None,
    task_loss: Optional[str] = None,
    **loss_kwargs: Any,
) -> Any:
    """Instantiate the training criterion (``CmIRLoss`` by default)."""
    key = loss_name.lower()
    if key not in LOSS_REGISTRY:
        raise KeyError(f"unknown loss {loss_name!r}; available: {sorted(LOSS_REGISTRY)}")
    if key == "cmir":
        if model is None:
            raise ValueError("the CmIR loss needs the model (for the invariance term)")
        return CmIRLoss(model=model, task_loss=task_loss, **loss_kwargs)
    return LOSS_REGISTRY[key](**loss_kwargs)


def build_optimizer(
    model: nn.Module,
    name: str = "adamw",
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    **optimizer_kwargs: Any,
) -> torch.optim.Optimizer:
    key = name.lower()
    if key not in OPTIMIZERS:
        raise KeyError(f"unknown optimizer {name!r}; available: {sorted(OPTIMIZERS)}")
    return OPTIMIZERS[key](
        model.parameters(), lr=lr, weight_decay=weight_decay, **optimizer_kwargs
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    name: Optional[str] = None,
    epochs: int = 10,
    **scheduler_kwargs: Any,
) -> Optional[Any]:
    """Optional per-epoch scheduler: ``None`` | ``"cosine"`` | ``"plateau"``."""
    if not name:
        return None
    key = name.lower()
    if key == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), **scheduler_kwargs
        )
    if key == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", **scheduler_kwargs
        )
    raise KeyError(f"unknown scheduler {name!r}; available: ['cosine', 'plateau']")


def build_trainer(
    model: nn.Module,
    loss_fn: Any,
    optimizer: Optional[torch.optim.Optimizer],
    *,
    task_type: str = "regression",
    metrics_kwargs: Optional[Mapping[str, Any]] = None,
    epochs: int = 10,
    grad_clip: Optional[float] = 1.0,
    scheduler: Optional[Any] = None,
    monitors: Optional[Sequence[str]] = None,
    patience: Optional[int] = None,
    checkpoint_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
    eval_test_each_epoch: bool = True,
    log_per_sample: bool = True,
    log_per_batch: bool = True,
    log_every: int = 0,
    metadata: Optional[Mapping[str, Any]] = None,
    device: Any = None,
    logger=print,
) -> Trainer:
    """Assemble the generic :class:`Trainer` from plain configuration values."""
    return Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        task_type=task_type,
        metrics_kwargs=metrics_kwargs,
        epochs=epochs,
        grad_clip=grad_clip,
        scheduler=scheduler,
        monitors=monitors,
        patience=patience,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        eval_test_each_epoch=eval_test_each_epoch,
        log_per_sample=log_per_sample,
        log_per_batch=log_per_batch,
        log_every=log_every,
        metadata=dict(metadata or {}),
        device=device,
        logger=logger,
    )


__all__ = [
    "LOSS_REGISTRY",
    "build_loss",
    "build_optimizer",
    "build_scheduler",
    "build_trainer",
]
