"""End-to-end pipeline: the only place where the three layers are wired.

``train/`` (trainer + losses + metrics) never imports ``model/`` or
``datasets/``; ``model/`` never imports the other two; ``datasets/`` only
defines data.  This module is the *composition root*: it reads the dataset
spec, builds the model, builds the loss/optimizer/trainer and runs the fit, so
``main.py`` stays a three-line launcher.

There is exactly one way to run the project::

    python CmIR/main.py

No command line flags are accepted; every hyper-parameter lives in
``CmIR/config.py`` (``CONFIG``).  ``run(cfg)`` also accepts a ``Config``
instance so the same code can be driven from a notebook / test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

try:  # python -m CmIR.main
    from ..config import CONFIG, Config
except ImportError:  # python CmIR/main.py
    from config import CONFIG, Config


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def resolve_output_dirs(cfg: Config) -> tuple[Path, Path, Path]:
    """Return ``(run_dir, checkpoint_dir, log_dir)`` for this run."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = cfg.run.run_name or f"{cfg.data.name}_{stamp}"
    run_dir = Path(cfg.run.output_dir) / run_name
    checkpoint_dir = (
        Path(cfg.run.checkpoint_dir) if cfg.run.checkpoint_dir else run_dir / "checkpoints"
    )
    log_dir = Path(cfg.run.log_dir) if cfg.run.log_dir else run_dir / "logs"
    return run_dir, checkpoint_dir, log_dir


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)


def build_config(
    cfg: Config,
    spec: Any,
    model_info: Mapping[str, Any],
    run_dir: Path,
    checkpoint_dir: Path,
    log_dir: Path,
) -> Dict[str, Any]:
    """Everything needed to reproduce a run (written next to the epoch logs)."""
    return {
        "run_dir": str(run_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "log_dir": str(log_dir),
        "hyperparameters": cfg.to_dict(),
        "dataset": {
            "name": spec.name,
            "modality_dims": spec.modality_dims,
            "task_type": spec.task_type,
            "num_classes": spec.num_classes,
            "label_range": list(spec.label_range) if spec.label_range else None,
        },
        "model_info": dict(model_info),
    }


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run(cfg: Optional[Config] = None) -> Dict[str, List[float]]:
    """Assemble dataset -> model -> loss/optimizer -> trainer and fit."""
    cfg = cfg or CONFIG

    # imported lazily (and with an absolute-import fallback) so that `train`
    # itself stays import-independent of model/ and datasets/
    try:  # python -m CmIR.main
        from ..datasets import build_dataloaders, get_dataset_spec, load_dataset_module
        from ..model import build_model, describe_model
        from .factory import build_loss, build_optimizer, build_scheduler, build_trainer
        from .utils import set_seed
    except ImportError:  # python CmIR/main.py
        from datasets import build_dataloaders, get_dataset_spec, load_dataset_module
        from model import build_model, describe_model
        from train.factory import build_loss, build_optimizer, build_scheduler, build_trainer
        from train.utils import set_seed

    set_seed(cfg.data.seed)
    run_dir, checkpoint_dir, log_dir = resolve_output_dirs(cfg)

    # ---------------- data ----------------
    module = load_dataset_module(cfg.data.name)
    spec = get_dataset_spec(module)
    train_loader, val_loader, test_loader = build_dataloaders(
        module,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        seed=cfg.data.seed,
        limit=cfg.data.limit,
        force_prepare=cfg.data.force_prepare,
        **cfg.data.kwargs,
    )
    print(
        f"[data] {spec.summary()} | batches train/val/test = "
        f"{len(train_loader)}/{len(val_loader)}/{len(test_loader)}"
    )

    # ---------------- model ----------------
    model = build_model(
        cfg.model.name,
        modality_dims=spec.modality_dims,
        task_type=spec.task_type,
        output_dim=spec.output_dim,
        inv_dim=cfg.model.inv_dim,
        spu_dim=cfg.model.spu_dim,
        encoder_hidden=cfg.model.hidden_dim,
        decoder_hidden=cfg.model.hidden_dim,
        predictor_hidden=cfg.model.hidden_dim,
        dropout=cfg.model.dropout,
    )
    model_info = describe_model(model)
    print(f"[model] {model_info['class']}({model_info['extra']}) "
          f"| params={model_info['parameters']:,}")

    # ---------------- loss / optim / scheduler ----------------
    criterion = build_loss(
        cfg.loss.name,
        model=model,
        task_loss=cfg.loss.task_loss,
        lambda_inv=cfg.loss.lambda_inv,
        lambda_dec=cfg.loss.lambda_dec,
        lambda_rec=cfg.loss.lambda_rec,
        num_envs=cfg.loss.num_envs,
        noise_intensity=cfg.loss.noise_intensity,
        mi_alpha=cfg.loss.mi_alpha,
    )
    optimizer = build_optimizer(
        model,
        name=cfg.optim.optimizer,
        lr=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay,
    )
    scheduler = build_scheduler(
        optimizer, name=cfg.optim.scheduler, epochs=cfg.optim.epochs
    )

    config = build_config(cfg, spec, model_info, run_dir, checkpoint_dir, log_dir)
    _write_json(run_dir / "config.json", config)
    print(f"[run] checkpoints -> {checkpoint_dir} | logs -> {log_dir}")

    # ---------------- trainer ----------------
    metric_kwargs: Dict[str, Any] = {}
    if spec.task_type == "regression" and spec.label_range:
        metric_kwargs["label_range"] = tuple(float(v) for v in spec.label_range)
    trainer = build_trainer(
        model,
        criterion,
        optimizer,
        task_type=spec.task_type,
        metrics_kwargs=metric_kwargs or None,
        epochs=cfg.optim.epochs,
        grad_clip=cfg.optim.grad_clip,
        scheduler=scheduler,
        monitors=cfg.optim.monitors,
        patience=cfg.optim.patience,
        checkpoint_dir=str(checkpoint_dir),
        log_dir=str(log_dir),
        eval_test_each_epoch=cfg.run.eval_test_each_epoch,
        log_per_sample=cfg.run.log_per_sample,
        log_per_batch=cfg.run.log_per_batch,
        log_every=cfg.run.log_every,
        metadata=config,
        device=cfg.optim.device,
    )
    return trainer.fit(train_loader, val_loader, test_loader)


def main() -> Dict[str, List[float]]:
    """Entry point used by ``CmIR/main.py``; takes no arguments on purpose."""
    return run(CONFIG)


__all__ = ["run", "main", "build_config", "resolve_output_dirs"]
