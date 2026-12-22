"""Single source of truth for every setting of the CmIR experiment.

The whole project has exactly one entry point::

    python CmIR/main.py            # or: nohup python CmIR/main.py > train.log 2>&1 &

It takes **no command line arguments**; everything is read from the ``CONFIG``
object defined at the bottom of this file.  Change a value here, save, run.

Sections
--------
``data``   which dataset module to load and how to iterate it
``model``  CmIR architecture (shared dim ``d``, private dim, MLP width, dropout)
``loss``   paper Eq. (9): ``L_pred + lambda_inv*R_inv + lambda_dec*R_dec``
           ``+ lambda_rec*R_rec`` (``num_envs`` = K, ``noise_intensity`` = alpha(1))
``optim``  optimiser / schedule / epoch count / device
``run``    where checkpoints and the per-epoch JSON files are written
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

#: project folder (``CmIR/``) -- output paths are resolved against it
PROJECT_ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    """Dataset + loader settings."""

    #: module name inside ``CmIR/datasets`` (``CMU_MOSEI`` / ``synthetic_demo``)
    name: str = "CMU_MOSEI"
    batch_size: int = 64
    num_workers: int = 0
    seed: int = 42
    #: debug: keep only the first N samples (``None`` = use everything)
    limit: Optional[int] = None
    #: rebuild the on-disk feature cache before training
    force_prepare: bool = False
    #: extra kwargs forwarded to the dataset ``build_dataloaders()``
    #: (e.g. ``{"text_backend": "bert", "pooling": "mean_std"}``)
    kwargs: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    """CmIR architecture (paper: d = 150, d' = 256)."""

    name: str = "cmir"
    #: dimensionality ``d`` of the modality-invariant representation Z_inv
    inv_dim: int = 150
    #: dimensionality of Z_spu; ``None`` -> same as ``inv_dim``
    spu_dim: Optional[int] = None
    #: MLP widths (``d'``) shared by encoder / decoder / predictor
    hidden_dim: List[int] = field(default_factory=lambda: [256])
    dropout: float = 0.1


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
@dataclass
class LossConfig:
    """Weights of the four terms of Eq. (9)."""

    name: str = "cmir"
    #: task loss: ``None`` -> mse for regression, cross_entropy for classification
    task_loss: Optional[str] = None
    #: lambda1 -- invariance constraint R_inv
    lambda_inv: float = 0.1
    #: lambda2 -- mutual-information proxy R_dec
    lambda_dec: float = 0.001
    #: lambda3 -- reconstruction constraint R_rec
    lambda_rec: float = 0.05
    #: number of virtual environments K (Eq. 3)
    num_envs: int = 4
    #: noise intensity alpha(1) of the virtual environments
    noise_intensity: float = 0.1
    #: alpha of the correlation matrix in Eq. (6)
    mi_alpha: float = 1.0


# --------------------------------------------------------------------------- #
# Optimisation
# --------------------------------------------------------------------------- #
@dataclass
class OptimConfig:
    """Training length, optimiser and device."""

    epochs: int = 512
    optimizer: str = "adamw"          # adam | adamw | sgd
    lr: float = 1e-4
    weight_decay: float = 1e-4
    scheduler: Optional[str] = None   # None | "cosine" | "plateau"
    grad_clip: Optional[float] = 1.0
    #: early-stopping patience in epochs (``None`` = train the full schedule)
    patience: Optional[int] = None
    #: "auto" -> cuda when available, else cpu; or "cuda:1" / "cpu"
    device: str = "cuda:0"
    #: metrics that trigger a checkpoint as soon as they improve.
    #: ``None`` -> ("val_loss", "val_mae", "val_corr") for regression,
    #: ("val_loss", "val_acc", "val_f1") for classification.
    #: e.g. ``["val_loss", "val_mae", "val_corr", "val_acc7"]``
    monitors: Optional[List[str]] = None


# --------------------------------------------------------------------------- #
# Output / logging
# --------------------------------------------------------------------------- #
@dataclass
class RunConfig:
    """Where the weights and the per-epoch JSON files go."""

    #: root folder holding one sub-folder per run
    output_dir: str = str(PROJECT_ROOT / "runs")
    #: sub-folder name; ``None`` -> "<dataset>_<timestamp>"
    run_name: Optional[str] = None
    #: absolute path for best_*.pt / last.pt; ``None`` -> "<run_dir>/checkpoints"
    checkpoint_dir: Optional[str] = None
    #: absolute path for epoch_XXXX.json / history.json; ``None`` -> "<run_dir>/logs"
    log_dir: Optional[str] = None
    eval_test_each_epoch: bool = True
    log_per_sample: bool = True
    log_per_batch: bool = True
    #: print a line every N training batches (0 = off)
    log_every: int = 0


# --------------------------------------------------------------------------- #
# Aggregate
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    """Everything the pipeline needs; dumped verbatim into ``config.json``."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


#: the configuration actually used by ``python CmIR/main.py``
CONFIG = Config()
