"""CmIR training package: losses, metrics, trainer and their factories.

The package is agnostic to the model (any ``nn.Module`` following the contract
of :class:`Trainer`), to the task (regression / classification) and to the
dataset (any loader yielding ``{modality: tensor, "label": tensor}``).
"""

from .factory import build_loss, build_optimizer, build_scheduler, build_trainer
from .losses import (
    CmIRLoss,
    build_task_loss,
    build_virtual_environments,
    invariance_constraint,
    mutual_information_proxy,
    prediction_loss,
    reconstruction_constraint,
)
from .metrics import (
    MetricAccumulator,
    classification_metrics,
    compute_metrics,
    per_sample_loss,
    per_sample_prediction,
    regression_metrics,
)
from .trainer import Trainer
from .utils import (
    AverageMeter,
    EarlyStopping,
    EpochRecorder,
    Timer,
    move_to_device,
    resolve_device,
    set_seed,
    to_jsonable,
)

__all__ = [
    "CmIRLoss",
    "build_task_loss",
    "build_virtual_environments",
    "invariance_constraint",
    "mutual_information_proxy",
    "prediction_loss",
    "reconstruction_constraint",
    "MetricAccumulator",
    "regression_metrics",
    "classification_metrics",
    "compute_metrics",
    "per_sample_loss",
    "per_sample_prediction",
    "Trainer",
    "build_loss",
    "build_optimizer",
    "build_scheduler",
    "build_trainer",
    "resolve_device",
    "set_seed",
    "move_to_device",
    "AverageMeter",
    "EarlyStopping",
    "EpochRecorder",
    "Timer",
    "to_jsonable",
]
