"""Dataset layer of the CmIR project.

Every dataset in this folder must speak the *same* sample protocol so that the
model and the trainer never need to know where the data comes from.

Sample protocol
---------------
A single sample is a mapping (``dict``)::

    {
        "text":   FloatTensor (D_text,),     # preprocessed text feature
        "audio":  FloatTensor (D_audio,),    # preprocessed acoustic feature
        "visual": FloatTensor (D_visual,),   # preprocessed visual feature
        "label":  FloatTensor scalar,        # regression target (e.g. [-3, 3])
                  or LongTensor scalar,      # class index for classification
        "uid":    str,                       # optional, unique sample id
    }

A batch is the dict produced by ``torch.utils.data.default_collate``: every
tensor gains a leading batch dimension, so the model receives
``{modality: (N, D_m)}``.

Module protocol
---------------
A dataset module (``CmIR/datasets/<name>.py``) exposes::

    MODALITY_DIMS: Dict[str, int]      # {"text": 300, "audio": 74, "visual": 713}
    TASK_TYPE: str                     # "regression" | "classification"
    NUM_CLASSES: int = 1               # ignored for regression
    build_dataloaders(batch_size=..., num_workers=..., seed=...)
        -> (train_loader, val_loader, test_loader)

Optional hooks: ``prepare()`` (build/refresh the on-disk feature cache),
``LABEL_RANGE`` (regression scale used for the Acc-N metrics) and
``NAME``/``DATASET_NAME`` for logging.

Nothing in this module imports the model or the trainer, and nothing in the
model/trainer imports a concrete dataset: :func:`load_dataset_module` and
:class:`DatasetSpec` are the only glue.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from torch.utils.data import DataLoader

DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_MODALITY_KEYS = ("text", "audio", "visual")


@dataclass
class DatasetSpec:
    """Everything the model/trainer needs to know about a dataset."""

    name: str
    modality_dims: Dict[str, int]
    task_type: str = "regression"
    num_classes: int = 1
    modality_keys: Tuple[str, ...] = DEFAULT_MODALITY_KEYS
    label_key: str = "label"
    label_range: Optional[Tuple[float, float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.modality_dims:
            raise ValueError("modality_dims must not be empty")
        self.task_type = self.task_type.lower()
        if self.task_type not in {"regression", "classification"}:
            raise ValueError(
                f"task_type must be 'regression' or 'classification', "
                f"got {self.task_type!r}"
            )
        self.num_classes = 1 if self.task_type == "regression" else int(self.num_classes)
        self.modality_keys = tuple(self.modality_dims.keys())

    @property
    def output_dim(self) -> int:
        return 1 if self.task_type == "regression" else self.num_classes

    def summary(self) -> str:
        dims = ", ".join(f"{k}={v}" for k, v in self.modality_dims.items())
        return f"{self.name}({self.task_type}, {dims})"


def load_dataset_module(name: str) -> Any:
    """Import ``CmIR/datasets/<name>.py`` (works both as script and as module)."""
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"dataset directory not found: {DATASET_DIR}")
    if not (DATASET_DIR / f"{name}.py").exists() and not (DATASET_DIR / name).exists():
        available = sorted(p.stem for p in DATASET_DIR.glob("*.py") if not p.stem.startswith("_"))
        raise FileNotFoundError(
            f"dataset module {name!r} not found in {DATASET_DIR}; available: {available}"
        )
    if str(DATASET_DIR) not in sys.path:
        sys.path.insert(0, str(DATASET_DIR))
    try:
        return importlib.import_module(name)
    except ImportError:
        return importlib.import_module(f"CmIR.datasets.{name}")


def get_dataset_spec(module: Any) -> DatasetSpec:
    """Read the dataset metadata out of a dataset module."""
    if not hasattr(module, "MODALITY_DIMS"):
        raise AttributeError(
            f"{getattr(module, '__name__', module)!r} must define MODALITY_DIMS"
        )
    extra = {}
    for key in ("SAMPLE_RATE", "FEATURE_BACKEND", "POOLING", "CACHE_DIR"):
        if hasattr(module, key):
            extra[key] = getattr(module, key)
    return DatasetSpec(
        name=getattr(module, "NAME", getattr(module, "__name__", "dataset")),
        modality_dims=dict(module.MODALITY_DIMS),
        task_type=getattr(module, "TASK_TYPE", "regression"),
        num_classes=getattr(module, "NUM_CLASSES", 1),
        label_key=getattr(module, "LABEL_KEY", "label"),
        label_range=(
            tuple(getattr(module, "LABEL_RANGE"))
            if getattr(module, "LABEL_RANGE", None) is not None
            else None
        ),
        extra=extra,
    )


def build_dataloaders(
    module: Any, **kwargs: Any
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Call ``module.build_dataloaders`` forwarding only the supported kwargs."""
    import inspect

    if not hasattr(module, "build_dataloaders"):
        raise AttributeError(
            f"{getattr(module, '__name__', module)!r} must define build_dataloaders()"
        )
    signature = inspect.signature(module.build_dataloaders)
    accepts_kwargs = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    )
    forwarded = {
        k: v
        for k, v in kwargs.items()
        if accepts_kwargs or k in signature.parameters
    }
    loaders = module.build_dataloaders(**forwarded)
    if not isinstance(loaders, (tuple, list)) or len(loaders) != 3:
        raise ValueError(
            "build_dataloaders() must return a tuple "
            "(train_loader, val_loader, test_loader)"
        )
    return tuple(loaders)  # type: ignore[return-value]


def prepare_dataset(module: Any, **kwargs: Any) -> Optional[str]:
    """Run the optional ``prepare()`` hook (builds the feature cache)."""
    if not hasattr(module, "prepare"):
        return None
    return module.prepare(**kwargs)


__all__ = [
    "DATASET_DIR",
    "DEFAULT_MODALITY_KEYS",
    "DatasetSpec",
    "load_dataset_module",
    "get_dataset_spec",
    "build_dataloaders",
    "prepare_dataset",
]
