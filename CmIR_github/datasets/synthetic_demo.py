"""Synthetic three-modality dataset used for smoke tests / debugging.

It follows exactly the same module protocol as a real dataset
(``MODALITY_DIMS`` / ``TASK_TYPE`` / ``build_dataloaders``), so the training
pipeline can be exercised end-to-end without downloading anything.  Set
``CONFIG.data.name = "synthetic_demo"`` in ``CmIR/config.py`` and run
``python CmIR/main.py``.

A shared latent code drives both the modality features and the label, so the
task is learnable and the CmIR losses behave as they do on real data.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

NAME = "synthetic_demo"
MODALITY_DIMS: Dict[str, int] = {"text": 64, "audio": 32, "visual": 24}
TASK_TYPE = "regression"
NUM_CLASSES = 1

DEFAULT_SAMPLES = 768
LATENT_DIM = 8
LABEL_SCALE = 3.0
LABEL_RANGE = (-LABEL_SCALE, LABEL_SCALE)


class SyntheticDataset(Dataset):
    """Yields ``{modality: (D_m,), "label": scalar, "uid": str}`` samples."""

    def __init__(
        self,
        features: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        uids: Optional[list] = None,
    ) -> None:
        self.features = features
        self.labels = labels
        self.uids = uids or [f"syn-{i:06d}" for i in range(labels.size(0))]

    def __len__(self) -> int:
        return self.labels.size(0)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample: Dict[str, object] = {
            name: value[index] for name, value in self.features.items()
        }
        sample["label"] = self.labels[index]
        sample["uid"] = self.uids[index]
        return sample


def make_synthetic_arrays(
    num_samples: int = DEFAULT_SAMPLES,
    seed: int = 42,
    task_type: str = TASK_TYPE,
    num_classes: int = 2,
    modality_dims: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Generate features/labels from a shared latent factor."""
    modality_dims = dict(modality_dims or MODALITY_DIMS)
    generator = torch.Generator().manual_seed(seed)
    latent = torch.randn(num_samples, LATENT_DIM, generator=generator)
    projections = {
        name: torch.randn(LATENT_DIM, dim, generator=generator) / LATENT_DIM ** 0.5
        for name, dim in modality_dims.items()
    }
    features = {
        name: latent @ proj
        + 0.5 * torch.randn(num_samples, modality_dims[name], generator=generator)
        for name, proj in projections.items()
    }
    score = torch.tanh(latent @ torch.randn(LATENT_DIM, 1, generator=generator)).squeeze(-1)
    if task_type == "regression":
        labels = score * LABEL_SCALE
    else:
        labels = ((score + 1.0) / 2.0 * num_classes).long().clamp_(0, num_classes - 1)
    return features, labels


def build_dataloaders(
    batch_size: int = 48,
    num_workers: int = 0,
    seed: int = 42,
    num_samples: int = DEFAULT_SAMPLES,
    task_type: str = TASK_TYPE,
    num_classes: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Split 70/15/15 into train/val/test loaders."""
    features, labels = make_synthetic_arrays(
        num_samples=num_samples,
        seed=seed,
        task_type=task_type,
        num_classes=num_classes,
    )
    n_train = int(num_samples * 0.7)
    n_val = int(num_samples * 0.15)
    splits = {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, num_samples),
    }

    loaders = []
    for split, (lo, hi) in splits.items():
        dataset = SyntheticDataset(
            {name: value[lo:hi] for name, value in features.items()}, labels[lo:hi]
        )
        loaders.append(
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=split == "train",
                num_workers=num_workers,
                drop_last=False,
            )
        )
    return loaders[0], loaders[1], loaders[2]


__all__ = [
    "MODALITY_DIMS",
    "TASK_TYPE",
    "NUM_CLASSES",
    "SyntheticDataset",
    "make_synthetic_arrays",
    "build_dataloaders",
]
