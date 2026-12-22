"""Model factory: one entry point to instantiate a model for a dataset spec.

Keeping the construction here means ``main.py`` (and any other script) never
hard-codes a model class, and ``train/`` never imports a model: the pipeline
passes around an ``nn.Module`` built by this factory.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from torch import nn

from .cmir import CmIR
from .components import count_parameters

MODEL_REGISTRY = {"cmir": CmIR}


def build_model(
    model_name: str = "cmir",
    modality_dims: Optional[Mapping[str, int]] = None,
    task_type: str = "regression",
    output_dim: int = 1,
    **model_kwargs: Any,
) -> nn.Module:
    """Instantiate ``model_name`` for the given modality layout.

    Parameters
    ----------
    modality_dims:
        ``{modality_name: feature_dim}`` provided by the dataset spec.
    output_dim:
        Predictor width (forced to 1 for regression inside the model).
    model_kwargs:
        Forwarded to the model constructor (``inv_dim``, ``spu_dim``,
        ``encoder_hidden``, ``dropout``, ...).
    """
    if modality_dims is None:
        raise ValueError("modality_dims is required to build a model")
    key = model_name.lower()
    if key not in MODEL_REGISTRY:
        raise KeyError(
            f"unknown model {model_name!r}; available: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[key](
        modality_dims={k: int(v) for k, v in modality_dims.items()},
        task_type=task_type,
        output_dim=int(output_dim),
        **model_kwargs,
    )


def describe_model(model: nn.Module) -> Dict[str, Any]:
    """Compact, JSON-friendly description of a model for the run logs."""
    return {
        "class": type(model).__name__,
        "parameters": count_parameters(model),
        "extra": model.extra_repr() if hasattr(model, "extra_repr") else "",
    }


__all__ = ["MODEL_REGISTRY", "build_model", "describe_model", "count_parameters"]
