"""CmIR: Causal modality-Invariant Representation learning.

This file implements the *model* only (Figure 3, left part):

    X_m  --g_m-->  (Z_m^inv, Z_m^spu)  --r_m-->  X_m^hat
                        |
                        +--> concat over m --> h --> pred

Nothing here knows which dataset, which raw feature extractor, or which
modality names are used: the constructor is driven by a
``{modality_name: feature_dim}`` mapping supplied by the caller, so any
multimodal dataset (2, 3, or M modalities; features or pooled sequences) can
be plugged in.  The paper's losses live in ``CmIR/train/losses.py`` and are
composed by the trainer, keeping model and optimisation concerns decoupled.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import torch
from torch import Tensor, nn

from .decoder import ModalityDecoders
from .encoder import ModalityEncoders
from .predictor import InvariantPredictor


class CmIR(nn.Module):
    """Three (or M) modality sentiment model with causal disentanglement.

    Parameters
    ----------
    modality_dims:
        ``{modality_name: raw_feature_dim}``, e.g.
        ``{"text": 768, "audio": 74, "visual": 47}``.  The order defines the
        concatenation order of the predictor, so it must stay fixed.
    inv_dim:
        Shared dimensionality ``d`` of every invariant representation.
    spu_dim:
        Dimensionality of the spurious representation (defaults to ``inv_dim``).
    encoder_hidden / decoder_hidden / predictor_hidden:
        Hidden width(s) ``d'`` of the three MLP families (Figure 7).
    output_dim:
        Output width of the predictor; ignored when ``task_type="regression"``
        (forced to 1).
    task_type:
        ``"regression"`` (e.g. sentiment score in [-3, 3]) or
        ``"classification"`` (e.g. humour / sarcasm detection).
    """

    def __init__(
        self,
        modality_dims: Dict[str, int],
        inv_dim: int = 150,
        spu_dim: Optional[int] = None,
        encoder_hidden: Union[int, Sequence[int], None] = 256,
        decoder_hidden: Union[int, Sequence[int], None] = 256,
        predictor_hidden: Union[int, Sequence[int], None] = 256,
        output_dim: int = 1,
        task_type: str = "regression",
        dropout: float = 0.1,
        activation_name: str = "gelu",
        shared_trunk: bool = True,
    ) -> None:
        super().__init__()
        task_type = task_type.lower()
        if task_type not in {"regression", "classification"}:
            raise ValueError(
                f"task_type must be 'regression' or 'classification', got {task_type!r}"
            )
        if not modality_dims:
            raise ValueError("modality_dims must not be empty")

        spu_dim = inv_dim if spu_dim is None else int(spu_dim)
        output_dim = 1 if task_type == "regression" else int(output_dim)
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")

        self.modality_names = list(modality_dims.keys())
        self.modality_dims = {m: int(d) for m, d in modality_dims.items()}
        self.inv_dim = int(inv_dim)
        self.spu_dim = spu_dim
        self.output_dim = output_dim
        self.task_type = task_type

        self.encoders = ModalityEncoders(
            modality_dims=self.modality_dims,
            inv_dim=self.inv_dim,
            spu_dim=self.spu_dim,
            hidden_dims=encoder_hidden,
            dropout=dropout,
            activation_name=activation_name,
            shared_trunk=shared_trunk,
        )
        self.decoders = ModalityDecoders(
            modality_dims=self.modality_dims,
            inv_dim=self.inv_dim,
            spu_dim=self.spu_dim,
            hidden_dims=decoder_hidden,
            dropout=0.0,
            activation_name=activation_name,
        )
        self.predictor = InvariantPredictor(
            inv_dims={m: self.inv_dim for m in self.modality_names},
            output_dim=self.output_dim,
            hidden_dims=predictor_hidden,
            dropout=dropout,
            activation_name=activation_name,
        )

    # ------------------------------------------------------------------ #
    # Core sub-operations
    # ------------------------------------------------------------------ #
    def encode(self, features: Dict[str, Tensor]) -> Dict[str, Dict[str, Tensor]]:
        """Run every unimodal encoder ``g_m`` on a batch of raw features.

        Returns ``{"z_inv": {...}, "z_spu": {...}}``.  Called repeatedly by the
        invariance constraint, which feeds several noise-perturbed copies of
        the same batch through the encoders (Section 4.2).
        """
        outputs = self.encoders(features)
        return {
            "z_inv": {m: inv for m, (inv, _) in outputs.items()},
            "z_spu": {m: spu for m, (_, spu) in outputs.items()},
        }

    def predict(self, z_inv: Dict[str, Tensor]) -> Tensor:
        """Task prediction from the fused invariant representations."""
        return self.predictor(z_inv)

    # ------------------------------------------------------------------ #
    # Full forward
    # ------------------------------------------------------------------ #
    def forward(self, features: Dict[str, Tensor]) -> Dict[str, object]:
        """Full forward pass.

        Parameters
        ----------
        features:
            Mapping ``{modality_name: (N, feature_dim) tensor}``.

        Returns
        -------
        dict with keys
            ``pred``  : ``(N,)`` for regression, ``(N, C)`` for classification
            ``z_inv`` : ``{modality_name: (N, inv_dim)}``
            ``z_spu`` : ``{modality_name: (N, spu_dim)}``
            ``recon`` : ``{modality_name: (N, feature_dim)}``
        """
        disentangled = self.encode(features)
        z_inv, z_spu = disentangled["z_inv"], disentangled["z_spu"]
        pred = self.predict(z_inv)
        if self.task_type == "regression":
            pred = pred.squeeze(-1)
        recon = self.decoders(z_inv, z_spu)
        return {
            "pred": pred,
            "z_inv": z_inv,
            "z_spu": z_spu,
            "recon": recon,
        }

    def extra_repr(self) -> str:
        return (
            f"modalities={self.modality_names}, inv_dim={self.inv_dim}, "
            f"spu_dim={self.spu_dim}, output_dim={self.output_dim}, "
            f"task_type={self.task_type}"
        )


__all__ = ["CmIR"]
