"""Prediction head ``h`` operating on the fused invariant representations.

The paper performs prediction on ``{Z_m^inv}_{m=1..M}`` only
(Eq. (2), Section 4.1: "concatenation + a few MLP layers"), which is exactly
what makes the prediction robust to distribution shift (Theorem 3).
"""

from __future__ import annotations

from typing import Dict, Sequence, Union

import torch
from torch import Tensor, nn

from .components import MLP


class InvariantPredictor(nn.Module):
    """Concatenate invariant components, then MLP to the task output.

    Parameters
    ----------
    inv_dims:
        ``{modality_name: inv_dim}`` – the width of every ``Z_m^inv``.
    output_dim:
        ``1`` for regression, ``num_classes`` for (multi-class) classification.
    """

    def __init__(
        self,
        inv_dims: Dict[str, int],
        output_dim: int,
        hidden_dims: Union[int, Sequence[int], None] = 256,
        dropout: float = 0.1,
        activation_name: str = "gelu",
    ) -> None:
        super().__init__()
        self.modality_names = list(inv_dims.keys())
        self.output_dim = output_dim
        self.net = MLP(
            in_dim=sum(int(d) for d in inv_dims.values()),
            out_dim=output_dim,
            hidden_dims=hidden_dims,
            activation_name=activation_name,
            dropout=dropout,
            use_layer_norm=True,
        )

    def forward(self, z_inv: Dict[str, Tensor]) -> Tensor:
        return self.net(torch.cat([z_inv[m] for m in self.modality_names], dim=-1))
