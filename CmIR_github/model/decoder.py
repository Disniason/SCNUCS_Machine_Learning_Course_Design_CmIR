"""Unimodal reconstruction decoder ``r_m: (Z_m^inv, Z_m^spu) -> X_m``.

Eq. (7) of the paper.  Reconstruction is what prevents the disentanglement
from collapsing into a degenerate split (Theorem 2, item 1).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import torch
from torch import Tensor, nn

from .components import MLP


class ReconstructionDecoder(nn.Module):
    """MLP that rebuilds the raw unimodal feature from its two components."""

    def __init__(
        self,
        out_dim: int,
        inv_dim: int,
        spu_dim: int,
        hidden_dims: Optional[Union[int, Sequence[int]]] = 256,
        dropout: float = 0.0,
        activation_name: str = "gelu",
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.net = MLP(
            in_dim=inv_dim + spu_dim,
            out_dim=out_dim,
            hidden_dims=hidden_dims,
            activation_name=activation_name,
            dropout=dropout,
            use_layer_norm=True,
        )

    def forward(self, z_inv: Tensor, z_spu: Tensor) -> Tensor:
        return self.net(torch.cat([z_inv, z_spu], dim=-1))


class ModalityDecoders(nn.Module):
    """One :class:`ReconstructionDecoder` per modality."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        inv_dim: int,
        spu_dim: int,
        hidden_dims: Optional[Union[int, Sequence[int]]] = 256,
        dropout: float = 0.0,
        activation_name: str = "gelu",
    ) -> None:
        super().__init__()
        self.modality_names = list(modality_dims.keys())
        self.decoders = nn.ModuleDict(
            {
                name: ReconstructionDecoder(
                    out_dim=int(dim),
                    inv_dim=inv_dim,
                    spu_dim=spu_dim,
                    hidden_dims=hidden_dims,
                    dropout=dropout,
                    activation_name=activation_name,
                )
                for name, dim in modality_dims.items()
            }
        )

    def forward(
        self, z_inv: Dict[str, Tensor], z_spu: Dict[str, Tensor]
    ) -> Dict[str, Tensor]:
        return {
            m: self.decoders[m](z_inv[m], z_spu[m]) for m in self.modality_names
        }
