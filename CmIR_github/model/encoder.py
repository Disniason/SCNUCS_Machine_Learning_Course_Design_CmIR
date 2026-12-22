"""Disentangling unimodal encoder ``g_m: X_m -> (Z_m^inv, Z_m^spu)``.

Eq. (1) of the paper.  The encoder is a plain MLP with two output heads, so it
works for features and for pooled sequence features alike.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

from torch import Tensor, nn

from .components import MLP


class DisentangledEncoder(nn.Module):
    """Map one modality into an invariant and a spurious sub-space.

    Parameters
    ----------
    in_dim:
        Dimensionality of the raw unimodal feature ``X_m``.
    inv_dim:
        Dimensionality of ``Z_m^inv`` (the shared dimensionality ``d``).
    spu_dim:
        Dimensionality of ``Z_m^spu``; defaults to ``inv_dim``.
    hidden_dims:
        Hidden width(s) of the shared trunk (``d'`` in Figure 7).
    shared_trunk:
        If ``True`` a single trunk is shared by both heads (cheaper, used by
        default).  If ``False`` each head owns its own trunk.
    """

    def __init__(
        self,
        in_dim: int,
        inv_dim: int,
        spu_dim: Optional[int] = None,
        hidden_dims: Optional[Union[int, Sequence[int]]] = 256,
        dropout: float = 0.1,
        activation_name: str = "gelu",
        shared_trunk: bool = True,
    ) -> None:
        super().__init__()
        spu_dim = inv_dim if spu_dim is None else spu_dim
        self.in_dim = in_dim
        self.inv_dim = inv_dim
        self.spu_dim = spu_dim

        head_hidden = list(hidden_dims) if not isinstance(hidden_dims, int) else [hidden_dims]
        if shared_trunk:
            self.trunk: Optional[nn.Module] = MLP(
                in_dim=in_dim,
                out_dim=head_hidden[-1] if head_hidden else inv_dim,
                hidden_dims=head_hidden[:-1] if head_hidden else None,
                activation_name=activation_name,
                dropout=dropout,
                use_layer_norm=True,
                out_activation=True,
            )
            head_in = head_hidden[-1] if head_hidden else inv_dim
            self.inv_head = nn.Linear(head_in, inv_dim)
            self.spu_head = nn.Linear(head_in, spu_dim)
        else:
            self.trunk = None
            self.inv_head = MLP(
                in_dim, inv_dim, head_hidden, activation_name, dropout, True
            )
            self.spu_head = MLP(
                in_dim, spu_dim, head_hidden, activation_name, dropout, True
            )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Return ``(z_inv, z_spu)`` for a batch of unimodal features."""
        h = self.trunk(x) if self.trunk is not None else x
        return self.inv_head(h), self.spu_head(h)


class ModalityEncoders(nn.Module):
    """One :class:`DisentangledEncoder` per modality, keyed by modality name."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        inv_dim: int,
        spu_dim: Optional[int] = None,
        hidden_dims: Optional[Union[int, Sequence[int]]] = 256,
        dropout: float = 0.1,
        activation_name: str = "gelu",
        shared_trunk: bool = True,
    ) -> None:
        super().__init__()
        if not modality_dims:
            raise ValueError("modality_dims must not be empty")
        self.modality_names = list(modality_dims.keys())
        self.encoders = nn.ModuleDict(
            {
                name: DisentangledEncoder(
                    in_dim=int(dim),
                    inv_dim=inv_dim,
                    spu_dim=spu_dim,
                    hidden_dims=hidden_dims,
                    dropout=dropout,
                    activation_name=activation_name,
                    shared_trunk=shared_trunk,
                )
                for name, dim in modality_dims.items()
            }
        )

    def forward(self, features: Dict[str, Tensor]) -> Dict[str, Tuple[Tensor, Tensor]]:
        missing = [m for m in self.modality_names if m not in features]
        if missing:
            raise KeyError(f"Missing modality inputs: {missing}")
        return {m: self.encoders[m](features[m]) for m in self.modality_names}
