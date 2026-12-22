"""Shared neural building blocks for CmIR.

The blocks are intentionally modality-agnostic: nothing here knows about
text / audio / vision or about any concrete dataset.  Every block only
consumes an ``(N, in_dim)`` tensor of raw unimodal features, as assumed by
Section 4 of the paper (``X_m in R^{1 x d}``).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import torch
from torch import Tensor, nn


def _as_hidden_list(hidden_dims: Union[int, Sequence[int], None]) -> List[int]:
    if hidden_dims is None:
        return []
    if isinstance(hidden_dims, int):
        return [hidden_dims]
    return [int(h) for h in hidden_dims]


def activation(name: str = "gelu") -> nn.Module:
    """Return an activation module by name (``relu`` / ``gelu`` / ``tanh``)."""
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1)
    raise ValueError(f"Unsupported activation: {name}")


def build_mlp(
    in_dim: int,
    out_dim: int,
    hidden_dims: Optional[Union[int, Sequence[int]]] = None,
    activation_name: str = "gelu",
    dropout: float = 0.0,
    use_layer_norm: bool = True,
    out_activation: bool = False,
) -> nn.Sequential:
    """Stack of ``Linear -> [LayerNorm] -> Activation -> [Dropout]`` layers."""
    hidden_dims = _as_hidden_list(hidden_dims)
    layers: List[nn.Module] = []
    prev = in_dim
    for hidden in hidden_dims:
        layers.append(nn.Linear(prev, hidden))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden))
        layers.append(activation(activation_name))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        prev = hidden
    layers.append(nn.Linear(prev, out_dim))
    if out_activation:
        layers.append(activation(activation_name))
    return nn.Sequential(*layers)


class MLP(nn.Module):
    """Thin wrapper around :func:`build_mlp` so the config can be introspected."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: Optional[Union[int, Sequence[int]]] = None,
        activation_name: str = "gelu",
        dropout: float = 0.0,
        use_layer_norm: bool = True,
        out_activation: bool = False,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("in_dim and out_dim must be positive")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.net = build_mlp(
            in_dim=in_dim,
            out_dim=out_dim,
            hidden_dims=hidden_dims,
            activation_name=activation_name,
            dropout=dropout,
            use_layer_norm=use_layer_norm,
            out_activation=out_activation,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Number of parameters, handy for logging model size."""
    return sum(
        p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only)
    )


def freeze(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.requires_grad_(False)
    return module
