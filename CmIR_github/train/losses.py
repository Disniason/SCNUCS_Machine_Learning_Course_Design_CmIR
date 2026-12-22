"""Loss functions of CmIR (paper Section 4, Eq. 1-9).

    L = L_pred + sum_m [ lambda1 * R_inv^(m) + lambda2 * R_dec^(m) + lambda3 * R_rec^(m) ]

* ``L_pred``   Eq. (2)  task loss on the fused invariant representations.
* ``R_inv``    Eq. (3)-(4) invariance constraint over K virtual environments.
* ``R_dec``    Eq. (5)-(6) mutual-information proxy (feature orthogonality).
* ``R_rec``    Eq. (7)-(8) reconstruction of the raw unimodal input.

Every term is written against the *generic* modality dictionary interface
``{modality_name: (N, dim) tensor}`` so nothing here depends on the dataset,
the number of modalities, or the concrete model class (only on its
``modality_names`` / ``encode`` / ``task_type`` attributes).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional

import torch
from torch import Tensor, nn


# --------------------------------------------------------------------------- #
# Task / prediction loss, Eq. (2)
# --------------------------------------------------------------------------- #
def build_task_loss(task_type: str, name: Optional[str] = None) -> nn.Module:
    """Instantiate the task loss used by ``L_pred``.

    ``regression``     -> ``mse`` (default) or ``mae``
    ``classification`` -> ``cross_entropy`` (default, logits) or ``bce``
    """
    task_type = task_type.lower()
    if task_type == "regression":
        name = (name or "mse").lower()
        if name in {"mse", "l2"}:
            return nn.MSELoss()
        if name in {"mae", "l1"}:
            return nn.L1Loss()
        raise ValueError(f"Unsupported regression loss: {name!r}")
    if task_type == "classification":
        name = (name or "cross_entropy").lower()
        if name in {"cross_entropy", "ce", "nll"}:
            return nn.CrossEntropyLoss()
        if name in {"bce", "bce_with_logits", "binary_cross_entropy"}:
            return nn.BCEWithLogitsLoss()
        raise ValueError(f"Unsupported classification loss: {name!r}")
    raise ValueError(f"Unsupported task_type: {task_type!r}")


def _align_targets(pred: Tensor, target: Tensor) -> Tensor:
    """Match ``target`` to the shape of ``pred`` (``(N,)`` vs ``(N, 1)``)."""
    target = target.float() if target.dtype == torch.bool else target
    if pred.dim() == 1 and target.dim() == 2 and target.size(-1) == 1:
        return target.squeeze(-1)
    if pred.dim() == 2 and pred.size(-1) == 1 and target.dim() == 1:
        return target.unsqueeze(-1)
    return target


def prediction_loss(
    pred: Tensor, target: Tensor, criterion: nn.Module, task_type: str
) -> Tensor:
    """``L_pred``: task loss, e.g. MSE for sentiment regression, CE for detection."""
    target = _align_targets(pred, target)
    if task_type.lower() == "classification" and target.dtype.is_floating_point:
        if pred.dim() == 2 and pred.size(-1) == 1:
            target = target.reshape_as(pred)
        else:
            target = target.long()
    return criterion(pred, target)


# --------------------------------------------------------------------------- #
# Virtual environments, Eq. (3)
# --------------------------------------------------------------------------- #
def build_virtual_environments(
    features: Mapping[str, Tensor],
    num_envs: int,
    noise_intensity: float,
) -> List[Dict[str, Tensor]]:
    """Create ``K + 1`` views of the batch via additive Gaussian noise.

    ``X~_m^(e) = X_m + alpha(e) * eps_m``, ``eps_m ~ N(0, Sigma_m)`` with
    ``Sigma_m = I`` and ``alpha(e) = alpha(1) * e`` (paper Section 4.2 /
    Appendix F).  Index ``0`` is the untouched input, so ``K + 1`` variants
    give ``K(K+1)/2`` pairs exactly as in the paper.
    """
    if num_envs < 1:
        raise ValueError("num_envs must be >= 1")
    variants: List[Dict[str, Tensor]] = [{m: x for m, x in features.items()}]
    for e in range(1, num_envs + 1):
        scale = float(noise_intensity) * e
        variants.append(
            {m: x + scale * torch.randn_like(x) for m, x in features.items()}
        )
    return variants


def invariance_constraint(
    model: nn.Module,
    features: Mapping[str, Tensor],
    num_envs: int = 4,
    noise_intensity: float = 0.1,
) -> Dict[str, Tensor]:
    """``R_inv^(m)`` for every modality (Eq. 4).

    The encoder is applied to each of the ``K + 1`` virtual environments and the
    mean L1 distance over all ``K(K+1)/2`` pairs of ``Z_m^inv`` is penalised,
    forcing the invariant representation to be insensitive to environment
    changes.
    """
    variants = build_virtual_environments(features, num_envs, noise_intensity)
    encoded = [model.encode(variant)["z_inv"] for variant in variants]

    per_modality: Dict[str, Tensor] = {}
    for modality in model.modality_names:
        reps = [enc[modality] for enc in encoded]
        pair_losses = []
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                pair_losses.append((reps[i] - reps[j]).abs().mean())
        per_modality[modality] = torch.stack(pair_losses).mean()
    return per_modality


# --------------------------------------------------------------------------- #
# Mutual information proxy, Eq. (5)-(6)
# --------------------------------------------------------------------------- #
def _normalize_features(x: Tensor) -> Tensor:
    """``Nor(x) = (x - mean(x)) / std(x)`` computed per feature over the batch."""
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return (x - mean) / std


def mutual_information_proxy(
    z_inv: Tensor, z_spu: Tensor, alpha: float = 1.0
) -> Tensor:
    """``R_dec^(m)``: Frobenius norm of the (weighted) correlation matrix."""
    if z_inv.size(0) < 2:
        return z_inv.new_zeros(())
    corr = _normalize_features(z_inv) @ _normalize_features(z_spu).transpose(0, 1)
    diag = torch.diagonal(corr)
    diag_part = torch.diag_embed(diag)
    weighted = diag_part + alpha * (corr - diag_part)
    return torch.linalg.matrix_norm(weighted, ord="fro")


# --------------------------------------------------------------------------- #
# Reconstruction, Eq. (8)
# --------------------------------------------------------------------------- #
def reconstruction_constraint(
    features: Mapping[str, Tensor], recon: Mapping[str, Tensor]
) -> Dict[str, Tensor]:
    """``R_rec^(m) = || X_m - r_m(Z_m^inv, Z_m^spu) ||_2^2`` (mean over batch)."""
    return {
        m: torch.mean((features[m] - recon[m]) ** 2) for m in features.keys()
    }


# --------------------------------------------------------------------------- #
# Composite objective, Eq. (9)
# --------------------------------------------------------------------------- #
class CmIRLoss:
    """Composite CmIR objective, callable as ``loss_fn(batch, model_outputs)``.

    This is deliberately **not** an ``nn.Module``: it only references the model
    (needed to re-encode the noise-perturbed virtual environments) and owns no
    parameters, so it can be passed to any trainer as a plain callable.

    Parameters
    ----------
    model:
        Any module exposing ``modality_names``, ``encode`` and ``task_type``
        (i.e. :class:`CmIR` or a drop-in replacement).
    lambda_inv / lambda_dec / lambda_rec:
        ``lambda1 / lambda2 / lambda3`` of Eq. (9).
    num_envs:
        ``K``, the number of virtual environments used by ``R_inv``.
    noise_intensity:
        ``alpha(1)`` in Eq. (3).
    mi_alpha:
        The ``alpha`` weight inside the correlation proxy, Eq. (6).
    task_loss:
        Name of ``L_pred`` (see :func:`build_task_loss`).
    """

    def __init__(
        self,
        model: nn.Module,
        lambda_inv: float = 0.1,
        lambda_dec: float = 0.001,
        lambda_rec: float = 0.05,
        num_envs: int = 4,
        noise_intensity: float = 0.1,
        mi_alpha: float = 1.0,
        task_loss: Optional[str] = None,
        label_key: str = "label",
    ) -> None:
        self.model = model
        self.lambda_inv = float(lambda_inv)
        self.lambda_dec = float(lambda_dec)
        self.lambda_rec = float(lambda_rec)
        self.num_envs = int(num_envs)
        self.noise_intensity = float(noise_intensity)
        self.mi_alpha = float(mi_alpha)
        self.label_key = label_key
        self.task_type = getattr(model, "task_type", "regression")
        self.pred_criterion = build_task_loss(self.task_type, task_loss)

    # -- helpers -------------------------------------------------------- #
    @staticmethod
    def _split_batch(batch: Mapping[str, object], label_key: str):
        """Split a batch into ``{modality: (N, D) tensor}`` and the labels.

        Non-tensor entries (``uid`` and any other dataset metadata) are ignored
        so that datasets may attach arbitrary extra information to a sample.
        """
        features = {
            k: v
            for k, v in batch.items()
            if k != label_key and torch.is_tensor(v)
        }
        return features, batch[label_key]

    # -- main entry ----------------------------------------------------- #
    def __call__(
        self, batch: Mapping[str, object], outputs: Mapping[str, object]
    ) -> Dict[str, Tensor]:
        """Return a dict of scalar losses; ``"loss"`` is the optimised total."""
        features, target = self._split_batch(batch, self.label_key)

        l_pred = prediction_loss(
            outputs["pred"], target, self.pred_criterion, self.task_type
        )

        r_inv = invariance_constraint(
            self.model,
            features,
            num_envs=self.num_envs,
            noise_intensity=self.noise_intensity,
        )
        r_dec = {
            m: mutual_information_proxy(
                outputs["z_inv"][m], outputs["z_spu"][m], alpha=self.mi_alpha
            )
            for m in self.model.modality_names
        }
        r_rec = reconstruction_constraint(features, outputs["recon"])

        modalities = list(self.model.modality_names)
        inv_term = torch.stack([r_inv[m] for m in modalities]).mean()
        dec_term = torch.stack([r_dec[m] for m in modalities]).mean()
        rec_term = torch.stack([r_rec[m] for m in modalities]).mean()

        total = (
            l_pred
            + self.lambda_inv * inv_term
            + self.lambda_dec * dec_term
            + self.lambda_rec * rec_term
        )

        result: Dict[str, Tensor] = {
            "loss": total,
            "pred_loss": l_pred.detach(),
            "inv_loss": inv_term.detach(),
            "mi_loss": dec_term.detach(),
            "rec_loss": rec_term.detach(),
        }
        for m in modalities:
            result[f"inv_loss/{m}"] = r_inv[m].detach()
            result[f"mi_loss/{m}"] = r_dec[m].detach()
            result[f"rec_loss/{m}"] = r_rec[m].detach()
        return result

    def evaluate_batch(
        self, batch: Mapping[str, object], outputs: Mapping[str, object]
    ) -> Dict[str, Tensor]:
        """Evaluation-only loss: only the task term (the regularisers are
        training-only and would require extra forward passes)."""
        _, target = self._split_batch(batch, self.label_key)
        l_pred = prediction_loss(
            outputs["pred"], target, self.pred_criterion, self.task_type
        )
        return {"loss": l_pred, "pred_loss": l_pred.detach()}


__all__ = [
    "build_task_loss",
    "prediction_loss",
    "build_virtual_environments",
    "invariance_constraint",
    "mutual_information_proxy",
    "reconstruction_constraint",
    "CmIRLoss",
]
