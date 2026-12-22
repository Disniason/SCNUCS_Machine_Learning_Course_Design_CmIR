"""CmIR model package: dataset-agnostic causal multimodal sentiment model."""

from .cmir import CmIR
from .components import MLP, build_mlp, count_parameters
from .decoder import ModalityDecoders, ReconstructionDecoder
from .encoder import DisentangledEncoder, ModalityEncoders
from .factory import MODEL_REGISTRY, build_model, describe_model
from .predictor import InvariantPredictor

__all__ = [
    "CmIR",
    "MLP",
    "build_mlp",
    "count_parameters",
    "DisentangledEncoder",
    "ModalityEncoders",
    "ReconstructionDecoder",
    "ModalityDecoders",
    "InvariantPredictor",
    "MODEL_REGISTRY",
    "build_model",
    "describe_model",
]
