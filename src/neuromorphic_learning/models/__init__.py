"""Baseline sequence models (ANN, rate-coded SNN, Spiking SSM)."""

from neuromorphic_learning.models.ann import GRUBaseline, S5Baseline, TransformerBaseline
from neuromorphic_learning.models.base import BaseSequenceModel, ModelOutput
from neuromorphic_learning.models.registry import build_model
from neuromorphic_learning.models.snn import RateCodedSNN
from neuromorphic_learning.models.spiking_ssm import SpikingSSMBaseline

__all__ = [
    "BaseSequenceModel",
    "GRUBaseline",
    "ModelOutput",
    "RateCodedSNN",
    "S5Baseline",
    "SpikingSSMBaseline",
    "TransformerBaseline",
    "build_model",
]
