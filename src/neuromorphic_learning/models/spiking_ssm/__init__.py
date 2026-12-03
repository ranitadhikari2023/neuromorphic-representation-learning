"""Spiking State Space Model baseline adapters."""

from neuromorphic_learning.models.spiking_ssm.spiking_resets import SpikingSSMResetNeuron
from neuromorphic_learning.models.spiking_ssm.spiking_ssm_adapter import (
    BPTTNeuron,
    S4DKernel,
    SDNNeuron,
    SpikingSSMBaseline,
    SS4DBlock,
)
from neuromorphic_learning.models.spiking_ssm.time_features import (
    LogDeltaTInputProjector,
    LogDtSequenceControl,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import (
    VariableDtSpikingSSM,
    VariableDtSpikingSSMBlock,
)

__all__ = [
    "BPTTNeuron",
    "LogDeltaTInputProjector",
    "LogDtSequenceControl",
    "S4DKernel",
    "SDNNeuron",
    "SS4DBlock",
    "SpikingSSMBaseline",
    "SpikingSSMResetNeuron",
    "VariableDtSpikingSSM",
    "VariableDtSpikingSSMBlock",
]
