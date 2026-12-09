# SPDX-License-Identifier: Apache-2.0

"""Experimental Stim-circuit tools.

Some subpackages here mirror those of ``qldpc.circuits``, and the tools here may move there once
their API settles.
"""

from . import benchmarking, non_clifford, transforms
from .benchmarking import (
    Consumer,
    ConsumerCalibration,
    ConsumerProfile,
    ResidualWeightHistogram,
    estimate_downstream_fault_weight,
    estimate_residual_weight_histogram,
    get_steane_swap_consumer,
)

__all__ = [
    "Consumer",
    "ConsumerCalibration",
    "ConsumerProfile",
    "ResidualWeightHistogram",
    "benchmarking",
    "estimate_downstream_fault_weight",
    "estimate_residual_weight_histogram",
    "get_steane_swap_consumer",
    "non_clifford",
    "transforms",
]
