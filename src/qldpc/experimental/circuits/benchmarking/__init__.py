# SPDX-License-Identifier: Apache-2.0

"""Acceptance probabilities and residual error weights of noisy state-preparation circuits.

``evaluate_preparation`` computes the exact probability that a run of a small noisy Clifford
or Clifford+T circuit passes post-selection.
``evaluate_steane_swap`` computes or bounds the probability of a decoded memory error in a
five-step Steane-swap window given that the circuit supplying logical zero passes post-selection.
``evaluate_t_injection`` scores the accepted physical resource in a data-controlled T injection
with an encoded Bell input.

``estimate_residual_weight_histogram`` estimates, over the shots of a noisy state-preparation
circuit that pass post-selection, the probability distribution of the residual weight of the fault
that occurs in a shot.  The residual weight needs no decoder, and it accounts for Pauli errors that
a chosen logical readout cannot detect.  A ``ConsumerProfile`` says how the circuits that consume
the prepared state respond to each residual weight, and
``ResidualWeightHistogram.get_excess_failure_probability`` combines the two into a single figure of
merit.  ``estimate_downstream_fault_weight`` estimates the expected fault weight of a consumer from
the noise of a circuit.  A ``ConsumerCalibration`` scores preparation circuits with excess-failure
tables for X-type and Z-type errors.  ``Consumer.calibrate`` estimates these tables for a simulated
``Consumer``, such as the consumer of Steane error-correction steps that
``get_steane_swap_consumer`` builds.  The consumer-calibration guide,
https://github.com/qLDPCOrg/qLDPC/blob/main/src/qldpc/experimental/circuits/benchmarking/consumer_calibration.md,
describes the model and its approximations.
"""

from .acceptance import evaluate_preparation
from .consumer_profiles import ConsumerProfile, estimate_downstream_fault_weight
from .consumers import Consumer, ConsumerCalibration, get_steane_swap_consumer
from .residual_weights import ResidualWeightHistogram, estimate_residual_weight_histogram
from .steane_swap import evaluate_steane_swap
from .t_injection import evaluate_t_injection

__all__ = [
    "Consumer",
    "ConsumerCalibration",
    "ConsumerProfile",
    "ResidualWeightHistogram",
    "estimate_downstream_fault_weight",
    "estimate_residual_weight_histogram",
    "evaluate_preparation",
    "evaluate_steane_swap",
    "evaluate_t_injection",
    "get_steane_swap_consumer",
]
