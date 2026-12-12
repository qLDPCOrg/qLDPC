# SPDX-License-Identifier: Apache-2.0

"""Stim circuits: encoding, memory, noise, benchmarking, certification, and transversal gates.

Functions here that take a code accept only binary codes, and raise an error for other fields.

The top-level modules and subpackages of this package import each other in layers, from shared
foundations to complete workflows: each imports only from itself and from lower layers, which rules
out import cycles between them.  ``_layering_test.py`` lists the layers and checks these imports,
apart from any that are marked as exceptions.
"""

from typing import TYPE_CHECKING

from qldpc import _deprecations

from .benchmarking import (
    get_logical_error_and_discard_rate,
    get_state_prep_diagnostic_circuit,
    get_state_prep_diagnostic_tasks,
)
from .bookkeeping import (
    DetectorRecord,
    MeasurementRecord,
    QubitIDs,
    Record,
    get_unaddressed_measurements,
)
from .certification import (
    BoundedFaultPropagationCertificate,
    BoundedFaultPropagationCounterexample,
    BoundedFaultPropagationViolations,
    certify_bounded_fault_propagation,
    find_bounded_fault_propagation_violations,
    get_fault_distance,
)
from .common import (
    StimCircuitLike,
    StimCircuitProtocol,
    get_pauli_product_measurements,
)
from .encoding import (
    get_encoder_and_decoder,
    get_encoding_circuit,
    get_encoding_tableau,
    get_logical_state_stabilizers,
    get_logical_tableau,
    get_state_stabilizers,
    restrict_tableau,
)
from .memory import (
    AlphaSyndrome,
    EdgeColoring,
    EdgeColoringXZ,
    MemoryExperimentParts,
    SyndromeMeasurementStrategy,
    get_logical_bell_prep,
    get_memory_experiment,
    get_memory_experiment_parts,
    get_observables,
    get_qubit_coordinates,
)
from .noise_model import (
    DEFAULT_IMMUNE_OP_TAG,
    DEFAULT_IMMUNE_QUBIT_TAG,
    AbstractPauliChannel,
    ALAPScheduler,
    ASAPScheduler,
    DepolarizingNoiseModel,
    MinIdleScheduler,
    NoiseModel,
    NoiseRule,
    PauliChannel,
    PauliChannelSequence,
    Schedule,
    Scheduler,
    SI1000NoiseModel,
    TickScheduler,
    as_noiseless_circuit,
)
from .transforms import remap_qubit_target, transpile_to_cz, with_remapped_qubits
from .transversal import (
    get_transversal_automorphism_group,
    get_transversal_circuit,
    get_transversal_circuits,
    get_transversal_ops,
    get_transversal_s,
)

__all__ = [
    "DEFAULT_IMMUNE_OP_TAG",
    "DEFAULT_IMMUNE_QUBIT_TAG",
    "ALAPScheduler",
    "ASAPScheduler",
    "AbstractPauliChannel",
    "AlphaSyndrome",
    "BoundedFaultPropagationCertificate",
    "BoundedFaultPropagationCounterexample",
    "BoundedFaultPropagationViolations",
    "DepolarizingNoiseModel",
    "DetectorRecord",
    "EdgeColoring",
    "EdgeColoringXZ",
    "MeasurementRecord",
    "MemoryExperimentParts",
    "MinIdleScheduler",
    "NoiseModel",
    "NoiseRule",
    "PauliChannel",
    "PauliChannelSequence",
    "QubitIDs",
    "Record",
    "SI1000NoiseModel",
    "Schedule",
    "Scheduler",
    "StimCircuitLike",
    "StimCircuitProtocol",
    "SyndromeMeasurementStrategy",
    "TickScheduler",
    "as_noiseless_circuit",
    "certify_bounded_fault_propagation",
    "find_bounded_fault_propagation_violations",
    "get_encoder_and_decoder",
    "get_encoding_circuit",
    "get_encoding_tableau",
    "get_fault_distance",
    "get_logical_bell_prep",
    "get_logical_error_and_discard_rate",
    "get_logical_state_stabilizers",
    "get_logical_tableau",
    "get_memory_experiment",
    "get_memory_experiment_parts",
    "get_observables",
    "get_pauli_product_measurements",
    "get_qubit_coordinates",
    "get_state_prep_diagnostic_circuit",
    "get_state_prep_diagnostic_tasks",
    "get_state_stabilizers",
    "get_transversal_automorphism_group",
    "get_transversal_circuit",
    "get_transversal_circuits",
    "get_transversal_ops",
    "get_transversal_s",
    "get_unaddressed_measurements",
    "remap_qubit_target",
    "restrict_tableau",
    "transpile_to_cz",
    "with_remapped_qubits",
]

if not TYPE_CHECKING:  # DEPRECATED: see qldpc._deprecations

    def __getattr__(name: str) -> object:
        return _deprecations.get_deprecated_attribute(__name__, name)
