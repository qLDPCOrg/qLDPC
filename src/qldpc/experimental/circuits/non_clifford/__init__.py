# SPDX-License-Identifier: Apache-2.0

"""Error propagation, output codes, and bounded fault propagation in Clifford+T circuits.

A Pauli error that occurs in a Clifford+T circuit propagates to the end of the circuit as a
``qldpc.experimental.objects.RotatedPauliString``: a Pauli string followed by π/2 and π/4 Pauli
rotations.  Circuits are ``stim.Circuit`` objects in which T gates are encoded as described in the
docstring of ``RotatedPauliString``, following tsim.

``get_circuit_error_propagation_table`` computes a ``CircuitErrorPropagationTable`` of a noisy
Clifford+T circuit: the commutation bits that determine how its circuit errors, the non-identity
outcomes of its noise channels, propagate to the end of the circuit, for all circuit errors at once.
The table also groups interchangeable circuit errors, and gives output signatures, which determine
the states that faults leave.

``get_output_code`` takes such a table and finds the code of the noiseless output of the circuit,
if the end-frame axes of the circuit commute.  These are the axes of its T gates, pushed to the end
of the circuit.  It finds the stabilizer group of the output, with signs, and the noiseless values
of the detectors, which must be deterministic.  On the data qubits, the qubits that hold the
prepared state, it finds the stabilizer group of that state, with signs, and a logical basis of its
code.  It uses linear algebra over GF(2) on Pauli strings, with no state vector.

``certify_bounded_fault_propagation`` decides exactly whether every accepted fault of such a
circuit, up to a given number of circuit errors, leaves an error on the prepared state whose
residual weight is at most the number of circuit errors in the fault.  It returns a
``BoundedFaultPropagationCertificate``, with counterexamples located in the input circuit.  The
module ``fault_analysis`` defines the syndrome sectors of these counterexamples and the errors of
the analysis of faults; the certifier also raises the errors of ``get_output_code``.

Contributors: see
https://github.com/qLDPCOrg/qLDPC/blob/main/src/qldpc/experimental/circuits/\
non_clifford/certification.md,
which proves that ``certify_bounded_fault_propagation`` is exact.
"""

from .circuit_error_propagation import (
    CircuitErrorPropagationTable,
    get_circuit_error_propagation_table,
)
from .fault_analysis import (
    FaultAnalysisError,
    FaultEnumerationLimitError,
    MaxWeightTooLargeError,
    NonCssCodeError,
    SyndromeSector,
    TooManyBranchesError,
)
from .fault_propagation import (
    BoundedFaultPropagationCertificate,
    BoundedFaultPropagationCounterexample,
    certify_bounded_fault_propagation,
)
from .output_code import (
    NoncommutingAxesError,
    NondeterministicDetectorError,
    NondeterministicQubitError,
    OutputCode,
    OutputCodeError,
    get_output_code,
)

__all__ = [
    "BoundedFaultPropagationCertificate",
    "BoundedFaultPropagationCounterexample",
    "CircuitErrorPropagationTable",
    "FaultAnalysisError",
    "FaultEnumerationLimitError",
    "MaxWeightTooLargeError",
    "NonCssCodeError",
    "NoncommutingAxesError",
    "NondeterministicDetectorError",
    "NondeterministicQubitError",
    "OutputCode",
    "OutputCodeError",
    "SyndromeSector",
    "TooManyBranchesError",
    "certify_bounded_fault_propagation",
    "get_circuit_error_propagation_table",
    "get_output_code",
]
