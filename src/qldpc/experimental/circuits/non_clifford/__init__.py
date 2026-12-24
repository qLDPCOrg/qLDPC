# SPDX-License-Identifier: Apache-2.0

"""Error propagation, output codes, and bounded fault propagation in Clifford+T circuits.

A Pauli error that occurs in a Clifford+T circuit propagates to the end of the circuit as a
``qldpc.experimental.objects.RotatedPauliString``: a Pauli string followed by π/2 and π/4 Pauli
rotations.  Circuits are ``stim.Circuit`` objects in which T gates are encoded as described in the
docstring of ``RotatedPauliString``, following tsim.

``get_circuit_error_propagation_table`` builds a ``CircuitErrorPropagationTable`` for a noisy
Clifford+T circuit.  A circuit error is a nonidentity outcome that occurs with positive probability
in a noise channel.  For each circuit error, the table records the commutation bits that determine
how it propagates to the end of the circuit.  The table also groups interchangeable errors and
gives their output signatures, which determine the state that a fault leaves.

``get_output_code`` takes such a table and finds the code of the noiseless output of the circuit,
if the end-frame axes of the circuit commute.  These are the axes of its T gates, pushed to the end
of the circuit.  It finds the stabilizer group of the output, with signs, and the noiseless values
of the detectors, which must be deterministic.  On the data qubits, the qubits that hold the
prepared state, it finds the stabilizer group of that state, with signs, and a logical basis of its
code.  It uses linear algebra over GF(2) on Pauli strings, with no state vector.

``certify_bounded_fault_propagation`` checks whether every accepted fault up to a given weight
leaves a residual error on the prepared state no heavier than the fault itself.  A fault's weight
is the number of circuit errors it contains.  The result is an exact decision, reported in a
``BoundedFaultPropagationCertificate`` that locates any counterexamples in the input circuit.
The module ``fault_analysis`` defines the syndrome sectors that counterexamples reach and the
exceptions that fault analysis can raise.  The certifier can also raise the exceptions of
``get_output_code``.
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
