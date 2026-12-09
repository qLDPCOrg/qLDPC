# SPDX-License-Identifier: Apache-2.0

"""Error propagation through Clifford+T circuits.

A Pauli error that occurs in a Clifford+T circuit propagates to the end of the circuit as a
``qldpc.experimental.objects.RotatedPauliString``: a Pauli string followed by π/2 and π/4 Pauli
rotations.  Circuits are ``stim.Circuit`` objects in which T gates are encoded as described in the
docstring of ``RotatedPauliString``, following tsim.

``get_circuit_error_propagation_table`` computes a ``CircuitErrorPropagationTable`` of a noisy
Clifford+T circuit: the commutation bits that determine how its circuit errors, the non-identity
outcomes of its noise channels, propagate to the end of the circuit, for all circuit errors at once.
The table also groups interchangeable circuit errors.

``get_output_code`` takes such a table and, if the end-frame axes of the circuit (the axes of its T
gates, pushed to the end of the circuit) commute, finds the stabilizer groups of the noiseless
output and of the prepared state on the data qubits, with signs, and a logical basis of the code of
the prepared state.  It uses linear algebra over GF(2) on Pauli strings, with no state vector.
"""

from .circuit_error_propagation import (
    CircuitErrorPropagationTable,
    get_circuit_error_propagation_table,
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
    "CircuitErrorPropagationTable",
    "NoncommutingAxesError",
    "NondeterministicDetectorError",
    "NondeterministicQubitError",
    "OutputCode",
    "OutputCodeError",
    "get_circuit_error_propagation_table",
    "get_output_code",
]
