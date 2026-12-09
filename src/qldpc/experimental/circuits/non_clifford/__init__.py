# SPDX-License-Identifier: Apache-2.0

"""Error propagation through Clifford+T circuits.

A Pauli error that occurs in a Clifford+T circuit propagates to the end of the circuit as a
``qldpc.experimental.objects.RotatedPauliString``: a Pauli string followed by π/2 and π/4 Pauli
rotations.  Circuits are ``stim.Circuit`` objects in which T gates are encoded as described in the
docstring of ``RotatedPauliString``, following tsim.

``get_circuit_error_propagation_table`` computes a ``CircuitErrorPropagationTable`` of a noisy
Clifford+T circuit: the commutation bits that determine how its circuit errors, the non-identity
outcomes of its noise channels, propagate to the end of the circuit, for all circuit errors at once.
The table also groups interchangeable circuit errors, and gives output signatures, which determine
the states that faults leave.
"""

from .circuit_error_propagation import (
    CircuitErrorPropagationTable,
    get_circuit_error_propagation_table,
)

__all__ = [
    "CircuitErrorPropagationTable",
    "get_circuit_error_propagation_table",
]
