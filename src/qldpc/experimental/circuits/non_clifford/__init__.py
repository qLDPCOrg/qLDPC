# SPDX-License-Identifier: Apache-2.0

"""Error propagation through Clifford+T circuits.

A Pauli error that occurs in a Clifford+T circuit propagates to the end of the circuit as a
``qldpc.experimental.objects.RotatedPauliString``: a Pauli string followed by π/2 and π/4 Pauli
rotations.  Circuits are ``stim.Circuit`` objects in which T gates are encoded as described in the
docstring of ``RotatedPauliString``, following tsim.

``get_circuit_error_propagation_table`` computes a ``CircuitErrorPropagationTable`` of a noisy
Clifford+T circuit: the commutation bits that determine how its circuit errors, the non-identity
outcomes of its noise channels, propagate to the end of the circuit, for all circuit errors at once
rather than one at a time.  The table also groups interchangeable circuit errors.

``get_output_code`` finds the stabilizer code, with signs, that holds the noiseless output of such a
circuit, and the stabilizer group of the output, with linear algebra over GF(2) on Pauli strings and
no state vector, when the end-frame axes commute; the logical state stays implicit.  A
``MinimumWeightTable`` holds corrections of minimum weight for the syndromes of that code, up to a
maximum weight, and checks that no syndrome has two logical classes within that weight.
"""

from .circuit_error_propagation import (
    CircuitErrorPropagationTable,
    get_circuit_error_propagation_table,
)
from .output_code import MinimumWeightTable, OutputCode, OutputCodeError, get_output_code

__all__ = [
    "CircuitErrorPropagationTable",
    "MinimumWeightTable",
    "OutputCode",
    "OutputCodeError",
    "get_circuit_error_propagation_table",
    "get_output_code",
]
