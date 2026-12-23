# SPDX-License-Identifier: Apache-2.0

"""Unit tests for qubit_remapping.py."""

from __future__ import annotations

import re

import pytest
import stim

from qldpc import circuits
from qldpc.circuits.conftest import StimCircuitWrapper


def test_qubit_remap() -> None:
    """Relabel qubits by a three-cycle, including inside a repeat block."""
    qubit_map = [1, 2, 0]
    circuit = stim.Circuit("""
        H 0
        CX 0 1
        REPEAT[loop] 2 {
            S[phase] 2
            CX 1 2
        }
    """)
    circuit_a = circuits.with_remapped_qubits(circuit, qubit_map)
    assert circuit == circuits.with_remapped_qubits(circuit_a, qubit_map, inverse=True)

    # Move the states from qubits 1, 2, 0 to 0, 1, 2 before the circuit, then move them back.
    swaps = stim.Circuit("SWAP 0 1 1 2")
    circuit_b = swaps + circuit + swaps.inverse()
    assert circuit_a.to_tableau() == circuit_b.to_tableau()

    # cover an edge case
    circuit_a = circuits.with_remapped_qubits(stim.Circuit("MPP X1*!Y2 \n M !4"), {2: 3})
    circuit_b = stim.Circuit("MPP X1*!Y3 \n M !4")
    assert circuit_a == circuit_b

    # a stim-wrapping circuit input is remapped and returned as the same wrapping type
    wrapped_remapped = circuits.with_remapped_qubits(StimCircuitWrapper(circuit), qubit_map)
    assert isinstance(wrapped_remapped, StimCircuitWrapper)
    assert wrapped_remapped.stim_circuit == circuits.with_remapped_qubits(circuit, qubit_map)


def test_qubit_remap_edge_cases() -> None:
    """MPAD padding bits are not qubits, and qubit maps must be injective."""

    mpad = stim.Circuit("MPAD 1 0")
    assert circuits.with_remapped_qubits(mpad, [1, 0]) == mpad
    with pytest.raises(ValueError, match="injective"):
        circuits.with_remapped_qubits(stim.Circuit("H 0 1"), [0, 0])

    # an invalid qubit index raises the error of remap_qubit_target
    for qubit in [-1, 2**40]:
        with pytest.raises(ValueError) as error:
            circuits.remap_qubit_target(stim.GateTarget(0), {0: qubit})
        with pytest.raises(ValueError, match=re.escape(str(error.value))):
            circuits.with_remapped_qubits(stim.Circuit("H 0"), {0: qubit})


def test_remap_qubit_target() -> None:
    """Remap the qubit of a target, and keep targets on unmapped qubits or without qubits."""
    qubit_map = {0: 3}
    assert circuits.remap_qubit_target(stim.GateTarget(0), qubit_map) == stim.GateTarget(3)
    assert circuits.remap_qubit_target(stim.target_x(0), qubit_map) == stim.target_x(3)
    for target in [stim.GateTarget(1), stim.target_rec(-1)]:
        assert circuits.remap_qubit_target(target, qubit_map) == target
