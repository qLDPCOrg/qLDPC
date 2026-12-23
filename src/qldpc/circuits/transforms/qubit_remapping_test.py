# SPDX-License-Identifier: Apache-2.0

"""Unit tests for qubit_remapping.py."""

from __future__ import annotations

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

    # Preserve inversions on both Pauli and measurement targets.
    circuit_a = circuits.with_remapped_qubits(stim.Circuit("MPP X1*!Y2 \n M !4"), {2: 3})
    circuit_b = stim.Circuit("MPP X1*!Y3 \n M !4")
    assert circuit_a == circuit_b

    # a stim-wrapping circuit input is remapped and returned as the same wrapping type
    wrapped_remapped = circuits.with_remapped_qubits(StimCircuitWrapper(circuit), qubit_map)
    assert isinstance(wrapped_remapped, StimCircuitWrapper)
    assert wrapped_remapped.stim_circuit == circuits.with_remapped_qubits(circuit, qubit_map)


def test_partial_map_round_trip() -> None:
    """A partial map can move qubits into unused positions and leave other qubits in place."""
    circuit = stim.Circuit("MPAD 1\nCX rec[-1] 0\nREPEAT[tag] 2 {\n MPP !X0*Z3\n}")
    moved = circuits.with_remapped_qubits(circuit, [1])
    assert moved == stim.Circuit("MPAD 1\nCX rec[-1] 1\nREPEAT[tag] 2 {\n MPP !X1*Z3\n}")
    assert circuits.with_remapped_qubits(moved, [1], inverse=True) == circuit


def test_remapping_preserves_instruction_boundaries() -> None:
    """Slicing can leave two adjacent H instructions that would otherwise fuse on append."""
    circuit = stim.Circuit("H 0\nTICK\nH 1")[::2]
    moved = circuits.with_remapped_qubits(circuit, {0: 2})
    assert circuits.with_remapped_qubits(moved, {0: 2}, inverse=True) == circuit


def test_partial_map_reserves_destinations() -> None:
    """Leaving a destination in place would send it to the wrong qubit on the return trip."""
    # Qubit 1 is reserved even if the circuit never uses qubit 0.
    for text in ("H 0 1", "H 1", "QUBIT_COORDS(2) 1", "REPEAT 2 {\n MPP X1*Z2\n}"):
        with pytest.raises(ValueError, match=r"\b1\b.*\b0\b"):
            circuits.with_remapped_qubits(stim.Circuit(text), {0: 1})
    with pytest.raises(ValueError, match=r"\b0\b.*\b1\b"):
        circuits.with_remapped_qubits(stim.Circuit("H 0"), {0: 1}, inverse=True)


def test_qubit_remap_edge_cases() -> None:
    """MPAD padding bits are not qubits, and qubit maps must be injective."""

    mpad = stim.Circuit("MPAD 1 0")
    assert circuits.with_remapped_qubits(mpad, [1, 0]) == mpad
    with pytest.raises(ValueError, match=r"\b0\b.*\b2\b.*\b1\b"):
        circuits.with_remapped_qubits(stim.Circuit("H 0 2"), {0: 1, 2: 1})

    # Stim keeps qubit indices in 24 bits.  Both entry points reject invalid indices.
    last = 2**24 - 1
    assert circuits.with_remapped_qubits(stim.Circuit("M 0"), [last]) == stim.Circuit(f"M {last}")
    for qubit in [-1, 2**24, 2**40]:
        with pytest.raises(ValueError):
            circuits.remap_qubit_target(stim.GateTarget(0), {0: qubit})
        with pytest.raises(ValueError):
            circuits.with_remapped_qubits(stim.Circuit("H 0"), {0: qubit})

    # Stim interprets bit 31 of a raw target as measurement inversion, not a qubit index.
    with pytest.raises(ValueError):
        circuits.with_remapped_qubits(stim.Circuit("M 0"), {0: 2**31})


def test_remap_qubit_target() -> None:
    """Remap the qubit of a target, and keep targets on unmapped qubits or without qubits."""
    qubit_map = {0: 3}
    assert circuits.remap_qubit_target(stim.GateTarget(0), qubit_map) == stim.GateTarget(3)
    assert circuits.remap_qubit_target(stim.target_x(0), qubit_map) == stim.target_x(3)
    for target in [stim.GateTarget(1), stim.target_rec(-1)]:
        assert circuits.remap_qubit_target(target, qubit_map) == target
