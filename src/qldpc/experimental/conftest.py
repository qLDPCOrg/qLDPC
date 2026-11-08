# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for tests of experimental tools: dense unitaries and states of circuits.

The dense matrices and state vectors here cost memory and time exponential in the number of qubits,
so tests use them only on a few qubits, to check the scalable methods of qLDPC.  These helpers share
no code with the methods that they check, and parse π/4 rotations, encoded as described in the
docstring of ``RotatedPauliString``, independently.  As in ``qldpc.experimental.objects.conftest``,
matrices act on qubits in big-endian order.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import stim

from qldpc.experimental.objects.conftest import get_pauli_matrix, get_rotation_matrix

# The real and imaginary parts of the entries of the matrices of one- and two-qubit Clifford gates.
_EXACT_PARTS = np.array([-1, -(2**-0.5), -0.5, 0, 0.5, 2**-0.5, 1])
# Instructions with no action on the state.
_ANNOTATIONS = frozenset({"TICK", "QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "MPAD"})


def get_circuit_unitary(circuit: stim.Circuit, num_qubits: int) -> npt.NDArray[np.complex128]:
    """The unitary matrix of a Clifford+T circuit, up to a global phase.

    Annotations such as ``TICK`` and ``DETECTOR`` are ignored, and other non-unitary instructions
    are rejected.  Stim provides the matrices of Clifford gates in single precision, with errors of
    about ``1e-7``.
    """
    unitary = np.eye(2**num_qubits, dtype=np.complex128)
    for instruction in circuit.flattened():
        if instruction.name in _ANNOTATIONS:
            continue
        unitary = _get_instruction_unitary(instruction, num_qubits) @ unitary
    return unitary


def get_circuit_state(circuit: stim.Circuit, num_qubits: int) -> npt.NDArray[np.complex128]:
    """The state vector ``U|0...0>`` of a Clifford+T circuit with unitary ``U``, up to a phase.

    The circuit is read as in ``get_circuit_unitary``, but gates act on a state vector, at a cost of
    about ``2^n`` per gate.  Stim gives the matrices of Clifford gates in single precision, so their
    entries are snapped to the nearest of the exact values in ``_EXACT_PARTS``, and the state is
    exact up to double-precision rounding, as tests of stabilizers and expectation values of ±1
    need.
    """
    state = np.zeros(2**num_qubits, dtype=np.complex128)
    state[0] = 1
    for instruction in circuit.flattened():
        if instruction.name in _ANNOTATIONS:
            continue
        if not stim.gate_data(instruction.name).is_unitary:
            raise ValueError(f"Instruction is not unitary: {instruction}")  # pragma: no cover
        is_t_gate = has_t_tag(instruction)
        if is_t_gate or instruction.name in ("SPP", "SPP_DAG"):
            angle = np.pi / 4 if is_t_gate else np.pi / 2
            for axis in get_rotation_axes(instruction):
                state = apply_rotation(state, axis, angle)
            continue
        gate = _get_exact_gate_matrix(instruction.name)
        for group in instruction.target_groups():
            state = _apply_local(state, gate, [target.value for target in group])
    return state


def has_t_tag(instruction: stim.CircuitInstruction) -> bool:
    """Whether an instruction is tagged as π/4 rotations, with the tag ``T`` or ``T:<label>``."""
    return instruction.tag == "T" or instruction.tag.startswith("T:")


def get_rotation_axes(instruction: stim.CircuitInstruction) -> list[stim.PauliString]:
    """The signed Hermitian axes of the Pauli rotations of an instruction, in order.

    The instruction is ``S``, ``S_DAG``, ``SPP``, or ``SPP_DAG``, whose rotations are π/2 or, with a
    T tag, π/4 rotations; ``S`` and ``S_DAG`` rotate about ``Z`` on each target.
    """
    sign = -1 if instruction.name.endswith("_DAG") else 1
    if instruction.name in ("S", "S_DAG"):
        return [
            sign * stim.PauliString({target.value: "Z"}) for target in instruction.targets_copy()
        ]
    if instruction.name not in ("SPP", "SPP_DAG"):
        raise ValueError(f"Instruction is not a Pauli rotation: {instruction}")  # pragma: no cover
    axes = []
    for group in instruction.target_groups():
        axis = stim.PauliString({target.value: target.pauli_type for target in group})
        inversions = sum(target.is_inverted_result_target for target in group)
        axes.append((-1) ** inversions * sign * axis)
    return axes


def apply_pauli(
    state: npt.NDArray[np.complex128], string: stim.PauliString
) -> npt.NDArray[np.complex128]:
    """Apply a Pauli string, including its sign, to a state vector."""
    state = complex(string.sign) * state
    for qubit in string.pauli_indices():
        matrix = get_pauli_matrix(stim.PauliString("_XYZ"[string[qubit]]), 1)
        state = _apply_local(state, matrix, [qubit])
    return state


def apply_rotation(
    state: npt.NDArray[np.complex128], axis: stim.PauliString, angle: float
) -> npt.NDArray[np.complex128]:
    """Apply the rotation ``exp(-i angle axis/2)`` about a Hermitian Pauli ``axis`` to a state."""
    return np.cos(angle / 2) * state - 1j * np.sin(angle / 2) * apply_pauli(state, axis)


def _get_instruction_unitary(
    instruction: stim.CircuitInstruction, num_qubits: int
) -> npt.NDArray[np.complex128]:
    """The unitary matrix of an instruction, which may be a π/4 rotation, up to a global phase."""
    # a T-tagged instruction applies the π/4 rotations about its axes in order
    if has_t_tag(instruction):
        unitary = np.eye(2**num_qubits, dtype=np.complex128)
        for axis in get_rotation_axes(instruction):
            unitary = get_rotation_matrix(axis, np.pi / 4, num_qubits) @ unitary
        return unitary

    # pad the gate to num_qubits qubits, and take its big-endian matrix, which orders qubits as
    # get_pauli_matrix does
    padded_circuit = stim.Circuit()
    padded_circuit.append(instruction)
    padded_circuit.append("I", [num_qubits - 1])
    tableau = padded_circuit.to_tableau()
    return np.asarray(tableau.to_unitary_matrix(endian="big"), dtype=np.complex128)


def _get_exact_gate_matrix(name: str) -> npt.NDArray[np.complex128]:
    """The matrix of a one- or two-qubit Clifford gate of stim, with exact entries."""
    matrix = np.asarray(
        stim.Tableau.from_named_gate(name).to_unitary_matrix(endian="big"), dtype=np.complex128
    )
    real, imag = (
        _EXACT_PARTS[np.abs(part[..., None] - _EXACT_PARTS).argmin(-1)]
        for part in (matrix.real, matrix.imag)
    )
    return real + 1j * imag


def _apply_local(
    state: npt.NDArray[np.complex128], matrix: npt.ArrayLike, qubits: list[int]
) -> npt.NDArray[np.complex128]:
    """Apply a matrix on a few qubits to a state vector."""
    num_qubits = len(state).bit_length() - 1
    tensor = np.moveaxis(state.reshape((2,) * num_qubits), qubits, range(len(qubits)))
    shape = tensor.shape
    tensor = (np.asarray(matrix) @ tensor.reshape(2 ** len(qubits), -1)).reshape(shape)
    return np.moveaxis(tensor, range(len(qubits)), qubits).reshape(-1)
