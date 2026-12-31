# SPDX-License-Identifier: Apache-2.0

"""Tests for the code of the output, against state vectors and brute force on small circuits."""

from __future__ import annotations

import itertools

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc.circuits import get_encoding_circuit
from qldpc.codes import QuditCode, SteaneCode
from qldpc.experimental.circuits.non_clifford import (
    NoncommutingAxesError,
    NondeterministicDetectorError,
    NondeterministicQubitError,
    OutputCode,
    OutputCodeError,
    get_circuit_error_propagation_table,
    get_output_code,
)
from qldpc.experimental.circuits.non_clifford.conftest import embed, get_random_commuting_circuit
from qldpc.experimental.circuits.non_clifford.output_code import _PauliGroup
from qldpc.experimental.conftest import get_circuit_state
from qldpc.experimental.objects.conftest import get_pauli_matrix

####################################################################################################
# helpers


def get_steane_h_xy_preparation(injection: str) -> stim.Circuit:
    """Encode ``T|+>`` or ``T†|+>`` in the Steane code, then measure the transversal ``T X T†``.

    The injection is ``"S"`` for a T gate or ``"S_DAG"`` for its inverse.  Qubit 7 is the ancilla
    that measures ``T X T†``, and a detector checks the outcome.  On each qubit,
    ``T X T† = (X + Y)/√2``, also written ``H_XY``.  On the code space of the Steane code, the
    transversal ``H_XY`` acts as the logical ``(X - Y)/√2 = T† X T``, whose +1 eigenstate is the
    encoded ``T†|+>``.
    """
    circuit = stim.Circuit()
    circuit.append("H", [0])
    circuit.append(injection, [0], tag="T")
    circuit += get_encoding_circuit(SteaneCode())
    circuit.append("H", [7])
    for qubit in range(7):
        circuit.append("S_DAG", [qubit], tag="T")
        circuit.append("CX", [7, qubit])
        circuit.append("S", [qubit], tag="T")
    circuit.append("H", [7])
    circuit.append("M", [7])
    circuit.append("DETECTOR", [stim.target_rec(-1)])
    return circuit


def get_state(circuit: stim.Circuit) -> npt.NDArray[np.complex128]:
    """The state vector of the unitary instructions of a circuit, before its measurements.

    The circuit must have no resets, which a rewritten circuit replaces with gates.
    """
    unitary = stim.Circuit()
    for instruction in circuit.flattened():
        assert not stim.gate_data(instruction.name).is_reset
        if stim.gate_data(instruction.name).is_unitary:
            unitary.append(instruction)
    return get_circuit_state(unitary, circuit.num_qubits)


def get_expectation(state: npt.NDArray[np.complex128], string: stim.PauliString) -> complex:
    """The expectation value of a Pauli string, with its sign, on a state vector."""
    num_qubits = len(state).bit_length() - 1
    return complex(np.vdot(state, get_pauli_matrix(string, num_qubits) @ state))


def count_stabilizers(state: npt.NDArray[np.complex128]) -> int:
    """The number of Pauli strings ``X^a Z^b`` with ``|<ψ|X^a Z^b|ψ>| = 1``.

    For each X part ``a``, the values ``<ψ|X^a Z^b|ψ> = Σ_y conj(ψ[y ⊕ a]) (-1)^{b·y} ψ[y]`` for all
    Z parts ``b`` are a Walsh-Hadamard transform.
    """
    size = len(state)
    indices = np.arange(size)
    count = 0
    for flip in range(size):
        values = np.conj(state[indices ^ flip]) * state
        width = 1
        while width < size:
            values = values.reshape(-1, 2, width)
            values = np.stack([values[:, 0] + values[:, 1], values[:, 0] - values[:, 1]], axis=1)
            width *= 2
        count += int(np.isclose(np.abs(values.ravel()), 1).sum())
    return count


def get_bits(strings: tuple[stim.PauliString, ...], num_qubits: int) -> npt.NDArray[np.int64]:
    """The X bits followed by the Z bits of Pauli strings, one row per string."""
    rows = [np.concatenate(string.to_numpy()) for string in strings]
    return np.array(rows, dtype=np.int64).reshape(len(strings), 2 * num_qubits)


def get_rank(matrix: npt.NDArray[np.int64]) -> int:
    """The rank of a binary matrix over GF(2), by elimination on its rows as integers."""
    basis: list[int] = []
    for row in matrix % 2:
        value = int("".join(str(int(bit)) for bit in row) or "0", 2)
        for vector in basis:
            value = min(value, value ^ vector)
        if value:
            basis.append(value)
    return len(basis)


def check_logical_basis(code: OutputCode) -> None:
    """Check the logical operators against the stabilizers of a code.

    The logical operators have sign +1, the logical Z operators are pure Z, the logical operators
    commute with the stabilizers and pair up symplectically, and the stabilizers and logical
    operators are independent.
    """
    num_data = len(code.data_qubits)
    for logical in (*code.logical_xs, *code.logical_zs):
        assert logical.sign == 1
        assert all(logical.commutes(stabilizer) for stabilizer in code.stabilizers)
    for logical in code.logical_zs:
        assert not any(logical.to_numpy()[0])
    for (first, x), (second, z) in itertools.product(
        enumerate(code.logical_xs), enumerate(code.logical_zs)
    ):
        assert x.commutes(z) == (first != second)
    for first, second in itertools.combinations(code.logical_xs, 2):
        assert first.commutes(second)
    for first, second in itertools.combinations(code.logical_zs, 2):
        assert first.commutes(second)
    rows = (*code.stabilizers, *code.logical_xs, *code.logical_zs)
    assert get_rank(get_bits(rows, num_data)) == len(rows) == num_data + code.num_logical_qubits


####################################################################################################
# tests


def test_random_circuits_against_state_vectors(rng: np.random.Generator) -> None:
    """The signed generators stabilize the output, and generate its whole stabilizer group.

    The output of the circuit ``no_stabilizers`` has no stabilizers other than the identity.
    Finding that needs the condition on the sets ``N`` of ``certification.md#sec-stabilizer-sets``
    for ``i ≠ j``: with only the case ``i = j``, the construction would wrongly return ``+YYX``.

    The circuit ``cx_t`` prepares its qubits in the ``X`` and ``Z`` bases, then applies only CX
    gates and T gates and their inverses.  The end-frame axes commute because they remain pure Z
    under conjugation by CX gates.  The output has the stabilizer ``XX``, which anticommutes with
    both axes, so it arises only from a nonempty ``N`` in ``certification.md#sec-stabilizer-sets``.

    The circuit ``many_conditions`` has more of these conditions on ``N`` than twice its axes.
    """
    no_stabilizers = stim.Circuit("H 0\nCX 0 1\nH 2 0\nS_DAG[T] 0\nCX 1 0 2 1\nS_DAG[T] 0 1 2")
    cx_t = stim.Circuit("RX 0\nR 1\nCX 0 1\nS[T] 0\nS_DAG[T] 1")
    many_conditions = stim.Circuit("H 0 1 2 3\nCX 0 1 2 3\nS[T] 0 1 2 3\nCX 1 2")
    random_circuits = [
        get_random_commuting_circuit(rng, int(rng.integers(2, 7))) for _ in range(20)
    ]
    for circuit in [no_stabilizers, cx_t, many_conditions, *random_circuits]:
        num_qubits = circuit.num_qubits
        table = get_circuit_error_propagation_table(circuit)
        code = get_output_code(table)
        state = get_state(table.circuit)
        assert code.skeleton_stabilizers == table.skeleton_stabilizers
        assert code.end_frame_t_axes == table.end_frame_t_axes
        assert code.data_qubits == tuple(range(num_qubits))
        assert code.detectors == () and code.other_signs == () and code.other_qubits == ()
        for generator in code.output_stabilizers:
            assert np.isclose(get_expectation(state, generator), 1)
        assert count_stabilizers(state) == 2 ** len(code.output_stabilizers)
        assert len(code.output_stabilizers) == num_qubits - code.num_logical_qubits
        rank = get_rank(get_bits(code.output_stabilizers, num_qubits))
        assert rank == num_qubits - code.num_logical_qubits
        for stabilizer in code.stabilizers:
            assert np.isclose(get_expectation(state, stabilizer), 1)
        check_logical_basis(code)


def test_steane_h_xy_preparation() -> None:
    """Only injecting ``T†`` gives an eigenstate of the measured operator, in the Steane code."""
    # injecting T leaves <Z_7> = 0 on the ancilla, so the detector is not deterministic
    table = get_circuit_error_propagation_table(get_steane_h_xy_preparation("S"))
    ancilla_z = stim.PauliString({7: "Z"})
    assert np.isclose(get_expectation(get_state(table.circuit), ancilla_z), 0)
    with pytest.raises(NondeterministicDetectorError, match="Detector 0"):
        get_output_code(table)
    circuit = get_steane_h_xy_preparation("S_DAG")
    table = get_circuit_error_propagation_table(circuit)
    code = get_output_code(table)
    state = get_state(table.circuit)
    num_qubits = table.circuit.num_qubits
    assert code.data_qubits == tuple(range(7))
    assert code.num_logical_qubits == 1 and code.num_qubits == num_qubits
    for string in (*code.output_stabilizers, *code.detectors):
        assert np.isclose(get_expectation(state, string), 1)
    for qubit, sign in zip(code.other_qubits, code.other_signs):
        assert np.isclose(get_expectation(state, stim.PauliString({qubit: "Z"})), sign)
    for stabilizer in code.stabilizers:
        assert np.isclose(get_expectation(state, embed(stabilizer, code.data_qubits, 8)), 1)
    assert count_stabilizers(state) == 2 ** (num_qubits - 1)

    # the Steane code, with the pure-X generators first, then the pure-Z generators
    steane = np.asarray(SteaneCode().matrix, dtype=np.int64)
    bits = get_bits(code.stabilizers, 7)
    assert get_rank(bits) == get_rank(np.concatenate([bits, steane])) == 6
    types = [tuple(map(any, string.to_numpy())) for string in code.stabilizers]
    assert types == [(True, False)] * 3 + [(False, True)] * 3
    check_logical_basis(code)
    logical_ops = QuditCode(get_bits(code.stabilizers, 7)).get_logical_ops()
    assert np.array_equal(get_bits((*code.logical_xs, *code.logical_zs), 7), logical_ops)

    # data qubits given explicitly, here including the measured ancilla
    code = get_output_code(table, data_qubits=range(8))
    assert code.other_qubits == () and len(code.stabilizers) == 7
    for stabilizer in code.stabilizers:
        assert np.isclose(get_expectation(state, stabilizer), 1)


def test_dependent_axes() -> None:
    """A T gate and its inverse on one qubit give the axes ``Z_1`` and ``-Z_1``.

    Without noise, the circuit prepares ``(|00> - i|11>)/√2``.  The product ``-I`` of those axes
    constrains the signs ``χ_l`` of ``certification.md#sec-stabilizer-sets``, on which the signs of
    the stabilizers depend.
    """
    circuit = stim.Circuit("H 1\nS[T] 1\nS_DAG[T] 1\nCX 1 0\nS_DAG[T] 0 1")
    code = get_output_code(get_circuit_error_propagation_table(circuit))
    state = get_state(circuit)
    assert code.num_logical_qubits == 0
    for generator in code.output_stabilizers:
        assert np.isclose(get_expectation(state, generator), 1)
    assert count_stabilizers(state) == 2 ** len(code.output_stabilizers)


def test_qubits_outside_the_data() -> None:
    """Measured qubits and discarded qubits are outside the data qubits by default.

    Qubit 1 is reset after a ``Z`` gate, so rewriting the reset moves its old state ``|0>`` onto the
    discarded qubit 3, which has ``Z = +1``.  The CX from qubit 2, which is in ``|1>``, to qubit 1
    makes ``Z_1 Z_2`` a skeleton stabilizer.  It commutes with the axis ``Z_0``, so it is a
    generator of the output's stabilizer group, and the only one that acts on both the data qubits
    and the qubits outside them.  Restricting the generators to the data qubits, as
    ``certification.md#sec-stabilizer-signs`` describes, must clear its ``Z`` on the measured
    qubit 2, whose ``Z = -1`` flips its sign and leaves ``-Z_1``.  Qubits 2 and 3 have different
    signs, so the signs of the qubits outside the data qubits must be paired with their qubits.
    """
    circuit = stim.Circuit("Z 1\nR 1\nH 0\nS[T] 0\nX 2\nCX 2 1\nM 2\nDETECTOR rec[-1]")
    table = get_circuit_error_propagation_table(circuit)
    assert table.discarded_qubits == (3,)
    code = get_output_code(table)
    state = get_state(table.circuit)
    assert code.data_qubits == (0, 1) and code.other_qubits == (2, 3)
    assert code.other_signs == (-1, 1) and code.num_logical_qubits == 1
    for string in (*code.output_stabilizers, *code.detectors):
        assert np.isclose(get_expectation(state, string), 1)
    for stabilizer in code.stabilizers:
        assert np.isclose(get_expectation(state, embed(stabilizer, code.data_qubits, 4)), 1)
    assert count_stabilizers(state) == 2**3

    # data qubits in a given order, which the Pauli strings on them follow
    code = get_output_code(table, data_qubits=[1, 0])
    assert code.data_qubits == (1, 0)
    for stabilizer in code.stabilizers:
        assert np.isclose(get_expectation(state, embed(stabilizer, code.data_qubits, 4)), 1)

    # no data qubits, when every qubit is measured
    code = get_output_code(get_circuit_error_propagation_table(stim.Circuit("X 0\nM 0")))
    assert code.data_qubits == () and code.stabilizers == () and code.num_logical_qubits == 0
    assert code.other_signs == (-1,) and code.output_stabilizers == (stim.PauliString("-Z"),)


def test_order_of_detectors_and_other_qubits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Detectors are in circuit order, and ``other_signs`` follow ``other_qubits``.

    Each detector is the product of ``Z`` over its records, and a record included twice cancels.
    """
    circuit = stim.Circuit("""
        X 0
        H 2
        S[T] 2
        M 0 1
    """)
    # Adding detectors on known records must not add any Pauli membership queries.
    queries: list[int] = []
    get_signs = _PauliGroup.get_signs

    def observe(
        self: _PauliGroup, words: npt.NDArray[np.uint64], phases: npt.ArrayLike
    ) -> npt.NDArray[np.int64]:
        queries.append(len(words))
        return get_signs(self, words, phases)

    monkeypatch.setattr(_PauliGroup, "get_signs", observe)
    get_output_code(get_circuit_error_propagation_table(circuit))
    baseline = sum(queries)
    queries.clear()
    circuit += stim.Circuit("""
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        DETECTOR rec[-2] rec[-1]
        DETECTOR rec[-2] rec[-1] rec[-2]
        DETECTOR
    """)
    code = get_output_code(get_circuit_error_propagation_table(circuit))
    assert sum(queries) == baseline
    assert code.detectors == (
        stim.PauliString("-Z__"),
        stim.PauliString("_Z_"),
        stim.PauliString("-ZZ_"),
        stim.PauliString("_Z_"),
        stim.PauliString("___"),
    )
    assert code.other_qubits == (0, 1) and code.other_signs == (-1, 1)


def test_detector_products_across_words() -> None:
    """Measuring qubits 63 and 64 in the ``Z`` basis gives opposite signs.

    Including either record twice in a detector cancels that qubit's ``Z`` factor.
    """
    circuit = stim.Circuit("""
        X 64
        M 63 64
        DETECTOR rec[-2] rec[-1]
        DETECTOR rec[-2] rec[-1] rec[-2]
        DETECTOR rec[-1] rec[-2] rec[-1]
    """)
    code = get_output_code(get_circuit_error_propagation_table(circuit))
    assert code.other_qubits == (63, 64) and code.other_signs == (1, -1)
    assert code.detectors == (
        stim.PauliString("-" + "_" * 63 + "ZZ"),
        stim.PauliString("-" + "_" * 63 + "_Z"),
        stim.PauliString("_" * 63 + "Z_"),
    )


def test_correlated_records() -> None:
    """Two random records have odd parity.  Report a detector error before a qubit error."""
    circuit = stim.Circuit("""
        H 0
        CX 0 1
        X 1
        X 2
        M 0 1
        DETECTOR rec[-2] rec[-1]
    """)
    table = get_circuit_error_propagation_table(circuit)
    code = get_output_code(table, data_qubits=[0, 1])
    assert code.other_qubits == (2,) and code.other_signs == (-1,)
    assert code.detectors == (stim.PauliString("-ZZ_"),)
    with pytest.raises(NondeterministicQubitError, match="Qubit 0"):
        get_output_code(table)
    circuit.append("DETECTOR", [stim.target_rec(-1)])
    with pytest.raises(NondeterministicDetectorError, match="Detector 1"):
        get_output_code(get_circuit_error_propagation_table(circuit))


def test_errors() -> None:
    """Unsupported circuits and invalid data qubits raise the documented errors."""
    for error in (NoncommutingAxesError, NondeterministicDetectorError, NondeterministicQubitError):
        assert issubclass(error, OutputCodeError)
    table = get_circuit_error_propagation_table(stim.Circuit("H 0\nS[T] 0\nH 0\nS[T] 0"))
    with pytest.raises(NoncommutingAxesError, match="T gates 0 and 1"):
        get_output_code(table)
    table = get_circuit_error_propagation_table(stim.Circuit("H 0\nS[T] 0\nH 1\nCX 1 2\nM 2"))
    with pytest.raises(NondeterministicQubitError, match="Qubit 2"):
        get_output_code(table)
    for data_qubits in ([0, 0], [3], [-1]):
        with pytest.raises(ValueError, match="distinct qubits"):
            get_output_code(table, data_qubits=data_qubits)
    with pytest.raises(TypeError):
        get_output_code(table, data_qubits=[0.5])  # type: ignore[list-item]
