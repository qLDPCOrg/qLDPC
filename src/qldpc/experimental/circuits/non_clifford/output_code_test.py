# SPDX-License-Identifier: Apache-2.0

"""Tests for the code of the output, against state vectors and brute force on small circuits."""

from __future__ import annotations

import itertools

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc.circuits import get_encoding_circuit
from qldpc.codes import FiveQubitCode, SteaneCode, SurfaceCode
from qldpc.experimental.circuits.non_clifford import (
    MinimumWeightTable,
    OutputCode,
    get_circuit_error_propagation_table,
    get_output_code,
)
from qldpc.experimental.circuits.non_clifford.output_code import (
    NoncommutingAxesError,
    NondeterministicDetectorError,
    NondeterministicQubitError,
    OneClassError,
    OutputCodeError,
)
from qldpc.experimental.conftest import get_circuit_state
from qldpc.experimental.objects.conftest import get_pauli_matrix

####################################################################################################
# helpers


def get_random_circuit(rng: np.random.Generator, num_qubits: int) -> stim.Circuit:
    """A random Clifford+T circuit whose end-frame axes commute.

    Random Clifford gates prepare a stabilizer state, layers of T gates and their inverses alternate
    with networks of CX gates, which keep Z-type axes of Z type, and random Clifford gates follow.
    T gates and their inverses on the same qubit make the axes linearly dependent.
    """
    circuit = stim.Circuit()

    def append_cliffords() -> None:
        for _ in range(4 * num_qubits):
            gate = ("H", "S", "CX")[rng.integers(3)]
            qubits = rng.choice(num_qubits, size=2 if gate == "CX" else 1, replace=False)
            circuit.append(gate, qubits.tolist())

    append_cliffords()
    for _ in range(rng.integers(1, 4)):
        for qubit in rng.choice(num_qubits, size=rng.integers(1, num_qubits + 1), replace=False):
            circuit.append(("S", "S_DAG")[rng.integers(2)], [int(qubit)], tag="T")
        for _ in range(num_qubits):
            circuit.append("CX", rng.choice(num_qubits, size=2, replace=False).tolist())
    append_cliffords()
    return circuit


def get_steane_h_xy_preparation(injection: str) -> stim.Circuit:
    """Encode ``T|+>`` or ``T†|+>`` in the Steane code, then measure the transversal ``T X T†``.

    The injection is ``"S"`` for a T gate or ``"S_DAG"`` for its inverse.  Qubit 7 is the ancilla of
    the measurement, which has a detector.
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
    """The state vector of the unitary instructions of a circuit, before its measurements."""
    unitary = stim.Circuit()
    for instruction in circuit.flattened():
        if stim.gate_data(instruction.name).is_unitary:
            unitary.append(instruction)
    return get_circuit_state(unitary, circuit.num_qubits)


def get_expectation(state: npt.NDArray[np.complex128], string: stim.PauliString) -> complex:
    """The expectation value of a Pauli string, with its sign, on a state vector."""
    num_qubits = len(state).bit_length() - 1
    return complex(np.vdot(state, get_pauli_matrix(string, num_qubits) @ state))


def count_stabilizers(state: npt.NDArray[np.complex128]) -> int:
    """The number of Pauli strings ``P``, up to sign, with ``<ψ|P|ψ> = ±1``.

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
    """Check that the logical operators commute with the code and pair up symplectically."""
    num_data = len(code.data_qubits)
    for logical in (*code.logical_xs, *code.logical_zs):
        assert all(logical.commutes(stabilizer) for stabilizer in code.stabilizers)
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


def embed(string: stim.PauliString, qubits: tuple[int, ...], num_qubits: int) -> stim.PauliString:
    """A Pauli string on some qubits, as a Pauli string on all qubits."""
    result = stim.PauliString(num_qubits)
    for index, qubit in enumerate(qubits):
        result[qubit] = string[index]
    return result * string.sign


####################################################################################################
# tests


def test_random_circuits_against_state_vectors(rng: np.random.Generator) -> None:
    """The signed generators stabilize the output, and generate its whole stabilizer group."""
    for _ in range(20):
        num_qubits = int(rng.integers(2, 7))
        circuit = get_random_circuit(rng, num_qubits)
        table = get_circuit_error_propagation_table(circuit)
        code = get_output_code(table)
        state = get_state(circuit)
        assert code.skeleton_stabilizers == table.skeleton_stabilizers
        assert code.end_frame_axes == table.end_frame_t_axes
        assert code.data_qubits == tuple(range(num_qubits))
        assert code.detectors == () and code.other_signs == () and code.other_qubits == ()
        for generator in code.output_stabilizers:
            assert np.isclose(get_expectation(state, generator), 1)
        assert count_stabilizers(state) == 2 ** len(code.output_stabilizers)
        assert len(code.output_stabilizers) == num_qubits - code.num_logical_qubits
        for stabilizer in code.stabilizers:
            assert np.isclose(get_expectation(state, stabilizer), 1)
        check_logical_basis(code)


def test_steane_h_xy_preparation() -> None:
    """Exactly one injection gives an eigenstate of the measured operator, with the Steane code."""
    with pytest.raises(NondeterministicDetectorError, match="Detector 0"):
        get_output_code(get_circuit_error_propagation_table(get_steane_h_xy_preparation("S")))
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

    # the code is the Steane code, with generators of X type first, then of Z type
    steane = np.asarray(SteaneCode().matrix, dtype=np.int64)
    bits = get_bits(code.stabilizers, 7)
    assert get_rank(bits) == get_rank(np.concatenate([bits, steane])) == 6
    x_type = [not any(string.to_numpy()[1]) for string in code.stabilizers]
    assert x_type == [True] * 3 + [False] * 3
    check_logical_basis(code)

    # data qubits given explicitly, here including the measured ancilla
    code = get_output_code(table, data_qubits=range(8))
    assert code.other_qubits == () and len(code.stabilizers) == 7
    for stabilizer in code.stabilizers:
        assert np.isclose(get_expectation(state, stabilizer), 1)


def test_dependent_axes() -> None:
    """A T gate and its inverse on one qubit give axes whose product is -1, which signs depend on.

    Without noise, the circuit prepares ``(|00> - i|11>)/√2``, but the signs of its stabilizers
    involve the eigenvalues of the canceled rotations on the skeleton state.
    """
    circuit = stim.Circuit("H 1\nS[T] 1\nS_DAG[T] 1\nCX 1 0\nS_DAG[T] 0 1")
    code = get_output_code(get_circuit_error_propagation_table(circuit))
    state = get_state(circuit)
    assert code.num_logical_qubits == 0
    for generator in code.output_stabilizers:
        assert np.isclose(get_expectation(state, generator), 1)

    # without logical qubits, every syndrome has a correction of weight at most 1 on two qubits
    corrections = MinimumWeightTable(code, 1, css_weight=False)
    for syndrome in itertools.product((0, 1), repeat=2):
        correction = corrections.get_correction(syndrome)
        assert correction is not None
        assert [not correction.commutes(s) for s in code.stabilizers] == list(map(bool, syndrome))


def test_qubits_outside_the_data() -> None:
    """Measured qubits and qubits that hold the states of resets are outside the data.

    Qubit 1 is in ``|1>`` when it is reset, so the discarded qubit 3 that holds its old state has
    ``Z = -1``, and the measured qubit 2 has ``Z = -1`` too, after a CX from qubit 1, which makes
    the skeleton stabilizers mix it with the data.
    """
    circuit = stim.Circuit("X 1\nR 1\nH 0\nS[T] 0\nX 2\nCX 1 2\nM 2\nDETECTOR rec[-1]")
    table = get_circuit_error_propagation_table(circuit)
    assert table.discarded_qubits == (3,)
    code = get_output_code(table)
    state = get_state(table.circuit)
    assert code.data_qubits == (0, 1) and code.other_qubits == (2, 3)
    assert code.other_signs == (-1, -1) and code.num_logical_qubits == 1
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


def test_order_of_detectors_and_other_qubits() -> None:
    """Detectors follow the circuit, a record included twice cancels, and Z signs follow qubits."""
    circuit = stim.Circuit("""
        X 0
        H 2
        S[T] 2
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        DETECTOR rec[-2] rec[-2]
    """)
    code = get_output_code(get_circuit_error_propagation_table(circuit))
    assert code.detectors == (
        stim.PauliString("-Z__"),
        stim.PauliString("_Z_"),
        stim.PauliString(3),
    )
    assert code.other_qubits == (0, 1) and code.other_signs == (-1, 1)


def test_errors() -> None:
    """Unsupported circuits and invalid data qubits raise errors that name the cause."""
    table = get_circuit_error_propagation_table(stim.Circuit("H 0\nS[T] 0\nH 0\nS[T] 0"))
    with pytest.raises(NoncommutingAxesError, match="π/4 rotations 0 and 1"):
        get_output_code(table)
    table = get_circuit_error_propagation_table(stim.Circuit("H 0\nS[T] 0\nH 1\nCX 1 2\nM 2"))
    with pytest.raises(NondeterministicQubitError, match="Qubit 2"):
        get_output_code(table)
    for data_qubits in ([0, 0], [3], [-1]):
        with pytest.raises(OutputCodeError, match="distinct qubits"):
            get_output_code(table, data_qubits=data_qubits)


@pytest.mark.parametrize("css_weight", [False, True])
def test_minimum_weight_table_against_brute_force(css_weight: bool) -> None:
    """Corrections have the syndrome and the minimum weight of all Pauli strings with it."""
    table = get_circuit_error_propagation_table(get_steane_h_xy_preparation("S_DAG"))
    code = get_output_code(table)
    corrections = MinimumWeightTable(code, 1, css_weight=css_weight)
    assert corrections.max_weight == 1 and corrections.css_weight == css_weight
    assert corrections.code is code

    # all Pauli strings on 7 qubits, with their syndromes and weights
    paulis = np.array(list(itertools.product((0, 1), repeat=14)), dtype=np.int64)
    stabilizers = get_bits(code.stabilizers, 7)
    duals = np.concatenate([stabilizers[:, 7:], stabilizers[:, :7]], axis=1)
    syndromes = paulis @ duals.T % 2
    xs, zs = paulis[:, :7], paulis[:, 7:]
    weights = np.maximum(xs.sum(1), zs.sum(1)) if css_weight else (xs | zs).sum(1)
    for syndrome in itertools.product((0, 1), repeat=6):
        minimum = weights[np.all(syndromes == syndrome, axis=1)].min()
        correction = corrections.get_correction(syndrome)
        if minimum > 1:
            assert correction is None
            continue
        assert correction is not None and correction.sign == 1
        bits = get_bits((correction,), 7)[0]
        assert np.array_equal(bits @ duals.T % 2, syndrome)
        weight = max(bits[:7].sum(), bits[7:].sum()) if css_weight else (bits[:7] | bits[7:]).sum()
        assert weight == minimum


def test_minimum_weight_table_errors() -> None:
    """The one-class precondition, the weight metric, and the arguments are checked."""
    code = get_output_code(
        get_circuit_error_propagation_table(get_steane_h_xy_preparation("S_DAG"))
    )
    with pytest.raises(OneClassError, match="2 \\* max_weight = 4"):
        MinimumWeightTable(code, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        MinimumWeightTable(code, -1)
    with pytest.raises(ValueError, match="6 bits"):
        MinimumWeightTable(code, 0).get_correction([0, 1])
    assert MinimumWeightTable(code, 0).css_weight  # the default for a code of X and Z types

    # the [[5,1,3]] code has generators with both X and Z parts
    circuit = stim.Circuit("H 0\nS[T] 0") + get_encoding_circuit(FiveQubitCode())
    code = get_output_code(get_circuit_error_propagation_table(circuit))
    corrections = MinimumWeightTable(code, 1)
    assert not corrections.css_weight
    assert corrections.get_correction([0, 0, 0, 0]) == stim.PauliString(5)
    with pytest.raises(OutputCodeError, match="X type or Z type"):
        MinimumWeightTable(code, 1, css_weight=True)


@pytest.mark.parametrize("css_weight", [False, True])
def test_one_class_precondition(css_weight: bool) -> None:
    """The check passes for distance 3 at weight 1, and fails for distance 1, in both metrics."""
    circuit = stim.Circuit("H 0\nS[T] 0") + get_encoding_circuit(SurfaceCode(3))
    code = get_output_code(get_circuit_error_propagation_table(circuit))
    MinimumWeightTable(code, 1, css_weight=css_weight)

    # a repetition code that protects against bit flips only has distance 1
    circuit = stim.Circuit("H 0\nS[T] 0\nCX 0 1\nCX 0 2")
    code = get_output_code(get_circuit_error_propagation_table(circuit))
    with pytest.raises(OneClassError):
        MinimumWeightTable(code, 1, css_weight=css_weight)
