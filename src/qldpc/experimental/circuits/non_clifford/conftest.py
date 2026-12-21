# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for tests of the non_clifford package."""

from __future__ import annotations

import collections
import itertools
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import stim

from qldpc.circuits import get_encoding_circuit
from qldpc.codes import GolayCode, QuantumGolayCode
from qldpc.experimental.circuits.non_clifford import CircuitErrorPropagationTable, OutputCode
from qldpc.experimental.conftest import apply_pauli, get_circuit_state
from qldpc.experimental.objects.conftest import get_random_clifford_t_circuit

_TOLERANCE = 1e-6

# A 12-qubit test circuit modeled on a preparation of a logical |T>-type state of the Steane code on
# qubits 0 to 6, in three parts:
#
# - an encoder with a π/4 rotation, checked by a flag qubit (7);
# - a check of a logical Clifford operator, through the Bell pair of qubits 8 and 9 and π/4
#   rotations about Y on all data qubits;
# - the extraction of two syndrome bits onto qubits 10 and 11.
#
# Tests assert counts of its T gates and circuit errors, that some circuit errors merge, and that no
# qubit is discarded.  Otherwise they rely only on these properties, which they check:
#
# - Without noise, X of qubits 7, 8, and 11 and Z of qubits 9 and 10 are deterministic at the end.
# - The end-frame axes of the π/4 rotations commute.
# - Some circuit errors from distinct channels have overlapping flip sets.
_STEANE_T_STATE = """
    H 1 2 3
    CX 1 0 3 5
    H 7
    CX 7 6
    CX 1 4 2 6
    CX 2 0 1 5 3 6
    SPP[T] X1*X6
    CX 7 6
    CX 6 4
    S_DAG 0 1 2 3 4 5 6
    H 8
    CX 8 9
    SPP_DAG[T] Y0 Y1 Y2 Y3 Y4 Y5 Y6
    CZ 8 3 9 5
    CZ 8 0 9 2
    CZ 8 1 9 6
    CZ 8 4
    SPP[T] Y0 Y1 Y2 Y3 Y4 Y5 Y6
    CX 8 9
    S_DAG 0 1 2 3 4 5 6
    H 0 1 2 3 4 5 6
    X 0 1 2 3 4 5 6
    H 11
    CX 3 10 11 2
    CX 2 10 11 3
    CX 1 10 11 4
    CX 4 10 11 1
"""


def get_noisy_steane_t_state_preparation() -> stim.Circuit:
    """``_STEANE_T_STATE`` with ``DEPOLARIZE2`` after each ``CX`` and ``CZ``, and noisy readouts.

    Its measurements of qubits 7 to 11 are in their deterministic bases.  Its detector is the
    measurement of the flag qubit 7, and its observable is the measurement of syndrome qubit 11.
    """
    circuit = stim.Circuit()
    for instruction in stim.Circuit(_STEANE_T_STATE):
        circuit.append(instruction)
        if instruction.name in ("CX", "CZ"):
            circuit.append("DEPOLARIZE2", instruction.targets_copy(), 0.001)
    circuit += stim.Circuit("""
        MX(0.01) 7 8
        M(0.01) 9 10
        MX(0.01) 11
        DETECTOR rec[-5]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    return circuit


def get_random_noisy_circuit(
    rng: np.random.Generator, num_qubits: int, num_operations: int
) -> stim.Circuit:
    """A random Clifford+T circuit with noise, mid-circuit measurements and resets, and detectors.

    Its detectors and observables are random parities of its measurements, which need not be
    deterministic, and it has no observable with index 1, so that tests cover an unused observable
    index.
    """
    circuit = stim.Circuit()
    for instruction in get_random_clifford_t_circuit(rng, num_qubits, num_operations):
        circuit.append(instruction)

        # maybe add noise on the instruction's qubits, or on two of them
        qubits = sorted(
            {target.value for target in instruction.targets_copy() if not target.is_combiner}
        )
        rng.shuffle(qubits)
        pair = qubits[:2]
        draw = rng.random()
        if draw < 0.2:
            circuit.append("DEPOLARIZE1", qubits, 0.01)
        elif draw < 0.4:
            circuit.append("PAULI_CHANNEL_1", qubits, [0.01, 0.02, 0.03])
        elif draw < 0.5 and len(pair) == 2:
            circuit.append("DEPOLARIZE2", pair, 0.01)
        elif draw < 0.6 and len(pair) == 2:
            circuit.append("PAULI_CHANNEL_2", pair, rng.random(15) / 100)
        elif draw < 0.7:
            letters = rng.choice(list("XYZ"), size=len(qubits))
            circuit.append("E", [stim.target_pauli(q, p) for q, p in zip(qubits, letters)], 0.01)

        # maybe add a measurement or a reset
        draw = rng.random()
        qubit = int(rng.integers(num_qubits))
        if draw < 0.1:
            circuit.append(("M", "MX", "MY", "MR")[rng.integers(4)], [qubit], 0.01)
        elif draw < 0.15:
            circuit.append(("R", "RX")[rng.integers(2)], [qubit])
        elif draw < 0.2 and num_qubits > 1:
            circuit.append("MPP", stim.target_combined_paulis(stim.PauliString("XZY"[:num_qubits])))

    # measure all qubits, and add detectors and observables on random measurement records
    circuit.append("M", range(num_qubits), 0.01)
    num_records = circuit.num_measurements
    for _ in range(3):
        records = rng.choice(num_records, size=min(num_records, 2), replace=False)
        circuit.append(
            "DETECTOR", [stim.target_rec(int(record) - num_records) for record in records]
        )
    for observable in (0, 2):
        record = int(rng.integers(num_records)) - num_records
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(record)], observable)
    return circuit


def get_random_commuting_circuit(rng: np.random.Generator, num_qubits: int) -> stim.Circuit:
    """A random Clifford+T circuit whose end-frame axes commute.

    Between random Clifford circuits, layers of T gates and their inverses alternate with networks
    of CX gates, which map Z-type Pauli strings to Z-type ones, so that the axes commute.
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


def embed(string: stim.PauliString, qubits: tuple[int, ...], num_qubits: int) -> stim.PauliString:
    """A Pauli string on the given qubits, as a Pauli string on all qubits, with its sign."""
    result = stim.PauliString(num_qubits)
    for index, qubit in enumerate(qubits):
        result[qubit] = string[index]
    return result * string.sign


def get_golay_preparation() -> tuple[stim.Circuit, list[int]]:
    """``|+_L>`` of the ``[[23, 1, 7]]`` Golay code, and the support of a weight-7 logical Z.

    The logical Z is the first codeword of weight 7 of the classical Golay code whose support holds
    qubit 0, in the order of the codewords' coefficients in the generator matrix.
    """
    code = QuantumGolayCode()
    generator = np.asarray(GolayCode().generator, dtype=np.int64)
    coefficients = np.arange(2 ** len(generator))[:, None] >> np.arange(len(generator)) & 1
    codewords = coefficients @ generator % 2
    logical = next(word for word in codewords if word.sum() == 7 and word[0])
    support = np.flatnonzero(logical).tolist()

    # Z̄ is logical: it commutes with the X checks, and has odd weight, unlike the Z checks
    assert support[0] == 0 and len(support) == 7
    assert not np.any(np.asarray(code.matrix_x, dtype=np.int64) @ logical % 2)
    assert not np.any(np.asarray(code.matrix_z, dtype=np.int64).sum(axis=1) % 2)
    return stim.Circuit("H 0") + get_encoding_circuit(code), support


def get_measured_paulis(
    code: OutputCode, detectors: Sequence[int] | None = None
) -> list[stim.PauliString]:
    """The measured Paulis, in the order of ``FaultAnalyzer``, with their noiseless signs.

    ``detectors`` holds the indices of the post-selection detectors, all by default.
    """
    num_qubits = code.num_qubits
    if detectors is None:
        detectors = range(len(code.detectors))
    others = [
        sign * stim.PauliString({qubit: "Z"}) * stim.PauliString(num_qubits)
        for qubit, sign in zip(code.other_qubits, code.other_signs)
    ]
    stabilizers = [embed(h, code.data_qubits, num_qubits) for h in code.stabilizers]
    return [*(code.detectors[index] for index in detectors), *others, *stabilizers]


def project(
    state: npt.NDArray[np.complex128], pauli: stim.PauliString, flipped: bool
) -> npt.NDArray[np.complex128]:
    """Project a state onto the ``-1`` eigenspace of a Pauli string if flipped, else onto ``+1``."""
    return (state + (-1) ** flipped * apply_pauli(state, pauli)) / 2


def get_outcomes(
    state: npt.NDArray[np.complex128], paulis: list[stim.PauliString]
) -> dict[int, npt.NDArray[np.complex128]]:
    """The nonzero projections of a state onto the joint outcomes of commuting Pauli strings."""
    projections = {0: state}
    for index, pauli in enumerate(paulis):
        projections = {
            outcome | flipped << index: projected
            for outcome, branch in projections.items()
            for flipped in (0, 1)
            if np.linalg.norm(projected := project(branch, pauli, bool(flipped))) > _TOLERANCE
        }
    return projections


def get_state(
    table: CircuitErrorPropagationTable, fault: tuple[int, ...] = ()
) -> npt.NDArray[np.complex128]:
    """The state before the terminal measurements of the rewritten circuit, with a fault."""
    errors = collections.defaultdict(list)
    for index in fault:
        errors[int(table.error_locations[index])].append(table.get_error_pauli(index))
    circuit = stim.Circuit()
    for location, instruction in enumerate(table.circuit):
        for pauli in errors[location]:
            for qubit in pauli.pauli_indices():
                circuit.append("_XYZ"[pauli[qubit]], [qubit])
        if stim.gate_data(instruction.name).is_unitary:
            circuit.append(instruction)
    return get_circuit_state(circuit, table.circuit.num_qubits)


def get_span_basis(
    code: OutputCode, state: npt.NDArray[np.complex128], max_weight: int, css_weight: bool
) -> npt.NDArray[np.complex128]:
    """An orthonormal basis of the span of ``E|Ψ>`` for light Pauli strings ``E`` on the data."""
    num_data = len(code.data_qubits)
    vectors = []
    for xs in itertools.product((0, 1), repeat=num_data):
        for zs in itertools.product((0, 1), repeat=num_data):
            weights = (sum(xs), sum(zs)) if css_weight else (sum(map(max, xs, zs)),)
            if max(weights) <= max_weight:
                pauli = stim.PauliString.from_numpy(
                    xs=np.array(xs, dtype=bool), zs=np.array(zs, dtype=bool)
                )
                vectors.append(apply_pauli(state, embed(pauli, code.data_qubits, code.num_qubits)))
    left, values, _ = np.linalg.svd(np.array(vectors).T, full_matrices=False)
    return left[:, values > _TOLERANCE]


def get_dense_analysis(
    state: npt.NDArray[np.complex128],
    code: OutputCode,
    detectors: Sequence[int],
    span_bases: Sequence[npt.NDArray[np.complex128]],
) -> tuple[float, dict[int, tuple[float, int | None]]]:
    """The acceptance probability, and the probability and residual weight of each sector.

    By definition, from the state of ``get_state`` with a fault, with post-selection on the given
    detectors: the residual weight is the least ``w`` such that ``span_bases[w]`` contains the state
    of each branch, or None if there is none.
    """
    for index in detectors:
        state = project(state, code.detectors[index], False)
    acceptance = float(np.vdot(state, state).real)
    if acceptance < _TOLERANCE:
        return 0.0, {}
    measured = get_measured_paulis(code, ())
    others, stabilizers = measured[: len(code.other_qubits)], measured[len(code.other_qubits) :]
    sectors = {}
    for syndrome, sector in get_outcomes(state, stabilizers).items():
        within_bound = [True] * len(span_bases)
        for flips, branch in get_outcomes(sector, others).items():
            for index, qubit in enumerate(code.other_qubits):
                if flips >> index & 1:
                    branch = apply_pauli(branch, stim.PauliString({qubit: "X"}))
            branch = branch / np.linalg.norm(branch)
            for weight, basis in enumerate(span_bases):
                residual = branch - basis @ (basis.conj().T @ branch)
                within_bound[weight] &= bool(np.linalg.norm(residual) < _TOLERANCE)
        residual_weight = within_bound.index(True) if any(within_bound) else None
        sectors[syndrome] = (float(np.vdot(sector, sector).real) / acceptance, residual_weight)
    return acceptance, sectors
