# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for tests of the non_clifford package."""

from __future__ import annotations

import numpy as np
import stim

from qldpc.experimental.objects.conftest import get_random_clifford_t_circuit

# A preparation of the logical |T> state of the Steane code on qubits 0 to 6, with a flag qubit (7),
# a measurement of a logical Clifford operator (8, 9), and syndrome extraction (10, 11).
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
    """``_STEANE_T_STATE`` with gate noise, noisy measurements, a detector, and an observable."""
    circuit = stim.Circuit()
    for instruction in stim.Circuit(_STEANE_T_STATE):
        circuit.append(instruction)
        if instruction.name in ("CX", "CZ"):
            circuit.append("DEPOLARIZE2", instruction.targets_copy(), 0.001)
    circuit += stim.Circuit("M(0.01) 7 8 9 10 11\nDETECTOR rec[-5]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    return circuit


def get_random_noisy_circuit(
    rng: np.random.Generator, num_qubits: int, num_operations: int
) -> stim.Circuit:
    """A random Clifford+T circuit with noise, mid-circuit measurements and resets, and detectors.

    Its detectors and observables are random parities of its measurements, which need not be
    deterministic, and it has no observable with index 1.
    """
    circuit = stim.Circuit()
    for instruction in get_random_clifford_t_circuit(rng, num_qubits, num_operations):
        circuit.append(instruction)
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
        draw = rng.random()
        qubit = int(rng.integers(num_qubits))
        if draw < 0.1:
            circuit.append(("M", "MX", "MY", "MR")[rng.integers(4)], [qubit], 0.01)
        elif draw < 0.15:
            circuit.append(("R", "RX")[rng.integers(2)], [qubit])
        elif draw < 0.2 and num_qubits > 1:
            circuit.append("MPP", stim.target_combined_paulis(stim.PauliString("XZY"[:num_qubits])))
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
