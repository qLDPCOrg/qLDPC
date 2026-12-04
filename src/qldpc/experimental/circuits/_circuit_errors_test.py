# SPDX-License-Identifier: Apache-2.0

"""Tests for the enumeration of circuit errors, against stim's detector error models."""

from __future__ import annotations

import pytest
import stim

from qldpc.experimental.circuits._circuit_errors import CircuitError, get_circuit_errors

# Bell pairs of data qubits 0 and 1 with reference qubits 2 and 3, so that every Pauli string on the
# data qubits flips a different set of the detectors after it.
_PREPARATION = "H 2 3\nCX 2 0 3 1\n"
_CHECKS = """
MPP X0*X2 Z0*Z2 X1*X3 Z1*Z3
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
"""


####################################################################################################
# tests


@pytest.mark.parametrize(
    "noise",
    [
        "X_ERROR(1e-4) 0 1",
        "Y_ERROR(1e-4) 0 1",
        "DEPOLARIZE1(3e-4) 0 1",
        "PAULI_CHANNEL_1(1e-4, 0, 3e-4) 1",
        "DEPOLARIZE2(1.5e-4) 0 1",
        "PAULI_CHANNEL_2(" + ", ".join(f"{(index + 1) * 1e-6}" for index in range(15)) + ") 1 0",
        "E(1e-4) X0 Y1",
        "E(1e-4) X0 Y0 Z1",
    ],
)
def test_circuit_errors_match_detector_error_models(noise: str) -> None:
    """Each circuit error matches one error of stim's model in detectors and probability."""
    circuit = stim.Circuit(_PREPARATION + noise + _CHECKS)
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    expected = {}
    for error in model.flattened():
        if error.type == "error":
            detectors = frozenset(target.val for target in error.targets_copy())
            expected[detectors] = error.args_copy()[0]

    errors = get_circuit_errors(circuit)
    # the noise instructions come after the 2 instructions of the preparation and before the 5 of
    # the checks
    noise_locations = range(2, len(circuit.flattened()) - 5)
    assert {error.location for error in errors} <= set(noise_locations)
    for error in errors:
        assert list(error.qubits) == sorted(set(error.qubits)) and set(error.qubits) <= {0, 1}
        assert len(error.letters) == len(error.qubits) and set(error.letters) <= set("XYZ")
    probabilities = {_get_detectors(error): error.probability for error in errors}
    assert len(probabilities) == len(errors)
    assert probabilities.keys() == expected.keys()
    for detectors, probability in probabilities.items():
        assert probability == pytest.approx(expected[detectors], rel=1e-3)


def test_locations_and_skipped_outcomes() -> None:
    """Locations index the flattened circuit, and outcomes of probability zero are skipped."""
    circuit = stim.Circuit("""
        REPEAT 2 {
            H 0
            X_ERROR(0.1) 0
        }
        PAULI_CHANNEL_1(0, 0.2, 0) 1
        M(0) 0
        DEPOLARIZE1(0) 0
    """)
    assert get_circuit_errors(circuit) == [
        CircuitError(1, 0, 0.1, (0,), "X"),
        CircuitError(3, 1, 0.1, (0,), "X"),
        CircuitError(4, 2, 0.2, (1,), "Y"),
    ]


def test_channels() -> None:
    """Each target group of a noise instruction is its own channel, even on a repeated qubit.

    Identity noise has no channels, and the outcomes of a channel are in the documented order.
    """
    circuit = stim.Circuit("""
        DEPOLARIZE1(0.3) 0 0
        I_ERROR(0.1) 0
        II_ERROR(0.1) 0 1
        X_ERROR(0) 1
        E(0.1) X0 X0
        E(0.1) Z1
        PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0
        DEPOLARIZE2(0.15) 0 1
    """)
    circuit.append("PAULI_CHANNEL_2", [0, 1], [0.01] * 15)
    errors = get_circuit_errors(circuit)
    assert [error.channel for error in errors] == [0, 0, 0, 1, 1, 1, 4, 5, 5, 5] + [6] * 15 + [
        7
    ] * 15
    assert [error.location for error in errors] == [0] * 6 + [5] + [6] * 3 + [7] * 15 + [8] * 15
    # the outcomes of a two-qubit channel, with the first letter on qubit 0
    pairs = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ"
    pair_outcomes = [
        (tuple(qubit for qubit, letter in enumerate(pair) if letter != "I"), pair.replace("I", ""))
        for pair in pairs.split(" ")
    ]
    single = [((0,), letter) for letter in "XYZ"]
    expected = single * 2 + [((1,), "Z")] + single + pair_outcomes * 2
    assert [(error.qubits, error.letters) for error in errors] == expected


@pytest.mark.parametrize(
    "text",
    [
        "E(0.1) X0\nELSE_CORRELATED_ERROR(0.1) Z0",
        "HERALDED_ERASE(0.1) 0",
        "HERALDED_PAULI_CHANNEL_1(0.1, 0, 0, 0) 0",
    ],
)
def test_unsupported_noise(text: str) -> None:
    """Noise whose outcomes are not independent channels is rejected."""
    with pytest.raises(ValueError, match="Instruction is not supported"):
        get_circuit_errors(stim.Circuit(text))


def test_noisy_measurements_are_rejected() -> None:
    """Readout errors are rejected, with a pointer to deferred-measurement form."""
    with pytest.raises(ValueError, match="to_deferred_measurement_form"):
        get_circuit_errors(stim.Circuit("MR(0.1) 0"))


def test_products_and_pauli_strings() -> None:
    """Letters on a repeated qubit multiply up to phase, and qubits are sorted."""
    circuit = stim.Circuit("E(0.1) Z3 X0 Y3 Z0\nE(0.1) X2 X2 Z1")
    errors = get_circuit_errors(circuit)
    assert [(error.qubits, error.letters) for error in errors] == [((0, 3), "YX"), ((1,), "Z")]


####################################################################################################
# helpers


def _get_detectors(error: CircuitError) -> frozenset[int]:
    """The detectors of ``_CHECKS`` that a circuit error on the data qubits flips."""
    detectors = set()
    for qubit, letter in zip(error.qubits, error.letters):
        if letter in "YZ":  # flips the XX check
            detectors.add(2 * qubit)
        if letter in "XY":  # flips the ZZ check
            detectors.add(2 * qubit + 1)
    return frozenset(detectors)
