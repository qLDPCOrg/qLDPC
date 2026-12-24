# SPDX-License-Identifier: Apache-2.0

"""Tests of joint post-selection and failure in a noisy Steane-swap window."""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import stim

from qldpc import circuits, codes, decoders

from . import _steane_swap
from ._steane_swap import evaluate_window
from .consumers import Consumer, get_steane_swap_consumer


def test_joint_failure() -> None:
    """Readout faults reveal an error that has no effect on post-selection."""
    window = _noisy_window()
    assert window.block_qubits is not None
    for p in (Fraction(), Fraction(3, 8)):
        circuit = _prepare(window, p)
        passed, bounds = evaluate_window(
            circuit, window, post_select=[-1], output_qubits=window.block_qubits
        )

        # The triple 0,1,4 differs from the correctable pair 8,12 by a logical operator.
        # Four two-site Paulis flip both X readouts and four flip both Z readouts, but only
        # YY does both.  Failure also needs a readout flip at site 4 in the respective step.
        q, r = Fraction(1, 4), Fraction(1, 8)
        failure = p * (4 * q + 4 * r - q * r) / 15
        assert passed == Fraction(3, 4)
        assert bounds == (failure, failure)
        assert evaluate_window(
            circuit, window, post_select=True, output_qubits=window.block_qubits, allow_bounds=True
        ) == (passed, bounds)


def test_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A truncated sum still bounds failure conditional on the original selection."""
    window = _noisy_window()
    assert window.block_qubits is not None
    circuit = _prepare(window, Fraction(3, 8))
    monkeypatch.setattr(_steane_swap, "_MAX_PATTERNS", 8)
    with pytest.raises(OverflowError, match="patterns"):
        evaluate_window(circuit, window, post_select=True, output_qubits=window.block_qubits)
    passed, bounds = evaluate_window(
        circuit, window, post_select=True, output_qubits=window.block_qubits, allow_bounds=True
    )
    assert passed == Fraction(3, 4) and bounds is not None
    assert 0 <= bounds[0] <= Fraction(47, 1280) <= bounds[1] < 1
    assert bounds[0] < bounds[1]


def test_flag_wire_is_disjoint() -> None:
    """A flag must not change an ideal neighboring block even if their wire numbers coincide."""
    window = get_steane_swap_consumer(codes.SteaneCode(), circuits.DepolarizingNoiseModel(0))
    assert window.block_qubits is not None
    flag = max(window.block_qubits) + 1
    circuit = window.block_preparation + stim.Circuit(
        f"X_ERROR(1) {flag}\nM {flag}\nDETECTOR rec[-1]"
    )
    assert evaluate_window(
        circuit, window, post_select=False, output_qubits=window.block_qubits
    ) == (1, (0, 0))


def test_joint_flag_and_data_error() -> None:
    """A two-qubit channel affects both the selected record and the physical handoff."""
    code = codes.SteaneCode()
    window = get_steane_swap_consumer(code, circuits.DepolarizingNoiseModel(0))
    circuit = circuits.get_encoding_circuit(code)
    circuit += stim.Circuit("M(1) 8\nDETECTOR rec[-1]")  # Always fires, but is not selected.
    circuit += stim.Circuit("X_ERROR(1) 0\nDEPOLARIZE2(0.375) 7 1\nM 7\nDETECTOR rec[-1]")
    # Eight of 15 alternatives flip the flag.  Four of the seven others put X or Y on
    # site 1, turning the certain X on site 0 into a pair the decoder gets wrong.
    assert evaluate_window(circuit, window, post_select=[-1], output_qubits=range(7)) == (
        Fraction(4, 5),
        (Fraction(1, 8), Fraction(1, 8)),
    )


def test_failure_with_ideal_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count failure in the window itself, not just the excess over an ideal input."""
    window = get_steane_swap_consumer(codes.SteaneCode(), circuits.DepolarizingNoiseModel(0))
    noisy = stim.Circuit()
    for op in window.circuit:
        assert isinstance(op, stim.CircuitInstruction)
        if op.name == "M":
            for target in op.targets_copy():
                noisy.append("M", [target], 0.75 if target.value in (21, 22) else 0)
        else:
            noisy.append(op)
    window = dataclasses.replace(window, circuit=noisy)
    assert window.block_qubits is not None
    # The Steane decoder corrects either single readout error, but not both together.
    assert evaluate_window(
        window.block_preparation, window, post_select=True, output_qubits=window.block_qubits
    ) == (1, (Fraction(9, 16), Fraction(9, 16)))
    monkeypatch.setattr(_steane_swap, "_MAX_PATTERNS", 1)
    assert evaluate_window(
        window.block_preparation,
        window,
        post_select=True,
        output_qubits=window.block_qubits,
        allow_bounds=True,
    ) == (1, (Fraction(9, 16), 1))


def test_zero_acceptance_and_missing_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distinguish impossible acceptance from an empty table of retained, passing runs."""
    window = get_steane_swap_consumer(codes.SteaneCode(), circuits.DepolarizingNoiseModel(0))
    assert window.block_qubits is not None
    circuit = window.block_preparation + stim.Circuit("M(1) 0\nDETECTOR rec[-1]")
    assert evaluate_window(
        circuit, window, post_select=True, output_qubits=window.block_qubits
    ) == (0, None)
    monkeypatch.setattr(_steane_swap, "_MAX_PATTERNS", 1)
    circuit = window.block_preparation + stim.Circuit("M(0.75) 0\nDETECTOR rec[-1]")
    assert evaluate_window(
        circuit, window, post_select=True, output_qubits=window.block_qubits, allow_bounds=True
    ) == (Fraction(1, 4), (0, 1))


def test_window_restrictions() -> None:
    window = get_steane_swap_consumer(codes.SteaneCode(), circuits.DepolarizingNoiseModel(0))
    assert window.block_qubits is not None
    original = window.block_preparation
    bad: Any = "yes"
    with pytest.raises(TypeError, match="allow_bounds"):
        evaluate_window(
            original, window, post_select=False, output_qubits=window.block_qubits, allow_bounds=bad
        )
    with pytest.raises(NotImplementedError, match="Clifford"):
        evaluate_window(
            original + stim.Circuit("S[T] 0"),
            window,
            post_select=False,
            output_qubits=window.block_qubits,
        )
    with pytest.raises(ValueError, match="ideal state"):
        evaluate_window(
            original + stim.Circuit("X 21"),
            window,
            post_select=False,
            output_qubits=window.block_qubits,
        )
    with pytest.raises(ValueError, match="number of qubits"):
        evaluate_window(original, window, post_select=True, output_qubits=range(8))
    with pytest.raises(NotImplementedError, match="decoder"):
        _steane_swap._check_window(dataclasses.replace(window, decoder=decoders.bp_osd()))
    with pytest.raises(NotImplementedError, match="decoder"):
        _steane_swap._check_window(
            get_steane_swap_consumer(
                codes.SteaneCode(),
                circuits.DepolarizingNoiseModel(0),
                decoder=decoders.lookup(max_weight=1),
            )
        )
    with pytest.raises(ValueError, match="five-step"):
        _steane_swap._check_window(
            get_steane_swap_consumer(
                codes.SteaneCode(), circuits.DepolarizingNoiseModel(0), basis="X"
            )
        )
    with pytest.raises(ValueError, match="five-step"):
        _steane_swap._check_window(dataclasses.replace(window, circuit=window.circuit * 2))
    with pytest.raises(NotImplementedError, match="operation"):
        _steane_swap._check_window(
            dataclasses.replace(window, circuit=window.circuit + stim.Circuit("Z[T] 0"))
        )
    with pytest.raises(NotImplementedError, match="feedback"):
        _steane_swap._check_window(
            dataclasses.replace(window, circuit=window.circuit + stim.Circuit("CX rec[-1] 0"))
        )


def test_wrong_logical_reference() -> None:
    """Reject a logical-one reference even when the circuit also prepares logical one."""
    window = get_steane_swap_consumer(codes.SteaneCode(), circuits.DepolarizingNoiseModel(0))
    assert window.block_qubits is not None
    wrong = window.block_preparation.copy()
    wrong.append("X", window.block_qubits)
    for circuit in (window.block_preparation, wrong):
        with pytest.raises(ValueError, match="ideal state"):
            evaluate_window(
                circuit,
                dataclasses.replace(window, block_preparation=wrong),
                post_select=True,
                output_qubits=window.block_qubits,
            )


@pytest.mark.parametrize("lookback", ["rec[-1]", "rec[-0]"])
def test_window_records_are_local(lookback: str) -> None:
    """A malformed observable must not pick up a preceding flag measurement."""
    window = get_steane_swap_consumer(codes.SteaneCode(), circuits.DepolarizingNoiseModel(0))
    assert window.block_qubits is not None
    prefix = stim.Circuit(f"OBSERVABLE_INCLUDE(0) {lookback}")
    malformed = dataclasses.replace(window, circuit=prefix + window.circuit)
    with pytest.raises(ValueError, match="earlier measurement"):
        evaluate_window(
            window.block_preparation + stim.Circuit("M(1) 0"),
            malformed,
            post_select=False,
            output_qubits=window.block_qubits,
        )


def test_joint_limits() -> None:
    """The limits on the window also apply to requests for bounds."""
    window = get_steane_swap_consumer(codes.SteaneCode(), circuits.DepolarizingNoiseModel(0))
    assert window.block_qubits is not None
    for noise, limit in [
        ("X_ERROR(0.25)" + " 21" * 513, "noise channels"),
        ("X_ERROR(1e-300)" + " 21" * 34, "joint denominator"),
    ]:
        noisy = dataclasses.replace(window, circuit=stim.Circuit(noise) + window.circuit)
        with pytest.raises(OverflowError, match=limit):
            evaluate_window(
                window.block_preparation,
                noisy,
                post_select=False,
                output_qubits=window.block_qubits,
                allow_bounds=True,
            )


def _noisy_window() -> Consumer:
    """Prepare the distance-five 4.8.8 color code and perturb two of the five readout steps."""
    faces = [
        (0, 1, 2, 3),
        (4, 5, 8, 9),
        (6, 7, 10, 11),
        (2, 3, 5, 6, 9, 10, 13, 14),
        (0, 2, 4, 5),
        (8, 9, 12, 13),
        (10, 11, 14, 15),
        (7, 11, 15, 16),
    ]
    checks = np.array([[int(i in face) for i in range(17)] for face in faces])
    code = codes.CSSCode(checks, checks)
    code.set_logical_ops([[1] * 17 + [0] * 17, [0] * 17 + [1] * 17])
    window = get_steane_swap_consumer(
        code, circuits.DepolarizingNoiseModel(0), correctable_weight=2
    )
    # Site 4 of the blocks starting at 34 and 51 is measured in X at entry and Z next.
    out = stim.Circuit()
    for op in window.circuit:
        assert isinstance(op, stim.CircuitInstruction)
        if op.name in ("M", "MX"):
            for target in op.targets_copy():
                out.append(op.name, [target], {38: 0.25, 55: 0.125}.get(target.value, 0))
        else:
            out.append(op)
    return dataclasses.replace(window, circuit=out)


def _prepare(window: Consumer, p: Fraction) -> stim.Circuit:
    """Reject the branch with X on both sites and apply independent joint noise afterwards."""
    circuit = window.block_preparation.copy()
    # The six blocks occupy wires 0 to 101.  Wire 102 flags X on the first two sites
    # of the fresh middle block, which starts at 51.
    circuit.append("R", [102])
    circuit.append("X_ERROR", [102], 0.25)
    circuit.append("CX", [102, 51, 102, 52])
    circuit.append("M", [102])
    circuit.append("DETECTOR", [stim.target_rec(-1)])
    circuit.append("DEPOLARIZE2", [51, 52], float(p))
    return circuit
