# SPDX-License-Identifier: Apache-2.0

"""Tests of failure conditional on the original circuit passing post-selection."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import stim

from qldpc import circuits, codes
from qldpc.experimental.circuits.benchmarking import (
    evaluate_preparation,
    evaluate_steane_swap,
    get_steane_swap_consumer,
)


def test_incoming_data_noise() -> None:
    """An incoming logical X changes the tracked Z parity but not the fresh block's flag."""
    code = codes.SteaneCode()
    ideal = circuits.DepolarizingNoiseModel(0)
    circuit = circuits.get_encoding_circuit(code)
    circuit += stim.Circuit("M(0.25) 7\nDETECTOR rec[-1]")
    noise = stim.Circuit("X_ERROR(1) 0 1 2 3 4 5 6")
    passed = Fraction(3, 4)
    assert evaluate_preparation(circuit, post_select=True)["acceptance"] == (passed, passed)
    for data_noise, failure in ((None, 0), (noise, 1)):
        result = evaluate_steane_swap(
            circuit, code, ideal, post_select=True, output_qubits=range(7), data_noise=data_noise
        )
        assert result == (passed, (failure, failure))


def test_joint_readout_and_handoff() -> None:
    """A flag and an output share a channel, so the passing probability alone is insufficient."""
    code = codes.SteaneCode()
    circuit = circuits.get_encoding_circuit(code)
    circuit += stim.Circuit("M(1) 8\nDETECTOR rec[-1]")  # Not selected.
    circuit += stim.Circuit("X_ERROR(1) 0\nDEPOLARIZE2(0.375) 7 1\nM 7\nDETECTOR rec[-1]")
    original = circuit.copy()
    result = evaluate_steane_swap(
        circuit, code, circuits.DepolarizingNoiseModel(0), output_qubits=range(7), post_select=[-1]
    )
    # Eight alternatives flip the flag.  Four of the seven others flip the second data bit.
    assert result == (Fraction(4, 5), (Fraction(1, 8), Fraction(1, 8)))
    assert circuit == original
    circuit += stim.Circuit("M(1) 8\nDETECTOR rec[-1]")
    assert evaluate_steane_swap(
        circuit, code, circuits.DepolarizingNoiseModel(0), output_qubits=range(7), post_select=True
    ) == (0, None)


def test_three_independent_sources() -> None:
    """The incoming data, the supplied block, and the readouts can all change the result."""
    code = codes.SteaneCode()
    order = (6, 0, 1, 2, 3, 4, 5)
    circuit = circuits.with_remapped_qubits(circuits.get_encoding_circuit(code), order)
    circuit.append("X_ERROR", [order[0]], 1)

    def noise(op: stim.CircuitInstruction) -> circuits.NoiseRule | None:
        if op.name == "M" and op.targets_copy()[0].value == 1:
            return circuits.NoiseRule(readout_error=0.25)
        return None

    # Steps two and four each decode the Z readout incorrectly if sites 0 and 1 both
    # flip.  The probabilities are 1/8 and 1/4, independently.  Exactly one must fail.
    result = evaluate_steane_swap(
        circuit,
        code,
        circuits.NoiseModel(rule_func=noise),
        output_qubits=order,
        post_select=True,
        data_noise=stim.Circuit("X_ERROR(0.5) 0"),
    )
    assert result == (1, (Fraction(5, 16), Fraction(5, 16)))


def test_fresh_block_faults() -> None:
    """The last fresh block has a syndrome even though no later step measures that block."""
    code = codes.SteaneCode()

    def noise(op: stim.CircuitInstruction) -> circuits.NoiseRule | None:
        if op.name == "CX" and op.targets_copy()[0].value in (0, 1):
            return circuits.NoiseRule(after=stim.Circuit("X_ERROR(0.5) 1"))
        return None

    # In steps one, three, and five the fresh block is the target.  Each time, both
    # faulty sites must flip for the Steane decoder to fail.  For step five the decoder
    # uses the syndrome from the final checks.  An odd number of decisions must be wrong.
    result = evaluate_steane_swap(
        circuits.get_encoding_circuit(code),
        code,
        circuits.NoiseModel(rule_func=noise),
        output_qubits=range(7),
        post_select=False,
    )
    assert result == (1, (Fraction(7, 16), Fraction(7, 16)))


def test_window_noise_and_bounds() -> None:
    """Fair independent readout errors leave the logical parity fair given each syndrome."""
    code = codes.SteaneCode()
    circuit = circuits.get_encoding_circuit(code)
    model = circuits.NoiseModel(readout_error=0.5)
    with pytest.raises(OverflowError, match="patterns"):
        evaluate_steane_swap(circuit, code, model, output_qubits=range(7), post_select=False)
    passed, interval = evaluate_steane_swap(
        circuit, code, model, output_qubits=range(7), post_select=False, allow_bounds=True
    )
    # MX and M steps use disjoint sets of independent readout errors.  Both parities are fair.
    assert passed == 1 and interval is not None
    assert 0 <= interval[0] <= Fraction(3, 4) <= interval[1] <= 1


def test_invalid_noise_and_code() -> None:
    code = codes.SteaneCode()
    circuit = circuits.get_encoding_circuit(code)
    model = circuits.DepolarizingNoiseModel(0)

    def evaluate(noise: Any) -> None:
        evaluate_steane_swap(
            circuit, code, model, output_qubits=range(7), post_select=True, data_noise=noise
        )

    with pytest.raises(TypeError, match="data_noise"):
        evaluate("X_ERROR(0.1) 0")
    with pytest.raises(ValueError, match="incoming"):
        evaluate(stim.Circuit("X_ERROR(1) 7"))
    for op in ("X 0", "M 0", "X_ERROR[T](0.25) 0", "REPEAT 10 {\nX_ERROR(0.25) 0\n}"):
        with pytest.raises(NotImplementedError):
            evaluate(stim.Circuit(op))
    with pytest.raises(OverflowError, match="targets"):
        evaluate(stim.Circuit("X_ERROR(1)" + " 0" * 1025))
    with pytest.raises(ValueError, match="one logical"):
        evaluate_steane_swap(
            circuit, codes.ToricCode(4), model, output_qubits=range(7), post_select=False
        )
    with pytest.raises(OverflowError, match="window qubits"):
        evaluate_steane_swap(
            circuit, codes.SurfaceCode(5), model, output_qubits=range(7), post_select=False
        )
    redundant = np.zeros((1025, 7), dtype=int)
    with pytest.raises(OverflowError, match="input code checks"):
        evaluate_steane_swap(
            circuit,
            codes.CSSCode(redundant, redundant),
            model,
            output_qubits=range(7),
            post_select=False,
        )


@pytest.mark.parametrize(
    ("fragment", "limit"),
    [
        ("X_ERROR(0.25)" + " 0 1" * 4096, "window targets"),
        ("X_ERROR(0.25)" + " 1" * 513, "noise channels"),
        # Seven inline readout errors bring the total to 513 channels.
        ("X_ERROR(0.25)" + " 1" * 506, "noise channels"),
    ],
)
def test_oversized_first_step(fragment: str, limit: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop before building more steps if the first already exceeds the window limit."""
    code = codes.SteaneCode()
    rule = circuits.NoiseRule(after=stim.Circuit(fragment))
    measurements: set[str] = set()
    remapped = []
    remap = circuits.with_remapped_qubits

    def record_remap(circuit: stim.Circuit, *args: Any, **kwargs: Any) -> stim.Circuit:
        if any(op.name == "X_ERROR" for op in circuit):
            remapped.append(circuit.num_qubits)
        return remap(circuit, *args, **kwargs)

    def noise(op: stim.CircuitInstruction) -> circuits.NoiseRule | None:
        if op.name in ("M", "MX"):
            measurements.add(op.name)
            return circuits.NoiseRule(readout_error=0.125)
        if op.name == "CX" and op.targets_copy()[0].value == 0:
            return rule
        return None

    monkeypatch.setattr(circuits, "with_remapped_qubits", record_remap)
    model = circuits.NoiseModel(rule_func=noise)
    with pytest.raises(OverflowError, match=limit):
        evaluate_steane_swap(
            circuits.get_encoding_circuit(code),
            code,
            model,
            output_qubits=range(7),
            post_select=True,
        )
    # The first step measures X and the second measures Z.
    assert measurements == {"MX"}
    assert not remapped

    # Sampled consumers do not use the evaluation budget.
    get_steane_swap_consumer(code, model)
    assert remapped and measurements == {"M", "MX"}


def test_cumulative_step_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count each pair as one channel, and stop before remapping the step crossing the limit."""
    code = codes.SteaneCode()
    circuit = circuits.get_encoding_circuit(code)
    remap = circuits.with_remapped_qubits
    noisy_steps: list[int] = []

    def record_remap(step: stim.Circuit, *args: Any, **kwargs: Any) -> stim.Circuit:
        for op in step:
            if op.name == "DEPOLARIZE2":
                noisy_steps.append(len(op.target_groups()))
        return remap(step, *args, **kwargs)

    def evaluate(pairs: int) -> tuple[Fraction, tuple[Fraction, Fraction] | None]:
        # Only steps two and four have the fresh block as control.  Noise acts at one
        # coordinate only, so the decoder corrects it regardless of how many flips occur.
        rule = circuits.NoiseRule(after=stim.Circuit("DEPOLARIZE2(0.25)" + " 0 1" * pairs))
        model = circuits.NoiseModel(
            rule_func=lambda op: (
                rule if op.name == "CX" and op.targets_copy()[0].value == 7 else None
            )
        )
        return evaluate_steane_swap(circuit, code, model, output_qubits=range(7), post_select=True)

    monkeypatch.setattr(circuits, "with_remapped_qubits", record_remap)
    assert evaluate(256) == (1, (0, 0))
    assert noisy_steps == [256, 256]
    noisy_steps.clear()
    with pytest.raises(OverflowError, match="noise channels"):
        evaluate(257)
    assert noisy_steps == [257]


def test_joint_limit_requires_passing_runs() -> None:
    """The channel limit does not apply when the joint calculation is skipped."""
    code = codes.SteaneCode()
    circuit = circuits.get_encoding_circuit(code)
    circuit += stim.Circuit("M(1) 7\nDETECTOR rec[-1]")
    rule = circuits.NoiseRule(after=stim.Circuit("X_ERROR(0.25)" + " 1" * 513))
    model = circuits.NoiseModel(
        rule_func=lambda op: rule if op.name == "CX" and op.targets_copy()[0].value == 0 else None
    )
    assert evaluate_steane_swap(circuit, code, model, output_qubits=range(7), post_select=True) == (
        0,
        None,
    )
