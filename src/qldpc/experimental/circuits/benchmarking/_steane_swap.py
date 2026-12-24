# SPDX-License-Identifier: Apache-2.0

"""Joint post-selection and decoded failure in a five-step Steane-swap window."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from fractions import Fraction

import numpy as np
import stim

from qldpc import circuits
from qldpc.objects import Pauli

from . import acceptance
from .consumers import Consumer, _check_same_state, _SteaneSwapDecoder
from .residual_weights import _validate_indices

# A stage combines at most 256 retained patterns with 16 outcomes.  The combined limits of
# 512 channels and 32,768 denominator bits cap the work and the size of each integer.
_MAX_PATTERNS = 256
MAX_CHANNELS = 512


def evaluate_window(
    circuit: stim.Circuit,
    window: Consumer,
    *,
    post_select: bool | Collection[int],
    output_qubits: Sequence[int],
    allow_bounds: bool = False,
) -> tuple[Fraction, tuple[Fraction, Fraction] | None]:
    """Return the exact probability of passing and bounds on failure conditional on passing.

    Only detectors in the original circuit participate in post-selection.  The uncorrected output
    replaces the fresh logical zero entering the third step of a five-step Steane-swap window.
    ``output_qubits`` lists the circuit's output wires in the order of ``window.block_qubits``.
    The window fails if its default per-step decoder mispredicts either the logical X or the
    logical Z parity.

    Return ``(0, None)`` when no run passes.  Otherwise, return equal endpoints or raise
    OverflowError unless ``allow_bounds`` explicitly permits an interval.
    """
    if not isinstance(allow_bounds, bool):
        raise TypeError("allow_bounds must be a bool")
    circuit, selected, has_t = acceptance._prepare(circuit, post_select)
    if has_t:
        raise NotImplementedError("The Steane-swap calculation requires a Clifford circuit")
    decoder = _check_window(window)

    # Check the physical handoff before using the ideal detector and observable references.
    assert window.block_qubits is not None
    if len(output_qubits) != len(window.block_qubits):
        raise ValueError("The output and the window block must have the same number of qubits")
    qubits = _validate_indices(output_qubits, circuit.num_qubits)
    # Check both circuits against the code, not just against each other: both could prepare
    # the same wrong logical state.
    stabilizers = [
        stim.PauliString("".join(axis if bit else "_" for bit in row))
        for axis, rows in (
            ("X", decoder._checks[Pauli.X]),
            ("Z", decoder._checks[Pauli.Z]),
            ("Z", decoder._logicals[Pauli.Z]),
        )
        for row in rows
    ]
    _check_same_state(window.block_preparation, window.block_qubits, stabilizers)
    ideal = stim.Circuit()
    for op in circuit.without_noise():
        if op.name != "DETECTOR":
            ideal.append(op)
    _check_same_state(ideal, qubits, stabilizers)
    passed = acceptance._clifford_acceptance(circuit, selected)
    if not passed:
        return passed, None

    # Only the output block may overlap the consumer.  Move every other preparation wire,
    # including measured ancillas, beyond all the qubits of the window.
    mapping = dict(zip(qubits, window.block_qubits, strict=True))
    rest = sorted(set(range(circuit.num_qubits)) - set(qubits))
    start = max(window.circuit.num_qubits, window.block_preparation.num_qubits)
    mapping.update((q, start + i) for i, q in enumerate(rest))
    combined = circuits.with_remapped_qubits(circuit, mapping) + window.circuit
    indices = selected + tuple(range(circuit.num_detectors, combined.num_detectors))
    draws = acceptance._clifford_draws(combined, indices, MAX_CHANNELS)
    return passed, _conditional_failure(draws, len(selected), decoder, passed, allow_bounds)


def check_window_part(part: stim.Circuit) -> int:
    """Check a step, ideal block circuit, or assembled window and count its noise channels."""
    acceptance._limit(len(part), 2048, "window instructions")
    acceptance._limit(part.num_qubits, 128, "window qubits")
    acceptance._limit(part.num_measurements, 128, "window measurements")
    supported = (
        acceptance._GATES | acceptance._NOISE | {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "MPP"}
    )
    targets = measurements = channels = 0
    for op in part:
        if isinstance(op, stim.CircuitRepeatBlock) or op.tag or op.name not in supported:
            raise NotImplementedError("Unsupported operation in Steane-swap window")
        operands = op.targets_copy()
        if op.name in acceptance._GATES and not all(t.is_qubit_target for t in operands):
            raise NotImplementedError("The window cannot use feedback or sweep bits")
        # A window reference must not reach back into the original circuit.
        if any(
            t.is_measurement_record_target and not -measurements <= t.value < 0 for t in operands
        ):
            raise ValueError("A record reference must name an earlier measurement in the window")
        measurements += op.num_measurements
        targets += len(operands)
        acceptance._limit(targets, 8192, "window targets")
        if op.name in acceptance._NOISE:
            channels += len(op.target_groups())
        elif op.num_measurements and op.gate_args_copy():
            channels += op.num_measurements
    return channels


def _check_window(window: Consumer) -> _SteaneSwapDecoder:
    """Check the supported subset of windows from get_steane_swap_consumer."""
    decoder = window.decoder
    if not isinstance(decoder, _SteaneSwapDecoder) or decoder._decoders:
        raise NotImplementedError("Expected the default per-step Steane-swap decoder")
    x, z = Pauli.X, Pauli.Z
    if (
        decoder._syndrome_types != [x, z, x, z, x, x, z]
        or decoder._dimension != 1
        or window.block_preparation.num_detectors
        or window.block_preparation.num_observables
        or window.circuit.num_observables != 2
        or window.circuit.num_detectors != sum(decoder._syndrome_sizes)
    ):
        raise ValueError("Expected a five-step window for a single logical zero")

    check_window_part(window.block_preparation)
    check_window_part(window.circuit)
    return decoder


def _conditional_failure(
    draws: list[tuple[float, list[int]]],
    num_selected: int,
    decoder: _SteaneSwapDecoder,
    passed: Fraction,
    allow_bounds: bool,
) -> tuple[Fraction, Fraction]:
    """Combine flip patterns by XOR and sum the probabilities of identical patterns.

    For a channel with error probability a/b and m equally likely errors, multiply the common
    denominator by m*b.  The identity contributes weight m*(b-a) and each error weight a.
    When truncating, keep the patterns with the largest retained masses at each step.
    """
    denominator = 1
    table = {0: 1}
    for p, generators in draws:
        if not p or not any(generators):
            continue
        # Include repeated masks: distinct physical outcomes can have the same effect.
        masks = [0]
        for generator in generators:
            masks += [mask ^ generator for mask in masks]
        m = len(masks) - 1
        a, b = p.as_integer_ratio()
        denominator *= m * b
        acceptance._limit(denominator.bit_length(), 32768, "joint denominator bits")
        updated: defaultdict[int, int] = defaultdict(int)
        for pattern, mass in table.items():
            if a != b:
                updated[pattern] += mass * ((b - a) * m)
            other = mass * a
            for mask in masks[1:]:
                updated[pattern ^ mask] += other

        if len(updated) > _MAX_PATTERNS:
            if not allow_bounds:
                raise OverflowError("Too many joint detector and observable flip patterns")
            table = dict(sorted(updated.items(), key=lambda pair: -pair[1])[:_MAX_PATTERNS])
        else:
            table = updated

    # The low bits are the original selected detectors, not decoder inputs.  No syndrome
    # or raw logical flip from the window participates in post-selection.
    flags = (1 << num_selected) - 1
    kept = [(x >> num_selected, w) for x, w in table.items() if not x & flags]
    n = sum(decoder._syndrome_sizes)
    syndromes = np.array([[(x >> i) & 1 for i in range(n)] for x, _ in kept], dtype=int)
    failed = succeeded = 0
    if kept:
        predictions = decoder.decode_observables_batch(syndromes)
        for (x, w), (first, second) in zip(kept, predictions, strict=True):
            if (x >> n) != (int(first) | (int(second) << 1)):
                failed += w
            else:
                succeeded += w

    # Every untracked accepted history may have succeeded or failed.  Bound each possibility
    # using the exact acceptance, not the retained mass.
    lower = Fraction(failed, denominator) / passed
    upper = 1 - Fraction(succeeded, denominator) / passed
    assert 0 <= lower <= upper <= 1 and (allow_bounds or lower == upper)
    return lower, upper
