# SPDX-License-Identifier: Apache-2.0

"""Evaluate a noisy circuit that supplies a logical zero to a Steane-swap window."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from fractions import Fraction

import stim

from qldpc import circuits, codes
from qldpc.objects import Pauli

from . import acceptance, consumers
from ._steane_swap import MAX_CHANNELS, check_window_part, evaluate_window


def evaluate_steane_swap(
    circuit: stim.Circuit,
    code: codes.CSSCode,
    noise_model: circuits.NoiseModel,
    *,
    output_qubits: Sequence[int],
    post_select: bool | Collection[int],
    data_noise: stim.Circuit | None = None,
    allow_bounds: bool = False,
) -> tuple[Fraction, tuple[Fraction, Fraction] | None]:
    """Compute the probability of passing post-selection and the risk of a decoded memory error.

    This API is provisional.  A passing run supplies its output directly to the third step of
    the five-step window of ``get_steane_swap_consumer`` with ``basis="Z"``.  No correction
    intervenes.  The window fails if its default per-step decoder mispredicts either logical
    parity, X or Z.  The failure probability is for one window, not one step.

    Args:
        circuit: A noisy Clifford circuit that ideally prepares logical zero.  The Clifford
            restrictions of ``evaluate_preparation`` apply.
        code: A CSS stabilizer code on qubits with one logical qubit.
        noise_model: Noise on each step of the window, not on the supplied circuit.  In each
            step the model sees the current block on sites 0 through n-1 and the fresh block
            on n through 2n-1, where n is the code length.  The other fresh blocks are prepared
            without noise and the final check measurements are ideal.  Step noise must use
            inline readout flips or the Pauli channels listed under ``data_noise``.
        output_qubits: The circuit's output wires in the physical order of the code.
        post_select: Detectors of ``circuit`` to select, as in ``evaluate_preparation``.
            No window detector is used for post-selection.
        data_noise: Optional Pauli noise on sites 0 through ``len(code) - 1`` of the incoming
            data block, after recording its logical reference and before the first step.  Use
            only X_ERROR, Y_ERROR, Z_ERROR, DEPOLARIZE1, or DEPOLARIZE2.  These errors are
            independent of the circuit and step noise.  By default the data enter without
            error.  The calculation models no wait for a passing run.
        allow_bounds: If True, permit rigorous bounds when the joint distribution exceeds
            the table limit.  Otherwise require an exact answer.

    Returns:
        The exact probability of passing and a pair of lower and upper bounds on the probability
        of window failure conditional on passing.  The bounds coincide for an exact result.  If
        no run passes, the second result is None.  Probabilities use the stored binary parameters
        of the circuit and noise instructions.

    The calculation retains at most 256 joint patterns of detector and logical flips after each
    channel.  With bounds enabled, it keeps the largest masses and counts any missing passing
    mass as failure for the upper bound and success for the lower bound.  Even with bounds,
    the function can raise OverflowError for other limits, including 128 qubits in the six
    blocks, 2,048 input code checks including redundant rows, 512 noise channels in total,
    and 32,768 bits in the joint denominator.  The function checks each noisy step before
    remapping its qubits.  The limits do not bound the memory the noise model uses to generate
    a step or the memory needed to read a single Stim instruction.  Unsupported noise
    instructions raise NotImplementedError.

    Example:
        A noiseless Steane circuit supplies an error-free block::

            code = codes.SteaneCode()
            passed, failure = evaluate_steane_swap(
                circuits.get_encoding_circuit(code), code, circuits.DepolarizingNoiseModel(0),
                output_qubits=range(7), post_select=True,
            )
            assert passed == 1 and failure == (0, 0)
    """
    # Check the raw sizes before testing commutation, which can form a matrix with one
    # entry for each X and Z check pair, including redundant checks.
    if isinstance(code, codes.CSSCode):
        acceptance._limit(6 * len(code), 128, "window qubits")
        acceptance._limit(code.num_checks, 2048, "input code checks")
    consumers._check_steane_swap_code(code)
    if code.dimension != 1:
        raise ValueError("Expected a code with one logical qubit")
    if data_noise is not None:
        _check_data_noise(data_noise, len(code))

    # Reject an oversized step before remapping its targets and building the remaining steps.
    channels = 0

    def add_noise(step: stim.Circuit) -> stim.Circuit:
        nonlocal channels
        noisy = noise_model.noisy_circuit(step)
        previous = channels
        channels += check_window_part(noisy)
        if previous <= MAX_CHANNELS < channels:
            # Check acceptance early only when the steps alone exceed the joint channel limit.
            # If no run passes, we still validate the window and state but need no joint sum.
            checked, selected, has_t = acceptance._prepare(circuit, post_select)
            if not has_t and acceptance._clifford_acceptance(checked, selected):
                acceptance._limit(channels, MAX_CHANNELS, "noise channels")
        return noisy

    ideal, steps, block, bases = consumers._get_steane_swap_window(
        code,
        add_noise,
        Pauli.Z,
        consumers._NUM_STEPS_BEFORE_ENTRY,
        consumers._NUM_STEPS_AFTER_ENTRY,
        data_noise=data_noise,
    )
    window = consumers.Consumer(
        ideal, steps, consumers._SteaneSwapDecoder(code, bases), block_qubits=block
    )
    return evaluate_window(
        circuit,
        window,
        output_qubits=output_qubits,
        post_select=post_select,
        allow_bounds=allow_bounds,
    )


def _check_data_noise(data_noise: stim.Circuit, width: int) -> None:
    if not isinstance(data_noise, stim.Circuit):
        raise TypeError("data_noise must be a Stim circuit")
    if data_noise.num_qubits > width:
        raise ValueError("data_noise must act only on the incoming data block")
    acceptance._limit(len(data_noise), 512, "data noise instructions")
    targets = 0
    for op in data_noise:
        if isinstance(op, stim.CircuitRepeatBlock) or op.tag or op.name not in acceptance._NOISE:
            raise NotImplementedError("Expected only untagged Pauli noise on the incoming data")
        targets += len(op.targets_copy())
        acceptance._limit(targets, 1024, "data noise targets")
