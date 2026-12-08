# SPDX-License-Identifier: Apache-2.0

"""Enumerate the circuit errors of a noisy circuit: the non-identity outcomes of its noise channels.

A stochastic Pauli noise instruction of stim applies an independent Pauli channel to each of its
target groups: for example, ``DEPOLARIZE1(p) 0 1`` applies one channel to qubit 0 and another to
qubit 1.  Each channel applies one Pauli string, chosen at random, at its location in the circuit.
A *circuit error* is one outcome of one channel whose Pauli string is not the identity, and it is
recorded by its Pauli string, its location, its channel, and its probability.  The circuit errors
of one channel are mutually exclusive, and the probability that the channel applies none of them is
one minus the sum of their probabilities.  Different channels are independent.
"""

from __future__ import annotations

import dataclasses

import stim

from qldpc.circuits.noise_model.channels import _PAULI_CHANNEL_1_ORDER, _PAULI_CHANNEL_2_ORDER

# The X and Z bits of each Pauli letter, as the values 1 (X), 2 (Z), and 3 (both), and the letter of
# each such value.
_LETTER_BITS = {"I": 0, "X": 1, "Y": 3, "Z": 2}
_BITS_TO_LETTER = "IXZY"
# Noise channels that have no effect.
_IDENTITY_CHANNELS = frozenset({"I_ERROR", "II_ERROR"})
# Noise instructions whose outcomes are not independent Pauli channels: they depend on earlier
# outcomes, or are flagged by measurement records.
_UNSUPPORTED = frozenset({"ELSE_CORRELATED_ERROR", "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"})

####################################################################################################
# circuit errors


@dataclasses.dataclass(frozen=True)
class CircuitError:
    """One outcome of one noise channel of a circuit, whose Pauli string is not the identity.

    The circuit error applies, up to phase, the Pauli string with the letters ``letters`` on the
    qubits ``qubits``, at its location, after the instructions before it.

    Attributes:
        location: The index of the noise instruction in the flattened circuit, as in
            ``circuit.flattened()[location]``.
        channel: The index of the channel of the circuit error among all channels of the circuit,
            which are the target groups of its noise instructions other than ``I_ERROR`` and
            ``II_ERROR``, in the order of ``get_circuit_errors``.
        probability: The probability of this outcome of its channel.
        qubits: The qubits on which the Pauli string acts, in increasing order.
        letters: The letter, ``X``, ``Y``, or ``Z``, of the Pauli string on each of ``qubits``.
    """

    location: int
    channel: int
    probability: float
    qubits: tuple[int, ...]
    letters: str


def get_circuit_errors(circuit: stim.Circuit) -> list[CircuitError]:
    """List the circuit errors of a circuit: the non-identity outcomes of its noise channels.

    Each target group of a noise instruction is an independent channel, whose outcomes are mutually
    exclusive (see the module docstring), and circuit errors record the index of their channel.
    Circuit errors are listed in the order of their instructions in the flattened circuit, then of
    the target groups of each instruction, then of the outcomes of each channel in the order of the
    arguments of ``PAULI_CHANNEL_1`` or ``PAULI_CHANNEL_2``: ``X, Y, Z`` for one-qubit channels and
    ``IX, IY, IZ, XI, ..., ZZ`` for two-qubit channels, with the first letter on the first qubit of
    the target group.

    Supported noise instructions are ``X_ERROR``, ``Y_ERROR``, ``Z_ERROR``, ``DEPOLARIZE1`` (each
    outcome with probability ``p/3``), ``PAULI_CHANNEL_1``, ``DEPOLARIZE2`` (each outcome with
    probability ``p/15``), ``PAULI_CHANNEL_2``, and ``E`` (``CORRELATED_ERROR``).  The Pauli string
    of an outcome is the product, up to phase, of its letters, which may act on the same qubit, as
    in ``E(p) X0 Z0``.  Outcomes with probability zero, or whose Pauli string is the identity, as in
    ``E(p) X0 X0``, are skipped, and ``I_ERROR`` and ``II_ERROR`` have no circuit errors.

    Args:
        circuit: A stim circuit.  Instructions other than noise, including noiseless measurements,
            are ignored.

    Returns:
        The circuit errors of the circuit.

    Raises:
        ValueError: If the circuit has ``ELSE_CORRELATED_ERROR``, heralded noise, or a measurement
            with a readout error.  See ``to_deferred_measurement_form`` in
            ``qldpc.experimental.circuits.transforms``, which turns readout errors into ``X_ERROR``
            instructions.
    """
    errors = []
    channel = -1
    for location, instruction in enumerate(circuit.flattened()):
        # reject unsupported noise and noisy measurements, and skip instructions that cannot have
        # circuit errors
        name = instruction.name
        data = stim.gate_data(name)
        arguments = instruction.gate_args_copy()
        if name in _UNSUPPORTED:
            raise ValueError(f"Instruction is not supported: {instruction}")
        if data.produces_measurements:
            if arguments and arguments[0]:
                raise ValueError(
                    f"Noisy measurements are not supported: {instruction}; see "
                    "transforms.to_deferred_measurement_form, which turns readout errors into "
                    "X_ERROR instructions"
                )
            continue
        if not data.is_noisy_gate or name in _IDENTITY_CHANNELS:
            continue

        # list the non-identity outcomes of each channel of the instruction
        for group in instruction.target_groups():
            channel += 1
            qubits = [target.value for target in group]
            if name == "E":
                outcomes = [(arguments[0], "".join(target.pauli_type for target in group))]
            else:
                outcomes = _get_outcomes(name, arguments)
            for probability, letters in outcomes:
                if probability:
                    support, product = _multiply_letters(qubits, letters)
                    if support:
                        errors.append(
                            CircuitError(location, channel, probability, support, product)
                        )
    return errors


def _get_outcomes(name: str, arguments: list[float]) -> list[tuple[float, str]]:
    """The probabilities and Pauli letters of the outcomes of a channel on one target group."""
    if name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
        return [(arguments[0], name[0])]
    if name == "DEPOLARIZE1":
        return [(arguments[0] / 3, letter) for letter in _PAULI_CHANNEL_1_ORDER]
    if name == "DEPOLARIZE2":
        return [(arguments[0] / 15, pair) for pair in _PAULI_CHANNEL_2_ORDER]
    if name == "PAULI_CHANNEL_1":
        return list(zip(arguments, _PAULI_CHANNEL_1_ORDER))
    assert name == "PAULI_CHANNEL_2", name
    return list(zip(arguments, _PAULI_CHANNEL_2_ORDER))


def _multiply_letters(qubits: list[int], letters: str) -> tuple[tuple[int, ...], str]:
    """The product, up to phase, of Pauli letters on qubits, which may repeat.

    Returns:
        The qubits on which the product acts, in increasing order, and its letter on each.
    """
    # the X and Z bits of the product on each qubit, as in _LETTER_BITS
    products: dict[int, int] = {}
    for qubit, letter in zip(qubits, letters):
        products[qubit] = products.get(qubit, 0) ^ _LETTER_BITS[letter]
    support = tuple(sorted(qubit for qubit, bits in products.items() if bits))
    return support, "".join(_BITS_TO_LETTER[products[qubit]] for qubit in support)
