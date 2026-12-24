# SPDX-License-Identifier: Apache-2.0

"""Compute the probability that a Clifford+T circuit with Pauli noise passes post-selection."""

from __future__ import annotations

import itertools
from fractions import Fraction
from typing import NamedTuple, TypeAlias

import stim

from qldpc.circuits.noise_model.channels import _PAULI_CHANNEL_1_ORDER, _PAULI_CHANNEL_2_ORDER
from qldpc.experimental.objects import _packed_circuits as packed

from ..transforms import deferred_measurement as deferred
from . import _commuting_acceptance

_ORDERS = {
    "X_ERROR": ("X",),
    "Y_ERROR": ("Y",),
    "Z_ERROR": ("Z",),
    "DEPOLARIZE1": _PAULI_CHANNEL_1_ORDER,
    "DEPOLARIZE2": _PAULI_CHANNEL_2_ORDER,
}


class _Rotation(NamedTuple):
    axis: stim.PauliString
    is_t: bool


_Channel = list[tuple[Fraction, stim.PauliString]]
_Operation: TypeAlias = stim.CircuitInstruction | _Rotation | _Channel

####################################################################################################
# signed detector characters


def get_signed_acceptance_probability(circuit: stim.Circuit, selected: tuple[int, ...]) -> Fraction:
    """Return the probability that every selected detector has its noiseless parity.

    The caller has checked the instructions, tags, and selection.  Individual records need not be
    deterministic, even when their selected parity is.  Retaining the record wires accounts for
    dephasing by measurements that no selected detector references.
    """
    if len(selected) > 14:
        raise OverflowError("Signed acceptance supports at most 14 selected detectors")
    instructions = deferred._get_deferred_measurement_instructions(circuit)
    width = deferred._get_num_qubits(instructions)
    if width > 256:
        raise OverflowError("Signed acceptance supports at most 256 deferred qubits")
    operations, detectors = _get_problem(instructions)

    # Form the selected parities on the deferred record wires.
    checks = []
    for index in selected:
        check = stim.PauliString(width)
        for qubit in detectors[index]:
            check[qubit] = 3 ^ check[qubit]  # Z twice cancels.
        checks.append(check)
    if not _fits_direct_budget(operations, len(selected)):
        return _commuting_acceptance.get_commuting_acceptance_probability(operations, checks)

    # Choose each sign so that a passing run gives eigenvalue +1 for that detector.
    for position, (index, check) in enumerate(zip(selected, checks, strict=True)):
        rational, radical = _expectation(check, operations, noisy=False)
        if radical or abs(rational) != 1:
            raise ValueError(f"Detector {index} is not deterministic in the ideal circuit")
        checks[position] = int(rational) * check

    # Expand the product of the commuting projectors (I + check)/2.  Irrational terms in
    # individual expectations can cancel in the sum.
    total, remainder = Fraction(1), Fraction()
    for size in range(1, len(checks) + 1):
        for subset in itertools.combinations(checks, size):
            parity = stim.PauliString(width)
            for check in subset:
                parity *= check
            rational, radical = _expectation(parity, operations, noisy=True)
            total += rational
            remainder += radical
    if remainder:
        raise ValueError("The exact acceptance probability is irrational")
    return total / (1 << len(checks))


def _expectation(
    parity: stim.PauliString, operations: list[_Operation], *, noisy: bool
) -> tuple[Fraction, Fraction]:
    """Return a, b for the expectation a + b/sqrt(2), visiting branches depth first."""
    coefficients = [Fraction(), Fraction()]

    def visit(start: int, pauli: stim.PauliString, weight: Fraction, splits: int) -> None:
        # Pull back by each adjoint channel.  For an anticommuting axis A, the pullback of P
        # through a T rotation is (P + iAP)/sqrt(2), and through an S rotation just iAP.
        for index in range(start, len(operations)):
            op = operations[index]
            if isinstance(op, stim.CircuitInstruction):
                pauli = pauli.before(op)
            elif isinstance(op, _Rotation):
                if not op.axis.commutes(pauli):
                    if op.is_t:
                        splits += 1
                        visit(index + 1, pauli, weight, splits)
                    pauli = 1j * op.axis * pauli
            elif noisy:
                # A channel flips the sign exactly on its mutually exclusive anticommuting
                # outcomes.  All other outcomes, including identity, keep it.
                flips = sum((p for p, error in op if not error.commutes(pauli)), Fraction())
                weight *= 1 - 2 * flips

        # Every wire, including discarded systems and deferred records, starts in |0>.
        if not pauli.pauli_indices("XY"):
            coefficients[splits % 2] += int(pauli.sign.real) * weight / (1 << (splits // 2))

    visit(0, parity, Fraction(1), 0)
    return coefficients[0], coefficients[1]


####################################################################################################
# circuit and cost model


def _get_problem(
    instructions: list[deferred._CircuitInstruction],
) -> tuple[list[_Operation], list[list[int]]]:
    """Return operations in reverse order and detector record wires in circuit order."""
    records: list[int] = []
    detectors = []
    operations: list[_Operation] = []
    for item in instructions:
        name = item.name
        if name == "M":
            records.extend(target.value for target in item.targets)
        elif name == "DETECTOR":
            detectors.append([records[target.value] for target in item.targets])
        elif name in packed._ROTATION_SIGNS:
            instruction = item.to_stim()
            for group in instruction.target_groups():
                axis = packed._ROTATION_SIGNS[name] * packed._get_axis(instruction, group)
                operations.append(_Rotation(axis, packed._has_t_tag(instruction)))
        elif stim.gate_data(name).is_unitary:
            operations.append(item.to_stim())
        else:
            for targets in item.groups:
                operations.append(_get_channel(name, item.arguments[0], targets))
    operations.reverse()
    return operations, detectors


def _get_channel(
    name: str, probability: float, targets: tuple[deferred._GateTarget, ...]
) -> _Channel:
    """Read one categorical channel without rounding its outcome probabilities."""
    qubits = [target.value for target in targets]
    order = _ORDERS[name]
    mass = Fraction(probability) / len(order)
    return [(mass, stim.PauliString(dict(zip(qubits, letters, strict=True)))) for letters in order]


def _fits_direct_budget(operations: list[_Operation], count: int) -> bool:
    """Whether all ideal checks and noisy characters fit the direct branching budget."""
    # Charge for every target of a fused Clifford and every outcome of a channel.  A common
    # denominator per channel divides the largest denominator (binary masses or equal shares).
    steps = 1 + count
    bits = rotations = 0
    for op in operations:
        if isinstance(op, stim.CircuitInstruction):
            steps += 1 + len(op.targets_copy())
        elif isinstance(op, _Rotation):
            steps += 1
            rotations += op.is_t
        else:
            steps += len(op)
            bits += max(p.denominator.bit_length() for p, _ in op)
    work = ((count + (1 << count)) << rotations) * steps
    return count <= 12 and bits <= 8192 and work <= 500_000
