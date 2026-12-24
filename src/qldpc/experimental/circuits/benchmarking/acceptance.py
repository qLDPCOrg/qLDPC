# SPDX-License-Identifier: Apache-2.0

"""Compute the exact probability that a run of a noisy circuit passes post-selection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from fractions import Fraction
from functools import reduce
from operator import or_

import stim

from qldpc.circuits._post_selection import get_selected_detectors
from qldpc.circuits.bookkeeping import DetectorRecord
from qldpc.experimental.objects import _packed_circuits as packed

from ._signed_acceptance import get_signed_acceptance_probability

_GATES = {"I", "X", "Y", "Z", "H", "S", "S_DAG", "CX", "CZ", "R", "RX", "M", "MX"}
_NOISE = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"}
_Span = tuple[int, ...]  # All detector flip masks in a single channel's span, including zero.
_Masses = dict[int, int]  # Numerators by flip mask, with a common denominator.


def evaluate_preparation(
    circuit: stim.Circuit, *, post_select: bool | Collection[int]
) -> dict[str, tuple[Fraction, Fraction]]:
    """Compute the exact probability that a run of the circuit passes post-selection.

    This API is provisional.

    A run passes if every selected detector parity matches its noiseless value, which need not
    be zero.  The parity must be deterministic without noise even if the individual measurements
    are random.  Passing does not guarantee an error-free output state.

    Set ``post_select`` to True for all detectors, False for none, or a collection of detector
    indices.  Indices count from zero or, if negative, back from the end.  Duplicate indices
    do not change the probability.  The function adds no flags.  With no detectors selected,
    every run passes, but the function still checks the input.

    The result under ``"acceptance"`` is a pair of equal bounds.  Both give the exact probability
    for the noise parameters stored in the circuit, accounting for any number of faults.  Each
    noise instruction acts independently on each target group.  For example, for each pair
    a two-qubit depolarizing channel applies either the identity or one of the 15 nonidentity
    Pauli operators.  A single error can flip several detector parities together.

    Use a flat Stim circuit with qubit gates I, X, Y, Z, H, S, S_DAG, CX, CZ, R, RX,
    M, and MX.  Supported annotations are TICK and DETECTOR.  Noise may be inline readout flips,
    X_ERROR, Y_ERROR, Z_ERROR, DEPOLARIZE1, or DEPOLARIZE2.  A fault with probability one still
    counts as noise.

    With a ``T`` or ``T:<label>`` tag, S and SPP rotate by π/4 about Z and the specified Pauli
    product, respectively.  Tagged S_DAG and SPP_DAG apply the inverse rotations.  Each inverted
    Pauli target negates the axis, as in ``RotatedPauliString``.  A qubit may appear in several
    products but only once per product.  No other tags or untagged SPP or SPP_DAG are supported.

    With these rotations the probability of passing post-selection can be irrational even when
    the noise probabilities are rational.  Irrational terms in individual expectations can cancel.
    If the final joint probability is irrational, the function raises ValueError rather than
    rounding the result.

    The circuit may use at most 128 qubits, counting gaps in the numbering, and produce at most
    128 measurement results.  It may contain at most 128 detectors.  You can select up to 32
    detectors for a Clifford circuit or 12 for a circuit with tagged rotations.  The work can
    grow exponentially with the number of selected detectors and tagged rotations.
    The function raises OverflowError if the input counts, integer widths, table sizes, or
    number of operations needed for the calculation exceed their limits.  These limits do not
    bound the memory needed to read one Stim instruction.  Unsupported operations raise
    NotImplementedError unless an input check fails first.
    """
    if not isinstance(circuit, stim.Circuit):
        raise TypeError("Expected a stim.Circuit")
    if isinstance(post_select, str) or not isinstance(post_select, (bool, Collection)):
        raise TypeError("post_select must be a bool or a collection of detector indices")
    if not isinstance(post_select, bool):
        _limit(len(post_select), 2048, "selection entries")
    _limit(len(circuit), 512, "instructions")
    _limit(circuit.num_detectors, 128, "detectors")
    record = DetectorRecord({"prep": range(circuit.num_detectors)})
    selected = get_selected_detectors(post_select, record)
    has_t = _check_circuit(circuit)
    if has_t:
        probability = get_signed_acceptance_probability(circuit, selected)
    else:
        probability = _clifford_acceptance(circuit, selected)
    return {"acceptance": (probability, probability)}


def _limit(count: int, maximum: int, resource: str) -> None:
    if count > maximum:
        raise OverflowError(f"Exact acceptance supports at most {maximum} {resource}")


def _check_circuit(circuit: stim.Circuit) -> bool:
    """Validate the input before either calculation and return whether it has T rotations."""
    _limit(circuit.num_qubits, 128, "qubits including gaps")
    _limit(circuit.num_measurements, 128, "measurements")
    measurements = targets = 0
    has_t = False
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            raise NotImplementedError("Exact acceptance requires a flat circuit")
        operands = op.targets_copy()
        targets += len(operands)
        _limit(targets, 2048, "targets")
        if op.tag:
            if op.name not in packed._ROTATION_SIGNS or not packed._has_t_tag(op):
                raise NotImplementedError(f"Unsupported tag on {op.name}")
            for group in op.target_groups():
                if len({target.value for target in group}) != len(group):
                    raise NotImplementedError("Repeated qubit in a Pauli product")
            has_t = True
        elif op.name == "DETECTOR":
            if any(not -measurements <= target.value < 0 for target in operands):
                raise ValueError("Detector must refer to earlier measurements")
        elif op.name not in _GATES | _NOISE | {"TICK"} or not all(
            t.is_qubit_target for t in operands
        ):
            raise NotImplementedError(f"Unsupported operation or targets for {op.name}")
        measurements += op.num_measurements
    return has_t


def _clifford_acceptance(circuit: stim.Circuit, selected: tuple[int, ...]) -> Fraction:
    """Sum the probabilities of fault patterns that leave the selected parities unchanged."""
    # Bound the circuit before allocating masks or asking Stim to propagate detectors.
    num_qubits = circuit.num_qubits
    _limit(len(selected), 32, "selected detectors")
    record_masks = [0] * circuit.num_measurements
    readout: list[tuple[int, float]] = []
    noise: list[stim.CircuitInstruction] = []
    probe = stim.Circuit()
    measurements = detectors = channels = 0

    # Keep just the selected detectors.  Record an inline flip's effect on each parity directly,
    # and replace each Pauli noise instruction with a tick at which to query its effect.
    for op in circuit:
        operands = op.targets_copy()
        if op.name == "DETECTOR":
            if detectors in selected:
                bit = 1 << probe.num_detectors
                for target in operands:
                    record_masks[measurements + target.value] ^= bit
                probe.append(op)
            detectors += 1
        elif op.name == "TICK":
            continue
        elif op.name in _NOISE:
            channels += len(op.target_groups())
            noise.append(op)
            probe.append("TICK")
        else:
            probe.append(op)
            if op.num_measurements and (args := op.gate_args_copy()):
                channels += op.num_measurements
                readout.extend((measurements + i, args[0]) for i in range(op.num_measurements))
            measurements += op.num_measurements
        _limit(channels, 256, "noise channels")

    # Stim checks determinism of the parities, not the individual records.  A Pauli fault
    # changes a parity exactly when it anticommutes with its detecting region at that tick.
    try:
        regions = probe.without_noise().detecting_regions()
    except ValueError as error:
        raise ValueError("Selected detectors must be deterministic without noise") from error
    x_masks = [[0] * num_qubits for _ in noise]
    z_masks = [[0] * num_qubits for _ in noise]
    for detector, region in regions.items():
        for tick, pauli in region.items():
            for qubit in pauli.pauli_indices("YZ"):
                x_masks[tick][qubit] |= 1 << detector.val
            for qubit in pauli.pauli_indices("XY"):
                z_masks[tick][qubit] |= 1 << detector.val

    # Supply one generator for a binary fault, or X and Z on each depolarized qubit.
    draws = [(p, [record_masks[i]]) for i, p in readout]
    for op, xs, zs in zip(noise, x_masks, z_masks, strict=True):
        (p,) = op.gate_args_copy()
        for group in op.target_groups():
            q = group[0].value
            if op.name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
                mask = {"X_ERROR": xs[q], "Y_ERROR": xs[q] ^ zs[q], "Z_ERROR": zs[q]}[op.name]
                draws.append((p, [mask]))
            else:
                draws.append((p, [m for t in group for m in (xs[t.value], zs[t.value])]))
    return _contract(draws)


def _contract(draws: list[tuple[float, list[int]]]) -> Fraction:
    """Convolve independent channels by XOR, first locally within each distinct span."""
    # Each draw has m equiprobable alternatives to the identity.  Preserve multiplicities
    # when different alternatives give the same mask, including the identity's mask.
    laws: dict[_Span, _Masses] = {}
    denominator = 1
    bits = 0
    for probability, generators in draws:
        a, b = probability.as_integer_ratio()
        m = (1 << len(generators)) - 1
        bits += (m * b).bit_length()
        _limit(bits, 16384, "denominator bits summed over channels")
        if not a or not any(generators):
            continue  # The full mass of this draw leaves the selected parities unchanged.
        denominator *= m * b
        masks = [0]
        for generator in generators:
            masks += [mask ^ generator for mask in masks]
        masses: defaultdict[int, int] = defaultdict(int)
        masses[0] = m * (b - a)
        for mask in masks[1:]:
            masses[mask] += a

        # At most 16 masks per span, so at most 256 products per draw here.
        span = tuple(sorted(masses))
        combined: defaultdict[int, int] = defaultdict(int)
        for x, weight in laws.get(span, {0: 1}).items():
            for y, mass in masses.items():
                combined[x ^ y] += weight * mass
        laws[span] = combined

    # The remaining channels can cancel a partial XOR only if it lies in their span.
    # Pair masks with equal remainders modulo that span instead of forming all pairs.
    spans = _order_spans(laws)
    suffixes = _plan(spans)
    table = {0: 1}
    for span, suffix in zip(spans, suffixes, strict=True):
        buckets: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        for y, mass in laws[span].items():
            buckets[_remainder(y, suffix)].append((y, mass))
        updated: defaultdict[int, int] = defaultdict(int)
        for x, weight in table.items():
            for y, mass in buckets.get(_remainder(x, suffix), ()):
                updated[x ^ y] += weight * mass
        table = updated
    return Fraction(table[0], denominator)


def _order_spans(laws: dict[_Span, _Masses]) -> list[_Span]:
    """Group spans by detector to keep the intermediate tables small.

    At each step choose the detector that shares spans with the fewest other detectors.
    """
    pending = {span: reduce(or_, span) for span in laws}
    ordered = []
    while pending:
        neighbors: defaultdict[int, int] = defaultdict(int)
        for support in pending.values():
            bits = support
            while bits:
                neighbors[bits & -bits] |= support
                bits &= bits - 1
        pivot = min(neighbors, key=lambda bit: (neighbors[bit].bit_count(), bit))
        for span in [span for span, support in pending.items() if support & pivot]:
            ordered.append(span)
            del pending[span]
    return ordered


def _plan(spans: Sequence[_Span]) -> list[list[int]]:
    """Bound the table sizes and work before allocation, and return a basis for each suffix."""
    # The intersection of the prefix and suffix spans indexes the table.  The dimension of
    # that intersection is the sum of their ranks minus the rank of the combined span.
    suffixes: list[list[int]] = [[]]
    for span in reversed(spans):
        suffixes.append(_basis([*suffixes[-1], *span]))
    rank = len(suffixes.pop())
    suffixes.reverse()

    # Each new mask has as many decompositions as the size of the intersection of the old
    # prefix with the current span: any two decompositions differ by an element of both.
    prefix: list[int] = []
    slots = 1
    products = 0
    for span, suffix in zip(spans, suffixes, strict=True):
        extended = _basis([*prefix, *span])
        new_slots = 1 << (len(extended) + len(suffix) - rank)
        _limit(slots + new_slots, 8192, "simultaneous table entries")
        products += (new_slots * len(span)) >> (len(extended) - len(prefix))
        _limit(products, 262144, "table products")
        prefix, slots = extended, new_slots
    return suffixes


def _basis(masks: Iterable[int]) -> list[int]:
    """Get an echelon basis of integer masks, highest pivot first."""
    basis: list[int] = []
    for mask in masks:
        if row := _remainder(mask, basis):
            basis.append(row)
            basis.sort(reverse=True)
    return basis


def _remainder(mask: int, basis: list[int]) -> int:
    for row in basis:
        mask = min(mask, mask ^ row)
    return mask
