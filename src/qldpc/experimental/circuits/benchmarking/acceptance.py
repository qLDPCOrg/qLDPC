# SPDX-License-Identifier: Apache-2.0

"""Compute the exact probability that a run of a noisy circuit passes post-selection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from fractions import Fraction
from functools import reduce
from operator import or_

import numpy as np
import numpy.typing as npt
import stim

from qldpc.circuits._post_selection import get_selected_detectors
from qldpc.circuits.bookkeeping import DetectorRecord
from qldpc.experimental.objects import _packed_circuits as packed

from . import _acceptance_threads
from ._signed_acceptance import get_signed_acceptance_probability

_GATES = {"I", "X", "Y", "Z", "H", "S", "S_DAG", "CX", "CZ", "R", "RX", "M", "MX"}
_NOISE = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"}
_Span = tuple[int, ...]  # All detector flip masks in a single channel's span, including zero.

# Below either threshold, building the index and reducing coefficients can cost more than
# computing directly with Python integers.
_MIN_MODULI = 256
_MIN_RESIDUE_ENTRIES = 4_000_000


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
    detectors for a Clifford circuit.  With tagged rotations the direct calculation supports
    up to 12 selected detectors.  Its work can grow exponentially with both the number of
    selected detectors and the number of rotations.

    For larger circuits the function groups products of detector parities that depend on the
    same rotations.  This calculation supports up to 14 selected detectors and 32 tagged
    rotations.  The axes must commute when propagated to the same point through the Clifford
    gates.  Each selected parity must also be deterministic with the tagged rotations omitted.
    The calculation allows up to 256 groups, 256 contributing subsets of rotations per group,
    and 2,097,152 terms overall.

    A channel with total error probability p and m equally likely nonidentity outcomes has
    factor 1 − (m + 1)p/m, whether or not it affects the selected checks.  In each term, the
    exponent of a factor counts the channels with that factor for which some outcome changes
    the term's sign.  For each distinct factor other than one, the grouped calculation reserves
    ``d.bit_length()`` bits for the exponent.  Here d counts all channels with that factor
    retained after measurement deferral, including those that cannot affect a selected
    parity.  Deferral drops a noise channel when the next non-noise operation on each
    of its targets is a reset.
    These widths must fit together in 64 bits.  Further limits apply to the work and storage
    needed to evaluate the sum exactly.

    The function raises OverflowError if the input counts, integer widths, table sizes, or
    number of operations needed for the calculation exceed their limits.  These limits do not
    bound the memory needed to read one Stim instruction.  Unsupported operations raise
    NotImplementedError unless an input check fails first.

    Large Clifford tables and grouped sums for commuting rotations can use up to four
    threads, subject to the thread count for distance searches.  See
    :guide:`experimental/circuits/benchmarking/acceptance.md#sec-thread-requirements`.
    """
    circuit, selected, has_t = _prepare(circuit, post_select)
    if has_t:
        probability = get_signed_acceptance_probability(circuit, selected)
    else:
        probability = _clifford_acceptance(circuit, selected)
    return {"acceptance": (probability, probability)}


def _prepare(
    circuit: stim.Circuit, post_select: bool | Collection[int]
) -> tuple[stim.Circuit, tuple[int, ...], bool]:
    """Validate the original circuit and resolve the selection before appending any operations."""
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
    circuit, has_t = _check_circuit(circuit)
    return circuit, selected, has_t


def _limit(count: int, maximum: int, resource: str) -> None:
    if count > maximum:
        raise OverflowError(f"Exact acceptance supports at most {maximum} {resource}")


def _check_circuit(circuit: stim.Circuit) -> tuple[stim.Circuit, bool]:
    """Return the validated circuit without metadata and whether it has T rotations."""
    _limit(circuit.num_qubits, 128, "qubits including gaps")
    _limit(circuit.num_measurements, 128, "measurements")
    # Neither the number of targets nor the number of instructions bounds the size of
    # detector coordinates or tag labels.  Discard them before retaining any instructions.
    checked = stim.Circuit()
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
            checked.append(op.name, operands, tag="T")
            has_t = True
        elif op.name == "DETECTOR":
            if any(not -measurements <= target.value < 0 for target in operands):
                raise ValueError("Detector must refer to earlier measurements")
            checked.append("DETECTOR", operands)
        elif op.name not in _GATES | _NOISE | {"TICK"} or not all(
            t.is_qubit_target for t in operands
        ):
            raise NotImplementedError(f"Unsupported operation or targets for {op.name}")
        else:
            checked.append(op)
        measurements += op.num_measurements
    return checked, has_t


def _clifford_acceptance(circuit: stim.Circuit, selected: tuple[int, ...]) -> Fraction:
    """Sum the probabilities of fault patterns that leave the selected parities unchanged."""
    _limit(len(selected), 32, "selected detectors")
    return _contract(_clifford_draws(circuit, selected, 256))


def _clifford_draws(
    circuit: stim.Circuit, selected: tuple[int, ...], channel_limit: int
) -> list[tuple[float, list[int]]]:
    """Return independent noise draws, with flip masks for selected detectors then observables."""
    num_qubits = circuit.num_qubits
    record_masks = [0] * circuit.num_measurements
    readout: list[tuple[int, float]] = []
    noise: list[stim.CircuitInstruction] = []
    probe = stim.Circuit()
    measurements = detectors = channels = 0

    # Keep just the selected detectors.  Record an inline flip's effect on each parity directly,
    # and replace each Pauli noise instruction with a tick at which to query its effect.
    for op in circuit:
        operands = op.targets_copy()
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            if op.name == "DETECTOR":
                detectors += 1
                if detectors - 1 not in selected:
                    continue
                bit = 1 << probe.num_detectors
            else:
                bit = 1 << (len(selected) + int(op.gate_args_copy()[0]))
            for target in operands:
                if target.is_measurement_record_target:
                    record_masks[measurements + target.value] ^= bit
            probe.append(op)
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
        _limit(channels, channel_limit, "noise channels")

    # Stim checks determinism of the parities, not the individual records.  A Pauli fault
    # changes a parity exactly when it anticommutes with its detecting region at that tick.
    try:
        regions = probe.without_noise().detecting_regions()
    except ValueError as error:
        raise ValueError(
            "Selected detectors and observables must be deterministic without noise"
        ) from error
    x_masks = [[0] * num_qubits for _ in noise]
    z_masks = [[0] * num_qubits for _ in noise]
    for detector, region in regions.items():
        bit = 1 << (detector.val + (len(selected) if detector.is_logical_observable_id() else 0))
        for tick, pauli in region.items():
            for qubit in pauli.pauli_indices("YZ"):
                x_masks[tick][qubit] |= bit
            for qubit in pauli.pauli_indices("XY"):
                z_masks[tick][qubit] |= bit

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
    return draws


def _contract(draws: list[tuple[float, list[int]]]) -> Fraction:
    """Convolve independent channels by XOR, first locally within each distinct span."""
    # Store a denominator and the numerator of the point-mass coefficient for each span.
    # See acceptance.md#sec-sharing-sums for why the coefficients multiply.
    laws: dict[_Span, tuple[int, int]] = {}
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
        span = tuple(sorted(set(masks)))
        total, point = laws.get(span, (1, 1))
        laws[span] = total * (m * b), point * (m * b - (m + 1) * a)

    # Plan before choosing the arithmetic so the same resource limits apply on every thread count.
    spans = _order_spans(laws)
    suffixes, entries = _plan(spans)
    coefficients = []
    for span in spans:
        total, point = laws[span]
        coefficients.append(((total - point) // len(span), point))
    if _use_residues(denominator, entries):
        moduli = _acceptance_threads.get_moduli(denominator)
        if moduli:
            index = _index_cosets(spans, suffixes, entries)
            numerator = _acceptance_threads.contract(moduli, coefficients, *index)
            return Fraction(numerator, denominator)

    # Adding a uniform mask redistributes the mass of each coset evenly among its members.
    table = {0: 1}
    for span, suffix, (uniform, point) in zip(spans, suffixes, coefficients, strict=True):
        updated: dict[int, int] = {}
        for weights, outputs in _cosets(table, span, suffix):
            shared = uniform * sum(weights)
            for mask, weight in outputs:
                updated[mask] = shared + point * weight
        table = updated
    return Fraction(table[0], denominator)


def _use_residues(denominator: int, entries: int) -> bool:
    """Decide whether to use residues based on denominator width and total table entries."""
    estimate = (denominator.bit_length() + 28) // 29
    return estimate >= _MIN_MODULI and estimate * entries >= _MIN_RESIDUE_ENTRIES


def _cosets(
    table: dict[int, int], span: _Span, suffix: list[int]
) -> Iterator[tuple[list[int], list[tuple[int, int]]]]:
    """Consume the table one coset at a time, yielding its entries and surviving outputs.

    Entries are weights or their one-based indices.  Zero stands for an absent input in either
    case.  The remaining channels can cancel a partial mask x combined with a mask y from the
    current span only if x and y have the same remainder modulo the suffix span.
    """
    remainders = [_remainder(y, suffix) for y in span]
    contained = not any(remainders)
    while table:
        x, first = table.popitem()
        values = [table.pop(x ^ y, 0) for y in span]
        values[0] = first  # The sorted span starts with zero, so this entry belongs to x.
        remainder = 0 if contained else _remainder(x, suffix)
        outputs = [
            (x ^ y, value)
            for y, value, r in zip(span, values, remainders, strict=True)
            if r == remainder
        ]
        yield values, outputs


def _index_cosets(
    spans: list[_Span], suffixes: list[list[int]], entries: int
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Record the same coset traversal for all moduli, with one row per coset and stage end."""
    # The first and last tables each have one entry.  The total numbers of inputs and outputs
    # are therefore equal.  Each coset consumes at least one input.
    ends = np.empty((entries + len(spans), 2), dtype=np.int32)
    inputs = np.empty(entries, dtype=np.int32)
    points = np.empty(entries, dtype=np.int32)

    # Each row gives the cumulative ends of a coset's inputs and outputs.  Each output points
    # to its old weight or to slot zero if absent.  A negative row ends the current stage.
    row = src = dst = 0
    table = {0: 1}
    for span, suffix in zip(spans, suffixes, strict=True):
        updated: dict[int, int] = {}
        for values, outputs in _cosets(table, span, suffix):
            for value in values:
                if value:
                    inputs[src] = value
                    src += 1
            for mask, value in outputs:
                points[dst] = value
                dst += 1
                updated[mask] = len(updated) + 1
            ends[row] = src, dst
            row += 1
        ends[row] = -1, -1
        row += 1
        table = updated
    assert src == dst == entries and table == {0: 1}
    return ends[:row], inputs, points


def _order_spans(laws: dict[_Span, tuple[int, int]]) -> list[_Span]:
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


def _plan(spans: Sequence[_Span]) -> tuple[list[list[int]], int]:
    """Return the suffix bases and total output entries after checking the table limits."""
    # The intersection of the prefix and suffix spans indexes the table.  The dimension of
    # that intersection is the sum of their ranks minus the rank of the combined span.
    suffixes: list[list[int]] = [[]]
    for span in reversed(spans):
        suffixes.append(_basis([*suffixes[-1], *span]))
    rank = len(suffixes.pop())
    suffixes.reverse()

    # Budget one product per decomposition, even when masks in a coset share a product.
    # The number of decompositions is the size of the intersection of the old prefix and
    # current spans: any two decompositions differ by an element of both.
    prefix: list[int] = []
    slots = 1
    products = entries = 0
    for span, suffix in zip(spans, suffixes, strict=True):
        extended = _basis([*prefix, *span])
        new_slots = 1 << (len(extended) + len(suffix) - rank)
        _limit(slots + new_slots, _acceptance_threads.MAX_ENTRIES, "simultaneous table entries")
        products += (new_slots * len(span)) >> (len(extended) - len(prefix))
        _limit(products, 262144, "table products")
        entries += new_slots
        prefix, slots = extended, new_slots
    return suffixes, entries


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
