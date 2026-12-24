# SPDX-License-Identifier: Apache-2.0

"""Compute the probability of passing post-selection for commuting π/4 rotations."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import stim

from qldpc._binary import get_kernel

if TYPE_CHECKING:
    from ._signed_acceptance import _Operation

# Indices of independent generators in each channel's outcome order: the sole error, X and Z,
# or IX, IZ, XI, and ZI.  Reserve four bits per draw, even when fewer generators suffice.
_GENERATORS = {1: (0,), 3: (0, 2), 15: (0, 2, 3, 11)}
_MAX_SUBSETS = 1 << 8  # Also a common multiple of all admitted ideal normalization factors.
_Plan = tuple[list[int], list[tuple[int, int]]]


def get_commuting_acceptance_probability(
    operations: list[_Operation], checks: list[stim.PauliString]
) -> Fraction:
    """Compute the probability that every selected detector has its noiseless parity.

    The Clifford skeleton is the circuit with the tagged rotations omitted.  Each selected
    parity must be deterministic on the skeleton, though its value can change when the
    rotations are included.  Check determinism in both circuits.

    The caller bounds the deferred width, operations, and number of checks.
    """
    if not checks:
        return Fraction(1)
    probes, masks, factors = _pull_back(operations, checks)

    # Eliminate the most frequent factors first: their exponents have the most room to vary.
    degrees = Counter(factors).most_common()
    _limit(sum(d.bit_length() for _, d in degrees), 64, "packed exponent bits")
    count = len(checks)
    axes = probes[count:]
    groups = _group_products(probes[:count], masks[:count], axes)

    # Plan all groups before taking any Cartesian products.  A group shares one kernel and one
    # set of signed terms.  Its detector products can still respond differently to the noise.
    plans = []
    work = 0
    for active, products in groups.items():
        branches = _get_branches(active, axes, masks[count:])
        work += len(products) * len(branches)
        _limit(work, 1 << 21, "surviving terms")
        plans.append((products, branches))

    # With no effective draws, checking the ideal signs above suffices.
    if not factors:
        return Fraction(1)
    keys, weights = _get_terms(plans, work, factors, degrees)
    return _evaluate(keys, weights, degrees) / (_MAX_SUBSETS << count)


def _limit(size: int, maximum: int, resource: str) -> None:
    if size > maximum:
        raise OverflowError(f"Commuting acceptance exceeds the budget of {maximum} {resource}")


def _pull_back(
    operations: list[_Operation], checks: list[stim.PauliString]
) -> tuple[list[stim.PauliString], list[int], list[Fraction]]:
    """Pull checks and axes back to the input, recording noise commutations along the way."""
    probes = checks.copy()
    masks = [0] * len(checks)
    factors: list[Fraction] = []
    cost = 0
    for op in operations:
        if isinstance(op, stim.CircuitInstruction):
            probes = [probe.before(op) for probe in probes]
        elif isinstance(op, list):
            # For m equiprobable nonidentity errors, (m+1)/2 anticommute if any do.  The
            # per-outcome mass is already an exact Fraction, even for subnormal probabilities.
            factor = 1 - (len(op) + 1) * op[0][0]
            if factor == 1:
                continue
            cost += factor.denominator.bit_length() ** 2
            _limit(cost, 1 << 23, "summed squared denominator widths")
            position = 4 * len(factors)
            factors.append(factor)

            # In this backward sweep only axes AFTER this draw are present.  A branch picks
            # up their commutations by XOR with those of the detector product.
            for offset, index in enumerate(_GENERATORS[len(op)]):
                error = op[index][1]
                for i, probe in enumerate(probes):
                    if not error.commutes(probe):
                        masks[i] |= 1 << (position + offset)
        elif op.is_t:
            _limit(len(probes) - len(checks) + 1, 32, "tagged rotations")
            if any(not op.axis.commutes(axis) for axis in probes[len(checks) :]):
                raise OverflowError("Large signed calculations require commuting rotation axes")
            probes.append(stim.PauliString(len(checks[0])) * op.axis)
            masks.append(0)
        else:
            # Untagged S rotations belong to the Clifford skeleton.
            for i, probe in enumerate(probes):
                if not op.axis.commutes(probe):
                    probes[i] = 1j * op.axis * probe
    return probes, masks, factors


def _group_products(
    checks: list[stim.PauliString], masks: list[int], axes: list[stim.PauliString]
) -> dict[int, list[int]]:
    """Group noise masks of detector products by the axes that anticommute with them."""
    products = [(0, 0)]
    for check, mask in zip(checks, masks, strict=True):
        if check.pauli_indices("XY"):
            raise OverflowError("Large signed calculations require definite skeleton parities")
        active = sum(1 << i for i, axis in enumerate(axes) if not check.commutes(axis))
        products += [(a ^ active, m ^ mask) for a, m in products]
    groups: defaultdict[int, list[int]] = defaultdict(list)
    for active, mask in products:
        groups[active].append(mask)
    _limit(len(groups), 256, "active sets")
    return groups


def _get_branches(
    active: int, axes: list[stim.PauliString], masks: list[int]
) -> list[tuple[int, int]]:
    """Get noise masks and signed weights in units of 1/256, relative to ideal parity."""
    if not active:
        return [(0, _MAX_SUBSETS)]

    # For commuting axes, choosing an axis cannot change which later pullbacks split.  A
    # detector product P therefore gives i**|B| A_B P / sqrt(2)**n for each subset B of its
    # n active axes.  Since P is diagonal at the input, precisely the B with zero X part
    # contribute.  Their sizes are even: A_B commutes with P and every factor anticommutes.
    indices = [i for i in range(len(axes)) if active >> i & 1]
    xs = np.array([axes[i].to_numpy()[0] for i in indices], dtype=np.uint8)
    kernel = get_kernel(xs.T)
    _limit(1 << len(kernel), _MAX_SUBSETS, "compatible axis subsets per active set")

    # Multiply signed Paulis only for a basis.  Its products are diagonal, so their signs
    # multiply without further phases.  Track the subset too, for the independent power of i.
    subsets = [(0, 0, 1)]
    for row in kernel:
        subset = mask = 0
        product = stim.PauliString(len(axes[0]))
        for i, chosen in zip(indices, row, strict=True):
            if chosen:
                subset |= 1 << i
                mask ^= masks[i]
                product *= axes[i]
        sign = int(product.sign.real)
        subsets += [(b ^ subset, m ^ mask, s * sign) for b, m, s in subsets]
    terms = [(m, -s if b.bit_count() % 4 else s) for b, m, s in subsets]

    # Check the full signed sum, allowing cancellation.  Multiplying by its ideal sign makes
    # the passing eigenvalue +1.  The skeleton sign of P occurs twice and cancels.
    total = sum(s for _, s in terms)
    if total * total != 1 << len(indices):
        raise ValueError("Selected detectors must be deterministic without noise")
    return [(m, s * (_MAX_SUBSETS // total)) for m, s in terms]


####################################################################################################
# packed noise polynomial


def _get_terms(
    plans: list[_Plan], work: int, factors: list[Fraction], degrees: list[tuple[Fraction, int]]
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.int32]]:
    """Combine signed weights of terms with the same packed exponents, in key order."""
    # For each byte of eight draws, tabulate the packed increment for each subset.  Even the
    # sum over all draws fits: each lane holds its full degree, so no carry crosses a lane.
    size = (len(factors) + 7) // 8
    _limit(size * work, 1 << 27, "eight-draw blocks")
    increments = {}
    shift = 0
    for factor, degree in degrees:
        increments[factor] = np.uint64(1 << shift)
        shift += degree.bit_length()
    lookup = np.zeros((size, 256), dtype=np.uint64)
    subsets = np.arange(256)
    for i, factor in enumerate(factors):
        lookup[i // 8, subsets & (1 << (i % 8)) != 0] += increments[factor]

    # XOR the two masks, then OR the four generator bits per draw.  Bound both the input
    # batches (256 masks each) and their product (4096 terms).  At most 2048 draws give
    # 256 bytes per plane, so the largest temporary, the uint64 lookup result, uses ≤8 MiB.
    keys = np.empty(work, dtype=np.uint64)
    weights = np.empty(work, dtype=np.int32)
    start = 0
    for products, branches in plans:
        right = _planes([mask for mask, _ in branches], size)
        signs = [weight for _, weight in branches]
        step = min(256, 4096 // len(branches))
        for i in range(0, len(products), step):
            left = _planes(products[i : i + step], size)
            draws = np.bitwise_or.reduce(left[:, None] ^ right[None, :], axis=2)
            stop = start + len(left) * len(right)
            keys[start:stop] = lookup[np.arange(size), draws].sum(axis=-1, dtype=np.uint64).ravel()
            weights[start:stop].reshape(len(left), len(right))[:] = signs
            start = stop

    # At most 2**21 weights of magnitude at most 256 sum exactly in signed 32 bits.  Release
    # the permutation before allocating the group starts: either index can take 16 MiB.
    order = keys.argsort()
    keys = keys[order]
    weights = weights[order]
    del order
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    return keys[starts], np.add.reduceat(weights, starts, dtype=np.int32)


def _planes(masks: list[int], size: int) -> npt.NDArray[np.uint8]:
    """Transpose four bits per draw into four planes of one bit per draw."""
    data = b"".join(mask.to_bytes(4 * size, "little") for mask in masks)
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    planes = bits.reshape(len(masks), size, 8, 4).transpose(0, 3, 1, 2)
    return np.packbits(planes, axis=-1, bitorder="little").reshape(len(masks), 4, size)


def _evaluate(
    keys: npt.NDArray[np.uint64],
    weights: npt.NDArray[np.int32],
    degrees: list[tuple[Fraction, int]],
) -> Fraction:
    """Eliminate exponents from low to high, sharing products with equal higher exponents."""
    # A prefix ending at bit j closes wherever the XOR with the next key is at least 2**j.
    # Close every prefix after the last key, including when bit 63 is in use.
    widths = [d.bit_length() for _, d in degrees]
    changes = np.empty_like(keys)
    changes[:-1] = keys[:-1] ^ keys[1:]
    changes[-1] = np.uint64(1 << (sum(widths) - 1))

    # Count distinct prefixes at each exponent boundary to bound the work of evaluating the sum.
    shift = 0
    prefixes = []
    for width in widths:
        prefixes.append(int(np.count_nonzero(changes >= np.uint64(1 << shift))))
        shift += width
    _check_evaluation_cost(degrees, prefixes)

    # Tabulate a**k b**(d-k) at the common denominator b**d for each factor separately.
    powers = []
    denominator = 1
    for factor, degree in degrees:
        a, b = factor.as_integer_ratio()
        table = [b**degree]
        denominator *= table[0]
        for _ in range(degree):
            table.append(table[-1] // b * a)
        powers.append(table)

    # Each open prefix needs only one integer.  When a prefix closes, pass its sum up one
    # level, scaled by the power for the exponent just eliminated, then reuse its accumulator.
    totals = [0] * (len(widths) + 1)
    for key, weight, change in zip(keys, weights, changes, strict=True):
        remaining = int(key)
        changed = int(change)
        totals[0] = int(weight)
        i = 0
        while changed:
            exponent = remaining & ((1 << widths[i]) - 1)
            totals[i + 1] += totals[i] * powers[i][exponent]
            totals[i] = 0
            remaining >>= widths[i]
            changed >>= widths[i]
            i += 1
    return Fraction(totals[-1], denominator)


def _check_evaluation_cost(degrees: list[tuple[Fraction, int]], prefixes: list[int]) -> None:
    """Bound the work to evaluate the sum and the storage for the powers of the factors."""
    # Charge each prefix for a multiply using the operand bit bounds.  The floor limits the
    # Python loop to 2**25 steps.  The absolute weight sum fits in 30 bits and |a| ≤ b for
    # every factor a/b.  By Cauchy-Schwarz the sum of widths is at most sqrt(2**11 * 2**23).
    bits = 30
    cost = storage = 0
    for (factor, degree), count in zip(degrees, prefixes, strict=True):
        width = degree * factor.denominator.bit_length()
        cost += count * max(1 << 23, bits * width)
        storage += (degree + 1) * width
        bits += width
    _limit(cost, 1 << 48, "weighted prefix operations")
    _limit(storage, 1 << 26, "power table bits")
