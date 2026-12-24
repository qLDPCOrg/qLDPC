# SPDX-License-Identifier: Apache-2.0

"""Evaluate a packed signed noise polynomial over independent integer rings.

See ``acceptance.md#sec-grouped-sums`` for the prefix sums and signed reconstruction.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from qldpc._compilation import always_compiled, is_compilation_disabled
from qldpc.codes.distance import _threads, _tuning

from . import _acceptance_threads

# Reserve repeated scans for long streams of wide integer products.
_ENABLED = not is_compilation_disabled()
_MIN_PREFIXES = 1 << 19
_MIN_BITS = 8192
_MAX_MODULI = 640
_MAX_STEPS = 1 << 33
_MAX_BYTES = 96 << 20
_CHUNK = 4096


def try_evaluate(
    keys: npt.NDArray[np.uint64],
    weights: npt.NDArray[np.int32],
    degrees: list[tuple[Fraction, int]],
    changes: npt.NDArray[np.uint64],
    num_prefixes: int,
) -> Fraction | None:
    """Evaluate the admitted grouped sum, or decline before dispatch to use Python integers.

    The caller has packed and sorted the terms, counted the prefixes, and checked the cost
    of the Python calculation.  Each factor has magnitude at most one.
    """
    plan = _plan(weights, degrees, num_prefixes)
    if plan is None:
        return None

    # Decode once, before workers use the indices without bounds checks.
    if keys.shape != weights.shape or changes.shape != weights.shape:
        raise ValueError("Inconsistent packed term counts")
    widths = np.array([d.bit_length() for _, d in degrees], dtype=np.uint64)
    offsets = np.cumsum([0] + [d + 1 for _, d in degrees], dtype=np.int64)
    closes = np.empty(len(keys), dtype=np.uint8)
    indices = np.empty(num_prefixes, dtype=np.uint16)
    _decode(keys, changes, widths, offsets, closes, indices)
    stream = _Stream(weights, closes, indices, offsets)

    # Reduce even negative numerators on the caller.  No denominator needs to be a unit.
    coefficients = np.empty((len(plan.moduli), len(degrees), 2), dtype=np.int64)
    for j, modulus in enumerate(plan.moduli):
        for i, (factor, _) in enumerate(degrees):
            coefficients[j, i] = factor.numerator % modulus, factor.denominator % modulus
    residues = _evaluate_moduli(plan.moduli, coefficients, stream, plan.workers)
    return Fraction(_centered_value(plan.moduli, residues, plan.bound), plan.denominator)


class _Plan(NamedTuple):
    denominator: int
    bound: int
    moduli: list[int]
    workers: int


class _Stream(NamedTuple):
    """Read-only instructions for eliminating the exponents of successive terms."""

    weights: npt.NDArray[np.int32]
    closes: npt.NDArray[np.uint8]
    indices: npt.NDArray[np.uint16]
    offsets: npt.NDArray[np.int64]


def _plan(
    weights: npt.NDArray[np.int32], degrees: list[tuple[Fraction, int]], num_prefixes: int
) -> _Plan | None:
    """Select long, wide sums that fit the additional work and storage limits."""
    if not _ENABLED or not _MIN_PREFIXES <= num_prefixes <= 1 << 24:
        return None

    # Bound the unreduced numerator, including both endpoints and either sign.
    denominator = math.prod(f.denominator**d for f, d in degrees)
    mass = int(np.abs(weights, dtype=np.int64).sum(dtype=np.int64))
    bound = denominator * mass
    if not _MIN_BITS <= (2 * bound).bit_length() <= 29 * _MAX_MODULI:
        return None
    moduli = _acceptance_threads.get_moduli(2 * bound)
    requested = _threads.get_num_threads(_tuning.get_tuning().num_threads)
    workers = min(_acceptance_threads.MAX_THREADS, len(moduli), requested)
    entries = sum(d + 1 for _, d in degrees)
    if not _fits_budget(len(weights), num_prefixes, len(moduli), len(degrees), entries, workers):
        return None
    return _Plan(denominator, bound, moduli, workers)


def _fits_budget(
    keys: int, prefixes: int, moduli: int, levels: int, entries: int, workers: int
) -> bool:
    """Charge all scans, including decoding and a spare scan for caller preparation."""
    scan = keys + prefixes + 4 * entries + 4 * levels + 4
    steps = keys * (levels + 6) + prefixes + (moduli + 1) * scan

    # The widened weights die before the index stream is allocated.  Count all worker rows
    # together, as well as the shared arrays and scheduler weights.  See
    # acceptance.md#sec-thread-requirements.
    storage = (
        max(28 * keys, 21 * keys + 2 * prefixes)
        + 16 * moduli * (levels + 1)
        + 8 * (2 * levels + 1 + workers * (entries + levels + 1))
        + (8 << 20)
    )
    return 0 < moduli <= _MAX_MODULI and steps <= _MAX_STEPS and storage <= _MAX_BYTES


def _centered_value(moduli: list[int], residues: list[int], bound: int) -> int:
    """Recover the unique signed numerator in [-bound, bound] after all workers finish."""
    if -1 in residues:
        raise CancelledError("Incomplete signed sum")
    if any(not 0 <= r < m for m, r in zip(moduli, residues, strict=True)):
        raise ArithmeticError("Invalid residue")
    product = math.prod(moduli)
    if product <= 2 * bound:
        raise ArithmeticError("Ambiguous signed numerator")
    value = _acceptance_threads.reconstruct(moduli, residues)
    if 2 * value > product:
        value -= product
    if abs(value) > bound:
        raise ArithmeticError("Signed numerator exceeds its bound")
    return value


@always_compiled
def _decode(
    keys: npt.NDArray[np.uint64],
    changes: npt.NDArray[np.uint64],
    widths: npt.NDArray[np.uint64],
    offsets: npt.NDArray[np.int64],
    closes: npt.NDArray[np.uint8],
    indices: npt.NDArray[np.uint16],
) -> None:
    """Record the power index for each closing prefix, starting with the lowest exponent."""
    cursor = 0
    for k in range(len(keys)):
        key, change = keys[k], changes[k]
        i = 0
        while change:
            if i == len(widths) or cursor == len(indices):
                raise ArithmeticError("Too many closing prefixes")
            width = widths[i]
            exponent = np.int64(key & ((np.uint64(1) << width) - np.uint64(1)))
            index = offsets[i] + exponent
            if index >= offsets[i + 1]:
                raise ValueError("Packed exponent exceeds its degree")
            indices[cursor] = index
            cursor += 1
            key >>= width
            change >>= width
            i += 1
        closes[k] = i
    if cursor != len(indices):
        raise ArithmeticError("Too few closing prefixes")


def _evaluate_moduli(
    moduli: list[int], coefficients: npt.NDArray[np.int64], stream: _Stream, workers: int
) -> list[int]:
    """Scan the full stream once per modulus, publishing only completed residues."""
    # Prepare the worker signature on the caller without consuming any keys.
    size = int(stream.offsets[-1]) + len(stream.offsets)
    _chunk(0, 0, 0, moduli[0], coefficients[0], stream, np.empty(size, dtype=np.int64))
    residues = [-1] * len(moduli)

    def start_worker(stop: threading.Event) -> Callable[[int, int], None]:
        local = np.empty(size, dtype=np.int64)

        def run(start: int, end: int) -> None:
            for j in range(start, end):
                cursor = 0
                for left in range(0, len(stream.weights), _CHUNK):
                    if stop.is_set():
                        return
                    right = min(left + _CHUNK, len(stream.weights))
                    cursor = _chunk(left, right, cursor, moduli[j], coefficients[j], stream, local)
                    if stop.is_set():
                        return
                if cursor != len(stream.indices):
                    raise ArithmeticError("Incomplete prefix stream")
                residues[j] = int(local[-1])

        return run

    _threads.run_work_items(len(moduli), workers, start_worker)
    return residues


@always_compiled(nogil=True)
def _chunk(
    left: int,
    right: int,
    cursor: int,
    modulus: int,
    coefficients: npt.NDArray[np.int64],
    stream: _Stream,
    local: npt.NDArray[np.int64],
) -> int:
    """Advance one residue under the rules in ``acceptance.md#sec-thread-requirements``."""
    base = stream.offsets[-1]
    if left == 0:
        # Fill b**(d-e) backwards, then multiply by a**e forwards, including when a or b
        # vanishes modulo this modulus.  The cells after the powers hold the open sums.
        for i in range(len(coefficients)):
            a, b = coefficients[i, 0], coefficients[i, 1]
            low, high = stream.offsets[i], stream.offsets[i + 1] - 1
            local[high] = 1
            for k in range(high - 1, low - 1, -1):
                local[k] = local[k + 1] * b % modulus
            power = np.int64(1)
            for k in range(low + 1, high + 1):
                power = power * a % modulus
                local[k] = local[k] * power % modulus
        for k in range(base, len(local)):
            local[k] = 0

    # The absolute weight sum is at most 2**29.  Adding twice the modulus makes each
    # weight nonnegative and below 2**31, so even the first product fits in int64.
    for k in range(left, right):
        local[base] = np.int64(stream.weights[k]) + 2 * modulus
        for i in range(stream.closes[k]):
            term = local[base + i] * local[stream.indices[cursor]]
            local[base + i + 1] = (local[base + i + 1] + term) % modulus
            local[base + i] = 0
            cursor += 1
    return cursor
