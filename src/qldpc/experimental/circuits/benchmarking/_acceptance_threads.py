# SPDX-License-Identifier: Apache-2.0

"""Compute an exact probability numerator one modulus at a time."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from qldpc._compilation import always_compiled
from qldpc.codes.distance import _threads, _tuning

MAX_ENTRIES = 8192  # Combined entry limit on adjacent tables in the serial and threaded paths.
_MAX_CANDIDATES = 8192
_MAX_THREADS = 4


def get_moduli(bound: int) -> list[int]:
    """Return coprime moduli with product above bound, or [] to use Python integers directly.

    See ``acceptance.md#sec-exact-arithmetic`` for the choice of modulus size and product.
    """
    moduli = []
    product = 1
    for i in range(_MAX_CANDIDATES):
        modulus = (1 << 29) - 1 - 2 * i
        if math.gcd(product, modulus) == 1:
            moduli.append(modulus)
            product *= modulus
            if product > bound:
                return moduli
    return []


def reconstruct(moduli: Sequence[int], residues: Sequence[int]) -> int:
    """Recover the representative in [0, product of the pairwise coprime moduli)."""
    value, product = 0, 1
    for modulus, residue in zip(moduli, residues, strict=True):
        # Preserve all earlier residues and choose the unique multiple that fixes this one.
        value += product * (((residue - value) * pow(product, -1, modulus)) % modulus)
        product *= modulus
    return value


def contract(
    moduli: list[int],
    coefficients: Sequence[tuple[int, int]],
    ends: npt.NDArray[np.int32],
    inputs: npt.NDArray[np.int32],
    points: npt.NDArray[np.int32],
) -> int:
    """Evaluate a planned chain of coset sums under each modulus and recover the numerator."""
    # The caller reduces even negative coefficients to nonnegative residues.  No worker needs
    # Python integers or a modular inverse of a channel denominator.
    factors = np.empty((len(moduli), len(coefficients), 2), dtype=np.int64)
    for i, modulus in enumerate(moduli):
        factors[i] = [(u % modulus, p % modulus) for u, p in coefficients]
    factors.flags.writeable = False
    divisors = np.array(moduli, dtype=np.int64)
    result = np.empty(len(moduli), dtype=np.int64)
    num_threads = min(_MAX_THREADS, _threads.get_num_threads(_tuning.get_tuning().num_threads))

    def start_worker(stop: threading.Event) -> Callable[[int, int], None]:
        # One extra slot holds zero for masks absent from the preceding table.
        scratch = np.zeros((2, MAX_ENTRIES + 1), dtype=np.int64)

        def run(start: int, end: int) -> None:
            i = start
            while i < end and not stop.is_set():
                result[i] = _numerator(divisors[i], factors[i], ends, inputs, points, scratch)
                i += 1

        return run

    _threads.run_work_items(len(moduli), num_threads, start_worker)
    return reconstruct(moduli, result.tolist())


@always_compiled(nogil=True)
def _numerator(
    modulus: np.int64,
    factors: npt.NDArray[np.int64],
    ends: npt.NDArray[np.int32],
    inputs: npt.NDArray[np.int32],
    points: npt.NDArray[np.int32],
    scratch: npt.NDArray[np.int64],
) -> np.int64:
    """Evaluate one residue, following ``acceptance.md#sec-thread-requirements``."""
    old, new = scratch[0], scratch[1]
    old[1] = 1
    stage = src = dst = 0
    index = 1
    for row in range(len(ends)):
        if ends[row, 0] < 0:
            old, new = new, old
            stage += 1
            index = 1
            continue

        # Accumulate in signed 64-bit integers (acceptance.md#sec-exact-arithmetic).
        total = np.int64(0)
        while src < ends[row, 0]:
            total += old[inputs[src]]
            src += 1
        common = total * factors[stage, 0]
        while dst < ends[row, 1]:
            new[index] = (common + old[points[dst]] * factors[stage, 1]) % modulus
            dst += 1
            index += 1
    return old[1]
