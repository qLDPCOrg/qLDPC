# SPDX-License-Identifier: Apache-2.0

"""Tests of exact arithmetic on threads for circuit benchmarks."""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from qldpc.codes.distance import _threads, _tuning
from qldpc.codes.distance import conftest as distance_conftest

from . import _acceptance_threads as threads


def test_reconstruct() -> None:
    """Cover the upper endpoint, including a bound equal to a product of moduli."""
    limit = math.prod(threads.get_moduli(2**127))
    moduli = threads.get_moduli(limit)
    assert math.prod(moduli) > limit
    for value in (0, 1, limit - 1, limit):
        residues = [value % m for m in moduli]
        assert threads.reconstruct(moduli, residues) == value


def test_modulus_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(threads, "_MAX_CANDIDATES", 1)
    assert not threads.get_moduli(2**29)


@pytest.mark.parametrize("count", [1, 2, 4])
def test_residue_workers(count: int) -> None:
    """Check disjoint tables and read-only inputs as in acceptance.md#sec-thread-requirements."""
    # Spread a unit mass over 16 labels and then sum them back into one output.  All first
    # weights are -1 modulo the largest modulus, so the second sum needs the full carry range.
    m = 2**29 - 1
    coefficients = [(m - 1, 0), (m - 1, -1)]
    expected = (m - 1) * (16 * (m - 1) - 1)
    moduli = threads.get_moduli(2**512)
    ends = np.array([[1, 16], [-1, -1], [17, 17], [-1, -1]], dtype=np.int32)
    inputs = np.array([1, *range(1, 17)], dtype=np.int32)
    points = np.array([1] + [0] * 15 + [1], dtype=np.int32)

    def evaluate() -> int:
        with _tuning.use_tuning(num_threads=count):
            return threads.contract(moduli, coefficients, ends, inputs, points)

    with distance_conftest.shared_arrays_read_only(ends, inputs, points):
        assert distance_conftest.run_on_a_thread(evaluate, timeout=60) == expected


def test_worker_lifetimes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check ownership and cancellation between moduli in acceptance.md#sec-thread-requirements."""
    buffers: list[npt.NDArray[np.int64]] = []
    numerator = threads._numerator
    run_work_items = _threads.run_work_items
    cancelled = threading.Event()

    def observe(*args: Any) -> np.int64:
        assert not args[1].flags.writeable
        buffers.append(args[-1])
        result = numerator(*args)
        cancelled.set()
        return result

    def record_workers(n: int, count: int, start_worker: Any) -> None:
        run_work_items(n, count, start_worker)
        assert len(buffers) == n

        # Replay two ranges after joining.  Interrupt each worker after its first modulus.
        buffers.clear()
        for _ in range(2):
            cancelled.clear()
            start_worker(cancelled)(0, n)
        assert len(buffers) == 2
        assert not np.shares_memory(buffers[0], buffers[1])

    monkeypatch.setattr(threads, "_numerator", observe)
    monkeypatch.setattr(_threads, "run_work_items", record_workers)
    test_residue_workers(2)


def test_worker_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception must prevent reconstruction, per acceptance.md#sec-thread-requirements."""
    numerator = threads._numerator

    def check_worker(*args: Any) -> None:
        numerator(*args)
        _tuning.get_tuning()  # A forbidden read raises in the worker, not on the caller.

    monkeypatch.setattr(threads, "_numerator", check_worker)
    with pytest.raises(AssertionError, match="get_tuning"):
        test_residue_workers(2)
