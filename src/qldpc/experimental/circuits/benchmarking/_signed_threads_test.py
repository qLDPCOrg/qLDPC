# SPDX-License-Identifier: Apache-2.0

"""Tests of signed arithmetic under the rules in acceptance.md#sec-thread-requirements."""

from __future__ import annotations

import itertools
import math
import threading
from collections.abc import Callable
from concurrent.futures import CancelledError
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc._compilation import is_compilation_disabled
from qldpc.codes.distance import _threads, _tuning
from qldpc.codes.distance import conftest as distance_conftest

from . import _acceptance_threads, _commuting_acceptance, evaluate_preparation
from . import _signed_threads as signed


@pytest.fixture
def small_sums(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the same arithmetic on tiny inputs, including with compilation disabled."""
    _enable_small_sums(monkeypatch)


def test_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan a long, wide sum without launching it.  Keep short or narrow sums serial."""
    weights = np.ones(1 << 19, dtype=np.int32)
    wide = [(Fraction(2 * i + 1, 1 << 80), 16) for i in range(12)]
    assert (signed._plan(weights, wide, 1 << 20) is None) == is_compilation_disabled()

    # Exercise the remaining selection rules even when compilation is disabled.
    monkeypatch.setattr(signed, "_ENABLED", True)
    assert _evaluate([0, 1], [1, 2], [(Fraction(-1, 2), 1)]) is None
    with _tuning.use_tuning(num_threads=8):
        plan = signed._plan(weights, wide, 1 << 20)
        assert plan is not None and plan.workers == 4
        assert math.prod(plan.moduli) > 2 * plan.bound
    short = [(Fraction(-2, 3), 64), (Fraction(4, 5), 64)]
    assert signed._plan(weights[:4113], short, 4177) is None
    assert signed._plan(weights[:4096], wide, 8192) is None
    assert signed._plan(weights, [(Fraction(1, 3), 16)] * 12, 1 << 20) is None
    assert signed._plan(weights, wide, 1 << 25) is None
    assert signed._plan(weights, [(Fraction(1, 1 << 100), 256)], 1 << 20) is None
    monkeypatch.setattr(_acceptance_threads, "_MAX_CANDIDATES", 1)
    assert signed._plan(weights, wide, 1 << 20) is None


def test_signed_arithmetic_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise acceptance.md#sec-thread-requirements through the public signed calculation."""
    circuit = stim.Circuit("""
        H 0
        S[T] 0
        X_ERROR(0.001) 0
        S[T] 0
        X_ERROR(0.002) 0
        S[T] 0 0
        MX 0
        DETECTOR rec[-1]
    """)
    # The first fault randomizes the readout.  Without it, only the second fault fails.
    p, q = Fraction(0.001), Fraction(0.002)
    expected = p / 2 + (1 - p) * (1 - q)
    padded = circuit + stim.Circuit("S[T]" + " 1" * 16)

    # Observe the scheduler without changing its work or its worker factory.
    counts: list[int] = []
    schedule = _threads.run_work_items

    def record(num_items: int, num_threads: int, *args: Any, **kwargs: Any) -> None:
        counts.append(num_threads)
        schedule(num_items, num_threads, *args, **kwargs)

    monkeypatch.setattr(_threads, "run_work_items", record)

    # The extra rotations force grouping without changing the measured qubit.
    for program in (circuit, padded):
        result = evaluate_preparation(program, post_select=True)
        assert result == {"acceptance": (expected, expected)}
    assert not counts
    _enable_small_sums(monkeypatch)

    def check() -> None:
        for count in (1, 2, 4, 8):
            counts.clear()
            with _tuning.use_tuning(num_threads=count):
                result = evaluate_preparation(padded, post_select=True)
                assert result == {"acceptance": (expected, expected)}
            assert counts == [min(count, 4)]

    distance_conftest.run_on_a_thread(check, timeout=60)


def test_scan_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Charge decoding once, each traversal, and all simultaneous worker rows."""
    assert not signed._fits_budget(1 << 21, 1 << 24, 600, 16, 256, 4)
    assert not signed._fits_budget(10, 20, 700, 2, 8, 4)
    # With 100 keys and 200 prefixes the decoder alone visits 200 closing prefixes.
    # A budget covering just two scans and the key passes must not suffice.
    monkeypatch.setattr(signed, "_MAX_STEPS", 1600)
    assert not signed._fits_budget(100, 200, 1, 2, 8, 1)
    monkeypatch.setattr(signed, "_MAX_STEPS", 1 << 20)
    monkeypatch.setattr(signed, "_MAX_BYTES", (8 << 20) + 50000)
    assert signed._fits_budget(100, 200, 4, 2, 2048, 1)
    assert not signed._fits_budget(100, 200, 4, 2, 2048, 4)


@pytest.mark.parametrize("count", [1, 2, 4])
def test_residue_workers(count: int, small_sums: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A prefix spans chunks, and a denominator vanishes modulo the first modulus."""
    monkeypatch.setattr(signed, "_CHUNK", 3)
    a, b = Fraction(-2, (1 << 29) - 1), Fraction(3, 5)
    terms = [(0, 0, -4), (1, 0, 5), (3, 0, 7), (4, 0, -1), (0, 1, 2), (2, 1, 0), (3, 2, -8)]
    expected = sum((w * a**i * b**j for i, j, w in terms), Fraction())
    keys = [i + (j << 3) for i, j, _ in terms]
    weights = [w for _, _, w in terms]
    checked = distance_conftest.check_shared_arrays_on_threads(
        monkeypatch,
        lambda moduli, coefficients, stream, workers: (coefficients, *stream),
        signed,
        "_evaluate_moduli",
    )

    def evaluate() -> Fraction | None:
        with _tuning.use_tuning(num_threads=count):
            return _evaluate(keys, weights, [(a, 4), (b, 2)])

    assert distance_conftest.run_on_a_thread(evaluate, timeout=60) == expected
    assert checked and all(checked)


def test_worker_lifetimes(small_sums: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two workers must have disjoint power tables and accumulators, even on one thread."""
    buffers: list[npt.NDArray[np.int64]] = []
    chunk = signed._chunk
    schedule = _threads.run_work_items

    def observe(*args: Any) -> int:
        buffers.append(args[-1])
        return chunk(*args)

    def record_workers(n: int, count: int, start_worker: Any) -> None:
        schedule(n, count, start_worker)

        # After joining, replay one modulus per worker with both scratch arrays live.
        buffers.clear()
        stop = threading.Event()
        first = start_worker(stop)
        second = start_worker(stop)
        first(0, 1)
        second(1, 2)
        assert len(buffers) == 2
        assert not np.shares_memory(buffers[0], buffers[1])

    monkeypatch.setattr(signed, "_chunk", observe)
    monkeypatch.setattr(_threads, "run_work_items", record_workers)
    factor = Fraction(-1, 1 << 40)

    def evaluate() -> Fraction | None:
        with _tuning.use_tuning(num_threads=2):
            return _evaluate([0, 1], [1, 3], [(factor, 1)])

    assert distance_conftest.run_on_a_thread(evaluate, timeout=60) == 1 + 3 * factor
    assert len(buffers) == 2


def test_sparse_exponents(small_sums: None) -> None:
    """The exponent 256 needs a ninth bit even with only three nonzero terms."""
    factor = Fraction(-2, 3)
    expected = 5 - 3 * factor**255 + 7 * factor**256
    assert _evaluate([0, 255, 256], [5, -3, 7], [(factor, 256)]) == expected


def test_signed_sums(small_sums: None) -> None:
    """Check the endpoints, zero mass, zero to power zero, and exact cancellation."""
    mass = 1 << 29
    assert _evaluate([0, 1], [mass, 0], [(Fraction(), 1)]) == mass
    assert _evaluate([1], [-mass], [(Fraction(-1), 1)]) == mass
    assert _evaluate([3], [mass], [(Fraction(-1), 3)]) == -mass
    assert _evaluate([0], [0], [(Fraction(), 1)]) == 0
    assert _evaluate([0, 1], [1, 2], [(Fraction(-1, 2), 1)]) == 0
    assert _evaluate([0, 1], [-7, 9], [(Fraction(), 1)]) == -7
    tiny = Fraction(-1, 1 << 1074)
    assert _evaluate([0, 1], [-3, 1], [(tiny, 1)]) == tiny - 3


def test_high_bit(small_sums: None) -> None:
    """Changing bit 63 and closing the last key must each transfer through all 64 levels."""
    factors = [Fraction(-1, i + 2) for i in range(64)]
    keys = [0, 1 << 63, (1 << 64) - 1]
    expected = -7 + 2 * factors[-1] + 4 * math.prod(factors)
    assert _evaluate(keys, [-7, 2, 4], [(f, 1) for f in factors]) == expected


def test_bad_stream(small_sums: None) -> None:
    """Reject an invalid table index or length before entering the worker."""
    with pytest.raises(ValueError, match="exponent"):
        _evaluate([3], [1], [(Fraction(1, 2), 2)])
    keys = np.array([0], dtype=np.uint64)
    weights = np.array([1], dtype=np.int32)
    changes = np.array([2], dtype=np.uint64)
    degrees = [(Fraction(1, 2), 1), (Fraction(1, 3), 1)]
    with pytest.raises(ValueError, match="term counts"):
        signed.try_evaluate(keys, weights, degrees, changes[:0], 2)
    for prefixes in (1, 3):
        with pytest.raises(ArithmeticError, match="prefixes"):
            signed.try_evaluate(keys, weights, degrees, changes, prefixes)


def test_signed_interval() -> None:
    """The endpoint signs are distinct only with a strict reconstruction bound."""
    assert signed._centered_value([7], [3], 3) == 3
    assert signed._centered_value([7], [4], 3) == -3
    with pytest.raises(ArithmeticError, match="Ambiguous"):
        signed._centered_value([6], [3], 3)
    with pytest.raises(ArithmeticError, match="Invalid"):
        signed._centered_value([7], [7], 3)
    with pytest.raises(ArithmeticError, match="bound"):
        signed._centered_value([7], [3], 2)


@pytest.mark.parametrize("length", [0, 1, 2])
def test_stop(length: int, small_sums: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop before work, after the final chunk of one modulus, or inside a longer stream."""
    monkeypatch.setattr(signed, "_CHUNK", 1)
    schedule = _threads.run_work_items
    chunk = signed._chunk
    stops: list[threading.Event] = []
    completed: list[int] = []

    def observe(n: int, workers: int, start: Callable[..., Any]) -> None:
        def capture(stop: threading.Event) -> Callable[[int, int], None]:
            stops.append(stop)
            run = start(stop)

            def run_range(left: int, right: int) -> None:
                if not length:
                    stop.set()
                run(left, right)

            return run_range

        schedule(n, workers, capture)

    def record(*args: Any) -> int:
        cursor = chunk(*args)
        if stops:
            completed.append(cursor)
            stops[0].set()
        return cursor

    monkeypatch.setattr(_threads, "run_work_items", observe)
    monkeypatch.setattr(signed, "_chunk", record)
    with _tuning.use_tuning(num_threads=1), pytest.raises(CancelledError):
        if length == 1:
            _evaluate([1], [1], [(Fraction(1, 2), 1)])
        else:
            _commuting_acceptance._evaluate(
                np.array([0, 1], dtype=np.uint64),
                np.array([1, 2], dtype=np.int32),
                [(Fraction(1, 1 << 80), 1)],
            )
    assert completed == ([1] if length else [])


def test_worker_error() -> None:
    """An unconsumed index on a worker must fail the call, not trigger reconstruction."""
    stream = signed._Stream(
        np.array([1], dtype=np.int32),
        np.array([1], dtype=np.uint8),
        np.array([0, 1], dtype=np.uint16),
        np.array([0, 2], dtype=np.int64),
    )
    coefficients = np.ones((2, 1, 2), dtype=np.int64)
    with pytest.raises(ArithmeticError, match="Incomplete"):
        distance_conftest.run_on_a_thread(
            lambda: signed._evaluate_moduli([7, 11], coefficients, stream, 2), timeout=60
        )


def _enable_small_sums(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(signed, "_ENABLED", True)
    monkeypatch.setattr(signed, "_MIN_PREFIXES", 1)
    monkeypatch.setattr(signed, "_MIN_BITS", 0)


def _evaluate(
    keys: list[int], weights: list[int], degrees: list[tuple[Fraction, int]]
) -> Fraction | None:
    """Count distinct high parts independently of the adjacent-key traversal."""
    shift = prefixes = 0
    for _, degree in degrees:
        prefixes += len({key >> shift for key in keys})
        shift += degree.bit_length()
    changes = [a ^ b for a, b in itertools.pairwise(keys)] + [1 << (shift - 1)]
    return signed.try_evaluate(
        np.array(keys, dtype=np.uint64),
        np.array(weights, dtype=np.int32),
        degrees,
        np.array(changes, dtype=np.uint64),
        prefixes,
    )
