# SPDX-License-Identifier: Apache-2.0

"""Check indexed words against literal subsets and rotation products."""

from __future__ import annotations

import itertools
import operator
from collections import Counter
from functools import reduce

import pytest
import stim

from qldpc.experimental.circuits.non_clifford import get_circuit_error_propagation_table
from qldpc.experimental.circuits.non_clifford._fault_analysis import FaultAnalyzer
from qldpc.experimental.circuits.non_clifford._positive_join import (
    _Budget,
    _close,
    _Exhausted,
    _Value,
    supported_words,
)
from qldpc.experimental.circuits.non_clifford._signed_response import Response, SignedFrame


def test_literal_words() -> None:
    """Compare every supported choice, including tied pairs and interleaved bin indices."""
    # Start the active rotations in the second word of the flip mask.
    circuit = stim.Circuit("SPP[T] X1\nSPP_DAG[T] X1\n" * 32)
    circuit += stim.Circuit("""
        SPP[T] X1 X2 X1 X2
        SPP_DAG[T] X1 X2 X1 X2
        M 1 2 3 4 5
        DETECTOR rec[-5]
        DETECTOR rec[-4]
    """)
    circuit += stim.Circuit("DETECTOR\n" * 62)
    circuit += stim.Circuit("DETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 4, data_qubits=[0])
    frame = SignedFrame.build(analyzer)
    assert frame is not None

    # The first two bits are in the rotation span.  The high bits give seven nonzero
    # remainders.  Two bins each supply four distinct points.
    high = 1 << 64
    rows = [
        (0, 0),
        (3, 0),
        (1, high),
        (3, 1),
        (1, high + 1),
        (3, 2),
        (1, high + 2),
        (3, 3),
        (1, high + 3),
        (5, 1),
        (5, 0),
        (2, high),
        (0, 2 * high),
        (0, 3 * high),
        (0, 4 * high),
        (0, 5 * high),
        (0, 6 * high),
        (0, 7 * high),
    ]
    values = [_Value(flags & ~3, flips << 64, flags, (0,)) for flips, flags in rows]
    values[0] = _Value(0, 0, 0, (0, 0))
    values[2] = _Value(high, 1 << 64, high, (7, 7))
    mask = (1 << 67) - 1

    # Expand (I + iX) on each flipped forward occurrence, ignoring normalization.
    # The same first two outcomes appear in the selected and outside coordinates.
    expected: list[tuple[tuple[int, ...], int, int]] = [((2, 2), 0, 0)]
    for size in range(1, 6):
        for ids in itertools.combinations(range(int(size > 1), len(rows)), size):
            flips = reduce(operator.xor, (rows[i][0] for i in ids))
            flags = reduce(operator.xor, (rows[i][1] for i in ids))
            amplitudes = [1 + 0j, 0j, 0j, 0j]
            for bit, axis in enumerate((1, 2, 1, 2)):
                if flips >> bit & 1:
                    amplitudes = [x + 1j * amplitudes[j ^ axis] for j, x in enumerate(amplitudes)]
            if flags < 4 and amplitudes[flags]:
                expected.append((ids, flips << 64, flags | (flags << 67)))

    # Check the entire prefix requested at each radius, without fixing order within a layer.
    for weight in range(1, 6):
        actual = []
        for ids, flips, response, point in supported_words(
            values, weight, frame.compile, mask, _Budget(100_000), max_entries=1000
        ):
            assert response == frame.compile(flips)
            actual.append((tuple(sorted(ids)), flips, point))
        prefix = [row for row in expected if len(row[0]) <= weight]
        assert sorted(actual) == sorted(prefix)
        assert [len(ids) for ids, _, _ in actual] == sorted(len(ids) for ids, _, _ in prefix)


def test_closing_keys() -> None:
    """Keep the affine offset and all high bits when scanning or enumerating the support."""
    high = 1 << 128
    response = Response(high, {2: 6, 1: 3}, 0, 0, 0)
    keys = {high ^ 8 ^ x for x in (0, 3, 6, 5)}
    expected = {(key, key ^ 8) for key in keys}
    for rows in (keys, keys | {8, 9}):
        assert set(_close(rows, 8, response, high | 15, _Budget(4))) == expected
    wide = Response(0, {1 << i: 1 << i for i in range(70)}, 0, 0, 0)
    assert list(_close({high, 1}, 0, wide, 2 * high - 1, _Budget(2))) == [(1, 1)]

    # A direction indexed by the wrong pivot makes a target unreachable by the signed lift.
    invalid = Response(0, {1: 2}, 0, 0, 0)
    with pytest.raises(RuntimeError, match="lift"):
        list(_close({0, 1, 2}, 0, invalid, 3, _Budget(2)))


def test_five_bin_multiplicities() -> None:
    """Use three independent X turns to check all seven bin multiplicities for five values."""
    circuit = stim.Circuit("""
        SPP[T] X4 X5 X6
        SPP_DAG[T] X4 X5 X6
        M 1 2 3 4 5 6
    """)
    for index in range(-6, 0):
        circuit.append("DETECTOR", [stim.target_rec(index)])
    frame = SignedFrame.build(FaultAnalyzer(get_circuit_error_propagation_table(circuit), 5))
    assert frame is not None

    # The first three records have fixed outcomes.  On the last three, flipping a
    # rotation permits either outcome.  Interleave the values from different bins.
    fixed = [0, 1, 2, 0, 1, 0, 1, 3, 0, 1, 2, 1, 0, 4, 7, 0]
    flips = [7, 7, 7, 7, 1, 0, 7, 7, 7, 2, 1, 7, 7, 7, 7, 7]
    shift = [0, 0, 0, 1, 0, 4, 1, 0, 2, 0, 0, 2, 3, 0, 0, 4]
    values = [_Value(r, f, r | d << 3, (0,)) for r, f, d in zip(fixed, flips, shift, strict=True)]

    # Enumerate all five-value subsets directly.  The fixed bits must cancel, and only
    # flipped rotations can account for the remaining shifts.
    expected = []
    partitions = set()
    for ids in itertools.combinations(range(len(values)), 5):
        if reduce(operator.xor, (fixed[i] for i in ids)):
            continue
        mask = reduce(operator.xor, (flips[i] for i in ids))
        moved = reduce(operator.xor, (shift[i] for i in ids))
        if not moved & ~mask:
            expected.append(ids)
            counts = Counter((fixed[i], flips[i]) for i in ids)
            partitions.add(tuple(sorted(counts.values())))
    # The bin counts partition five as 5, 4+1, 3+2, 3+1+1, 2+2+1, 2+1+1+1, or 1+1+1+1+1.
    assert len(partitions) == 7

    # Compare the indexed choices with the supported subsets, ignoring index order.
    actual = [
        tuple(sorted(ids))
        for ids, _, _, _ in supported_words(
            values, 5, frame.compile, 63, _Budget(100_000), max_entries=1000
        )
        if len(ids) == 5
    ]
    assert sorted(actual) == expected


def test_limits() -> None:
    """Check both limits, including work exhaustion after the last match."""
    circuit = stim.Circuit("SPP[T] X1 X2\nSPP_DAG[T] X1 X2\nM 1 2 3 4")
    circuit += stim.Circuit(
        "DETECTOR rec[-4]\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
    )
    frame = SignedFrame.build(FaultAnalyzer(get_circuit_error_propagation_table(circuit), 4))
    assert frame is not None
    values = [_Value(12, 0, x, (0,)) for x in range(12, 16)]
    # Four points, one bin, two bit postings, and six pairs.
    for entries in (0, 6, 12):
        with pytest.raises(_Exhausted):
            list(supported_words(values, 4, frame.compile, 15, _Budget(1000), max_entries=entries))
    for invalid in (0, 6):
        with pytest.raises(ValueError):
            list(supported_words(values, invalid, frame.compile, 15, _Budget(1000), max_entries=13))
    assert not list(supported_words(values, 1, frame.compile, 15, _Budget(4), max_entries=0))
    assert not list(supported_words(values, 2, frame.compile, 15, _Budget(100), max_entries=7))
    assert not list(supported_words(values[:1], 4, frame.compile, 15, _Budget(100), max_entries=4))

    budget = _Budget(1000)
    words = list(supported_words(values, 4, frame.compile, 15, budget, max_entries=13))
    assert [ids for ids, _, _, _ in words] == [(0, 1, 2, 3)]
    needed = 1000 - budget.remaining
    assert (
        list(supported_words(values, 4, frame.compile, 15, _Budget(needed), max_entries=13))
        == words
    )
    short = supported_words(values, 4, frame.compile, 15, _Budget(needed - 1), max_entries=13)
    with pytest.raises(_Exhausted):
        for i, word in enumerate(short):
            assert word == words[i]

    # Only the zero flag matches.  The other three flags are distinct and have nonzero XOR,
    # so the last visit must miss regardless of the order within each weight.
    single = [_Value(0, 0, 0, (0,)), *values[:3]]
    budget = _Budget(1000)
    words = list(supported_words(single, 4, frame.compile, 15, budget, max_entries=13))
    assert [ids for ids, _, _, _ in words] == [(0,)]
    needed = 1000 - budget.remaining
    short = supported_words(single, 4, frame.compile, 15, _Budget(needed - 1), max_entries=13)
    assert next(short) == words[0]
    with pytest.raises(_Exhausted):
        next(short)


def test_pair_construction_budget() -> None:
    """Building the 120 pairs exceeds 100 visits, even though no triple is supported."""
    circuit = stim.Circuit("SPP[T] X1 X2 X3 X4\nSPP_DAG[T] X4 X3 X2 X1\nM 1 2 3 4 5")
    for index in range(-5, 0):
        circuit.append("DETECTOR", [stim.target_rec(index)])
    frame = SignedFrame.build(FaultAnalyzer(get_circuit_error_propagation_table(circuit), 3))
    assert frame is not None
    values = [_Value(16, 0, flags, (0,)) for flags in range(16, 32)]
    with pytest.raises(_Exhausted):
        list(supported_words(values, 3, frame.compile, 31, _Budget(100), max_entries=200))
    assert not list(supported_words(values, 3, frame.compile, 31, _Budget(200), max_entries=200))
