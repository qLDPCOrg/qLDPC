# SPDX-License-Identifier: Apache-2.0

"""Tests of packed key matching against exhaustive search."""

from __future__ import annotations

import itertools
import math
import operator
from functools import reduce
from typing import Any

import numpy as np
import pytest

from . import _xor_join


def test_match_sparse() -> None:
    """A zero sum can extend with equal keys from one index or two, or with a zero key."""
    for weight, keys in [(5, [1, 2, 4, 3]), (6, [1, 2, 4, 8, 11])]:
        for values, copies in [
            (keys, 2),
            (keys, 1),
            ([*keys, 4], 1),
            ([0, *keys, 4, 3], 3),
        ]:
            capacities = np.ones(len(values), dtype=np.int64)
            capacities[2] = copies
            for high in [(), (0, len(values) - 1), (len(values) - 1,)]:
                flags = [v + ((i in high) << 64) for i, v in enumerate(values)]
                words = np.array([[v, i in high] for i, v in enumerate(values)], dtype=np.uint64)
                for roots in (1, len(values)):
                    expected = [
                        list(row)
                        for row in itertools.combinations_with_replacement(
                            range(len(values)), weight
                        )
                        if row[0] < roots
                        and all(row.count(i) <= capacities[i] for i in row)
                        and not reduce(operator.xor, (flags[i] for i in row))
                    ]
                    hits = _xor_join.match_sparse(words, weight, roots, capacities, 2**16)
                    assert hits is not None and hits.tolist() == expected


def test_sparse_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse the whole listing on running out of space or visits, even after a match."""
    keys = np.zeros((2, 1), dtype=np.uint64)
    capacities = np.array([5, 1], dtype=np.int64)
    with monkeypatch.context() as limited:
        limited.setattr(_xor_join, "_MAX_MATCHES", 1)
        assert _xor_join.match_sparse(keys, 5, 2, capacities, 2**16) is None
    hits = _xor_join.match_sparse(keys, 5, 2, capacities, 2**16)
    assert hits is not None and hits.tolist() == [[0, 0, 0, 0, 0], [0, 0, 0, 0, 1]]

    # Five visits write the first row but leave the second untried, with space for both.
    rows = np.full_like(hits, -1)
    assert _xor_join._walk(keys, *_xor_join.get_bit_index(keys), 2, capacities, rows, 5) == -1
    assert rows.tolist() == [hits[0].tolist(), [-1] * 5]
    monkeypatch.setattr(_xor_join, "_MAX_VISITS", 5)
    assert _xor_join.match_sparse(keys, 5, 2, capacities, 2**16) is None


def test_partition_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both roots fit in separate blocks, but they share the memory and visit limits."""
    keys = np.zeros((6, 0), dtype=np.uint64)
    expected = list(itertools.combinations(range(6), 5))
    # Five rows start at 0 and one at 1.  Reserve one offset, the stack, and six matches.
    monkeypatch.setattr(_xor_join, "_MAX_MATCHES", 5)
    setup = 1 + 5 * 4
    size = 8 * (setup + 6 * 19)
    hits = _xor_join.match_sparse(keys, 5, 2, None, size, partition=True)
    assert hits is not None and np.array_equal(hits, expected)
    assert _xor_join.match_sparse(keys, 5, 2, None, size - 1, partition=True) is None

    # Four rows per sort leave room for six rows overall but not for the first root.
    with monkeypatch.context() as limited:
        limited.setattr(_xor_join, "_MAX_MATCHES", 4)
        assert _xor_join.match_sparse(keys, 5, 2, None, size, partition=True) is None

    # After each root the walk tries all six indices at every increasing prefix of length
    # one through four.  There are 1+5+10+10 such prefixes for root 0 and 1+4+6+4 for root 1.
    monkeypatch.setattr(_xor_join, "_MAX_VISITS", 0)
    size = 8 * (setup + 2 + 6 * (26 + 15))
    hits = _xor_join.match_sparse(keys, 5, 2, None, size, partition=True)
    assert hits is not None and np.array_equal(hits, expected)
    assert _xor_join.match_sparse(keys, 5, 2, None, size - 1, partition=True) is None


def test_sparse_space() -> None:
    """Count the sentinel offset even without keys or bits, and allow reuse of an index."""
    for n, words in [(0, 1), (0, 0), (1, 0), (1, 1)]:
        keys = np.zeros((n, words), dtype=np.uint64)
        capacities = np.array([5] * n, dtype=np.int64)
        bits = 64 * words
        index = n * bits + (bits + 1) + bits
        stack = 5 * (words + 4)
        # Three five-word rows and four words of sorting space for each match.
        size = 8 * (index + stack + n * 19)
        hits = _xor_join.match_sparse(keys, 5, n, capacities, size)
        assert hits is not None and hits.tolist() == [[0] * 5] * n
        assert _xor_join.match_sparse(keys, 5, n, capacities, size - 1) is None

    # With a borrowed index only the stack and one match need space.
    flags = np.array([[1], [2], [4], [8], [15]], dtype=np.uint64)
    size = 8 * (25 + 19)
    bit_index = _xor_join.get_bit_index(flags)
    hits = _xor_join.match_sparse(flags, 5, 1, None, size, bit_index)
    assert hits is not None and hits.tolist() == [[0, 1, 2, 3, 4]]
    assert _xor_join.match_sparse(flags, 5, 1, None, size - 1, bit_index) is None

    wide = np.zeros((0, 252), dtype=np.uint64)
    assert _xor_join.match_sparse(wide, 4, 0, None, 2**20) is not None
    assert _xor_join.match_sparse(wide, 5, 0, None, 2**20) is None


def test_hash_words() -> None:
    """The linear map stays fixed across widths and cache misses."""
    keys = np.array([[1, 2**63], [5, 2], [4, 2**63 + 2], [0, 0]], dtype=np.uint64)
    hashes = _xor_join.hash_words(keys)
    # Building the table needs a temporary array as large as the table we keep.
    table = _xor_join._get_byte_hash_tables(2)
    assert _xor_join.hash_table_bytes(2) >= 2 * table.nbytes
    assert hashes[0] ^ hashes[1] == hashes[2] and hashes[3] == 0
    _xor_join._get_byte_hash_tables.cache_clear()
    assert np.array_equal(_xor_join.hash_words(np.pad(keys, ((0, 0), (0, 1)))), hashes)


def test_match_four() -> None:
    """Compare exact matches with repeated keys, a zero key, and collisions in every hash bit."""
    keys = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 2**63], [2, 0], [1, 0]], np.uint64)
    for tags in (_xor_join.hash_words(keys), np.zeros(len(keys), np.uint64)):
        rows = np.column_stack((tags, keys))
        for roots in (1, len(keys)):
            expected = [
                list(ids)
                for ids in itertools.combinations(range(len(keys)), 4)
                if ids[0] < roots and not np.bitwise_xor.reduce(keys[list(ids)]).any()
            ]
            out = np.empty((len(expected), 4), dtype=np.uint16)
            assert _xor_join.match_four(rows, roots, 1024, out) == len(expected)
            assert sorted(out.tolist()) == expected
            assert _xor_join.match_four(rows, roots, 1024, out[:-1]) is None


def test_crowded_pass() -> None:
    """One pass can fill an output buffer of more than 65,536 rows."""
    # Only the first 128 keys can start a match.  The extra keys raise the visit limit.
    # Their shared high bit requires exactly two in any match containing them, but the other
    # two keys would then have distinct low seven bits.  Shift the hash so all pairs land
    # in the same pass.
    keys = np.arange(256, dtype=np.uint64)
    keys[128:] <<= 7
    rows = np.stack((keys << 6, keys), axis=1, dtype=np.uint64)

    # Any three distinct seven-bit keys determine a fourth.  Each match contains four triples.
    count = math.comb(128, 3) // 4
    out = np.empty((count, 4), dtype=np.uint16)
    assert _xor_join.match_four(rows, 128, 2**20, out) == count
    assert np.all(out[:, :-1] < out[:, 1:])
    assert np.all(out[:, 3] < 128)
    assert not np.bitwise_xor.reduce(out, axis=1).any()
    assert len(np.unique(out, axis=0)) == count
    assert _xor_join.match_four(rows, 128, 2**20, out[:-1]) is None


def test_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A skewed table needs both its heads and its links, and visits have a separate limit."""
    assert _xor_join.pair_indices_fit(46340)
    assert not _xor_join.pair_indices_fit(46341)
    out = np.empty((128, 4), dtype=np.int64)
    rows = np.zeros((46341, 1), dtype=np.uint64)
    assert _xor_join.match_four(rows, 1, 1024, out) is None
    assert _xor_join.match_four(rows[:3], 1, 0, out) == 0

    # For seven keys in one group the join reserves 24 pair slots and 32 heads.
    sizes: set[int] = set()
    join_pass = _xor_join._join_pass

    def measure(*args: Any) -> tuple[int, int]:
        heads, pairs = args[6:8]
        sizes.add(heads.nbytes + pairs.nbytes)
        return join_pass(*args)

    monkeypatch.setattr(_xor_join, "_join_pass", measure)
    size = 24 * 8 + 32 * 4
    assert _xor_join.match_four(rows[:7], 7, size - 1, out) is None
    assert _xor_join.match_four(rows[:7], 7, size, out) == 35
    assert sizes == {size}

    # Nine equal keys need 126 visits, more than the limit of 84.
    assert _xor_join.match_four(rows[:9], 9, 1024, out) is None


def test_visit_limit_across_passes() -> None:
    """The two passes need 50 and 120 visits, each within the shared limit of 144."""
    keys = np.arange(11, dtype=np.uint64) % 2
    rows = np.column_stack((keys, keys))
    out = np.empty((170, 4), dtype=np.int64)
    assert _xor_join.match_four(rows, 11, 1024, out) is None
