# SPDX-License-Identifier: Apache-2.0

"""Tests of the packed four-key join against exhaustive search."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qldpc import _xor_join


def test_hash_words() -> None:
    """The linear map stays fixed across widths and cache misses."""
    keys = np.array([[1, 2**63], [5, 2], [4, 2**63 + 2], [0, 0]], dtype=np.uint64)
    hashes = _xor_join.hash_words(keys)
    assert _xor_join.hash_table_bytes(2) >= _xor_join._get_byte_hash_tables(2).nbytes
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


def test_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A skewed table needs both its heads and its links, and visits have a separate limit."""
    assert _xor_join.pair_indices_fit(46340)
    assert not _xor_join.pair_indices_fit(46341)
    out = np.empty((128, 4), dtype=np.int64)
    rows = np.zeros((46341, 1), dtype=np.uint64)
    assert _xor_join.match_four(rows, 1, 1024, out) is None
    assert _xor_join.match_four(rows[:3], 1, 0, out) == 0

    # Seven keys in one group need 24 pairs and 32 heads.  Nine need 126 visits, more than 84.
    size = 24 * 8 + 32 * 4
    assert _xor_join.match_four(rows[:7], 7, size - 1, out) is None
    assert _xor_join.match_four(rows[:7], 7, size, out) == 35
    assert _xor_join.match_four(rows[:9], 9, 1024, out) is None
    monkeypatch.setattr(_xor_join, "_MAX_PASS_ROWS", 34)
    assert _xor_join.match_four(rows[:7], 7, size, out) is None
