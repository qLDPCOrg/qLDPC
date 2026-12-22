# SPDX-License-Identifier: Apache-2.0

"""Match four packed binary keys by joining pairs with equal sums."""

from __future__ import annotations

import functools
import math

import numpy as np
import numpy.typing as npt

from qldpc._compilation import always_compiled

# Split the pairs among 64 passes and reuse one table.
_PAIR_BITS = 6

# Refuse a single crowded pass even when the caller can store many passes of matches.
_MAX_PASS_ROWS = 2**16


def hash_words(words: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    """Hash each row of words to 64 bits with a fixed random linear map.

    The hash of a sum of rows is the sum of their hashes.  Rows that differ can share a hash.
    """
    return _hash_bytes(np.ascontiguousarray(words), _get_byte_hash_tables(words.shape[1]))


def hash_table_bytes(num_words: int) -> int:
    """Bound the array space to build the byte tables, including a temporary of the same size."""
    # Two 8-by-256 word tables and 64 bit images per word, plus byte values and masks.
    return 8 * ((2 * 8 * 256 + 64) * num_words + 5 * 256)


def pair_indices_fit(n: int) -> bool:
    """Whether all pairs of indices fit as signed 32-bit indices into an n by n array."""
    return n * n <= 2**31


def match_four(
    rows: npt.NDArray[np.uint64],
    roots: int,
    budget: int,
    out: npt.NDArray[np.int64] | npt.NDArray[np.uint16],
) -> int | None:
    """Write increasing quadruples of indices whose keys sum to zero and return their count.

    Each row starts with the linear hash of its key, followed by the key itself.  Only the first
    ``roots`` indices may start a quadruple.  The rows of ``out`` are in pass order, not sorted.
    Each pass may write at most ``_MAX_PASS_ROWS`` matches, even if ``out`` has more room.
    A result of None means the join exceeded a limit on pair indices, table storage (``budget``
    bytes), chain visits, or output.  Discard all rows in that case.  For the pass partition and
    table bound, see ``circuits/certification/fault_propagation.md#sec-pair-join``.
    """
    n = len(rows)
    if not pair_indices_fit(n):
        return None
    if n < 4:
        return 0

    # The low hash bits group the keys.  The XOR of two groups gives the pass for their pair.
    num_groups = 1 << _PAIR_BITS
    groups = (rows[:, 0] & np.uint64(num_groups - 1)).astype(np.int64)

    # Half the sum of squared group sizes bounds the number of pairs in any pass.
    # Reserve four bytes per chain head and eight per pair (encoded indices and link).
    group_sizes = np.bincount(groups, minlength=num_groups)
    capacity = int(group_sizes @ group_sizes) // 2
    num_slots = 1 << (capacity - 1).bit_length()
    if 4 * num_slots + 8 * capacity > budget:
        return None

    # Keep indices increasing within each group to stop at the first index on the wrong side.
    group_members = np.argsort(groups, kind="stable")
    group_offsets = np.cumsum([0, *group_sizes], dtype=np.int64)

    # Reuse the table across passes.  Limit chain visits to four per possible right
    # pair on average, so even collisions of all hashes cannot cause a quartic search.
    chain_heads = np.empty(num_slots, dtype=np.int32)
    right_pairs = np.empty((capacity, 2), dtype=np.int32)
    visits_left = 4 * math.comb(n - 2, 2)
    count = 0
    for pair_group in range(num_groups):
        added, visits_left = _join_pass(
            rows,
            roots,
            groups,
            group_members,
            group_offsets,
            pair_group,
            chain_heads,
            right_pairs,
            visits_left,
            out[count : count + _MAX_PASS_ROWS],
        )
        if added < 0:
            return None
        count += added
    return count


# Building the tables can take longer than hashing a small set of keys.  Keep the widths used last.
@functools.lru_cache(maxsize=8)
def _get_byte_hash_tables(num_words: int) -> npt.NDArray[np.uint64]:
    """The read-only tables of ``hash_words`` for rows of this many words (see ``_hash_bytes``)."""
    # Bit ``b`` of word ``c`` adds ``images[c, b]`` to the hash.  Tabulate the hash of each value of
    # each byte of each word, so that a row takes one lookup per byte rather than steps per bit.
    images = np.random.default_rng(0).integers(2**64, size=(num_words, 64), dtype=np.uint64)
    byte_images = images.reshape(num_words, 8, 8)
    byte_values = np.arange(256)
    tables = np.zeros((num_words, 8, 256), dtype=np.uint64)
    for bit in range(8):
        has_bit = ((byte_values >> bit) & 1).astype(np.uint64)
        tables ^= byte_images[:, :, bit, None] * has_bit
    tables.flags.writeable = False
    return tables


@always_compiled
def _hash_bytes(
    words: npt.NDArray[np.uint64], tables: npt.NDArray[np.uint64]
) -> npt.NDArray[np.uint64]:
    """Hash each row of words with tables of the hashes of bytes.

    A row hashes to the XOR, over each byte ``k`` of each word ``c``, of ``tables[c, k, v]`` for the
    value ``v`` of that byte.
    """
    hashes = np.zeros(len(words), dtype=np.uint64)
    byte_mask = np.uint64(0xFF)
    for row in range(len(words)):
        hashed = np.uint64(0)
        for column in range(words.shape[1]):
            word = words[row, column]
            for byte in range(8):
                value = np.int64((word >> np.uint64(8 * byte)) & byte_mask)
                hashed ^= tables[column, byte, value]
        hashes[row] = hashed
    return hashes


@always_compiled
def _join_pass(
    rows: npt.NDArray[np.uint64],
    roots: int,
    groups: npt.NDArray[np.int64],
    group_members: npt.NDArray[np.int64],
    group_offsets: npt.NDArray[np.int64],
    pair_group: int,
    chain_heads: npt.NDArray[np.int32],
    right_pairs: npt.NDArray[np.int32],
    visits_left: int,
    out: npt.NDArray[np.int64] | npt.NDArray[np.uint16],
) -> tuple[int, int]:
    """Match each left pair with later pairs that have exactly the same sum.

    For a left pair ``(i, j)`` with ``i < roots``, look up right pairs ``(k, last)`` with
    ``i < j < k < last``.  This pass handles only pairs whose sum hashes to ``pair_group`` in
    the low bits.  Given one key, XOR its group with ``pair_group`` to find its partners' group.

    Return the number of quadruples written to ``out`` and the number of chain visits left.
    Report -1 rows if a needed visit or output row would exceed its limit.
    """
    n = len(rows)
    chain_heads.fill(-1)
    num_pairs = count = 0
    slot_mask = np.uint64(len(chain_heads) - 1)

    # Moving j backwards lets us keep all earlier insertions.  At each step only the
    # right pairs starting at k = j + 1 become eligible for the first time.
    for j in range(n - 3, 0, -1):
        # Insert those pairs.  The low hash bits chose the pass; the next bits choose
        # the slot.  Each entry stores the two indices and a link to the previous entry.
        k = j + 1
        group = groups[k] ^ pair_group
        for pos in range(group_offsets[group + 1] - 1, group_offsets[group] - 1, -1):
            last = group_members[pos]
            if last <= k:
                break
            slot = ((rows[k, 0] ^ rows[last, 0]) >> np.uint64(_PAIR_BITS)) & slot_mask
            right_pairs[num_pairs, 0], right_pairs[num_pairs, 1] = k * n + last, chain_heads[slot]
            chain_heads[slot] = num_pairs
            num_pairs += 1

        # The table now holds exactly the right pairs of this pass starting after j.
        # Probe it with the left pairs ending at j that begin with an allowed first index.
        group = groups[j] ^ pair_group
        for pos in range(group_offsets[group], group_offsets[group + 1]):
            i = group_members[pos]
            if i >= min(j, roots):
                break
            slot = ((rows[i, 0] ^ rows[j, 0]) >> np.uint64(_PAIR_BITS)) & slot_mask
            link = chain_heads[slot]

            # A slot can hold unrelated pairs.  Check the hash and every word of the key.
            while link >= 0:
                if not visits_left:
                    return -1, visits_left
                visits_left -= 1
                code = int(right_pairs[link, 0])
                k, last = code // n, code % n
                for col in range(rows.shape[1]):
                    if rows[i, col] ^ rows[j, col] ^ rows[k, col] ^ rows[last, col]:
                        break
                else:
                    if count == len(out):
                        return -1, visits_left
                    out[count, 0], out[count, 1] = i, j
                    out[count, 2], out[count, 3] = k, last
                    count += 1
                link = right_pairs[link, 1]
    return count, visits_left
