# SPDX-License-Identifier: Apache-2.0

"""Match packed binary keys by their set bits or, at weight four, by joining pairs."""

from __future__ import annotations

import functools
import math
from bisect import bisect_left

import numpy as np
import numpy.typing as npt

from qldpc._binary import trailing_zeros_word
from qldpc._compilation import always_compiled

# Bound the walk before falling back, and the number of rows in one sort.
_MAX_VISITS = 2**22
_MAX_MATCHES = 2**16

# Split the pairs among 64 passes and reuse one table.
_PAIR_BITS = 6

# Refuse a single crowded pass even when the caller can store many passes of matches.
_MAX_PASS_ROWS = 2**16


####################################################################################################
# Matching by set bits


def match_sparse(
    keys: npt.NDArray[np.uint64],
    weight: int,
    roots: int,
    capacities: npt.NDArray[np.int64] | None,
    budget: int,
    bit_index: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]] | None = None,
    *,
    partition: bool = False,
) -> npt.NDArray[np.int64] | None:
    """List the nondecreasing rows of ``weight`` indices whose keys sum to zero.

    For positive ``weight`` and ``0 <= roots <= len(keys)``, the first index must be below
    ``roots``, and each index occurs at most as often as its capacity (once if ``capacities``
    is None).  Reuse ``bit_index`` from ``get_bit_index(keys)`` if supplied.  The byte budget
    covers new array storage, not these inputs.

    Return the rows in lexicographic order, or None without a prefix if a space or work limit
    prevents completion.  When the ordinary listing cannot fit, ``partition`` allows separate
    sorts by smallest index and a walk budget proportional to the available storage.  See
    ``fault_propagation.md#sec-sparse-matching``.
    """
    # Bound the stack and the work per visit, which scans at most one key and one path.
    n, words = keys.shape
    setup = weight * (words + 4)
    if bit_index is None:
        # At most n entries per bit, one more offset than bits, and one cursor per bit.
        bits = 64 * words
        setup += n * bits + (bits + 1) + bits
    if 8 * setup > budget or words + weight > 256:
        return None
    offsets, indices = get_bit_index(keys) if bit_index is None else bit_index

    # Reserve the rows, the ordered result, a sorted block, and sorting scratch including
    # the permutation.  During the walk the spare rows cover sorting one path at a time.
    available = budget // 8 - setup
    limit = min(available // (3 * weight + 4), _MAX_MATCHES * (roots if partition else 1))
    visits = max(_MAX_VISITS, available) if partition else _MAX_VISITS
    rows = np.empty((limit, weight), dtype=np.int64)
    count = _walk(keys, offsets, indices, roots, capacities, rows, visits)
    if count < 0:
        return None

    # The first column is already ordered.  Keep rows with the same first index together so
    # that sorting each block suffices.  Return None if even one such group is too large.
    matches = rows[:count]
    ordered = np.empty_like(matches)
    start = 0
    while start < count:
        end = start + _MAX_MATCHES
        if end < count:
            end = bisect_left(matches[:, 0], matches[end, 0], start, end)
            if end == start:
                return None
        block = matches[start:end]
        ordered[start:end] = block[np.lexsort(block.T[::-1])]
        start = end
    return ordered


@always_compiled
def get_bit_index(
    keys: npt.NDArray[np.uint64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Index keys by set bit, with ``indices[offsets[b]:offsets[b + 1]]`` in increasing order."""
    # Count the keys of each bit, and sum the counts into offsets.
    num_keys, num_words = keys.shape
    offsets = np.zeros(64 * num_words + 1, dtype=np.int64)
    for each in range(num_keys):
        for word in range(num_words):
            remaining = keys[each, word]
            while remaining:
                offsets[64 * word + trailing_zeros_word(remaining) + 1] += 1
                remaining &= remaining - np.uint64(1)
    for entry in range(64 * num_words):
        offsets[entry + 1] += offsets[entry]

    # List the keys of each bit, in increasing order.
    indices = np.empty(offsets[-1], dtype=np.int64)
    next_entries = offsets[:-1].copy()
    for each in range(num_keys):
        for word in range(num_words):
            remaining = keys[each, word]
            while remaining:
                bit = 64 * word + trailing_zeros_word(remaining)
                indices[next_entries[bit]] = each
                next_entries[bit] += 1
                remaining &= remaining - np.uint64(1)
    return offsets, indices


@always_compiled
def _walk(
    keys: npt.NDArray[np.uint64],
    offsets: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
    roots: int,
    capacities: npt.NDArray[np.int64] | None,
    rows: npt.NDArray[np.int64],
    visits: int,
) -> int:
    """Write matches in traversal order or return -1 to discard them.

    See ``fault_propagation.md#sec-sparse-matching`` for why each match has one path.
    """
    # At each depth, try the keys with the lowest set bit of the sum so far.  When the sum is
    # zero, try every key (only the roots at depth zero).
    weight = rows.shape[1]
    chosen = np.empty(weight, dtype=np.int64)
    bits = np.empty(weight, dtype=np.int64)
    starts = np.empty(weight, dtype=np.int64)
    ends = np.empty(weight, dtype=np.int64)
    sums = np.empty((weight, keys.shape[1]), dtype=np.uint64)
    bits[0], starts[0], ends[0] = -1, 0, roots
    depth = count = 0
    while depth >= 0:
        if starts[depth] == ends[depth]:
            depth -= 1
            continue
        if visits == 0:
            return -1
        visits -= 1
        entry = starts[depth]
        starts[depth] += 1
        index = entry if bits[depth] < 0 else indices[entry]

        # A choice excludes its earlier siblings from the rest of the path, not other copies
        # of itself.  Count those against its capacity.
        left = 1 if capacities is None else capacities[index]
        for earlier in range(depth):
            if index == chosen[earlier]:
                left -= 1
            elif index < chosen[earlier]:
                bit = bits[earlier]
                if bit < 0 or keys[index, bit // 64] >> np.uint64(bit % 64) & np.uint64(1):
                    left = 0
                    break
        if left == 0:
            continue
        chosen[depth] = index

        # Find the next bit, testing the full sum even at the last depth.
        bit = -1
        for word in range(keys.shape[1]):
            value = keys[index, word]
            if depth:
                value ^= sums[depth - 1, word]
            sums[depth, word] = value
            if bit < 0 and value:
                bit = 64 * word + trailing_zeros_word(value)
        if depth + 1 == weight:
            if bit < 0:
                if count == len(rows):
                    return -1
                rows[count] = np.sort(chosen)
                count += 1
            continue

        # A proper zero sum need not be zero before projection.  Start another part of the match.
        depth += 1
        bits[depth] = bit
        if bit < 0:
            starts[depth], ends[depth] = 0, len(keys)
        else:
            starts[depth], ends[depth] = offsets[bit], offsets[bit + 1]
    return count


####################################################################################################
# Joining pairs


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
    table bound, see ``fault_propagation.md#sec-pair-join``.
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
