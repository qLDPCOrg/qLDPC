# SPDX-License-Identifier: Apache-2.0

"""Index supported words through weight five (certification.md#sec-indexed-words)."""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Collection, Iterator, Sequence

from ._signed_response import Response

_IDs = tuple[int, ...]
_Bin = dict[int, int]
_Pairs = dict[int, list[tuple[int, int]]]


def supported_words(
    values: list[_Value],
    weight: int,
    compile_response: Callable[[int], Response],
    detector_mask: int,
    budget: _Budget,
    *,
    max_entries: int,
) -> Iterator[tuple[_IDs, int, Response, int]]:
    """Yield value indices, rotation flips, signed response, and lifted point in weight order.

    Supply one value per distinct representative flag and flip set, with remainders from the
    same signed frame.  A repeated index means two distinct classes at that value.  The caller
    must check restoration and prove the bound for every class product, individually or
    together, even for a word with zero total flags.

    ``budget`` limits work visits.  ``max_entries`` counts indexed values, bin keys, bit
    postings, and pairs, not bytes.
    Exceeding either limit raises ``_Exhausted``; a partial stream proves no bound.
    """
    if not 1 <= weight <= 5:
        raise ValueError("The indexed search covers weights one through five")

    # A zero extended flag can matter only at weight one.  A repeated nonzero value can
    # matter only at weight two, where the two classes cancel each other's flags and flips.
    for i, value in enumerate(values):
        budget.visit()
        if not value.remainder:
            response = compile_response(value.flips)
            point = response.lift(value.flags, detector_mask)
            if point is not None:
                yield (i,), value.flips, response, point
    if weight == 1:
        return

    # Keep input order within each bin.  Nonzero values in one bin have distinct flags.
    bins: dict[tuple[int, int], _Bin] = {}
    for i, value in enumerate(values):
        budget.visit()
        if not (value.flips or value.flags):
            continue
        if len(value.tails) > 1:
            yield (i, i), 0, compile_response(0), 0
        if max_entries < 1:
            raise _Exhausted
        max_entries -= 1
        bins.setdefault((value.remainder, value.flips), {})[value.flags] = i

    # Index exact remainders and their set bits.  Multiple flip sets can share a remainder.
    keys = list(bins)
    groups = list(bins.values())
    by_key: dict[int, list[int]] = {}
    postings: dict[int, list[int]] = {}
    for i, (key, _) in enumerate(keys):
        cost = 1 + key.bit_count()
        if cost > max_entries:
            raise _Exhausted
        max_entries -= cost
        budget.visit(cost)
        by_key.setdefault(key, []).append(i)
        while key:
            bit = key & -key
            postings.setdefault(bit, []).append(i)
            key ^= bit

    # Two distinct points in a bin cannot pass on their own: their flips cancel but
    # their detector flags differ.  Only longer words need the pair index.
    pairs: _Pairs = {}
    if weight >= 3:
        num_pairs = sum(math.comb(len(group), 2) for group in groups)
        if num_pairs > max_entries:
            raise _Exhausted
        budget.visit(num_pairs)
        for group in groups:
            for a, b in itertools.combinations(group, 2):
                pairs.setdefault(a ^ b, []).append((group[a], group[b]))

    # Choose the bins used an odd number of times, then complete the word with pairs.
    for size in range(2, weight + 1):
        for count in range(size, -1, -2):
            if count < size and (size == 2 or not pairs):
                continue
            for odd in _closed_bins(keys, by_key, postings, count, budget):
                flips = 0
                for i in odd:
                    flips ^= keys[i][1]
                response = compile_response(flips)
                odd_groups = [groups[i] for i in odd]
                for ids, point in _complete(
                    odd_groups, size - count, pairs, values, response, detector_mask, budget
                ):
                    yield ids, flips, response, point


@dataclasses.dataclass(frozen=True)
class _Value:
    """One extended flag, its detector remainder, and its classes' syndrome and logical bits."""

    remainder: int
    flips: int
    flags: int
    tails: tuple[int, ...]


class _Exhausted(Exception):
    """The positive proof reached a work or workspace limit."""


@dataclasses.dataclass
class _Budget:
    remaining: int

    def visit(self, count: int = 1) -> None:
        if self.remaining < count:
            raise _Exhausted
        self.remaining -= count


def _complete(
    groups: list[_Bin],
    num_paired_values: int,
    pairs: _Pairs,
    values: list[_Value],
    response: Response,
    mask: int,
    budget: _Budget,
) -> Iterator[tuple[_IDs, int]]:
    """Close on one pair, or on a point in the largest bin if all bins occur once."""
    if not num_paired_values:
        groups.sort(key=len)
        last = groups.pop()

    # With two pairs, the first follows zero or one unpaired values.
    budget.visit(sum(map(len, groups)))
    openings = itertools.product(*(group.values() for group in groups))
    for opening in _openings(openings, num_paired_values, pairs, values, budget):
        budget.visit()
        flags = 0
        for j in opening:
            flags ^= values[j].flags
        if not num_paired_values:
            for key, point in _close(last, flags, response, mask, budget):
                yield (*opening, last[key]), point
            continue

        # Order pairs by their first index.  Within a bin, all earlier choices must
        # precede both endpoints, ruling out interleaving pairs and reused points.
        for key, point in _close(pairs, flags, response, mask, budget):
            for a, b in pairs[key]:
                budget.visit()
                if num_paired_values == 4 and opening[-2] >= a:
                    continue
                if not _follows(opening, a, values):
                    continue
                yield (*opening, a, b), point


def _openings(
    prefixes: Iterator[_IDs],
    num_paired_values: int,
    pairs: _Pairs,
    values: list[_Value],
    budget: _Budget,
) -> Iterator[_IDs]:
    """Stream the first pair instead of copying its entire index into a product pool."""
    if num_paired_values != 4:
        yield from prefixes
        return
    for prefix in prefixes:
        for a, b in itertools.chain.from_iterable(pairs.values()):
            if prefix and not _follows(prefix, a, values):
                budget.visit()
                continue
            yield (*prefix, a, b)


def _follows(prefix: _IDs, a: int, values: list[_Value]) -> bool:
    """Whether the pair starting at a follows every earlier choice in its own bin."""
    return not any(
        j >= a and values[j].remainder == values[a].remainder and values[j].flips == values[a].flips
        for j in prefix
    )


def _closed_bins(
    keys: list[tuple[int, int]],
    by_key: dict[int, list[int]],
    postings: dict[int, list[int]],
    count: int,
    budget: _Budget,
    prefix: _IDs = (),
    target: int = 0,
    bits: _IDs = (),
) -> Iterator[_IDs]:
    """Choose distinct bins with zero total remainder, once per unordered set."""
    if count == 0:
        yield ()
        return

    # A nonzero target needs a carrier of its lowest bit.  At zero every bin is
    # eligible.  The last bin must match the whole target, including its high bits.
    bit = target & -target
    budget.visit()
    choices: Sequence[int]
    if len(prefix) + 1 == count:
        choices = by_key.get(target, [])
    elif bit:
        choices = postings.get(bit, [])
    else:
        choices = range(len(keys))
    for i in choices:
        budget.visit()
        if i in prefix:
            continue
        # Only earlier eligible siblings are forbidden, not every earlier bin.
        if any(
            i < j and (not mask or keys[i][0] & mask) for j, mask in zip(prefix, bits, strict=True)
        ):
            continue
        if len(prefix) + 1 == count:
            yield (*prefix, i)
        else:
            yield from _closed_bins(
                keys,
                by_key,
                postings,
                count,
                budget,
                (*prefix, i),
                target ^ keys[i][0],
                (*bits, bit),
            )


def _close(
    rows: Collection[int], flags: int, response: Response, mask: int, budget: _Budget
) -> Iterator[tuple[int, int]]:
    """Scan distinct closing keys or visit every supported detector target, whichever is fewer."""
    if 1 << len(response.directions) >= len(rows):
        for key in rows:
            budget.visit()
            point = response.lift(flags ^ key, mask)
            if point is not None:
                yield key, point
        return

    # A Gray code toggles one independent direction per step, starting at the affine offset.
    directions = tuple(response.directions.values())
    target = response.offset & mask
    for step in range(1 << len(directions)):
        budget.visit()
        if step:
            target ^= directions[(step & -step).bit_length() - 1] & mask
        key = flags ^ target
        if key in rows:
            point = response.lift(target, mask)
            if point is None:
                raise RuntimeError("An indexed detector target has no signed lift")
            yield key, point
