# SPDX-License-Identifier: Apache-2.0

"""A sufficient proof of bounded propagation (certification.md#sec-positive-search)."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Iterator

from ._fault_analysis import FaultAnalyzer
from ._fault_domain import Shortening, fits_workspace
from ._signed_response import SignedFrame

# Bound the number and width of labels before building representatives.  The search streams
# products, retaining at most one path, 128 signed responses, and 2**14 correction results.
_SMALL_MAX_ERRORS = 2**16
_SMALL_MAX_WIDTH = 2**12
_MAX_WEIGHT = 256


def proves_bound(analyzer: FaultAnalyzer, *, work: int = 2**22) -> bool:
    """Prove the analyzer's full bound, or return False to request the ordered search.

    ``work`` limits visits to prefixes, completions, tail products, and the extra class and
    channel checks for large inputs.  False makes no assertion about a violation.
    """
    table = analyzer.table
    if analyzer.max_weight > _MAX_WEIGHT:
        return False
    width = table.num_t_gates + analyzer._num_measured
    large = table.num_circuit_errors > _SMALL_MAX_ERRORS or width > _SMALL_MAX_WIDTH
    if large and not fits_workspace(
        table.num_circuit_errors,
        table.num_columns,
        table.num_t_gates,
        analyzer._num_measured,
        analyzer.code.num_qubits,
        2**31,
    ):
        return False
    frame = SignedFrame.build(analyzer)
    if frame is None:
        return False

    # Retain one tail per class, including multiplicities within each extended flag.
    first, classes = table.get_merged_circuit_errors()
    kept = table._nonzero_outputs(first)
    representatives = analyzer._get_representatives(first[kept])
    groups: dict[tuple[int, int], list[int]] = {}
    for flips, measured, logical in representatives:
        key = flips, measured & analyzer._detector_mask
        groups.setdefault(key, []).append(((measured >> analyzer._syndrome_shift) << 2) | logical)
    values = [
        _Value(frame.remainder(flags), flips, flags, tuple(tails))
        for (flips, flags), tails in groups.items()
    ]

    # Scale down the number of live responses for wider rows.  Use the original basis and metric.
    capacity = 128 * _SMALL_MAX_WIDTH // max(width, _SMALL_MAX_WIDTH)
    compile_response = functools.lru_cache(capacity)(frame.compile)
    correction = functools.lru_cache(2**14)(analyzer._corrections.get_correction)
    budget = _Budget(work)
    try:
        # Only the large route spends visits on shortening (certification.md#sec-wide-scalar).
        shortening = None
        if large and analyzer.max_weight > 1:
            shortening = Shortening.build(analyzer, representatives, kept, classes, budget.visit)
        for word in _words(values, analyzer.max_weight, budget):
            if shortening is not None and any(
                shortening.excludes((a.flips, a.flags), (b.flips, b.flags), budget.visit)
                for a, b in itertools.combinations(word, 2)
            ):
                continue
            flips = flags = 0
            for value in word:
                flips ^= value.flips
                flags ^= value.flags
            response = compile_response(flips)
            point = response.lift(flags, analyzer._detector_mask)
            if point is None:
                continue
            label = frame.restoration(flips, response, point)
            if label is None:
                return False

            # Outside outcomes do not enter the residual weight test.  The branch shifts the
            # source syndrome and the restoring label shifts both logical commutation bits.
            measured = point & ((1 << analyzer._num_measured) - 1)
            shift = ((measured >> analyzer._syndrome_shift) << 2) | label
            for tail in _tails(word):
                budget.visit()
                target = tail ^ shift
                result = correction(target >> 2)
                if result is None or result[0] != target & 3 or result[1] > len(word):
                    return False
    except _Exhausted:
        return False
    return True


@dataclasses.dataclass(frozen=True)
class _Value:
    """One extended flag, its detector remainder, and its classes' syndrome and logical bits."""

    remainder: int
    flips: int
    flags: int
    tails: tuple[int, ...]


class _Exhausted(Exception):
    """The positive proof reached its own work limit."""


@dataclasses.dataclass
class _Budget:
    remaining: int

    def visit(self, count: int = 1) -> None:
        if self.remaining < count:
            raise _Exhausted
        self.remaining -= count

    def visit_empty(self, count: int, earlier: int) -> None:
        """Charge each prefix, then charge all its earlier matches together."""
        cost = count * (1 + earlier)
        if self.remaining < cost:
            # After the last affordable group, spend one more prefix visit if possible.
            self.remaining = max(0, self.remaining % (1 + earlier) - 1)
            raise _Exhausted
        self.remaining -= cost


def _words(values: list[_Value], weight: int, budget: _Budget) -> Iterator[tuple[_Value, ...]]:
    """Cover zero-remainder words in increasing weight, up to proper zero subsets."""
    # Singletons include the zero extended flag.  After singles pass, no larger minimal
    # violation contains it.  A repeated nonzero value can occur only as the whole pair.
    for value in values:
        budget.visit()
        if not value.remainder:
            yield (value,)
    if weight == 1:
        return
    ordered = sorted(
        (value for value in values if value.flips or value.flags),
        key=lambda value: value.remainder,
        reverse=True,
    )
    # Equal remainders occupy one contiguous range in the sorted list.
    closing: dict[int, tuple[int, int]] = {}
    first = 0
    for stop, value in enumerate(ordered, 1):
        if stop == len(ordered) or ordered[stop].remainder != value.remainder:
            closing[value.remainder] = first, stop
            first = stop
        if len(value.tails) > 1:
            budget.visit()
            yield value, value

    # Strip leading singleton pivots.  Even when such a value had two classes at weight
    # two, no set of distinct values can cancel its highest bit.
    start = 0
    while start < len(ordered) and ordered[start].remainder:
        width = ordered[start].remainder.bit_length()
        if start + 1 < len(ordered) and ordered[start + 1].remainder.bit_length() == width:
            break
        start += 1

    # The next value must be able to reach the highest outstanding bit.  Once its remainder
    # is too narrow, every later one is too.  Look up the exact final remainder directly.
    def extend(
        prefix: tuple[_Value, ...], start: int, missing: int, left: int
    ) -> Iterator[tuple[_Value, ...]]:
        index = start
        limit = len(ordered) - left + 1
        while index < limit:
            budget.visit()
            item = ordered[index]
            index += 1
            if item.remainder.bit_length() < missing.bit_length():
                break
            needed = missing ^ item.remainder
            if left > 2:
                yield from extend((*prefix, item), index, needed, left - 1)
                continue

            # Only indices from index onward can close the word.  If none can, the same
            # holds for every remaining penultimate choice with this remainder.
            first, stop = closing.get(needed, (0, 0))
            if stop <= index:
                if stop:
                    budget.visit(stop - first)
                if index < limit and ordered[index].remainder == item.remainder:
                    past = min(limit, closing[item.remainder][1])
                    budget.visit_empty(past - index, stop - first)
                    index = past
                continue

            # Charge earlier matches together, but let the caller spend visits between yields.
            if first < index:
                budget.visit(index - first)
            for end in range(max(first, index), stop):
                budget.visit()
                yield (*prefix, item, ordered[end])

    for size in range(2, min(weight, len(ordered) - start) + 1):
        yield from extend((), start, 0, size)


def _tails(word: tuple[_Value, ...]) -> Iterator[int]:
    """All distinct-class choices, without imposing channel constraints on a positive proof."""
    if len(word) == 2 and word[0] is word[1]:
        for first, second in itertools.combinations(word[0].tails, 2):
            yield first ^ second
        return
    for product in itertools.product(*(value.tails for value in word)):
        tail = 0
        for part in product:
            tail ^= part
        yield tail
