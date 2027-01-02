# SPDX-License-Identifier: Apache-2.0

"""A sufficient proof of bounded propagation (certification.md#sec-positive-search)."""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Iterator

from qldpc._binary import row_ints

from ._fault_analysis import FaultAnalyzer, _get_data_bits
from ._fault_domain import Shortening, fits_workspace
from ._positive_join import _Budget as _VisitBudget
from ._positive_join import _Exhausted, _Value, supported_words
from ._signed_response import Response, SignedFrame

# Bound the number and width of labels before building representatives.
_SMALL_MAX_ERRORS = 2**16
_SMALL_MAX_WIDTH = 2**12
_MAX_WEIGHT = 256
_SCALAR_WORK = 2**22
_INDEXED_WORK = 2**30
_INDEXED_BYTES = 4 * 2**30
_CORRECTION_SLOTS = 2**14
_Supported = tuple[tuple[_Value, ...], int, Response, int]


def proves_bound(analyzer: FaultAnalyzer, *, work: int | None = None) -> bool:
    """Prove the analyzer's full bound, or return False to request the ordered search.

    ``work`` overrides the visit limit of either search, including index construction or
    scalar shortening and verification of all tail products.  False makes no assertion about a
    violation.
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
    scalar_work = _SCALAR_WORK if work is None else work
    indexed = _needs_index(values, analyzer.max_weight, scalar_work)
    budget = _Budget(_INDEXED_WORK if indexed and work is None else scalar_work)

    # Share the correction cache's space with the single-site labels.  Bound setup by
    # one data column pair per singleton visit of a complete indexed proof.
    sites = len(analyzer.code.data_qubits)
    slots = 3 * sites + 1
    witnesses: set[int] = set()
    if (
        indexed
        and analyzer.max_weight == 5
        and sites <= min(len(values), budget.remaining)
        and slots <= _CORRECTION_SLOTS
    ):
        witnesses = _single_site_labels(analyzer)
    correction = functools.lru_cache(_CORRECTION_SLOTS - len(witnesses))(
        analyzer._corrections.get_correction
    )
    try:
        # Only the scalar route uses pair shortening (certification.md#sec-wide-scalar).
        if indexed:
            words = _indexed_words(analyzer, values, compile_response, budget, capacity)
        else:
            shortening = None
            if large and analyzer.max_weight > 1:
                shortening = Shortening.build(
                    analyzer, representatives, kept, classes, budget.visit
                )
            words = _scalar_words(analyzer, values, compile_response, budget, shortening)

        # Both routes lift the representatives' detector flags and retain one tail per class.
        for word, flips, response, point in words:
            label = frame.restoration(flips, response, point)
            if label is None:
                return False

            # Outside outcomes do not enter the residual weight test.  The branch shifts the
            # source syndrome and the restoring label shifts both logical commutation bits.
            measured = point & ((1 << analyzer._num_measured) - 1)
            shift = ((measured >> analyzer._syndrome_shift) << 2) | label
            if witnesses and _covered(word, shift, witnesses, budget):
                continue
            for tail in _tails(word):
                budget.visit()
                target = tail ^ shift
                result = correction(target >> 2)
                if result is None or result[0] != target & 3 or result[1] > len(word):
                    return False
    except _Exhausted:
        return False
    return True


def _single_site_labels(analyzer: FaultAnalyzer) -> set[int]:
    """Labels of I and every single-site Pauli in the representatives' original basis."""
    checks, logicals = _get_data_bits(analyzer.code)
    # Columns of [X|Z] give commutations with Z then X.  Reserve both low bits even for
    # a stabilizer state, and combine columns only at the same site to obtain Y.
    columns = [
        (syndrome << 2) | logical
        for syndrome, logical in zip(row_ints(checks.T), row_ints(logicals.T), strict=True)
    ]
    n = len(analyzer.code.data_qubits)
    return {0, *columns, *(columns[i] ^ columns[n + i] for i in range(n))}


def _covered(word: tuple[_Value, ...], shift: int, witnesses: set[int], budget: _Budget) -> bool:
    """Prove every unshifted product at once (certification.md#sec-indexed-words)."""
    if shift:
        return False

    # One product visit covers up to five membership checks.  On a miss the exact checks
    # spend those visits instead, so the preliminary test cannot displace a complete proof.
    visits = (sum(len(value.tails) for value in word) + 4) // 5
    if visits > budget.remaining or not all(t in witnesses for value in word for t in value.tails):
        return False
    budget.visit(visits)
    return True


def _needs_index(values: list[_Value], weight: int, work: int) -> bool:
    """Check whether zero-remainder subsets alone exceed the scalar visit limit at four or five."""
    if weight not in (4, 5):
        return False
    count = sum(1 for v in values if not v.remainder and (v.flags or v.flips))
    return math.comb(count, weight) > work


def _indexed_words(
    analyzer: FaultAnalyzer,
    values: list[_Value],
    compile_response: Callable[[int], Response],
    budget: _Budget,
    capacity: int,
) -> Iterator[_Supported]:
    """Resolve indexed choices to their original classes (certification.md#sec-indexed-words)."""
    # Allow for Python integer digits, cache keys and values, and the live compiler rows.
    width = analyzer._num_measured + analyzer.table.num_t_gates + 2
    integer = 32 + 4 * ((width + 29) // 30)
    rank = min(analyzer.table.num_t_gates, analyzer._num_measured)
    responses = (capacity + 1) * (rank + 4) * (256 + 2 * integer)
    corrections = _CORRECTION_SLOTS * (512 + integer)
    qubits = analyzer.code.num_qubits
    scratch = width * (1024 + 8 * integer) + 32 * len(values) + 8 * qubits * (width + qubits)

    # Each entry can own a full detector key.  Reserve space for hash-table growth, list
    # storage, endpoint tuples, and iteration pools even when all the keys are distinct.
    key = 32 + 4 * ((analyzer._detector_mask.bit_length() + 29) // 30)
    entries = (_INDEXED_BYTES - responses - corrections - scratch) // (768 + key)
    if entries < 0:
        raise _Exhausted
    for ids, flips, response, point in supported_words(
        values,
        analyzer.max_weight,
        compile_response,
        analyzer._detector_mask,
        budget,
        max_entries=entries,
    ):
        yield tuple(values[i] for i in ids), flips, response, point


def _scalar_words(
    analyzer: FaultAnalyzer,
    values: list[_Value],
    compile_response: Callable[[int], Response],
    budget: _Budget,
    shortening: Shortening | None,
) -> Iterator[_Supported]:
    """Apply scalar exclusions before compiling the signed response."""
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
        if point is not None:
            yield word, flips, response, point


class _Budget(_VisitBudget):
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
