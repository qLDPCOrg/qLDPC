# SPDX-License-Identifier: Apache-2.0

"""Search for the lightest violations of bounded fault propagation up to a given fault weight.

The notation is that of ``_fault_analysis`` and ``_fault_enumeration``.  A fault of ``w`` circuit
errors on distinct channels *violates* bounded fault propagation if a ``FaultAnalyzer`` accepts it
with positive probability and some syndrome sector that it reaches has residual weight above ``w``.
For a requested bound ``T``, ``find_violations`` analyzes candidates from ``FaultEnumerator`` in
order of increasing fault weight from 1 to ``T``.  It stops at the first weight with a violation.

As in the enumerator, a fault applies one circuit error on each of its channels and none on the
others.  Its acceptance probability is over the outcomes of measurements with only these errors
applied, not the probability of the fault under the noise model.  A fault counts even if some
channel outside it always applies an error.

Every lightest violation is a candidate (``certification.md#sec-lightest``).  Above weight one
the search uses representatives to exclude candidates already ruled out by lighter weights
(``certification.md#sec-search-rank``).  For each surviving candidate, the search uses the
representative of each class's first member for analysis, but reports a realization on distinct
channels.  See ``certification.md#sec-certificate`` for the guarantees of the search.
"""

from __future__ import annotations

import dataclasses
import operator

from qldpc.circuits._post_selection import is_integer

from ._fault_analysis import (
    FaultAggregate,
    FaultAnalysis,
    FaultAnalyzer,
    SyndromeSector,
    _add_error_bits,
)
from ._fault_enumeration import FaultEnumerator

####################################################################################################
# search for violations


@dataclasses.dataclass(frozen=True)
class Violation:
    """A fault that violates bounded fault propagation.

    Attributes:
        circuit_errors: One circuit error from each class in the fault, on distinct channels.
            ``FaultEnumerator.get_circuit_errors`` returns them in increasing order.
        acceptance_probability: The probability that the analyzer accepts the fault, with only its
            circuit errors applied.
        sectors: The syndrome sectors that the fault reaches, from ``FaultAnalyzer.analyze``.  A
            residual weight of None exceeds the analyzer's ``max_weight``.
    """

    circuit_errors: tuple[int, ...]
    acceptance_probability: float
    sectors: tuple[SyndromeSector, ...]


@dataclasses.dataclass(frozen=True)
class FaultViolations:
    """The lightest violations found and how far the search ran.

    Attributes:
        violations: Violations of fault weight ``checked_weight``, no two with the same classes, in
            the order of ``FaultEnumerator.list_faults``.  Empty if no fault of fault weight at most
            ``max_fault_weight`` violates; heavier faults are not checked.
        checked_weight: The fault weight of the violations, or ``max_fault_weight`` if there are
            none.  No fault of smaller fault weight violates.
        complete: Whether the search exhausted the listing of fault weight ``checked_weight``
            without reaching ``max_count``, so that ``violations`` holds one realization of every
            violating set of classes of that fault weight.  True after a search without
            violations, even if ``max_fault_weight`` exceeds ``FaultEnumerator.max_fault_weight``,
            above which there are no candidates.  False if the search stopped at ``max_count``
            violations, even at the last violation.
    """

    violations: tuple[Violation, ...]
    checked_weight: int
    complete: bool


def find_violations(
    analyzer: FaultAnalyzer, max_fault_weight: int, *, max_count: int | None = 1
) -> FaultViolations:
    """Find the lightest violations of bounded fault propagation up to ``max_fault_weight``.

    The search checks the fault weights 1 to ``max_fault_weight`` in turn, with the post-selected
    detectors, data qubits, and physical or CSS weight of the analyzer.  At the first fault weight
    with a violation, it returns each set of classes that violates once, up to ``max_count`` of
    them.  A limited search returns a prefix of the violations found with ``max_count=None``,
    provided both searches return.  Errors of the analyzer and the enumerator propagate, even after
    smaller fault weights have passed.

    Args:
        analyzer: The analyzer of the circuit, whose ``max_weight`` bounds the residual weights that
            the violations report.
        max_fault_weight: The largest fault weight to check, at most ``analyzer.max_weight``.
        max_count: The largest number of violations to return, or None for no limit.

    Returns:
        The violations and the coverage of the search.

    Raises:
        TypeError: If ``max_fault_weight`` is not an integer, or ``max_count`` is neither an
            integer nor None, or either is a bool.
        ValueError: If ``max_fault_weight`` or an integer ``max_count`` is not positive, or if
            ``max_fault_weight`` exceeds ``analyzer.max_weight``.
        FaultAnalysisError: If ``FaultAnalyzer.analyze`` raises it, for example for an accepted
            fault with too many branches.
        FaultEnumerationLimitError: If ``FaultEnumerator.list_faults`` raises it.
    """
    max_fault_weight = _get_positive_integer(max_fault_weight, "max_fault_weight")
    if max_count is not None:
        max_count = _get_positive_integer(max_count, "max_count")
    if max_fault_weight > analyzer.max_weight:
        raise ValueError(
            f"max_fault_weight = {max_fault_weight} exceeds the analyzer's max_weight"
            f" {analyzer.max_weight}"
        )

    # Use the same representatives to test acceptance and analyze faults.  Choose the errors to
    # report from the original classes so that they come from distinct channels.
    enumerator = FaultEnumerator(analyzer)
    representatives = analyzer._get_representatives(enumerator.first_circuit_errors)
    last_weight = min(max_fault_weight, enumerator.max_fault_weight)
    enumerator._use_representatives(representatives, for_search=last_weight > 1)

    # Bound the aggregate bits by 8 MiB and keep at most 2**16 entries, even for narrow
    # aggregates.  Cached violations share the sector tuples already held by their reports.
    key_bits = (
        analyzer.table.num_t_gates + analyzer._num_measured + 2 * analyzer.code.num_logical_qubits
    )
    max_results = min(analyzer.cache.max_entries, 2**26 // max(1024, key_bits))
    results: dict[FaultAggregate, FaultAnalysis | None] = {}

    # None denotes a pass, valid at all later weights.  A violation can recur only at this
    # weight because the search stops here (certification.md#sec-representatives).
    for fault_weight in range(1, last_weight + 1):
        if fault_weight == 2:
            enumerator._exclude_shortenable_pairs(representatives)
        violations = []
        for chunk in enumerator.list_faults(fault_weight):
            for classes in chunk:
                aggregate = _add_error_bits(representatives, classes)
                if aggregate in results:
                    analysis = results[aggregate]
                else:
                    result = analyzer.analyze(aggregate)
                    violates = any(
                        sector.residual_weight is None or sector.residual_weight > fault_weight
                        for sector in result.sectors
                    )
                    analysis = result if violates else None
                    if max_results:
                        if len(results) == max_results:
                            results.clear()
                        results[aggregate] = analysis
                if analysis is None:
                    continue

                # The aggregate determines the analysis but not the physical realization.
                violations.append(
                    Violation(
                        enumerator.get_circuit_errors(classes),
                        analysis.acceptance_probability,
                        analysis.sectors,
                    )
                )
                if len(violations) == max_count:
                    return FaultViolations(tuple(violations), fault_weight, False)
        if violations:
            return FaultViolations(tuple(violations), fault_weight, True)
    return FaultViolations((), max_fault_weight, True)


def _get_positive_integer(value: int, name: str) -> int:
    """A positive integer argument, as an ``int``."""
    if not is_integer(value):
        raise TypeError(f"{name} must be an integer, not {value!r}")
    value = operator.index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive, not {value}")
    return value
