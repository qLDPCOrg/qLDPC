# SPDX-License-Identifier: Apache-2.0

"""Search up to a fault weight for the lightest faults that violate bounded fault propagation.

The notation is that of ``_fault_analysis`` and ``_fault_enumeration``.  A fault of ``w`` circuit
errors on distinct channels *violates* bounded fault propagation if a ``FaultAnalyzer`` accepts it
with positive probability and some syndrome sector that it reaches has residual weight above ``w``.
For a requested bound ``T``, ``find_violations`` analyzes the candidates of ``FaultEnumerator`` of
the fault weights 1 to ``T`` in turn, and stops at the first fault weight with a violation.  It
checks no fault heavier than ``T``.

As in the enumerator, a fault applies one circuit error on each of its channels and none on the
others.  Its acceptance probability is over the outcomes of measurements with only these errors
applied, not the probability of the fault under the noise model.  A fault counts even if some
channel outside it always applies an error.

**Bound.**  Let ``|ψ>`` be the noiseless state of the data qubits, and ``V_j`` the span of ``E|ψ>``
for Pauli strings ``E`` of weight at most ``j``.  Each ``E|ψ>`` has a definite syndrome, so
projections onto syndromes preserve ``V_j``.  So a fault of fault weight ``j`` violates nothing
exactly if its accepted data states, on all branches, lie in ``V_j``.

**Exactness.**  Suppose that some fault of fault weight at most ``T`` violates, and let ``F`` be one
of least fault weight ``w``.  Its classes form a candidate of ``FaultEnumerator``, since ``F`` is
accepted, its errors are on distinct channels, and:

1. Removing a circuit error with output signature 0, or two errors of one merged class, leaves the
   state of ``F`` up to phase, since output signatures add.  The rest would be a lighter violation,
   or a noiseless fault, which violates nothing.  So the classes of ``F`` are retained and distinct.
2. Suppose that a nonempty proper subset ``G`` of these classes, of fault weight ``g``, has extended
   flags that sum to 0, and let ``H`` be the rest, of fault weight ``h = w - g``.  Then ``G`` flips
   no axis and no post-selected detector, so it acts as a Pauli string ``P_G`` after the noiseless
   rotations, and it is accepted.  Let ``A`` be the part of ``P_G`` on the data qubits; the rest
   permutes the outcomes of the qubits outside them, up to phase.  ``H`` has the flip set of
   ``F``, and ``P_G`` preserves the parities of the post-selected detectors, so ``H`` is accepted,
   and ``A`` takes the span of the accepted data states of ``H`` onto that of ``F``.  As ``G`` and
   ``H`` are lighter, ``A|ψ>`` lies in ``V_g``, and the accepted data states of ``H`` in ``V_h``.
   For each Pauli string ``E`` of weight at most ``h``, ``A E|ψ> = ±E A|ψ>`` then lies in
   ``V_(g+h)``, since weights are subadditive.  So ``A`` maps ``V_h`` into ``V_(g+h)``, and ``F``
   violates nothing, a contradiction.

Every choice of members of the classes of a candidate has the same aggregate (see the module
docstring of ``_fault_enumeration``), so analyzing its first members decides whether its classes
violate.  As ``w <= T``, which is at most the analyzer's ``max_weight``, the residual weights that
the analyzer reports decide each verdict.  So if the search returns, it finds ``w`` if some fault
of fault weight at most ``T`` violates.  Exhausting the listing at weight ``w`` therefore finds
every violating set of classes at that weight.

**Representatives.**  The search analyzes the sum of the representatives of the first members from
``FaultAnalyzer._get_representatives``, not their aggregate.  This sum describes the same state, so
it has the same analysis and errors.  For a skeleton stabilizer ``S``, let ``A(S)`` be the set of
T gates whose end-frame axes anticommute with ``S``.  Faults whose flip sets differ by a sum of
sets ``A(S)`` get the same flip set, so they can reuse the keys of the analyzer's cache.  An entry
can still have been evicted before such a fault reuses it.
"""

from __future__ import annotations

import dataclasses
import operator

from qldpc.circuits._post_selection import is_integer

from ._fault_analysis import FaultAnalyzer, SyndromeSector, _add_error_bits
from ._fault_enumeration import FaultEnumerator

####################################################################################################
# search for violations


@dataclasses.dataclass(frozen=True)
class Violation:
    """A fault that violates bounded fault propagation.

    Attributes:
        circuit_errors: One circuit error of each class of ``FaultEnumerator`` of the fault, on
            distinct channels, in increasing order, from ``FaultEnumerator.get_circuit_errors``.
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
    """The violations of the least fault weight up to a bound, and the coverage of the search.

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
    """Find the violations of bounded fault propagation of the least fault weight up to a bound.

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

    # analyze representatives of the first circuit errors of the classes (see the module docstring)
    enumerator = FaultEnumerator(analyzer)
    representatives = analyzer._get_representatives(enumerator.first_circuit_errors)
    for fault_weight in range(1, min(max_fault_weight, enumerator.max_fault_weight) + 1):
        violations = []
        for chunk in enumerator.list_faults(fault_weight):
            for classes in chunk:
                analysis = analyzer.analyze(_add_error_bits(representatives, classes))
                if any(
                    sector.residual_weight is None or sector.residual_weight > fault_weight
                    for sector in analysis.sectors
                ):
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
