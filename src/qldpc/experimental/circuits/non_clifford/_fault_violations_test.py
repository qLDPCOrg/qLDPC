# SPDX-License-Identifier: Apache-2.0

"""Tests of ``find_violations`` on small circuits whose violations follow from their faults."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import stim

from qldpc.experimental.circuits.non_clifford import _fault_enumeration as enumeration
from qldpc.experimental.circuits.non_clifford import get_circuit_error_propagation_table
from qldpc.experimental.circuits.non_clifford._fault_analysis import (
    FaultAggregate,
    FaultAnalysis,
    FaultAnalyzer,
    SyndromeSector,
    TooManyBranchesError,
)
from qldpc.experimental.circuits.non_clifford._fault_enumeration import (
    FaultEnumerationLimitError,
    FaultEnumerator,
)
from qldpc.experimental.circuits.non_clifford._fault_violations import (
    FaultViolations,
    Violation,
    find_violations,
)
from qldpc.experimental.circuits.non_clifford.conftest import _STEANE_T_STATE

####################################################################################################
# helpers


def get_analyzer(circuit: str, max_weight: int, **kwargs: Any) -> FaultAnalyzer:
    """The analyzer of a circuit."""
    table = get_circuit_error_propagation_table(stim.Circuit(circuit))
    return FaultAnalyzer(table, max_weight, **kwargs)


def get_sectors(
    analyzer: FaultAnalyzer, *residuals: tuple[str, int | None]
) -> tuple[SyndromeSector, ...]:
    """The sectors of Pauli strings on the data qubits, with residual weights, by syndrome."""
    sectors = [
        SyndromeSector(
            sum(
                1 << index
                for index, stabilizer in enumerate(analyzer.code.stabilizers)
                if not stabilizer.commutes(stim.PauliString(pauli))
            ),
            residual_weight,
        )
        for pauli, residual_weight in residuals
    ]
    return tuple(sorted(sectors, key=lambda sector: sector.syndrome))


####################################################################################################
# tests


def test_order_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A limited search returns a prefix of the listing's violations, and stops analyzing there.

    Each single fault applies ``X0 X1``, up to the stabilizer ``Z2``, so all three violate alike.
    The first and last have equal aggregates, and the second flips both rotations, which still
    cancel.  With at most two faults per chunk, the listing has two chunks.  By default, a search
    takes only the first chunk, and analyzes only its first fault.
    """
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 2)
    analyzer = get_analyzer(
        """
        E(0.1) X0 X1
        E(0.1) X0 X1 Z2
        SPP[T] X2
        SPP_DAG[T] X2
        E(0.1) X0 X1 Z2
        """,
        2,
    )
    enumerator = FaultEnumerator(analyzer)
    sectors = get_sectors(analyzer, ("XX", 2))
    violations = tuple(
        Violation(enumerator.get_circuit_errors(row), 1.0, sectors)
        for chunk in enumerator.list_faults(1)
        for row in chunk
    )
    for max_count in [3, 4]:
        result = find_violations(analyzer, 1, max_count=max_count)
        assert result == FaultViolations(violations, 1, max_count == 4)

    # record the chunks that a search takes and the faults that it analyzes
    list_faults, analyze = FaultEnumerator.list_faults, FaultAnalyzer.analyze
    events: list[str] = []

    def record(event: str, value: Any) -> Any:
        events.append(event)
        return value

    monkeypatch.setattr(
        FaultEnumerator,
        "list_faults",
        lambda enumerator, fault_weight: (
            record("chunk", chunk) for chunk in list_faults(enumerator, fault_weight)
        ),
    )
    monkeypatch.setattr(
        FaultAnalyzer,
        "analyze",
        lambda analyzer, aggregate: record("analysis", analyze(analyzer, aggregate)),
    )
    assert find_violations(analyzer, 1) == FaultViolations(violations[:1], 1, False)
    assert events == ["chunk", "analysis"]


def test_first_violating_fault_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search finds a triple at fault weight 3, and lists no heavier fault.

    ``X0``, ``X1``, and ``X2 X4 X5`` are rejected alone and in pairs, and together apply
    ``X0 X1 X2 X3``.  The first circuit errors of ``X0`` and ``X1`` share a channel, so the triple
    takes the ``X1`` of another channel.  ``X3`` after the gates passes.  ``X6`` is never accepted,
    but raises ``FaultEnumerator.max_fault_weight`` to 4, so that a search up to fault weight 4
    reaches the listing of that weight.  Without ``CX 0 3``, the faults flip the same detectors,
    but the triple applies ``X0 X1 X2`` and passes.  A search up to fault weight 4 then reaches the
    listing of that weight, which exceeds the limit.
    """
    # the half tables take at most 80 bytes through fault weight 3, but 240 at fault weight 4
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 80)
    circuit = """
        PAULI_CHANNEL_2(0.1, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) 0 1
        X_ERROR(0.1) 1
        CX 0 3 0 4 1 5
        E(0.1) X2 X4 X5
        X_ERROR(0.1) 3 6
        M 4 5 6
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """
    analyzer = get_analyzer(circuit.replace("CX 0 3 0 4", "CX 0 4"), 4)
    assert find_violations(analyzer, 3) == FaultViolations((), 3, True)
    with pytest.raises(FaultEnumerationLimitError):
        find_violations(analyzer, 4)

    analyzer = get_analyzer(circuit, 4)
    violation = Violation((1, 2, 3), 1.0, get_sectors(analyzer, ("XXXX", 4)))
    assert find_violations(analyzer, 4, max_count=None) == FaultViolations((violation,), 3, True)


def test_violating_sectors() -> None:
    """A fault violates if any sector that it reaches exceeds its fault weight.

    The rotations of ``X0 X1 X2`` and ``X3`` cancel without noise.  Between them, ``Z0 Z3``
    anticommutes with both axes.  It is accepted half of the time, with the data components
    ``Z0|000>`` and ``Z0 X0 X1 X2|000>`` up to phase, so it reaches the sectors of ``I`` and of
    ``X0 X1 X2``, beyond the analyzer's ``max_weight``.  Likewise ``Y0`` reaches those of ``X0``
    and ``X1 X2``.  Each fault has two branches, so an analyzer with ``max_branches=1`` raises.
    """
    circuit = """
        SPP[T] X0*X1*X2 X3
        E(0.1) Z0 Z3
        E(0.1) Y0
        SPP_DAG[T] X0*X1*X2 X3
        M 3
        DETECTOR rec[-1]
    """
    analyzer = get_analyzer(circuit, 2)
    result = find_violations(analyzer, 2, max_count=None)
    assert result.checked_weight == 1
    assert set(result.violations) == {
        Violation((0,), 0.5, get_sectors(analyzer, ("", 0), ("XXX", None))),
        Violation((1,), 1.0, get_sectors(analyzer, ("X", 1), ("_XX", 2))),
    }
    with pytest.raises(TooManyBranchesError):
        find_violations(get_analyzer(circuit, 2, max_branches=1), 2)


def test_representatives(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search analyzes a fault without flipped T gates, with the measured bits to match.

    ``X0`` stabilizes the ``|+>`` of qubit 0 and flips both T gates on qubit 0, so the error acts
    as ``X1 X2`` on the ``|00>`` of the other qubits.  The search analyzes it without ``X0`` and
    without flipped T gates, and so also without the syndrome bit of ``X0`` for the stabilizer
    ``Y0``.  ``X1 X2`` has residual weight 2, which exceeds its fault weight 1.
    """
    analyzer = get_analyzer("RX 0\nE(0.1) X0 X1 X2\nS[T] 0\nS[T] 0", 2)
    assert analyzer.aggregate([0]).flip_set == 0b11
    analyze, flip_sets = FaultAnalyzer.analyze, []

    def record(analyzer: FaultAnalyzer, aggregate: FaultAggregate) -> FaultAnalysis:
        flip_sets.append(aggregate.flip_set)
        return analyze(analyzer, aggregate)

    monkeypatch.setattr(FaultAnalyzer, "analyze", record)
    violation = Violation((0,), 1.0, get_sectors(analyzer, ("_XX", 2)))
    assert find_violations(analyzer, 1, max_count=None) == FaultViolations((violation,), 1, True)
    assert set(flip_sets) == {0}


def test_signed_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search probes one coset for two violations but reports the original errors.

    Flipping both rotations gives a nonzero offset on detector 0.  The first error needs
    that offset to be accepted, so clearing its flips alone would lose the first violation.
    """
    analyzer = get_analyzer(
        """
        E(0.1) Z0 X1 X2
        H 0
        S[T] 0
        S[T] 0
        S_DAG 0
        H 0
        E(0.1) X1 X2
        M 0
        DETECTOR rec[-1]
        """,
        2,
    )
    original = FaultEnumerator._get_accepted_coset
    masks = []

    def observe(self: FaultEnumerator, flip_set: Any) -> Any:
        masks.append(int(flip_set[0]))
        return original(self, flip_set)

    monkeypatch.setattr(FaultEnumerator, "_get_accepted_coset", observe)
    sectors = get_sectors(analyzer, ("XX", 2))
    violations = tuple(Violation((i,), 1.0, sectors) for i in (0, 1))
    assert find_violations(analyzer, 1, max_count=None) == FaultViolations(violations, 1, True)
    assert set(masks) == {0}
    assert find_violations(analyzer, 1, max_count=1) == FaultViolations(violations[:1], 1, False)


def test_reuse_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse a pass at the same and higher weights, but not after eviction or in another search.

    The extra ``Z2`` flips both rotations but stabilizes the input, so two singles act as ``X0``.
    The three errors that flip the detector pass in pairs as ``X0``, ``X1``, and ``X0 X1``.
    With room for just one pass, at least one of the two single-qubit effects needs reanalysis.
    """
    circuit = """
        X_ERROR(0.1) 0 1
        E(0.1) X0 Z2
        SPP[T] X2
        SPP_DAG[T] X2
        X_ERROR(0.1) 3
        E(0.1) X0 X3
        E(0.1) X1 X3
        M 3
        DETECTOR rec[-1]
    """
    analyze = FaultAnalyzer.analyze
    analyzed: list[FaultAggregate] = []

    def record(analyzer: FaultAnalyzer, aggregate: FaultAggregate) -> FaultAnalysis:
        analyzed.append(aggregate)
        return analyze(analyzer, aggregate)

    monkeypatch.setattr(FaultAnalyzer, "analyze", record)
    analyzer = get_analyzer(circuit, 2)
    for _ in range(2):
        analyzed.clear()
        assert find_violations(analyzer, 2) == FaultViolations((), 2, True)
        assert len(analyzed) == len(set(analyzed)) == 3

    analyzed.clear()
    analyzer = get_analyzer(circuit, 2, max_cache_entries=1)
    assert find_violations(analyzer, 2) == FaultViolations((), 2, True)
    assert len(analyzed) > len(set(analyzed)) == 3


def test_pass_does_not_extend_to_another_logical_class() -> None:
    """Two accepted faults agree in flip set and measured bits, but only one violates.

    Both errors follow all rotations.  The second differs from ``X0`` by a logical Z on all
    seven data qubits.  The only weight-one Pauli with this syndrome is ``X0``, so it corrects
    the first error but leaves a logical Z on the prepared magic state for the second.
    """
    analyzer = get_analyzer(
        _STEANE_T_STATE
        + """
        X_ERROR(0.1) 0
        E(0.1) Y0 Z1 Z2 Z3 Z4 Z5 Z6
        MX 7 8
        M 9 10
        MX 11
        """,
        1,
    )
    violation = Violation((1,), 1.0, get_sectors(analyzer, ("X", None)))
    assert find_violations(analyzer, 1, max_count=None) == FaultViolations((violation,), 1, True)


def test_late_branch_limit() -> None:
    """Only a cap can stop the search before the two branches of ``Y0`` exceed the limit.

    ``X0`` passes and ``X0 X1`` violates.  ``Y0`` has the same measured bits as ``X0`` but
    flips the second rotation, so the earlier pass cannot settle it.
    """
    analyzer = get_analyzer(
        """
        X_ERROR(0.1) 0
        E(0.1) X0 X1
        SPP[T] X0*X1*X2
        Y_ERROR(0.1) 0
        SPP_DAG[T] X0*X1*X2
        """,
        2,
        max_branches=1,
    )
    violation = Violation((1,), 1.0, get_sectors(analyzer, ("XX", 2)))
    assert find_violations(analyzer, 1) == FaultViolations((violation,), 1, False)
    with pytest.raises(TooManyBranchesError):
        find_violations(analyzer, 1, max_count=None)


def test_pass_beyond_last_candidates() -> None:
    """A passing search covers ``max_fault_weight``, though no candidate is heavier than 1."""
    result = find_violations(get_analyzer("X_ERROR(0.1) 0", 2), cast(int, np.int64(2)))
    assert result == FaultViolations((), 2, True)
    assert type(result.checked_weight) is int


def test_invalid_arguments() -> None:
    """Invalid fault weights and limits raise, even for a circuit without faults."""
    analyzer = get_analyzer("H 0", 2)
    with pytest.raises(TypeError):
        find_violations(analyzer, True)
    with pytest.raises(TypeError):
        find_violations(analyzer, 1, max_count=True)
    for max_fault_weight, max_count in [(0, 1), (1, 0), (3, 1)]:
        with pytest.raises(ValueError):
            find_violations(analyzer, max_fault_weight, max_count=max_count)
