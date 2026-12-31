# SPDX-License-Identifier: Apache-2.0

"""Tests of ``find_violations`` on small circuits whose violations follow from their faults."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc.experimental.circuits.non_clifford import _fault_enumeration as enumeration
from qldpc.experimental.circuits.non_clifford import get_circuit_error_propagation_table
from qldpc.experimental.circuits.non_clifford._fault_analysis import (
    FaultAggregate,
    FaultAnalysis,
    FaultAnalysisError,
    FaultAnalyzer,
    SyndromeSector,
    TooManyBranchesError,
    _add_error_bits,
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

# Reduction rules out the pair (0, 1) but keeps the triple (2, 3, 4).
_PAIR_AND_TRIPLE = """
    E(0.1) Z0 X1
    E(0.1) Z0 X2
    SPP[T] X0
    SPP_DAG[T] X0
    SPP[T] X3 X4
    E(0.1) Z3 X5
    E(0.1) Z4 X6
    E(0.1) X5 X6
    SPP_DAG[T] X3 X4
    M 5 6
    DETECTOR rec[-2]
    DETECTOR rec[-1]
"""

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


def observe_analyses(monkeypatch: pytest.MonkeyPatch) -> list[FaultAggregate]:
    """Record the aggregates reaching the analyzer in search order."""
    analyze = FaultAnalyzer.analyze
    analyzed: list[FaultAggregate] = []

    def record(analyzer: FaultAnalyzer, aggregate: FaultAggregate) -> FaultAnalysis:
        analyzed.append(aggregate)
        return analyze(analyzer, aggregate)

    monkeypatch.setattr(FaultAnalyzer, "analyze", record)
    return analyzed


def observe_probes(monkeypatch: pytest.MonkeyPatch, weight: int) -> list[list[int]]:
    """Record the bin sequences reaching acceptance probes at the given weight."""
    probe = FaultEnumerator._get_probe_data
    probed: list[list[int]] = []

    def observe(self: FaultEnumerator, tuples: npt.NDArray[np.int64], *args: Any) -> Any:
        if tuples.shape[1] == weight:
            probed.extend(tuples.tolist())
        return probe(self, tuples, *args)

    monkeypatch.setattr(FaultEnumerator, "_get_probe_data", observe)
    return probed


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


@pytest.mark.parametrize("css_weight", [False, True])
def test_search_rank_needs_all_detector_bits(css_weight: bool) -> None:
    """Only detector 64 fires on each single.  The pair is accepted but violates the bound.

    The pair flips all three data bits.  Without rotations the detector shifts span a space
    of dimension zero, so projecting onto its pivot coordinates would lose detector 64.
    """
    analyzer = get_analyzer(
        "M 4\n"
        + "DETECTOR rec[-1]\n" * 64
        + """
        X_ERROR(0.1) 3
        E(0.1) X0 X1 X2 X3
        M 3
        DETECTOR rec[-1]
        """,
        2,
        data_qubits=range(3),
        css_weight=css_weight,
    )
    violation = Violation((0, 1), 1.0, get_sectors(analyzer, ("XXX", None)))
    assert find_violations(analyzer, 2) == FaultViolations((violation,), 2, False)
    assert find_violations(analyzer, 2, max_count=None) == FaultViolations((violation,), 2, True)


@pytest.mark.parametrize("css_weight", [False, True])
@pytest.mark.parametrize("wide", [False, True])
def test_pair_exclusions_before_probing(
    monkeypatch: pytest.MonkeyPatch, css_weight: bool, wide: bool
) -> None:
    """Only the first repeated bin always shortens, to the single X0 outside both bins.

    In the second bin the same replacement works for the first two classes, but pairing either
    with the third violates.  Observe the sequences reaching the probe, not just the analyses.
    """
    analyzer = get_analyzer(
        """
        X_ERROR(0.1) 0 4
        E(0.1) X0 X4
        X_ERROR(0.1) 5
        E(0.1) X0 X5
        E(0.1) X1 X2 X3 X5
        M 4 5
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        """,
        2,
        css_weight=css_weight,
    )
    if wide:
        monkeypatch.setattr(enumeration, "_MAX_PAIR_WORDS", 0)
    probed = observe_probes(monkeypatch, 2)
    with monkeypatch.context() as patch:
        patch.setattr(enumeration, "_MAX_PAIR_LOOKUPS", 0)
        baseline = find_violations(analyzer, 2, max_count=None)
    assert probed == [[0, 0], [1, 1]]
    assert [v.circuit_errors for v in baseline.violations] == [(3, 5), (4, 5)]
    probed.clear()
    assert find_violations(analyzer, 2, max_count=None) == baseline
    assert probed == [[1, 1]]
    for cap in (1, 2, 3):
        expected = FaultViolations(baseline.violations[:cap], 2, cap > 2)
        assert find_violations(analyzer, 2, max_count=cap) == expected


@pytest.mark.parametrize("wide", [False, True])
def test_nonadjacent_pair_before_probing(monkeypatch: pytest.MonkeyPatch, wide: bool) -> None:
    """Only nonadjacent pairs in the weight-four candidate shorten, to a rejected single.

    The five detector masks are 1, 2, 4, 7, and 5.  The first four sum to zero without a
    proper zero subset.  Both 1 and 4 together and 2 and 7 together give 5.
    """
    analyzer = get_analyzer(
        """
        X_ERROR(0.1) 1 2 3
        E(0.1) X1 X2 X3
        E(0.1) X1 X3
        M 1 2 3
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        """,
        4,
    )
    if wide:
        monkeypatch.setattr(enumeration, "_MAX_PAIR_WORDS", 0)
    probed = observe_probes(monkeypatch, 4)
    with monkeypatch.context() as patch:
        patch.setattr(enumeration, "_MAX_PAIR_LOOKUPS", 0)
        baseline = find_violations(analyzer, 4, max_count=None)
    assert baseline == FaultViolations((), 4, True)
    assert [0, 1, 2, 3] in probed
    probed.clear()
    assert find_violations(analyzer, 4, max_count=None) == baseline
    assert [0, 1, 2, 3] not in probed
    chunks = FaultEnumerator(analyzer).list_faults(4)
    assert [row.tolist() for chunk in chunks for row in chunk] == [[0, 1, 2, 3]]


def test_pair_exclusion_before_late_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shortened pair precedes a violation and then a two-branch fault at the same weight."""
    analyzer = get_analyzer(
        """
        X_ERROR(0.1) 0 3
        E(0.1) X0 X3
        X_ERROR(0.1) 4
        E(0.1) X0 X1 X2 X4
        X_ERROR(0.1) 5
        SPP[T] X0*X1*X2
        E(0.1) Y0 X5
        SPP_DAG[T] X0*X1*X2
        M 3 4 5
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        """,
        2,
        max_branches=1,
    )
    violation = Violation((3, 4), 1.0, get_sectors(analyzer, ("XXX", None)))
    for limit in ("_MAX_PAIR_LOOKUPS", "_MAX_PAIR_WORDS", None):
        with monkeypatch.context() as patch:
            if limit:
                patch.setattr(enumeration, limit, 0)
            assert find_violations(analyzer, 2) == FaultViolations((violation,), 2, False)
            with pytest.raises(TooManyBranchesError):
                find_violations(analyzer, 2, max_count=None)


def test_order_after_reducing_flags() -> None:
    """After skipping the pair (0, 1), the search reports (2, 4) before (2, 3).

    Errors 2, 3, and 4 flip the detector.  Only error 3 flips the rotations, so errors 2 and 4
    share the earlier bin even though all three columns reduce to the same detector bit.
    Pairing error 2 with error 3 or 4 cancels the detector bit but flips three data bits.
    Errors 3 and 4 together flip just two.
    """
    analyzer = get_analyzer(
        """
        E(0.1) Z0 X1
        E(0.1) Z0 X2
        X_ERROR(0.1) 7
        E(0.1) Z0 X4 X5 X6 X7
        E(0.1) X3 X4 X5 X7
        SPP[T] X0
        SPP_DAG[T] X0
        M 7
        DETECTOR rec[-1]
        """,
        2,
    )
    violations = (
        Violation((2, 4), 1.0, get_sectors(analyzer, ("___XXX", None))),
        Violation((2, 3), 1.0, get_sectors(analyzer, ("____XXX", None))),
    )
    for cap in (1, 2, None):
        assert find_violations(analyzer, 2, max_count=cap) == FaultViolations(
            violations[:cap], 2, cap is None
        )


@pytest.mark.parametrize("css_weight", [False, True])
def test_branch_limit_after_reducing_flags(
    monkeypatch: pytest.MonkeyPatch, css_weight: bool
) -> None:
    """The search skips a realizable pair at weight two but analyzes the triple at weight three.

    Each proper nonempty subset of the last three errors flips a detector.  Together the errors
    pass both detectors and split qubits 3 and 4 independently, giving four branches.
    """
    # Other values can repeat at weight two but have only one class each.  Watch for the
    # repeated value that can actually supply the pair of classes 0 and 1.
    expand = enumeration._expand_hits
    saw_pair = False

    def observe(
        hits: npt.NDArray[np.int64],
        class_starts: npt.NDArray[np.int64],
        classes: npt.NDArray[np.int64],
        *args: Any,
    ) -> int:
        nonlocal saw_pair
        if hits.shape[1] == 2:
            for left, right in hits:
                if left == right:
                    start, end = class_starts[left : left + 2]
                    if classes[start:end].tolist() == [0, 1]:
                        saw_pair = True
        return expand(hits, class_starts, classes, *args)

    # Check the observer against the exact listing before watching the searches.
    monkeypatch.setattr(enumeration, "_expand_hits", observe)
    analyzer = get_analyzer(_PAIR_AND_TRIPLE, 3, css_weight=css_weight, max_branches=4)
    pairs = FaultEnumerator(analyzer).list_faults(2)
    assert [row.tolist() for chunk in pairs for row in chunk] == [[0, 1]]
    assert saw_pair

    # The triple is accepted and each of its four branches satisfies the bound.
    triple = analyzer.analyze(analyzer.aggregate((2, 3, 4)))
    assert triple.acceptance_probability == 1
    assert triple.sectors == get_sectors(analyzer, ("", 0), ("___X", 1), ("____X", 1), ("___XX", 2))

    # Both searches skip the pair.  Only the smaller limit rules out analyzing the triple.
    saw_pair = False
    assert find_violations(analyzer, 3) == FaultViolations((), 3, True)
    limited = get_analyzer(_PAIR_AND_TRIPLE, 3, css_weight=css_weight, max_branches=1)
    with pytest.raises(TooManyBranchesError):
        find_violations(limited, 3)
    assert not saw_pair


def test_probability_limit_after_reducing_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip (0, 1) but raise if the acceptance probability of (2, 3, 4) rounds to zero."""
    analyzer = get_analyzer(_PAIR_AND_TRIPLE, 3)
    representatives = analyzer._get_representatives((2, 3, 4))
    triple = _add_error_bits(representatives, (0, 1, 2))
    assert triple.flip_set != 0
    assert analyzer.get_acceptance_probability(triple) == 1

    analyzed = observe_analyses(monkeypatch)

    # Set the cached probability as for 1074 or 1075 random detectors without building them.
    entries = analyzer.cache._flip_sets
    entry = entries[triple.flip_set]
    entries[triple.flip_set] = dataclasses.replace(entry, acceptance_probability=2.0**-1074)
    assert find_violations(analyzer, 3) == FaultViolations((), 3, True)
    assert triple in analyzed
    analyzed.clear()
    entries[triple.flip_set] = dataclasses.replace(entry, acceptance_probability=2.0**-1075)
    with pytest.raises(FaultAnalysisError, match="rounds to zero"):
        find_violations(analyzer, 3)
    assert analyzed[-1] == triple


def test_enumeration_limit_after_reducing_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even at reduced rank zero, the search must admit the original four bins at weight four.

    Each error flips a different pair of cancelling rotations but acts as just X4 on the input.
    The original columns are independent, so the search reaches weight four on four channels.
    """
    analyzer = get_analyzer(
        """
        E(0.1) Z0 X4
        E(0.1) Z1 X4
        E(0.1) Z2 X4
        E(0.1) Z3 X4
        SPP[T] X0 X1 X2 X3
        SPP_DAG[T] X0 X1 X2 X3
        """,
        4,
    )
    errors = FaultEnumerator(analyzer).first_circuit_errors
    assert len(errors) == 4
    assert all(flips == 0 for flips, _, _ in analyzer._get_representatives(errors))
    assert find_violations(analyzer, 4) == FaultViolations((), 4, True)

    # With one padded word per remainder the half table needs 64 bytes through weight three
    # and 240 at weight four.  The alternative four-bin join also needs more than 80 bytes.
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 80)
    assert find_violations(analyzer, 3) == FaultViolations((), 3, True)
    with pytest.raises(FaultEnumerationLimitError):
        find_violations(analyzer, 4)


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
    """The search probes two cosets and analyzes two aggregates but reports three errors.

    Flipping both rotations gives a nonzero offset on detector 0.  The first error needs
    that offset to be accepted.  Its Z0 stabilizes the input, so like the last error it
    leaves the record zero.  For the middle error, T X T equals X up to phase, leaving
    |+> before S_DAG.  The final H then gives either record with probability one half.
    The middle error also flips one more data qubit, changing both the syndrome and the
    residual weight.
    """
    analyzer = get_analyzer(
        """
        E(0.1) Z0 X1 X2
        H 0
        S[T] 0
        E(0.1) X0 X1 X2 X3
        S[T] 0
        S_DAG 0
        H 0
        E(0.1) X1 X2
        M 0
        DETECTOR rec[-1]
        """,
        2,
    )
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 1)
    original = FaultEnumerator._get_accepted_coset
    masks = []

    def observe(self: FaultEnumerator, flip_set: Any) -> Any:
        masks.append(int(flip_set[0]))
        return original(self, flip_set)

    monkeypatch.setattr(FaultEnumerator, "_get_accepted_coset", observe)
    analyzed = observe_analyses(monkeypatch)
    outer = get_sectors(analyzer, ("XX_", 2))
    middle = get_sectors(analyzer, ("XXX", None))
    assert outer[0].syndrome != middle[0].syndrome
    violations = (
        Violation((0,), 1.0, outer),
        Violation((1,), 0.5, middle),
        Violation((2,), 1.0, outer),
    )
    for cap in (None, 3, 2):
        analyzed.clear()
        masks.clear()
        result = find_violations(analyzer, 1, max_count=cap)
        assert result == FaultViolations(violations[:cap], 1, cap is None)
        assert len(analyzed) == len(set(analyzed)) == 2
        assert sorted(mask.bit_count() for mask in masks) == [0, 1]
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
    analyzed = observe_analyses(monkeypatch)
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
