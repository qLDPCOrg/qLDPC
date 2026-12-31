# SPDX-License-Identifier: Apache-2.0

"""Independent class products and circuit controls for the positive proof."""

from __future__ import annotations

import itertools
import operator
from collections.abc import Callable
from functools import lru_cache, reduce

import pytest
import stim

from qldpc.circuits import get_encoding_circuit
from qldpc.codes import SteaneCode
from qldpc.experimental.circuits.non_clifford import _positive_search as search
from qldpc.experimental.circuits.non_clifford import (
    certify_bounded_fault_propagation,
    fault_propagation,
    get_circuit_error_propagation_table,
)
from qldpc.experimental.circuits.non_clifford._fault_analysis import FaultAnalyzer
from qldpc.experimental.circuits.non_clifford._fault_violations import (
    FaultViolations,
    find_violations,
)
from qldpc.experimental.circuits.non_clifford._positive_search import (
    _Budget,
    _check_tails,
    _Exhausted,
    _tails,
    _Value,
    _words,
    proves_bound,
)
from qldpc.experimental.circuits.non_clifford._signed_response import SignedFrame


def test_literal_products() -> None:
    """Compare with all class subsets, including repeated remainders and zero total flags."""
    classes = [
        (0, 0, 0),
        (0, 0, 0),
        (0, 1, 0),
        (1, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (2, 0, 2),
        (3, 0, 3),
        (4, 1, 4),
        (8, 0, 8),
        (12, 0, 12),
        (16, 0, 16),
    ]
    values = [
        _Value(*key, tuple(1 << j for j, other in enumerate(classes) if key == other))
        for key in dict.fromkeys(classes)
    ]
    budget = _Budget(10000)
    actual = [
        (len(word), tail) for word in _words(values, 5, budget) for tail in _tails(word, budget)
    ]
    expected = []
    for size in range(1, 6):
        for subset in itertools.combinations(range(len(classes)), size):
            flags = [classes[j][1:] for j in subset]
            if size > 1 and (0, 0) in flags or size > 2 and len(set(flags)) < size:
                continue
            if not reduce(operator.xor, (classes[j][0] for j in subset)):
                expected.append((size, sum(1 << j for j in subset)))
    assert sorted(actual) == sorted(expected)
    assert [size for size, _ in actual] == sorted(size for size, _ in expected)


def test_tail_blocks() -> None:
    """Compare every budget cut with first occurrences in the literal product prefix."""
    domains = ((0, 16, 0, 32), (0, 8), (0, 4, 0, 1, 2))
    word = tuple(_Value(i, 0, i, tails) for i, tails in zip((3, 2, 1), domains, strict=True))
    products = list(itertools.product(*domains))
    for work in range(len(products) + 1):
        budget = _Budget(work)
        tails = _tails(word, budget)
        for choice in dict.fromkeys(products[:work]):
            assert next(tails) == reduce(operator.xor, choice)
        if work < len(products):
            with pytest.raises(_Exhausted):
                next(tails)
        else:
            assert not list(tails)
        # Even when the cut falls inside a skipped block, no unit visit remains.
        with pytest.raises(_Exhausted):
            budget.visit()

    # Repeating a value means choosing two different classes, even for equal tails.
    value = word[0]
    pairs = [a ^ b for a, b in itertools.combinations(value.tails, 2)]
    assert list(_tails((value, value), _Budget(len(pairs)))) == pairs


@pytest.mark.parametrize("logical", [1, 2])
def test_logical_mismatch_budget(logical: int) -> None:
    """A new logical label must fail on its own visit, even at a cached syndrome."""
    table = get_circuit_error_propagation_table(stim.Circuit("X_ERROR(0.1) 0 1"))
    analyzer = FaultAnalyzer(table, 2)
    correction = lru_cache()(analyzer._corrections.get_correction)
    # All four syndromes of |00> have corrections of weight at most two and label zero.
    # Put the mismatch after a duplicate block, then before one that must not be prepaid.
    for choices, visit in [((0, 8, 0, logical), 7), ((0, logical, 8, 0), 3)]:
        word = (_Value(1, 0, 1, choices), _Value(1, 1, 1, (0, 4)))
        with pytest.raises(_Exhausted):
            _check_tails(word, 0, correction, _Budget(visit - 1))
        assert not _check_tails(word, 0, correction, _Budget(visit))


@pytest.mark.parametrize("css", [False, True])
def test_encoded_metric(css: bool) -> None:
    """X0 Z1 has CSS weight one but physical weight two."""
    circuit = stim.Circuit("H 0\nS[T] 0") + get_encoding_circuit(SteaneCode())
    circuit += stim.Circuit("E(0.01) X0 Z1")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 1, css_weight=css)
    assert proves_bound(analyzer) == css
    assert not analyzer.cache.num_flip_sets
    assert not analyzer.cache.num_syndromes
    assert not analyzer.cache.num_verdicts
    assert bool(find_violations(analyzer, 1).violations) != css


def test_same_syndrome_different_logical_class() -> None:
    """The light correction X0 leaves a logical Z for the second error only."""
    circuit = stim.Circuit("H 0\nS[T] 0") + get_encoding_circuit(SteaneCode())
    circuit += stim.Circuit("X_ERROR(0.1) 0")
    assert proves_bound(FaultAnalyzer(get_circuit_error_propagation_table(circuit), 1))
    circuit += stim.Circuit("E(0.1) Y0 Z1 Z2 Z3 Z4 Z5 Z6")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 1)
    assert not proves_bound(analyzer)
    (violation,) = find_violations(analyzer, 1, max_count=None).violations
    assert violation.circuit_errors == (1,)


def test_closing_budget() -> None:
    """Earlier indices cost visits, but only later indices yield a pair."""
    group = [_Value(1, i, 1, (0,)) for i in range(4)]
    values = [_Value(2, 0, 2, (0,)), *group]
    pairs = list(itertools.combinations(group, 2))
    # The unique high bit puts the group at index one.  After five singleton checks,
    # each first index costs one prefix visit and four closing visits.  The caller
    # spends one more visit per pair on its single tail.
    for work in range(27):
        budget = _Budget(work)
        words = _words(values, 2, budget)
        for pair, visit in zip(pairs, (8, 10, 12, 17, 19, 25), strict=True):
            if work < visit:
                with pytest.raises(_Exhausted):
                    next(words)
                break
            assert next(words) == pair
            if work == visit:
                with pytest.raises(_Exhausted):
                    budget.visit()
                break
            budget.visit()
        else:
            assert not list(words)


def test_earlier_closing_range() -> None:
    """A closing range entirely before the suffix still costs its own length."""
    a, b, c, d, e = values = [_Value(r, 0, r, (0,)) for r in (7, 6, 5, 4, 1)]
    expected = [(a, b, e), (c, d, e), (a, b, c, d)]
    # After five singleton checks, the prefix and closing visits total 4+4 for pairs,
    # 9+2 for triples, and 9+4 for quadruples.  The final prefix (6, 5, 4) needs 7,
    # which lies before the remaining suffix (1,).
    assert list(_words(values, 4, _Budget(37))) == expected
    short = _words(values, 4, _Budget(36))
    assert list(itertools.islice(short, len(expected))) == expected
    with pytest.raises(_Exhausted):
        next(short)


def test_exact_budget() -> None:
    """One singleton and one tail must both fit, with no reuse after a decline."""
    table = get_circuit_error_propagation_table(stim.Circuit("X_ERROR(0.01) 0"))
    analyzer = FaultAnalyzer(table, 1)
    assert not proves_bound(analyzer, work=1)
    assert proves_bound(analyzer, work=2)
    assert not proves_bound(analyzer, work=1)
    assert not proves_bound(FaultAnalyzer(table, 1024))


def test_fifth_fault() -> None:
    """Only the four readout faults together can hide a six-site error."""
    circuit = stim.Circuit("E(0.1) X0 X1 X2 X3 X4 X5 X6 X7 X8 X9\nM(0.1) 6 7 8 9")
    for rec in range(-4, 0):
        circuit.append("DETECTOR", [stim.target_rec(rec)])
    table = get_circuit_error_propagation_table(circuit)
    assert proves_bound(FaultAnalyzer(table, 4))
    assert not proves_bound(FaultAnalyzer(table, 5))


def test_repeated_value() -> None:
    """Distinct classes with the same flags can hide a weight-three error at cost two."""
    circuit = stim.Circuit("E(0.1) X0 X1 X3\nE(0.1) X2 X3\nM 3\nDETECTOR rec[-1]")
    table = get_circuit_error_propagation_table(circuit)
    assert proves_bound(FaultAnalyzer(table, 1))
    assert not proves_bound(FaultAnalyzer(table, 2))

    # The same two alternatives on one channel still defeat the sufficient proof, but they
    # cannot witness a physical violation.
    circuit = stim.Circuit("""
        PAULI_CHANNEL_2(0.1,0,0,0.1,0,0,0,0,0,0,0,0,0,0,0) 0 2
        CX 0 1 0 3 2 3
        M 3
        DETECTOR rec[-1]
    """)
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 2)
    assert not proves_bound(analyzer)
    assert not find_violations(analyzer, 2).violations


@pytest.mark.parametrize("css", [False, True])
@pytest.mark.parametrize("extra", ["", "X3"])
def test_duplicate_residuals(css: bool, extra: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The unselected record distinguishes two classes but does not change their residuals."""
    circuit = stim.Circuit(f"""
        E(0.1) X0 X4 X5
        E(0.1) X0 X4 X5 X6 {extra}
        E(0.1) X1 X5
        E(0.1) X2 X4
        M 4 5 6
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)

    # Observe lookups at the residual test, including hits on the correction cache.
    lookups: list[tuple[int, int] | None] = []
    decisions: list[tuple[FaultAnalyzer, bool]] = []

    def observe_checks(
        word: tuple[_Value, ...],
        shift: int,
        correction: Callable[[int], tuple[int, int] | None],
        budget: _Budget,
    ) -> bool:
        def lookup(syndrome: int) -> tuple[int, int] | None:
            result = correction(syndrome)
            lookups.append(result)
            return result

        return _check_tails(word, shift, lookup, budget)

    def observe_proof(analyzer: FaultAnalyzer) -> bool:
        decision = proves_bound(analyzer)
        decisions.append((analyzer, decision))
        return decision

    monkeypatch.setattr(search, "_check_tails", observe_checks)
    monkeypatch.setattr(fault_propagation, "proves_bound", observe_proof)
    report = certify_bounded_fault_propagation(
        circuit,
        max_weight=3,
        output_qubits=(0, 1, 2, 3),
        post_select=(0, 1),
        css_weight=css,
        max_counterexamples=None,
    )
    ((analyzer, decision),) = decisions
    assert report.complete and report.checked_weight == 3 and report.css_weight == css

    # Only the pair (0, 1) and the triples (0, 2, 3) and (1, 2, 3) pass the selected flags.
    # Adding X3 keeps the pair safe but takes the last triple above the correction bound.
    if extra:
        assert not decision and not report.certified
        assert lookups == [(0, 1), (0, 3), None]
        (failure,) = report.counterexamples
        assert failure.fault_indices == (1, 2, 3) and failure.acceptance_probability == 1
        assert failure.residual_weight_lower_bound == 4
    else:
        assert decision and report.certified
        assert lookups == [(0, 0), (0, 3)]
        # Three singletons, two visits for the repeated pair, four for distinct pairs,
        # three to form the triple, and both triple products, including the skipped one.
        assert proves_bound(analyzer, work=14)
        assert not proves_bound(analyzer, work=13)


def test_signed_rejection() -> None:
    """Flipping two positive rotations forces a record change, not a random outcome."""
    circuit = stim.Circuit("""
        SPP[T] X2
        SPP[T] X2
        E(0.1) X0 X1 Z2
        SPP_DAG[T] X2
        SPP_DAG[T] X2
        M 2
        DETECTOR rec[-1]
    """)
    table = get_circuit_error_propagation_table(circuit)
    assert proves_bound(FaultAnalyzer(table, 1))
    assert not proves_bound(FaultAnalyzer(table, 1, post_selection_detectors=[]))


@pytest.mark.parametrize("error", ["Z", "Y"])
def test_restoring_label(error: str) -> None:
    """The selected record distinguishes identity from a logical Z at zero syndrome.

    Z7 and Y7 both anticommute with Z0*X7.  The resulting quarter turn has an identity term and
    a Z0*X7 term.  Post-selecting on outcome 0 keeps the identity term for Z7 and the Z0*X7 term
    for Y7, which flips the record itself.  Encoding turns the surviving Z0 into a logical Z, so
    the zero-weight syndrome correction fails only for Y7.
    """
    circuit = stim.Circuit(f"""
        H 0
        S[T] 0
        SPP[T] Z0*X7
        {error}_ERROR(0.1) 7
        SPP_DAG[T] Z0*X7
        M 7
        DETECTOR rec[-1]
    """)
    circuit += get_encoding_circuit(SteaneCode())
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 1)
    assert proves_bound(analyzer) == (error == "Z")
    ordered = find_violations(analyzer, 1, max_count=None)
    assert ordered.complete and ordered.checked_weight == 1
    if error == "Z":
        assert not ordered.violations
    else:
        (violation,) = ordered.violations
        assert violation.circuit_errors == (0,) and violation.acceptance_probability == 0.5
        (sector,) = violation.sectors
        assert sector.syndrome == 0 and sector.residual_weight is None


def test_signed_obstruction() -> None:
    """A real amplitude ratio projects the magic state onto a logical Z eigenstate."""
    circuit = stim.Circuit("""
        H 0
        S[T] 0
        SPP[T] Z0*X7 X7
        Z_ERROR(0.1) 7
        SPP_DAG[T] Z0*X7 X7
        M 7
        DETECTOR rec[-1]
    """)
    circuit += get_encoding_circuit(SteaneCode())
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 1)
    assert not proves_bound(analyzer)
    (violation,) = find_violations(analyzer, 1).violations
    assert violation.acceptance_probability == 0.5
    (sector,) = violation.sectors
    assert sector.syndrome == 0 and sector.residual_weight is None


@pytest.mark.parametrize("error", ["Z", "Y"])
@pytest.mark.parametrize("css", [False, True])
def test_wide_signed_search(error: str, css: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two quarter turns flip the record; Y2 hides that change and Z2 does not."""
    circuit = stim.Circuit(f"""
        SPP[T] X2 X2
        E(0.1) X0 X1 {error}2
        E(0.1) X1 X3 {error}2
        SPP_DAG[T] X2 X2
        M 2
    """)
    # A high selected coordinate takes the measured width past 4096 without a large state.
    circuit += stim.Circuit("DETECTOR\n" * 4096 + "DETECTOR rec[-1]")

    # Observe the actual ordered search: its absence distinguishes a proof from an empty listing.
    searches: list[FaultViolations] = []

    def observe(
        analyzer: FaultAnalyzer, max_fault_weight: int, *, max_count: int | None = 1
    ) -> FaultViolations:
        found = find_violations(analyzer, max_fault_weight, max_count=max_count)
        searches.append(found)
        return found

    monkeypatch.setattr(fault_propagation, "find_violations", observe)
    report = certify_bounded_fault_propagation(
        circuit, max_weight=1, css_weight=css, post_select=True, max_counterexamples=None
    )
    assert len(report.post_selection_detectors) > 4096
    assert report.css_weight == css and report.complete and report.checked_weight == 1
    if error == "Z":
        assert report.certified and not searches
        return

    # Each fault containing Y2 hides the record change and leaves two data flips.
    (ordered,) = searches
    assert not report.certified and ordered.complete and ordered.checked_weight == 1
    assert {v.circuit_errors for v in ordered.violations} == {(0,), (1,)}
    for failure, violation in zip(report.counterexamples, ordered.violations, strict=True):
        assert failure.fault_indices == violation.circuit_errors
        assert failure.acceptance_probability == violation.acceptance_probability == 1
        assert failure.sectors == violation.sectors
        assert failure.residual_weight_lower_bound == 2


def test_workspace_decline() -> None:
    """Exceed the measured width with empty detectors on a two-qubit state."""
    detectors = stim.Circuit("DETECTOR\n" * (2**14 + 1))
    light = stim.Circuit("I 1\nX_ERROR(0.1) 0") + detectors
    table = get_circuit_error_propagation_table(light)
    analyzer = FaultAnalyzer(table, 1)
    assert not proves_bound(analyzer)
    assert not find_violations(analyzer, 1).violations

    # The ordered search must still report a damaging fault beyond the same limit.
    harmful = stim.Circuit("E(0.1) X0 X1") + detectors
    report = certify_bounded_fault_propagation(harmful, max_weight=1, post_select=True)
    assert not report.certified and report.checked_weight == 1
    (failure,) = report.counterexamples
    assert failure.fault_indices == (0,) and failure.acceptance_probability == 1
    assert failure.residual_weight_lower_bound == 2


@pytest.mark.parametrize("css", [False, True])
def test_wide_distinct_flags(css: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The accepted pair leaves X0 X1 Z2 on |00+>, of physical weight three and CSS weight two."""
    circuit = stim.Circuit("""
        H 2
        SPP[T] X4
        E(0.1) X0 X3 Z4
        SPP_DAG[T] X4
        E(0.1) X1 Z2 X3
        M 3 4
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    circuit += stim.Circuit("DETECTOR\n" * 4096)

    decisions: list[tuple[FaultAnalyzer, bool]] = []

    def observe(analyzer: FaultAnalyzer) -> bool:
        decision = proves_bound(analyzer)
        decisions.append((analyzer, decision))
        return decision

    monkeypatch.setattr(fault_propagation, "proves_bound", observe)
    report = certify_bounded_fault_propagation(
        circuit, max_weight=2, css_weight=css, post_select=True, max_counterexamples=None
    )
    # Both faults flip the readout of qubit 3, but only the first flips a rotation.
    # Comparing either singleton group with itself would wrongly exclude the pair.
    ((analyzer, decision),) = decisions
    frame = SignedFrame.build(analyzer)
    assert frame is not None
    a, b = analyzer._get_representatives([0, 1])
    assert a[0] and not b[0]
    assert frame.remainder(a[1] & analyzer._detector_mask) == 1
    assert frame.remainder(b[1] & analyzer._detector_mask) == 1
    for i in (0, 1):
        assert analyzer.get_acceptance_probability(analyzer.aggregate([i])) == 0
    assert analyzer.get_acceptance_probability(analyzer.aggregate([0, 1])) == 0.5
    assert decision == css
    assert report.certified == css and report.complete and report.checked_weight == 2
    if not css:
        (failure,) = report.counterexamples
        assert failure.fault_indices == (0, 1) and failure.acceptance_probability == 0.5
        assert failure.residual_weight_lower_bound == 3


def test_event_count_without_channel_closure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three circuit errors select the large route even though only two classes remain."""
    circuit = stim.Circuit("""
        X_ERROR(0.1) 0
        PAULI_CHANNEL_2(0.1,0,0,0.1,0,0,0,0,0,0,0,0,0,0,0) 0 1
    """)
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 2)
    # Both classes have zero extended flags.  The small route needs one visit to the
    # shared value and one to each tail.
    assert proves_bound(analyzer, work=3)
    monkeypatch.setattr(search, "_SMALL_MAX_ERRORS", 2)

    # The large route also scans three errors and two classes and checks the two classes
    # sharing a channel.  X0 X1 is absent, so the search must continue without exclusions.
    assert not proves_bound(analyzer, work=8)
    assert proves_bound(analyzer, work=9)

    # Without pair exclusions, the search must still reject the circuit when X0 spreads
    # to two sites.
    circuit += stim.Circuit("CX 0 2")
    harmful = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 2)
    assert not proves_bound(harmful, work=9)
    (failure,) = find_violations(harmful, 2, max_count=None).violations
    assert failure.circuit_errors == (0,)


def test_wide_pair_budget() -> None:
    """Exhaustion of the universal check cannot be credited as a pass."""
    circuit = stim.Circuit("E(0.1) X0 X1\nX_ERROR(0.1) 1 0\nM 1\nDETECTOR rec[-1]")
    circuit += stim.Circuit("DETECTOR\n" * 4096)
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 2)
    # Three events, three classes, two values, one singleton tail, one repeated value,
    # and four class pairs.  The flagged pair reduces to X0.
    assert proves_bound(analyzer, work=14)
    assert not proves_bound(analyzer, work=13)
    assert not find_violations(analyzer, 2).violations
