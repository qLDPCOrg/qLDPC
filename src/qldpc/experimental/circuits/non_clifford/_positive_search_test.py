# SPDX-License-Identifier: Apache-2.0

"""Independent class products and circuit controls for the positive proof."""

from __future__ import annotations

import itertools
import operator
from collections.abc import Iterator
from functools import reduce
from typing import Any

import numpy as np
import numpy.typing as npt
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
from qldpc.experimental.circuits.non_clifford._fault_enumeration import FaultEnumerator
from qldpc.experimental.circuits.non_clifford._fault_violations import (
    FaultViolations,
    find_violations,
)
from qldpc.experimental.circuits.non_clifford._positive_join import _Exhausted, _Value
from qldpc.experimental.circuits.non_clifford._positive_search import (
    _Budget,
    _tails,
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
    actual = [
        (len(word), tail) for word in _words(values, 5, _Budget(10000)) for tail in _tails(word)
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


@pytest.mark.parametrize("rows", [(7, 7, 6, 5, 4, 4, 4, 1), (3, 3, 3, 3, 1, 1, 1, 1)])
def test_closing_runs(rows: tuple[int, ...]) -> None:
    """Compare every cut with a literal scan of the final indices, including caller work."""
    # The prefix (6, 5) followed by any 4 needs an earlier 7.  In the second case the
    # 1s can trigger a width break, close a pair, or need an absent 0 at the list end.
    values = [_Value(r, i, r, (0, 1) if i == 0 else (0,)) for i, r in enumerate(rows)]
    expected: list[tuple[int, tuple[_Value, ...]]] = []
    balances: list[int] = []

    def charge(count: int = 1) -> None:
        # Each budget that stops inside this indivisible charge retains its unspent part.
        balances.extend(range(count))

    def emit(word: tuple[_Value, ...]) -> None:
        charge()
        expected.append((len(balances), word))
        charge()  # caller work before resuming the traversal

    def scan(prefix: tuple[_Value, ...], start: int, left: int) -> None:
        missing = reduce(operator.xor, (v.remainder for v in prefix), 0)
        if left == 1:
            charge(rows[:start].count(missing))
            for value in values[start:]:
                if value.remainder == missing:
                    emit((*prefix, value))
            return
        for i in range(start, len(rows) - left + 1):
            charge()
            if rows[i].bit_length() < missing.bit_length():
                break
            scan((*prefix, values[i]), i + 1, left - 1)

    # No singleton closes, and only the first value has a repeated flag.
    for _ in rows:
        charge()
    emit((values[0], values[0]))
    for size in range(2, 5):
        scan((), 0, size)

    # Check the visit at each yield as well as the balance after refusal or completion.
    for work, remaining in enumerate([*balances, 0, 1]):
        budget = _Budget(work)
        actual = []
        try:
            for word in _words(values, 4, budget):
                actual.append((work - budget.remaining, word))
                budget.visit()
        except _Exhausted:
            assert work < len(balances)
        else:
            assert work >= len(balances)
        assert actual == [(visit, word) for visit, word in expected if visit <= work]
        assert budget.remaining == remaining


def test_empty_runs_in_circuit() -> None:
    """Only the quadruple with both pairs of equal remainders passes the detectors."""
    circuit = stim.Circuit("""
        SPP[T] X4
        SPP_DAG[T] X4
        E(0.1) X1 X2 X3
        E(0.1) X1 X2 X3 X4
        E(0.1) X2 X3
        E(0.1) X2 X3 X4
        E(0.1) X2
        M 1 2 3 4
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 4)
    # The rotations cancel but span the fourth detector.  Each 7 prefix therefore has
    # two penultimate 6s needing the absent 1.  The pairs each flip the fourth detector.
    # Traversal costs 5, 12, 9, and 17 visits by weight, plus one residual test.
    assert not proves_bound(analyzer, work=43)
    assert proves_bound(analyzer, work=44)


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


def test_mandatory_quartets() -> None:
    """Count distinct nonzero values, not classes, zero flags, or nonzero remainders."""
    values = [_Value(0, 0, i, (1, 1)) for i in range(102)]
    values.append(_Value(1, 0, 128, (2,)))
    assert not search._needs_index(values, 4, 2**22)
    assert search._needs_index(values, 5, 2**22)
    assert not search._needs_index(values, 6, 2**22)
    values.append(_Value(0, 1, 0, (3,)))
    assert search._needs_index(values, 4, 2**22)
    assert not search._needs_index(values, 4, 4249575)


@pytest.mark.parametrize("css", [False, True])
def test_indexed_restart(css: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pair has physical weight three and CSS weight two.  Only CSS reaches the quartet."""
    circuit = _echo_circuit(127, "X0 X1 Z2", "X0 X1 X3 X4")
    indexed_weights: list[int] = []
    listed: list[int] = []

    indexed = search._indexed_words

    def observe_words(*args: Any) -> Iterator[search._Supported]:
        for item in indexed(*args):
            indexed_weights.append(len(item[0]))
            yield item

    listing = FaultEnumerator.list_faults

    def observe_listing(
        self: FaultEnumerator, fault_weight: int
    ) -> Iterator[npt.NDArray[np.int64]]:
        listed.append(fault_weight)
        yield from listing(self, fault_weight)

    monkeypatch.setattr(search, "_indexed_words", observe_words)
    monkeypatch.setattr(FaultEnumerator, "list_faults", observe_listing)
    report = certify_bounded_fault_propagation(
        circuit,
        max_weight=4,
        output_qubits=range(5),
        post_select=True,
        css_weight=css,
        max_counterexamples=None,
    )
    assert report.complete and report.certified == css
    if css:
        assert indexed_weights == [1, 2, 4] and not listed
        assert report.checked_weight == 4
    else:
        assert indexed_weights == [1, 2] and listed == [1, 2]
        (failure,) = report.counterexamples
        assert failure.fault_indices == (0, 129) and failure.acceptance_probability == 1
        assert failure.residual_weight_lower_bound == 3


@pytest.mark.parametrize("weight", [4, 5])
def test_indexed_syndrome_shift(weight: int) -> None:
    """Only the lifted branch flips data site 1, making the singleton too expensive."""
    circuit = stim.Circuit("""
        SPP[T] X1*X2
        E(0.01) X0 Y2
        SPP_DAG[T] X1*X2
        M 2
        DETECTOR rec[-1]
    """)
    # The error anticommutes with the rotation.  Of its two equally likely terms, only
    # the one multiplied by X1 X2 cancels the readout flip.  It leaves X0 X1 on the data.
    # Independent vetoed readout errors put the scalar count above the budget.  Allow
    # enough visits to finish the indexed proof if the syndrome shift is missed.
    sites = range(3, 35)
    circuit.append("SPP", [stim.target_x(site) for site in sites], tag="T")
    circuit.append("SPP_DAG", [stim.target_x(site) for site in sites], tag="T")
    circuit.append("X_ERROR", sites, 0.01)
    circuit.append("M", sites)
    for index in range(-len(sites), 0):
        circuit.append("DETECTOR", [stim.target_rec(index)])
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), weight)
    assert not proves_bound(analyzer, work=10000 if weight == 4 else 100000)
    (failure,) = find_violations(analyzer, weight, max_count=None).violations
    assert failure.circuit_errors == (0,) and failure.acceptance_probability == 0.5
    assert failure.sectors[0].residual_weight == 2


@pytest.mark.parametrize("css", [False, True])
def test_single_site_labels(css: bool) -> None:
    """Compare every label with direct Pauli commutations, including both logical bits."""
    circuit = stim.Circuit("H 0\nS[T] 0") + get_encoding_circuit(SteaneCode())
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 1, css_weight=css)
    code = analyzer.code
    operators = (*code.logical_xs, *code.logical_zs, *code.stabilizers)
    expected = {0}
    for site, axis in itertools.product(range(7), "XYZ"):
        pauli = stim.PauliString(7)
        pauli[site] = axis
        expected.add(sum((not pauli.commutes(op)) << i for i, op in enumerate(operators)))
    labels = search._single_site_labels(analyzer)
    assert labels == expected

    # A logical shift alone rules out the single-site proof, even with no syndrome shift.
    word = (_Value(0, 0, 0, (0,)),)
    for shift in (1, 2, 3):
        assert not search._covered(word, shift, labels, _Budget(1))


def test_all_alternatives() -> None:
    """A late uncovered class requires individual checks, even after identical tails."""
    labels = {0, 4, 8}
    tied = _Value(0, 0, 1, (4, 4, 8))
    budget = _Budget(2)
    assert not search._covered((tied, _Value(0, 0, 2, (0, 0, 12))), 0, labels, budget)
    assert search._covered((tied, tied), 0, labels, budget)
    assert not search._covered((tied,), 0, labels, budget)


def test_five_comparisons() -> None:
    """Five positions with one alternative each must fit in one product visit."""
    word = tuple(_Value(0, 0, flag, (4,)) for flag in (1, 2, 4, 8, 15))
    budget = _Budget(1)
    assert search._covered(word, 0, {0, 4}, budget)
    assert not search._covered(word, 0, {0, 4}, budget)


@pytest.mark.parametrize(
    "extra, slots, work, build, complete",
    [
        ("", 16, 5000, True, True),
        ("", 15, 5000, False, True),
        ("I 34", 58, 5000, False, True),
        ("", 16, 4, False, False),
    ],
)
def test_label_setup_limits(
    extra: str, slots: int, work: int, build: bool, complete: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip label construction if either storage or singleton visits fall short."""
    # Five data sites need 16 slots.  Adding idle sites through qubit 34 gives 19 sites
    # but only 18 distinct flags.  Put a supported singleton first so even four visits
    # suffice to check it, though not to finish the search.
    circuit = stim.Circuit("X_ERROR(0.01) 0") + _echo_circuit(16, "X1", "X3", extra)
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 5)
    monkeypatch.setattr(search, "_CORRECTION_SLOTS", slots)

    # Observe setup and individual checks without changing either route.
    labels, tails = search._single_site_labels, search._tails
    built = False
    expanded: list[int] = []

    def observe_labels(analyzer: FaultAnalyzer) -> set[int]:
        nonlocal built
        built = True
        return labels(analyzer)

    def observe_tails(word: tuple[_Value, ...]) -> Iterator[int]:
        expanded.append(len(word))
        yield from tails(word)

    # Without setup, even the supported singleton needs an individual check.
    monkeypatch.setattr(search, "_single_site_labels", observe_labels)
    monkeypatch.setattr(search, "_tails", observe_tails)
    assert proves_bound(analyzer, work=work) == complete
    assert built == build
    if build:
        assert not expanded
    else:
        assert 1 in expanded


@pytest.mark.parametrize("css", [False, True])
def test_indexed_group_proof(css: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check every bypassed product on |00+00>, including pairs of distinct classes."""
    alternatives = """
        E(0.01) X5 Z2
        E(0.01) X6 X7 X8 X9 X4
        E(0.01) X6 X7 X8 X9 Z2
    """
    circuit = _echo_circuit(32, "X1", "X3", alternatives)
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 5, data_qubits=range(5), css_weight=css)
    indexed, tails = search._indexed_words, search._tails
    products: list[int] = []
    expanded: list[int] = []

    def observe_words(*args: Any) -> Iterator[search._Supported]:
        for item in indexed(*args):
            word = item[0]
            choices: Iterator[tuple[int, ...]]
            if len(word) == 2 and word[0] is word[1]:
                choices = itertools.combinations(word[0].tails, 2)
            else:
                choices = itertools.product(*(value.tails for value in word))
            for choice in choices:
                # Each check acts on a different site.  Flip a Z check with X or the X
                # check with Z, so even physical weight is at most the number of set bits.
                target = reduce(operator.xor, choice)
                assert target & 3 == 0 and (target >> 2).bit_count() <= len(word)
                products.append(len(word))
            yield item

    def observe_tails(word: tuple[_Value, ...]) -> Iterator[int]:
        expanded.append(len(word))
        yield from tails(word)

    monkeypatch.setattr(search, "_indexed_words", observe_words)
    monkeypatch.setattr(search, "_tails", observe_tails)
    assert proves_bound(analyzer, work=100000)
    assert sorted(products) == [1, 2, 2, 2, 2, 3, 3, 4, 5, 5]
    assert not expanded

    # The same singleton still takes the individual route at radius four and without the index.
    assert proves_bound(FaultAnalyzer(table, 4, data_qubits=range(5), css_weight=css), work=10000)
    assert 1 in expanded
    expanded.clear()
    assert proves_bound(analyzer)
    assert 1 in expanded


def test_indexed_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing correction or an unfinished proof is not a certificate."""
    for extra in ("", " Z2"):
        circuit = _echo_circuit(32, "X0 X1", "X0 X1 X3 X4" + extra)
        table = get_circuit_error_propagation_table(circuit)
        analyzer = FaultAnalyzer(table, 4, data_qubits=range(5), css_weight=False)
        # The only supported quartet flips four or five data sites.  Its proper subsets
        # fail selection, and the singleton and repeated-value pair both fit.
        assert proves_bound(analyzer, work=10000) == (not extra)
        assert not proves_bound(analyzer, work=100)
        if not extra:
            with monkeypatch.context() as limits:
                limits.setattr(search, "_INDEXED_BYTES", 1)
                assert not proves_bound(analyzer, work=10000)


@pytest.mark.parametrize("css,split", [(False, True), (True, True), (True, False)])
def test_indexed_fifth_fault(css: bool, split: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Four readout errors hide six data flips.  Splitting off one Z lowers only CSS weight."""
    sites = range(6, 66)
    circuit = stim.Circuit("H 5" if split else "")
    circuit.append("SPP", [stim.target_x(i) for i in sites], tag="T")
    circuit.append("SPP_DAG", [stim.target_x(i) for i in reversed(sites)], tag="T")
    circuit.append("X_ERROR", sites, 0.01)
    errors = [stim.target_x(i) for i in range(10)]
    if split:
        errors[5] = stim.target_z(5)
    circuit.append("E", errors, 0.01)
    circuit.append("M", sites)
    for index in range(-len(sites), 0):
        circuit.append("DETECTOR", [stim.target_rec(index)])

    # Observe the proof separately: listing alone would give the same witness.
    indexed = search._indexed_words
    weights = []
    decisions = []

    def observe(*args: Any) -> Iterator[search._Supported]:
        for item in indexed(*args):
            weights.append(len(item[0]))
            yield item

    def observe_proof(analyzer: FaultAnalyzer) -> bool:
        result = proves_bound(analyzer)
        decisions.append(result)
        return result

    monkeypatch.setattr(search, "_indexed_words", observe)
    monkeypatch.setattr(fault_propagation, "proves_bound", observe_proof)
    report = certify_bounded_fault_propagation(
        circuit,
        max_weight=5,
        output_qubits=range(6),
        post_select=True,
        css_weight=css,
        max_counterexamples=None,
    )
    assert weights == [5] and decisions == [css and split]
    assert report.checked_weight == 5 and report.complete and report.certified == (css and split)
    if not report.certified:
        (failure,) = report.counterexamples
        assert failure.fault_indices == (0, 1, 2, 3, 60)
        assert failure.acceptance_probability == 1 and failure.residual_weight_lower_bound == 6


def _echo_circuit(records: int, pair: str, quartet: str, extra: str = "") -> stim.Circuit:
    """Span the record flags with cancelling turns before any faults."""
    sites = range(5, 5 + records)
    circuit = stim.Circuit("H 2")
    circuit.append("SPP", [stim.target_x(site) for site in sites], tag="T")
    circuit.append("SPP_DAG", [stim.target_x(site) for site in reversed(sites)], tag="T")
    circuit.append("X_ERROR", sites, 0.01)
    circuit += stim.Circuit(f"E(0.01) X6 X7 X8 {quartet}\nX_ERROR(0.01) 0\nE(0.01) X5 {pair}")
    circuit += stim.Circuit(extra)
    circuit.append("M", sites)
    for index in range(-records, 0):
        circuit.append("DETECTOR", [stim.target_rec(index)])
    return circuit
