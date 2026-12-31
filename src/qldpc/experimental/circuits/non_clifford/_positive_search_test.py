# SPDX-License-Identifier: Apache-2.0

"""Independent class products and circuit controls for the positive proof."""

from __future__ import annotations

import itertools
import operator
from functools import reduce

import pytest
import stim

from qldpc.circuits import get_encoding_circuit
from qldpc.codes import SteaneCode
from qldpc.experimental.circuits.non_clifford import get_circuit_error_propagation_table
from qldpc.experimental.circuits.non_clifford._fault_analysis import FaultAnalyzer
from qldpc.experimental.circuits.non_clifford._fault_violations import find_violations
from qldpc.experimental.circuits.non_clifford._positive_search import (
    _Budget,
    _Exhausted,
    _tails,
    _Value,
    _words,
    proves_bound,
)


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
