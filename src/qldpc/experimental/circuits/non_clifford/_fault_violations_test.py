# SPDX-License-Identifier: Apache-2.0

"""Tests of ``find_violations`` against brute force over faults and against state vectors."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc.experimental.circuits.non_clifford import (
    CircuitErrorPropagationTable,
    get_circuit_error_propagation_table,
)
from qldpc.experimental.circuits.non_clifford import _fault_enumeration as enumeration
from qldpc.experimental.circuits.non_clifford._fault_analysis import (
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
    find_violations,
)
from qldpc.experimental.circuits.non_clifford.conftest import (
    get_dense_analysis,
    get_golay_preparation,
    get_span_basis,
    get_state,
)

# The acceptance probability of a fault, and the syndrome and residual weight of each sector.
_Summary = tuple[float, tuple[tuple[int, int | None], ...]]

# Three single violations: the first and last classes have equal aggregates, and the first two have
# equal output signatures.
_EQUAL_ANALYSES = """
    E(0.1) X0 X1
    E(0.1) X0 X1 Z2
    SPP[T] X2
    SPP_DAG[T] X2
    E(0.1) X0 X1 Z2
"""

# A violating pair whose first members share a channel; the leading Z error has output signature 0.
_REASSIGNMENT = """
    Z_ERROR(0.1) 2
    PAULI_CHANNEL_2(0.1, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) 0 1
    X_ERROR(0.1) 1 1
    CX 0 2 0 3 1 3
    M 3
    DETECTOR rec[-1]
"""

# With only detector 0 selected, a fault reaches two sectors, of which only the second violates.
_PARTIAL_SELECTION = """
    SPP[T] X0*X1 X2
    E(0.1) Z0 Z2 X3
    SPP_DAG[T] X0*X1 X2
    M 2 3
    DETECTOR rec[-2]
    DETECTOR rec[-1]
"""

# Three single faults: the first passes, the second violates, and the third violates in its first
# sector but not in its second.
_THREE_SINGLES = """
    X_ERROR(0.1) 0
    E(0.1) X0 X2
    SPP[T] X0*X1*X2
    E(0.1) Y1 X2
    SPP_DAG[T] X0*X1*X2
    M 2
"""

# The first of two single faults violates, and the second has two branches.
_EARLY_STOP = """
    E(0.1) X0 X1
    SPP[T] X0*X1
    Z_ERROR(0.1) 0
    SPP_DAG[T] X0*X1
"""

# A single fault violates, and a pair has two branches.
_LAYER_STOP = """
    E(0.1) X0 X1
    SPP[T] X0*X1
    E(0.1) Z0 X2
    X_ERROR(0.1) 2
    SPP_DAG[T] X0*X1
    M 2
    DETECTOR rec[-1]
"""

# A pair with residual weight 3, and the same circuit without X1, where the pair passes.
_CEILING = """
    E(0.1) X0 X1 X3
    E(0.1) X2 X3
    X_ERROR(0.1) 4
    M 3 4
    DETECTOR rec[-2]
    DETECTOR rec[-1]
"""
_CEILING_PASSING = _CEILING.replace("X0 X1 X3", "X0 X3")

# Physical weight 2 but CSS weight 1, on |0+>.
_METRICS = "H 1\nE(0.1) X0 Z1"

# The correlated error alone is accepted with probability 1.
_ACCEPTANCE = "E(0.1) X0 X1\nX_ERROR(0.25) 2\nM 2\nDETECTOR rec[-1]"

# Both channels always apply their errors, which cancel, but each error alone violates.
_MODEL_BOUNDARY = "E(1) X0 X1\nTICK\nE(1) X0 X1"

####################################################################################################
# helpers


def get_table(circuit: str) -> CircuitErrorPropagationTable:
    """The propagation table of a circuit."""
    return get_circuit_error_propagation_table(stim.Circuit(circuit))


def get_class_labels(table: CircuitErrorPropagationTable) -> list[int]:
    """The class of each circuit error, numbered as in ``FaultEnumerator``, or -1 if it has none.

    The classes are those of ``get_merged_circuit_errors`` whose output signatures are not 0, in the
    order of their first circuit errors.
    """
    first, labels = table.get_merged_circuit_errors()
    kept = sorted(int(error) for error in first if table.output_signature_bits[error].any())
    return [kept.index(first[label]) if first[label] in kept else -1 for label in labels]


def summarize(analysis: FaultAnalysis) -> _Summary:
    """The acceptance probability and the syndrome and residual weight of each sector."""
    sectors = tuple((sector.syndrome, sector.residual_weight) for sector in analysis.sectors)
    return analysis.acceptance_probability, sectors


def get_dense_summary(analyzer: FaultAnalyzer) -> Callable[[tuple[int, ...]], _Summary]:
    """``summarize`` of the analyses of circuit errors by state vectors, for small circuits."""
    table, code = analyzer.table, analyzer.code
    noiseless = get_state(table)
    bases = [
        get_span_basis(code, noiseless, weight, analyzer.css_weight)
        for weight in range(analyzer.max_weight + 1)
    ]

    def get_summary(errors: tuple[int, ...]) -> _Summary:
        acceptance, sectors = get_dense_analysis(
            get_state(table, errors), code, analyzer.post_selection_detectors, bases
        )
        return round(acceptance, 9), tuple(
            (syndrome, weight) for syndrome, (_, weight) in sorted(sectors.items())
        )

    return get_summary


def get_first_violations(
    table: CircuitErrorPropagationTable,
    max_fault_weight: int,
    get_summary: Callable[[tuple[int, ...]], _Summary],
) -> tuple[int, dict[tuple[int, ...], _Summary]]:
    """The least fault weight with a violation, or ``max_fault_weight``, and its violations.

    Every set of circuit errors on distinct channels is checked, one fault weight at a time up to
    the first with a violation, and the violations are keyed by their classes from
    ``get_class_labels``.
    """
    labels = get_class_labels(table)
    channels = table.error_channels.tolist()
    for fault_weight in range(1, max_fault_weight + 1):
        violations: dict[tuple[int, ...], _Summary] = {}
        for errors in itertools.combinations(range(table.num_circuit_errors), fault_weight):
            if len({channels[error] for error in errors}) < fault_weight:
                continue
            summary = get_summary(errors)
            if all(weight is not None and weight <= fault_weight for _, weight in summary[1]):
                continue

            # no violation of least fault weight has an error without a class, or two of one class
            classes = tuple(sorted(labels[error] for error in errors))
            assert -1 not in classes and len(set(classes)) == fault_weight
            assert violations.setdefault(classes, summary) == summary
        if violations:
            return fault_weight, violations
    return max_fault_weight, {}


def check_search(
    analyzer: FaultAnalyzer, max_fault_weight: int, dense: bool = False
) -> FaultViolations:
    """Check ``find_violations`` against brute force, by the analyzer and maybe state vectors.

    Also check searches with each limit against the search without one, which is returned.
    """
    table = analyzer.table
    result = find_violations(analyzer, max_fault_weight, max_count=None)
    assert find_violations(analyzer, max_fault_weight, max_count=None) == result
    assert type(result.checked_weight) is int and result.complete

    # each violation's circuit errors are a realization of its classes, which no other has
    labels = get_class_labels(table)
    channels = table.error_channels.tolist()
    found: dict[tuple[int, ...], _Summary] = {}
    for violation in result.violations:
        errors = violation.circuit_errors
        assert all(0 <= error < table.num_circuit_errors for error in errors)
        assert list(errors) == sorted(set(errors))
        assert len({channels[error] for error in errors}) == len(errors) == result.checked_weight
        classes = tuple(sorted(labels[error] for error in errors))
        assert classes not in found
        found[classes] = summarize(
            FaultAnalysis(violation.acceptance_probability, violation.sectors)
        )

    summaries = [lambda errors: summarize(analyzer.analyze(analyzer.aggregate(errors)))]
    if dense:
        summaries.append(get_dense_summary(analyzer))
    for get_summary in summaries:
        expected = get_first_violations(table, max_fault_weight, get_summary)
        assert (result.checked_weight, found) == expected

    # a limit returns a prefix
    for max_count in range(1, len(result.violations) + 2):
        limited = find_violations(analyzer, max_fault_weight, max_count=max_count)
        assert limited == FaultViolations(
            result.violations[:max_count],
            result.checked_weight,
            max_count > len(result.violations),
        )
    return result


def get_golay_circuit(num_ancillas: int) -> stim.Circuit:
    """Gadgets on a ``|T>``-type state of the Golay code, first violating at ``num_ancillas + 1``.

    The gadgets are noisy pairs of π/4 rotations that cancel without noise, about ``Z̄ X_a`` for
    the product ``X_a`` of ``X`` on the ancillas, and about ``X`` of each ancilla.  Each pair has a
    ``Z`` error inside on its first ancilla, and each ancilla has a detector.
    """
    preparation, support = get_golay_preparation()
    logical = "*".join(f"Z{qubit}" for qubit in support)
    ancillas = range(23, 23 + num_ancillas)
    first_axis = f"{logical}*" + "*".join(f"X{ancilla}" for ancilla in ancillas)
    gadgets = f"SPP[T] {logical}\n"
    for axis, qubit in [(first_axis, 23), *((f"X{ancilla}", ancilla) for ancilla in ancillas)]:
        gadgets += f"SPP[T] {axis}\nZ_ERROR(0.1) {qubit}\nSPP_DAG[T] {axis}\n"
    gadgets += "M " + " ".join(map(str, ancillas)) + "\n"
    gadgets += "".join(f"DETECTOR rec[{index - num_ancillas}]\n" for index in range(num_ancillas))
    return preparation + stim.Circuit(gadgets)


####################################################################################################
# tests


@pytest.mark.parametrize(
    ("circuit", "detectors", "max_weight", "max_fault_weight", "fault_weight", "num_violations"),
    [
        (_EQUAL_ANALYSES, None, 2, 1, 1, 3),
        (_REASSIGNMENT, None, 2, 2, 2, 1),
        (_REASSIGNMENT.replace("X_ERROR(0.1) 1 1", "X_ERROR(0.1) 2"), None, 2, 2, 2, 0),
        (_PARTIAL_SELECTION, [0], 1, 1, 1, 1),
        (_PARTIAL_SELECTION, [0], 3, 1, 1, 1),
        (_PARTIAL_SELECTION, [0], 3, 3, 1, 1),
        (_CEILING, None, 3, 3, 2, 1),
        (_CEILING_PASSING, None, 3, 3, 3, 0),
        (_METRICS, None, 2, 2, 1, 1),
        (_ACCEPTANCE, None, 1, 1, 1, 1),
        (_MODEL_BOUNDARY, None, 2, 2, 1, 1),
    ],
    ids=[
        "equal-analyses",
        "reassignment",
        "incompatible",
        "partial-1-1",
        "partial-3-1",
        "partial-3-3",
        "ceiling",
        "ceiling-passing",
        "metrics",
        "acceptance",
        "model-boundary",
    ],
)
def test_small_circuits_against_state_vectors(
    circuit: str,
    detectors: list[int] | None,
    max_weight: int,
    max_fault_weight: int,
    fault_weight: int,
    num_violations: int,
) -> None:
    """Searches by physical and CSS weight agree with brute force and with state vectors.

    The fault weight and number of violations are those by physical weight.
    """
    table = get_table(circuit)
    for css_weight in (False, True):
        analyzer = FaultAnalyzer(
            table, max_weight, post_selection_detectors=detectors, css_weight=css_weight
        )
        result = check_search(analyzer, max_fault_weight, dense=True)
        if not css_weight:
            assert result.checked_weight == fault_weight
            assert len(result.violations) == num_violations


def test_order_and_limits() -> None:
    """Violations follow the listing, and a limit stops the search, even at its last violation."""
    analyzer = FaultAnalyzer(get_table(_EQUAL_ANALYSES), 2)
    table, enumerator = analyzer.table, FaultEnumerator(analyzer)
    first_errors = enumerator.first_circuit_errors.tolist()
    assert analyzer.aggregate([first_errors[0]]) == analyzer.aggregate([first_errors[2]])
    signatures = table.output_signature_bits[first_errors]
    assert np.array_equal(signatures[0], signatures[1])

    # the violating rows of the listing, in its order
    result = find_violations(analyzer, 1, max_count=None)
    _, violations = get_first_violations(
        table, 1, lambda errors: summarize(analyzer.analyze(analyzer.aggregate(errors)))
    )
    rows = [tuple(row) for chunk in enumerator.list_faults(1) for row in chunk.tolist()]
    labels = get_class_labels(table)
    assert [
        tuple(labels[error] for error in violation.circuit_errors)
        for violation in result.violations
    ] == [row for row in rows if row in violations]

    assert find_violations(analyzer, 1) == FaultViolations(result.violations[:1], 1, False)
    limited = find_violations(analyzer, cast(int, np.int64(1)), max_count=cast(int, np.int64(3)))
    assert limited == FaultViolations(result.violations, 1, False)
    assert type(limited.checked_weight) is int


def test_realization_on_distinct_channels() -> None:
    """A violating pair is realized on distinct channels, though its first members share one.

    The pair has extended flags that sum to 0, and neither of its classes is accepted alone.
    """
    analyzer = FaultAnalyzer(get_table(_REASSIGNMENT), 2)
    table, enumerator = analyzer.table, FaultEnumerator(analyzer)
    first_errors = enumerator.first_circuit_errors.tolist()
    assert len(set(table.error_channels[first_errors].tolist())) == 1
    aggregate = analyzer.aggregate(first_errors)
    assert aggregate.flip_set == 0 and aggregate.measured_bits & 1 == 0
    assert not any(
        analyzer.get_acceptance_probability(analyzer.aggregate([e])) for e in first_errors
    )
    (violation,) = find_violations(analyzer, 2).violations
    assert violation.circuit_errors == enumerator.get_circuit_errors([0, 1])
    assert violation.circuit_errors != tuple(first_errors)


def test_residual_cutoff() -> None:
    """A violation reports each sector, with residual weights up to the analyzer's cutoff."""
    table = get_table(_PARTIAL_SELECTION)
    analyzer = FaultAnalyzer(table, 1, post_selection_detectors=[0])
    (violation,) = find_violations(analyzer, 1).violations
    assert violation.acceptance_probability == 0.5
    assert violation.sectors == (SyndromeSector(0, 0), SyndromeSector(2, None))
    analyzer = FaultAnalyzer(table, 3, post_selection_detectors=[0])
    for max_fault_weight in (1, 3):
        result = find_violations(analyzer, max_fault_weight, max_count=None)
        assert result.checked_weight == 1 and result.complete
        (violation,) = result.violations
        assert violation.sectors == (SyndromeSector(0, 0), SyndromeSector(2, 2))


def test_violations_in_two_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Violations are collected across chunks, past a passing fault, from any failing sector.

    A search that reaches its limit in the first chunk takes no later chunk.
    """
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 2)
    analyzer = FaultAnalyzer(get_table(_THREE_SINGLES), 2, data_qubits=[0, 1, 2])
    chunks = [chunk.tolist() for chunk in FaultEnumerator(analyzer).list_faults(1)]
    assert chunks == [[[0], [1]], [[2]]]
    result = check_search(analyzer, 1, dense=True)
    assert [violation.circuit_errors for violation in result.violations] == [(1,), (2,)]
    assert [sector.residual_weight for sector in result.violations[1].sectors] == [2, 1]

    # the search with the default limit takes only the first chunk of the listing
    list_faults = FaultEnumerator.list_faults
    taken: list[list[list[int]]] = []

    def record(listing: Iterator[npt.NDArray[np.int64]]) -> Iterator[npt.NDArray[np.int64]]:
        for chunk in listing:
            taken.append(chunk.tolist())
            yield chunk

    def list_and_record(
        enumerator: FaultEnumerator, fault_weight: int
    ) -> Iterator[npt.NDArray[np.int64]]:
        return record(list_faults(enumerator, fault_weight))

    monkeypatch.setattr(FaultEnumerator, "list_faults", list_and_record)
    find_violations(analyzer, 1)
    assert taken == chunks[:1]


def test_stop_within_a_listing() -> None:
    """The search stops at its limit, before a later fault of the same chunk raises."""
    analyzer = FaultAnalyzer(get_table(_EARLY_STOP), 2, max_branches=1)
    enumerator = FaultEnumerator(analyzer)
    chunk = next(enumerator.list_faults(1)).tolist()
    assert chunk[:2] == [[0], [1]]
    with pytest.raises(TooManyBranchesError):
        analyzer.analyze(analyzer.aggregate(enumerator.first_circuit_errors[[1]]))
    result = find_violations(analyzer, 1)
    assert len(result.violations) == 1 and not result.complete
    with pytest.raises(TooManyBranchesError):
        find_violations(analyzer, 1, max_count=None)


def test_stop_after_a_failing_fault_weight() -> None:
    """The search analyzes no fault of a fault weight above its first violation."""
    analyzer = FaultAnalyzer(get_table(_LAYER_STOP), 2, max_branches=1)
    enumerator = FaultEnumerator(analyzer)
    with pytest.raises(TooManyBranchesError):
        for chunk in enumerator.list_faults(2):
            for classes in chunk:
                analyzer.analyze(analyzer.aggregate(enumerator.first_circuit_errors[classes]))
    result = find_violations(analyzer, 2, max_count=None)
    assert result.checked_weight == 1 and result.complete and len(result.violations) == 1


def test_stop_at_max_fault_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search lists no fault weight above its first violation or ``max_fault_weight``."""
    # half tables of 32, 32, and 72 bytes at fault weights 1, 2, and 3 for both circuits
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 48)
    failing, passing = (FaultAnalyzer(get_table(text), 3) for text in (_CEILING, _CEILING_PASSING))
    for analyzer in (failing, passing):
        with pytest.raises(FaultEnumerationLimitError):
            FaultEnumerator(analyzer).list_faults(3)

    result = find_violations(failing, 3, max_count=None)
    assert result.checked_weight == 2 and result.complete
    (violation,) = result.violations
    assert violation.sectors == (SyndromeSector(7, 3),)
    assert find_violations(passing, 2, max_count=None) == FaultViolations((), 2, True)
    with pytest.raises(FaultEnumerationLimitError):
        find_violations(passing, 3)


def test_weights_and_stopping_rule() -> None:
    """A fault violates by physical weight, and none through ``max_fault_weight`` by CSS weight.

    The search covers ``max_fault_weight`` even though no candidate is heavier than 1.
    """
    table = get_table(_METRICS)
    physical = find_violations(FaultAnalyzer(table, 2), 2)
    assert physical.checked_weight == 1 and len(physical.violations) == 1
    analyzer = FaultAnalyzer(table, 2, css_weight=True)
    assert FaultEnumerator(analyzer).max_fault_weight == 1
    result = find_violations(analyzer, cast(int, np.int64(2)))
    assert result == FaultViolations((), 2, True) and type(result.checked_weight) is int


def test_faults_apply_only_their_errors() -> None:
    """A fault is analyzed with only its errors applied, whatever the other channels do."""
    analyzer = FaultAnalyzer(get_table(_ACCEPTANCE), 1)
    (violation,) = find_violations(analyzer, 1).violations
    assert violation.circuit_errors == (0,) and violation.acceptance_probability == 1

    # each error of E(1) violates alone, though both always occur and cancel
    analyzer = FaultAnalyzer(get_table(_MODEL_BOUNDARY), 2)
    result = find_violations(analyzer, 2, max_count=None)
    assert result.checked_weight == 1 and len(result.violations) == 1
    assert analyzer.analyze(analyzer.aggregate([0, 1])).sectors == (SyndromeSector(0, 0),)


@pytest.mark.parametrize("num_ancillas", [1, 2])
def test_golay_circuits(num_ancillas: int) -> None:
    """Gadgets on a Golay code violate at fault weight ``num_ancillas + 1``, beyond residual 3."""
    table = get_circuit_error_propagation_table(get_golay_circuit(num_ancillas))
    result = check_search(FaultAnalyzer(table, 3), 3)
    assert result.checked_weight == num_ancillas + 1
    (violation,) = result.violations
    assert violation.acceptance_probability == 2.0**-num_ancillas
    assert violation.sectors == (SyndromeSector(0, None),)
    if num_ancillas == 2:
        assert find_violations(FaultAnalyzer(table, 2), 2) == FaultViolations((), 2, True)


def test_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid limits raise before any listing, which here would raise."""
    analyzer = FaultAnalyzer(get_table(_EQUAL_ANALYSES), 2)
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 0)
    with pytest.raises(FaultEnumerationLimitError):
        find_violations(analyzer, 1)
    for value in (1.0, True, np.True_):
        with pytest.raises(TypeError, match="max_fault_weight"):
            find_violations(analyzer, cast(int, value))
        with pytest.raises(TypeError, match="max_count"):
            find_violations(analyzer, 1, max_count=cast(int, value))
    for value in (0, -1):
        with pytest.raises(ValueError, match="max_fault_weight"):
            find_violations(analyzer, value)
        with pytest.raises(ValueError, match="max_count"):
            find_violations(analyzer, 1, max_count=value)
    with pytest.raises(ValueError, match="max_weight"):
        find_violations(analyzer, cast(int, np.int64(3)))
