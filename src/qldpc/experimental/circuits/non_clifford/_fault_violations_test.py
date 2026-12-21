# SPDX-License-Identifier: Apache-2.0

"""Tests of ``find_violations`` on small circuits whose violations follow from their faults.

In each circuit, the data qubits start in ``|0...0>``, and the rotations of ``SPP[T]`` and
``SPP_DAG[T]`` cancel without noise.  A fault between them that anticommutes with their axis ``A``
reaches the branches ``P`` and ``P A``, for its part ``P`` on the data qubits.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc.experimental.circuits.non_clifford import _fault_enumeration as enumeration
from qldpc.experimental.circuits.non_clifford import get_circuit_error_propagation_table
from qldpc.experimental.circuits.non_clifford._fault_analysis import (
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

####################################################################################################
# helpers


def get_analyzer(circuit: str, max_weight: int, **kwargs: Any) -> FaultAnalyzer:
    """The analyzer of a circuit."""
    table = get_circuit_error_propagation_table(stim.Circuit(circuit))
    return FaultAnalyzer(table, max_weight, **kwargs)


####################################################################################################
# tests


def test_order_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Violations follow the listing, even with equal analyses, and a limit stops the listing.

    Each single fault applies ``X0 X1``, up to the stabilizer ``Z2``.  The first and last have equal
    aggregates, and the second flips both rotations, which still cancel.
    """
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 1)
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
    violations = tuple(
        Violation(enumerator.get_circuit_errors(row), 1.0, (SyndromeSector(3, 2),))
        for chunk in enumerator.list_faults(1)
        for row in chunk
    )

    # with one fault per chunk, a search takes one chunk per violation that it returns
    list_faults = FaultEnumerator.list_faults
    taken: list[npt.NDArray[np.int64]] = []

    def list_and_record(
        enumerator: FaultEnumerator, fault_weight: int
    ) -> Iterator[npt.NDArray[np.int64]]:
        for chunk in list_faults(enumerator, fault_weight):
            taken.append(chunk)
            yield chunk

    monkeypatch.setattr(FaultEnumerator, "list_faults", list_and_record)
    for max_count, num_violations, complete in [
        (1, 1, False),
        (3, 3, False),
        (4, 3, True),
        (None, 3, True),
    ]:
        taken.clear()
        result = find_violations(analyzer, 1, max_count=max_count)
        assert result == FaultViolations(violations[:num_violations], 1, complete)
        assert len(taken) == num_violations


def test_first_violating_fault_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search passes fault weight 1, finds a pair at 2, and lists no heavier fault.

    ``X0`` and ``X1`` before the ``CX`` gates are rejected alone, and together apply ``X0 X1 X2``.
    Their first circuit errors share a channel, so the pair takes the ``X1`` of another channel.
    ``X2`` after the gates passes, and ``X4`` is never accepted.
    """
    analyzer = get_analyzer(
        """
        PAULI_CHANNEL_2(0.1, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) 0 1
        X_ERROR(0.1) 1
        CX 0 2 0 3 1 3
        X_ERROR(0.1) 2 4
        M 3 4
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        """,
        3,
    )
    assert find_violations(analyzer, 1) == FaultViolations((), 1, True)

    # the listing of fault weight 3, but no lighter one, exceeds the limit
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 48)
    with pytest.raises(FaultEnumerationLimitError):
        FaultEnumerator(analyzer).list_faults(3)
    violation = Violation((1, 2), 1.0, (SyndromeSector(3, 3),))
    assert find_violations(analyzer, 3, max_count=None) == FaultViolations((violation,), 2, True)


def test_violating_sectors() -> None:
    """A fault violates if any sector that it reaches exceeds its fault weight.

    ``Z0 Z3`` reaches ``I`` and ``X0 X1 X2``, beyond the analyzer's ``max_weight``.  As it also
    anticommutes with ``X3``, it is accepted half of the time.  ``Y0`` reaches ``X0`` and ``X1 X2``.
    """
    analyzer = get_analyzer(
        """
        SPP[T] X0*X1*X2 X3
        E(0.1) Z0 Z3
        E(0.1) Y0
        SPP_DAG[T] X0*X1*X2 X3
        M 3
        DETECTOR rec[-1]
        """,
        2,
    )
    result = find_violations(analyzer, 2, max_count=None)
    assert result.checked_weight == 1
    assert set(result.violations) == {
        Violation((0,), 0.5, (SyndromeSector(0, 0), SyndromeSector(4, None))),
        Violation((1,), 1.0, (SyndromeSector(3, 2), SyndromeSector(7, 1))),
    }


def test_limit_stops_analysis() -> None:
    """A search stops at its limit before analyzing a later fault, whose analysis raises.

    ``Z0`` between the rotations reaches two branches, more than ``max_branches`` allows.
    """
    analyzer = get_analyzer(
        "E(0.1) X0 X1\nSPP[T] X0*X1\nZ_ERROR(0.1) 0\nSPP_DAG[T] X0*X1", 2, max_branches=1
    )
    violation = Violation((0,), 1.0, (SyndromeSector(2, 2),))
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
