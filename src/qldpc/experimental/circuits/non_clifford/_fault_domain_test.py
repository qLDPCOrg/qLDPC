# SPDX-License-Identifier: Apache-2.0

"""Workspace admission and exhaustive class-pair checks for wide scalar searches."""

from __future__ import annotations

import stim

from qldpc.experimental.circuits.non_clifford import get_circuit_error_propagation_table
from qldpc.experimental.circuits.non_clifford._fault_analysis import FaultAnalyzer
from qldpc.experimental.circuits.non_clifford._fault_domain import Shortening, fits_workspace


def test_workspace() -> None:
    """Either merging wide keys or grouping many circuit errors can dominate storage."""
    # Wide propagation keys make merging the larger estimate.
    assert fits_workspace(4096, 8192, 0, 4, 4, 32 << 20)
    assert not fits_workspace(4096, 8192, 0, 4, 4, 16 << 20)
    # With narrow keys, grouping the representatives needs more space.
    assert fits_workspace(4096, 64, 0, 4, 4, 16 << 20)
    assert not fits_workspace(4096, 64, 0, 4, 4, 4 << 20)
    assert not fits_workspace(1, 1025, 1025, 1, 1, 2**31)


def test_universal_pair() -> None:
    """The two flagged classes shorten to X0, but the extra class cannot shorten with either."""
    circuit = stim.Circuit("""
        E(0.1) X0 X2
        E(0.1) X2
        X_ERROR(0.1) 0
        Z_ERROR(0.1) 0
        M 2
        DETECTOR rec[-1]
    """)
    for extra in (False, True):
        noisy = stim.Circuit("E(0.1) X1 X2") + circuit if extra else circuit
        table = get_circuit_error_propagation_table(noisy)
        analyzer = FaultAnalyzer(table, 2)
        first, classes = table.get_merged_circuit_errors()
        kept = table._nonzero_outputs(first)
        reps = analyzer._get_representatives(first[kept])
        charges: list[int] = []
        shortening = Shortening.build(analyzer, reps, kept, classes, charges.append)
        assert shortening is not None
        assert shortening.excludes((0, 1), (0, 1), charges.append) == (not extra)
        assert charges[-1] == (9 if extra else 4)


def test_complete_shortening_labels() -> None:
    """No single circuit error has the complete label of the flagged pair's sum X1."""
    circuit = stim.Circuit("""
        H 0
        S[T] 0
        SPP[T] X4
        E(0.1) X1 X2
        X_ERROR(0.1) 2
        E(0.1) X1 Z4
        E(0.1) X1 X3
        E(0.1) X1 X0
        E(0.1) X1 Y0
        E(0.1) X1 Z0
        SPP_DAG[T] X4
        M 2 3 4
        DETECTOR rec[-3]
        DETECTOR rec[-2]
    """)
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 0, post_selection_detectors=[0])
    first, classes = table.get_merged_circuit_errors()
    kept = table._nonzero_outputs(first)
    reps = analyzer._get_representatives(first[kept])

    # The other labels differ by one rotation, the outside record on qubit 3, or a
    # logical Pauli on qubit 0.  All three nonidentity logical labels occur in any basis.
    a, b, *others = reps
    outside = 1 << (1 + analyzer.code.other_qubits.index(3))
    differences = {
        ((f ^ a[0] ^ b[0]).bit_count(), m ^ a[1] ^ b[1], q ^ a[2] ^ b[2]) for f, m, q in others
    }
    assert differences == {(1, 0, 0), (0, outside, 0), (0, 0, 1), (0, 0, 2), (0, 0, 3)}
    charges: list[int] = []
    shortening = Shortening.build(analyzer, reps, kept, classes, charges.append)
    assert shortening is not None
    assert not shortening.excludes((0, 1), (0, 1), charges.append)


def test_nonfirst_host() -> None:
    """Only the second occurrence of X0 shares the channel of X1, and X0 X1 is absent."""
    circuit = stim.Circuit("""
        X_ERROR(0.1) 0
        PAULI_CHANNEL_2(0.1,0,0,0.1,0,0,0,0,0,0,0,0,0,0,0) 0 1
    """)
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 2)
    first, classes = table.get_merged_circuit_errors()
    kept = table._nonzero_outputs(first)
    reps = analyzer._get_representatives(first[kept])
    assert len(reps) == 2 and len(classes) == 3
    charges: list[int] = []
    assert Shortening.build(analyzer, reps, kept, classes, charges.append) is None
    assert charges == [5, 1]
