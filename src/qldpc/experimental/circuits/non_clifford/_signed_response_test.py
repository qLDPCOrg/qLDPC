# SPDX-License-Identifier: Apache-2.0

"""Tests of signed joint supports against literal rotation products and signed stabilizers."""

from __future__ import annotations

import itertools

import numpy as np
import stim

from qldpc.experimental.circuits.non_clifford import get_circuit_error_propagation_table
from qldpc.experimental.circuits.non_clifford._fault_analysis import FaultAnalyzer
from qldpc.experimental.circuits.non_clifford._signed_response import SignedFrame


def test_signed_support() -> None:
    """Expand each subset of commuting rotations on two records without binary elimination."""
    circuit = stim.Circuit("""
        I 0
        SPP[T] X1 X2 X1*X2
        SPP_DAG[T] X1 X2 X1*X2
        M 1 2
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 0, data_qubits=[0])
    frame = SignedFrame.build(analyzer)
    assert frame is not None
    assert frame.remainder(3) == 0
    axes = [(1, 1j), (2, 1j), (3, 1j), (1, -1j), (2, -1j), (3, -1j)]
    for flips in range(1 << len(axes)):
        amplitudes = [1 + 0j, 0j, 0j, 0j]
        for index, (axis, coefficient) in enumerate(axes):
            if flips >> index & 1:
                amplitudes = [amplitudes[j] + coefficient * amplitudes[j ^ axis] for j in range(4)]
        response = frame.compile(flips)
        for flags, amplitude in enumerate(amplitudes):
            point = response.lift(flags, 3)
            assert (point is not None) == bool(amplitude)
            if point is not None:
                assert point & 3 == flags
                assert frame.restoration(flips, response, point) == 0


def test_detector_remainder() -> None:
    """Check every coset for every ordered basis of the even flips on detector bits 0, 2, and 3."""
    readout = stim.Circuit("""
        M 1 2 3 4
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    frame = SignedFrame.build(FaultAnalyzer(get_circuit_error_propagation_table(readout), 1))
    assert frame is not None
    assert frame.remainder(0b1111) == 0b1111

    # Each axis also flips the corresponding outside Z outcomes.  With X1*X3 first,
    # clearing bit 0 sets bit 2 in 0b0001 and clears it in 0b0101.
    for first, second in itertools.permutations(("X1*X3", "X3*X4", "X1*X4"), 2):
        circuit = stim.Circuit(f"""
            SPP[T] {first} {second}
            SPP_DAG[T] {first} {second}
        """)
        table = get_circuit_error_propagation_table(circuit + readout)
        frame = SignedFrame.build(FaultAnalyzer(table, 1))
        assert frame is not None

        # Bit 1 is unchanged.  Bit 3 carries the original parity of bits 0, 2, and 3.
        for remainder in (0, 0b0010, 0b1000, 0b1010):
            for change in (0, 0b0101, 0b1100, 0b1001):
                assert frame.remainder(remainder ^ change) == remainder


def test_signed_offset() -> None:
    """Two equal quarter turns flip the record, while opposite quarter turns cancel."""
    circuit = stim.Circuit("""
        I 0
        SPP[T] X1 X1
        SPP_DAG[T] X1 X1
        M 1
        DETECTOR rec[-1]
    """)
    frame = SignedFrame.build(FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0))
    assert frame is not None
    equal = frame.compile(0b0011)
    opposite = frame.compile(0b0101)
    assert equal.lift(0, 1) is None and equal.lift(1, 1) is not None
    assert opposite.lift(0, 1) == 0 and opposite.lift(1, 1) is None


def test_probability_boundary() -> None:
    """Rank 1074 permits the smallest positive binary64 probability; rank 1075 does not."""
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(stim.Circuit("I 0")), 0)
    # Supply just the independent detector columns read by frame admission, not a circuit
    # with over a thousand records.  The data stabilizer is unaffected by every axis.
    for rank in (1074, 1075):
        analyzer._num_detectors = rank
        analyzer._detector_mask = (1 << rank) - 1
        analyzer._num_measured = rank + 1
        rows = np.zeros((rank, (rank + 64) // 64), dtype=np.uint64)
        for i in range(rank):
            rows[i, i // 64] = 1 << (i % 64)
        analyzer._axis_measured_words = rows
        analyzer._flipped_axes = np.zeros(rank, dtype=np.uint8)
        assert (SignedFrame.build(analyzer) is not None) == (rank == 1074)


def test_logical_labels() -> None:
    """Compare all four corrections with signed tableau restoration, including both ratios."""
    circuit = stim.Circuit("""
        H 0
        S[T] 0
        SPP[T] Z0*X1 X1
        SPP_DAG[T] Z0*X1 X1
        M 1
    """)
    circuit += stim.Circuit("DETECTOR\n" * 64 + "DETECTOR rec[-1]\n" * 2)
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 0, data_qubits=[0])
    frame = SignedFrame.build(analyzer)
    assert frame is not None
    assert frame.remainder(1 << 64) == 1 << 65
    for flips, flags in itertools.product(range(32), (0, 3 << 64)):
        entry = analyzer._get_flip_set_entry(flips)
        response = frame.compile(flips)
        point = response.lift(flags, analyzer._detector_mask)
        if point is None:
            assert all(not entry.contains(flags | (bit << 66)) for bit in range(2))
            continue
        measured = point & ((1 << analyzer._num_measured) - 1)
        assert entry.contains(measured)
        labels = [q for q in range(4) if analyzer._test_general(entry, measured, q)]
        assert frame.restoration(flips, response, point) == (labels[0] if labels else None)


def test_unsupported_frames() -> None:
    """An unselected record can change, and two logical translations can be coupled."""
    record = stim.Circuit("I 0\nSPP[T] X1\nSPP_DAG[T] X1\nM 1\nDETECTOR rec[-1]")
    table = get_circuit_error_propagation_table(record)
    assert SignedFrame.build(FaultAnalyzer(table, 0, post_selection_detectors=[])) is None
    pair = stim.Circuit("H 0 1\nS[T] 0 1")
    assert SignedFrame.build(FaultAnalyzer(get_circuit_error_propagation_table(pair), 0)) is None


def test_invisible_difference() -> None:
    """Both axes flip the detector, but their product flips only the data syndromes."""
    circuit = stim.Circuit("""
        SPP[T] X2 X0*X1*X2
        SPP_DAG[T] X2 X0*X1*X2
        M 2
        DETECTOR rec[-1]
    """)
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 1)
    assert SignedFrame.build(analyzer) is None


def test_no_calibration() -> None:
    """Identity-only class representatives cannot restore a quarter turn of a magic state."""
    circuit = stim.Circuit("H 0\nS[T] 0")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0)
    analyzer._class_duals.fill(0)
    frame = SignedFrame.build(analyzer)
    assert frame is not None
    response = frame.compile(1)
    point = response.lift(0, 0)
    assert point is not None
    assert frame.restoration(1, response, point) is None
