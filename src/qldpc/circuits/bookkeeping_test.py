# SPDX-License-Identifier: Apache-2.0

"""Unit tests for bookkeeping.py."""

from __future__ import annotations

import pytest
import stim

from qldpc import circuits, codes


def test_qubit_ids() -> None:
    """Default qubit indices."""
    # number the qubits of a code, with ancilla and reference qubits
    code = codes.SteaneCode()
    qubit_ids = circuits.QubitIDs.from_code(code, num_ancillas=2, num_references=1)
    data_ids, check_ids, ancilla_ids = qubit_ids
    assert data_ids == tuple(range(len(code)))
    assert check_ids == tuple(range(len(code), len(code) + code.num_checks))
    assert ancilla_ids == tuple(range(len(code) + code.num_checks, len(code) + code.num_checks + 2))
    assert qubit_ids.reference == (len(code) + code.num_checks + 2,)

    # add ancilla and reference qubits
    qubit_ids.add_ancillas(3)
    assert qubit_ids.ancilla == ancilla_ids + tuple(
        range(qubit_ids.reference[-1] + 1, qubit_ids.reference[-1] + 4)
    )
    qubit_ids.add_references(2)
    assert len(qubit_ids.reference) == 3

    # shift every qubit index
    qubit_ids = qubit_ids.shifted(3)
    assert qubit_ids.data == tuple(qq + 3 for qq in data_ids)
    assert qubit_ids.all_qubits == (
        qubit_ids.data + qubit_ids.check + qubit_ids.ancilla + qubit_ids.reference
    )

    # validating qubit IDs against a code returns a copy
    original_data = qubit_ids.data
    validated = circuits.QubitIDs.validated(qubit_ids, code)
    assert validated is not qubit_ids
    assert validated == qubit_ids
    validated.shift(1)
    assert qubit_ids.data == original_data

    # reject qubit IDs that do not fit the code, or that are not distinct
    with pytest.raises(ValueError, match="0 data qubits and 0 check qubits, but the code has"):
        circuits.QubitIDs.validated(circuits.QubitIDs((), (), ()), code)
    with pytest.raises(ValueError, match="the code has 4 qudits"):
        circuits.QubitIDs.validated(circuits.QubitIDs((), (), ()), codes.SurfaceCode(2, field=3))
    with pytest.raises(ValueError, match="distinct"):
        circuits.QubitIDs([0] * len(code), [1] * code.num_checks)
    with pytest.raises(ValueError, match="distinct"):
        circuits.QubitIDs([0], reference=[0])

    # qubits given by a count are numbered after the largest index before them
    assert circuits.QubitIDs([5, 2], 2).check == (6, 7)
    assert circuits.QubitIDs.from_code(codes.TrivialCode(3), num_ancillas=1).ancilla == (3,)

    # from_code numbers data, check, ancilla, and reference qubits in turn, from the shift, and
    # splits the check qubits of a CSS code into X and Z checks; this code has 4 qubits, 1 X check,
    # and 2 Z checks
    qubit_ids = circuits.QubitIDs.from_code(
        codes.SurfaceCode(2), num_ancillas=1, num_references=1, shift=5
    )
    assert qubit_ids.data == (5, 6, 7, 8)
    assert qubit_ids.check == (9, 10, 11)
    assert qubit_ids.checks_x == (9,)
    assert qubit_ids.checks_z == (10, 11)
    assert qubit_ids.ancilla == (12,)
    assert qubit_ids.reference == (13,)
    qubit_ids = circuits.QubitIDs.from_code(codes.FiveQubitCode())
    assert qubit_ids.checks_x == qubit_ids.checks_z == ()


def test_records() -> None:
    """Measurement and detector records."""
    base_record = circuits.Record({0: [0]})
    assert base_record.num_events == 1
    assert str(base_record) == "Record({0: [0]})"

    base_record = base_record + circuits.Record({0: [1], 2: [0]})
    assert base_record.num_events == 3
    base_record += {1: [0, 1]}
    base_record.append({1: 0}, repeat=2)
    base_record.append({1: [0, 1]}, repeat=2)
    assert base_record[1] == [3, 4, 5, 6, 7, 8, 9, 10]
    assert len(base_record) == 3
    assert list(iter(base_record)) == list(base_record.keys())
    assert dict(base_record.items()) == base_record.key_to_events

    measurement_record = circuits.MeasurementRecord(base_record.key_to_events)
    assert measurement_record.num_events == 11
    assert measurement_record.get_target_rec(2) == stim.target_rec(-10)
    assert measurement_record.get_target_rec(0) == stim.target_rec(-9)
    assert measurement_record.get_target_rec(0, -2) == stim.target_rec(-11)
    measurement_record.validate_num_measurements(11)
    with pytest.raises(ValueError, match="circuit contains 12"):
        measurement_record.validate_num_measurements(12)

    with pytest.raises(ValueError, match="Invalid measurement index"):
        measurement_record.get_target_rec(3)
    with pytest.raises(ValueError, match="Invalid measurement index"):
        measurement_record.get_target_rec(0, 2)

    detector_record = circuits.DetectorRecord(base_record.key_to_events)
    assert detector_record.num_events == 11
    assert detector_record.get_detector(2) == 1
    assert detector_record.get_detector(0) == 2
    assert detector_record.get_detector(0, -2) == 0

    with pytest.raises(ValueError, match="Invalid detection index"):
        detector_record.get_detector(3)
    with pytest.raises(ValueError, match="Invalid detection index"):
        detector_record.get_detector(0, 2)

    for record in [base_record, measurement_record, detector_record]:
        record_copy = record.copy()
        assert isinstance(record_copy, type(record))
        assert list(record_copy.items()) == list(record.items())

    assert "missing" not in base_record
    with pytest.raises(KeyError):
        _ = base_record["missing"]
    assert "missing" not in base_record
    with pytest.raises(ValueError, match="non-negative"):
        base_record.append({}, repeat=-1)


def test_post_selection() -> None:
    """Update a DetectorRecord after post-selecting on some detectors."""
    record = circuits.DetectorRecord({"flags": [0, 2, 4], "a": [1, 5], "b": [3]})
    expected_record = circuits.DetectorRecord({"a": [0, 2], "b": [1]})
    assert record.after_post_selection("flags") == expected_record
    assert (
        circuits.DetectorRecord({"empty": []}).after_post_selection("empty")
        == circuits.DetectorRecord()
    )
    duplicate = circuits.DetectorRecord({"flags": [0, 0], "a": [1, 2]})
    assert duplicate.after_post_selection("flags") == circuits.DetectorRecord({"a": [0, 1]})


def test_finding_unaddressed_measurements() -> None:
    """Identify measurements in a circuit that are not addressed by detectors or observables."""
    circuit = stim.Circuit("""
        M 0 1 2
        DETECTOR rec[-3] rec[-1]
    """)
    assert circuits.get_unaddressed_measurements(circuit) == [1]

    observable_only = stim.Circuit("M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]")
    assert circuits.get_unaddressed_measurements(observable_only) == [0]
    pauli_observable = stim.Circuit("M 0 1\nOBSERVABLE_INCLUDE(0) X0")
    assert circuits.get_unaddressed_measurements(pauli_observable) == [0, 1]
    out_of_range_pauli = stim.Circuit("M 0\nOBSERVABLE_INCLUDE(0) X5")
    assert circuits.get_unaddressed_measurements(out_of_range_pauli) == [0]

    # a record that no earlier measurement produced is an error, whether it is before the first
    # measurement, where it would wrap around to a later measurement or find none, or is rec[-0]
    for text in (
        "M 0\nDETECTOR rec[-2]",
        "OBSERVABLE_INCLUDE(0) rec[-1]",
        "M 0\nDETECTOR rec[-0]\nM 0",
    ):
        with pytest.raises(ValueError, match="no earlier measurement"):
            circuits.get_unaddressed_measurements(stim.Circuit(text))
