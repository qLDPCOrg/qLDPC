# SPDX-License-Identifier: Apache-2.0

"""Tests for propagation tables, against stim simulations and independent Pauli propagation."""

from __future__ import annotations

import collections
import dataclasses
import functools
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc._binary import pack_bits
from qldpc.experimental.circuits import transforms
from qldpc.experimental.circuits._circuit_errors import get_circuit_errors
from qldpc.experimental.circuits.non_clifford import (
    CircuitErrorPropagationTable,
    get_circuit_error_propagation_table,
)
from qldpc.experimental.circuits.non_clifford.conftest import (
    get_noisy_steane_t_state_preparation,
    get_random_noisy_circuit,
)
from qldpc.experimental.conftest import (
    apply_pauli,
    apply_rotation,
    get_circuit_state,
    get_rotation_axes,
    has_t_tag,
)
from qldpc.experimental.objects import RotatedPauliString
from qldpc.experimental.objects import _packed_paulis as packed
from qldpc.experimental.objects.conftest import equal_up_to_phase

####################################################################################################
# tests


def test_worked_example() -> None:
    """Check by hand an X circuit error before two T gates and a Z circuit error between them.

    The second T gate has a labeled tag.  The table's arrays are also read-only, and none of them is
    a view of another array.
    """
    circuit = stim.Circuit("""
        H 0
        X_ERROR(0.125) 0
        S[T] 0
        H 0
        Z_ERROR(0.25) 0
        S[T:a] 0
    """)
    table = get_circuit_error_propagation_table(circuit)
    # The skeleton after the first circuit error is H, so the X circuit error becomes Z, which
    # anticommutes with the end-frame axis X of the first T gate.  The Z circuit error also
    # anticommutes with that axis, but comes after the first T gate, so its signature drops the bit.
    assert table.end_frame_t_axes == (stim.PauliString("X"), stim.PauliString("Z"))
    assert table.skeleton_stabilizers == (stim.PauliString("Z"),)
    assert table.column_labels == ["T0", "T1", "S0"]
    np.testing.assert_array_equal(table.error_bits, [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(table.t_gate_bits, [[0, 1, 1], [1, 0, 0]])
    assert str(table) == "error(0.125) T0\nerror(0.25)"
    # The X circuit error acts on |+>, so its output signature is 0, though its row is not.  The Z
    # circuit error keeps the bit of the earlier T gate T0.  The end-frame axes X and Z anticommute,
    # so the commuting-axis factorization does not apply, but the claim about output signatures
    # still does.
    np.testing.assert_array_equal(table.output_signature_bits, [[0, 0, 0], [1, 0, 0]])
    fields = [field for field in dataclasses.fields(table) if not field.name.startswith("_")]
    arrays = [getattr(table, field.name) for field in fields]
    arrays += [table.error_bits, table.t_gate_bits, table.output_signature_bits]
    for array in arrays:
        if isinstance(array, np.ndarray):
            assert array.flags.owndata
            with pytest.raises(ValueError, match="read-only"):
                array[...] = 0


def test_columns_of_detectors_and_observables() -> None:
    """Detector and observable columns come before stabilizer columns.

    A record that a detector includes twice cancels, and the records of several instructions that
    include the same observable add up.  Rewriting merges the untagged instructions that include an
    observable, so one of the two instructions here has a tag, which keeps them separate.
    """
    circuit = stim.Circuit("""
        X_ERROR(0.5) 0
        X_ERROR(0.25) 1
        X_ERROR(0.125) 2
        M 0 1 2
        DETECTOR rec[-3] rec[-2] rec[-2]
        OBSERVABLE_INCLUDE[a](0) rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    table = get_circuit_error_propagation_table(circuit)
    # rewriting keeps all qubits of this circuit, so the table's circuit does not start with an I
    assert table.circuit == transforms.to_deferred_measurement_form(circuit)
    assert table.column_labels == ["D0", "L0", "S0", "S1", "S2"]
    assert str(table) == "error(0.5) D0 S0\nerror(0.25) L0 S1\nerror(0.125) L0 S2"


def test_circuit_errors() -> None:
    """The table records the location, channel, probability, and Pauli string of circuit errors.

    The last channel, whose product is the identity, has a source but no circuit errors.
    """
    table = get_circuit_error_propagation_table(
        stim.Circuit("""
            E(0.1) Z1 Y0 Y1
            I_ERROR(0.2) 0
            PAULI_CHANNEL_1(0, 0.3, 0) 0 1
            E(0.1) X0 X0
        """)
    )
    instructions = table.circuit.flattened()
    assert [instructions[location].name for location in table.error_locations] == [
        "E",
        "PAULI_CHANNEL_1",
        "PAULI_CHANNEL_1",
    ]
    np.testing.assert_array_equal(table.error_channels, [0, 1, 2])
    assert table.channel_sources == (((0,), 0), ((2,), 0), ((2,), 1), ((3,), 0))
    np.testing.assert_array_equal(table.error_probabilities, [0.1, 0.3, 0.3])
    paulis = [table.get_error_pauli(index) for index in range(table.num_circuit_errors)]
    assert paulis == [stim.PauliString("YX"), stim.PauliString("Y_"), stim.PauliString("_Y")]
    assert table.get_error_pauli(-1) == paulis[-1]
    with pytest.raises(IndexError):
        table.get_error_pauli(table.num_circuit_errors)


def test_channel_sources_against_stim() -> None:
    """Compare the sources of detector-flipping errors with Stim's explanations.

    The first channel has no circuit errors, a reset erases the first target group of the second
    noise instruction, and the readout errors of ``MR`` move after both noise instructions of both
    iterations of the ``REPEAT`` block.
    """
    circuit = stim.Circuit("""
        X_ERROR(0) 2
        X_ERROR(0.1) 1 0
        R 1
        REPEAT 2 {
            DEPOLARIZE1(0.1) 0 2
            CX 0 1 2 1
            X_ERROR(0.1) 1
            MR(0.05) 1
            DETECTOR rec[-1]
        }
        M(0.02) 0 2
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    table = get_circuit_error_propagation_table(circuit)
    assert "channel_sources" not in repr(table)

    # the detectors, source, and effect of each circuit error that stim explains: a flip of a
    # record, or a Pauli string on the input qubits.  Stim gives the flat index of the first target
    # of a group, which is the index of the group here, since each group of the noise and
    # measurements that stim explains has one target.
    expected = []
    for explained in circuit.explain_detector_error_model_errors(
        reduce_to_one_representative_error=False
    ):
        detectors = tuple(term.dem_target.val for term in explained.dem_error_terms)
        for location in explained.circuit_error_locations:
            frames = location.stack_frames
            path = (frames[0].instruction_offset,) + tuple(
                index
                for frame in frames[1:]
                for index in (frame.iteration_index, frame.instruction_offset)
            )
            if location.flipped_measurement is not None:
                effect = "flip"
            else:
                pauli = stim.PauliString(circuit.num_qubits)
                for target in location.flipped_pauli_product:
                    pauli[target.gate_target.value] = target.gate_target.pauli_type
                effect = str(pauli)
            group = location.instruction_targets.target_range_start
            expected.append((detectors, path, group, effect))

    # Collect the same tuples from the table.  Use Stim's record flips to identify measurement
    # paths.
    measurements = {path for _, path, _, effect in expected if effect == "flip"}
    found = []
    for index, channel in enumerate(table.error_channels):
        detectors = tuple(np.flatnonzero(table.error_bits[index, : table.num_detectors]).tolist())
        if detectors:
            path, group = table.channel_sources[channel]
            if path in measurements:
                effect = "flip"
            else:
                effect = str(table.get_error_pauli(index)[: circuit.num_qubits])
            found.append((detectors, path, group, effect))
    assert collections.Counter(found) == collections.Counter(expected)


def test_clifford_circuit_against_stim_simulation() -> None:
    """Without T gates, the bits of circuit errors are their flips in a stim simulation."""
    noise = {
        "after_clifford_depolarization": 0.01,
        "before_measure_flip_probability": 0.02,
        "after_reset_flip_probability": 0.03,
    }
    # more than 64 qubits and columns, which take several words
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=1, **noise)
    table = get_circuit_error_propagation_table(circuit)
    assert table.num_t_gates == 0
    np.testing.assert_array_equal(table.error_bits, _simulate_errors(table))


def test_paulis_at_word_boundary() -> None:
    """On either side of a word boundary, Hadamards swap X and Z errors and stabilizers."""
    circuit = stim.Circuit("X_ERROR(0.1) 63 64\nZ_ERROR(0.1) 63 64\nH 63 64")
    table = get_circuit_error_propagation_table(circuit)
    assert table.num_circuit_errors == 4
    _check_against_propagation(table)


def test_random_clifford_t_circuits(rng: np.random.Generator) -> None:
    """On random circuits, the table agrees with independent propagation and with stim.

    The checks cover bits, Pauli strings, the operators that circuit errors leave at the end,
    discarded qubits, and merged circuit errors.
    """
    for num_qubits in (1, 3):
        for _ in range(3):
            circuit = get_random_noisy_circuit(rng, num_qubits, 12)
            table = get_circuit_error_propagation_table(circuit)
            _check_against_propagation(table)
            _check_end_operators(table, rng)
            _check_discarded_qubits(circuit, table)
            _check_merging(table, rng)
            np.testing.assert_array_equal(
                table.error_bits[:, table.num_t_gates :], _simulate_errors(table)
            )
    # Pauli rotations about axes on more than 64 qubits, which take several words
    prefix = stim.Circuit("H 65\nDEPOLARIZE1(0.01) 64 65 66\nSPP X0*Z65*Y66\nS[T] 66 65")
    _check_against_propagation(
        get_circuit_error_propagation_table(prefix + get_random_noisy_circuit(rng, 67, 6))
    )
    # more columns than 64, on fewer qubits, so the columns take more words than the qubits
    layer = "S[T] 0\nH 0\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\n"
    _check_against_propagation(get_circuit_error_propagation_table(stim.Circuit(layer * 70)))


def test_discarded_qubits() -> None:
    """Resets erase the noise on their qubits just before them, and some resets discard a qubit.

    Only a reset of a qubit that something other than erased noise has acted on discards a qubit.
    """
    circuit = stim.Circuit("""
        X_ERROR(0.125) 0
        Z_ERROR(0.5) 0
        R 0
        H 0 1
        Z_ERROR(0.25) 1
        R 0
    """)
    table = get_circuit_error_propagation_table(circuit)
    # the first reset erases both errors before it, so it discards nothing, and the second one
    # discards the previous state of qubit 0, on qubit 2
    assert table.num_circuit_errors == 1
    assert table.discarded_qubits == (2,)
    _check_discarded_qubits(circuit, table)


def test_idle_input_qubits() -> None:
    """The table's circuit keeps input qubits that rewriting drops, by starting with an I gate.

    Rewriting drops the last qubits of the input when it adds no qubits and only annotations, ``R``
    resets, and noise that those resets erase act on them.
    """
    circuits = [
        stim.Circuit("R 0 1 2\nH 0\nDEPOLARIZE1(0.1) 0\nCX 0 1\nS[T] 1\nM 0\nDETECTOR rec[-1]"),
        stim.Circuit("H 0\nX_ERROR(0.1) 2\nR 2\nS[T] 0"),
    ]
    for circuit in circuits:
        table = get_circuit_error_propagation_table(circuit)
        padding = stim.Circuit(f"I {circuit.num_qubits - 1}")
        assert table.circuit == padding + transforms.to_deferred_measurement_form(circuit)
        _check_against_propagation(table)


def test_steane_t_state_preparation(rng: np.random.Generator) -> None:
    """On a |T>-state preparation, bits match stim, and faults factor through their flip sets."""
    circuit = get_noisy_steane_t_state_preparation()
    _check_deterministic_measurements(circuit)
    table = get_circuit_error_propagation_table(circuit)
    assert table.num_t_gates == 15
    # 27 pairs of qubits with DEPOLARIZE2, and 5 readouts
    assert table.num_circuit_errors == 27 * 15 + 5
    _check_against_propagation(table)
    _check_end_operators(table, rng)
    _check_fault_operators(table, rng)
    assert table.discarded_qubits == ()
    assert table.column_labels[13:18] == ["T13", "T14", "D0", "L0", "S0"]
    representatives, _ = _check_merged_classes(table)
    assert len(representatives) < table.num_circuit_errors
    np.testing.assert_array_equal(table.error_bits[:, table.num_t_gates :], _simulate_errors(table))


def test_merging(rng: np.random.Generator) -> None:
    """Circuit errors merge only if both their rows and their signatures are equal.

    * The ``X`` errors on qubit 0 before and after the T gate have equal rows but different
      signatures, so they do not merge, and they leave different states.
    * The ``X`` error after the T gate has the all-zero signature of the ``Z`` errors on qubit 1,
      but a different row, so it does not merge with them.
    * The ``Z`` errors on qubit 1 act trivially, and merge.
    * On each of qubits 2 and 3, after ``H``, the ``Z`` and ``Y`` errors both anticommute with the
      stabilizer ``X_q``, and only ``Y`` anticommutes with the measured ``Z_q``.  So the
      errors on qubit 2 differ only in their bits with the detector, and those on qubit 3 only in
      their bits with the observable, and neither pair merges.
    """
    circuit = stim.Circuit("""
        H 0 2 3
        X_ERROR(0.1) 0
        S[T] 0
        X_ERROR(0.1) 0
        Z_ERROR(0.1) 1
        Z_ERROR(0.2) 1
        Z_ERROR(0.1) 2 3
        Y_ERROR(0.1) 2 3
        M 2 3
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    table = get_circuit_error_propagation_table(circuit)
    representatives, classes = table.get_merged_circuit_errors()
    np.testing.assert_array_equal(representatives, [0, 1, 2, 4, 5, 6, 7])
    np.testing.assert_array_equal(classes, [0, 1, 2, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(table.error_bits[0], table.error_bits[1])
    # the printout keeps one line for each circuit error, even where lines repeat
    assert str(table).splitlines()[:4] == [
        "error(0.1) T0",
        "error(0.1)",
        "error(0.1)",
        "error(0.2)",
    ]
    _check_merging(table, rng)

    # the oracle that _check_merging uses tells apart the X errors, which leave different states,
    # and the X error after the T gate changes the output
    get_state = _get_fault_state_getter(table)
    assert not equal_up_to_phase(get_state([0]), get_state([1]))
    assert not equal_up_to_phase(get_state([1]), get_state([]))


def test_packed_signatures() -> None:
    """Split equal rows at T gates on either side of a word boundary, ignoring padding."""
    circuit = stim.Circuit("H 0 2 3 4\nX_ERROR(0.1) 0 1 0 2 3\n" + "S[T] 0\n" * 63)
    circuit += stim.Circuit("X_ERROR(0.1) 0\nS[T] 0\nX_ERROR(0.1) 0")
    circuit += stim.Circuit("SPP[T] Z0*Z4\nX_ERROR(0.1) 0 4")
    circuit += stim.Circuit("M 2 3\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    table = get_circuit_error_propagation_table(circuit)
    rows = table.packed_error_bits.copy()
    rows[0, -1] |= np.uint64(1 << 63)
    rows.flags.writeable = False
    table = dataclasses.replace(table, packed_error_bits=rows)

    # The first and third errors differ only in padding.  Errors on 1, 2, and 3 have only an S,
    # D, or L bit, respectively.  X4 anticommutes only with the axis of the final rotation.
    first, _ = _check_merged_classes(table)
    np.testing.assert_array_equal(np.flatnonzero(table.output_signature_bits[-1]), [64])
    np.testing.assert_array_equal(table._nonzero_outputs(first), [0, 1, 0, 0, 1, 1, 1, 1])
    flips = pack_bits(_get_flip_sets(table).astype(np.uint8))
    np.testing.assert_array_equal(table._packed_flip_sets(), flips)

    empty = get_circuit_error_propagation_table(stim.Circuit())
    _check_merged_classes(empty)


def test_output_signatures(rng: np.random.Generator) -> None:
    """Sets of circuit errors whose output signatures have equal sums leave the same state.

    The random comparisons include:

    * the Steane preparation, whose end-frame axes commute;
    * a circuit whose end-frame axes do not commute;
    * a random circuit, which may have mid-circuit measurements, resets, and T gates about
      multi-qubit axes.

    Compare random faults with others that have the same signature sum.  Fixed examples show that
    the state comparison can detect a difference and that the converse of the claim fails.
    """
    circuits = [
        get_noisy_steane_t_state_preparation(),
        stim.Circuit("""
            H 0 1
            DEPOLARIZE1(0.1) 0 1
            S[T] 0
            CX 0 1
            DEPOLARIZE1(0.1) 0 1
            H 0
            S[T] 0 1
            DEPOLARIZE2(0.1) 0 1
        """),
        get_random_noisy_circuit(rng, 3, 12),
    ]
    tables = [get_circuit_error_propagation_table(circuit) for circuit in circuits]
    # the end-frame axes of the second circuit do not all commute
    assert tables[1].t_gate_bits[:, : tables[1].num_t_gates].any()
    for table in tables:
        _check_output_signatures(table, rng)

    # Two independent X errors and a single correlated error both produce |11>.  Without a fault,
    # the state is |00>.
    table = get_circuit_error_propagation_table(stim.Circuit("X_ERROR(0.1) 0 1\nE(0.1) X0 X1"))
    _check_output_signatures(table, rng)
    first, second, joint = table.output_signature_bits
    np.testing.assert_array_equal(first ^ second, joint)
    get_state = _get_fault_state_getter(table)
    assert equal_up_to_phase(get_state([0, 1]), get_state([2]))
    assert not equal_up_to_phase(get_state([2]), get_state([]))

    # on |0>, X errors before and after a T gate about Z both leave |1>, up to phase
    table = get_circuit_error_propagation_table(
        stim.Circuit("X_ERROR(0.1) 0\nS[T] 0\nX_ERROR(0.1) 0")
    )
    np.testing.assert_array_equal(table.output_signature_bits, [[0, 1], [1, 1]])
    get_state = _get_fault_state_getter(table)
    assert equal_up_to_phase(get_state([0]), np.array([0, 1]))
    assert equal_up_to_phase(get_state([1]), np.array([0, 1]))

    # a circuit with no qubits has no T or S columns, so its output signatures have no columns,
    # though its table has a detector column
    empty = get_circuit_error_propagation_table(stim.Circuit("DETECTOR"))
    assert empty.output_signature_bits.shape == (0, 0)


def test_invalid_records() -> None:
    """Observables must be parities of measurement records, and records must follow measurements."""
    with pytest.raises(ValueError, match="qubit targets"):
        get_circuit_error_propagation_table(stim.Circuit("H 0\nOBSERVABLE_INCLUDE(0) X0"))
    for text in ("DETECTOR rec[-0]\nM 0", "M 0\nOBSERVABLE_INCLUDE(0) rec[-2]"):
        with pytest.raises(ValueError, match="no earlier measurement"):
            get_circuit_error_propagation_table(stim.Circuit(text))


####################################################################################################
# independent oracles


def _check_against_propagation(table: CircuitErrorPropagationTable) -> None:
    """Check the table against Pauli strings propagated by stim through suffixes of the skeleton.

    It checks the packed and unpacked bits, the end-frame axes and their locations, the stabilizers,
    the skeleton Pauli strings, and the numbers of earlier T gates.  The circuit errors themselves
    are checked against the enumeration of ``_circuit_errors``, which its tests check against stim's
    detector error models.
    """
    # the circuit errors and T gates match their enumerations
    circuit = table.circuit
    num_qubits = circuit.num_qubits
    errors = get_circuit_errors(circuit)
    assert table.error_locations.tolist() == [error.location for error in errors]
    assert table.error_channels.tolist() == [error.channel for error in errors]
    assert table.error_probabilities.tolist() == [error.probability for error in errors]
    for index, error in enumerate(errors):
        expected = stim.PauliString(num_qubits)
        for qubit, letter in zip(error.qubits, error.letters):
            expected[qubit] = letter
        assert table.get_error_pauli(index) == expected
    get_suffix = functools.cache(functools.partial(_get_suffix, circuit, t_gates=False))
    t_gates = _get_t_gates(circuit)
    assert table.t_locations.tolist() == [location for location, _ in t_gates]

    # the columns, from Pauli strings propagated by stim
    end_frame_axes = [axis.after(get_suffix(location)) for location, axis in t_gates]
    assert table.end_frame_t_axes == tuple(end_frame_axes)
    stabilizers = _get_skeleton_stabilizers(circuit)
    assert table.skeleton_stabilizers == tuple(stabilizers)
    detectors, observables = _get_detectors_and_observables(circuit)
    columns = [*end_frame_axes, *detectors, *observables, *stabilizers]
    assert table.num_columns == len(columns)

    def get_bits(pauli: stim.PauliString) -> list[bool]:
        """The commutation bits of a Pauli string with the columns."""
        return [not pauli.commutes(column) for column in columns]

    # the bits of the T gates and circuit errors, packed and unpacked, and skeleton Pauli strings
    t_gate_bits = np.array([get_bits(axis) for axis in end_frame_axes], dtype=bool)
    t_gate_bits = t_gate_bits.reshape(table.num_t_gates, len(columns))
    np.testing.assert_array_equal(table.t_gate_bits, t_gate_bits)
    np.testing.assert_array_equal(table.packed_t_gate_bits, pack_bits(t_gate_bits.astype(np.uint8)))
    error_bits = np.zeros((table.num_circuit_errors, len(columns)), dtype=np.uint8)
    skeleton_xs, skeleton_zs = np.zeros((2, table.num_circuit_errors, num_qubits), dtype=np.uint8)
    for index, location in enumerate(table.error_locations.tolist()):
        pauli = table.get_error_pauli(index).after(get_suffix(location))
        error_bits[index] = get_bits(pauli)
        np.testing.assert_array_equal(table.error_bits[index], error_bits[index])
        skeleton_xs[index], skeleton_zs[index] = pauli.to_numpy()
        num_t_gates_before = sum(t_location < location for t_location, _ in t_gates)
        assert table.num_t_gates_before[index] == num_t_gates_before
    np.testing.assert_array_equal(table.packed_error_bits, pack_bits(error_bits))
    np.testing.assert_array_equal(
        table.packed_skeleton_paulis,
        np.concatenate([pack_bits(skeleton_xs), pack_bits(skeleton_zs)], axis=1),
    )


def _check_discarded_qubits(circuit: stim.Circuit, table: CircuitErrorPropagationTable) -> None:
    """Check that the discarded qubits are the fresh qubits that hold the states of reset qubits.

    ``transforms.defer_resets`` gives these fresh qubits the indices after those of the circuit, and
    the later passes add qubits after them.  Nothing acts on them after the ``SWAP`` that moves a
    state onto them, and they are never measured.
    """
    num_qubits = circuit.num_qubits
    discarded = tuple(range(num_qubits, transforms.defer_resets(circuit).num_qubits))
    assert table.discarded_qubits == discarded
    for qubit in discarded:
        uses = [
            instruction.name
            for instruction in table.circuit
            if qubit in [target.value for target in instruction.targets_copy()]
        ]
        assert uses[-1] == "SWAP" and "M" not in uses


def _check_end_operators(table: CircuitErrorPropagationTable, rng: np.random.Generator) -> None:
    """Check the operators of circuit errors pushed through the skeleton and later T gates.

    A circuit error ``E`` at location ``t`` propagates through the unitary ``U_{>t}`` of the rest of
    the noiseless circuit to ``W_{>t} P W_{>t}†``, where ``P = D_{>t} E D_{>t}†`` and ``W_{>t}``
    applies the π/4 rotations about the end-frame axes of the later T gates, in order.  Operators
    whose forms differ are compared by their action on a random state: with probability one, the two
    images are proportional only if the operators are equal up to a phase.
    """

    @functools.cache
    def get_suffixes(location: int, num_t_gates_before: int) -> tuple[stim.Circuit, stim.Circuit]:
        """The skeleton suffix and the end-frame rotations after a location."""
        rotations = stim.Circuit()
        for axis in table.end_frame_t_axes[num_t_gates_before:]:
            name = "SPP" if axis.sign == 1 else "SPP_DAG"
            rotations.append(name, stim.target_combined_paulis(axis * axis.sign), tag="T")
        return _get_suffix(table.circuit, location, t_gates=False), rotations

    num_qubits = table.circuit.num_qubits
    state = rng.normal(size=2**num_qubits) + 1j * rng.normal(size=2**num_qubits)
    for index, (location, num_t_gates_before) in enumerate(
        zip(table.error_locations, table.num_t_gates_before)
    ):
        skeleton_suffix, rotations = get_suffixes(int(location), int(num_t_gates_before))
        pauli = table.get_error_pauli(index)
        expected = _get_end_operator(table, index)
        result = RotatedPauliString(pauli.after(skeleton_suffix)).after(rotations)
        # non-Clifford operators need not have equal forms
        assert result == expected or equal_up_to_phase(
            _apply_operator(state, result), _apply_operator(state, expected)
        )


def _check_fault_operators(table: CircuitErrorPropagationTable, rng: np.random.Generator) -> None:
    """Check that the operators of faults factor through skeleton Pauli strings and flip sets.

    With commuting end-frame axes, a fault leaves ``V_F ∝ P_F · ∏_{l ∈ L_F} R_{π/2}(-a_l)``, where
    ``P_F`` is the product of the skeleton Pauli strings ``P`` of its circuit errors and ``L_F`` is
    the symmetric difference of their flip sets.  The flip set of a circuit error holds the later T
    gates whose bits with it are 1.  The faults have their circuit errors from distinct channels.
    Some are random, and the others start with two circuit errors whose flip sets overlap, so that
    π/2 rotations about the shared axes cancel.
    """
    circuit = table.circuit
    num_qubits = circuit.num_qubits
    axes = table.end_frame_t_axes
    assert all(first.commutes(second) for first in axes for second in axes)

    def get_random_errors(size: int, used_channels: list[int]) -> list[int]:
        """The indices of circuit errors from distinct random channels outside used_channels."""
        channels = np.setdiff1d(table.error_channels, used_channels)
        return [
            int(rng.choice(np.flatnonzero(table.error_channels == channel)))
            for channel in rng.choice(channels, size=size, replace=False)
        ]

    # random faults, then faults that start with two circuit errors, from distinct channels, whose
    # flip sets overlap
    faults = [get_random_errors(size, []) for size in (1, 2, 3, 4)]
    flip_sets = _get_flip_sets(table)
    overlaps = (flip_sets.astype(np.int64) @ flip_sets.T.astype(np.int64)) > 0
    partners = overlaps & (table.error_channels[:, None] != table.error_channels[None, :])
    for size in (2, 3, 4):
        first = int(rng.choice(np.flatnonzero(partners.any(axis=1))))
        second = int(rng.choice(np.flatnonzero(partners[first])))
        used_channels = [table.error_channels[first], table.error_channels[second]]
        faults.append([first, second] + get_random_errors(size - 2, used_channels))

    # compare the operator of each fault with its factorization
    for indices in faults:
        operator = RotatedPauliString(stim.PauliString(num_qubits))
        pauli = stim.PauliString(num_qubits)
        flips = np.zeros(table.num_t_gates, dtype=bool)
        for index in sorted(indices, key=lambda index: table.error_locations[index]):
            operator = _get_end_operator(table, index) * operator
            pauli *= packed.to_stim(table.packed_skeleton_paulis[index], 0, num_qubits)
            flips ^= flip_sets[index]
        rotations = [-axes[flip] for flip in np.flatnonzero(flips)]
        expected = RotatedPauliString(pauli) * RotatedPauliString.from_rotations(
            stim.PauliString(num_qubits), s_axes=rotations
        )
        assert operator == expected


def _get_fault_state_getter(
    table: CircuitErrorPropagationTable,
) -> Callable[[list[int]], npt.NDArray[np.complex128]]:
    """A function that gives the dense state that a set of circuit errors leaves.

    The state is that of the noiseless circuit, to which the operators that the circuit errors leave
    at the end are applied in time order.
    """
    state = get_circuit_state(
        _get_suffix(table.circuit, -1, t_gates=True), table.circuit.num_qubits
    )
    get_operator = functools.cache(functools.partial(_get_end_operator, table))

    def get_state(indices: list[int]) -> npt.NDArray[np.complex128]:
        result = state
        for index in sorted(indices, key=lambda index: table.error_locations[index]):
            result = _apply_operator(result, get_operator(index))
        return result

    return get_state


def _check_merging(table: CircuitErrorPropagationTable, rng: np.random.Generator) -> None:
    """Check the merged classes, their output signatures, and the states of their members.

    It checks the classes with ``_check_merged_classes``, and that the circuit errors of each class
    have equal output signatures.  The oracle for the states is ``_get_fault_state_getter``.  Merged
    circuit errors are compared alone, and then with each of up to two random circuit errors from
    other channels added to both, so that each compared set is a fault.  Two merged circuit errors
    from distinct channels, together, leave the noiseless output unchanged.
    """
    get_state = _get_fault_state_getter(table)
    state = get_state([])

    representatives, classes = _check_merged_classes(table)
    signatures = table.output_signature_bits
    np.testing.assert_array_equal(signatures, signatures[representatives[classes]])
    for label, first in enumerate(representatives):
        for other in np.flatnonzero(classes == label)[1:]:
            assert equal_up_to_phase(get_state([first]), get_state([other]))
            if table.error_channels[first] != table.error_channels[other]:
                assert equal_up_to_phase(get_state([first, other]), state)
            used_channels = table.error_channels[[first, other]]
            extras = np.flatnonzero(~np.isin(table.error_channels, used_channels))
            for extra in rng.choice(extras, size=min(2, len(extras)), replace=False):
                assert equal_up_to_phase(get_state([first, extra]), get_state([other, extra]))


def _check_merged_classes(
    table: CircuitErrorPropagationTable,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Check that merged classes are the sets of circuit errors with equal rows and flip sets.

    Circuit errors with equal rows have equal signatures exactly if they have equal flip sets.  The
    classes must be numbered in the order of their first circuit errors.

    Returns:
        The classes, as ``get_merged_circuit_errors`` returns them.
    """
    flip_sets = _get_flip_sets(table)
    first_indices: dict[tuple[bytes, bytes], int] = {}
    keys = [(row.tobytes(), flips.tobytes()) for row, flips in zip(table.error_bits, flip_sets)]
    for index, key in enumerate(keys):
        first_indices.setdefault(key, index)
    expected_representatives = sorted(first_indices.values())
    labels = {first: label for label, first in enumerate(expected_representatives)}
    representatives, classes = table.get_merged_circuit_errors()
    assert representatives.tolist() == expected_representatives
    assert classes.tolist() == [labels[first_indices[key]] for key in keys]
    return representatives, classes


def _check_output_signatures(table: CircuitErrorPropagationTable, rng: np.random.Generator) -> None:
    """Compare the states of faults with equal sums of output signatures.

    The faults are random faults and, for each of them, faults built from it that add a circuit
    error of output signature 0, replace its first circuit error by another of equal output
    signature, or replace its first two circuit errors by one whose output signature is their sum.
    """
    signatures = table.output_signature_bits
    assert signatures.shape == (
        table.num_circuit_errors,
        table.num_t_gates + table.circuit.num_qubits,
    )
    get_state = _get_fault_state_getter(table)

    def get_free(fault: list[int]) -> npt.NDArray[np.bool_]:
        """Whether each circuit error is on a channel other than those of the fault."""
        return ~np.isin(table.error_channels, table.error_channels[fault])

    def get_sum(fault: list[int]) -> bytes:
        """The sum modulo 2 of the output signatures of the circuit errors of a fault."""
        return np.bitwise_xor.reduce(signatures[fault], axis=0).tobytes()

    # A fault can contain at most one circuit error per channel.
    faults = []
    available = np.unique(table.error_channels)
    for size in range(1, min(4, len(available)) + 1):
        channels = rng.choice(available, size=size, replace=False)
        fault = [int(rng.choice(np.flatnonzero(table.error_channels == c))) for c in channels]
        faults.append(fault)
        # add a circuit error of output signature 0
        zero = ~signatures.any(axis=1) & get_free(fault)
        faults += [[*fault, int(extra)] for extra in rng.permutation(np.flatnonzero(zero))[:2]]
        # replace the first circuit error by another of equal output signature, possibly on its
        # channel
        equal = (signatures == signatures[fault[0]]).all(axis=1) & get_free(fault[1:])
        equal[fault[0]] = False
        others = rng.permutation(np.flatnonzero(equal))[:2]
        faults += [[int(other), *fault[1:]] for other in others]
        # replace the first two circuit errors by one whose output signature is their sum
        if size > 1:
            target = signatures[fault[0]] ^ signatures[fault[1]]
            summed = (signatures == target).all(axis=1) & get_free(fault[2:])
            others = rng.permutation(np.flatnonzero(summed))[:2]
            faults += [[int(other), *fault[2:]] for other in others]

    # Faults with equal sums leave the same state.
    groups: dict[bytes, list[list[int]]] = {}
    for fault in faults:
        groups.setdefault(get_sum(fault), []).append(fault)
    for group in groups.values():
        for fault in group[1:]:
            assert equal_up_to_phase(get_state(fault), get_state(group[0]))


def _simulate_errors(table: CircuitErrorPropagationTable) -> npt.NDArray[np.bool_]:
    """The flips of detectors, observables, and skeleton stabilizers by circuit errors, from stim.

    Each circuit error is injected into its own shot of stim's Pauli frame simulator, which runs
    the Clifford skeleton of the circuit, then noiseless measurements of the stabilizers of the
    skeleton's output, each with a detector, and then the measurements of the circuit.  With
    stabilizer randomization disabled, a measurement flips exactly if the skeleton Pauli string of
    the circuit error anticommutes with the measured Pauli product, so detector flips are detection
    events if the detectors are deterministic.
    """
    circuit = table.circuit
    num_qubits = circuit.num_qubits
    simulator = stim.FlipSimulator(
        batch_size=table.num_circuit_errors,
        num_qubits=num_qubits,
        disable_stabilizer_randomization=True,
    )
    paulis = np.array(
        [table.get_error_pauli(index).to_numpy() for index in range(table.num_circuit_errors)]
    ).reshape(-1, 2, num_qubits)
    locations = table.error_locations

    # run the skeleton, injecting each circuit error into its shot at its location, and collect the
    # measurements and annotations, which run after the stabilizer measurements
    measurements = stim.Circuit()
    for location, instruction in enumerate(circuit):
        data = stim.gate_data(instruction.name)
        if data.is_unitary:
            if not has_t_tag(instruction):
                simulator.do(instruction)
        elif data.produces_measurements or not data.is_noisy_gate:
            measurements.append(instruction)
        for letter, bits in zip("XZ", paulis.transpose(1, 0, 2)):
            simulator.broadcast_pauli_errors(
                pauli=letter, mask=(bits & (locations == location)[:, None]).T
            )

    # measure the skeleton stabilizers, each with a detector, then the circuit's measurements
    for stabilizer in _get_skeleton_stabilizers(circuit):
        product = stim.target_combined_paulis(stabilizer * stabilizer.sign)
        simulator.do(stim.CircuitInstruction("MPP", product))
        simulator.do(stim.CircuitInstruction("DETECTOR", [stim.target_rec(-1)]))
    simulator.do(measurements)
    detectors = simulator.get_detector_flips()
    events = [detectors[num_qubits:], simulator.get_observable_flips(), detectors[:num_qubits]]
    return np.concatenate(events).T


####################################################################################################
# helpers


def _check_deterministic_measurements(circuit: stim.Circuit) -> None:
    """Check that the measurements of a noisy circuit are deterministic without noise.

    The circuit's measurements are at its end, of distinct qubits, in the bases of ``M``, ``MX``,
    and ``MY``, and the oracle is the dense state of its unitary part.
    """
    unitary = stim.Circuit()
    measured: list[stim.PauliString] = []
    for instruction in circuit.flattened():
        if stim.gate_data(instruction.name).is_unitary:
            unitary.append(instruction)
        elif instruction.name in ("M", "MX", "MY"):
            basis = instruction.name[1:] or "Z"
            measured.extend(
                stim.PauliString({target.value: basis}) for target in instruction.targets_copy()
            )
    state = get_circuit_state(unitary, circuit.num_qubits)
    for pauli in measured:
        assert abs(np.vdot(state, apply_pauli(state, pauli))) == pytest.approx(1, rel=0, abs=1e-12)


def _get_suffix(circuit: stim.Circuit, location: int, *, t_gates: bool) -> stim.Circuit:
    """The unitary gates of a flat circuit after a location, with or without its T gates.

    The location -1 gives the unitary gates of the whole circuit.
    """
    suffix = stim.Circuit()
    for instruction in circuit[location + 1 :]:
        if stim.gate_data(instruction.name).is_unitary and (t_gates or not has_t_tag(instruction)):
            suffix.append(instruction)
    return suffix


def _get_skeleton_stabilizers(circuit: stim.Circuit) -> list[stim.PauliString]:
    """The stabilizers ``D Z_q D†`` of the output of the Clifford skeleton ``D``, for each qubit."""
    skeleton = _get_suffix(circuit, -1, t_gates=False)
    skeleton.append("I", [circuit.num_qubits - 1])  # so that the tableau acts on all qubits
    tableau = skeleton.to_tableau()
    return [tableau.z_output(qubit) for qubit in range(circuit.num_qubits)]


def _get_flip_sets(table: CircuitErrorPropagationTable) -> npt.NDArray[np.bool_]:
    """The flip sets of the circuit errors: their bits with the T columns of later T gates."""
    later_t_gates = np.arange(table.num_t_gates) >= table.num_t_gates_before[:, None]
    return table.error_bits[:, : table.num_t_gates] & later_t_gates


def _get_end_operator(table: CircuitErrorPropagationTable, index: int) -> RotatedPauliString:
    """The operator that a circuit error leaves at the end of the circuit, propagated directly."""
    suffix = _get_suffix(table.circuit, int(table.error_locations[index]), t_gates=True)
    pauli = table.get_error_pauli(index)
    return RotatedPauliString(pauli, num_qubits=table.circuit.num_qubits).after(suffix)


def _apply_operator(
    state: npt.NDArray[np.complex128], operator: RotatedPauliString
) -> npt.NDArray[np.complex128]:
    """Apply an operator to a state vector: its core, then its π/2 rotations, then its π/4 ones."""
    state = apply_pauli(state, operator.core)
    for axes, angle in ((operator.s_axes, np.pi / 2), (operator.t_axes, np.pi / 4)):
        for axis in axes:
            state = apply_rotation(state, axis, angle)
    return state


def _get_t_gates(circuit: stim.Circuit) -> list[tuple[int, stim.PauliString]]:
    """The location and the signed axis, on all qubits, of each T gate of a flat circuit."""
    return [
        (location, axis * stim.PauliString(circuit.num_qubits))
        for location, instruction in enumerate(circuit)
        if has_t_tag(instruction)
        for axis in get_rotation_axes(instruction)
    ]


def _get_detectors_and_observables(
    circuit: stim.Circuit,
) -> tuple[list[stim.PauliString], list[stim.PauliString]]:
    """The detectors and observables of a circuit with terminal M measurements, as Z products."""
    measured_qubits: list[int] = []
    detectors = []
    observables = [stim.PauliString(circuit.num_qubits) for _ in range(circuit.num_observables)]
    for instruction in circuit:
        targets = instruction.targets_copy()
        if instruction.name == "M":
            measured_qubits.extend(target.value for target in targets)
            continue
        if instruction.name not in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            continue
        product = stim.PauliString(circuit.num_qubits)
        for target in targets:
            record = len(measured_qubits) + target.value
            product *= stim.PauliString({measured_qubits[record]: "Z"})
        if instruction.name == "DETECTOR":
            detectors.append(product)
        else:
            observables[int(instruction.gate_args_copy()[0])] *= product
    return detectors, observables
