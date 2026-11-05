# SPDX-License-Identifier: Apache-2.0

"""Tests for propagation tables, against stim simulations and independent Pauli propagation."""

from __future__ import annotations

import functools

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc.experimental.circuits import transforms
from qldpc.experimental.circuits.non_clifford import (
    CircuitErrorPropagationTable,
    circuit_error_propagation,
    get_circuit_error_propagation_table,
)
from qldpc.experimental.circuits.non_clifford.conftest import (
    get_noisy_steane_t_state_preparation,
    get_random_noisy_circuit,
)
from qldpc.experimental.conftest import get_circuit_state
from qldpc.experimental.objects import RotatedPauliString
from qldpc.experimental.objects import _packed_paulis as packed
from qldpc.experimental.objects.conftest import equal_up_to_phase, get_dense_matrix

_KERNELS = (
    "_propagate_forward",
    "_sweep_backward",
    "_read_off_packed",
    "_xor_row",
    "_undo_transvection",
    "_get_gate_qubits",
    "_undo_gate",
)


@pytest.fixture(params=["compiled", "python"])
def kernels(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the compiled kernels, or their Python versions for coverage."""
    if request.param == "python":
        for name in _KERNELS:
            monkeypatch.setattr(
                circuit_error_propagation, name, getattr(circuit_error_propagation, name).py_func
            )


####################################################################################################
# tests


def test_worked_example() -> None:
    """The example of an X circuit error that meets two T gates, worked out by hand."""
    circuit = stim.Circuit("""
        H 0
        X_ERROR(0.125) 0
        S[T] 0
        H 0
        Z_ERROR(0.25) 0
        S[T] 0
    """)
    table = get_circuit_error_propagation_table(circuit)
    # the skeleton after the first circuit error is H, so the X circuit error becomes Z, which
    # anticommutes with the end-frame axis X of the first T gate, and the Z circuit error meets only
    # the second T gate
    assert table.end_frame_t_axes == (stim.PauliString("X"), stim.PauliString("Z"))
    assert table.skeleton_stabilizers == (stim.PauliString("Z"),)
    assert table.column_labels == ["T0", "T1", "S0"]
    np.testing.assert_array_equal(table.error_bits, [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(table.t_gate_bits, [[0, 1, 1], [1, 0, 0]])
    assert str(table) == "error(0.125) T0\nerror(0.25)"
    for array in (table.packed_error_bits, table.packed_skeleton_paulis):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


def test_circuit_errors() -> None:
    """Rows hold the location, channel, probability, and Pauli string of each circuit error."""
    table = get_circuit_error_propagation_table(
        stim.Circuit("E(0.1) Z1 X0 Y1\nI_ERROR(0.2) 0\nPAULI_CHANNEL_1(0, 0.3, 0) 0 1")
    )
    instructions = table.circuit.flattened()
    assert [instructions[location].name for location in table.error_locations] == [
        "E",
        "PAULI_CHANNEL_1",
        "PAULI_CHANNEL_1",
    ]
    np.testing.assert_array_equal(table.error_channels, [0, 1, 2])
    np.testing.assert_array_equal(table.error_probabilities, [0.1, 0.3, 0.3])
    paulis = [table.get_error_pauli(index) for index in range(table.num_circuit_errors)]
    assert paulis == [stim.PauliString("XX"), stim.PauliString("Y_"), stim.PauliString("_Y")]
    for array in (table.error_locations, table.error_channels, table.error_probabilities):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


@pytest.mark.usefixtures("kernels")
def test_clifford_circuits_against_stim_simulation(rng: np.random.Generator) -> None:
    """Without T gates, each circuit error flips the detectors of its bits in the circuit."""
    noise = {
        "after_clifford_depolarization": 0.01,
        "before_measure_flip_probability": 0.02,
        "after_reset_flip_probability": 0.03,
    }
    circuits = [
        stim.Circuit.generated("repetition_code:memory", distance=3, rounds=2, **noise),
        # more than 64 qubits and columns, which take several words
        stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=1, **noise),
        _get_random_clifford_circuit(rng),
    ]
    for circuit in circuits:
        circuit.detector_error_model()  # raises if a detector or observable is not deterministic
        table = get_circuit_error_propagation_table(circuit)
        assert table.num_t_gates == 0
        np.testing.assert_array_equal(table.error_bits, _simulate_errors(table))


@pytest.mark.usefixtures("kernels")
def test_random_clifford_t_circuits(rng: np.random.Generator) -> None:
    """Bits, Pauli strings, and merged circuit errors agree with independent propagation."""
    for num_qubits in (1, 3):
        for _ in range(3):
            circuit = get_random_noisy_circuit(rng, num_qubits, 12)
            table = get_circuit_error_propagation_table(circuit)
            _check_against_propagation(table)
            _check_factorization(table)
            _check_discarded_qubits(circuit, table)
            _check_merging(table, rng)
    # Pauli rotations about axes on more than 64 qubits, which take several words
    prefix = stim.Circuit("H 65\nDEPOLARIZE1(0.01) 64 65 66\nSPP X0*Z65*Y66\nS[T] 66 65")
    _check_against_propagation(
        get_circuit_error_propagation_table(prefix + get_random_noisy_circuit(rng, 67, 6))
    )


def test_steane_t_state_preparation(rng: np.random.Generator) -> None:
    """On a |T>-state preparation, bits match stim, and faults factor through their flip sets."""
    table = get_circuit_error_propagation_table(get_noisy_steane_t_state_preparation())
    assert table.num_t_gates == 15
    # 27 pairs of qubits with DEPOLARIZE2, and 5 readouts
    assert table.num_circuit_errors == 27 * 15 + 5
    _check_against_propagation(table)
    _check_factorization(table)
    _check_fault_operators(table, rng)
    assert table.discarded_qubits == ()
    representatives, classes = table.get_merged_circuit_errors()
    assert len(representatives) < table.num_circuit_errors
    np.testing.assert_array_equal(classes[representatives], np.arange(len(representatives)))
    np.testing.assert_array_equal(table.error_bits[:, table.num_t_gates :], _simulate_errors(table))


def test_merging(rng: np.random.Generator) -> None:
    """Circuit errors merge only if both their rows and their signatures are equal.

    The ``X`` errors on qubit 0 before and after the T gate leave different states, but have equal
    rows, and the second has the signature of the ``Z`` errors on qubit 1, which act trivially and
    merge.
    """
    circuit = stim.Circuit("""
        H 0
        X_ERROR(0.1) 0
        S[T] 0
        X_ERROR(0.1) 0
        Z_ERROR(0.1) 1
        Z_ERROR(0.2) 1
    """)
    table = get_circuit_error_propagation_table(circuit)
    representatives, classes = table.get_merged_circuit_errors()
    np.testing.assert_array_equal(representatives, [0, 1, 2])
    np.testing.assert_array_equal(classes, [0, 1, 2, 2])
    _check_merging(table, rng)


def test_observables_with_qubit_targets_are_rejected() -> None:
    """Observables must be parities of measurement records, without qubit targets."""
    with pytest.raises(ValueError, match="qubit targets"):
        get_circuit_error_propagation_table(stim.Circuit("H 0\nOBSERVABLE_INCLUDE(0) X0"))


####################################################################################################
# independent oracles


def _check_against_propagation(table: CircuitErrorPropagationTable) -> None:
    """Check all bits against Pauli strings propagated by stim through suffixes of the skeleton."""
    circuit = table.circuit
    num_qubits = circuit.num_qubits
    get_suffix = functools.cache(functools.partial(_get_suffix, circuit, t_gates=False))
    t_gates = _get_t_gates(circuit)
    assert table.t_locations.tolist() == [location for location, _ in t_gates]
    assert table.t_axes == tuple(axis for _, axis in t_gates)

    end_frame_axes = [axis.after(get_suffix(location)) for location, axis in t_gates]
    assert table.end_frame_t_axes == tuple(end_frame_axes)
    skeleton = get_suffix(-1)
    skeleton.append("I", [num_qubits - 1])
    tableau = skeleton.to_tableau()
    stabilizers = [tableau.z_output(qubit) for qubit in range(num_qubits)]
    assert table.skeleton_stabilizers == tuple(stabilizers)
    detectors, observables = _get_detectors_and_observables(circuit)
    columns = [*end_frame_axes, *detectors, *observables, *stabilizers]
    assert table.num_columns == len(columns)

    def get_bits(pauli: stim.PauliString) -> list[bool]:
        return [not pauli.commutes(column) for column in columns]

    t_gate_bits = np.array([get_bits(axis) for axis in end_frame_axes], dtype=bool)
    np.testing.assert_array_equal(table.t_gate_bits, t_gate_bits.reshape(-1, len(columns)))
    xs, zs = packed.unpack(table.packed_skeleton_paulis, num_qubits)
    for index, location in enumerate(table.error_locations.tolist()):
        pauli = table.get_error_pauli(index).after(get_suffix(location))
        np.testing.assert_array_equal(table.error_bits[index], get_bits(pauli))
        np.testing.assert_array_equal([xs[index], zs[index]], pauli.to_numpy())
        num_t_before = sum(t_location < location for t_location, _ in t_gates)
        assert table.num_t_before[index] == num_t_before


def _check_discarded_qubits(circuit: stim.Circuit, table: CircuitErrorPropagationTable) -> None:
    """Check that the discarded qubits are the fresh qubits that hold the states of resets.

    ``transforms.defer_resets`` gives these fresh qubits the indices after those of the circuit,
    and the later passes add qubits after them.  Nothing acts on them after their swaps.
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
        assert set(uses[:-1]) <= {"H", "S"} and uses[-1] == "SWAP"  # preparation, then a swap


def _check_factorization(table: CircuitErrorPropagationTable) -> None:
    """Check the operators of circuit errors pushed through the skeleton and later T gates.

    A circuit error ``E`` at location ``t`` propagates through the unitary ``U_{>t}`` of the rest of
    the noiseless circuit to ``W_{>t} P W_{>t}†``, where ``P = D_{>t} E D_{>t}†`` and ``W_{>t}``
    applies the π/4 rotations about the end-frame axes of the later T gates, in order.
    """

    @functools.cache
    def get_suffixes(location: int, num_t_before: int) -> tuple[stim.Circuit, stim.Circuit]:
        """The skeleton suffix and the end-frame rotations after a location."""
        rotations = stim.Circuit()
        for axis in table.end_frame_t_axes[num_t_before:]:
            name = "SPP" if axis.sign == 1 else "SPP_DAG"
            rotations.append(name, stim.target_combined_paulis(axis * axis.sign), tag="T")
        return _get_suffix(table.circuit, location, t_gates=False), rotations

    num_qubits = table.circuit.num_qubits
    for index, (location, num_t_before) in enumerate(
        zip(table.error_locations, table.num_t_before)
    ):
        skeleton_suffix, rotations = get_suffixes(int(location), int(num_t_before))
        pauli = table.get_error_pauli(index)
        expected = _get_end_operator(table, index)
        result = RotatedPauliString(pauli.after(skeleton_suffix)).after(rotations)
        if result != expected:  # non-Clifford operators need not have equal forms
            assert equal_up_to_phase(
                get_dense_matrix(result, num_qubits), get_dense_matrix(expected, num_qubits)
            )


def _check_fault_operators(table: CircuitErrorPropagationTable, rng: np.random.Generator) -> None:
    """Check that the operators of faults factor through the propagated Paulis and flip sets.

    With commuting end-frame axes, a fault leaves ``V_F ∝ P_F · ∏_{l ∈ L_F} R_{π/2}(-a'_l)``, where
    ``P_F`` is the product of the propagated Pauli strings ``P`` of its circuit errors and ``L_F``
    is the symmetric difference of their flip sets, the later T gates whose bits are 1.
    """
    circuit = table.circuit
    num_qubits = circuit.num_qubits
    axes = table.end_frame_t_axes
    assert all(first.commutes(second) for first in axes for second in axes)

    for size in (1, 2, 3, 3, 4):
        indices = rng.choice(table.num_circuit_errors, size=size, replace=False)
        operator = RotatedPauliString(stim.PauliString(num_qubits))
        pauli = stim.PauliString(num_qubits)
        flips = np.zeros(table.num_t_gates, dtype=bool)
        for index in sorted(indices, key=lambda index: table.error_locations[index]):
            operator = _get_end_operator(table, index) * operator
            pauli *= packed.to_stim(table.packed_skeleton_paulis[index], 0, num_qubits)
            flips ^= table.error_bits[index, : table.num_t_gates] & (
                np.arange(table.num_t_gates) >= table.num_t_before[index]
            )
        rotations = [-axes[flip] for flip in np.flatnonzero(flips)]
        expected = RotatedPauliString(pauli) * RotatedPauliString.from_rotations(
            stim.PauliString(num_qubits), s_axes=rotations
        )
        assert operator == expected


def _check_merging(table: CircuitErrorPropagationTable, rng: np.random.Generator) -> None:
    """Check that merged circuit errors leave proportional states, alone and with another error.

    The oracle is the dense state of the noiseless circuit, to which the end-frame operators of
    circuit errors are applied in time order.
    """
    num_qubits = table.circuit.num_qubits
    state = get_circuit_state(_get_suffix(table.circuit, -1, t_gates=True), num_qubits)

    @functools.cache
    def get_matrix(index: int) -> npt.NDArray[np.complex128]:
        """The dense matrix of the operator that a circuit error leaves at the end."""
        return get_dense_matrix(_get_end_operator(table, index), num_qubits)

    def get_faulty_state(indices: list[int]) -> npt.NDArray[np.complex128]:
        """The noiseless output with the operators of circuit errors applied in time order."""
        result = state
        for index in sorted(indices, key=lambda index: table.error_locations[index]):
            result = get_matrix(index) @ result
        return result

    representatives, classes = table.get_merged_circuit_errors()
    np.testing.assert_array_equal(classes[representatives], np.arange(len(representatives)))
    for label, first in enumerate(representatives):
        for other in np.flatnonzero(classes == label)[1:]:
            assert equal_up_to_phase(get_faulty_state([first]), get_faulty_state([other]))
            for extra in rng.choice(table.num_circuit_errors, size=2):
                assert equal_up_to_phase(
                    get_faulty_state([first, extra]), get_faulty_state([other, extra])
                )


def _simulate_errors(table: CircuitErrorPropagationTable) -> npt.NDArray[np.bool_]:
    """The flips of detectors, observables, and skeleton stabilizers by circuit errors, from stim.

    Each circuit error is injected into its own shot of stim's Pauli frame simulator, which runs
    the Clifford skeleton of the circuit, then noiseless measurements of the stabilizers of the
    skeleton's output, each with a detector, and then the measurements of the circuit.  With
    stabilizer randomization disabled, a measurement flips exactly if the propagated circuit error
    anticommutes with the measured Pauli product, so detector flips are detection events if the
    detectors are deterministic.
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
    measurements = stim.Circuit()
    for location, instruction in enumerate(circuit):
        data = stim.gate_data(instruction.name)
        if data.is_unitary:
            if instruction.tag != "T":
                simulator.do(instruction)
        elif data.produces_measurements or not data.is_noisy_gate:
            measurements.append(instruction)
        for letter, bits in zip("XZ", paulis.transpose(1, 0, 2)):
            simulator.broadcast_pauli_errors(
                pauli=letter, mask=(bits & (locations == location)[:, None]).T
            )
    tableau = _get_suffix(circuit, -1, t_gates=False).to_tableau()
    for qubit in range(num_qubits):
        stabilizer = (
            tableau.z_output(qubit) if qubit < len(tableau) else stim.PauliString({qubit: "Z"})
        )
        product = stim.target_combined_paulis(stabilizer * stabilizer.sign)
        simulator.do(stim.CircuitInstruction("MPP", product))
        simulator.do(stim.CircuitInstruction("DETECTOR", [stim.target_rec(-1)]))
    simulator.do(measurements)
    detectors = simulator.get_detector_flips()
    events = [detectors[num_qubits:], simulator.get_observable_flips(), detectors[:num_qubits]]
    return np.concatenate(events).T


####################################################################################################
# helpers


def _get_suffix(circuit: stim.Circuit, location: int, *, t_gates: bool) -> stim.Circuit:
    """The unitary gates of a flat circuit after a location, with or without its T gates."""
    suffix = stim.Circuit()
    for instruction in circuit[location + 1 :]:
        if stim.gate_data(instruction.name).is_unitary and (t_gates or instruction.tag != "T"):
            suffix.append(instruction)
    return suffix


def _get_end_operator(table: CircuitErrorPropagationTable, index: int) -> RotatedPauliString:
    """The operator that a circuit error leaves at the end of the circuit, propagated directly."""
    suffix = _get_suffix(table.circuit, int(table.error_locations[index]), t_gates=True)
    pauli = table.get_error_pauli(index)
    return RotatedPauliString(pauli, num_qubits=table.circuit.num_qubits).after(suffix)


def _get_t_gates(circuit: stim.Circuit) -> list[tuple[int, stim.PauliString]]:
    """The location and the signed axis of each T gate of a flat circuit, in order."""
    t_gates = []
    for location, instruction in enumerate(circuit):
        if instruction.tag != "T":
            continue
        sign = -1 if instruction.name.endswith("_DAG") else 1
        for group in instruction.target_groups():
            axis = stim.PauliString(circuit.num_qubits)
            for target in group:
                axis[target.value] = (
                    target.pauli_type if instruction.name.startswith("SPP") else "Z"
                )
                if target.is_inverted_result_target:
                    axis *= -1
            t_gates.append((location, sign * axis))
    return t_gates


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
            product *= stim.PauliString({measured_qubits[target.value]: "Z"})
        if instruction.name == "DETECTOR":
            detectors.append(product)
        else:
            observables[int(instruction.gate_args_copy()[0])] *= product
    return detectors, observables


def _get_random_clifford_circuit(rng: np.random.Generator) -> stim.Circuit:
    """A random noisy Clifford circuit with measurements, resets, and deterministic detectors.

    Detectors compare repeated measurements of the same Pauli product, and measurements of reset
    qubits with their reset values.
    """
    circuit = stim.Circuit()
    for _ in range(12):
        qubits = rng.choice(4, size=2, replace=False).tolist()
        circuit.append(("H", "S", "SQRT_X")[rng.integers(3)], qubits[:1])
        circuit.append(("CX", "CZ", "ISWAP")[rng.integers(3)], qubits)
        circuit.append("DEPOLARIZE2", qubits, 0.01)
        draw = rng.random()
        if draw < 0.3:
            basis = ("X", "Y", "Z")[rng.integers(3)]
            circuit.append(f"M{basis}", qubits[:1], 0.01)
            circuit.append("DEPOLARIZE1", qubits[:1], 0.02)
            circuit.append(f"M{basis}", qubits[:1], 0.01)
            circuit.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(-2)])
        elif draw < 0.5:
            product = stim.target_combined_paulis(
                stim.PauliString({qubits[0]: "X", qubits[1]: "Y"})
            )
            circuit.append("MPP", product, 0.01)
            circuit.append("MPP", product)
            circuit.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(-2)])
            circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1), stim.target_rec(-2)], 1)
        elif draw < 0.7:
            basis = ("Z", "X")[rng.integers(2)]
            circuit.append(f"MR{basis}", qubits[:1], 0.01)
            circuit.append("Y_ERROR", qubits[:1], 0.03)
            circuit.append(f"M{basis}", qubits[:1])
            circuit.append("DETECTOR", [stim.target_rec(-1)])
        elif draw < 0.8:
            circuit.append("RX", qubits[:1])
            circuit.append("Z_ERROR", qubits[:1], 0.03)
            circuit.append("MX", qubits[:1])
            circuit.append("DETECTOR", [stim.target_rec(-1)])
    return circuit
