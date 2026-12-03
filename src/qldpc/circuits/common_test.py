# SPDX-License-Identifier: Apache-2.0

"""Unit tests for common.py."""

from __future__ import annotations

import inspect
from collections.abc import Callable

import numpy as np
import pytest
import stim

from qldpc import circuits, codes
from qldpc.circuits import common
from qldpc.circuits.conftest import StimCircuitWrapper
from qldpc.math import symplectic_conjugate
from qldpc.objects import Pauli


def test_pauli_product_measurements(pytestconfig: pytest.Config) -> None:
    """get_pauli_product_measurements correctly measures the syndrome of Pauli errors."""
    np.random.seed(pytestconfig.getoption("randomly_seed"))

    code = codes.FiveQubitCode()
    encoder = circuits.get_encoding_circuit(code)
    stabilizers = code.get_stabilizer_ops()

    error_vec = code.field.Random(len(code) * 2)
    error_ops = stim.Circuit()
    for qubit in range(len(code)):
        xx_zz = (error_vec[qubit], error_vec[qubit + len(code)])
        error_ops.append(str(Pauli(xx_zz)), qubit)

    measurements = circuits.get_pauli_product_measurements(stabilizers)
    outcomes = (encoder + error_ops + measurements).reference_sample()
    syndrome = stabilizers @ symplectic_conjugate(error_vec)
    assert np.array_equal(outcomes.astype(int), syndrome)


def test_pauli_product_measurement_edge_cases() -> None:
    """Pauli-product measurements of symplectic rows, with signs and qubit labels."""
    assert circuits.get_pauli_product_measurements([[1, 0, 0, 1]]) == stim.Circuit("MPP X0*Z1")

    # qubit labels place the measured Pauli strings on the given qubits
    strings = [stim.PauliString("-XIZ"), stim.PauliString("_Y_")]
    qubits = [7, 2, 4]
    unlabeled = circuits.get_pauli_product_measurements(strings)
    labeled = circuits.get_pauli_product_measurements(strings, qubits)
    assert labeled == circuits.with_remapped_qubits(unlabeled, qubits)
    assert labeled == stim.Circuit("MPP !X7*Z4 Y2")

    # signs are measured: X7*Z4 = +1 when qubit 7 is in |+> and qubit 4 is in |0>, so -X7*Z4 = -1
    assert (stim.Circuit("H 7") + labeled).reference_sample()[0]

    with pytest.raises(ValueError, match="all-identity"):
        circuits.get_pauli_product_measurements([[0, 0, 0, 0]])
    with pytest.raises(ValueError, match="2 qubits, but 3 qubit labels"):
        circuits.get_pauli_product_measurements([[1, 0, 0, 1]], qubits=[3, 4, 5])
    with pytest.raises(ValueError, match="must be distinct"):
        circuits.get_pauli_product_measurements([[1, 0, 0, 1]], qubits=[3, 3])
    with pytest.raises(ValueError, match="imaginary sign"):
        circuits.get_pauli_product_measurements([stim.PauliString("iXZ")])
    # TEMPORARY until stim>=1.17: see circuits/stim_workarounds.md#sec-circuit-append.
    with pytest.raises(ValueError, match="all-identity"):
        common._get_pauli_product_text(stim.PauliString("__"))


def test_restriction() -> None:
    """_restrict_to_qubits passes through for qubit codes and raises for qudit codes."""

    @common._restrict_to_qubits
    def get_empty_circuit(code: codes.QuditCode) -> stim.Circuit:
        return stim.Circuit()

    get_empty_circuit(codes.SurfaceCode(2, field=2))  # this does not raise an error

    with pytest.raises(ValueError, match="only supported for qubit codes"):
        get_empty_circuit(codes.SurfaceCode(2, field=3))


def test_public_functions_reject_codes_over_other_fields() -> None:
    """Each public function of qldpc.circuits that takes a code raises an error for a GF(3) code."""
    code = codes.SurfaceCode(2, field=3)
    classical_code = codes.ClassicalCode([[1, 1, 0], [0, 1, 1]], field=3)
    circuit = stim.Circuit()
    calls: list[tuple[Callable[..., object], tuple[object, ...]]] = [
        (circuits.get_encoder_and_decoder, (code,)),
        (circuits.get_encoding_circuit, (code,)),
        (circuits.get_encoding_tableau, (code,)),
        (circuits.get_logical_bell_prep, (code,)),
        (circuits.get_logical_state_stabilizers, (code, circuit)),
        (circuits.get_logical_tableau, (code, circuit)),
        (circuits.get_memory_experiment, (code,)),
        (circuits.get_memory_experiment, (classical_code,)),
        (circuits.get_memory_experiment_parts, (code, Pauli.Z)),
        (circuits.get_observables, (code,)),
        (circuits.get_state_prep_diagnostic_circuit, (code, circuit)),
        (circuits.get_state_prep_diagnostic_tasks, (code, circuit, [0.01])),
        (circuits.get_transversal_automorphism_group, (code,)),
        (circuits.get_transversal_circuit, (code, circuit)),
        (circuits.get_transversal_circuits, (code, [circuit])),
        (circuits.get_transversal_ops, (code,)),
        (circuits.get_transversal_s, (code,)),
    ]
    for function, args in calls:
        with pytest.raises(ValueError, match="only supported for qubit codes"):
            function(*args)

    # the calls above cover every public function that takes a code
    functions = [getattr(circuits, name) for name in circuits.__all__]
    assert {function.__name__ for function, _ in calls} == {
        function.__name__
        for function in functions
        if inspect.isfunction(function) and "code" in inspect.signature(function).parameters
    }


def test_deprecated_attribute_lookup() -> None:
    """The module-level lookup of deprecated names rejects other names."""
    with pytest.raises(AttributeError, match="has no attribute 'not_a_real_export'"):
        _ = common.not_a_real_export  # type: ignore[attr-defined]


def test_get_immune_qubits() -> None:
    """Qubits are immune if a QUBIT_COORDS annotation for them has the immune-qubit tag."""
    circuit = stim.Circuit("""
        QUBIT_COORDS[immune](0) 0
        QUBIT_COORDS(2) 2
        REPEAT 2 {
            QUBIT_COORDS[my_immune_tag](1) 1
        }
    """)
    assert common._get_immune_qubits(circuit, "immune") == {0, 1}
    assert common._get_immune_qubits(circuit, None) == frozenset()
    with pytest.raises(ValueError, match="non-empty"):
        common._get_immune_qubits(circuit, "")


def test_as_stim_circuit() -> None:
    """Copy a stim-wrapping circuit, including its REPEAT blocks, into a stim.Circuit."""
    circuit = stim.Circuit("H[tag] 0\nREPEAT[block] 2 {\n    CX 0 1\n}\nM 1")
    copy = common._as_stim_circuit(StimCircuitWrapper(circuit))
    assert isinstance(copy, stim.Circuit)
    assert str(copy) == str(circuit)


def test_new_instruction() -> None:
    """Build the same instructions as stim's CircuitInstruction constructor.

    TEMPORARY until stim.CircuitInstruction's constructor is as fast as stim.Circuit.append: see
    circuits/stim_workarounds.md#sec-instruction-constructor.
    """
    product = [stim.target_x(0), stim.target_combiner(), stim.target_z(1)]
    cases: list[tuple[str, list[stim.GateTarget], list[float], str]] = [
        ("MPP", product, [0.01], "tag"),
        ("OBSERVABLE_INCLUDE", [], [0], ""),
        ("DETECTOR", [stim.target_rec(-1)], [], ""),
        ("REPEAT", [], [], ""),
    ]
    for name, targets, args, tag in cases:
        expected = stim.CircuitInstruction(name, targets, args, tag=tag)
        assert common._new_instruction(name, targets, args, tag) == expected
