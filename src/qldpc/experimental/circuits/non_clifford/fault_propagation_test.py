# SPDX-License-Identifier: Apache-2.0

"""Tests for exact certification of bounded fault propagation in Clifford+T state preparation."""

from __future__ import annotations

import pytest
import stim

from qldpc import circuits
from qldpc.codes import SteaneCode
from qldpc.experimental.circuits.non_clifford import (
    NondeterministicQubitError,
    SyndromeSector,
    certify_bounded_fault_propagation,
)

# Data wires 0 to 2 and a check wire 3.  The π/4 rotations about X0*X1*X2 cancel without noise, so
# the data wires end in |000>.  A Z error on wire 0 or 1 between them leaves |000> or |111>, with
# probability 1/2 each, and CX 0 3 copies Z0, so that the check reads 0 or 1, respectively.  The
# readout error of the check can hide the second case.  The X error is erased by the reset.
_FOUR_WIRES = """
    X_ERROR(0.1) 3
    R 3
    SPP[T] X0*X1*X2
    REPEAT 2 {
        Z_ERROR(0.01) 1 0
        TICK
    }
    SPP_DAG[T] X0*X1*X2
    CX 0 3
    MR(0.02) 3
    DETECTOR rec[-1]
"""


def test_four_wire_preparation_fails_with_a_hidden_error() -> None:
    """Post-selection catches every single error, but a readout error can hide a damaging one."""
    circuit = stim.Circuit(_FOUR_WIRES)

    # without post-selection, a single Z error can leave |111>, whose residual weight is 3
    unselected = certify_bounded_fault_propagation(circuit, max_weight=1, output_qubits=range(3))
    assert unselected.post_selection_detectors == () and not unselected.certified
    passing = certify_bounded_fault_propagation(
        circuit, max_weight=1, output_qubits=range(3), post_select=[0]
    )
    assert passing.certified and passing.complete and passing.checked_weight == 1
    assert str(passing) == (
        "Bounded fault propagation certified up to fault weight 1"
        " (CSS weight, post-selecting on 1 detector)"
    )

    # the first Z error and the readout error, which is accepted if the check reads 0
    failing = certify_bounded_fault_propagation(
        circuit, max_weight=2, output_qubits=range(3), post_select=[0], max_counterexamples=None
    )
    assert failing.checked_weight == 2 and failing.complete
    (counterexample,) = failing.counterexamples
    assert counterexample.fault_weight == 2 and counterexample.acceptance_probability == 0.5
    xs = stim.PauliString("XXX")
    syndrome = sum(
        (not stabilizer.commutes(xs)) << index
        for index, stabilizer in enumerate(failing.state_stabilizers)
    )
    assert counterexample.sectors == (SyndromeSector(syndrome, None),)
    assert counterexample.residual_weight_lower_bound == 3
    assert str(failing).splitlines()[1:] == [
        "  1 inequivalent violation of this fault weight",
        (
            "  for example, with acceptance probability 0.5 and residual weight at least 3, by the"
            " fault of"
        ),
        "    Z1 from Z_ERROR at instruction 0 in iteration 0 of REPEAT instruction 3",
        "    flip of measurement 0 from MR on qubits [3] at instruction 6",
    ]

    # the search stops at the limit, and a larger bound resolves the residual weight
    capped = certify_bounded_fault_propagation(
        circuit, max_weight=2, output_qubits=range(3), post_select=[0]
    )
    assert capped.counterexamples == failing.counterexamples and not capped.complete
    resolved = certify_bounded_fault_propagation(
        circuit, max_weight=3, output_qubits=range(3), post_select=[0]
    )
    assert resolved.checked_weight == 2
    assert resolved.counterexamples[0].sectors == (SyndromeSector(syndrome, 3),)
    assert "and residual weight 3, by" in str(resolved)


def test_added_flags_are_selected_by_default() -> None:
    """A flag on the unaddressed readout of the check makes the circuit pass at one fault."""
    circuit = stim.Circuit(_FOUR_WIRES.replace("DETECTOR rec[-1]", ""))
    certificate = certify_bounded_fault_propagation(
        circuit, max_weight=1, add_flags=True, output_qubits=range(3)
    )
    assert certificate.flag_detectors == certificate.post_selection_detectors == (0,)
    assert certificate.certified


def test_default_outputs_leave_out_measured_qubits() -> None:
    """By default, a qubit that the circuit measures is not an output, even if noise acts later."""
    plain = "X_ERROR(0.001) 0\nH 1 2\nCZ 0 1 0 2\nM(0.001) 0\nDETECTOR rec[-1]"
    idle = stim.Circuit(plain + "\nDEPOLARIZE1(0.001) 0")
    default = certify_bounded_fault_propagation(
        idle, max_weight=2, post_select=True, css_weight=False
    )
    assert default.output_qubits == (1, 2) and default.certified
    explicit = certify_bounded_fault_propagation(
        idle, max_weight=2, post_select=True, css_weight=False, output_qubits=(0, 1, 2)
    )
    assert not explicit.certified and explicit.checked_weight == 2

    # a qubit that the circuit ends by measuring holds a record, not an output
    with pytest.raises(ValueError, match="measuring"):
        certify_bounded_fault_propagation(
            stim.Circuit(plain), max_weight=2, output_qubits=(0, 1, 2)
        )


def test_automatic_weight_of_a_magic_state() -> None:
    """A Steane-code magic state has a CSS stabilizer group, so CSS weight is chosen.

    With CSS weight, the error X0 Z1 is light enough for one fault; with physical weight, it is not.
    The Clifford certifier, which reads the T gate as an S gate, agrees for each weight.
    """
    circuit = stim.Circuit("H 0\nS[T] 0") + circuits.get_encoding_circuit(SteaneCode())
    circuit.append("CORRELATED_ERROR", [stim.target_x(0), stim.target_z(1)], 0.01)
    automatic = certify_bounded_fault_propagation(circuit, max_weight=1)
    assert automatic.css_weight and automatic.certified
    assert len(automatic.state_stabilizers) == 6
    physical = certify_bounded_fault_propagation(circuit, max_weight=1, css_weight=False)
    assert not physical.css_weight and not physical.certified
    for certificate in (automatic, physical):
        clifford = circuits.certify_bounded_fault_propagation(
            circuit, max_weight=1, css_weight=certificate.css_weight
        )
        assert clifford.certified == certificate.certified


def test_printout_locates_errors_in_the_input() -> None:
    """Readouts are named by their records, and errors inside REPEAT blocks by their iterations.

    A correlated error keeps its factors, though two of them act on qubit 2.
    """
    circuit = stim.Circuit("""
        E(0.1) X0 X1 X2 Z2
        M 4
        REPEAT 2 {
            M 4
            CX 0 3
            MR(0.1) 4 3
        }
        DETECTOR rec[-1]
    """)
    certificate = certify_bounded_fault_propagation(circuit, max_weight=2, post_select=True)
    printout = str(certificate)
    circuit.clear()
    assert str(certificate) == printout
    assert printout.splitlines()[3:] == [
        "    X0 X1 X2 Z2 from CORRELATED_ERROR at instruction 0",
        (
            "    flip of measurement 6 from MR on qubits [3] at instruction 2 in iteration 1 of"
            " REPEAT instruction 2"
        ),
    ]


def test_invalid_arguments_and_circuits_are_rejected() -> None:
    """Arguments are checked, and unsupported circuits say what the outputs require."""
    circuit = stim.Circuit("X_ERROR(0.1) 0")
    with pytest.raises(TypeError):
        certify_bounded_fault_propagation(circuit)  # type: ignore[call-arg]
    for max_weight in (None, True, 1.5):
        with pytest.raises(TypeError):
            certify_bounded_fault_propagation(circuit, max_weight=max_weight)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_weight"):
        certify_bounded_fault_propagation(circuit, max_weight=0)
    with pytest.raises(ValueError, match="max_counterexamples"):
        certify_bounded_fault_propagation(circuit, max_weight=1, max_counterexamples=0)
    with pytest.raises(TypeError, match="css_weight"):
        certify_bounded_fault_propagation(circuit, max_weight=1, css_weight=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="coset method"):
        certify_bounded_fault_propagation(circuit, max_weight=1, method="exhaustive")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="output_qubits"):
        certify_bounded_fault_propagation(circuit, max_weight=1, output_qubits=[])
    with pytest.raises(ValueError, match="unmeasured"):
        certify_bounded_fault_propagation(stim.Circuit("M 0"), max_weight=1)

    # the measurement of qubit 0 is random
    with pytest.raises(NondeterministicQubitError) as error:
        certify_bounded_fault_propagation(stim.Circuit("H 0 1\nM 0"), max_weight=1)
    assert "output_qubits" in str(error.value) and "data_qubits" not in str(error.value)
