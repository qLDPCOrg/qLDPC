# SPDX-License-Identifier: Apache-2.0

"""Tests for exact certification of bounded fault propagation in Clifford+T state preparation."""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
import stim

from qldpc import circuits
from qldpc.codes import SteaneCode
from qldpc.codes.distance import CosetLeaderSearch
from qldpc.experimental.circuits.non_clifford import (
    CircuitErrorPropagationTable,
    FaultEnumerationLimitError,
    NonCssCodeError,
    NondeterministicQubitError,
    SyndromeSector,
    certify_bounded_fault_propagation,
    get_circuit_error_propagation_table,
)
from qldpc.experimental.circuits.non_clifford import _fault_enumeration as enumeration
from qldpc.experimental.circuits.non_clifford._fault_analysis import FaultAnalyzer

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


def test_independent_readouts() -> None:
    """A full proof can succeed even when the half table exceeds its storage limit."""
    # For a fault of weight 253, the weight plus four detector words exceeds the sparse
    # listing's path limit.  No nonempty subset of these readout errors clears the detectors.
    circuit = stim.Circuit("I 0")
    circuit.append("M", range(1, 254), 0.01)
    for rec in range(-253, 0):
        circuit.append("DETECTOR", [stim.target_rec(rec)])
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 253)
    enumerator = enumeration.FaultEnumerator(analyzer)
    with pytest.raises(FaultEnumerationLimitError):
        enumerator.list_faults(253)
    report = certify_bounded_fault_propagation(circuit, max_weight=253, post_select=True)
    assert report.certified and report.complete and report.checked_weight == 253
    assert report.post_selection_detectors == tuple(range(253))
    assert report.output_qubits == (0,)


def test_decline_preserves_the_report_cap() -> None:
    """Only the pair clears the detector, and its three data flips exceed the bound."""
    circuit = stim.Circuit("""
        E(0.1) X0 X1 X3
        E(0.1) X2 X3
        M 3
        DETECTOR rec[-1]
    """)
    limited = certify_bounded_fault_propagation(circuit, max_weight=2, post_select=True)
    complete = certify_bounded_fault_propagation(
        circuit, max_weight=2, post_select=True, max_counterexamples=None
    )
    assert limited.checked_weight == complete.checked_weight == 2
    assert not limited.complete and complete.complete
    assert limited.counterexamples == complete.counterexamples
    (failure,) = limited.counterexamples
    assert failure.fault_indices == (0, 1)
    assert failure.acceptance_probability == 1
    assert failure.residual_weight_lower_bound == 3


def test_decline_propagates_listing_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A damaging singleton forces the ordered search, which propagates the listing error."""
    circuit = stim.Circuit("E(0.1) X0 X1")
    assert not certify_bounded_fault_propagation(circuit, max_weight=1).certified
    # One bin index and one padded remainder word need 16 bytes.
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 8)
    with pytest.raises(FaultEnumerationLimitError):
        certify_bounded_fault_propagation(circuit, max_weight=1)


def test_weight_four_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Matching distinct keys preserves both the complete report and its first witness.

    Each damaging error flips three private detectors.  Only the three corresponding readout
    faults can hide it at weight four.  Other detectors enlarge the half table without adding
    candidates.
    """
    circuit = stim.Circuit("""
        E(0.1) X0 X1 X2 X3 X4 X6 X7 X8
        E(0.1) X1 X2 X3 X4 X5 X9 X10 X11
    """)
    circuit.append("M", range(6, 100), 0.1)
    for rec in range(-94, 0):
        circuit.append("DETECTOR", [stim.target_rec(rec)])

    # The 96 bins take 96 * 97 / 2 * 32 bytes in the weight-four half table.
    monkeypatch.setattr(enumeration, "_BATCH", 1)
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 1)
    for cap in (None, 1):
        reports = []
        for budget in (148992, 148991):
            monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", budget)
            reports.append(
                certify_bounded_fault_propagation(
                    circuit, max_weight=4, post_select=True, max_counterexamples=cap
                )
            )
        expected, actual = reports
        assert expected.checked_weight == 4 and expected.complete == (cap is None)
        assert len(expected.counterexamples) == (2 if cap is None else 1)
        assert actual.checked_weight == expected.checked_weight
        assert actual.complete == expected.complete
        assert actual.counterexamples == expected.counterexamples
        assert str(actual) == str(expected)


def test_four_wire_preparation_fails_with_a_hidden_error() -> None:
    """Post-selection rejects the damaging branch of one fault, but a readout error can hide it.

    The search reports a residual weight above its bound as a lower bound, and resolves it with a
    larger bound.
    """
    circuit = stim.Circuit(_FOUR_WIRES)

    # without post-selection, a single Z error reaches |000> and |111>, whose residual weight 3
    # exceeds max_weight = 2
    unselected = certify_bounded_fault_propagation(circuit, max_weight=2, output_qubits=range(3))
    assert unselected.post_selection_detectors == () and not unselected.certified
    xs = stim.PauliString("XXX")
    syndrome = sum(
        (not stabilizer.commutes(xs)) << index
        for index, stabilizer in enumerate(unselected.state_stabilizers)
    )
    (counterexample,) = unselected.counterexamples
    assert counterexample.fault_weight == 1
    assert counterexample.sectors == (SyndromeSector(0, 0), SyndromeSector(syndrome, None))
    assert counterexample.residual_weight_lower_bound == 3
    passing = certify_bounded_fault_propagation(
        circuit, max_weight=1, output_qubits=range(3), post_select=[0]
    )
    assert passing.certified and passing.complete and passing.checked_weight == 1
    assert str(passing) == (
        "Bounded fault propagation certified up to fault weight 1"
        " (CSS weight, post-selecting on 1 detector)"
    )

    # with the readout error, the check reports 0 exactly on the |111> branch of the Z error
    failing = certify_bounded_fault_propagation(
        circuit, max_weight=2, output_qubits=range(3), post_select=[0], max_counterexamples=None
    )
    assert failing.checked_weight == 2 and failing.complete
    (counterexample,) = failing.counterexamples
    assert counterexample.fault_weight == 2 and counterexample.acceptance_probability == 0.5
    assert counterexample.sectors == (SyndromeSector(syndrome, None),)
    assert counterexample.residual_weight_lower_bound == 3
    assert str(failing).splitlines()[1:] == [
        "  1 inequivalent violation of this fault weight",
        (
            "  for example, with acceptance probability 0.5 and residual weight at least 3, by the"
            " fault of"
        ),
        (
            "    Z1 from target group 0 of Z_ERROR at instruction 0 in iteration 0 of REPEAT"
            " instruction 3"
        ),
        "    flip of measurement 0 from MR on qubits [3] at instruction 6",
    ]
    resolved = certify_bounded_fault_propagation(
        circuit, max_weight=3, output_qubits=range(3), post_select=[0]
    )
    assert resolved.max_weight == 3
    assert resolved.checked_weight == 2 and not resolved.complete
    assert resolved.counterexamples[0].sectors == (SyndromeSector(syndrome, 3),)
    assert str(resolved).splitlines()[0] == (
        "Bounded fault propagation violated at fault weight 2"
        " (CSS weight, post-selecting on 1 detector)"
    )
    assert "and residual weight 3, by" in str(resolved)


def test_certificate_keeps_error_rows_packed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither the search nor printing a witness needs the unpacked error tables."""
    reads: set[str] = set()

    def observe(name: str) -> property:
        descriptor = vars(CircuitErrorPropagationTable)[name]

        def read(table: CircuitErrorPropagationTable) -> object:
            reads.add(name)
            return descriptor.__get__(table, type(table))

        return property(read)

    names = {"error_bits", "_signature_bits", "output_signature_bits"}
    for name in names:
        monkeypatch.setattr(CircuitErrorPropagationTable, name, observe(name))
    certificate = certify_bounded_fault_propagation(
        stim.Circuit(_FOUR_WIRES), max_weight=2, output_qubits=range(3), post_select=[0]
    )
    assert "Z_ERROR" in str(certificate)
    assert not reads

    # Explicit access still unpacks the table and exercises the observers.
    table = certificate.table
    assert str(table)
    errors = table.error_bits
    outputs = table.output_signature_bits
    assert not errors.flags.writeable
    assert not outputs.flags.writeable
    assert reads == names

    # Each of the four Z errors anticommutes with both T axes, but only T0 precedes it.  Deferring
    # MR uses qubit 4 for the reset and qubit 5 for the record, so the readout error X5 sets only
    # D0 and S5.  Output signatures retain S5 and the earlier T bits, but omit D0.
    expected_errors = np.zeros((5, 9), dtype=bool)
    expected_errors[:4, :2] = True
    expected_errors[4, [2, 8]] = True
    expected_outputs = np.zeros((5, 8), dtype=bool)
    expected_outputs[:4, 0] = True
    expected_outputs[4, 7] = True
    np.testing.assert_array_equal(errors, expected_errors, strict=True)
    np.testing.assert_array_equal(outputs, expected_outputs, strict=True)


def test_added_flags_are_selected_by_default() -> None:
    """A flag on the unaddressed readout of the check, after another detector, is selected.

    Without post-selection, the circuit fails at one fault.
    """
    circuit = stim.Circuit("M 4\nDETECTOR rec[-1]" + _FOUR_WIRES.replace("DETECTOR rec[-1]", ""))
    certificate = certify_bounded_fault_propagation(
        circuit, max_weight=1, add_flags=True, output_qubits=range(3)
    )
    assert certificate.flag_detectors == certificate.post_selection_detectors == (1,)
    assert certificate.diagnostic_circuit == circuit + stim.Circuit("DETECTOR rec[-1]")
    assert certificate.certified
    unselected = certify_bounded_fault_propagation(
        circuit, max_weight=1, add_flags=True, post_select=False, output_qubits=range(3)
    )
    assert unselected.flag_detectors == (1,) and unselected.post_selection_detectors == ()
    assert not unselected.certified


def test_default_outputs_leave_out_measured_qubits() -> None:
    """By default, a qubit that the circuit measures is not an output, even if noise acts later."""
    plain = "X_ERROR(0.001) 0\nH 1 2\nCZ 0 1 0 2\nM(0.001) 0\nDETECTOR rec[-1]"
    idle = stim.Circuit(plain + "\nDEPOLARIZE1(0.001) 0")
    default = certify_bounded_fault_propagation(
        idle, max_weight=2, post_select=True, css_weight=False
    )
    assert default.output_qubits == (1, 2) and default.certified and default.checked_weight == 2
    explicit = certify_bounded_fault_propagation(
        idle, max_weight=2, post_select=True, css_weight=False, output_qubits=(0, 1, 2)
    )
    assert not explicit.certified and explicit.checked_weight == 2

    # measured in place at the end, qubit 0 holds a record in the deferred-measurement form
    with pytest.raises(ValueError, match="measurement records"):
        certify_bounded_fault_propagation(
            stim.Circuit(plain), max_weight=2, output_qubits=(0, 1, 2)
        )


def test_automatic_weight_of_a_magic_state() -> None:
    """A Steane-code magic state has a CSS stabilizer group, so CSS weight is chosen.

    With CSS weight, the error X0 Z1 is light enough for one fault; with physical weight, it is not.
    The Clifford certifier, which reads the T gate as an S gate, agrees for each weight.  The
    residual-weight search receives the requested method.
    """
    circuit = stim.Circuit("H 0\nS[T] 0") + circuits.get_encoding_circuit(SteaneCode())
    circuit.append("CORRELATED_ERROR", [stim.target_x(0), stim.target_z(1)], 0.01)
    with mock.patch.object(
        CosetLeaderSearch, "__init__", autospec=True, side_effect=CosetLeaderSearch.__init__
    ) as init:
        automatic = certify_bounded_fault_propagation(
            circuit, max_weight=1, method="brouwer_zimmermann"
        )
    assert init.call_args.kwargs["method"] == "brouwer_zimmermann"
    assert automatic.css_weight and automatic.certified
    assert len(automatic.state_stabilizers) == 6
    physical = certify_bounded_fault_propagation(circuit, max_weight=1, css_weight=False)
    assert not physical.css_weight and not physical.certified
    assert "(physical weight, no post-selection)" in str(physical).splitlines()[0]
    for certificate in (automatic, physical):
        clifford = circuits.certify_bounded_fault_propagation(
            circuit, max_weight=1, css_weight=certificate.css_weight
        )
        assert clifford.certified == certificate.certified


def test_non_css_state_with_reordered_outputs() -> None:
    """Physical weight is chosen for a state with a Y stabilizer, whose two violations are listed.

    The channel applies X0 or X0 X1, which leave Z0 X2 or Z0 X1 on the noiseless state, in which
    input qubit 0 is in ``|-i>`` and the others are in ``|0>``.
    """
    circuit = stim.Circuit("""
        PAULI_CHANNEL_2(0, 0, 0, 0.1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) 0 1
        CX 1 2 0 2
        H 0
        S_DAG 0
    """)
    outputs = (2, 0, 1)
    with pytest.raises(NonCssCodeError):
        certify_bounded_fault_propagation(
            circuit, max_weight=1, output_qubits=outputs, css_weight=True
        )
    unlimited = certify_bounded_fault_propagation(
        circuit, max_weight=1, output_qubits=outputs, max_counterexamples=None
    )
    assert not unlimited.css_weight and unlimited.complete
    assert unlimited.output_qubits == outputs
    assert unlimited.counterexample == unlimited.counterexamples[0]
    assert sorted(counterexample.fault_indices for counterexample in unlimited.counterexamples) == [
        (0,),
        (1,),
    ]
    # the printout locates the first counterexample, circuit error 0 (X0) or 1 (X0 X1)
    lines = str(unlimited).splitlines()
    assert lines[1] == "  2 inequivalent violations of this fault weight"
    expected: dict[tuple[int, ...], str] = {
        (0,): "    X0 from target group 0 of PAULI_CHANNEL_2 on qubits [0, 1] at instruction 0",
        (1,): "    X0 X1 from target group 0 of PAULI_CHANNEL_2 at instruction 0",
    }
    assert lines[3] == expected[unlimited.counterexamples[0].fault_indices]
    capped = certify_bounded_fault_propagation(
        circuit, max_weight=1, output_qubits=outputs, max_counterexamples=2
    )
    assert capped.counterexamples == unlimited.counterexamples and not capped.complete
    assert str(capped).splitlines()[1] == (
        "  2 inequivalent violations found before the search stopped; more may exist"
    )

    # the signed stabilizers, on the outputs in their order, stabilize the noiseless state
    simulator = stim.TableauSimulator()
    simulator.do(stim.Circuit("CX 1 2 0 2\nH 0\nS_DAG 0"))
    assert len(unlimited.state_stabilizers) == 3
    for stabilizer in unlimited.state_stabilizers:
        pauli = stim.PauliString(3)
        for index, qubit in enumerate(outputs):
            pauli[qubit] = stabilizer[index]
        assert simulator.peek_observable_expectation(pauli * stabilizer.sign) == 1


def test_printout_locates_errors_in_the_input() -> None:
    """The printout locates circuit errors in the input circuit.

    Readouts are named by their records, noise by its target groups, and errors inside REPEAT blocks
    by their iterations.  A correlated error keeps its factors, though two of them act on qubit 2.
    The reported fault passes the first detector, the only one selected, though the second would
    reject it.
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
        DETECTOR rec[-4]
    """)
    certificate = certify_bounded_fault_propagation(circuit, max_weight=2, post_select=[0])
    printout = str(certificate)
    circuit.clear()
    assert str(certificate) == printout
    assert printout.splitlines()[0] == (
        "Bounded fault propagation violated at fault weight 2"
        " (CSS weight, post-selecting on 1 detector)"
    )
    assert printout.splitlines()[3:] == [
        "    X0 X1 X2 Z2 from target group 0 of CORRELATED_ERROR at instruction 0",
        (
            "    flip of measurement 6 from MR on qubits [3] at instruction 2 in iteration 1 of"
            " REPEAT instruction 2"
        ),
    ]

    # only the error X0, from the second target group, spreads to two qubits
    grouped = certify_bounded_fault_propagation(
        stim.Circuit("X_ERROR(0.1) 1 0\nCX 0 1"), max_weight=1
    )
    assert str(grouped).splitlines()[-1] == "    X0 from target group 1 of X_ERROR at instruction 0"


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
