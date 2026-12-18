# SPDX-License-Identifier: Apache-2.0

"""Tests for exact certification of bounded fault propagation in noisy state preparation."""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import operator
import pickle
import typing
from collections.abc import Collection, Sequence
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc import circuits
from qldpc.codes.distance import CosetMethod, MinWeightBound

from . import fault_propagation


def _minimum_weights(
    stabilizers: Sequence[stim.PauliString], metric_css: bool
) -> dict[tuple[int, ...], int]:
    """Minimum Pauli weight of the Paulis with each syndrome, by enumerating every Pauli."""
    n = len(stabilizers)
    rows = np.array([np.concatenate(ss.to_numpy()) for ss in stabilizers])
    paulis = (np.arange(4**n)[:, None] >> np.arange(2 * n)) & 1
    x, z = paulis[:, :n], paulis[:, n:]
    syndromes = (x @ rows[:, n:].T + z @ rows[:, :n].T) % 2
    weights = np.maximum(x.sum(axis=1), z.sum(axis=1)) if metric_css else (x | z).sum(axis=1)
    minima: dict[tuple[int, ...], int] = {}
    for syndrome, weight in zip(map(tuple, syndromes.tolist()), weights.tolist(), strict=True):
        minima[syndrome] = min(weight, minima.get(syndrome, weight))
    return minima


def _true_minimum(
    stabilizers: Sequence[stim.PauliString], syndrome: Sequence[int], metric_css: bool
) -> int:
    """Minimum Pauli weight over all Paulis with this syndrome, by enumerating every Pauli."""
    return _minimum_weights(stabilizers, metric_css)[tuple(syndrome)]


def _primitive_fault_detectors(
    certificate: circuits.BoundedFaultPropagationCertificate,
) -> list[set[int]]:
    """The detectors that each primitive fault flips, in DEM order."""
    mechanisms = [inst for inst in certificate.detector_error_model if inst.type == "error"]
    return [
        {tt.val for tt in mechanism.targets_copy() if tt.is_relative_detector_id()}
        for mechanism in mechanisms
    ]


def _primitive_fault_syndromes(
    certificate: circuits.BoundedFaultPropagationCertificate, circuit: stim.Circuit
) -> list[tuple[int, ...]]:
    """Output syndrome of every primitive fault in the certificate's DEM.

    The detectors of the circuit come first, and one detector per state stabilizer follows.
    """
    return [
        tuple(
            int(circuit.num_detectors + jj in events)
            for jj in range(len(certificate.state_stabilizers))
        )
        for events in _primitive_fault_detectors(certificate)
    ]


def _assert_valid_counterexample(
    certificate: circuits.BoundedFaultPropagationCertificate,
    circuit: stim.Circuit,
) -> None:
    """Check a counterexample against the returned DEM and a brute-force minimum, not the search."""
    assert certificate.counterexample is not None and not certificate.certified
    _assert_valid_violation(certificate, certificate.counterexample, circuit)


def _assert_valid_violation(
    certificate: circuits.BoundedFaultPropagationCertificate,
    failure: circuits.BoundedFaultPropagationCounterexample,
    circuit: stim.Circuit,
) -> None:
    """Check a violating fault against the certificate's DEM and a brute-force minimum."""
    # Recompute the detection events of the fault from the DEM, and check that the fault passes
    # post-selection and has the reported output syndrome.
    detectors = _primitive_fault_detectors(certificate)
    events: set[int] = set()
    for index in failure.fault_indices:
        events ^= detectors[index]
    assert not events & set(certificate.post_selection_detectors)
    syndrome = tuple(
        int(circuit.num_detectors + jj in events)
        for jj in range(len(certificate.state_stabilizers))
    )
    assert syndrome == failure.output_syndrome

    # Check that ``output_pauli`` has this syndrome.
    pauli = failure.output_pauli
    stabilizers = certificate.state_stabilizers
    assert tuple(int(not pauli.commutes(ss)) for ss in stabilizers) == failure.output_syndrome

    # Check that the lower bound on the residual weight exceeds the fault weight, and is at most the
    # residual weight that brute force finds.
    assert failure.residual_weight_lower_bound > failure.fault_weight
    minimum = _true_minimum(certificate.state_stabilizers, syndrome, certificate.css_weight)
    assert failure.residual_weight_lower_bound <= minimum


def _assert_matches_brute_force(certificate: circuits.BoundedFaultPropagationCertificate) -> None:
    """Check a certificate against brute force over the accepted faults of its DEM.

    It checks the faults of fault weight at most the number of post-selection detectors plus one,
    which suffices by ``fault_propagation.md#sec-irreducible-faults`` and
    ``fault_propagation.md#sec-fault-weight-bound``, since ``P`` has one row per post-selection
    detector.
    """
    detectors = _primitive_fault_detectors(certificate)
    selected = set(certificate.post_selection_detectors)
    stabilizers = certificate.state_stabilizers
    first = certificate.detector_error_model.num_detectors - len(stabilizers)
    minima = _minimum_weights(stabilizers, certificate.css_weight)

    def violates(fault: tuple[set[int], ...]) -> bool:
        events = functools.reduce(operator.xor, fault)
        syndrome = tuple(int(first + jj in events) for jj in range(len(stabilizers)))
        return not events & selected and minima[syndrome] > len(fault)

    limit = len(selected) + 1
    if certificate.max_weight is not None:
        limit = min(limit, certificate.max_weight)
    smallest = next(
        (
            fault_weight
            for fault_weight in range(1, limit + 1)
            if any(map(violates, itertools.combinations(detectors, fault_weight)))
        ),
        None,
    )
    failure = certificate.counterexample
    assert (failure.fault_weight if failure is not None else None) == smallest


def test_counterexample_lists_indices_in_increasing_order() -> None:
    """The search lists heavy primitive faults first, but a counterexample sorts their indices."""
    bound = MinWeightBound(False, 0b1111, 4)
    counterexample = fault_propagation._get_counterexample((1, 0), 0b1111, bound, 4)
    assert counterexample.fault_indices == (0, 1)


@pytest.mark.parametrize("css_weight", [True, False])
@pytest.mark.parametrize("num_qubits", [3, 4])
def test_ghz_preparation_matches_brute_force_over_primitive_faults(
    num_qubits: int, css_weight: bool
) -> None:
    """A fanned-out GHZ state certifies for three qubits but not four, for any ``max_weight``."""
    # Prepare a GHZ state by fanning out CX gates, each followed by two-qubit depolarizing noise.
    circuit = stim.Circuit("H 0")
    for target in range(1, num_qubits):
        circuit.append("CX", [0, target])
        circuit.append("DEPOLARIZE2", [0, target], 0.01)

    # Certify the circuit with and without a limit on the fault weight.  Nothing is post-selected,
    # so ``max_weight`` does not matter.
    max_weights = (1, None)
    results = [
        circuits.certify_bounded_fault_propagation(
            circuit, css_weight=css_weight, max_weight=max_weight
        )
        for max_weight in max_weights
    ]

    # Find the residual weight of each primitive fault by brute force.  X on a set of GHZ qubits is
    # equivalent to X on the complement, so only a two-qubit X error on four qubits has residual
    # weight two.
    syndromes = _primitive_fault_syndromes(results[0], circuit)
    minima = [_true_minimum(results[0].state_stabilizers, ss, css_weight) for ss in syndromes]
    heavy = any(minimum > 1 for minimum in minima)

    # Check that the certificates agree with each other and with brute force.
    assert [result.max_weight for result in results] == list(max_weights)
    assert all(result.certified == (not heavy) == (num_qubits == 3) for result in results)
    assert all(result.counterexample == results[0].counterexample for result in results)
    if heavy:
        _assert_valid_counterexample(results[0], circuit)
        assert results[0].counterexample is not None
        assert results[0].counterexample.fault_weight == 1


@pytest.mark.parametrize("css_weight", [None, True, False])
def test_state_selection_and_overrides(css_weight: bool | None) -> None:
    """Automatic selection picks CSS weight for |0+> only, and an explicit value overrides it."""
    css_state = stim.Circuit("I 0\nH 1\nCORRELATED_ERROR(0.01) X0 Z1")  # X0 Z1 has CSS weight one
    result = circuits.certify_bounded_fault_propagation(
        css_state, output_qubits=[0, 1], css_weight=css_weight
    )
    assert result.css_weight is (css_weight is not False)
    assert result.certified is (css_weight is not False)
    if not result.certified:
        _assert_valid_counterexample(result, css_state)
    graph_state = stim.Circuit("H 0 1\nCZ 0 1\nCORRELATED_ERROR(0.001) X0 X1")
    result = circuits.certify_bounded_fault_propagation(
        graph_state, output_qubits=[0, 1], css_weight=css_weight
    )
    assert result.certified and result.css_weight is (css_weight is True)


def test_css_detection_depends_on_the_stabilizer_row_space() -> None:
    """Generators that mix X and Z can still span a CSS state, and a logical Y state is not CSS."""

    def matrix(generators: Sequence[str]) -> npt.NDArray[np.uint8]:
        return np.array(
            [np.concatenate(stim.PauliString(gg).to_numpy()) for gg in generators], dtype=np.uint8
        )

    def state(circuit: str) -> npt.NDArray[np.uint8]:
        tableau = stim.Tableau.from_circuit(stim.Circuit(circuit))
        return matrix([str(gg) for gg in tableau.to_stabilizers()])

    # These products of the stabilizers X0, Z1, and Z2 of |+00> each mix X and Z.
    assert fault_propagation._is_css_state(matrix(["XZ_", "X_Z", "XZZ"]))
    assert fault_propagation._is_css_state(state("H 0\nI 1 2"))
    assert not fault_propagation._is_css_state(state("H 0 1\nCZ 0 1"))
    # A CSS repetition code can prepare logical Y, whose stabilizers are not pure X or Z.
    assert not fault_propagation._is_css_state(state("H 0\nS 0\nCX 0 1 0 2"))
    # The stabilizers X0, Z1, and Y2 include a pure-X and a pure-Z operator, but do not span.
    assert not fault_propagation._is_css_state(state("H 0 2\nS 2\nI 1"))


def test_stabilizers_keep_signs_and_the_output_frame() -> None:
    """Reported stabilizers are +1 eigenoperators of the ideal state on the chosen output qubits."""
    circuit = stim.Circuit("H 4\nS 4\nCX 4 1\nX 1\nCORRELATED_ERROR(0.01) Y4")
    result = circuits.certify_bounded_fault_propagation(circuit, output_qubits=[4, 1])
    assert result.certified and result.output_qubits == (4, 1)
    assert any(ss.sign == -1 for ss in result.state_stabilizers)
    simulator = stim.TableauSimulator()
    simulator.do(circuit.without_noise())
    for stabilizer in result.state_stabilizers:
        physical = stim.PauliString(circuit.num_qubits)
        for index, qubit in enumerate(result.output_qubits):
            physical[qubit] = stabilizer[index]
        assert simulator.peek_observable_expectation(stabilizer.sign * physical) == 1


def test_default_outputs_skip_measured_and_untouched_qubits() -> None:
    """Outputs default to the qubits that are acted on and never measured, in increasing order."""
    # Qubits 0, 2, and 3 are untouched, and qubit 5 is measured.
    circuit = stim.Circuit("H 4\nS 4\nCX 4 1\nX 1\nCORRELATED_ERROR(0.01) Y4\nCX 5 1\nM 5")
    default = circuits.certify_bounded_fault_propagation(circuit)
    assert default.output_qubits == (1, 4)
    assert default == circuits.certify_bounded_fault_propagation(circuit, output_qubits=[1, 4])


def test_unmeasured_qubits_account_for_every_kind_of_measurement() -> None:
    """Resets, inverted and Pauli-product measurements, repeats, padding, and heralded noise."""
    circuit = stim.Circuit("""
        QUBIT_COORDS(0, 0) 9
        H 0 1 2 3 4 5 6 7
        MR 1
        M !2
        MPP X3*Z4
        MXX 5 6
        REPEAT 2 {
            MX 7
        }
        DETECTOR rec[-1]
        CORRELATED_ERROR(0.1) X8
        MPAD 0
        HERALDED_ERASE(0.1) 8
    """)
    assert fault_propagation._get_unmeasured_qubits(circuit) == (0, 8)


def test_correlated_mechanism_is_one_primitive_fault() -> None:
    """A two-qubit error mechanism is one primitive fault, with an output error of weight two."""
    circuit = stim.Circuit("I 0 1\nCORRELATED_ERROR(0.01) X0 Y1")
    result = circuits.certify_bounded_fault_propagation(circuit, output_qubits=[1, 0])
    _assert_valid_counterexample(result, circuit)
    failure = result.counterexample
    assert failure is not None
    assert failure.fault_indices == (0,) and failure.residual_weight_lower_bound == 2
    assert result.output_qubits == (1, 0)


def test_exclusive_errors_count_as_separate_primitive_faults() -> None:
    """Errors that exclude each other in the circuit are still separate primitive faults."""
    circuit = stim.Circuit("I 0 1\nCORRELATED_ERROR(0.1) X0\nELSE_CORRELATED_ERROR(0.1) X0 X1")
    result = circuits.certify_bounded_fault_propagation(circuit, output_qubits=[0, 1])
    _assert_valid_counterexample(result, circuit)


def test_primitive_fault_signatures_follow_the_targets_of_error_mechanisms() -> None:
    """The flags and syndrome of an error mechanism come from its targets, not from its tag.

    Flag bit ``j`` is for the ``j``-th selected detector, even one that measures a stabilizer, and
    syndrome bit ``j`` for stabilizer ``j``, also past 64 bits.  Other targets add nothing.
    """

    def get_signatures(
        circuit: stim.Circuit, stabilizers: Sequence[stim.PauliString], selected: Sequence[int]
    ) -> list[tuple[int, int]]:
        """Get the signatures, and check them against those from Stim's target objects."""
        qubits = range(len(stabilizers))
        _, dem, flags, syndromes = fault_propagation._get_primitive_fault_signatures(
            circuit, stabilizers, qubits, selected
        )
        expected = []
        for instruction in dem:
            if instruction.type == "error":
                events = {
                    target.val
                    for target in instruction.targets_copy()
                    if target.is_relative_detector_id()
                }
                flag = sum(1 << jj for jj, detector in enumerate(selected) if detector in events)
                syndrome = sum(
                    1 << (detector - circuit.num_detectors)
                    for detector in events
                    if detector >= circuit.num_detectors
                )
                expected.append((flag, syndrome))
        assert list(zip(flags, syndromes, strict=True)) == expected
        return sorted(expected)

    # TEMPORARY until reading a DEM's targets through stim's Python API is as fast as parsing its
    # text: see circuits/stim_workarounds.md#sec-dem-targets.
    # Stim escapes "]" and line feeds in tags, but not other line breaks, such as a form feed.
    # Detector 0 flags qubit 2, and detectors 1 and 2 measure the stabilizers Z0 and Z1.
    circuit = stim.Circuit("R 0 1 2")
    targets = [stim.target_x(0), stim.target_x(2)]
    circuit.append("CORRELATED_ERROR", targets, 0.1, tag="a]b) D1 (")
    circuit.append("X_ERROR", [1], 0.1, tag=" D0\x0cerror(0.1) D2 ")
    circuit += stim.Circuit("M 2\nDETECTOR rec[-1]")
    stabilizers = [stim.PauliString("Z_"), stim.PauliString("_Z")]
    assert get_signatures(circuit, stabilizers, [0]) == [(0, 0b10), (1, 0b01)]

    # Qubits 0 to 64 hold |0>, with stabilizers Z0 to Z64.  Ancillas 65 to 76 give detectors 0 to
    # 11, and ancilla 77 gives observable 0.  Detectors 12 to 76 measure the stabilizers.  The
    # selected detectors 2, 10, 11, and 76 take flag bits 0 to 3, and detector 76 also measures Z64.
    circuit = stim.Circuit()
    circuit.append("R", range(78))
    circuit += stim.Circuit("CORRELATED_ERROR(0.1) X0 X64 X76\nX_ERROR(0.1) 75 67 65 77")
    circuit.append("M", range(65, 77))
    for jj in range(-12, 0):
        circuit.append("DETECTOR", [stim.target_rec(jj)])
    circuit += stim.Circuit("M 77\nOBSERVABLE_INCLUDE(0) rec[-1]")
    stabilizers = [stim.PauliString("_" * jj + "Z" + "_" * (64 - jj)) for jj in range(65)]
    assert get_signatures(circuit, stabilizers, [2, 10, 11, 76]) == [
        (0, 0),
        (0, 0),
        (0b1, 0),
        (0b10, 0),
        (0b1100, 1 + 2**64),
    ]


def test_existing_detectors_do_not_enter_the_syndrome() -> None:
    """A primitive fault that flips a detector of the circuit is judged by its output alone."""
    noise = "CORRELATED_ERROR(0.01) X0 X1 X2"
    detected = stim.Circuit(f"I 0 1\n{noise}\nM 2\nDETECTOR rec[-1]")
    result = circuits.certify_bounded_fault_propagation(detected, output_qubits=[0, 1])
    _assert_valid_counterexample(result, detected)
    undetected = circuits.certify_bounded_fault_propagation(
        stim.Circuit(f"I 0 1\n{noise}"), output_qubits=[0, 1]
    )
    assert result.counterexample == undetected.counterexample


def test_existing_observables_do_not_enter_the_syndrome() -> None:
    """A primitive fault that flips an observable is judged by its output error alone."""
    noise = "CORRELATED_ERROR(0.01) X1 X2\nM 2"  # an output error of Pauli weight one, and rec[-1]
    flipped = stim.Circuit(f"{noise}\nOBSERVABLE_INCLUDE(0) rec[-1]")
    result = circuits.certify_bounded_fault_propagation(flipped, output_qubits=[0, 1])
    assert result.detector_error_model.num_observables == 1
    plain = circuits.certify_bounded_fault_propagation(stim.Circuit(noise), output_qubits=[0, 1])
    assert result.certified and plain.certified


def test_primitive_faults_inside_repeat_blocks_are_certified() -> None:
    """Primitive faults in a loop count although Stim folds the loop into a repeat block."""
    looped = stim.Circuit("REPEAT 3 {\n    CORRELATED_ERROR(0.01) X0 X1\n}")
    # A loop without detectors keeps its error instructions in a repeat block, which would hide
    # them.
    readout = stim.Circuit("M 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    folded = (looped + readout).detector_error_model(approximate_disjoint_errors=True)
    assert any(instruction.type == "repeat" for instruction in folded)

    result = circuits.certify_bounded_fault_propagation(looped)
    written_out = circuits.certify_bounded_fault_propagation(looped.flattened())
    assert not result.certified and not written_out.certified
    _assert_valid_counterexample(result, looped)
    assert result.counterexample is not None and written_out.counterexample is not None
    assert result.counterexample.output_syndrome == written_out.counterexample.output_syndrome
    assert (
        result.counterexample.residual_weight_lower_bound
        == written_out.counterexample.residual_weight_lower_bound
    )


def test_circuit_without_error_mechanisms_certifies() -> None:
    """Deterministic nonzero measurements, repeats, and observables need no check."""
    circuit = stim.Circuit("""
        X 0
        REPEAT 2 {
            M 0
            DETECTOR rec[-1]
        }
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    result = circuits.certify_bounded_fault_propagation(circuit, output_qubits=[0])
    assert result.certified and result.state_stabilizers == (stim.PauliString("-Z"),)


def test_post_selection_can_accept_a_damaging_fault() -> None:
    """Two primitive faults that each fire the detector pass together, and damage four outputs."""
    circuit = stim.Circuit("""
        I 0 1 2 3 4
        CORRELATED_ERROR(0.01) X0 X1 X4
        CORRELATED_ERROR(0.01) X2 X3 X4
        M 4
        DETECTOR rec[-1]
    """)

    def certify(
        max_weight: int | None, post_select: bool | Sequence[int] = (0,)
    ) -> circuits.BoundedFaultPropagationCertificate:
        return circuits.certify_bounded_fault_propagation(
            circuit, output_qubits=[0, 1, 2, 3], post_select=post_select, max_weight=max_weight
        )

    # A primitive fault alone is not accepted, so the fault of both is the smallest violation.
    limited = certify(1)
    _assert_matches_brute_force(limited)
    assert limited.certified
    result = certify(2)
    _assert_matches_brute_force(result)
    _assert_valid_counterexample(result, circuit)
    assert result.counterexample is not None and result.counterexample.fault_indices == (0, 1)
    unlimited = certify(None).counterexample
    assert unlimited is not None and unlimited.fault_indices == (0, 1)

    # True selects every detector of the circuit, here detector 0, and False selects none.
    assert certify(2, True) == result
    unselected = certify(2, False)
    _assert_matches_brute_force(unselected)
    assert unselected.counterexample is not None and unselected.counterexample.fault_weight == 1
    default = circuits.certify_bounded_fault_propagation(circuit, output_qubits=[0, 1, 2, 3])
    assert default == certify(None, False)


def test_diagnostic_circuit_locates_counterexample_faults() -> None:
    """The diagnostic circuit has the certificate's DEM, so Stim can explain each fault in it."""
    circuit = stim.Circuit("""
        I 0 1 2 3 4
        CORRELATED_ERROR(0.01) X0 X1 X4
        CORRELATED_ERROR(0.01) X2 X3 X4
        M 4
    """)
    certificate = circuits.certify_bounded_fault_propagation(
        circuit, output_qubits=[0, 1, 2, 3], add_flags=True
    )
    diagnostic_circuit = certificate.diagnostic_circuit
    assert diagnostic_circuit.num_detectors == 1 + len(certificate.state_stabilizers)
    dem = diagnostic_circuit.detector_error_model(approximate_disjoint_errors=True)
    assert dem.flattened() == certificate.detector_error_model

    counterexample = certificate.counterexample
    assert counterexample is not None
    errors = [inst for inst in certificate.detector_error_model if inst.type == "error"]
    explained = diagnostic_circuit.explain_detector_error_model_errors(
        dem_filter=stim.DetectorErrorModel(
            "\n".join(str(errors[index]) for index in counterexample.fault_indices)
        )
    )
    offsets = {
        location.stack_frames[0].instruction_offset
        for explanation in explained
        for location in explanation.circuit_error_locations
    }
    assert offsets == {1, 2}


def test_certificate_prints_a_summary_and_locates_counterexample_faults() -> None:
    """A violation lists each fault's circuit location and the output error on the qubit indices."""
    circuit = stim.Circuit("""
        R 9
        I 0 1 2 3 4
        CORRELATED_ERROR(0.01) X0 X1 X4
        CORRELATED_ERROR(0.01) X2 X3 X4
        TICK
        M 4
    """)
    certificate = circuits.certify_bounded_fault_propagation(
        circuit, output_qubits=[3, 2, 1, 0, 9], add_flags=True
    )
    # The faults are listed in DEM order, and Stim names CORRELATED_ERROR by its alias E.  The
    # instruction indices point into the certified circuit.
    assert [circuit[index].name for index in (2, 3)] == ["E", "E"]
    header, faults, first, second, error, bound = str(certificate).splitlines()
    assert header == (
        "Bounded fault propagation violated at fault weight 2"
        " (CSS weight, post-selecting on 1 detector)"
    )
    assert faults == "  fault of weight 2:"
    # Each line names an error mechanism of the fault, by its index, and one circuit error of it.
    assert certificate.counterexample is not None
    labels, descriptions = zip(*(line.split(": ", 1) for line in (first, second)), strict=True)
    assert labels == tuple(
        f"    error mechanism {index}" for index in certificate.counterexample.fault_indices
    )
    assert set(descriptions) == {
        "X0 X1 X4 from E on qubits [0, 1, 4] at instruction 2, tick 0",
        "X2 X3 X4 from E on qubits [2, 3, 4] at instruction 3, tick 0",
    }
    for index, description in zip(certificate.counterexample.fault_indices, descriptions):
        ((location,),) = certificate.get_equivalent_error_mechanisms(index).values()
        assert f"at instruction {location.stack_frames[-1].instruction_offset}," in description
    assert error == "  output error, up to stabilizers: X on [3, 2, 1, 0], Z on []"
    lower_bound = certificate.counterexample.residual_weight_lower_bound
    assert bound == f"  residual weight >= {lower_bound} > fault weight 2"

    certified = circuits.certify_bounded_fault_propagation(stim.Circuit("X_ERROR(0.1) 0"))
    assert str(certified) == (
        "Bounded fault propagation certified up to any fault weight (CSS weight, no post-selection)"
    )
    limited = circuits.certify_bounded_fault_propagation(circuit, max_weight=1, add_flags=True)
    assert str(limited).startswith("Bounded fault propagation certified up to fault weight 1")


def test_error_mechanism_descriptions_name_measurements_and_loops() -> None:
    """Measurement flips and REPEAT iterations are named, and unplaced mechanisms shown as is."""

    def describe(circuit: stim.Circuit, error: str) -> str:
        explained = circuit.explain_detector_error_model_errors(
            dem_filter=stim.DetectorErrorModel(error), reduce_to_one_representative_error=True
        )
        return fault_propagation._describe_location(explained[0].circuit_error_locations[0])

    circuit = stim.Circuit("M(0.1) 0\nDETECTOR rec[-1]")
    assert describe(circuit, "error(0.1) D0") == (
        "flip of measurement 0 from M on qubits [0] at instruction 0, tick 0"
    )
    circuit = stim.Circuit("MPP(0.1) Z0*Z1\nDETECTOR rec[-1]")
    assert describe(circuit, "error(0.1) D0") == (
        "flip of measurement 0 from MPP on qubits [0, 1] at instruction 0, tick 0"
    )
    circuit = stim.Circuit("HERALDED_PAULI_CHANNEL_1(0, 0.1, 0, 0) 0\nDETECTOR rec[-1]")
    assert describe(circuit, "error(0.1) D0") == (
        "X0 flip of its herald from HERALDED_PAULI_CHANNEL_1 on qubits [0] at instruction 0, tick 0"
    )

    # Detector 5 is in iteration 1 of the outer loop and iteration 2 of the inner loop.
    nested = stim.Circuit("""
        REPEAT 2 {
            TICK
            REPEAT 3 {
                R 0
                X_ERROR(0.1) 0
                M 0
                DETECTOR rec[-1]
            }
        }
    """)
    assert describe(nested, "error(0.1) D5") == (
        "X0 from X_ERROR on qubits [0]"
        " at instruction 1 in iteration 2 of REPEAT instruction 1"
        " in iteration 1 of REPEAT instruction 0, tick 2"
    )

    # Stim finds no circuit error for an error mechanism of a noiseless circuit.  The describer then
    # shows the mechanism by Stim's text for its instruction, which has fewer digits than the DEM's.
    noiseless = SimpleNamespace(
        diagnostic_circuit=stim.Circuit("M 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]"),
        detector_error_model=stim.DetectorErrorModel("error(0.123456789012345) D0 D1"),
        post_selection_detectors=(),
        state_stabilizers=(),
    )
    describer = fault_propagation._ErrorMechanismDescriber(cast(Any, noiseless))
    unexplained = str(noiseless.detector_error_model[0])
    assert describer.describe([0]) == {0: unexplained}
    assert describer.get_equivalent_error_mechanisms(0) == {0: ()}

    # The count includes the circuit errors of equivalent mechanisms, even when Stim finds none for
    # the mechanism itself.
    noiseless.diagnostic_circuit.insert(0, stim.CircuitInstruction("X_ERROR", [1], [0.1]))
    noiseless.detector_error_model = stim.DetectorErrorModel(
        "error(0.123456789012345) D0 D1\nerror(0.1) D0"
    )
    noiseless.post_selection_detectors = (0,)
    describer = fault_propagation._ErrorMechanismDescriber(cast(Any, noiseless))
    assert describer.describe([0]) == {0: f"{unexplained} (+1 equivalent circuit error)"}


def test_flagged_circuit_with_permuted_signed_outputs() -> None:
    """With many flags, a signed Y stabilizer, and permuted outputs, only a damaging fault fails."""
    for damaging in (False, True):
        # Build a circuit whose errors each flip two of the outputs 0 to 2 and a nonempty set of the
        # flag qubits 5 to 8, plus the damaging fault in the damaging case.
        circuit = stim.Circuit()
        circuit.append("I", range(9))
        for flag in range(1, 16):
            for syndrome in (3, 5, 6):
                targets = [stim.target_x(jj) for jj in range(3) if (syndrome >> jj) & 1]
                targets += [stim.target_x(5 + jj) for jj in range(4) if (flag >> jj) & 1]
                circuit.append("CORRELATED_ERROR", targets, 0.001)
        if damaging:  # also flips the outputs on qubits 3 and 4, with the flag on qubit 5
            circuit.append("CORRELATED_ERROR", [stim.target_x(jj) for jj in (3, 4, 5)], 0.001)

        # Rotate the outputs to give a signed Y stabilizer, and measure the flags into detectors.
        circuit += stim.Circuit("H 0 1 2\nS 0 2\nX 0")
        circuit.append("M", range(5, 9))
        for jj in range(4):
            circuit.append("DETECTOR", [stim.target_rec(jj - 4)])

        # Certify the circuit, post-selecting on every flag.
        result = circuits.certify_bounded_fault_propagation(
            circuit, output_qubits=[2, 0, 4, 1, 3], post_select=range(4), max_weight=3
        )
        assert any("Y" in str(ss) for ss in result.state_stabilizers)
        assert any(ss.sign == -1 for ss in result.state_stabilizers)
        assert result.certified != damaging
        if damaging:
            # The counterexample's fault_indices index the error instructions of the DEM.
            _assert_valid_counterexample(result, circuit)


def test_steane_preparation_meets_css_weight_but_not_physical_weight() -> None:
    """Steane preparation meets the bound for CSS weight, not for physical weight."""
    circuit = circuits.DepolarizingNoiseModel(1e-3).noisy_circuit(
        stim.Circuit("""
            H 0 2 4
            CX 0 3 2 1 4 5
            CX 0 1 2 6 4 3
            CX 2 5 3 6
            H 7
            CZ 7 1 7 3 7 5
            MX 7
            DETECTOR rec[-1]
        """)
    )

    def certify(css_weight: bool | None) -> circuits.BoundedFaultPropagationCertificate:
        return circuits.certify_bounded_fault_propagation(
            circuit, output_qubits=range(7), post_select=[0], css_weight=css_weight
        )

    # By default, the certificate of this CSS state preparation uses CSS weight, for which the
    # preparation meets the bound.
    css = certify(None)
    _assert_matches_brute_force(css)
    assert css.certified and css.css_weight is True
    # The default outputs are qubits 0-6: the flag qubit 7 is measured.
    assert circuits.certify_bounded_fault_propagation(circuit, post_select=[0]) == css

    # For physical weight, it violates the bound.
    physical = certify(False)
    _assert_matches_brute_force(physical)
    assert physical.css_weight is False
    _assert_valid_counterexample(physical, circuit)
    failure = physical.counterexample
    assert failure is not None

    # Every Pauli of Pauli weight at most one has a different syndrome, so every error with this
    # syndrome has Pauli weight above one.
    stabilizers = physical.state_stabilizers
    for qubit, pauli in itertools.product(range(7), "IXYZ"):
        candidate = stim.PauliString(7)
        candidate[qubit] = pauli
        syndrome = tuple(int(not candidate.commutes(ss)) for ss in stabilizers)
        assert syndrome != failure.output_syndrome


def test_the_connected_cluster_method_finds_the_only_violation() -> None:
    """The connected-cluster search, like the Brouwer-Zimmermann search, finds the one violation."""
    # Two primitive faults that each fire the detector pass only together, so the search must
    # combine them.
    circuit = stim.Circuit("""
        I 0 1 2 3 4
        CORRELATED_ERROR(0.01) X0 X1 X4
        CORRELATED_ERROR(0.01) X2 X3 X4
        M 4
        DETECTOR rec[-1]
    """)
    brouwer_zimmermann, automatic, connected_cluster = (
        circuits.certify_bounded_fault_propagation(
            circuit, output_qubits=[0, 1, 2, 3], post_select=[0], css_weight=False, method=method
        )
        for method in ("brouwer_zimmermann", "auto", "connected_cluster")
    )
    assert automatic == brouwer_zimmermann
    _assert_valid_counterexample(connected_cluster, circuit)
    bz_counterexample = brouwer_zimmermann.counterexample
    cc_counterexample = connected_cluster.counterexample
    assert bz_counterexample is not None and cc_counterexample is not None
    assert cc_counterexample.fault_indices == bz_counterexample.fault_indices == (0, 1)
    assert cc_counterexample.residual_weight_lower_bound == cc_counterexample.fault_weight + 1

    # The +1 eigenstate of Y is not CSS, so the connected-cluster search cannot weigh its errors by
    # CSS weight, but the Brouwer-Zimmermann search, which "auto" takes, can.  This shows that
    # ``method`` reaches the coset searches.
    y_state = stim.Circuit("H 0\nS 0")
    with pytest.raises(ValueError, match="only on CSS states"):
        circuits.certify_bounded_fault_propagation(
            y_state, css_weight=True, method="connected_cluster"
        )
    assert circuits.certify_bounded_fault_propagation(
        y_state, css_weight=True, method="auto"
    ).certified


def test_the_method_is_checked_before_the_circuit_and_accepts_every_coset_method() -> None:
    """Every coset method passes the method check, and other names fail it before the circuit.

    The output qubit of this circuit is entangled with a measured qubit, so the analysis of the
    circuit finds no definite state.
    """
    circuit = stim.Circuit("H 0\nCX 0 1\nM 1")
    for method in typing.get_args(CosetMethod):
        with pytest.raises(ValueError, match="definite pure"):
            circuits.certify_bounded_fault_propagation(circuit, method=method)
    # A distance method is not a coset method.
    with pytest.raises(ValueError, match="coset"):
        circuits.certify_bounded_fault_propagation(circuit, method=cast(Any, "brute_force"))


def test_added_flags_match_explicit_flag_detectors() -> None:
    """Bare measurements become flag detectors, and addressed measurements do not."""
    body = """
        I 0 1 2 3 4
        CORRELATED_ERROR(0.01) X0 X1 X4
        CORRELATED_ERROR(0.01) X2 X3 X4
        M 4
    """

    def certify(
        circuit: stim.Circuit,
        post_select: bool | Sequence[int] | None,
        add_flags: bool,
    ) -> circuits.BoundedFaultPropagationCertificate:
        return circuits.certify_bounded_fault_propagation(
            circuit, post_select=post_select, add_flags=add_flags
        )

    explicit = stim.Circuit(body + "DETECTOR rec[-1]")
    reference = certify(explicit, [0], add_flags=False)
    assert not reference.certified and reference.counterexample is not None
    assert reference.counterexample.fault_weight == 2
    # The added flag is detector 0, so these all select it.
    for post_select in (None, True, [0], [-1]):
        assert certify(stim.Circuit(body), post_select, add_flags=True) == reference
    # The measurement is already addressed, so there is no flag to select and a primitive fault
    # alone fails.
    unflagged = certify(explicit, None, add_flags=True)
    assert unflagged.counterexample is not None and unflagged.counterexample.fault_weight == 1
    assert reference.post_selection_detectors == (0,) and unflagged.post_selection_detectors == ()
    # The added flag follows the circuit's own detectors, and a selection lists each detector once,
    # in increasing order.
    with_detector = stim.Circuit(body + "M 3\nDETECTOR rec[-1]")
    selections: list[tuple[bool | Sequence[int] | None, tuple[int, ...]]] = [
        (None, (1,)),
        (False, ()),
        ([-1], (1,)),
        (True, (0, 1)),
        ([1, 0, -1], (0, 1)),
    ]
    for selection, expected in selections:
        certificate = certify(with_detector, selection, add_flags=True)
        assert certificate.post_selection_detectors == expected


# Output qubits 0-3 start in |0000>, and post-selection on detector 0 checks qubit 4.  The error
# X0 X1 passes post-selection alone and leaves an error of weight two.  The errors X0 X1 X2 X4 and
# X0 X1 X2 X4 X5 fire detector 0, and the second also fires detector 1, which is not post-selected.
# Two instructions produce X3 X4, which also fires detector 0.
_VIOLATING_CIRCUIT = """
    R 0 1 2 3 4 5
    CORRELATED_ERROR(0.01) X0 X1
    CORRELATED_ERROR(0.01) X0 X1 X2 X4
    CORRELATED_ERROR(0.01) X0 X1 X2 X4 X5
    CORRELATED_ERROR(0.01) X3 X4
    CORRELATED_ERROR(0.01) X3 X4
    M 4 5
    DETECTOR rec[-2]
    DETECTOR rec[-1]
"""


def _list_violations(
    circuit: stim.Circuit, max_weight: int | None, **settings: Any
) -> circuits.BoundedFaultPropagationCertificate:
    """Certify a circuit up to a fault weight, with every minimal violation as a counterexample."""
    return circuits.certify_bounded_fault_propagation(
        circuit, max_weight=max_weight, max_counterexamples=None, **settings
    )


def _error_index(result: circuits.BoundedFaultPropagationCertificate, detectors: set[int]) -> int:
    """The index of the error mechanism of a result's DEM that flips exactly these detectors."""
    return _primitive_fault_detectors(result).index(detectors)


def test_violating_faults_are_listed_once_for_each_set_of_equivalent_faults() -> None:
    """Each violating fault is listed once, with its equivalent mechanisms and circuit errors."""
    circuit = stim.Circuit(_VIOLATING_CIRCUIT)
    result = _list_violations(circuit, max_weight=3, post_select=[0])

    # Detectors 2-5 measure the stabilizers Z0-Z3.  The errors on qubits 0-2 and 4 differ only in
    # detector 1, which is not post-selected, so they are equivalent, and the listed fault of fault
    # weight two stands for both of the faults that contain one of them.
    single = _error_index(result, {2, 3})
    flagged = _error_index(result, {0, 2, 3, 4})
    equivalent = _error_index(result, {0, 1, 2, 3, 4})
    repeated = _error_index(result, {0, 5})
    pairs = [{flagged, repeated}, {equivalent, repeated}]

    def assert_listed(listing: circuits.BoundedFaultPropagationCertificate) -> None:
        """Check that a listing has the one violation of fault weight one, then one of the pairs."""
        assert len(listing.counterexamples) == 2
        assert listing.counterexamples[0].fault_indices == (single,)
        assert set(listing.counterexamples[1].fault_indices) in pairs
        for violation in listing.counterexamples:
            _assert_valid_violation(listing, violation, circuit)

    assert_listed(result)
    default = circuits.certify_bounded_fault_propagation(circuit, post_select=[0]).counterexample
    assert default is not None and default.fault_indices == (single,)

    # The equivalent error mechanisms, in increasing order, and the instructions of the circuit
    # errors behind them.
    def instructions(index: int) -> dict[int, list[int]]:
        errors = result.get_equivalent_error_mechanisms(index)
        return {
            jj: sorted(location.stack_frames[-1].instruction_offset for location in locations)
            for jj, locations in errors.items()
        }

    assert list(result.get_equivalent_error_mechanisms(equivalent)) == sorted([flagged, equivalent])
    assert instructions(equivalent) == {flagged: [2], equivalent: [3]}
    assert instructions(repeated) == {repeated: [4, 5]}
    for index in (-1, len(_primitive_fault_detectors(result))):
        with pytest.raises(IndexError, match="no error mechanism"):
            result.get_equivalent_error_mechanisms(index)
    for invalid in (True, 1.0):
        with pytest.raises(TypeError, match="integer"):
            result.get_equivalent_error_mechanisms(cast(Any, invalid))

    # The connected-cluster search lists faults equivalent to those above, with the smallest bounds
    # it can give.
    clustered = _list_violations(circuit, max_weight=3, post_select=[0], method="connected_cluster")
    assert_listed(clustered)
    for violation in clustered.counterexamples:
        assert violation.residual_weight_lower_bound == violation.fault_weight + 1

    # Post-selected on detector 1 too, the errors on qubits 0-2 and 4 are not equivalent.
    result = _list_violations(circuit, max_weight=3, post_select=[0, 1])
    assert list(result.get_equivalent_error_mechanisms(flagged)) == [flagged]


def test_violating_faults_print_their_circuit_errors_and_equivalents() -> None:
    """The printout locates each error mechanism, and counts its other equivalent circuit errors."""
    circuit = stim.Circuit(_VIOLATING_CIRCUIT)
    lines = str(_list_violations(circuit, max_weight=2, post_select=[0])).splitlines()
    assert lines[:2] == [
        (
            "Bounded fault propagation violated (CSS weight, post-selecting on 1 detector):"
            " 2 inequivalent minimal violations of fault weight at most 2"
        ),
        "  fault of weight 1:",
    ]
    assert lines[2].endswith(": X0 X1 from E on qubits [0, 1] at instruction 1, tick 0")
    assert lines[3:6] == [
        "  output error, up to stabilizers: X on [0, 1], Z on []",
        "  residual weight >= 2 > fault weight 1",
        "  fault of weight 2:",
    ]
    # Either of the equivalent error mechanisms can stand for both, in either order, and either of
    # the identical errors on qubits 3 and 4 can stand for both of them.
    first, second = sorted(line.split(": ", 1)[1] for line in lines[6:8])
    assert first.startswith("X0 X1 X2 X4") and first.endswith("(+1 equivalent circuit error)")
    assert second.startswith("X3 X4 from E on qubits [3, 4] at instruction ")
    assert second.endswith(", tick 0 (+1 equivalent circuit error)")
    assert lines[8:] == [
        "  output error, up to stabilizers: X on [0, 1, 2, 3], Z on []",
        "  residual weight >= 4 > fault weight 2",
    ]


def test_copies_of_an_error_mechanism_share_their_circuit_errors() -> None:
    """The two iterations of a REPEAT block give two copies of one error mechanism."""
    circuit = stim.Circuit("R 0 1 2\nREPEAT 2 {\n    CORRELATED_ERROR(0.01) X0 X1 X2\n}")
    result = _list_violations(circuit, max_weight=1)
    errors = result.get_equivalent_error_mechanisms(0)
    assert {index: len(locations) for index, locations in errors.items()} == {0: 2, 1: 2}
    lines = str(result).splitlines()
    assert lines[0].endswith(": 1 inequivalent minimal violation of fault weight at most 1")
    assert lines[1] == "  fault of weight 1:"
    index = result.counterexamples[0].fault_indices[0]
    assert lines[2].startswith(f"    error mechanism {index}: X0 X1 X2 from E")
    assert lines[2].endswith("(+1 equivalent circuit error)")


def test_equivalent_error_mechanisms_flip_the_same_stabilizer_detectors() -> None:
    """Observables do not decide equivalence, but the detector of each stabilizer does."""
    # The error X0 X1 matches X0 X1 X4 up to the observable, and each other error differs from
    # X0 X1 or X1 in the detector of one stabilizer.
    circuit = stim.Circuit("""
        R 0 1 2 3 4
        CORRELATED_ERROR(0.01) X0 X1
        CORRELATED_ERROR(0.01) X0 X1 X4
        CORRELATED_ERROR(0.01) X1
        CORRELATED_ERROR(0.01) X0
        CORRELATED_ERROR(0.01) X1 X2
        CORRELATED_ERROR(0.01) X1 X3
        M 4
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    result = _list_violations(circuit, max_weight=1)
    classes = set()
    for index in range(result.detector_error_model.num_errors):
        errors = result.get_equivalent_error_mechanisms(index)
        offsets = [
            loc.stack_frames[-1].instruction_offset for locs in errors.values() for loc in locs
        ]
        classes.add(tuple(sorted(offsets)))
    assert classes == {(1, 2), (3,), (4,), (5,), (6,)}


def test_listings_take_the_settings_of_a_certification() -> None:
    """Added flags, the Pauli weight, and the output qubits work for a listing as by default."""
    circuit = stim.Circuit(
        _VIOLATING_CIRCUIT.replace("    DETECTOR rec[-2]\n    DETECTOR rec[-1]\n", "")
    )
    settings: dict[str, Any] = {
        "add_flags": True,
        "css_weight": False,
        "output_qubits": [3, 2, 1, 0],
    }
    result = _list_violations(circuit, max_weight=2, **settings)
    certificate = circuits.certify_bounded_fault_propagation(circuit, **settings)
    assert result.post_selection_detectors == certificate.post_selection_detectors == (0, 1)
    assert result.css_weight is False and result.output_qubits == (3, 2, 1, 0)
    # The error X0 X1 is the only violation of fault weight one.
    assert certificate.counterexample is not None
    assert result.counterexamples[0].fault_indices == certificate.counterexample.fault_indices

    # The error X0 Z1 on |0+> violates the bound at fault weight 1 by physical weight only.
    circuit = stim.Circuit("R 0 1\nH 1\nCORRELATED_ERROR(0.01) X0 Z1")
    assert not _list_violations(circuit, max_weight=1).counterexamples
    physical = _list_violations(circuit, max_weight=1, css_weight=False)
    assert [violation.fault_indices for violation in physical.counterexamples] == [(0,)]


def test_certificates_give_the_equivalent_circuit_errors_of_their_counterexamples() -> None:
    """A certificate's printout counts the equivalent circuit errors that its method lists."""
    circuit = stim.Circuit(_VIOLATING_CIRCUIT.replace("CORRELATED_ERROR(0.01) X0 X1\n", "", 1))
    certificate = circuits.certify_bounded_fault_propagation(circuit, post_select=[0])
    listing = _list_violations(circuit, max_weight=1, post_select=[0])
    assert certificate.counterexample is not None and not listing.counterexamples
    for index in certificate.counterexample.fault_indices:
        # Two circuit errors produce each error mechanism of the fault or one equivalent to it.
        errors = certificate.get_equivalent_error_mechanisms(index)
        assert sum(len(locations) for locations in errors.values()) == 2
        assert errors == listing.get_equivalent_error_mechanisms(index)
    with pytest.raises(IndexError, match="no error mechanism"):
        certificate.get_equivalent_error_mechanisms(-1)
    first, second = sorted(line.split(": ", 1)[1] for line in str(certificate).splitlines()[2:4])
    assert first.endswith("(+1 equivalent circuit error)")
    assert second.startswith("X3 X4 from E on qubits [3, 4] at instruction ")
    assert second.endswith(", tick 0 (+1 equivalent circuit error)")


def test_printed_results_can_be_pickled_and_copied() -> None:
    """Printing caches Stim objects that cannot be pickled, which copies leave out."""
    circuit = stim.Circuit(_VIOLATING_CIRCUIT)
    certificate = circuits.certify_bounded_fault_propagation(circuit, post_select=[0])
    listing = _list_violations(circuit, max_weight=2, post_select=[0])
    for result in (certificate, listing):
        printout = str(result)
        pickled = pickle.loads(pickle.dumps(result))  # noqa: S301 - trusted in-memory round trip
        for duplicate in (pickled, copy.deepcopy(result)):
            assert duplicate == result and str(duplicate) == printout


@pytest.mark.parametrize("limit, error", [(True, TypeError), (1.0, TypeError), (0, ValueError)])
def test_max_counterexamples_is_a_positive_integer_or_none(
    limit: object, error: type[Exception]
) -> None:
    """``max_counterexamples`` is checked as ``max_weight`` is."""
    circuit = stim.Circuit(_VIOLATING_CIRCUIT)
    with pytest.raises(error, match="max_counterexamples"):
        circuits.certify_bounded_fault_propagation(circuit, max_counterexamples=cast(Any, limit))


# Each error leaves an error of weight two, with its own syndrome.
_SEPARATE_VIOLATIONS_CIRCUIT = """
    R 0 1 2
    CORRELATED_ERROR(0.01) X0 X1
    CORRELATED_ERROR(0.01) X1 X2
    CORRELATED_ERROR(0.01) X0 X2
"""


def test_a_limit_caps_the_number_of_minimal_violations() -> None:
    """With a limit of N, a certificate holds N inequivalent minimal violations, and says so."""
    circuit = stim.Circuit(_SEPARATE_VIOLATIONS_CIRCUIT)
    every = _list_violations(circuit, None)
    violations = {(0,), (1,), (2,)}
    listed = [counterexample.fault_indices for counterexample in every.counterexamples]
    assert sorted(listed) == sorted(violations)
    assert str(every).splitlines()[0] == (
        "Bounded fault propagation violated (CSS weight, no post-selection):"
        " 3 inequivalent minimal violations"
    )
    # Without post-selection, the limit on the fault weight changes only the printout.
    for limit in (2, 3):
        capped = circuits.certify_bounded_fault_propagation(
            circuit, max_weight=1, max_counterexamples=limit
        )
        kept = {counterexample.fault_indices for counterexample in capped.counterexamples}
        assert len(capped.counterexamples) == len(kept) == limit and kept <= violations
        assert capped.max_counterexamples == limit
        header = str(capped).splitlines()[0]
        lightest = f"{limit} of the lightest inequivalent minimal violations"
        assert header.endswith(f": {lightest} of fault weight at most 1")

    # By default, a certificate holds a smallest violation, as its one counterexample.
    certificate = circuits.certify_bounded_fault_propagation(circuit)
    assert certificate.counterexample is not None
    assert certificate.counterexamples == (certificate.counterexample,)
    assert certificate.counterexample.fault_indices in violations
    assert str(certificate).splitlines()[0] == (
        "Bounded fault propagation violated at fault weight 1 (CSS weight, no post-selection)"
    )


def test_certificates_keep_their_first_counterexample() -> None:
    """``counterexample`` is the first of ``counterexamples``, also in older certificates."""
    certificate = circuits.certify_bounded_fault_propagation(stim.Circuit(_VIOLATING_CIRCUIT))
    counterexample = certificate.counterexample
    assert counterexample is not None
    fields = {
        field.name: getattr(certificate, field.name) for field in dataclasses.fields(certificate)
    }

    # Built, pickled, or replaced by the fields that it had before ``counterexamples`` existed, a
    # certificate with ``max_counterexamples`` 1 takes ``counterexamples`` from ``counterexample``.
    del fields["counterexamples"], fields["max_counterexamples"]
    older = circuits.BoundedFaultPropagationCertificate(**fields)
    assert older.counterexamples == (counterexample,) and older.max_counterexamples == 1
    unpickled = object.__new__(circuits.BoundedFaultPropagationCertificate)
    unpickled.__setstate__(fields)
    assert unpickled == certificate
    replaced = dataclasses.replace(certificate, counterexample=None)
    assert replaced.certified and replaced.counterexamples == ()
    with pytest.raises(ValueError, match="at most max_counterexamples"):
        dataclasses.replace(certificate, counterexamples=(counterexample, counterexample))

    # With more counterexamples, inconsistent ones are rejected.
    listing = _list_violations(stim.Circuit(_SEPARATE_VIOLATIONS_CIRCUIT), None)
    with pytest.raises(ValueError, match="first of counterexamples"):
        dataclasses.replace(listing, counterexample=None)
    with pytest.raises(ValueError, match="at most max_counterexamples"):
        dataclasses.replace(listing, max_counterexamples=2)


def test_one_counterexample_comes_from_the_search_for_a_smallest_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """By default, the certifier searches for a smallest violation, rather than listing all."""
    # Error mechanisms 0 and 3 flip the flag on qubit 4, as do 1 and 2, and each pair leaves an
    # error of weight three or four.
    circuit = stim.Circuit("""
        R 0 1 2 3 4
        CORRELATED_ERROR(0.01) X0 X1 X4
        CORRELATED_ERROR(0.01) X2 X4
        CORRELATED_ERROR(0.01) X2 X3 X4
        CORRELATED_ERROR(0.01) X0 X4
        M 4
        DETECTOR rec[-1]
    """)
    searches: list[str] = []
    for name in ("find_smallest_violation", "find_all_violations"):
        search = getattr(fault_propagation, name)

        def record(*args: Any, _name: str = name, _search: Any = search, **kwargs: Any) -> Any:
            searches.append(_name)
            return _search(*args, **kwargs)

        monkeypatch.setattr(fault_propagation, name, record)
    certificate = circuits.certify_bounded_fault_propagation(circuit, post_select=True)
    listing = _list_violations(circuit, None, post_select=True)
    assert searches == ["find_smallest_violation", "find_all_violations"]
    assert certificate.counterexample is not None and certificate.counterexample.fault_weight == 2
    assert listing.counterexamples[0].fault_weight == 2


def test_invalid_post_selection_is_rejected() -> None:
    """Selections are None, a bool, or integer indices of selectable detectors."""
    circuit = stim.Circuit("I 0\nCORRELATED_ERROR(0.01) X0\nM 1\nDETECTOR rec[-1]")

    def certify(
        post_select: object, add_flags: bool = False
    ) -> circuits.BoundedFaultPropagationCertificate:
        return circuits.certify_bounded_fault_propagation(
            circuit,
            output_qubits=[0],
            add_flags=add_flags,
            post_select=cast(Collection[int], post_select),
        )

    for valid in (None, True, False, [0], [-1], [0, -1], range(1), [np.int64(0)]):
        assert certify(valid).certified
    for wrong_type in ("flags", [0.5], [False], 0):
        with pytest.raises(TypeError, match="post_select"):
            certify(wrong_type)
    for wrong_value in ([1], [-2]):
        with pytest.raises(ValueError, match=r"post[_-]select"):
            certify(wrong_value)


@pytest.mark.parametrize("css_weight", [np.bool_(True), 1, 0])
def test_invalid_css_weight_is_rejected(css_weight: object) -> None:
    """Only bool and None are accepted, so a numpy boolean or an integer is rejected."""
    with pytest.raises(TypeError, match="css_weight"):
        circuits.certify_bounded_fault_propagation(
            stim.Circuit("I 0"), output_qubits=[0], css_weight=cast(bool, css_weight)
        )


@pytest.mark.parametrize(
    ("max_weight", "error"), [(0, ValueError), (True, TypeError), (1.5, TypeError)]
)
def test_invalid_max_weight_is_rejected(max_weight: object, error: type[Exception]) -> None:
    """The limit must be a positive integer or None, and a bool is not an integer here."""
    circuit = stim.Circuit("I 0")
    with pytest.raises(error, match="max_weight"):
        circuits.certify_bounded_fault_propagation(
            circuit, output_qubits=[0], max_weight=cast(int, max_weight)
        )
    result = circuits.certify_bounded_fault_propagation(
        circuit, output_qubits=[0], max_weight=cast(int, np.int64(2))
    )
    assert result.max_weight == 2 and type(result.max_weight) is int


@pytest.mark.parametrize(
    ("memory_limit", "error"), [(0, ValueError), (True, TypeError), (1.5, TypeError)]
)
def test_invalid_memory_limit_is_rejected(memory_limit: object, error: type[Exception]) -> None:
    """The memory limit must be a positive integer, and a bool is not an integer here."""
    with pytest.raises(error, match="memory_limit"):
        circuits.certify_bounded_fault_propagation(
            stim.Circuit("I 0"), output_qubits=[0], memory_limit=cast(int, memory_limit)
        )


@pytest.mark.parametrize(
    ("outputs", "error"),
    [
        (0, TypeError),
        ([True], TypeError),
        ([0.5], TypeError),
        ([], ValueError),
        ([0, 0], ValueError),
        ([1], ValueError),
        ([-1], ValueError),
    ],
)
def test_invalid_output_qubits_are_rejected(outputs: object, error: type[Exception]) -> None:
    """Output qubits must be a nonempty sequence of distinct in-range integers."""
    with pytest.raises(error, match="output_qubits"):
        circuits.certify_bounded_fault_propagation(
            stim.Circuit("I 0"), output_qubits=cast(Sequence[int], outputs)
        )


def test_unsupported_circuits_and_detectors_are_rejected() -> None:
    """Mixed or random outputs and nondeterministic annotations raise."""
    certify = circuits.certify_bounded_fault_propagation
    # An output entangled with an unselected qubit, and an output that was measured.
    for text in ("H 0\nCX 0 1", "H 0\nM 0"):
        with pytest.raises(ValueError):
            certify(stim.Circuit(text), output_qubits=[0])
    assert certify(stim.Circuit("H 0\nCX 0 1"), output_qubits=[0, 1]).certified
    assert certify(stim.Circuit("H 0\nM 1"), output_qubits=[0]).certified
    # Random detectors and observables on qubits other than the output.
    for text in (
        "H 1\nM 1\nDETECTOR rec[-1]",
        "H 1\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]",
    ):
        with pytest.raises(ValueError):
            certify(stim.Circuit(text), output_qubits=[0])
    assert certify(stim.Circuit("H 1\nM 1"), output_qubits=[0]).certified
    # A random measurement is also nondeterministic as an added flag detector.
    with pytest.raises(ValueError):
        certify(stim.Circuit("H 1\nM 1"), output_qubits=[0], add_flags=True)
    # There are no unmeasured qubits to default to.
    with pytest.raises(ValueError):
        certify(stim.Circuit("H 0\nM 0"))
    assert certify(stim.Circuit("H 0\nM 0\nI 1")).output_qubits == (1,)
