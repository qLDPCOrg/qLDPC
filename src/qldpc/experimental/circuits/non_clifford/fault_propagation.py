# SPDX-License-Identifier: Apache-2.0

"""Exact certification of bounded fault propagation in Clifford+T state-preparation circuits."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Sequence

import stim

from qldpc.circuits._post_selection import get_flag_detectors, get_selected_detectors
from qldpc.circuits.bookkeeping import DetectorRecord
from qldpc.circuits.certification.fault_propagation import (
    _count,
    _describe_settings,
    _get_unmeasured_qubits,
    _validate_output_qubits,
)
from qldpc.codes.distance import CosetMethod
from qldpc.codes.distance._method_names import validate_method

from ._fault_analysis import FaultAnalyzer
from ._fault_violations import FaultViolations, _get_positive_integer, find_violations
from ._positive_search import proves_bound
from .circuit_error_propagation import (
    CircuitErrorPropagationTable,
    _get_measured_qubits,
    get_circuit_error_propagation_table,
)
from .fault_analysis import SyndromeSector
from .output_code import NondeterministicQubitError

####################################################################################################
# bounded fault propagation certification


def certify_bounded_fault_propagation(
    state_prep_circuit: stim.Circuit,
    *,
    max_weight: int,
    add_flags: bool = False,
    post_select: bool | Collection[int] | None = None,
    css_weight: bool | None = None,
    output_qubits: Sequence[int] | None = None,
    max_counterexamples: int | None = 1,
    method: CosetMethod = "auto",
) -> BoundedFaultPropagationCertificate:
    """Certify bounded fault propagation in a noisy Clifford+T state-preparation circuit.

    Fault-tolerant state preparation requires that a few faults cannot leave an error on the
    prepared state that is too heavy for later error correction.  This function checks accepted
    faults of up to ``max_weight`` circuit errors.  It decides exactly whether each such fault
    leaves a residual error no heavier than the fault itself.  It is the counterpart of
    ``qldpc.circuits.certify_bounded_fault_propagation`` for circuits with π/4 rotations, encoded
    as described in ``circuit_error_propagation``.  The :guide:`guide to the certifier
    <experimental/circuits/non_clifford/certification.md>` proves that its search is exact.

    Supply the circuit up to the point where it hands the prepared state to the rest of an
    algorithm, with its verification and flag measurements.  The certificate concerns the quantum
    state of the output qubits at that point, not a later computation or its readout.  A pass does
    not show which logical state the circuit prepares.  It says nothing about faults of more than
    ``max_weight`` circuit errors, or noise that the circuit does not model.  If the prepared state
    is not a stabilizer state, the certifier requires the distance of the code defined by its Pauli
    stabilizer group to exceed twice ``max_weight`` (see Requirements).  For a stabilizer state,
    including a logical stabilizer state, the certifier skips this distance check.

    **Faults.**  Circuit errors and channels are those of ``get_circuit_error_propagation_table``.
    A fault of weight ``w`` consists of ``w`` circuit errors on distinct channels.  The analysis
    applies these errors and no others.

    **Branches.**  The analysis works on the deferred-measurement form of the circuit (see
    ``get_circuit_error_propagation_table``), in which measurement records are held by qubits that
    are measured at the end.  It projects the state that a fault leaves onto outcomes of these
    Pauli operators: the post-selected detectors, ``Z`` on each qubit outside the output qubits,
    and the stabilizers of the prepared state.  A branch of the fault is a choice of outcomes with
    a nonzero projection, in which no post-selected detector fires.  A fault can have several
    branches even if the circuit measures nothing.  Its branches are equally likely, and its
    acceptance probability is their total probability, which is not the probability of the fault
    under the noise model.  A fault is accepted if it has a branch.

    **Residual weight.**  We use either the physical weight of a Pauli string (the number of
    qubits it acts on nontrivially) or its CSS weight ``max(|x|, |z|)``, where ``x`` and ``z`` are
    its X and Z parts.  Let ``|ψ>`` be the noiseless state of the output qubits, and ``V_r`` the
    span of the states ``E|ψ>`` for Pauli strings ``E`` of Pauli weight at most ``r``.  The residual
    weight of an accepted fault is the least ``r`` such that the projected state of the output
    qubits on each branch lies in ``V_r``.  Fault propagation is bounded up to ``max_weight`` if
    every accepted fault of weight ``w <= max_weight`` has residual weight at most ``w``.

    **Counterexamples.**  A violation is an accepted fault whose residual weight exceeds its fault
    weight.  ``CircuitErrorPropagationTable.get_merged_circuit_errors`` groups interchangeable
    circuit errors into classes.  Two faults are equivalent if they contain the same number of
    errors from each class.  Unless a sufficient test proves the full bound, the search checks
    weights in increasing order from 1 to ``max_weight``.  At the first failing weight it reports
    only one example from each group of equivalent violations it finds.  It stops once it has found
    ``max_counterexamples`` inequivalent violations or has finished checking that weight.

    **Requirements.**  The circuit must meet these requirements:

    - The end-frame axes of its π/4 rotations commute (see ``get_output_code``).
    - Without noise, every detector is deterministic, including those that are not post-selected.
    - Without noise, every qubit of the deferred-measurement form outside the output qubits ends in
      a ``Z`` eigenstate.  These qubits include those that hold measurement records, so every
      measurement must have a deterministic outcome, not only every detector.  They also include
      the qubits that resets discard, so every reset must act on a qubit in a ``Z`` eigenstate.
    - For a nonstabilizer state, the certifier computes the distance of the code defined by the
      state's Pauli stabilizer group.  This distance must exceed twice ``max_weight``.

    The search time can grow exponentially with ``max_weight``.  The certifier raises an error
    rather than returning a partial result if an accepted fault that it analyzes has more than
    ``2**10`` branches or if it needs a candidate listing that would take too much memory.

    Args:
        state_prep_circuit: Noisy Stim Clifford+T circuit starting in Stim's all-zero state.

    Keyword args:
        max_weight: The largest fault weight to check, a positive integer.  It has no default.
        add_flags: Whether to add a flag detector for each measurement that no detector or
            observable addresses, as in ``qldpc.circuits.get_state_prep_diagnostic_circuit``.  By
            default, ``post_select`` then selects these flag detectors.  Default: False.
        post_select: The detectors to post-select on, among the circuit's own detectors followed by
            any added flag detectors: None for exactly the added flag detectors, True for all of
            these detectors, False for none, or a collection of their indices (negative indices
            count back from the last detector).  Default: None.
        css_weight: True to choose CSS weight as the Pauli weight, or False to choose physical
            weight.  Default: CSS weight if the stabilizer group of the prepared state is generated
            by pure-X and pure-Z Pauli strings, and physical weight otherwise.
        output_qubits: Distinct indices of the output qubits, at least one.  The Pauli strings of
            the certificate's ``state_stabilizers`` act on them in this order.  No output qubit may
            hold a measurement record in the deferred-measurement form.  For example, an ``M``
            measurement after which nothing acts on its qubit measures that qubit in place, so the
            qubit holds the record.  ``MR`` and ``MPP`` instead copy the record onto a fresh qubit,
            and ``MR`` then resets its qubit.  Default: all qubits that the circuit acts on and
            never measures, in increasing order.
        max_counterexamples: The largest number of counterexamples to report, a positive integer,
            or None for all violations of the first fault weight that has any.  Default: 1.
        method: The algorithm for finding residual weights exactly: ``"auto"`` (the default),
            ``"brouwer_zimmermann"``, or ``"connected_cluster"`` (see
            :data:`~qldpc.codes.distance.CosetMethod`).  It does not change the result.

    Returns:
        A certificate of bounded fault propagation up to ``max_weight``, which includes
        counterexamples if applicable.

    Raises:
        TypeError: If ``max_weight`` is missing or is not an integer, which a bool is not here, if
            ``max_counterexamples`` is neither an integer nor None, if ``css_weight`` is not a bool
            or None, or if ``output_qubits`` or ``post_select`` has an invalid type, such as a
            string or a non-integer index.
        ValueError: If ``max_weight`` or ``max_counterexamples`` is not positive, if
            ``output_qubits`` is empty, repeats a qubit, has an index out of range, or has a qubit
            that holds a measurement record, if ``output_qubits`` is None and the circuit acts on no
            qubit that it never measures, if ``post_select`` has an index out of range, if
            ``method`` is unknown, if a detector or observable refers to a record that no earlier
            measurement produced, or if ``get_circuit_error_propagation_table`` does not support the
            circuit otherwise.
        OutputCodeError: If two end-frame axes anticommute, a detector is not deterministic, or a
            qubit outside the output qubits does not end in a ``Z`` eigenstate, as its subclasses
            ``NoncommutingAxesError``, ``NondeterministicDetectorError``, and
            ``NondeterministicQubitError`` say.
        NonCssCodeError: If ``css_weight`` is True, but the stabilizer group of the prepared state
            is not generated by pure-X and pure-Z Pauli strings.
        MaxWeightTooLargeError: If the prepared state is not a stabilizer state and the code
            defined by its Pauli stabilizer group has distance at most twice ``max_weight``.
        TooManyBranchesError: If an accepted fault that the search analyzes has more than
            ``2**10`` branches.
        FaultAnalysisError: If the acceptance probability of an accepted fault that the search
            analyzes is too small for a float.  It is also the base class of the three errors
            above.
        FaultEnumerationLimitError: If a required intermediate table for listing faults of a given
            weight would exceed its storage limit.  From weight four on, the search raises this
            error only if an alternative listing also exceeds a limit on storage, matching work,
            or the number of matches.  Above weight four, the alternative also requires that
            the fault weight plus the number of words for the post-selected detectors be at
            most 256.  Count one word per 64 detectors, rounded up, with at least one word.
    """
    # Check the arguments before the costly analysis of the circuit.
    max_weight = _get_positive_integer(max_weight, "max_weight")
    if max_counterexamples is not None:
        max_counterexamples = _get_positive_integer(max_counterexamples, "max_counterexamples")
    if css_weight is not None and not isinstance(css_weight, bool):
        raise TypeError("css_weight must be a bool or None")
    validate_method(method, CosetMethod, "coset")

    # The output qubits are qubits of the input circuit, by default those that it never measures.
    if output_qubits is None:
        output_qubits = _get_unmeasured_qubits(state_prep_circuit)
        if not output_qubits:
            raise ValueError("The circuit has no unmeasured qubits to use as output_qubits")
    qubits = _validate_output_qubits(output_qubits, state_prep_circuit.num_qubits)

    # Flag detectors come after the detectors that the circuit already has.
    detector_record = DetectorRecord({"prep": range(state_prep_circuit.num_detectors)})
    flag_detectors = get_flag_detectors(state_prep_circuit) if add_flags else stim.Circuit()
    detector_record.append({"flags": range(flag_detectors.num_detectors)})
    selected = get_selected_detectors(post_select, detector_record)
    circuit = state_prep_circuit + flag_detectors

    # In the deferred-measurement form, which keeps the indices of the qubits of the input, the
    # qubits that are measured at the end hold measurement records rather than the prepared state.
    table = get_circuit_error_propagation_table(circuit)
    measured = sorted(set(qubits) & _get_measured_qubits(table.circuit)[0])
    if measured:
        raise ValueError(
            f"The output qubits {measured} hold measurement records in the deferred-measurement"
            " form of the circuit"
        )

    # Set up the analysis of the faults.  Its error for a qubit that is not in a Z eigenstate names
    # a qubit of the deferred-measurement form, which can be a fresh qubit, so state the
    # requirement instead.
    try:
        analyzer = FaultAnalyzer(
            table,
            max_weight,
            data_qubits=qubits,
            post_selection_detectors=selected,
            css_weight=css_weight,
            method=method,
        )
    except NondeterministicQubitError:
        raise NondeterministicQubitError(
            "Without noise, every qubit outside output_qubits must end in a Z eigenstate, including"
            " the qubits that hold measurement records and those that resets discard: every"
            " measurement must have a deterministic outcome, and every reset must act on a qubit"
            " in a Z eigenstate"
        ) from None

    # Search for violations, and report each with the largest residual weight of its sectors.
    if proves_bound(analyzer):
        found = FaultViolations((), max_weight, complete=True)
    else:
        found = find_violations(analyzer, max_weight, max_count=max_counterexamples)
    counterexamples = tuple(
        BoundedFaultPropagationCounterexample(
            fault_indices=violation.circuit_errors,
            acceptance_probability=violation.acceptance_probability,
            sectors=violation.sectors,
            residual_weight_lower_bound=max(
                max_weight + 1 if sector.residual_weight is None else sector.residual_weight
                for sector in violation.sectors
            ),
        )
        for violation in found.violations
    )

    # A shallow copy shares the packed arrays without keeping the cached, unpacked T-gate bits.
    return BoundedFaultPropagationCertificate(
        output_qubits=qubits,
        state_stabilizers=analyzer.code.stabilizers,
        diagnostic_circuit=circuit,
        table=dataclasses.replace(table),
        post_selection_detectors=selected,
        flag_detectors=tuple(detector_record.get_events("flags")),
        max_weight=max_weight,
        css_weight=analyzer.css_weight,
        counterexamples=counterexamples,
        complete=found.complete,
    )


@dataclasses.dataclass(frozen=True)
class BoundedFaultPropagationCertificate:
    """The result of certifying bounded fault propagation in a Clifford+T state-preparation circuit.

    Faults, fault weight, branches, acceptance, Pauli weight, residual weight, violations, and
    equivalence are as defined in ``certify_bounded_fault_propagation``.

    Printing a certificate states its verdict.  For a violation, it locates each circuit error of
    the first counterexample in ``diagnostic_circuit``.  It names a readout error by the measurement
    record that it flips, counted from 0 over the whole circuit, and any other error by its noise
    channel, the target group of its instruction, counted from 0 as in
    ``stim.CircuitInstruction.target_groups``.  Instruction indices count from 0, and inside a
    REPEAT block they count within the block; the printout then names the iteration, from 0, and
    the index of the block.

    Attributes:
        output_qubits: The output qubit indices, in the order of the Paulis of
            ``state_stabilizers``: the ``i``-th Pauli of each acts on qubit ``output_qubits[i]``.
        state_stabilizers: Independent generators, with their signs, of the stabilizer group of
            the noiseless prepared state: ``len(output_qubits) - k`` of them, where ``k`` is the
            number of logical qubits of their code.  If the group is generated by pure-X and pure-Z
            Pauli strings, each of these generators is pure X or pure Z, and the pure-X ones come
            first.
        diagnostic_circuit: A copy of the certified circuit, followed by any added flag detectors.
        table: The propagation table of ``diagnostic_circuit``.  Its Pauli strings act on all
            qubits of the deferred-measurement form ``table.circuit``, and its ``channel_sources``
            locate its circuit errors in ``diagnostic_circuit``.
        post_selection_detectors: The post-selection detectors, as indices in increasing order among
            the detectors of ``diagnostic_circuit``.
        flag_detectors: The flag detectors that the certifier added, as indices in increasing order
            among the detectors of ``diagnostic_circuit``.
        max_weight: The largest fault weight that the certifier was asked to check.
        css_weight: Whether the certifier used CSS weight (True) or physical weight (False) as
            the Pauli weight, as requested or as it chose by default.
        counterexamples: Inequivalent violations of weight ``checked_weight``, in an order that
            is deterministic and otherwise unspecified.
        complete: True if the circuit is certified or the search finished checking all candidates
            at ``checked_weight`` without reaching ``max_counterexamples``.  In that case, every
            violation at that weight is equivalent to a reported counterexample.  Reaching the
            limit sets ``complete`` to False even if there are no more violations to find.
    """

    output_qubits: tuple[int, ...]
    state_stabilizers: tuple[stim.PauliString, ...]
    diagnostic_circuit: stim.Circuit
    table: CircuitErrorPropagationTable
    post_selection_detectors: tuple[int, ...]
    flag_detectors: tuple[int, ...]
    max_weight: int
    css_weight: bool
    counterexamples: tuple[BoundedFaultPropagationCounterexample, ...]
    complete: bool

    @property
    def counterexample(self) -> BoundedFaultPropagationCounterexample | None:
        """The first of ``counterexamples``, or None if there are none."""
        return self.counterexamples[0] if self.counterexamples else None

    @property
    def certified(self) -> bool:
        """Whether fault propagation is bounded up to ``max_weight``."""
        return not self.counterexamples

    @property
    def checked_weight(self) -> int:
        """The fault weight of the counterexamples, or ``max_weight`` if there are none.

        Every accepted fault of smaller fault weight has residual weight at most its fault weight.
        No heavier fault was checked.
        """
        counterexample = self.counterexample
        return self.max_weight if counterexample is None else counterexample.fault_weight

    def __str__(self) -> str:
        """Summarize the certificate, as the class docstring describes."""
        settings = _describe_settings(self.css_weight, len(self.post_selection_detectors))
        if self.certified:
            return (
                f"Bounded fault propagation certified up to fault weight {self.max_weight}"
                f" {settings}"
            )

        # State the verdict, and the number of violations that the certificate lists.
        weight = self.checked_weight
        lines = [f"Bounded fault propagation violated at fault weight {weight} {settings}"]
        count = _count(len(self.counterexamples), "inequivalent violation")
        if self.complete:
            lines.append(f"  {count} of this fault weight")
        else:
            lines.append(f"  {count} found before the search stopped; more may exist")

        # Describe the first counterexample, and locate its circuit errors in the circuit.
        first = self.counterexamples[0]
        residual_weight = str(first.residual_weight_lower_bound)
        if any(sector.residual_weight is None for sector in first.sectors):
            residual_weight = f"at least {residual_weight}"
        lines.append(
            f"  for example, with acceptance probability {first.acceptance_probability:g} and"
            f" residual weight {residual_weight}, by the fault of"
        )
        lines += [
            f"    {_describe_circuit_error(self.diagnostic_circuit, self.table, error)}"
            for error in first.fault_indices
        ]
        return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class BoundedFaultPropagationCounterexample:
    """An accepted fault whose residual weight exceeds its fault weight.

    A ``BoundedFaultPropagationCertificate`` holds it, and the attributes below refer to that
    certificate.  Faults, fault weight, branches, acceptance probability, and residual weight are
    as defined in ``certify_bounded_fault_propagation``.

    Attributes:
        fault_indices: The circuit errors of the fault, as indices in increasing order among the
            circuit errors of the certificate's ``table``.
        acceptance_probability: The acceptance probability of the fault, the total probability of
            its branches.
        sectors: The syndrome sectors of the branches of the fault, in increasing order of their
            syndromes.  They are equally likely.
        residual_weight_lower_bound: The largest residual weight of the sectors, counting None as
            ``max_weight + 1``.  It exceeds ``fault_weight``, and it is the residual weight of the
            fault if no sector has a residual weight of None.
    """

    fault_indices: tuple[int, ...]
    acceptance_probability: float
    sectors: tuple[SyndromeSector, ...]
    residual_weight_lower_bound: int

    @property
    def fault_weight(self) -> int:
        """The fault weight of this counterexample's fault."""
        return len(self.fault_indices)


def _describe_circuit_error(
    circuit: stim.Circuit, table: CircuitErrorPropagationTable, error: int
) -> str:
    """Describe a circuit error by its flips, its noise channel, and the channel's position.

    The channel is a target group of an instruction of ``circuit``, the input of ``table``.  A
    noise channel is named by the index of its group, and a readout error by its record.  The
    qubits of the group follow the instruction's name, unless the circuit error is a Pauli error on
    exactly those qubits.  A correlated error keeps the factors of its targets.
    """
    # Find the instruction of the channel, and the targets of its group.
    path, group = table.channel_sources[table.error_channels[error]]
    block = circuit
    records_before = 0
    for depth in range(0, len(path) - 1, 2):
        records_before += block[: path[depth]].num_measurements
        block = block[path[depth]].body_copy()
        records_before += path[depth + 1] * block.num_measurements
    records_before += block[: path[-1]].num_measurements
    instruction = block[path[-1]]
    targets = instruction.target_groups()[group]
    qubits = [target.value for target in targets]

    # The flips of a readout error, a correlated error, or another Pauli error.
    name = instruction.name
    is_readout = stim.gate_data(name).produces_measurements
    if is_readout:
        letters = []
    elif name == "E":
        letters = [(target.pauli_type, target.value) for target in targets]
    else:
        pauli = table.get_error_pauli(error)
        letters = [("_XYZ"[pauli[qubit]], qubit) for qubit in qubits if pauli[qubit]]
    flips = [f"{letter}{qubit}" for letter, qubit in letters]
    if is_readout:
        flips.append(f"flip of measurement {records_before + group}")
    qubits_shown = is_readout or {qubit for _, qubit in letters} != set(qubits)
    on_qubits = f" on qubits {qubits}" if qubits_shown else ""

    # Stim names CORRELATED_ERROR by its alias E.  Name enclosing REPEAT blocks from the inside out.
    gate = "CORRELATED_ERROR" if name == "E" else name
    channel = f"{gate}{on_qubits}" if is_readout else f"target group {group} of {gate}{on_qubits}"
    position = f"instruction {path[-1]}"
    for depth in range(len(path) - 3, -1, -2):
        position += f" in iteration {path[depth + 1]} of REPEAT instruction {path[depth]}"
    return f"{' '.join(flips)} from {channel} at {position}"
