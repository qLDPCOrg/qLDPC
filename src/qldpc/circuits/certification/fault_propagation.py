# SPDX-License-Identifier: Apache-2.0

"""Exact certification of bounded fault propagation in state-preparation circuits."""

from __future__ import annotations

import functools
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import stim

from qldpc import math
from qldpc._binary import get_rank_packed, pack_bits
from qldpc.codes.distance import CosetMethod, MinWeightBound
from qldpc.codes.distance._method_names import validate_method

from .._post_selection import get_flag_detectors, get_selected_detectors, is_integer
from ..bookkeeping import DetectorRecord
from ..common import get_pauli_product_measurements
from ..encoding import get_state_stabilizers
from ._fault_search import find_all_violations, find_smallest_violation

####################################################################################################
# bounded fault propagation certification


def certify_bounded_fault_propagation(
    state_prep_circuit: stim.Circuit,
    *,
    add_flags: bool = False,
    post_select: bool | Collection[int] | None = None,
    max_weight: int | None = None,
    css_weight: bool | None = None,
    output_qubits: Sequence[int] | None = None,
    memory_limit: int = 2**30,  # 1 GiB
    max_counterexamples: int | None = 1,
    method: CosetMethod = "auto",
) -> BoundedFaultPropagationCertificate:
    """Certify bounded fault propagation in a noisy Clifford state-preparation circuit.

    Fault-tolerant state preparation requires that a few faults cannot leave an error on the
    prepared state that is too heavy for later error correction.  This function decides exactly
    whether a circuit has bounded fault propagation, up to ``max_weight`` if one is given, and
    returns a certificate of the result.  For each fault that passes post-selection, this property,
    defined below, bounds the error that the fault leaves relative to the circuit's noiseless
    output.  So a certificate does not show which logical state the circuit prepares, and it does
    not relate ``max_weight`` to the distance of a code (see :guide:`Relation to fault-tolerant
    preparation <circuits/certification/fault_propagation.md#sec-fault-tolerant-preparation>`).
    The :guide:`guide to the certifier <circuits/certification/fault_propagation.md>` explains how
    it searches, and why the search is exact.

    Faults are sets of error mechanisms, which are the error instructions of the detector error
    model (DEM) of the circuit after adding any flag detectors and one noiseless detector for each
    stabilizer of the prepared state.  The certificate stores this DEM as ``detector_error_model``,
    and the circuit with those detectors as ``diagnostic_circuit``.  The fault weight of a fault is
    its number of error mechanisms.  Stim can merge circuit errors that flip the same detectors and
    observables into one error mechanism; this does not change the result.

    A fault leaves a Pauli error, its output error, on the output qubits that hold the prepared
    state.  The Pauli weight of a Pauli error is either its physical weight (the number of qubits
    that it acts on) or its CSS weight ``max(|x|, |z|)``, where ``x`` and ``z`` are its X and Z
    parts.  Two Pauli errors are equivalent if they differ by a stabilizer of the prepared state,
    and the residual weight of a fault is the smallest Pauli weight of a Pauli error equivalent to
    its output error.  Fault propagation is bounded if every fault that passes post-selection
    satisfies the bound that its residual weight is at most its fault weight.

    A minimal violation is a fault that passes post-selection and violates the bound, and contains
    no other such fault.  Two error mechanisms are equivalent if they flip the same post-selection
    detectors and leave equivalent output errors, and two faults are equivalent if the error
    mechanisms of one can be paired one-to-one with those of the other, each with an equivalent one.
    The certificate holds up to ``max_counterexamples`` minimal violations as counterexamples, one
    of each set of equivalent ones, in order of increasing fault weight.

    The certificate covers only the faults of this model: operations without noise are perfect,
    error instructions with probability zero are not faults, and alternatives that exclude each
    other, such as the cases of an ``ELSE_CORRELATED_ERROR`` chain, count as separate error
    mechanisms that can occur together.

    If the prepared state is a state of a subsystem code whose gauge the circuit fixes, an error
    that changes only the gauge is harmless to the code but is not a stabilizer of the state, so it
    counts toward the residual weight.  The certificate is therefore conservative: a fault that
    leaves only such an error can fail the bound.

    Costly parts of the search run on several threads, and the result does not depend on their
    number.  With ``T`` threads, up to ``2 T - 1`` can be busy for a time, since a costly batch of
    residual-weight searches can start threads of its own while other threads list faults.  Programs
    that run certifications in several processes or threads at once should set
    ``QLDPC_NUM_THREADS`` to 1 before Python starts (see ``help(qldpc)``).

    Args:
        state_prep_circuit: Noisy Stim Clifford circuit starting in Stim's all-zero state.

    Keyword args:
        add_flags: Whether to add a flag detector for each measurement that no detector or
            observable addresses, as in ``get_state_prep_diagnostic_circuit``.  By default,
            ``post_select`` then selects these flag detectors.  Default: False.
        post_select: The detectors to post-select on, among the circuit's own detectors followed by
            any added flag detectors: None for exactly the added flag detectors, True for all of
            them, False for none, or a collection of their indices (negative indices count back from
            the last detector).  A fault passes post-selection if none of the selected detectors
            fire, where a detector fires if an odd number of the fault's error mechanisms flip it.
            Default: None.
        max_weight: The largest fault weight to certify, a positive integer.  Default: None, for no
            limit.  It does not change the result without post-selection.  With post-selection, the
            search time can grow exponentially with the fault weight, so a limit bounds it.
        css_weight: True to choose CSS weight as the Pauli weight, or False to choose physical
            weight.  Default: CSS weight if the prepared state is a CSS state in the physical Pauli
            basis (meaning its stabilizer group is generated by pure-X and pure-Z operators), and
            physical weight otherwise.  A CSS code can prepare a non-CSS state, such as a logical Y
            eigenstate; pass ``css_weight=True`` for such a state if CSS weight is appropriate,
            with a method other than ``"connected_cluster"``.
        output_qubits: Distinct indices of the output qubits, at least one, in the order that the
            certificate uses for Pauli strings.  Default: all qubits that the circuit acts on and
            never measures.
        memory_limit: The approximate number of bytes that the search may use for its table of
            the syndromes of the faults that it lists, a positive integer.  A smaller limit can make
            the search slower, but never changes the result.  Beyond this limit, each thread that
            lists faults can take up to about ``16 m + 16`` MiB at fault weight ``m``, and a few
            bytes for each error mechanism.  At weight four the calling thread can also use
            a table of pairs (up to 2 MiB by default, set by ``SearchTuning.max_fault_pair_bytes``)
            and a buffer of up to 2 MiB for matches, plus space to sort them.
            Default: ``2**30`` (1 GiB).
        max_counterexamples: The largest number of counterexamples to find, a positive integer, or
            None for no limit.  The number of minimal violations can grow exponentially with the
            fault weight.  Unless ``max_counterexamples`` is 1, ``memory_limit`` has no effect.
            Default: 1.
        method: The exact search of residual weights: ``"auto"`` (the default),
            ``"brouwer_zimmermann"``, or ``"connected_cluster"`` (see
            :data:`~qldpc.codes.distance.CosetMethod`).  Whether the circuit is certified, and the
            fault weights of its counterexamples, never depend on the method or the version of
            qLDPC.  Which minimal violations the counterexamples are, their order within a fault
            weight, and their ``output_pauli`` and ``residual_weight_lower_bound`` can depend on
            both.

    Returns:
        A certificate of bounded fault propagation, which includes counterexamples if applicable.

    Raises:
        TypeError: If ``max_weight``, ``memory_limit``, or ``max_counterexamples`` is not an
            integer, which a bool is not here, if ``css_weight`` is not a bool or None, or if
            ``output_qubits`` or ``post_select`` has an invalid type, such as a string or a
            non-integer index.
        ValueError: If ``max_weight``, ``memory_limit``, or ``max_counterexamples`` is not
            positive, if ``output_qubits`` is empty, repeats a qubit, or has an index out of range,
            if ``post_select`` has an index out of range, if ``add_flags`` is True and a detector or
            observable refers to a record that no earlier measurement produced, if the output qubits
            do not end in one definite stabilizer state, if Stim cannot convert the circuit to a
            DEM, if ``method`` is unknown, or if ``method`` is ``"connected_cluster"`` and errors on
            a state that is not CSS are weighed by their CSS weight.
    """
    # CosetLeaderSearch checks the method too, but only after the costly analysis of the circuit.
    validate_method(method, CosetMethod, "coset")
    if max_weight is not None:
        if not is_integer(max_weight):
            raise TypeError("max_weight must be an integer or None")
        if max_weight < 1:
            raise ValueError("max_weight must be positive")
        max_weight = int(max_weight)
    if css_weight is not None and not isinstance(css_weight, bool):
        raise TypeError("css_weight must be a bool or None")
    if not is_integer(memory_limit):
        raise TypeError("memory_limit must be an integer")
    if memory_limit < 1:
        raise ValueError("memory_limit must be positive")
    if max_counterexamples is not None:
        if not is_integer(max_counterexamples):
            raise TypeError("max_counterexamples must be an integer or None")
        if max_counterexamples < 1:
            raise ValueError("max_counterexamples must be positive")
        max_counterexamples = int(max_counterexamples)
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

    stabilizers = get_state_stabilizers(circuit, qubits)
    if len(stabilizers) != len(qubits):
        raise ValueError("Selected outputs must have a definite pure, complete stabilizer state")
    matrix = np.array([math.string_to_op(stabilizer) for stabilizer in stabilizers], dtype=np.uint8)
    css_weight = _is_css_state(matrix) if css_weight is None else css_weight
    diagnostic_circuit, dem, flags, syndromes = _get_primitive_fault_signatures(
        circuit, stabilizers, qubits, selected
    )

    # A single counterexample is a smallest violation, which the search that remembers syndromes
    # finds faster than the listing.
    if max_counterexamples == 1:
        violation = find_smallest_violation(
            flags, syndromes, matrix, max_weight, css_weight, int(memory_limit), method
        )
        violations = [] if violation is None else [violation]
    else:
        violations = find_all_violations(
            flags, syndromes, matrix, max_weight, css_weight, method, max_counterexamples
        )
    counterexamples = tuple(
        _get_counterexample(*violation, len(qubits)) for violation in violations
    )
    return BoundedFaultPropagationCertificate(
        output_qubits=qubits,
        state_stabilizers=tuple(stabilizers),
        diagnostic_circuit=diagnostic_circuit,
        detector_error_model=dem,
        post_selection_detectors=selected,
        flag_detectors=tuple(detector_record.get_events("flags")),
        max_weight=max_weight,
        css_weight=css_weight,
        counterexamples=counterexamples,
        exhaustive=max_counterexamples is None or len(counterexamples) < max_counterexamples,
    )


@dataclass(frozen=True)
class BoundedFaultPropagationCertificate:
    """The result of certifying bounded fault propagation in a state-preparation circuit.

    Minimal violations, equivalence, fault weight, Pauli weight, residual weight, the bound, and
    bounded fault propagation are as defined in ``certify_bounded_fault_propagation``.

    Attributes:
        output_qubits: The output qubit indices.  The ``i``-th Pauli of every Pauli string in this
            certificate acts on qubit ``output_qubits[i]``.
        state_stabilizers: Stim Pauli strings that generate the stabilizer group of the prepared
            state, one per output qubit.
        diagnostic_circuit: The circuit that the certificate analyzes: the certified circuit,
            followed by any flag detectors and noiseless measurements of the state stabilizers with
            one detector each.  Its detectors are the certified circuit's own, then any added flag
            detectors, then one for each state stabilizer, in order.
        detector_error_model: The detector error model of ``diagnostic_circuit``, flattened and
            undecomposed.  Its error instructions are the error mechanisms.
        post_selection_detectors: The post-selection detectors, as indices in increasing order among
            the detectors of ``detector_error_model``.
        flag_detectors: The flag detectors that the certifier added, as indices in increasing order
            among the detectors of ``detector_error_model``.
        max_weight: The largest fault weight that the certificate covers, or None for no limit.
        css_weight: Whether the certificate chose CSS weight (True) or physical weight (False) as
            the Pauli weight.
        counterexamples: Minimal violations, one of each set of equivalent ones, in order of
            increasing fault weight.  The first is a smallest violation, and every minimal violation
            lighter than the last is equivalent to one of them (see the guide's
            :guide:`proof <circuits/certification/fault_propagation.md#sec-all-violations>`).
        exhaustive: Whether the search ran to its end rather than stopping at the limit on
            counterexamples.  If it did, every minimal violation within ``max_weight`` is equivalent
            to one of ``counterexamples``.
    """

    output_qubits: tuple[int, ...]
    state_stabilizers: tuple[stim.PauliString, ...]
    diagnostic_circuit: stim.Circuit
    detector_error_model: stim.DetectorErrorModel
    post_selection_detectors: tuple[int, ...]
    flag_detectors: tuple[int, ...]
    max_weight: int | None
    css_weight: bool
    counterexamples: tuple[BoundedFaultPropagationCounterexample, ...]
    exhaustive: bool

    @property
    def counterexample(self) -> BoundedFaultPropagationCounterexample | None:
        """A smallest violation, the first of ``counterexamples``, or None if there are none."""
        return self.counterexamples[0] if self.counterexamples else None

    @property
    def certified(self) -> bool:
        """Whether fault propagation is bounded, within the limit ``max_weight``."""
        return not self.counterexamples

    def get_equivalent_error_mechanisms(self, index: int) -> tuple[int, ...]:
        """Find the error mechanisms equivalent to a given one.

        Two error mechanisms are equivalent if they flip the same post-selection detectors and leave
        equivalent output errors.

        Args:
            index: The index of an error mechanism among the error instructions of
                ``detector_error_model``, such as one of the ``fault_indices`` of a
                counterexample.

        Returns:
            The indices of the error mechanisms equivalent to ``index``, ``index`` included, in
            increasing order.

        Raises:
            TypeError: If ``index`` is not an integer, or is a bool.
            IndexError: If no error mechanism has this index.
        """
        return self._describer.get_equivalent_error_mechanisms(index)

    def get_circuit_errors(self, index: int) -> tuple[stim.CircuitErrorLocation, ...]:
        """Find the circuit errors that produce an error mechanism.

        Stim cannot tell apart error mechanisms that flip the same detectors and observables, such
        as copies from the iterations of a REPEAT block, so each gets the circuit errors of all of
        them.

        Args:
            index: The index of an error mechanism among the error instructions of
                ``detector_error_model``.

        Returns:
            The circuit errors that produce the error mechanism, possibly none.

        Raises:
            TypeError: If ``index`` is not an integer, or is a bool.
            IndexError: If no error mechanism has this index.
            ValueError: If the circuit has an ``MPAD`` instruction with noise, whose circuit errors
                Stim misplaces
                (`quantumlib/Stim#1147 <https://github.com/quantumlib/Stim/issues/1147>`_).
        """
        return self._describer.get_circuit_errors(index)

    def get_fired_detectors(self, indices: Collection[int]) -> tuple[int, ...]:
        """Find the detectors that a fault fires.

        A fault fires a detector if an odd number of its error mechanisms flip it.  The result is
        for this fault only: an equivalent fault can fire different detectors among those that are
        not post-selected, such as flag detectors with ``post_select=False``.

        Args:
            indices: The distinct indices of the fault's error mechanisms among the error
                instructions of ``detector_error_model``, such as the ``fault_indices`` of a
                counterexample.

        Returns:
            The indices of the detectors that the fault fires, among the detectors of
            ``detector_error_model``, in increasing order.

        Raises:
            TypeError: If ``indices`` is not a collection of integers, or contains a bool.
            ValueError: If ``indices`` repeats an index.
            IndexError: If no error mechanism has one of the indices.
        """
        return self._describer.get_fired_detectors(indices)

    def __str__(self) -> str:
        """Summarize the certificate: its verdict and, if violated, where the violation occurs.

        For a violation, the printout names one circuit error of each error mechanism of the first
        counterexample, or the error mechanism itself where it locates none.  Instruction
        indices start at 0 and index the instructions of the certified circuit; inside a REPEAT
        block, an index counts within the block, and the printout names the iteration, from 0, and
        the block's own index.  For more, see ``counterexamples``,
        ``get_equivalent_error_mechanisms``, and ``get_circuit_errors``.
        """
        settings = _describe_settings(self.css_weight, len(self.post_selection_detectors))
        if self.certified:
            limit = self.max_weight
            scope = "for all fault weights" if limit is None else f"up to fault weight {limit}"
            return f"Bounded fault propagation certified {scope} {settings}"

        # State the verdict, and the number of minimal violations if the certificate lists them.
        first = self.counterexamples[0]
        weight = first.fault_weight
        lines = [f"Bounded fault propagation violated at fault weight {weight} {settings}"]
        count = _count(len(self.counterexamples), "inequivalent minimal violation")
        if self.exhaustive:
            scope = "" if self.max_weight is None else f" of fault weight at most {self.max_weight}"
            lines.append(f"  {count}{scope}")
        elif len(self.counterexamples) > 1:
            lines.append(f"  {count} found before the search stopped; more may exist")

        # Locate the first counterexample's error mechanisms in the circuit.
        descriptions = self._describer.describe(first.fault_indices)
        if len(descriptions) == 1:
            lines.append(f"  for example, by {descriptions[0]}")
        else:
            lines.append("  for example, by the fault of")
            lines += [f"    {description}" for description in descriptions]
        return "\n".join(lines)

    @functools.cached_property
    def _describer(self) -> _ErrorMechanismDescriber:
        """The describer of the error mechanisms of ``detector_error_model``."""
        return _ErrorMechanismDescriber(self)

    def __getstate__(self) -> dict[str, object]:
        """Leave out the cached describer, which holds Stim objects that cannot be pickled."""
        state = self.__dict__.copy()
        state.pop("_describer", None)
        return state


@dataclass(frozen=True)
class BoundedFaultPropagationCounterexample:
    """A fault that passes post-selection and violates the bound.

    A ``BoundedFaultPropagationCertificate`` holds it, and the attributes below refer to that
    certificate.  Equivalence, fault weight, Pauli weight, output error, residual weight, and the
    bound are as defined in ``certify_bounded_fault_propagation``, whose ``method`` argument says
    what can differ between methods and versions of qLDPC.

    Attributes:
        fault_indices: The indices of the fault's error mechanisms among the error instructions of
            the certificate's ``detector_error_model``, in increasing order.
        output_pauli: A Pauli error that is equivalent to the fault's output error, on the output
            qubits in the order of the certificate's ``output_qubits``.  It need not be the output
            error itself, and its Pauli weight need not be the residual weight.
        output_syndrome: The syndrome of ``output_pauli``, and so of the output error: entry ``j``
            is 1 if the error anticommutes with the certificate's ``state_stabilizers[j]``.
        residual_weight_lower_bound: A lower bound on the fault's residual weight, which is the
            smallest Pauli weight of an error equivalent to ``output_pauli``; it exceeds
            ``fault_weight``.
    """

    fault_indices: tuple[int, ...]
    output_pauli: stim.PauliString
    output_syndrome: tuple[int, ...]
    residual_weight_lower_bound: int

    @property
    def fault_weight(self) -> int:
        """The fault weight of this counterexample's fault."""
        return len(self.fault_indices)


def _get_counterexample(
    indices: tuple[int, ...], syndrome: int, bound: MinWeightBound, num_qubits: int
) -> BoundedFaultPropagationCounterexample:
    """Describe a violating fault by its DEM indices and an error on the output qubits."""
    n = num_qubits
    pauli = math.op_to_string(np.array([(bound.representative >> jj) & 1 for jj in range(2 * n)]))
    return BoundedFaultPropagationCounterexample(
        fault_indices=tuple(sorted(indices)),
        output_pauli=pauli,
        output_syndrome=tuple((syndrome >> jj) & 1 for jj in range(n)),
        residual_weight_lower_bound=bound.lower_bound,
    )


def _count(number: int, noun: str) -> str:
    """Count a noun, as in "1 detector" or "2 detectors"."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _describe_settings(css_weight: bool, num_selected: int) -> str:
    """Describe the Pauli weight and the post-selection of a certificate, as "(CSS weight, ...)"."""
    metric = "CSS weight" if css_weight else "physical weight"
    selection = (
        f"post-selecting on {_count(num_selected, 'detector')}"
        if num_selected
        else "no post-selection"
    )
    return f"({metric}, {selection})"


class _ErrorMechanismDescriber:
    """Describes the error mechanisms of a certificate, with the circuit errors behind them.

    Two error mechanisms are equivalent if they flip the same post-selection detectors and the same
    detectors of the state stabilizers, which come last in ``detector_error_model``.
    """

    def __init__(self, certificate: BoundedFaultPropagationCertificate) -> None:
        self._circuit = certificate.diagnostic_circuit

        # Stim misplaces the circuit errors of a circuit with a noisy MPAD.
        # TEMPORARY until Stim fixes quantumlib/Stim#1147: see
        # circuits/stim_workarounds.md#sec-mpad-noise.
        self._locatable = not any(
            instruction.name == "MPAD" and any(instruction.gate_args_copy())
            for instruction in self._circuit.flattened()
        )

        # Find the detectors that decide equivalence.
        dem = certificate.detector_error_model
        first_stabilizer = dem.num_detectors - len(certificate.state_stabilizers)
        relevant = {f"D{detector}" for detector in certificate.post_selection_detectors}
        relevant.update(f"D{dd}" for dd in range(first_stabilizer, dem.num_detectors))

        # Group the error mechanisms by the relevant detectors that they flip.
        # TEMPORARY until reading a DEM's targets through stim's Python API is as fast as parsing
        # its text: see circuits/stim_workarounds.md#sec-dem-targets.
        self._errors: list[str] = []
        self._targets: list[tuple[str, ...]] = []
        classes: dict[frozenset[str], list[int]] = {}
        for index, (error, targets) in enumerate(_get_error_targets(dem)):
            self._errors.append(error)
            self._targets.append(tuple(sorted(targets)))
            classes.setdefault(frozenset(relevant.intersection(targets)), []).append(index)

        # Store each class once, rather than copying all its indices for every member.
        self._classes: list[tuple[int, ...]] = [()] * len(self._errors)
        for members in classes.values():
            indices = tuple(members)
            for index in indices:
                self._classes[index] = indices

        # The circuit errors that Stim finds for each set of targets.
        self._locations: dict[tuple[str, ...], tuple[stim.CircuitErrorLocation, ...]] = {}

    def get_equivalent_error_mechanisms(self, index: int) -> tuple[int, ...]:
        """Check ``index``, and find the error mechanisms equivalent to it."""
        return self._classes[self._check_index(index)]

    def get_circuit_errors(self, index: int) -> tuple[stim.CircuitErrorLocation, ...]:
        """Check ``index``, and find the circuit errors of its error mechanism.

        One call to Stim finds the circuit errors of the error mechanism's whole class, since each
        call reads the whole circuit, and callers usually look up the rest of the class too.
        """
        index = self._check_index(index)
        members = self._classes[index]
        # TEMPORARY until Stim fixes quantumlib/Stim#1147: see
        # circuits/stim_workarounds.md#sec-mpad-noise.
        if not self._locatable:
            raise ValueError("Stim misplaces circuit errors in a circuit with a noisy MPAD")
        return self._explain(members)[members.index(index)]

    def get_fired_detectors(self, indices: Collection[int]) -> tuple[int, ...]:
        """Check the distinct error mechanisms of a fault, and find the detectors that it fires."""
        if isinstance(indices, str) or not isinstance(indices, Collection):
            raise TypeError("A fault must be a collection of error-mechanism indices")
        checked = [self._check_index(index) for index in indices]
        if len(set(checked)) != len(checked):
            raise ValueError("The indices of a fault's error mechanisms must be distinct")
        fired: set[int] = set()
        for index in checked:
            fired ^= {int(target[1:]) for target in self._targets[index] if target[0] == "D"}
        return tuple(sorted(fired))

    def describe(self, indices: Sequence[int]) -> list[str]:
        """Locate one circuit error of each given error mechanism, one with the fewest flips.

        Among circuit errors with as many flips, take the one in the earliest iterations of any
        REPEAT blocks.  If Stim finds no circuit error, or the circuit has a noisy MPAD, give Stim's
        text for the error instruction alone, which can show its probability with fewer digits than
        the DEM's.
        """
        # TEMPORARY until Stim fixes quantumlib/Stim#1147: see
        # circuits/stim_workarounds.md#sec-mpad-noise.
        explained = self._explain(indices) if self._locatable else [()] * len(indices)
        return [
            _describe_location(min(locations, key=_get_size_and_iterations))
            if locations
            else str(stim.DetectorErrorModel(self._errors[index])[0])
            for index, locations in zip(indices, explained)
        ]

    def _check_index(self, index: int) -> int:
        """Check that an error mechanism has the given index, and return it as an int."""
        if not is_integer(index):
            raise TypeError("The index of an error mechanism must be an integer")
        if not 0 <= index < len(self._errors):
            raise IndexError(f"There is no error mechanism with index {index}")
        return int(index)

    def _explain(self, indices: Sequence[int]) -> list[tuple[stim.CircuitErrorLocation, ...]]:
        """Find the circuit errors of some error mechanisms, with one call to Stim for all."""
        missing = {
            self._targets[jj]: self._errors[jj]
            for jj in indices
            if self._targets[jj] not in self._locations
        }
        if missing:
            explanations = self._circuit.explain_detector_error_model_errors(
                dem_filter=stim.DetectorErrorModel("\n".join(missing.values()))
            )
            for explanation in explanations:
                targets = tuple(
                    sorted(str(term.dem_target) for term in explanation.dem_error_terms)
                )
                self._locations[targets] = tuple(explanation.circuit_error_locations)
            for targets in missing:
                self._locations.setdefault(targets, ())
        return [self._locations[self._targets[jj]] for jj in indices]


def _get_size_and_iterations(location: stim.CircuitErrorLocation) -> tuple[int, tuple[int, ...]]:
    """The number of flips of a circuit error, then its iterations of REPEAT blocks, outer first."""
    # TEMPORARY until Stim fixes quantumlib/Stim#1147: see
    # circuits/stim_workarounds.md#sec-mpad-noise.
    flips_a_record = location.flipped_measurement is not None or (
        location.instruction_targets.gate.startswith("HERALDED_")
    )
    num_flips = len(location.flipped_pauli_product) + flips_a_record
    return num_flips, tuple(frame.iteration_index for frame in location.stack_frames)


def _describe_location(location: stim.CircuitErrorLocation) -> str:
    """Describe a circuit error by its Pauli error, noise instruction, and position.

    The qubits of the instruction's targets are listed after the instruction's name, unless the
    circuit error is a Pauli error on exactly those qubits.
    """
    paulis = [
        (tt.gate_target.pauli_type, tt.gate_target.value) for tt in location.flipped_pauli_product
    ]
    targets = location.instruction_targets
    record_flips = []
    if location.flipped_measurement is not None:
        record_flips.append(f"flip of measurement {location.flipped_measurement.record_index}")
    # TEMPORARY until Stim fixes quantumlib/Stim#1147: see
    # circuits/stim_workarounds.md#sec-mpad-noise.
    elif targets.gate.startswith("HERALDED_"):  # Stim gives no record index for a herald
        record_flips.append("flip of its herald")
    flips = [f"{pauli}{qubit}" for pauli, qubit in paulis] + record_flips
    qubits = [
        tt.gate_target.value for tt in targets.targets_in_range if not tt.gate_target.is_combiner
    ]
    qubits_shown = not record_flips and {qubit for _, qubit in paulis} == set(qubits)
    on_qubits = "" if qubits_shown else f" on qubits {qubits}"

    # Stim names CORRELATED_ERROR by its alias E.
    gate = "CORRELATED_ERROR" if targets.gate == "E" else targets.gate

    # Stack frames drill down from the top-level instruction into nested REPEAT blocks.
    frames = location.stack_frames
    position = f"instruction {frames[-1].instruction_offset}"
    for parent, child in zip(reversed(frames[:-1]), reversed(frames[1:])):
        position += (
            f" in iteration {child.iteration_index}"
            f" of REPEAT instruction {parent.instruction_offset}"
        )
    return f"{' '.join(flips)} from {gate}{on_qubits} at {position}"


def _get_primitive_fault_signatures(
    circuit: stim.Circuit,
    stabilizers: Sequence[stim.PauliString],
    qubits: Sequence[int],
    selected: Sequence[int],
) -> tuple[stim.Circuit, stim.DetectorErrorModel, list[int], list[int]]:
    """Get the search's circuit and DEM, and the flags and syndrome of each primitive fault.

    Each primitive fault is one error mechanism of the DEM.  Its flags have bit ``j`` for the
    ``j``-th selected detector, and its syndrome has bit ``j`` for stabilizer ``j``.  Both lists
    follow the order of the DEM's error instructions.
    """
    # Measure each stabilizer after the circuit, with a detector on its outcome.
    num_stabilizers = len(stabilizers)
    diagnostics = get_pauli_product_measurements(stabilizers, qubits=qubits)
    # TEMPORARY until stim>=1.17: see circuits/stim_workarounds.md#sec-circuit-append.
    diagnostics += stim.Circuit(
        "\n".join(f"DETECTOR rec[{jj - num_stabilizers}]" for jj in range(num_stabilizers))
    )
    diagnostic_circuit = circuit + diagnostics

    # Stim raises an error here for a nondeterministic detector or observable.  The option lets Stim
    # convert noise whose cases exclude each other, such as ``PAULI_CHANNEL_1``,
    # ``PAULI_CHANNEL_2``, and ``ELSE_CORRELATED_ERROR`` chains, into independent error mechanisms,
    # with approximate probabilities, which are not used here.
    dem = diagnostic_circuit.detector_error_model(approximate_disjoint_errors=True).flattened()

    # TEMPORARY until reading a DEM's targets through stim's Python API is as fast as parsing its
    # text: see circuits/stim_workarounds.md#sec-dem-targets.
    # Map the text of each target that matters to its bits in one integer, whose low bits are the
    # syndrome and whose high bits are the flags.  Detector ``circuit.num_detectors + j`` measures
    # stabilizer ``j``.  A target then takes one lookup and one XOR, which about halves the time of
    # the parse below.
    signature_bits = {f"D{circuit.num_detectors + jj}": 1 << jj for jj in range(num_stabilizers)}
    for jj, detector in enumerate(selected):
        key = f"D{detector}"
        signature_bits[key] = signature_bits.get(key, 0) | 1 << (num_stabilizers + jj)
    get_bits = signature_bits.get
    syndrome_mask = (1 << num_stabilizers) - 1

    flags: list[int] = []
    syndromes: list[int] = []
    for _, targets in _get_error_targets(dem):
        bits = 0
        for target in targets:
            bits ^= get_bits(target, 0)
        flags.append(bits >> num_stabilizers)
        syndromes.append(bits & syndrome_mask)
    return diagnostic_circuit, dem, flags, syndromes


def _get_error_targets(dem: stim.DetectorErrorModel) -> Iterator[tuple[str, list[str]]]:
    """Yield the text of each error instruction of a flat DEM, in order, and of its targets."""
    # TEMPORARY until reading a DEM's targets through stim's Python API is as fast as parsing its
    # text: see circuits/stim_workarounds.md#sec-dem-targets.
    # Parsing the DEM's text is much faster than reading the targets of its error instructions
    # through stim's Python objects.  Stim escapes "]" in tags, so the targets of an instruction
    # such as "error[tag](0.1) D0 L1" follow the first ")" after any tag.  Stim also escapes line
    # feeds in tags, but not some other line breaks, so split lines only at line feeds.
    for line in str(dem).split("\n"):
        if not line.startswith("error"):
            continue
        arguments_start = line.index("]") + 1 if line.startswith("error[") else len("error")
        yield line, line[line.index(")", arguments_start) + 1 :].split()


def _get_unmeasured_qubits(circuit: stim.Circuit) -> tuple[int, ...]:
    """Qubits that some instruction acts on and no measurement targets, in increasing order."""
    touched: set[int] = set()
    measured: set[int] = set()
    for instruction in circuit.flattened():
        name = instruction.name
        # The targets of MPAD are padding bits, not qubits.
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "MPAD"):
            continue
        qubits = {tt.qubit_value for tt in instruction.targets_copy() if tt.qubit_value is not None}
        touched |= qubits
        # Heralded noise reports whether an error occurred, and it does not measure the qubit.
        if stim.gate_data(name).produces_measurements and not name.startswith("HERALDED_"):
            measured |= qubits
    return tuple(sorted(touched - measured))


def _validate_output_qubits(output_qubits: Sequence[int], num_qubits: int) -> tuple[int, ...]:
    """Return the output qubits, which must be distinct in-range integers, at least one."""
    try:
        qubits = tuple(output_qubits)
    except TypeError as error:
        raise TypeError("output_qubits must be a sequence of integer qubit indices") from error
    if not all(is_integer(jj) for jj in qubits):
        raise TypeError("output_qubits must contain integer qubit indices")
    if (
        not qubits
        or any(not 0 <= jj < num_qubits for jj in qubits)
        or len(set(qubits)) != len(qubits)
    ):
        raise ValueError("output_qubits must contain distinct in-range qubit indices, at least one")
    return tuple(map(int, qubits))


def _is_css_state(stabilizers: npt.NDArray[np.uint8]) -> bool:
    """Test whether a complete rank-n stabilizer space is CSS in the physical basis."""
    n = len(stabilizers)
    # The state is CSS exactly when the ranks of the X and Z parts of the rows sum to n (see
    # ``fault_propagation.md#sec-css-state``).
    ranks = [
        get_rank_packed(pack_bits(sector)) for sector in (stabilizers[:, :n], stabilizers[:, n:])
    ]
    return sum(ranks) == n
