# SPDX-License-Identifier: Apache-2.0

"""Exact certificates and violations of bounded fault propagation in state preparation."""

from __future__ import annotations

import functools
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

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
    method: CosetMethod = "auto",
) -> BoundedFaultPropagationCertificate:
    """Certify bounded fault propagation in a noisy Clifford state-preparation circuit.

    Fault-tolerant state preparation requires that a few faults cannot leave an error on the
    prepared state that is too heavy for later error correction.  This function decides exactly
    whether a circuit meets, up to ``max_weight`` if one is given, a sufficient criterion, bounded
    fault propagation (Definition 3 in Section 4.2 of `arXiv:0904.2557
    <https://arxiv.org/abs/0904.2557>`_), and returns a certificate of the result.  The
    :guide:`guide to the certifier <circuits/certification/fault_propagation.md>` explains how it
    searches, and why the search is exact.

    Faults are sets of error mechanisms, which are the error instructions of the detector error
    model (DEM) of the circuit after adding any flag detectors and one noiseless detector for each
    stabilizer of the prepared state.  The certificate stores this DEM as ``detector_error_model``,
    and the circuit with those detectors as ``diagnostic_circuit``.  The fault weight of a fault is
    its number of error mechanisms.  Stim merges physical errors that flip the same detectors and
    observables into one error mechanism, which does not change the result.

    A fault leaves a Pauli error, its output error, on the output qubits that hold the prepared
    state.  The Pauli weight of a Pauli error is either its physical weight (the number of qubits
    that it acts on) or its CSS weight ``max(|x|, |z|)``, where ``x`` and ``z`` are its X and Z
    parts.  Two Pauli errors are equivalent if they differ by a stabilizer of the prepared state,
    and the residual weight of a fault is the smallest Pauli weight of a Pauli error equivalent to
    its output error.  Fault propagation is bounded if every fault that passes post-selection
    satisfies the bound that its residual weight is at most its fault weight.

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
            bytes for each error mechanism.  Default: ``2**30`` (1 GiB).
        method: The exact search of residual weights: ``"auto"`` (the default),
            ``"brouwer_zimmermann"``, or ``"connected_cluster"`` (see
            :data:`~qldpc.codes.distance.CosetMethod`).  The methods certify the same circuits,
            and find the same smallest violating fault, but the ``output_pauli`` and
            ``residual_weight_lower_bound`` of a counterexample can differ (see
            ``BoundedFaultPropagationCounterexample``).  With ``"brouwer_zimmermann"``, the
            ``output_pauli`` and ``residual_weight_lower_bound`` can also change between versions
            of qLDPC when the searches that find them are costly.  With ``"auto"``, they can change
            in that case, and also when its choice of method changes.  Whether the circuit is
            certified, and its smallest violating fault, never change.

    Returns:
        A certificate of bounded fault propagation, which includes a counterexample if applicable.

    Raises:
        TypeError: If ``max_weight`` or ``memory_limit`` is not an integer, which a bool is not
            here, if ``css_weight`` is not a bool or None, or if ``output_qubits`` or
            ``post_select`` has an invalid type, such as a string or a non-integer index.
        ValueError: If ``max_weight`` or ``memory_limit`` is not positive, if ``output_qubits`` is
            empty, repeats a qubit, or has an index out of range, if ``post_select`` has an index
            out of range, if the output qubits do not end in one definite stabilizer state, if
            Stim cannot convert the circuit to a DEM, if ``method`` is unknown, or if ``method``
            is ``"connected_cluster"`` and errors on a state that is not CSS are weighed by their
            CSS weight.
    """
    if max_weight is not None:
        max_weight = _validate_max_weight(max_weight, "max_weight must be an integer or None")
    if not is_integer(memory_limit):
        raise TypeError("memory_limit must be an integer")
    if memory_limit < 1:
        raise ValueError("memory_limit must be positive")
    analysis = _analyze_circuit(
        state_prep_circuit, add_flags, post_select, css_weight, output_qubits, method
    )
    violation = find_smallest_violation(
        analysis.flags,
        analysis.syndromes,
        analysis.matrix,
        max_weight,
        analysis.css_weight,
        int(memory_limit),
        method,
    )
    return BoundedFaultPropagationCertificate(
        output_qubits=analysis.qubits,
        state_stabilizers=analysis.stabilizers,
        diagnostic_circuit=analysis.diagnostic_circuit,
        detector_error_model=analysis.dem,
        post_selection_detectors=analysis.selected,
        max_weight=max_weight,
        css_weight=analysis.css_weight,
        counterexample=(
            None if violation is None else _get_counterexample(*violation, len(analysis.qubits))
        ),
    )


def find_bounded_fault_propagation_violations(
    state_prep_circuit: stim.Circuit,
    *,
    max_weight: int,
    add_flags: bool = False,
    post_select: bool | Collection[int] | None = None,
    css_weight: bool | None = None,
    output_qubits: Sequence[int] | None = None,
    method: CosetMethod = "auto",
) -> BoundedFaultPropagationViolations:
    """List the minimal violations of bounded fault propagation in a state-preparation circuit.

    The faults, error mechanisms, post-selection, and bound are those of
    ``certify_bounded_fault_propagation``, which finds one smallest violation.  A minimal violation
    is a fault that passes post-selection and violates the bound, and contains no other such fault.
    Two error mechanisms are equivalent if they flip the same post-selection detectors and leave
    equivalent output errors, and two faults are equivalent if replacing some of the error
    mechanisms of one by equivalent ones gives the other.

    Up to fault weight ``max_weight``, this function lists one minimal violation of each set of
    equivalent ones, so every violating fault of fault weight at most ``max_weight`` that passes
    post-selection contains a listed fault or one equivalent to it (see the
    :guide:`guide to the listing <circuits/certification/fault_propagation.md#sec-all-violations>`).
    ``BoundedFaultPropagationViolations.get_equivalent_error_mechanisms`` gives the error
    mechanisms that are equivalent to a listed one, and the circuit errors that produce each.

    The listing time and the number of listed faults can grow exponentially with ``max_weight``.
    The listing runs on threads as in ``certify_bounded_fault_propagation``.

    Args:
        state_prep_circuit: Noisy Stim Clifford circuit starting in Stim's all-zero state.

    Keyword args:
        max_weight: The largest fault weight to list, a positive integer.
        add_flags: As in ``certify_bounded_fault_propagation``.
        post_select: As in ``certify_bounded_fault_propagation``.
        css_weight: As in ``certify_bounded_fault_propagation``.
        output_qubits: As in ``certify_bounded_fault_propagation``.
        method: As in ``certify_bounded_fault_propagation``.  It can change the ``output_pauli``
            and ``residual_weight_lower_bound`` of a violation, but not the faults that are listed.

    Returns:
        The listed faults, by increasing fault weight, with the circuit, DEM, and settings that
        they refer to.

    Raises:
        TypeError: If ``max_weight`` is not an integer, which a bool is not here, or as in
            ``certify_bounded_fault_propagation`` for the other arguments.
        ValueError: If ``max_weight`` is not positive, or as in
            ``certify_bounded_fault_propagation`` for the other arguments.
    """
    max_weight = _validate_max_weight(max_weight, "max_weight must be an integer")
    analysis = _analyze_circuit(
        state_prep_circuit, add_flags, post_select, css_weight, output_qubits, method
    )
    violations = find_all_violations(
        analysis.flags, analysis.syndromes, analysis.matrix, max_weight, analysis.css_weight, method
    )
    return BoundedFaultPropagationViolations(
        output_qubits=analysis.qubits,
        state_stabilizers=analysis.stabilizers,
        diagnostic_circuit=analysis.diagnostic_circuit,
        detector_error_model=analysis.dem,
        post_selection_detectors=analysis.selected,
        max_weight=max_weight,
        css_weight=analysis.css_weight,
        violations=tuple(
            _get_counterexample(*violation, len(analysis.qubits)) for violation in violations
        ),
    )


@dataclass(frozen=True)
class BoundedFaultPropagationCertificate:
    """The result of certifying bounded fault propagation in a state-preparation circuit.

    Equivalence, fault weight, Pauli weight, residual weight, and bounded fault propagation are as
    defined in ``certify_bounded_fault_propagation``.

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
        max_weight: The largest fault weight that the certificate covers, or None for no limit.
        css_weight: Whether the certificate chose CSS weight (True) or physical weight (False) as
            the Pauli weight.
        counterexample: The counterexample if ``certified`` is False, and None otherwise.  No
            fault that passes post-selection and has a smaller fault weight violates the bound.
    """

    output_qubits: tuple[int, ...]
    state_stabilizers: tuple[stim.PauliString, ...]
    diagnostic_circuit: stim.Circuit
    detector_error_model: stim.DetectorErrorModel
    post_selection_detectors: tuple[int, ...]
    max_weight: int | None
    css_weight: bool
    counterexample: BoundedFaultPropagationCounterexample | None

    @property
    def certified(self) -> bool:
        """Whether fault propagation is bounded, within the limit ``max_weight``."""
        return self.counterexample is None

    def get_equivalent_error_mechanisms(
        self, index: int
    ) -> dict[int, tuple[stim.CircuitErrorLocation, ...]]:
        """Find the error mechanisms equivalent to a given one, and the circuit errors of each.

        Two error mechanisms are equivalent if they flip the same post-selection detectors and leave
        equivalent output errors.

        Args:
            index: The index of an error mechanism among the error instructions of
                ``detector_error_model``, such as one of the ``fault_indices`` of the
                counterexample.

        Returns:
            A map, in increasing order of index, from each error mechanism equivalent to ``index``,
            ``index`` included, to the circuit errors that produce it.  Error mechanisms that flip
            the same detectors and observables, such as copies from the iterations of a REPEAT
            block, each get the circuit errors of all of them.

        Raises:
            TypeError: If ``index`` is not an integer, or is a bool.
            IndexError: If no error mechanism has this index.
        """
        return self._describer.get_equivalent_error_mechanisms(index)

    def __str__(self) -> str:
        """Summarize the certificate, and locate the faults of a counterexample in the circuit.

        Each error mechanism of a counterexample is traced to one circuit error that produces it,
        given by its Pauli error, noise instruction, qubits, instruction index, and tick.  If other
        circuit errors produce it or an equivalent error mechanism, their number follows (see
        ``get_equivalent_error_mechanisms``).
        Instruction indices start at 0 and index the instructions of the certified circuit, which
        are also the first instructions of ``diagnostic_circuit``.  Inside a REPEAT block, an index
        counts within the block, and the printout names the iteration, from 0, and the block's own
        index.
        """
        # Describe the settings, and summarize a certificate without a counterexample.
        limit = "any fault weight" if self.max_weight is None else f"fault weight {self.max_weight}"
        num_selected = len(self.post_selection_detectors)
        settings = _describe_settings(self.css_weight, num_selected)
        counterexample = self.counterexample
        if counterexample is None:
            return f"Bounded fault propagation certified up to {limit} {settings}"

        # Otherwise state the violation, and describe its fault.
        weight = counterexample.fault_weight
        lines = [f"Bounded fault propagation violated at fault weight {weight} {settings}"]
        descriptions = self._describer.describe(counterexample.fault_indices)
        lines += _describe_fault(
            counterexample, descriptions, self.output_qubits, bool(num_selected), "  "
        )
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
class BoundedFaultPropagationViolations:
    """The minimal violations of bounded fault propagation in a circuit, up to a fault weight.

    Returned by ``find_bounded_fault_propagation_violations``, whose docstring says which faults
    are listed.

    Attributes:
        output_qubits: As in ``BoundedFaultPropagationCertificate``.
        state_stabilizers: As in ``BoundedFaultPropagationCertificate``.
        diagnostic_circuit: As in ``BoundedFaultPropagationCertificate``.
        detector_error_model: As in ``BoundedFaultPropagationCertificate``.
        post_selection_detectors: As in ``BoundedFaultPropagationCertificate``.
        max_weight: The largest fault weight that the listing covers.
        css_weight: As in ``BoundedFaultPropagationCertificate``.
        violations: The listed faults, by increasing fault weight.
    """

    output_qubits: tuple[int, ...]
    state_stabilizers: tuple[stim.PauliString, ...]
    diagnostic_circuit: stim.Circuit
    detector_error_model: stim.DetectorErrorModel
    post_selection_detectors: tuple[int, ...]
    max_weight: int
    css_weight: bool
    violations: tuple[BoundedFaultPropagationCounterexample, ...]

    def get_equivalent_error_mechanisms(
        self, index: int
    ) -> dict[int, tuple[stim.CircuitErrorLocation, ...]]:
        """Find the error mechanisms equivalent to a given one, and the circuit errors of each.

        This works as ``BoundedFaultPropagationCertificate.get_equivalent_error_mechanisms`` does,
        with an ``index`` such as one of the ``fault_indices`` of a violation.
        """
        return self._describer.get_equivalent_error_mechanisms(index)

    def __str__(self) -> str:
        """Summarize the listed faults, and locate their error mechanisms in the circuit.

        The count of minimal violations counts one of each set of equivalent ones.  Each error
        mechanism is traced as in the printout of a ``BoundedFaultPropagationCertificate``.
        """
        # Count the listed faults, and describe the settings of the listing.
        settings = _describe_settings(self.css_weight, len(self.post_selection_detectors))
        limit = f"up to fault weight {self.max_weight} {settings}"
        if not self.violations:
            return f"No fault violates bounded fault propagation {limit}"
        number = _count(len(self.violations), "inequivalent minimal violation")
        lines = [f"{number} of bounded fault propagation {limit}"]

        # Describe each fault, after locating all of their error mechanisms at once.
        descriptions = self._describer.describe(
            index for violation in self.violations for index in violation.fault_indices
        )
        post_selected = bool(self.post_selection_detectors)
        for violation in self.violations:
            lines += _describe_fault(
                violation, descriptions, self.output_qubits, post_selected, "    "
            )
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

    A ``BoundedFaultPropagationCertificate`` or ``BoundedFaultPropagationViolations`` holds it, and
    the attributes below refer to that result.  Equivalence, fault weight, Pauli weight, output
    error, residual weight, and the bound are as defined in ``certify_bounded_fault_propagation``.
    With the method ``"auto"`` or ``"brouwer_zimmermann"``, the ``output_pauli`` and
    ``residual_weight_lower_bound`` of a counterexample can change between versions of qLDPC, as the
    searches that find them change (see ``method`` in ``certify_bounded_fault_propagation``).

    Attributes:
        fault_indices: The indices of the fault's error mechanisms among the error instructions of
            the result's ``detector_error_model``, in increasing order.
        output_pauli: A Pauli error that is equivalent to the fault's output error, on the output
            qubits in the order of the result's ``output_qubits``.  It need not be the output
            error itself, and its Pauli weight need not be the residual weight.
        output_syndrome: The syndrome of ``output_pauli``, and so of the output error: entry ``j``
            is 1 if the error anticommutes with the result's ``state_stabilizers[j]``.
        residual_weight_lower_bound: A lower bound on the fault's residual weight, which is the
            smallest Pauli weight of an error equivalent to ``output_pauli``; it exceeds
            ``fault_weight``.  The method ``"connected_cluster"`` gives ``fault_weight + 1``.
    """

    fault_indices: tuple[int, ...]
    output_pauli: stim.PauliString
    output_syndrome: tuple[int, ...]
    residual_weight_lower_bound: int

    @property
    def fault_weight(self) -> int:
        """The fault weight of this counterexample's fault."""
        return len(self.fault_indices)


class _CircuitAnalysis(NamedTuple):
    """The circuit's prepared state, its DEM, and the flags and syndrome of each error mechanism."""

    qubits: tuple[int, ...]
    stabilizers: tuple[stim.PauliString, ...]
    matrix: npt.NDArray[np.uint8]
    css_weight: bool
    diagnostic_circuit: stim.Circuit
    dem: stim.DetectorErrorModel
    selected: tuple[int, ...]
    flags: list[int]
    syndromes: list[int]


def _validate_max_weight(max_weight: int, type_error: str) -> int:
    """Return a maximum fault weight as a Python integer, after checking it."""
    if not is_integer(max_weight):
        raise TypeError(type_error)
    if max_weight < 1:
        raise ValueError("max_weight must be positive")
    return int(max_weight)


def _analyze_circuit(
    state_prep_circuit: stim.Circuit,
    add_flags: bool,
    post_select: bool | Collection[int] | None,
    css_weight: bool | None,
    output_qubits: Sequence[int] | None,
    method: CosetMethod,
) -> _CircuitAnalysis:
    """Check the arguments of a search of a circuit's faults, and analyze the circuit for it."""
    # CosetLeaderSearch checks the method too, but only after the costly analysis of the circuit.
    validate_method(method, CosetMethod, "coset")
    if css_weight is not None and not isinstance(css_weight, bool):
        raise TypeError("css_weight must be a bool or None")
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
    return _CircuitAnalysis(
        qubits,
        tuple(stabilizers),
        matrix,
        css_weight,
        diagnostic_circuit,
        dem,
        tuple(selected),
        flags,
        syndromes,
    )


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
    """Describe the Pauli weight and the post-selection of a search, as in "(CSS weight, ...)"."""
    metric = "CSS weight" if css_weight else "physical weight"
    selection = (
        f"post-selecting on {_count(num_selected, 'detector')}"
        if num_selected
        else "no post-selection"
    )
    return f"({metric}, {selection})"


def _describe_fault(
    fault: BoundedFaultPropagationCounterexample,
    descriptions: dict[int, str],
    output_qubits: Sequence[int],
    post_selected: bool,
    indent: str,
) -> list[str]:
    """Describe a fault by its error mechanisms, its output error, and its bound, line by line.

    The error mechanisms take their descriptions from ``_ErrorMechanismDescriber.describe``, and
    the lines on the output error and the bound start with ``indent``.
    """
    weight = fault.fault_weight
    passes = ", which passes post-selection" if post_selected else ""
    bound = fault.residual_weight_lower_bound
    return [
        f"  fault of {_count(weight, 'error mechanism')}{passes}:",
        *(f"    {descriptions[index]}" for index in fault.fault_indices),
        f"{indent}{_describe_output_error(fault, output_qubits)}",
        f"{indent}residual weight >= {bound} > fault weight {weight}",
    ]


def _describe_output_error(
    counterexample: BoundedFaultPropagationCounterexample, output_qubits: Sequence[int]
) -> str:
    """Describe the output error of a fault by the output qubits of its X and Z parts."""
    pauli = counterexample.output_pauli
    x_support = [output_qubits[qq] for qq in pauli.pauli_indices("XY")]
    z_support = [output_qubits[qq] for qq in pauli.pauli_indices("YZ")]
    return f"output error, up to stabilizers: X on {x_support}, Z on {z_support}"


class _ErrorMechanismDescriber:
    """Describes the error mechanisms of a search's result, with the circuit errors behind them.

    Two error mechanisms are equivalent if they flip the same post-selection detectors and the same
    detectors of the state stabilizers, which come last in ``detector_error_model``.  Stim explains
    error mechanisms by the detectors and observables that they flip, so copies of an error
    mechanism, as from the iterations of a REPEAT block, share their circuit errors.
    """

    def __init__(
        self, result: BoundedFaultPropagationCertificate | BoundedFaultPropagationViolations
    ) -> None:
        # Keep the circuit, and find the detectors that decide equivalence.
        self._circuit = result.diagnostic_circuit
        dem = result.detector_error_model
        first_stabilizer = dem.num_detectors - len(result.state_stabilizers)
        relevant = {f"D{detector}" for detector in result.post_selection_detectors}
        relevant.update(f"D{dd}" for dd in range(first_stabilizer, dem.num_detectors))

        # Group the error mechanisms by the relevant detectors that they flip.
        # TEMPORARY until reading a DEM's targets through stim's Python API is as fast as parsing
        # its text: see circuits/stim_workarounds.md#sec-dem-targets.
        self._errors: list[str] = []
        self._targets: list[tuple[str, ...]] = []
        self._classes: list[list[int]] = []
        classes: dict[frozenset[str], list[int]] = {}
        for index, (error, targets) in enumerate(_get_error_targets(dem)):
            self._errors.append(error)
            self._targets.append(tuple(sorted(targets)))
            members = classes.setdefault(frozenset(relevant.intersection(targets)), [])
            members.append(index)
            self._classes.append(members)

        # The circuit errors that Stim finds for each set of targets: all of them, or one.
        self._all_locations: dict[tuple[str, ...], tuple[stim.CircuitErrorLocation, ...]] = {}
        self._representatives: dict[tuple[str, ...], tuple[stim.CircuitErrorLocation, ...]] = {}

    def get_equivalent_error_mechanisms(
        self, index: int
    ) -> dict[int, tuple[stim.CircuitErrorLocation, ...]]:
        """Map each error mechanism equivalent to one to its circuit errors, after checking it."""
        if not is_integer(index):
            raise TypeError("The index of an error mechanism must be an integer")
        if not 0 <= index < len(self._errors):
            raise IndexError(f"There is no error mechanism with index {index}")
        members = self._classes[index]
        return dict(zip(members, self._explain(members, reduce=False)))

    def describe(self, indices: Iterable[int]) -> dict[int, str]:
        """Locate one circuit error of each of some error mechanisms, and count the equivalent ones.

        The count leaves out the circuit errors that copies of an error mechanism share.
        """
        indices = sorted(set(indices))
        members = sorted({jj for index in indices for jj in self._classes[index]})
        locations = dict(zip(members, self._explain(members, reduce=False)))
        representatives = self._explain(indices, reduce=True)
        descriptions = {}
        for index, representative in zip(indices, representatives):
            # Locate one circuit error, or, if Stim explains none, give Stim's text for the
            # instruction, which on some platforms has fewer digits than the DEM's text.
            description = (
                _describe_location(representative[0])
                if representative
                else str(stim.DetectorErrorModel(self._errors[index])[0])
            )
            circuit_errors = {str(loc) for jj in self._classes[index] for loc in locations[jj]}
            num_others = len(circuit_errors) - (1 if representative else 0)
            if num_others:
                description += f" (+{_count(num_others, 'equivalent circuit error')})"
            descriptions[index] = description
        return descriptions

    def _explain(
        self, indices: Sequence[int], reduce: bool
    ) -> list[tuple[stim.CircuitErrorLocation, ...]]:
        """Find the circuit errors of some error mechanisms, with one call to Stim for all."""
        explained = self._representatives if reduce else self._all_locations
        missing = {
            self._targets[jj]: self._errors[jj]
            for jj in indices
            if self._targets[jj] not in explained
        }
        if missing:
            explanations = self._circuit.explain_detector_error_model_errors(
                dem_filter=stim.DetectorErrorModel("\n".join(missing.values())),
                reduce_to_one_representative_error=reduce,
            )
            for explanation in explanations:
                targets = tuple(
                    sorted(str(term.dem_target) for term in explanation.dem_error_terms)
                )
                explained[targets] = tuple(explanation.circuit_error_locations)
            for targets in missing:
                explained.setdefault(targets, ())
        return [explained[self._targets[jj]] for jj in indices]


def _describe_location(location: stim.CircuitErrorLocation) -> str:
    """Describe a circuit error by its Pauli error, noise instruction, qubits, and position."""
    flips = [
        f"{tt.gate_target.pauli_type}{tt.gate_target.value}"
        for tt in location.flipped_pauli_product
    ]
    targets = location.instruction_targets
    if location.flipped_measurement is not None:
        flips.append(f"flip of measurement {location.flipped_measurement.record_index}")
    elif targets.gate.startswith("HERALDED_"):  # Stim gives no record index for a herald
        flips.append("flip of its herald")
    qubits = [
        tt.gate_target.value for tt in targets.targets_in_range if not tt.gate_target.is_combiner
    ]

    # Stack frames drill down from the top-level instruction into nested REPEAT blocks.
    frames = location.stack_frames
    position = f"instruction {frames[-1].instruction_offset}"
    for parent, child in zip(reversed(frames[:-1]), reversed(frames[1:])):
        position += (
            f" in iteration {child.iteration_index}"
            f" of REPEAT instruction {parent.instruction_offset}"
        )
    return (
        f"{' '.join(flips)} from {targets.gate} on qubits {qubits}"
        f" at {position}, tick {location.tick_offset}"
    )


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
