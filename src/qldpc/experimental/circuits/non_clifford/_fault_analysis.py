# SPDX-License-Identifier: Apache-2.0

"""Exact analysis of the faults of noisy Clifford+T circuits whose end-frame axes commute.

The notation is that of ``circuit_error_propagation`` and ``output_code``: the noiseless output is
``|Ψ> = W|s>``, with skeleton stabilizers ``S_i``, end-frame axes ``a_l``, and
``R_N = ∏_{l ∈ N} R_{π/2}(a_l)``.  The auxiliary signs ``χ_l`` give the signs of axis products
that stabilize ``|s>`` up to sign (``certification.md#sec-stabilizer-sets``), not the signs of the
rotations.  A fault with skeleton Pauli string ``P_F`` and flip set ``L`` leaves ``P_F W σ_L`` up
to phase, with ``σ_L = R_L†|s>``.  ``certification.md#sec-analysis`` proves that the analysis is
exact.

**Acceptance and sectors.**  The *measured Paulis* are the detectors that the analyzer post-selects
on, the ``Z`` of each qubit outside the data qubits, and the code stabilizers ``h_i``.  Outcomes
are relative to their noiseless values.  Each measured Pauli has a *proxy*, a Pauli string with
expectation +1 on ``|s>`` whose outcome on ``σ_L`` is that of the measured Pauli on ``W σ_L``.
So the outcome bits are ``f ⊕ y``, where ``f`` marks the measured Paulis that ``P_F`` anticommutes
with, and ``y`` holds the outcomes of the proxies on ``σ_L``.  The outcomes ``y`` are uniform over
an affine space ``A_L``, which ``_get_affine_space`` finds
(``certification.md#sec-branches``).  The points of ``A_L`` with the detector bits of ``f`` are the
equally likely *branches* of an accepted fault, and branches with equal syndromes ``z_h`` form a
*syndrome sector*.

**Residual weights.**  If the code has logical qubits and ``max_weight`` is positive, its distance
must exceed twice ``max_weight``.  Let ``E(z_h)`` be a Pauli string of weight at most
``max_weight`` with syndrome ``z_h``, if any, and ``m(z_h)`` the least such weight.  A sector has
residual weight ``m(z_h)`` if ``E(z_h)`` exists and each of its branches ``y`` passes the test
``R R_{A(R)} Π_y σ_L ∝ |s>`` for ``R = P_F E(z_h) X_{z_o}``, and a residual weight above
``max_weight`` otherwise (``certification.md#sec-residual``).  Here ``z_o`` holds the bits of the
qubits outside the data qubits, ``Π_y`` projects the proxies onto ``y``, and ``A(R)`` is the set of
axes that anticommute with ``R``.  The test depends only on ``L``, ``y``, and the *logical class* of
``R``, its commutation with the logical operators (``certification.md#sec-restoration``).
"""

from __future__ import annotations

import dataclasses
import operator
import sys
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from typing import Literal, TypeVar

import numpy as np
import numpy.typing as npt

from qldpc._binary import (
    get_num_words,
    int_to_words,
    multiply_packed,
    pack_bits,
    popcount_word,
    row_ints,
    row_reduce_packed,
    trailing_zeros_word,
    unpack_bits,
    words_to_int,
)
from qldpc._compilation import always_compiled
from qldpc.circuits._post_selection import is_integer
from qldpc.codes import CSSCode, QuditCode
from qldpc.codes.distance import CosetLeaderSearch, CosetMethod
from qldpc.codes.distance._method_names import validate_method
from qldpc.experimental.objects import _packed_paulis as packed

from .circuit_error_propagation import CircuitErrorPropagationTable
from .fault_analysis import (
    FaultAnalysisError,
    MaxWeightTooLargeError,
    NonCssCodeError,
    SyndromeSector,
    TooManyBranchesError,
)
from .output_code import (
    OutputCode,
    _get_anticommutation,
    _get_flipped_axes,
    _get_z_products,
    _multiply_selected,
    _PauliGroup,
    _solve,
    _unpack,
    get_output_code,
)

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")

# Bound the optional elimination to at most 1 MiB of packed rows and 1,024 pivots.
_MAX_SKELETON_AXES = 1024
_MAX_SKELETON_COORDINATES = 8192

# The phase test accepts these dimensions at any rank.  At lower rank it can use up to
# twice either dimension, but the number of active axes must obey the same bound.
_MAX_PHASE_AXES = 512
_MAX_PHASE_MEASURED = 8192
_PHASE_DIGIT_BITS = sys.int_info.bits_per_digit
_PHASE_DIGITS = (_MAX_PHASE_MEASURED + _PHASE_DIGIT_BITS - 1) // _PHASE_DIGIT_BITS
_MAX_PHASE_WORK = _PHASE_DIGITS * _MAX_PHASE_AXES * (_MAX_PHASE_AXES + 1) // 2

# Bound the single-label map's elimination to 1,024 columns of at most 16,384 bits each.
_MAX_LABEL_AXES = 1024
_MAX_LABEL_MEASURED = 16384

####################################################################################################
# analysis of faults


@dataclasses.dataclass(frozen=True)
class FaultAggregate:
    """The bits of a fault that ``FaultAnalyzer.analyze`` needs, from ``FaultAnalyzer.aggregate``.

    In each field, bit ``j`` stands for item ``j`` of the sequence that the field lists.  ``P_F`` is
    the product of the skeleton Pauli strings of the fault's circuit errors.

    Attributes:
        flip_set: The T gates, in the order of the propagation table, about whose end-frame axes
            the fault rotates.
        measured_bits: Which of the following ``P_F`` anticommutes with, in this order: the
            analyzer's ``post_selection_detectors``, the ``Z`` of each of its code's
            ``other_qubits``, and its code's stabilizers.
        logical_bits: Which logical operators of the code ``P_F`` anticommutes with: the logical X
            operators, then the logical Z operators.
    """

    flip_set: int
    measured_bits: int
    logical_bits: int


@dataclasses.dataclass(frozen=True)
class FaultAnalysis:
    """The acceptance probability and syndrome sectors of a fault.

    Attributes:
        acceptance_probability: The probability that the analyzer's post-selection accepts the
            fault.
        sectors: The syndrome sectors that the accepted state reaches, which are equally likely,
            in increasing order of their syndromes; empty if the fault is rejected.
    """

    acceptance_probability: float
    sectors: tuple[SyndromeSector, ...]


class FaultAnalyzer:
    """Exact analysis of faults of a noisy Clifford+T circuit whose end-frame axes commute.

    ``aggregate`` maps a fault, a set of circuit errors, to the ``FaultAggregate`` that ``analyze``
    and ``get_acceptance_probability`` take.  The module docstring describes the method and its
    terms, such as branches.  If ``max_weight`` is positive and the code has ``k > 0`` logical
    qubits, building the analyzer computes the code's distance.  The general correction search
    stores ``2^k`` extensions and checks them for each new syndrome.  For CSS codes with ``k > 1``
    and pure logical Z operators, it instead uses two complementary stabilizer bases for either
    weight.  Building and querying the coset searches can still be expensive.

    Args:
        max_weight: The largest ``SyndromeSector.residual_weight`` that ``analyze`` reports.  If
            the code has logical qubits, twice ``max_weight`` must be less than its distance.
        data_qubits: The qubits that hold the prepared state, as for ``get_output_code``.
        post_selection_detectors: The indices of the detectors to post-select on; all by default.
            ``get_output_code`` still requires every detector to be deterministic without noise.
        css_weight: Whether to weigh Pauli strings by CSS weight ``max(|x|, |z|)``, not physical
            weight, or None to choose CSS weight exactly if the stabilizer group of the code is
            generated by pure-X and pure-Z Pauli strings.  Default: False, physical weight.
        method: The method of the searches of light Pauli strings, as for ``CosetLeaderSearch``.
        max_branches: The largest number of branches that ``analyze`` enumerates for a fault.
        max_cache_entries: The largest number of entries of each table of ``cache``.

    Raises:
        ValueError: If ``max_weight`` is negative, ``max_branches`` or ``max_cache_entries`` is not
            positive, ``method`` is unknown, an index in ``post_selection_detectors`` is out of
            range, or ``get_output_code`` rejects ``data_qubits``.
        TypeError: If ``max_weight``, ``max_branches``, ``max_cache_entries``, or an index in
            ``post_selection_detectors`` is not an integer or is a bool, or ``get_output_code``
            rejects ``data_qubits``.
        OutputCodeError: If ``get_output_code`` raises it.
        NonCssCodeError: If ``css_weight`` is True and the code is not CSS.
        MaxWeightTooLargeError: If ``max_weight`` is too large for the code's distance.
    """

    def __init__(
        self,
        table: CircuitErrorPropagationTable,
        max_weight: int,
        *,
        data_qubits: Sequence[int] | None = None,
        post_selection_detectors: Iterable[int] | None = None,
        css_weight: bool | None = False,
        method: CosetMethod = "auto",
        max_branches: int = 2**10,
        max_cache_entries: int = 2**16,
    ) -> None:
        # check the arguments, and find the code of the output
        values = (max_weight, max_branches, max_cache_entries)
        if any(isinstance(value, bool) for value in values):
            raise TypeError(
                "max_weight, max_branches, and max_cache_entries must be integers, not bools"
            )
        max_weight, max_branches, max_cache_entries = (operator.index(value) for value in values)
        if max_weight < 0 or max_branches < 1 or max_cache_entries < 1:
            raise ValueError(
                "max_weight must be nonnegative, and max_branches and max_cache_entries positive,"
                f" not {max_weight}, {max_branches}, and {max_cache_entries}"
            )
        validate_method(method, CosetMethod, "coset")
        self._table = table
        self._max_branches = max_branches
        self._cache = FaultAnalysisCache(max_cache_entries)
        self._code = code = get_output_code(table, data_qubits)
        num_qubits = code.num_qubits

        # the detectors to post-select on
        num_detectors = len(code.detectors)
        if post_selection_detectors is None:
            self._post_selection_detectors = tuple(range(num_detectors))
        else:
            indices = list(post_selection_detectors)
            if not all(is_integer(index) for index in indices):
                raise TypeError("post_selection_detectors must contain integer detector indices")
            if not all(0 <= index < num_detectors for index in indices):
                raise ValueError(
                    f"The code has {num_detectors} detectors, so post_selection_detectors must lie"
                    f" in range({num_detectors}), not {indices}"
                )
            self._post_selection_detectors = tuple(sorted({int(index) for index in indices}))

        # check the code against the bound, and prepare the logical classes of light Pauli strings
        stabilizer_bits, logical_bits = _get_data_bits(code)
        self._corrections = _Corrections(
            stabilizer_bits,
            logical_bits,
            max_weight,
            None if css_weight is None else bool(css_weight),
            method,
        )

        # the skeleton stabilizers, the axes, the measured Paulis, and the logical operators
        skeleton_words, skeleton_phases = packed.from_stim_strings(
            code.skeleton_stabilizers, num_qubits
        )
        axis_words, axis_phases = packed.from_stim_strings(code.end_frame_t_axes, num_qubits)
        measured_words, logical_words = self._get_measured_and_logical_words(
            stabilizer_bits, logical_bits
        )
        self._num_detectors = len(self._post_selection_detectors)
        self._detector_mask = (1 << self._num_detectors) - 1
        self._num_measured = len(measured_words)
        self._syndrome_shift = self._num_detectors + len(code.other_qubits)

        # Only the affine spaces use selected skeleton coordinates.  The signs and proxies
        # need the full commutations of each axis with the skeleton stabilizers.
        skeleton = _PauliGroup(skeleton_words, skeleton_phases, num_qubits)
        axis_stabilizer_bits = _get_anticommutation(axis_words, skeleton_words)
        self._axis_stabilizer_words = _affine_skeleton_words(axis_stabilizer_bits)
        self._axis_measured_words = pack_bits(_get_anticommutation(axis_words, measured_words))
        self._flipped_axes = _get_flipped_axes(
            axis_words, axis_phases, axis_stabilizer_bits, skeleton
        )

        # The measured bits and all 2k logical bits for the single-label test.
        self._axis_bits = (
            tuple(
                zip(
                    map(words_to_int, self._axis_measured_words),
                    row_ints(_get_anticommutation(axis_words, logical_words)),
                )
            )
            if code.num_logical_qubits
            else None
        )

        # the proxies (certification.md#sec-branches)
        targets = _get_anticommutation(measured_words, skeleton_words)
        axis_sets, solved = _solve(axis_stabilizer_bits, targets)
        assert np.all(solved)
        proxy_words = _multiply_selected(axis_words, axis_phases, axis_sets)[0] ^ measured_words
        num_ys = np.array([packed.count_y(row) for row in proxy_words], dtype=np.int64)
        signs = skeleton.get_signs(proxy_words, num_ys % 4)
        assert np.all(signs != 0)

        # the arrays of the residual test
        self._skeleton_words, self._skeleton_phases = skeleton_words, skeleton_phases
        self._destabilizer_words = _get_dual_words(skeleton_words, num_qubits)
        self._axis_words, self._axis_phases = axis_words, axis_phases
        self._proxy_words, self._proxy_phases = proxy_words, (num_ys + 1 - signs) % 4

        # duals of the Z outside the data qubits, the h_i, and the logical operators, whose
        # products represent the classes of corrections
        self._class_duals = _get_dual_words(
            np.concatenate([measured_words[self._num_detectors :], logical_words]), num_qubits
        )

        # the flip set, bits f, and logical bits of each circuit error
        error_paulis = table.packed_skeleton_paulis
        self._error_bits = tuple(
            zip(
                map(words_to_int, table._packed_flip_sets()),
                _get_error_measurements(error_paulis, measured_words),
                row_ints(_get_anticommutation(error_paulis, logical_words)),
            )
        )

    @property
    def table(self) -> CircuitErrorPropagationTable:
        """The propagation table of the circuit."""
        return self._table

    @property
    def code(self) -> OutputCode:
        """The code of the noiseless output, from ``get_output_code``."""
        return self._code

    @property
    def cache(self) -> FaultAnalysisCache:
        """The cache that this analyzer shares between faults."""
        return self._cache

    @property
    def max_weight(self) -> int:
        """The largest ``SyndromeSector.residual_weight`` that ``analyze`` reports."""
        return self._corrections.max_weight

    @property
    def post_selection_detectors(self) -> tuple[int, ...]:
        """The indices of the detectors that the analyzer post-selects on, in increasing order."""
        return self._post_selection_detectors

    @property
    def css_weight(self) -> bool:
        """Whether the bound weighs Pauli strings by CSS weight, rather than physical weight."""
        return self._corrections.css_weight

    @property
    def max_branches(self) -> int:
        """The largest number of branches that ``analyze`` enumerates for a fault."""
        return self._max_branches

    def aggregate(self, circuit_errors: Iterable[int]) -> FaultAggregate:
        """Aggregate a fault for ``analyze`` and ``get_acceptance_probability``.

        Args:
            circuit_errors: The indices of the circuit errors of the fault in the propagation
                table; a repeated index cancels, and a negative index counts from the end.

        Raises:
            IndexError: If an index is out of range.
        """
        return _add_error_bits(self._error_bits, circuit_errors)

    def get_acceptance_probability(self, aggregate: FaultAggregate) -> float:
        """The probability that the analyzer's post-selection accepts a fault.

        It does not enumerate branches, so ``max_branches`` does not limit it.

        Raises:
            FaultAnalysisError: If a nonzero acceptance probability is too small for a float.
        """
        accepted = self._accept(aggregate)
        return 0.0 if accepted is None else accepted[0].acceptance_probability

    def analyze(self, aggregate: FaultAggregate) -> FaultAnalysis:
        """Find the acceptance probability and the syndrome sectors of a fault.

        Raises:
            TooManyBranchesError: If the accepted fault has more than ``max_branches`` branches.
            FaultAnalysisError: If a nonzero acceptance probability is too small for a float.
        """
        accepted = self._accept(aggregate)
        if accepted is None:
            return FaultAnalysis(0.0, ())
        entry, first_branch = accepted
        flip_set, measured_bits = aggregate.flip_set, aggregate.measured_bits

        # enumerate the branches, and find the residual weights sector by sector
        if 1 << len(entry.branch_rows) > self._max_branches:
            raise TooManyBranchesError(
                f"The fault has {1 << len(entry.branch_rows)} branches, more than the"
                f" {self._max_branches} that the analysis enumerates"
            )
        branches = [first_branch]
        for row in entry.branch_rows:
            branches += [other ^ row for other in branches]
        residual_weights: dict[int, int | None] = {}
        for branch in branches:
            syndrome = (measured_bits ^ branch) >> self._syndrome_shift
            if syndrome not in residual_weights or residual_weights[syndrome] is not None:
                residual_weights[syndrome] = self._get_residual_weight(
                    entry, flip_set, branch, syndrome, aggregate.logical_bits
                )
        sectors = tuple(
            SyndromeSector(syndrome, residual_weights[syndrome])
            for syndrome in sorted(residual_weights)
        )
        return FaultAnalysis(entry.acceptance_probability, sectors)

    def _accept(self, aggregate: FaultAggregate) -> tuple[_FlipSetEntry, int] | None:
        """The entry of a fault's flip set and a branch, or None if the fault is rejected."""
        cache = self._cache
        flip_set = aggregate.flip_set
        entry = cache._flip_sets.get(flip_set)
        if entry is None:
            entry = cache._store(cache._flip_sets, flip_set, self._get_flip_set_entry(flip_set))
        point = entry.offset
        mismatch = (point ^ aggregate.measured_bits) & self._detector_mask
        if mismatch:
            for pivot_bit, row in entry.detector_rows:
                if mismatch & pivot_bit:
                    point ^= row
                    mismatch ^= row & self._detector_mask
            if mismatch:
                return None
        if not entry.acceptance_probability:
            raise FaultAnalysisError(
                f"The acceptance probability 2^-{len(entry.detector_rows)} of the fault rounds to zero"
            )
        return entry, point

    def _get_residual_weight(
        self, entry: _FlipSetEntry, flip_set: int, branch: int, syndrome: int, logical_bits: int
    ) -> int | None:
        """``m(z_h)`` if ``P_F E(z_h) X_{z_o}`` exists and restores a branch, else None."""
        cache = self._cache
        try:
            correction = cache._syndromes[syndrome]
        except KeyError:
            correction = cache._store(
                cache._syndromes, syndrome, self._corrections.get_correction(syndrome)
            )
        if correction is None:
            return None
        correction_class, weight = correction
        logical_class = logical_bits ^ correction_class
        key = (flip_set, branch, logical_class)
        verdict = cache._verdicts.get(key)
        if verdict is None:
            label = self._get_mapped_class(entry, flip_set, branch)
            if label is None:
                verdict = self._test_correction(entry, branch, logical_class)
            else:
                verdict = label == logical_class
            cache._store(cache._verdicts, key, verdict)
        return weight if verdict else None

    def _get_mapped_class(self, entry: _FlipSetEntry, flip_set: int, branch: int) -> int | None:
        """The restoring class from the shared map, or None to solve for this flip set."""
        if self._code.num_logical_qubits != 1:
            return None
        axes = self._axis_bits
        assert axes is not None
        if len(axes) > _MAX_LABEL_AXES or self._num_measured > _MAX_LABEL_MEASURED:
            return None
        cache = self._cache
        if cache._flip_sets.get(flip_set) is not entry or not entry.contains(branch):
            return None
        if cache._label_map is None:
            cache._label_map = _SingleLabelMap(axes)
        if flip_set & cache._label_map.exceptions:
            return None
        return cache._label_map.label(branch)

    def _get_flip_set_entry(self, flip_set: int) -> _FlipSetEntry:
        """The affine space ``A_L`` of a flip set."""
        axes = np.flatnonzero(_to_bits(flip_set, len(self._flipped_axes)))
        offset, rows, pivots = _get_affine_space(
            axes,
            self._axis_stabilizer_words,
            self._axis_measured_words,
            self._flipped_axes,
            self._num_measured,
        )
        row_values = [words_to_int(row) for row in rows]
        detector_rows = tuple(
            (1 << int(pivot), row)
            for pivot, row in zip(pivots, row_values)
            if pivot < self._num_detectors
        )
        branch_rows = tuple(
            row for pivot, row in zip(pivots, row_values) if pivot >= self._num_detectors
        )
        return _FlipSetEntry(
            words_to_int(offset),
            detector_rows,
            branch_rows,
            2.0 ** -len(detector_rows),
            axes,
            pivots,
        )

    def _test_correction(self, entry: _FlipSetEntry, branch: int, logical_class: int) -> bool:
        """Whether a correction ``R`` with the given logical class restores the output on a branch.

        The branch ``y`` gives the commutation of ``R`` with the ``Z`` of the qubits outside the
        data qubits and with the ``h_i``.
        """
        restoring_class = self._get_restoring_class(entry, branch)
        if restoring_class is not None:
            return restoring_class == logical_class
        if self._code.num_logical_qubits == 1:
            verdict = self._test_phase(entry, branch, logical_class)
            if verdict is not None:
                return verdict
        return self._test_general(entry, branch, logical_class)

    def _test_general(self, entry: _FlipSetEntry, branch: int, logical_class: int) -> bool:
        """Compare signed stabilizers as in ``certification.md#sec-restoration``."""
        class_bits = branch >> self._num_detectors | logical_class << (
            self._num_measured - self._num_detectors
        )
        selected = _to_bits(class_bits, len(self._class_duals)).astype(bool)
        correction = np.bitwise_xor.reduce(self._class_duals[selected], axis=0)
        outcomes = _to_bits(branch, self._num_measured)[entry.pivots]
        return bool(
            _restores_output(
                self._skeleton_words,
                self._skeleton_phases,
                self._destabilizer_words,
                self._axis_words,
                self._axis_phases,
                self._proxy_words,
                self._proxy_phases,
                entry.flip_axes,
                entry.pivots,
                outcomes,
                correction,
            )
        )

    def _get_restoring_class(self, entry: _FlipSetEntry, branch: int) -> int | None:
        """The logical class that restores the branch, or None if the single-label test declines.

        For a supported branch, carry all logical bits through the reduction of the measured
        columns (see ``certification.md#sec-single-label``).
        """
        axis_bits = self._axis_bits
        if axis_bits is None:
            return None

        # Reduce the measured columns of G, carrying their logical classes from Q.
        reduced: dict[int, tuple[int, int]] = {}
        for axis in entry.flip_axes.tolist():
            measured_bits, logical_bits = axis_bits[axis]
            while measured_bits:
                pivot_bit = measured_bits & -measured_bits
                if pivot_bit not in reduced:
                    reduced[pivot_bit] = measured_bits, logical_bits
                    break
                row_measured_bits, row_logical_bits = reduced[pivot_bit]
                measured_bits ^= row_measured_bits
                logical_bits ^= row_logical_bits
            if not measured_bits and logical_bits:
                return None

        # Find Qt for a vector t with Gt = y, using the reduced columns.
        restoring_class = 0
        while branch:
            pivot_bit = branch & -branch
            if pivot_bit not in reduced:
                return None
            row_measured_bits, row_logical_bits = reduced[pivot_bit]
            branch ^= row_measured_bits
            restoring_class ^= row_logical_bits
        return restoring_class

    def _test_phase(self, entry: _FlipSetEntry, branch: int, logical_class: int) -> bool | None:
        """After a single-label miss, test the relative phase or return None for the general test.

        A supported branch has a lift among the active axes, so for one logical qubit the miss
        must be a logical ambiguity.  See ``certification.md#sec-phase``.
        """
        axes = self._axis_bits
        assert axes is not None
        # Only the limit on active axes depends on the flip set.  Check the circuit dimensions
        # before scanning a full branch, even if the flip set is small.
        state = self._cache._phase
        if state is False or len(entry.flip_axes) > _MAX_PHASE_AXES:
            return None
        if len(axes) > 2 * _MAX_PHASE_AXES or self._num_measured > 2 * _MAX_PHASE_MEASURED:
            self._cache._phase = False
            return None
        if not entry.contains(branch):
            return None
        if state is None:
            state = _PhaseTest.build(axes, self._flipped_axes, self._num_measured)
            if state is None:
                self._cache._phase = False
                return None
            self._cache._phase = state
        lift = state.lift(branch)
        if lift is None:
            return None

        pair, phase = state.get_phase(entry.flip_axes, lift)
        label = lift & 3
        if not pair:
            # The exponent is 0 if the lift survives and 2 if only its translate survives.
            assert phase in (0, 2)
            return logical_class == label ^ (state.invisible if phase else 0)
        if not phase & 1:
            # A real ratio makes the pair a logical Pauli eigenstate, unlike the target.
            return False

        # Remove the lift's translation before reusing a calibration on other branches.
        if not state.templates:
            hits = [q for q in range(4) if self._test_general(entry, branch, q)]
            assert len(hits) <= 1
            state.templates = {
                phase: hits[0] ^ label if hits else None,
                phase ^ 2: hits[0] ^ label ^ state.invisible if hits else None,
            }
        return state.templates[phase] == logical_class ^ label

    def _get_representatives(
        self, circuit_errors: Iterable[int]
    ) -> tuple[tuple[int, int, int], ...]:
        """Equivalent representatives of the circuit errors, in the order given.

        Each triple holds a flip set with the pivot bits cleared, measured bits, and logical bits.
        Summing these triples with ``_add_error_bits`` preserves the analysis of every fault
        (see ``certification.md#sec-representatives``).

        Raises:
            IndexError: If an index is out of range.
        """
        # reduce the A(S) of the skeleton stabilizers, carrying their measured and logical bits
        skeleton = self._skeleton_words
        measured_words, logical_words = self._get_measured_and_logical_words(
            *_get_data_bits(self._code)
        )
        labels = [
            _get_anticommutation(skeleton, words) for words in (measured_words, logical_words)
        ]
        rows, row_labels, pivots = row_reduce_packed(
            pack_bits(_get_anticommutation(skeleton, self._axis_words)),
            pack_bits(np.concatenate(labels, axis=1)),
            np.arange(len(self._axis_words) - 1, -1, -1, dtype=np.int64),
        )
        shifts = {
            1 << int(pivot): (words_to_int(row), words_to_int(label))
            for pivot, row, label in zip(pivots, rows, row_labels)
        }
        pivot_mask = sum(shifts)
        measured_mask = (1 << self._num_measured) - 1

        # clear the pivots of each flip set, with the bits of their rows
        representatives = []
        for index in circuit_errors:
            flip_set, measured_bits, logical_bits = self._error_bits[index]
            remaining = flip_set & pivot_mask
            while remaining:
                pivot_bit = remaining & -remaining
                remaining ^= pivot_bit
                row, label = shifts[pivot_bit]
                flip_set ^= row
                measured_bits ^= label & measured_mask
                logical_bits ^= label >> self._num_measured
            representatives.append((flip_set, measured_bits, logical_bits))
        return tuple(representatives)

    def _get_measured_and_logical_words(
        self, stabilizer_bits: npt.NDArray[np.uint8], logical_bits: npt.NDArray[np.uint8]
    ) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
        """The measured Paulis and the logical operators on all qubits, in the order of the bits.

        ``stabilizer_bits`` and ``logical_bits`` are those of ``_get_data_bits``.
        """
        code = self._code
        selected = [code.detectors[index] for index in self._post_selection_detectors]
        measured_words = np.concatenate(
            [
                packed.from_stim_strings(selected, code.num_qubits)[0],
                _get_z_products([[qubit] for qubit in code.other_qubits], code.num_qubits),
                _embed(stabilizer_bits, code.data_qubits, code.num_qubits),
            ]
        )
        return measured_words, _embed(logical_bits, code.data_qubits, code.num_qubits)


class FaultAnalysisCache:
    """The cache that a ``FaultAnalyzer`` shares between faults."""

    def __init__(self, max_entries: int) -> None:
        self._max_entries = max_entries
        self._flip_sets: OrderedDict[int, _FlipSetEntry] = OrderedDict()
        self._syndromes: OrderedDict[int, tuple[int, int] | None] = OrderedDict()
        self._verdicts: OrderedDict[tuple[int, int, int], bool] = OrderedDict()
        self._label_map: _SingleLabelMap | None = None
        # None before the first attempt, False if the circuit exceeds a setup limit.
        self._phase: _PhaseTest | Literal[False] | None = None

    @property
    def max_entries(self) -> int:
        """The largest number of entries of each table."""
        return self._max_entries

    @property
    def num_flip_sets(self) -> int:
        """The number of flip sets in the cache."""
        return len(self._flip_sets)

    @property
    def num_syndromes(self) -> int:
        """The number of syndromes in the cache."""
        return len(self._syndromes)

    @property
    def num_verdicts(self) -> int:
        """The number of residual verdicts in the cache."""
        return len(self._verdicts)

    def clear(self) -> None:
        """Remove all entries."""
        self._flip_sets.clear()
        self._syndromes.clear()
        self._verdicts.clear()
        self._label_map = None
        self._phase = None

    def _store(self, table: OrderedDict[_Key, _Value], key: _Key, value: _Value) -> _Value:
        """Store an entry in a table, after dropping its oldest entry if it is full."""
        if len(table) >= self._max_entries:
            table.popitem(last=False)
        table[key] = value
        return value


@dataclasses.dataclass(frozen=True, eq=False)
class _FlipSetEntry:
    """The affine space ``A_L`` of a flip set: the offset plus the span of the reduced rows.

    The offset and rows are integers with bit ``b`` for measured Pauli ``b``.  ``detector_rows``
    pairs each row whose pivot is a detector with the bit of its pivot, and ``branch_rows`` holds
    the others, which have no detector bits since the detectors come first.  So the detector bits of
    ``detector_rows`` form a reduced basis of the detector bits of the span of all rows.
    ``acceptance_probability`` is ``2^-len(detector_rows)``.
    """

    offset: int
    detector_rows: tuple[tuple[int, int], ...]
    branch_rows: tuple[int, ...]
    acceptance_probability: float
    flip_axes: npt.NDArray[np.int64]
    pivots: npt.NDArray[np.int64]

    def contains(self, branch: int) -> bool:
        """Whether the full outcome belongs to the signed affine space."""
        remaining = branch ^ self.offset
        for pivot_bit, row in self.detector_rows:
            if remaining & pivot_bit:
                remaining ^= row
        for row in self.branch_rows:
            if remaining & (row & -row):
                remaining ^= row
        return not remaining


class _SingleLabelMap:
    """A shared map from measured bits to logical labels (``certification.md#sec-single-label``)."""

    def __init__(self, axes: Sequence[tuple[int, int]]) -> None:
        # Keep the first independent measured columns, carrying their logical labels.
        basis: dict[int, tuple[int, int]] = {}
        for measured, label in axes:
            while measured:
                pivot = measured & -measured
                if pivot not in basis:
                    basis[pivot] = measured, label
                    break
                row, other = basis[pivot]
                measured ^= row
                label ^= other

        # Solve for both parity masks by back substitution, leaving free bits zero.
        self._low = self._high = 0
        for pivot in sorted(basis, reverse=True):
            measured, label = basis[pivot]
            delta = label ^ self.label(measured)
            if delta & 1:
                self._low |= pivot
            if delta & 2:
                self._high |= pivot

        # Check every occurrence, including dependent and zero columns.
        self.exceptions = sum(
            1 << index
            for index, (measured, label) in enumerate(axes)
            if self.label(measured) != label
        )

    def label(self, branch: int) -> int:
        """Apply the two parity masks to a full branch."""
        low = (branch & self._low).bit_count() & 1
        high = (branch & self._high).bit_count() & 1
        return low | (high << 1)


class _PhaseTest:
    """Fixed signed coordinates for ``certification.md#sec-phase``, independent of the flip set.

    The low two bits are the logical label.  Only the section uses full measured coordinates.
    """

    def __init__(
        self,
        section: dict[int, tuple[int, int]],
        invisible: int,
        axes: Sequence[tuple[int, int]],
        flipped: npt.NDArray[np.uint8],
    ) -> None:
        self.section = section
        self.invisible = invisible
        self.columns = tuple(
            (self._project(measured) | label, 1 - 2 * int(sign))
            for (measured, label), sign in zip(axes, flipped)
        )
        self.templates: dict[int, int | None] = {}

    @staticmethod
    def build(
        axes: Sequence[tuple[int, int]], flipped: npt.NDArray[np.uint8], num_measured: int
    ) -> _PhaseTest | None:
        """Reduce measured columns, returning ``None`` if the next pivot exceeds a setup limit."""
        # Charge each visit at the full width, including for sparse, high-position pivots.
        # See certification.md#sec-phase for the bound on visits at each prospective rank.
        bounded_rank = len(axes) > _MAX_PHASE_AXES or num_measured > _MAX_PHASE_MEASURED
        num_axes = max(len(axes), _MAX_PHASE_AXES)
        digits = max(_PHASE_DIGITS, (num_measured + _PHASE_DIGIT_BITS - 1) // _PHASE_DIGIT_BITS)

        # Reduce in axis order, carrying logical labels.  The only nonzero remainder with no
        # measured bits is the invisible logical label common to all ambiguous flip sets.
        section: dict[int, tuple[int, int]] = {}
        invisible = 0
        for measured, label in axes:
            while measured:
                pivot = measured & -measured
                if pivot not in section:
                    if bounded_rank:
                        rank = len(section) + 1
                        visits = (rank + 1) * (2 * num_axes - rank) // 2
                        if rank > _MAX_PHASE_AXES // 2 or visits * digits > _MAX_PHASE_WORK:
                            return None
                    section[pivot] = measured, label
                    break
                row, other = section[pivot]
                measured ^= row
                label ^= other
            else:
                assert not invisible or label in (0, invisible)
                invisible |= label
        assert invisible
        return _PhaseTest(section, invisible, axes, flipped)

    def lift(self, branch: int) -> int | None:
        """Lift the full branch by the fixed section, or decline if it is outside the span."""
        remaining = branch
        label = 0
        while remaining:
            row = self.section.get(remaining & -remaining)
            if row is None:
                return None
            remaining ^= row[0]
            label ^= row[1]
        return self._project(branch) | label

    def get_phase(self, axes: npt.NDArray[np.int64], lift: int) -> tuple[bool, int]:
        """Return whether both lifts occur and the exponent of i in the phase recurrence."""
        active = [self.columns[index] for index in axes.tolist()]
        # Add each outer product b bᵀ to H by XORing b into the rows where b has a set bit.
        rows = [0] * (len(self.section) + 2)
        for column, _ in active:
            bits = column
            while bits:
                index = bits.bit_length() - 1
                rows[index] ^= column
                bits ^= 1 << index

        # The exponent is s(v) + 2 u·v modulo four.  Each column with b·v = 1 contributes
        # the auxiliary sign χℓ to s(v).
        pair, witness = _get_phase_witness(rows, self.invisible)
        signed_count = sum(sign for column, sign in active if (column & witness).bit_count() & 1)
        return pair, (signed_count + 2 * (lift & witness).bit_count()) % 4

    def _project(self, measured: int) -> int:
        """Keep the measured pivots, leaving room for both logical bits."""
        return sum(1 << i for i, pivot in enumerate(self.section, 2) if measured & pivot)


def _get_phase_witness(rows: list[int], invisible: int) -> tuple[bool, int]:
    """Solve Hv = z or return False and a null vector separating z (certification.md#sec-phase)."""
    # Carry the row combinations so a contradiction supplies the separating vector.
    pivots: dict[int, tuple[int, int]] = {}
    for index, row in enumerate(rows):
        combination = 1 << index
        while row:
            pivot = row & -row
            if pivot not in pivots:
                pivots[pivot] = row, combination
                break
            other, mask = pivots[pivot]
            row ^= other
            combination ^= mask
        else:
            if (combination & invisible).bit_count() & 1:
                return False, combination

    # Back-substitute from the highest pivot, leaving free bits zero.  The same row
    # combination applied to z gives the right-hand side of each reduced equation.
    solution = 0
    for pivot in sorted(pivots, reverse=True):
        row, combination = pivots[pivot]
        if ((row & solution).bit_count() + (combination & invisible).bit_count()) & 1:
            solution |= pivot
    return True, solution


class _Corrections:
    """The logical class and least weight of the light Pauli strings with each syndrome.

    Light Pauli strings have weight at most ``max_weight``.  ``certification.md#sec-residual`` shows
    that, if twice ``max_weight`` is below the distance or there are no logical qubits, those with a
    common syndrome lie in one logical class.  The search finds that class.  ``stabilizers`` and
    ``logical_ops`` are binary matrices in ``[X|Z]`` order.  ``logical_ops`` holds the logical X
    operators, then the logical Z operators, which must form a symplectic basis, and for CSS weight
    the logical Z operators must be pure Z.  A logical class holds the commutation with
    ``logical_ops`` as bits, in their order.  If ``css_weight`` is None, CSS weight is chosen
    exactly if every row of ``stabilizers`` is pure X or pure Z.  ``OutputCode`` supplies such
    generators whenever the group that they generate admits them.
    """

    def __init__(
        self,
        stabilizers: npt.NDArray[np.uint8],
        logical_ops: npt.NDArray[np.uint8],
        max_weight: int,
        css_weight: bool | None,
        method: CosetMethod,
    ) -> None:
        num_data = stabilizers.shape[1] // 2
        num_logical = len(logical_ops) // 2

        # the code must be CSS for CSS weight and, if it has logical qubits, satisfy 2w < d
        code = QuditCode(stabilizers).maybe_to_css()
        if css_weight is None:
            css_weight = isinstance(code, CSSCode)
        self.max_weight, self.css_weight = max_weight, css_weight
        if css_weight and not isinstance(code, CSSCode):
            raise NonCssCodeError(
                "CSS weight needs a CSS stabilizer group, generated by pure-X and pure-Z Pauli"
                " strings, but the stabilizer group of the prepared state is not CSS"
            )
        if num_logical and max_weight and 2 * max_weight >= (distance := code.get_distance()):
            raise MaxWeightTooLargeError(
                f"2 max_weight = {2 * max_weight} is not below the distance {distance} of the code,"
                " so a syndrome can have Pauli strings of weight at most max_weight in several"
                " logical classes"
            )

        # no search is needed at w = 0, where only the syndrome 0 has a class, nor without data
        # qubits
        self._search = None
        if not (num_data and max_weight):
            return

        # Keep the original logical basis for the result, even when a search uses only X parts.
        swapped = np.concatenate([logical_ops[:, num_data:], logical_ops[:, :num_data]], axis=1)
        self._logical_duals = row_ints(swapped)
        self._num_stabilizers = len(stabilizers)

        # With pure checks and pure logical Z operators, an X witness fixes all the logical Z
        # bits at once.  Physical weight also admits frames without pure logical Z operators.
        logical_zs = logical_ops[num_logical:]
        complementary = (
            num_logical > 1 and isinstance(code, CSSCode) and not logical_zs[:, :num_data].any()
        )
        logical_xs = logical_ops[:num_logical].copy()
        if css_weight or complementary:
            logical_xs[:, num_data:] = 0
        self._x_search = None
        if complementary:
            self._z_checks = sum(
                1 << i for i, row in enumerate(stabilizers) if row[num_data:].any()
            )
            self._z_duals = self._logical_duals[num_logical:]
            self._x_search = CosetLeaderSearch(
                np.concatenate([stabilizers, logical_xs]), css_weight=True, method=method
            )
            self._search = CosetLeaderSearch(
                np.concatenate([stabilizers, logical_zs]), css_weight=css_weight, method=method
            )
            return

        # Otherwise try every extension by the logical X operators in one batch.
        self._search = CosetLeaderSearch(
            np.concatenate([stabilizers, logical_xs]), css_weight=css_weight, method=method
        )
        extension_bits = np.zeros((1 << num_logical, num_data), dtype=np.uint8)
        extension_bits[:, len(stabilizers) :] = (
            np.arange(1 << num_logical)[:, None] >> np.arange(num_logical)
        ) & 1
        self._extensions = self._search.pack_syndromes(extension_bits)

    def get_correction(self, syndrome: int) -> tuple[int, int] | None:
        """The logical class and least weight of the light Pauli strings with a syndrome, if any."""
        if self._search is None:
            return (0, 0) if syndrome == 0 else None

        # Only the X part of the witness contributes to its commutations with pure Z operators.
        if self._x_search is not None:
            witness = self._x_search.get_min_weight_bound(
                syndrome & self._z_checks, self.max_weight
            )
            if not witness.within_max_weight:
                return None
            z_bits = self._commutations(witness.representative, self._z_duals)
            extended = syndrome | z_bits << self._num_stabilizers
            batch = int_to_words(extended, get_num_words(self._search.num_qubits))[None]
        else:
            batch = self._extensions ^ int_to_words(syndrome, self._extensions.shape[1])

        # Minimize over whole errors in the requested metric, not just the witness's X part.
        weights = self._search.get_min_weights(batch, self.max_weight)
        (light,) = np.nonzero(weights <= self.max_weight)
        if not len(light):
            return None
        assert len(light) == 1
        weight = int(weights[light[0]])
        if not self._logical_duals:
            return 0, weight

        # Recover a Pauli to compute its commutations with the original logical operators.
        extended = words_to_int(batch[light[0]])
        bound = self._search.get_min_weight_bound(extended, weight)
        assert bound.within_max_weight
        return self._commutations(bound.representative, self._logical_duals), weight

    @staticmethod
    def _commutations(pauli: int, duals: tuple[int, ...]) -> int:
        """Commutation bits with operators whose swapped halves are packed in ``duals``."""
        return sum(((pauli & dual).bit_count() & 1) << i for i, dual in enumerate(duals))


def _affine_skeleton_words(bits: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint64]:
    """Pack the axis commutations with skeleton stabilizers for ``_get_affine_space``.

    Each column gives one stabilizer's commutations with all axes.  Within the setup limits,
    keep the first independent columns if doing so saves whole words.  Otherwise keep all
    columns.  See ``certification.md#sec-branches``.
    """
    num_axes, width = bits.shape
    words = pack_bits(bits)
    if (
        not num_axes
        or not width
        or num_axes > _MAX_SKELETON_AXES
        or width > _MAX_SKELETON_COORDINATES
    ):
        return words

    _, _, pivots = row_reduce_packed(
        words, np.empty((num_axes, 0), dtype=np.uint64), np.arange(width)
    )
    if get_num_words(len(pivots)) == words.shape[1]:
        return words
    return pack_bits(bits[:, pivots])


def _add_error_bits(
    error_bits: Sequence[tuple[int, int, int]], circuit_errors: Iterable[int]
) -> FaultAggregate:
    """The aggregate of the bits of circuit errors, given by their indices in ``error_bits``."""
    flip_set = measured_bits = logical_bits = 0
    for index in circuit_errors:
        error_flip_set, error_measured_bits, error_logical_bits = error_bits[index]
        flip_set ^= error_flip_set
        measured_bits ^= error_measured_bits
        logical_bits ^= error_logical_bits
    return FaultAggregate(flip_set, measured_bits, logical_bits)


def _get_error_measurements(
    errors: npt.NDArray[np.uint64], measured: npt.NDArray[np.uint64]
) -> tuple[int, ...]:
    """For each error, set bit j if the error anticommutes with measured Pauli j."""
    # Use packed multiplication only for at least 512 errors and 64 measured Paulis.  This
    # spreads the cost of building the 256-entry tables over many errors and fills at least one
    # output word.  Limit the unpacked transpose input to half the size of the pairwise method's
    # byte matrix, leaving room for the packed copies.
    width = 64 * errors.shape[1]
    if len(errors) < max(512, 2 * width) or len(measured) < 64:
        return row_ints(_get_anticommutation(errors, measured))

    # Swapping the X and Z halves turns the symplectic product into a binary dot product.
    # Keep the padding of each half so that the bits line up with the packed errors.
    half = measured.shape[1] // 2
    swapped = np.concatenate((measured[:, half:], measured[:, :half]), axis=1)
    columns = pack_bits(unpack_bits(swapped, width).T)
    product = multiply_packed(errors, columns)

    # Read each row as little-endian bytes to avoid a Python loop over its words.
    return tuple(int.from_bytes(row, "little") for row in product.astype("<u8", copy=False))


def _embed(
    bits: npt.NDArray[np.uint8], data_qubits: tuple[int, ...], num_qubits: int
) -> npt.NDArray[np.uint64]:
    """The words of Pauli strings on the data qubits, given by their bits, on all qubits."""
    num_data = len(data_qubits)
    xs = np.zeros((len(bits), num_qubits), dtype=bool)
    zs = np.zeros_like(xs)
    xs[:, list(data_qubits)] = bits[:, :num_data]
    zs[:, list(data_qubits)] = bits[:, num_data:]
    return packed.pack(xs, zs)


def _get_data_bits(code: OutputCode) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """The stabilizers and the logical X then Z operators of a code, as bits on its data qubits."""
    num_data = len(code.data_qubits)
    stabilizer_bits = _unpack(packed.from_stim_strings(code.stabilizers, num_data)[0], num_data)
    logical_strings = (*code.logical_xs, *code.logical_zs)
    logical_bits = _unpack(packed.from_stim_strings(logical_strings, num_data)[0], num_data)
    return stabilizer_bits, logical_bits


def _get_dual_words(words: npt.NDArray[np.uint64], num_qubits: int) -> npt.NDArray[np.uint64]:
    """Pauli strings ``d_i`` that anticommute only with ``words[i]``, which must be independent."""
    bits = _unpack(words, num_qubits)
    swapped = np.concatenate([bits[:, num_qubits:], bits[:, :num_qubits]], axis=1)
    duals, solved = _solve(np.ascontiguousarray(swapped.T), np.eye(len(words), dtype=np.uint8))
    assert np.all(solved)
    return packed.pack(duals[:, :num_qubits], duals[:, num_qubits:])


def _to_bits(value: int, width: int) -> npt.NDArray[np.uint8]:
    """The bits of a nonnegative integer, with bit ``j`` at index ``j``."""
    data = np.frombuffer(value.to_bytes((width + 7) // 8, "little"), dtype=np.uint8)
    return np.unpackbits(data, count=width, bitorder="little")


####################################################################################################
# compiled kernels


@always_compiled
def _get_affine_space(
    axes: npt.NDArray[np.int64],
    axis_stabilizer_words: npt.NDArray[np.uint64],
    axis_measured_words: npt.NDArray[np.uint64],
    flipped_axes: npt.NDArray[np.uint8],
    num_measured: int,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.int64]]:
    """The affine space ``A_L = v_L + rowspace(M_L)`` of the flip set ``L`` with the given axes.

    By ``certification.md#sec-branches``, ``M_L = Σ_{l ∈ L} κ_l g_lᵀ``, where ``κ_l`` and ``g_l``
    mark the ``S_i`` and the measured Paulis that anticommute with ``a_l``.  On the kernel ``U_L``
    of ``M_L``, ``v_L · u = |B|/2 + |{l ∈ B : χ_l = -1}|`` modulo 2 for the axes ``B`` of ``L`` with
    ``g_l · u = 1``.  Row ``l`` of ``axis_stabilizer_words`` holds the packed coordinates of
    ``κ_l`` retained by ``_affine_skeleton_words``.  Row ``l`` of ``axis_measured_words`` holds
    ``g_l``, packed, and ``flipped_axes[l]`` is 1 if ``χ_l = -1``.

    Returns:
        The offset, the rows of ``M_L`` reduced so that the lowest set bit of each, its pivot, is
        set in no other row, and their pivots, with the measured Paulis packed into words.  The
        offset is zero at the pivots.
    """
    num_words = axis_measured_words.shape[1]
    num_axes = len(axes)
    one = np.uint64(1)

    # Sum the g_l of the active axes that anticommute with each retained skeleton stabilizer.
    matrix = np.zeros((64 * axis_stabilizer_words.shape[1], num_words), dtype=np.uint64)
    for axis in axes:
        for word in range(axis_stabilizer_words.shape[1]):
            remaining = axis_stabilizer_words[axis, word]
            while remaining:
                row = 64 * word + int(trailing_zeros_word(remaining))
                for column_word in range(num_words):
                    matrix[row, column_word] ^= axis_measured_words[axis, column_word]
                remaining &= remaining - one

    # reduce them row by row, skipping the zero rows
    rows = np.zeros((min(num_axes, num_measured), num_words), dtype=np.uint64)
    pivots = np.zeros(len(rows), dtype=np.int64)
    rank = 0
    for new_row in matrix:
        if not new_row.any():
            continue
        for index in range(rank):
            pivot = pivots[index]
            if new_row[pivot // 64] >> np.uint64(pivot % 64) & one:
                for word in range(num_words):
                    new_row[word] ^= rows[index, word]
        pivot = -1
        for word in range(num_words):
            if new_row[word]:
                pivot = 64 * word + int(trailing_zeros_word(new_row[word]))
                break
        if pivot < 0:
            continue
        for index in range(rank):
            if rows[index, pivot // 64] >> np.uint64(pivot % 64) & one:
                for word in range(num_words):
                    rows[index, word] ^= new_row[word]
        rows[rank] = new_row
        pivots[rank] = pivot
        rank += 1

    # the columns of the g_l, as sets B of axes of L, and the axes of L with χ_l = -1
    num_set_words = (num_axes + 63) // 64
    sets = np.zeros((num_measured, num_set_words), dtype=np.uint64)
    flipped = np.zeros(num_set_words, dtype=np.uint64)
    for local in range(num_axes):
        bit = one << np.uint64(local % 64)
        if flipped_axes[axes[local]]:
            flipped[local // 64] |= bit
        for word in range(num_words):
            remaining = axis_measured_words[axes[local], word]
            while remaining:
                sets[64 * word + int(trailing_zeros_word(remaining)), local // 64] |= bit
                remaining &= remaining - one

    # For each nonpivot column c, form the set B of the kernel basis vector
    # u_c = e_c + Σ_{rows i with bit c} e_{pivot i}.  Pivot columns give zero.
    totals = sets.copy()
    is_pivot = np.zeros(num_measured, dtype=np.bool_)
    for index in range(rank):
        is_pivot[pivots[index]] = True
        for word in range(num_words):
            remaining = rows[index, word]
            while remaining:
                column = 64 * word + int(trailing_zeros_word(remaining))
                for set_word in range(num_set_words):
                    totals[column, set_word] ^= sets[pivots[index], set_word]
                remaining &= remaining - one

    # the offset: |B|/2 + |{l ∈ B : χ_l = -1}| modulo 2 in each column that is not a pivot
    offset = np.zeros(num_words, dtype=np.uint64)
    for column in range(num_measured):
        if is_pivot[column]:
            continue
        size = 0
        flips = 0
        for set_word in range(num_set_words):
            size += int(popcount_word(totals[column, set_word]))
            flips += int(popcount_word(totals[column, set_word] & flipped[set_word]))
        assert size % 2 == 0
        if (size // 2 + flips) % 2:
            offset[column // 64] |= one << np.uint64(column % 64)
    return offset, rows[:rank], pivots[:rank]


@always_compiled
def _restores_output(
    stabilizer_words: npt.NDArray[np.uint64],
    stabilizer_phases: npt.NDArray[np.int64],
    destabilizer_words: npt.NDArray[np.uint64],
    axis_words: npt.NDArray[np.uint64],
    axis_phases: npt.NDArray[np.int64],
    proxy_words: npt.NDArray[np.uint64],
    proxy_phases: npt.NDArray[np.int64],
    flip_axes: npt.NDArray[np.int64],
    projected: npt.NDArray[np.int64],
    outcomes: npt.NDArray[np.uint8],
    correction: npt.NDArray[np.uint64],
) -> bool:
    """Whether ``R R_{A(R)} Π_y σ_L ∝ |s>`` for a Pauli string ``R``.

    The stabilizers of ``|s>`` have sign +1 on it, and ``destabilizer_words[i]`` anticommutes with
    stabilizer ``i`` only.  ``flip_axes`` holds the axes of ``L``.  ``projected`` holds the proxies
    to project, and ``outcomes`` their outcomes in ``y``.  These outcomes must determine the other
    outcomes of a point of ``A_L``.  ``correction`` holds ``R``, whose phase does not matter.
    """
    rows = stabilizer_words.copy()
    phases = stabilizer_phases.copy()
    num_rows = len(rows)
    changed = np.zeros(num_rows, dtype=np.bool_)

    # σ_L = R_L†|s>: the π/2 rotation about -a_l for each axis of L
    for axis in flip_axes:
        negated_phase = (axis_phases[axis] + 2) % 4
        for row in range(num_rows):
            if packed.anticommutes(rows[row], axis_words[axis]):
                phases[row] = packed.conjugate_by_s_rotation(
                    rows[row], phases[row], axis_words[axis], negated_phase
                )
                changed[row] = True

    # project each proxy onto its outcome, at a row that anticommutes with it, which exists since
    # its outcome is random
    for index in range(len(projected)):
        proxy = projected[index]
        pivot = -1
        for row in range(num_rows):
            if packed.anticommutes(rows[row], proxy_words[proxy]):
                if pivot < 0:
                    pivot = row
                else:
                    phases[row] = packed.left_multiply(
                        rows[row], phases[row], rows[pivot], phases[pivot]
                    )
                    changed[row] = True
        assert pivot >= 0
        rows[pivot] = proxy_words[proxy]
        phases[pivot] = (proxy_phases[proxy] + 2 * outcomes[index]) % 4
        changed[pivot] = True

    # apply W† R W = R R_{A(R)}: the π/2 rotations about the axes in A(R), then R
    for axis in range(len(axis_words)):
        if packed.anticommutes(correction, axis_words[axis]):
            for row in range(num_rows):
                if packed.anticommutes(rows[row], axis_words[axis]):
                    phases[row] = packed.conjugate_by_s_rotation(
                        rows[row], phases[row], axis_words[axis], axis_phases[axis]
                    )
                    changed[row] = True
    for row in range(num_rows):
        if packed.anticommutes(rows[row], correction):
            phases[row] = (phases[row] + 2) % 4
            changed[row] = True

    # every changed row must equal, with its phase, the product of the stabilizers of |s> whose
    # destabilizers anticommute with it; the other rows still stabilize |s>
    product = np.zeros(rows.shape[1], dtype=np.uint64)
    for row in range(num_rows):
        if not changed[row]:
            continue
        product[:] = 0
        phase = 0
        for index in range(num_rows):
            if packed.anticommutes(rows[row], destabilizer_words[index]):
                phase = packed.left_multiply(
                    product, phase, stabilizer_words[index], stabilizer_phases[index]
                )
        if phase != phases[row]:
            return False
        for word in range(len(product)):
            if product[word] != rows[row, word]:
                return False
    return True
