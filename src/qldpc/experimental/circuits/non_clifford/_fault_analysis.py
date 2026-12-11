# SPDX-License-Identifier: Apache-2.0

"""Exact analysis of the faults of noisy Clifford+T circuits whose end-frame axes commute.

``FaultAnalyzer`` finds, for a fault of such a circuit, the probability that post-selection on the
detectors accepts it, the syndrome sectors of the code of the output that the accepted state
reaches, with their probabilities, and whether each sector is within a weight bound ``w``.

The notation is that of ``circuit_error_propagation`` and ``output_code``: the noiseless output is
``|Ψ> = W|s>``, with skeleton stabilizers ``S_i`` and end-frame axes ``a_l`` with signs ``χ_l``,
and ``R^±_N = ∏_{l ∈ N} R_{π/2}(±a_l)``.  A fault with skeleton Pauli string ``P_F`` and flip set
``L`` leaves ``P_F W σ_L`` up to phase, with ``σ_L = R^-_L|s>``.

**Acceptance and sectors.**  The *measured Paulis* are the detectors, the ``Z`` of each qubit
outside the data qubits, and the code stabilizers ``h_i``.  Each has a *proxy*, a Pauli string with
expectation +1 on ``|s>`` whose outcome on ``σ_L`` is that of the measured Pauli on ``W σ_L`` (step
4 of ``output_code``).  So the outcome bits are ``f ⊕ y``, where ``f`` marks the measured Paulis
that ``P_F`` anticommutes with, and ``y`` holds the outcomes of the proxies on ``σ_L``.  By Isaac H.
Kim, "Extended detector error model," arXiv:2612.09313 (2026), Eqs. (8) and (9), ``y`` is uniform
over ``A_L = v_L + rowspace(M_L)``.  Here ``M_L = Σ_{l ∈ L} κ_l g_lᵀ``, where ``κ_l`` and ``g_l``
mark the ``S_i`` and the measured Paulis that anticommute with ``a_l``, and on the kernel ``U_L``
of ``M_L``, ``v_L · J = |B|/2 + |{l ∈ B : χ_l = -1}|`` modulo 2 for the axes ``B`` of ``L`` with
``g_l · J = 1``.  The points of ``A_L`` with the detector bits of ``f`` are the equally likely
*branches* of an accepted fault, and branches with equal syndromes ``z_h`` form a *syndrome sector*.

**Residual verdicts.**  A sector is *within the bound* if, on each of its branches, the state of the
data qubits lies in the span of the ``E|ψ>``, for their noiseless state ``|ψ>`` and the Pauli
strings ``E`` of weight at most ``w``: physical weight, or, for a CSS code, CSS weight.  If the code
has logical qubits and ``2w < d`` for its distance ``d``, the ``E`` with a syndrome ``z_h`` differ
by stabilizers, so they map ``|ψ>`` to one state; let ``E(z_h)`` be one of them, if any.  A
``qldpc.codes.distance.CosetLeaderSearch`` on the ``h_i`` and the logical X operators (for CSS
weight, their X parts) finds it.  The sector is then within the bound exactly if ``E(z_h)`` exists
and, on each branch ``y``, ``R = P_F E(z_h) X_{z_o}`` gives ``R R^+_{A(R)} Π_y σ_L ∝ |s>``.  Here
``z_o`` holds the bits of the qubits outside the data qubits, ``Π_y`` projects the proxies onto
``y``, and ``A(R)`` is the set of axes that anticommute with ``R``.  A stabilizer tableau decides
this, which depends only on ``L``, ``y``, and the *logical class* of ``R``, its commutation with the
logical operators.
"""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Iterable, Sequence
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from qldpc._binary import (
    int_to_words,
    pack_bits,
    popcount_word,
    row_ints,
    trailing_zeros_word,
    words_to_int,
)
from qldpc._compilation import always_compiled
from qldpc.codes import CSSCode, QuditCode
from qldpc.codes.distance import CosetLeaderSearch
from qldpc.experimental.objects import _packed_paulis as packed

from .circuit_error_propagation import CircuitErrorPropagationTable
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

####################################################################################################
# analysis of faults


@dataclasses.dataclass(frozen=True)
class FaultAggregate:
    """The bits of a fault that ``FaultAnalyzer.analyze`` needs, from ``FaultAnalyzer.aggregate``.

    Each is the sum modulo 2 of the bits of the fault's circuit errors, with entry ``j`` in bit
    ``j``.  ``P_F`` is the product of the skeleton Pauli strings of the circuit errors.

    Attributes:
        flip_set: The flip set: the T gates, in the order of the propagation table, about whose
            end-frame axes the fault rotates.
        measured_bits: Which of the following ``P_F`` anticommutes with, in this order: the
            detectors of the analyzer's code, the ``Z`` of each of its ``other_qubits``, and its
            stabilizers.
        logical_bits: Which logical operators of the code ``P_F`` anticommutes with: the logical X
            operators, then the logical Z operators.
    """

    flip_set: int
    measured_bits: int
    logical_bits: int


@dataclasses.dataclass(frozen=True)
class SyndromeSector:
    """A syndrome sector that an accepted fault reaches.

    Attributes:
        syndrome: The syndrome, with bit ``i`` set if the outcome of stabilizer ``i`` of the code
            differs from its noiseless value.
        probability: The probability of the sector given acceptance, a dyadic fraction.
        within_bound: Whether, on each branch of the sector (see the module docstring), the state
            of the data qubits lies in the span of the states ``E|ψ>``, for their noiseless state
            ``|ψ>`` and the Pauli strings ``E`` of weight at most the analyzer's ``max_weight``.
    """

    syndrome: int
    probability: float
    within_bound: bool


@dataclasses.dataclass(frozen=True)
class FaultAnalysis:
    """The acceptance probability and syndrome sectors of a fault.

    Attributes:
        acceptance_probability: The probability that post-selection on all detectors accepts the
            fault: 0, or ``2^-c`` for an integer ``c``.
        sectors: The syndrome sectors that the accepted state reaches, in increasing order of their
            syndromes; empty if the fault is rejected.
    """

    acceptance_probability: float
    sectors: tuple[SyndromeSector, ...]


class FaultAnalyzer:
    """Exact analysis of faults of a noisy Clifford+T circuit whose end-frame axes commute.

    ``aggregate`` maps a fault, a set of circuit errors, to its ``FaultAggregate``.  From that,
    ``analyze`` finds the probability that post-selection on all detectors accepts the fault, the
    syndrome sectors that the accepted state reaches, and whether each is within the bound
    ``max_weight``.  ``get_acceptance_probability`` finds the acceptance probability alone.  The
    module docstring describes the method and its terms, such as branches.

    ``code`` is the code of the output, from ``get_output_code``, and syndromes refer to its
    stabilizers.  The analyzer keeps the work that faults share in ``cache``.  If ``max_weight`` is
    positive and the code has logical qubits, building the analyzer computes the code's distance.

    Args:
        table: The propagation table of the circuit.
        max_weight: The bound of ``SyndromeSector.within_bound``, a nonnegative integer.  If the
            code has logical qubits, twice ``max_weight`` must be less than its distance.
        data_qubits: The qubits that hold the prepared state, as for ``get_output_code``.  Default:
            the qubits of the rewritten circuit that are neither measured at its end nor discarded.
        css_weight: True to weigh Pauli strings by their CSS weight ``max(|x|, |z|)``, which needs
            a CSS code, or False (the default) to weigh them by their physical weight.
        max_branches: The largest number of branches that ``analyze`` enumerates for a fault.
            Default: ``2**10``.
        max_cache_entries: The largest number of entries of each table of the cache.  Default:
            ``2**16``.

    Raises:
        ValueError: If ``max_weight`` is negative, if ``max_branches`` or ``max_cache_entries`` is
            not positive, or if ``get_output_code`` rejects ``data_qubits``.
        TypeError: If ``max_weight``, ``max_branches``, or ``max_cache_entries`` is not an
            integer, or is a bool, or if ``get_output_code`` rejects ``data_qubits``.
        OutputCodeError: If ``get_output_code`` raises it, as for end-frame axes that do not
            commute.
        NonCssCodeError: If ``css_weight`` is True and the stabilizers of the code are not all of X
            type or Z type.
        MaxWeightTooLargeError: If the code has logical qubits and twice ``max_weight`` is at least
            its distance.
    """

    def __init__(
        self,
        table: CircuitErrorPropagationTable,
        max_weight: int,
        *,
        data_qubits: Sequence[int] | None = None,
        css_weight: bool = False,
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
        self._max_branches = max_branches
        self._cache = FaultAnalysisCache(max_cache_entries)
        self._code = code = get_output_code(table, data_qubits)
        num_qubits = code.num_qubits

        # check the code against the bound, and prepare the logical classes of light Pauli strings
        num_data = len(code.data_qubits)
        stabilizer_bits = _unpack(packed.from_stim_strings(code.stabilizers, num_data)[0], num_data)
        logical_strings = (*code.logical_xs, *code.logical_zs)
        logical_bits = _unpack(packed.from_stim_strings(logical_strings, num_data)[0], num_data)
        self._corrections = _Corrections(
            stabilizer_bits, logical_bits, max_weight, bool(css_weight)
        )

        # the skeleton stabilizers, the axes, the measured Paulis, and the logical operators
        skeleton_words, skeleton_phases = packed.from_stim_strings(
            code.skeleton_stabilizers, num_qubits
        )
        axis_words, axis_phases = packed.from_stim_strings(code.end_frame_t_axes, num_qubits)
        measured_words = np.concatenate(
            [
                packed.from_stim_strings(code.detectors, num_qubits)[0],
                _get_z_products([[qubit] for qubit in code.other_qubits], num_qubits),
                _embed(stabilizer_bits, code.data_qubits, num_qubits),
            ]
        )
        logical_words = _embed(logical_bits, code.data_qubits, num_qubits)
        self._num_detectors = len(code.detectors)
        self._detector_mask = (1 << self._num_detectors) - 1
        self._num_measured = len(measured_words)
        self._syndrome_shift = self._num_detectors + len(code.other_qubits)

        # the vectors κ_l and g_l of each axis, packed, and the axes with χ_l = -1
        skeleton = _PauliGroup(skeleton_words, skeleton_phases, num_qubits)
        axis_stabilizer_bits = _get_anticommutation(axis_words, skeleton_words)
        self._axis_stabilizer_words = pack_bits(axis_stabilizer_bits)
        self._axis_measured_words = pack_bits(_get_anticommutation(axis_words, measured_words))
        self._flipped_axes = _get_flipped_axes(
            axis_words, axis_phases, axis_stabilizer_bits, skeleton
        )

        # the proxies p_b ∝ b a_Q with p_b|s> = |s>, which exist by step 4 of output_code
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
        flip_sets = table._signature_bits[:, : table.num_t_gates].astype(np.uint8)
        error_paulis = table.packed_skeleton_paulis
        self._error_bits = tuple(
            zip(
                row_ints(flip_sets),
                row_ints(_get_anticommutation(error_paulis, measured_words)),
                row_ints(_get_anticommutation(error_paulis, logical_words)),
            )
        )

    @property
    def code(self) -> OutputCode:
        """The code of the noiseless output, from ``get_output_code``."""
        return self._code

    @property
    def cache(self) -> FaultAnalysisCache:
        """The work that the analyses of faults share, which holds only for this analyzer."""
        return self._cache

    @property
    def max_weight(self) -> int:
        """The bound of ``SyndromeSector.within_bound``."""
        return self._corrections.max_weight

    @property
    def css_weight(self) -> bool:
        """Whether the bound weighs Pauli strings by CSS weight, rather than physical weight."""
        return self._corrections.css_weight

    @property
    def max_branches(self) -> int:
        """The largest number of branches that ``analyze`` enumerates for a fault."""
        return self._max_branches

    def aggregate(self, circuit_errors: Iterable[int]) -> FaultAggregate:
        """The aggregate of a fault, for ``analyze`` and ``get_acceptance_probability``.

        Args:
            circuit_errors: The indices of the circuit errors of the fault in the propagation
                table; a repeated index cancels, and a negative index counts from the end.

        Returns:
            The aggregate of the fault.

        Raises:
            IndexError: If an index is out of range.
        """
        flip_set = measured_bits = logical_bits = 0
        for index in circuit_errors:
            error_flip_set, error_measured_bits, error_logical_bits = self._error_bits[index]
            flip_set ^= error_flip_set
            measured_bits ^= error_measured_bits
            logical_bits ^= error_logical_bits
        return FaultAggregate(flip_set, measured_bits, logical_bits)

    def get_acceptance_probability(self, aggregate: FaultAggregate) -> float:
        """The probability that post-selection on all detectors accepts a fault.

        It is the ``acceptance_probability`` of ``analyze``, found without the sectors, so
        ``max_branches`` does not limit it.

        Args:
            aggregate: The aggregate of the fault.

        Returns:
            The acceptance probability of the fault.
        """
        accepted = self._accept(aggregate)
        return 0.0 if accepted is None else accepted[0].acceptance_probability

    def analyze(self, aggregate: FaultAggregate) -> FaultAnalysis:
        """Find the acceptance probability and the syndrome sectors of a fault.

        Args:
            aggregate: The aggregate of the fault.

        Returns:
            The analysis of the fault.

        Raises:
            TooManyBranchesError: If the accepted fault has more than ``max_branches`` branches.
        """
        accepted = self._accept(aggregate)
        if accepted is None:
            return FaultAnalysis(0.0, ())
        entry, first_branch = accepted
        flip_set, measured_bits = aggregate.flip_set, aggregate.measured_bits

        # enumerate the branches, and decide them sector by sector
        if 1 << len(entry.branch_rows) > self._max_branches:
            raise TooManyBranchesError(
                f"The fault has {1 << len(entry.branch_rows)} branches, more than the"
                f" {self._max_branches} that max_branches allows"
            )
        branches = [first_branch]
        for row in entry.branch_rows:
            branches += [other ^ row for other in branches]
        counts: dict[int, int] = {}
        within_bound: dict[int, bool] = {}
        for branch in branches:
            syndrome = (measured_bits ^ branch) >> self._syndrome_shift
            counts[syndrome] = counts.get(syndrome, 0) + 1
            if within_bound.get(syndrome, True):
                within_bound[syndrome] = self._decide_branch(
                    entry, flip_set, branch, syndrome, aggregate.logical_bits
                )
        sectors = tuple(
            SyndromeSector(syndrome, counts[syndrome] / len(branches), within_bound[syndrome])
            for syndrome in sorted(counts)
        )
        return FaultAnalysis(entry.acceptance_probability, sectors)

    def _accept(self, aggregate: FaultAggregate) -> tuple[_FlipSetEntry, int] | None:
        """The entry of a fault's flip set and a point of ``A_L`` with the detector bits of ``f``.

        Returns None if no point of ``A_L`` has those detector bits, so that the fault is rejected.
        """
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
        return entry, point

    def _decide_branch(
        self, entry: _FlipSetEntry, flip_set: int, branch: int, syndrome: int, logical_bits: int
    ) -> bool:
        """Whether ``E(z_h)`` exists and ``R = P_F E(z_h) X_{z_o}`` restores the output on a branch.

        ``logical_bits`` are those of ``P_F``.
        """
        cache = self._cache
        correction_class = cache._syndromes.get(syndrome, -1)
        if correction_class == -1:
            correction_class = cache._store(
                cache._syndromes, syndrome, self._corrections.get_class(syndrome)
            )
        if correction_class is None:
            return False
        logical_class = logical_bits ^ correction_class
        key = (flip_set, branch, logical_class)
        verdict = cache._verdicts.get(key)
        if verdict is None:
            verdict = cache._store(
                cache._verdicts, key, self._test_correction(entry, branch, logical_class)
            )
        return verdict

    def _get_flip_set_entry(self, flip_set: int) -> _FlipSetEntry:
        """The affine space ``A_L = v_L + rowspace(M_L)`` of a flip set, by the law."""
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


class FaultAnalysisCache:
    """The work that the analyses of faults by a ``FaultAnalyzer`` share.

    Its analyzer fills it, and its entries hold only for that analyzer.  It has a table of flip
    sets, one of syndromes, and one of residual verdicts, each of at most ``max_entries`` entries.

    Args:
        max_entries: The largest number of entries of each table, a positive integer.
    """

    def __init__(self, max_entries: int) -> None:
        self._max_entries = max_entries
        self._flip_sets: dict[int, _FlipSetEntry] = {}
        self._syndromes: dict[int, int | None] = {}
        self._verdicts: dict[tuple[int, int, int], bool] = {}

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

    def _store(self, table: dict[_Key, _Value], key: _Key, value: _Value) -> _Value:
        """Store an entry in a table, after dropping its oldest entry if it is full."""
        if len(table) >= self._max_entries:
            del table[next(iter(table))]
        table[key] = value
        return value


class FaultAnalysisError(ValueError):
    """``FaultAnalyzer`` cannot analyze the faults of a circuit, or a fault."""


class NonCssCodeError(FaultAnalysisError):
    """CSS weight was requested for a code whose stabilizers are not all of X type or Z type."""


class MaxWeightTooLargeError(FaultAnalysisError):
    """The code has logical qubits, and twice ``max_weight`` is at least its distance."""


class TooManyBranchesError(FaultAnalysisError):
    """An accepted fault has more branches than the analyzer enumerates."""


@dataclasses.dataclass(frozen=True, eq=False)
class _FlipSetEntry:
    """The affine space ``A_L`` of a flip set, as integers with bit ``b`` for measured Pauli ``b``.

    ``A_L`` is the offset plus the span of the reduced rows.  ``detector_rows`` holds each row
    whose pivot is a detector, with the bit of its pivot, and ``branch_rows`` the others, which have
    no detector bits since the detectors come first.  ``flip_axes`` holds the axes of ``L``, and
    ``pivots`` the pivots of all rows.  The acceptance probability ``2^-len(detector_rows)`` is
    stored so that a fault need not compute it.
    """

    offset: int
    detector_rows: tuple[tuple[int, int], ...]
    branch_rows: tuple[int, ...]
    acceptance_probability: float
    flip_axes: npt.NDArray[np.int64]
    pivots: npt.NDArray[np.int64]


class _Corrections:
    """The logical classes of the Pauli strings of weight at most ``max_weight`` with each syndrome.

    The code is given by its stabilizers and by its logical X operators followed by its logical Z
    operators, as binary matrices in ``[X|Z]`` order.  The logical operators must form a symplectic
    basis, and for CSS weight the logical Z operators must have Z type.  A logical class is the
    commutation with the logical operators, as bits in this order.

    Attributes:
        max_weight: The weight bound ``w``.
        css_weight: Whether to weigh Pauli strings by CSS weight, rather than physical weight.
    """

    def __init__(
        self,
        stabilizers: npt.NDArray[np.uint8],
        logical_ops: npt.NDArray[np.uint8],
        max_weight: int,
        css_weight: bool,
    ) -> None:
        self.max_weight, self.css_weight = max_weight, css_weight
        num_data = stabilizers.shape[1] // 2
        num_logical = len(logical_ops) // 2

        # the code must be CSS for CSS weight and, if it has logical qubits, satisfy 2w < d
        code = QuditCode(stabilizers).maybe_to_css()
        if css_weight and not isinstance(code, CSSCode):
            raise NonCssCodeError(
                "CSS weight needs a CSS code, but the stabilizers of the code are not all of X type"
                " or Z type"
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

        # Search the group of the stabilizers and the logical X operators.  For CSS weight, take
        # the X parts of the latter, which still commute and stay independent, since the code is
        # CSS and its logical Z operators have Z type; the group is then CSS, which makes the
        # search about 40 times faster.
        search_logicals = logical_ops[:num_logical].copy()
        if css_weight:
            search_logicals[:, num_data:] = 0
        self._search = CosetLeaderSearch(
            np.concatenate([stabilizers, search_logicals]), css_weight=css_weight
        )

        # the logical operators with swapped halves, whose AND with an error has the parity of
        # their commutation
        swapped = np.concatenate([logical_ops[:, num_data:], logical_ops[:, :num_data]], axis=1)
        self._logical_duals = row_ints(swapped)

        # the 2^k syndromes that extend the syndrome 0, with bits for the logical X operators
        extension_bits = np.zeros((1 << num_logical, num_data), dtype=np.uint8)
        extension_bits[:, len(stabilizers) :] = (
            np.arange(1 << num_logical)[:, None] >> np.arange(num_logical)
        ) & 1
        self._extensions = self._search.pack_syndromes(extension_bits)
        self._num_stabilizers = len(stabilizers)

    def get_class(self, syndrome: int) -> int | None:
        """The logical class of the Pauli strings with a syndrome and weight at most ``w``.

        Returns None if there are none.
        """
        if self._search is None:
            return 0 if syndrome == 0 else None

        # the extension of the syndrome with an error of weight at most w, which is unique
        batch = self._extensions ^ int_to_words(syndrome, self._extensions.shape[1])
        weights = self._search.get_min_weights(batch, self.max_weight)
        (light,) = np.nonzero(weights <= self.max_weight)
        if not len(light):
            return None
        assert len(light) == 1

        # the logical class of such an error
        extended = syndrome | int(light[0]) << self._num_stabilizers
        bound = self._search.get_min_weight_bound(extended, self.max_weight)
        assert bound.within_max_weight
        return sum(
            ((bound.representative & dual).bit_count() & 1) << index
            for index, dual in enumerate(self._logical_duals)
        )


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


def _get_dual_words(words: npt.NDArray[np.uint64], num_qubits: int) -> npt.NDArray[np.uint64]:
    """Pauli strings ``d_i`` that anticommute only with Pauli string ``i`` of ``words``.

    The Pauli strings must be independent.
    """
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
    """The affine space ``A_L = v_L + rowspace(M_L)`` of the flip set with the given axes.

    Row ``l`` of ``axis_stabilizer_words`` and of ``axis_measured_words`` holds the packed vectors
    ``κ_l`` and ``g_l``, and ``flipped_axes[l]`` is 1 if ``χ_l = -1``.  The rows of ``M_L`` are
    reduced, so that the lowest set bit of each, its pivot, is set in no other row.  Then the
    kernel ``U_L`` has the basis ``J_c = e_c + Σ_{rows i with bit c} e_{p_i}`` over the columns
    ``c`` that are not pivots, for the pivots ``p_i``.  The offset has the bit of ``v_L · J_c`` in
    each such column ``c``, and zeros at the pivots.

    Returns:
        The offset, the reduced rows, and their pivots, with the measured Paulis packed into words.
    """
    num_words = axis_measured_words.shape[1]
    num_axes = len(axes)
    one = np.uint64(1)

    # the rows of M_L: row i is the sum of the g_l of the axes l of L that anticommute with S_i
    matrix = np.zeros((64 * axis_stabilizer_words.shape[1], num_words), dtype=np.uint64)
    for axis in axes:
        for word in range(axis_stabilizer_words.shape[1]):
            remaining = axis_stabilizer_words[axis, word]
            while remaining:
                row = 64 * word + int(trailing_zeros_word(remaining))
                for column_word in range(num_words):
                    matrix[row, column_word] ^= axis_measured_words[axis, column_word]
                remaining &= remaining - one

    # reduce them row by row, which skips the zero rows, unlike a reduction column by column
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

    # the set B of J_c for each column c, from the columns of the g_l at c and at the pivots of
    # the rows with bit c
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
    """Whether ``R R^+_{A(R)} Π_y σ_L ∝ |s>``, for a Pauli string ``R``, by a stabilizer tableau.

    The stabilizers of ``|s>`` have sign +1 on it, and ``destabilizer_words[i]`` anticommutes with
    stabilizer ``i`` only.  ``flip_axes`` holds the axes of ``L``.  ``projected`` holds the proxies
    to project, and ``outcomes`` their outcomes in ``y``.  These outcomes must determine the other
    outcomes of a point of ``A_L``.  ``correction`` holds ``R``, whose phase does not matter.
    """
    rows = stabilizer_words.copy()
    phases = stabilizer_phases.copy()
    num_rows = len(rows)
    changed = np.zeros(num_rows, dtype=np.bool_)

    # σ_L = R^-_L|s>: the π/2 rotation about -a_l for each axis of L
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

    # apply W† R W = R R^+_{A(R)}: the π/2 rotations about the axes in A(R), then R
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
    # destabilizers anticommute with it; the other rows still stabilize |s>, and skipping them
    # makes the test about 4 times faster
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
