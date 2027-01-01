# SPDX-License-Identifier: Apache-2.0

"""Listing of the candidate faults of a noisy Clifford+T circuit whose end-frame axes commute.

The notation is that of ``circuit_error_propagation`` and ``_fault_analysis``.  ``FaultEnumerator``
lists the candidate faults of the circuit of a ``FaultAnalyzer``, one fault weight at a time.  It
groups classes of circuit errors so that joining groups fixes the flip set of a fault before its
last class is chosen.  One lookup then returns the last classes that make the fault accepted, so no
rejected set of classes is formed.  ``certification.md#sec-listing`` proves that the listing is
exact.

**Bits.**  Let ``S`` be the detectors that the analyzer post-selects on, its first ``|S|`` measured
Paulis, and let ``π_S`` keep their coordinates.  For a circuit error ``e``, ``L_e`` is the flip
set and the *flags* ``f_e`` are the low ``|S|`` measured bits of its ``FaultAggregate``.
The guide writes these flags as ``π(f)``.  A T gate ``l`` has ``g_l``, the bits of its end-frame
axis in all measured Paulis.  Members of a class of ``get_merged_circuit_errors`` have equal
aggregates (``certification.md#sec-classes``), so every choice of one member of each class of a
fault has the aggregate of the first members.

**Acceptance.**  The *accepted coset* of a flip set ``L`` is ``C_L = π_S(A_L) = o_L + B_L``, with
``A_L = v_L + rowspace(M_L)`` from ``_get_affine_space``, ``o_L = π_S(v_L)``, and
``B_L = π_S(rowspace(M_L))``.  A fault with flags ``f_F`` and flip set ``L`` is accepted exactly if
``f_F ∈ C_L``.  Calling ``_get_affine_space`` with the ``π_S(g_l)`` in place of the ``g_l`` gives a
point of ``C_L`` and a basis of ``B_L`` (``certification.md#sec-branches``).

**Span.**  Let ``Γ`` be the span of all ``π_S(g_l)``, which contains every ``C_L``
(``certification.md#sec-remainders``).  Let ``Γ`` have the basis in reduced row echelon form whose
pivots are the lowest set bits of its rows.  ``ρ(f)`` reduces ``f`` modulo that basis, and ``γ(f)``
holds the bits of ``f`` at the pivots, the coordinates of ``f ⊕ ρ(f)`` in the basis.  An accepted
fault has ``ρ(f_F) = 0``.  Then ``f_F ⊕ o_L`` lies in ``Γ``, on which ``γ`` is injective, so the
fault is accepted exactly if ``γ(f_F) ⊕ γ(o_L)`` lies in ``γ(B_L)``.

**Listing.**  The *bin* of a class ``c`` is ``(ρ(f_c), L_c)``.  A *value* is a bin and the flags
``f_c`` of one of its classes, and holds the classes of the bin with those flags.  Bins are ranked
by their numbers of values, then by their smallest classes, and the values of a bin by their
smallest classes.  At fault weight ``w``, with ``s = max(1, floor(w / 2))``, the listing takes
four steps:

1. A *half table* holds the nondecreasing sequences of ``s`` bins, keyed by their sums of ``ρ``.
   Each nondecreasing sequence of ``w - s`` bins joins those with the same key that start at or
   after its last bin; at ``w = 1``, the empty sequence joins every sequence with key 0.  This
   yields each nondecreasing sequence of ``w`` bins with ``Σ ρ = 0`` once
   (``certification.md#sec-bin-joins``).

   At weight three, the listing can use a set bit of the first remainder to cut down the
   number of lookups in the same table (``certification.md#sec-three-bins``).

   If the table is too large at weight four, ``_join_four_bins`` handles two cases instead.
   It finds four distinct remainders whose XOR is zero and also combines two pairs of equal
   remainders, including four copies of one remainder.  It lists the bins in the same order,
   skipping sequences that would force a repeated value in step 3
   (``certification.md#sec-four-bins``).

   Above weight four, the listing first tries matching by set bits if the bin capacities fit.
   It uses the remainders as keys and the numbers of values as capacities.  See
   ``certification.md#sec-bin-joins`` for when the listing falls back to the half table and
   ``circuits/certification/fault_propagation.md#sec-sparse-matching`` for the matching rule.
2. The sum of the flip sets of the bins is ``L``.  ``_get_coset`` computes the accepted coset
   directly in the pivot coordinates ``γ``.  A *closing index* reduces ``γ(f)`` for each value
   of the last bin modulo the resulting basis of ``γ(B_L)``.
3. Each choice of values of the first ``w - 1`` bins, increasing within each bin, probes the closing
   index for the values that make ``γ(f_F) ⊕ γ(o_L)`` lie in ``γ(B_L)``.  If the last two bins
   agree, it keeps only values after the previous one, or equal to it at ``w = 2``.
4. A rank test removes the value tuples with zero subsets (see ``FaultEnumerator``).  Each
   remaining one expands into one class of each value, or two distinct classes of a value repeated
   at ``w = 2``, and the realizable choices are listed.

Bins are ranked so that the largest bin of a sequence comes last, where it is probed rather than
enumerated.  The *canonical sequence* of a fault lists its classes by the ranks of their bins, then
of their values, then by index.  The listing forms only canonical sequences, and that of each
candidate once.  Keeping only the ``w`` smallest channels of each class does not change which faults
are realizable.  ``certification.md#sec-closing`` proves these two claims.
"""

from __future__ import annotations

import dataclasses
import math
import operator
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from qldpc._binary import (
    get_rank_packed,
    int_to_words,
    multiply_packed,
    pack_bits,
    row_reduce_packed,
    trailing_zeros_word,
    unpack_bits,
)
from qldpc._compilation import always_compiled
from qldpc.circuits.certification import _xor_join

from ._fault_analysis import FaultAnalyzer, _get_affine_space
from .fault_analysis import FaultEnumerationLimitError

_Value = TypeVar("_Value")
_Label = tuple[int, int, int]

# The accepted cosets and closing indices of a batch of bin sequences (see ``_get_probe_data``).
_ProbeData = tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.uint64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.uint64],
    npt.NDArray[np.int64],
]

# The byte limit for the half table or an alternative listing.
_MAX_HALF_BYTES = 2**28

# The number of bin sequences that a listing joins and probes at once.
_BATCH = 2**12

# The largest number of rows of a chunk of a listing, and of value tuples that it expands at once.
_CHUNK_ROWS = 2**12

# Width-dependent workspace, set-bit incidences, and work limits for the optional pair index.
_MAX_PAIR_BYTES = 2**25
_MAX_PAIR_BITS = 2**21
_MAX_PAIR_LOOKUPS = 2**25
_MAX_PAIR_WORD_TESTS = 2**31

# Each word adds 8 tables of 256 eight-byte entries to a cached hash table.  Limit this
# search to 2 MiB per table, or 16 MiB across the eight entries shared with other joins.
_MAX_PAIR_WORDS = 128

# For wider labels, sample at most this many classes per detector and drop denser columns.
_MAX_PIVOT_CLASSES = 512

# The largest numbers of accepted cosets and of closing indices that a listing keeps.
_MAX_COSETS = 2**16
_MAX_INDICES = 2**16

# The progress of the joining of half sequences, in the first entry of its state.
_NOT_STARTED, _STARTED, _DONE = 0, 1, 2

####################################################################################################
# enumeration of candidate faults


class FaultEnumerator:
    """Lists the candidate faults of a circuit whose end-frame axes commute, one weight at a time.

    The enumerator uses the propagation table, the post-selected detectors, and the acceptance of
    a ``FaultAnalyzer``; one built with ``max_weight=0`` computes no distance.  Its *classes* are
    those of ``get_merged_circuit_errors`` whose output signatures are not 0, numbered in the order
    of their first circuit errors.  A class ``c`` has flags ``f_c`` and flip set ``L_c``, the bits
    of its circuit errors described in the module docstring, and *extended flags*
    ``ε_c = (L_c, f_c)``.  A *fault* is here a set of distinct classes, and its fault weight is
    their number.  A fault of weight ``w >= 1`` is a *candidate* if

    1. the analyzer accepts it with positive probability;
    2. one member of each class can be chosen so that their channels are distinct; and
    3. if ``w >= 2``, no nonempty proper subset of it has extended flags that sum to 0, as for the
       irreducible accepted faults of ``qldpc.circuits.certify_bounded_fault_propagation``.

    Condition 3 holds exactly if ``rank Φ_F = w``, or ``rank Φ_F = w - 1`` and ``Σ ε_c = 0``, for
    the matrix ``Φ_F`` whose columns are the ``ε_c`` of the fault
    (``certification.md#sec-zero-subsets``).  So a candidate has ``w <= rank Φ + 1`` for the
    matrix ``Φ`` of the ``ε_c`` of all classes, and ``w`` is at most the number ``C`` of channels
    that the members of classes use.

    The ordinary half-table join stores all nondecreasing sequences of
    ``s = max(1, floor(w / 2))`` bins and streams those of ``w - s`` bins.  Its cost grows with
    both counts.  At weight three, the listing can instead use a bit index to probe the same
    singleton table without scanning every pair of bins.  At weight four, if the table is too
    large, the listing instead indexes combinations of remainders as described in the module
    docstring.  At higher weights it first tries matching by set bits to avoid building the table.
    In each case, each resulting sequence of ``w`` bins requires one probe of the closing index
    for each choice of values of its first ``w - 1`` bins.

    Args:
        analyzer: The analyzer whose propagation table, post-selected detectors, and acceptance
            the enumerator uses.
    """

    def __init__(self, analyzer: FaultAnalyzer) -> None:
        table = analyzer.table
        num_detectors = analyzer._num_detectors
        num_t_gates = table.num_t_gates
        self._num_t_gates = num_t_gates

        # number the classes whose output signatures are not 0, in the order of their first errors
        first_errors, labels = table.get_merged_circuit_errors()
        kept = table._nonzero_outputs(first_errors)
        self._first_circuit_errors = _read_only(first_errors[kept])
        self._class_labels = _read_only(np.where(kept, np.cumsum(kept) - 1, -1)[labels])
        num_classes = len(self._first_circuit_errors)

        # the flags and flip sets of the classes, from the analyzer's bits of their first errors
        mask = (1 << num_detectors) - 1
        error_bits = [analyzer._error_bits[error] for error in self._first_circuit_errors]
        flag_words = _to_words([bits[1] & mask for bits in error_bits], num_detectors)
        flip_words = _to_words([bits[0] for bits in error_bits], num_t_gates)

        # Γ, the span of the π_S(g_l), in reduced row echelon form, and ρ and γ of the flags
        axis_bits = unpack_bits(analyzer._axis_measured_words, num_detectors)
        axis_words = _pack(axis_bits)
        reduced, _, pivots = row_reduce_packed(
            axis_words,
            np.empty((num_t_gates, 0), dtype=np.uint64),
            np.arange(num_detectors),
        )
        self._gamma_pivots = pivots
        self._axis_gamma_words = (
            axis_words if len(pivots) == num_detectors else _pack(axis_bits[:, pivots])
        )
        gamma_words = _pack(unpack_bits(flag_words, num_detectors)[:, pivots])
        rho_words = flag_words ^ multiply_packed(gamma_words, reduced[: len(pivots)])
        self._axis_stabilizer_words = analyzer._axis_stabilizer_words
        self._flipped_axes = analyzer._flipped_axes
        self._num_detectors = num_detectors

        # the distinct channels of each class, increasing, each with its first member there
        members = np.flatnonzero(self._class_labels >= 0)
        member_classes = self._class_labels[members]
        member_channels = table.error_channels[members]
        order = np.lexsort((members, member_channels, member_classes))
        pairs = np.column_stack([member_classes, member_channels])[order]
        first = np.ones(len(pairs), dtype=bool)
        first[1:] = np.any(pairs[1:] != pairs[:-1], axis=1)
        self._channels = pairs[first, 1]
        self._channel_errors = members[order][first]
        self._channel_starts = np.searchsorted(pairs[first, 0], np.arange(num_classes + 1))

        # the stopping rule: min(rank Φ + 1, C)
        extended_flags = np.concatenate([flag_words, flip_words], axis=1)
        num_channels = len(np.unique(self._channels))
        self._max_fault_weight = min(get_rank_packed(extended_flags) + 1, num_channels)

        # the bins of all classes, for w = 1, and of the classes with ε_c != 0, for w >= 2
        nonzero = np.flatnonzero(extended_flags.any(axis=1))
        words = (rho_words, flip_words, flag_words, gamma_words)
        self._bins = (_Bins.build(np.arange(num_classes), *words), _Bins.build(nonzero, *words))
        self._excluded_pairs: npt.NDArray[np.int64] | None = None

    @property
    def first_circuit_errors(self) -> npt.NDArray[np.int64]:
        """The first circuit error of each class, in increasing order, read-only."""
        return self._first_circuit_errors

    @property
    def class_labels(self) -> npt.NDArray[np.int64]:
        """The class of each circuit error, or -1 if its output signature is 0, read-only."""
        return self._class_labels

    @property
    def max_fault_weight(self) -> int:
        """``min(rank Φ + 1, C)``, above which no fault weight has candidates.

        A search for faults of every weight, such as one with ``max_weight=None`` in
        ``qldpc.circuits.certify_bounded_fault_propagation``, can stop there.
        """
        return self._max_fault_weight

    def list_faults(self, fault_weight: int) -> Iterator[npt.NDArray[np.int64]]:
        """List the candidate faults of a fault weight, in chunks.

        Each chunk is an array of shape ``(k, fault_weight)`` with ``k >= 1``, one candidate per
        row, its classes in increasing order.  Each candidate is in exactly one row of one chunk.
        The order of the rows is deterministic, and otherwise unspecified.  Chunks are computed as
        they are requested, and each listing has its own state, so listings are independent.

        Raises:
            TypeError: If ``fault_weight`` is not an integer or is a bool.
            ValueError: If ``fault_weight`` is not positive.
            FaultEnumerationLimitError: If the half table exceeds ``_MAX_HALF_BYTES`` and no
                alternative fits.  From weight four on, alternative listings use the same byte
                limit and have limits on work and matches.  Above weight four, the sum of the
                weight and the number of 64-bit words per remainder must also be at most 256
                for the alternative.  The error is raised before returning an iterator.
        """
        if isinstance(fault_weight, (bool, np.bool_)):
            raise TypeError("fault_weight must be an integer, not a bool")
        fault_weight = operator.index(fault_weight)
        if fault_weight < 1:
            raise ValueError(f"fault_weight must be positive, not {fault_weight}")
        if fault_weight > self._max_fault_weight:
            return iter(())

        # Allow separate sorts by first bin only if the ordinary half table cannot fit.
        bins = self._bins[fault_weight > 1]
        half_length = max(1, fault_weight // 2)
        num_halves = math.comb(len(bins.rhos) + half_length - 1, half_length)
        num_bytes = 8 * num_halves * (half_length + bins.rhos.shape[1])

        # Charge one capacity per bin before allocating the differences of the value offsets.
        capacity_bytes = 8 * len(bins.rhos)
        if fault_weight > 4 and capacity_bytes <= _MAX_HALF_BYTES:
            matches = _xor_join.match_sparse(
                bins.rhos,
                fault_weight,
                len(bins.rhos),
                np.diff(bins.value_starts),
                _MAX_HALF_BYTES - capacity_bytes,
                partition=num_bytes > _MAX_HALF_BYTES,
            )
            if matches is not None:
                chunks = (matches[i : i + _BATCH] for i in range(0, len(matches), _BATCH))
                return self._list_faults(fault_weight, bins, chunks)

        # Fall back before returning any rows.
        if num_bytes <= _MAX_HALF_BYTES:
            batches = _join_bins(bins.rhos, fault_weight, half_length, num_halves)
        elif fault_weight == 4:
            batches = _join_four_bins(bins.rhos, bins.value_starts, _MAX_HALF_BYTES)
        else:
            raise FaultEnumerationLimitError(
                f"The intermediate table for fault weight {fault_weight} exceeds the limit of"
                f" {_MAX_HALF_BYTES} bytes and no alternative completed within its limits"
            )
        return self._list_faults(fault_weight, bins, batches)

    def get_circuit_errors(self, classes: Iterable[int]) -> tuple[int, ...]:
        """One circuit error of each of some classes, from pairwise distinct channels.

        The choice is the same on every call.  A matching by augmenting paths visits the classes in
        increasing order and tries the channels of each class in increasing order, and each class
        gives its first member on its channel.

        Args:
            classes: Distinct class indices.

        Returns:
            The circuit errors, in increasing order.

        Raises:
            ValueError: If an index is repeated or out of range, or if no such choice exists.
        """
        indices = sorted(operator.index(index) for index in classes)
        num_classes = len(self._first_circuit_errors)
        if len(set(indices)) < len(indices) or not all(
            0 <= index < num_classes for index in indices
        ):
            raise ValueError(
                f"The classes must be distinct indices in range({num_classes}), not {indices}"
            )
        starts = self._channel_starts
        counts = [int(starts[index + 1] - starts[index]) for index in indices]
        table = np.full((len(indices), max(counts, default=0)), -1, dtype=np.int64)
        for row, (index, count) in enumerate(zip(indices, counts)):
            table[row, :count] = self._channels[starts[index] : starts[index + 1]]
        columns = np.empty(len(indices), dtype=np.int64)
        if not _find_matching(table, columns):
            raise ValueError(f"The classes {indices} have no members on distinct channels")
        return tuple(
            sorted(
                int(self._channel_errors[starts[index] + column])
                for index, column in zip(indices, columns)
            )
        )

    def _use_representatives(
        self, representatives: tuple[tuple[int, int, int], ...], *, for_search: bool = False
    ) -> None:
        """Use representatives for acceptance probes, preserving the original bins and values.

        Supply one triple per class, in the order of ``first_circuit_errors``.
        Only the increasing-weight violation search may set ``for_search=True``.  This configures
        the rank test above weight one to use the representatives' extended flags, excluding
        candidates ruled out by lighter faults (see ``certification.md#sec-search-rank``).
        Setting ``for_search=False`` does not restore the original columns.  Use a fresh
        enumerator to list all candidates after configuring a search.
        """
        # A change of flip set also shifts the selected detector bits.  Use the shifted
        # coordinates on both sides of the lookup, including the closing index.
        mask = (1 << self._num_detectors) - 1
        flips = _to_words([r[0] for r in representatives], self._num_t_gates)
        flags = _to_words([r[1] & mask for r in representatives], self._num_detectors)
        gammas = _pack(unpack_bits(flags, self._num_detectors)[:, self._gamma_pivots])

        def reduced(bins: _Bins, *, reduce_rank: bool) -> _Bins:
            """Replace the probe coordinates and, if requested, the rank-test columns."""
            # Classes of one value have the same flip set and hence the same detector shift.
            value_firsts = bins.classes[bins.class_starts[:-1]]
            bin_firsts = value_firsts[bins.value_starts[:-1]]
            extended_flags = bins.extended_flags
            if reduce_rank:
                # A subset need not have zero remainder, so its gamma coordinates do not suffice.
                extended_flags = np.concatenate((flags[value_firsts], flips[value_firsts]), axis=1)
            return dataclasses.replace(
                bins,
                flips=flips[bin_firsts],
                gammas=gammas[value_firsts],
                extended_flags=extended_flags,
            )

        self._bins = (
            reduced(self._bins[0], reduce_rank=False),
            reduced(self._bins[1], reduce_rank=for_search),
        )

    def _exclude_shortenable_pairs(self, representatives: tuple[tuple[int, int, int], ...]) -> None:
        """After singles pass, exclude bin pairs as in ``certification.md#sec-search-rank``."""
        # Bin IDs fit in 16 bits.  Bound the channel arrays independently of the label widths.
        bins = self._bins[1]
        n = len(representatives)
        num_bins = len(bins.rhos)
        if not num_bins or not _pair_ids_fit(num_bins) or len(self._channels) > 2**19:
            return

        # Charge the triples with a zero row, hash scratch, and both bit-index offset arrays
        # before packing.  Each lookup may compare every word, even for sparse labels.
        widths = [max(label[i].bit_length() for label in representatives) for i in range(3)]
        num_words = max(1, (sum(widths) + 63) // 64)
        packed_bytes = 8 * (n + 1) * num_words
        offset_bytes = 8 * (2 * 64 * num_words + 1)
        budget = min(_MAX_PAIR_LOOKUPS, _MAX_PAIR_WORD_TESTS // num_words)
        workspace = packed_bytes + offset_bytes + _xor_join.hash_table_bytes(num_words)
        pack = (
            num_words <= _MAX_PAIR_WORDS
            and workspace <= _MAX_PAIR_BYTES
            and sum(x.bit_count() for triple in representatives for x in triple) <= _MAX_PAIR_BITS
        )

        # The pivot sum can coexist with its successor or a sum in try_pair.  Count Python
        # integer digits separately for each field, even when the field is always zero.
        if not pack:
            bits = sys.int_info.bits_per_digit
            digits = sum(max(1, (width + bits - 1) // bits) for width in widths)
            sum_bytes = digits * sys.int_info.sizeof_digit
            if bins.rhos.nbytes + 2 * sum_bytes > _MAX_PAIR_BYTES or n > budget:
                return

        # All bin pairs share one table of 32 times the bin count.  Collisions only lose pairs.
        channel_classes = np.repeat(np.arange(n), np.diff(self._channel_starts))
        order = np.argsort(self._channels)
        pairs = np.full(32 * num_bins, -1, dtype=np.int64)
        if not pack:
            _index_wide_pairs(
                representatives,
                self._channels[order],
                channel_classes[order],
                bins,
                self._num_detectors,
                pairs,
                budget - n,
            )
            if np.any(pairs >= 0):
                self._excluded_pairs = pairs
            return

        # Pack one complete triple at a time, including singles absent from these bins.
        shift = widths[0] + widths[1]
        words = np.zeros((n + 1, num_words), dtype=np.uint64)
        for row, (flips, measured, logical) in enumerate(representatives):
            value = flips | (measured << widths[0]) | (logical << shift)
            words[row] = int_to_words(value, num_words)
        hashes = _xor_join.hash_words(words).view(np.int64)
        if _index_pairs(
            words,
            hashes,
            self._channels[order],
            channel_classes[order],
            bins.class_starts[bins.value_starts],
            bins.classes,
            pairs,
            budget,
        ):
            self._excluded_pairs = pairs

    def _list_faults(
        self, fault_weight: int, bins: _Bins, batches: Iterator[npt.NDArray[np.int64]]
    ) -> Iterator[npt.NDArray[np.int64]]:
        """List the candidate faults of a fault weight, as ``list_faults`` describes."""
        # the w smallest channels of each class, padded with -1
        starts = self._channel_starts
        counts = np.diff(starts)
        channels = np.full((len(counts), fault_weight), -1, dtype=np.int64)
        for column in range(fault_weight):
            has_channel = counts > column
            channels[has_channel, column] = self._channels[starts[:-1][has_channel] + column]

        # join, probe, and expand batches of bin sequences, and yield full chunks of rows
        cosets: OrderedDict[bytes, npt.NDArray[np.uint64]] = OrderedDict()
        indices: OrderedDict[bytes, tuple[npt.NDArray[np.uint64], npt.NDArray[np.int64]]] = (
            OrderedDict()
        )
        hits = np.empty((_CHUNK_ROWS, fault_weight), dtype=np.int64)
        pairs = self._excluded_pairs if fault_weight > 1 else None
        # Limit lookahead to fill the first chunk when many sequences disappear.
        chunk_size = _CHUNK_ROWS if pairs is None else min(128, _CHUNK_ROWS)
        rows = np.empty((chunk_size, fault_weight), dtype=np.int64)
        num_rows = 0
        for tuples in batches:
            if pairs is not None:
                keep = _keep_sequences(tuples, pairs)
                if not keep.any():
                    continue
                if not keep.all():
                    tuples = tuples[keep]
            probe_data = self._get_probe_data(tuples, bins, cosets, indices)
            hit_state = np.zeros(2 + fault_weight - 1, dtype=np.int64)
            hit_state[1] = -1
            while hit_state[0] < len(tuples):
                num_hits = _find_hits(
                    tuples,
                    *probe_data,
                    bins.value_starts,
                    bins.gammas,
                    bins.extended_flags,
                    hit_state,
                    hits,
                )
                expansion_state = np.zeros(2 + fault_weight, dtype=np.int64)
                while expansion_state[0] < num_hits:
                    num_rows = _expand_hits(
                        hits[:num_hits],
                        bins.class_starts,
                        bins.classes,
                        channels,
                        expansion_state,
                        rows,
                        num_rows,
                    )
                    if num_rows == len(rows):
                        yield rows
                        rows = np.empty((_CHUNK_ROWS, fault_weight), dtype=np.int64)
                        num_rows = 0
        if num_rows:
            yield rows[:num_rows].copy()

    def _get_probe_data(
        self,
        tuples: npt.NDArray[np.int64],
        bins: _Bins,
        cosets: OrderedDict[bytes, npt.NDArray[np.uint64]],
        indices: OrderedDict[bytes, tuple[npt.NDArray[np.uint64], npt.NDArray[np.int64]]],
    ) -> _ProbeData:
        """The accepted cosets and closing indices of a batch of bin sequences, for ``_find_hits``.

        Returns:
            The coset of each sequence, the cosets, as in ``_get_coset`` and padded with zero rows,
            their ranks, the closing index of each sequence, and the closing indices, as the start
            of each in the keys and values that follow.
        """
        # the accepted coset of the flip set of each sequence
        flip_sets = np.bitwise_xor.reduce(bins.flips[tuples], axis=1)
        distinct_flip_sets, tuple_cosets = np.unique(flip_sets, axis=0, return_inverse=True)
        tuple_cosets = tuple_cosets.reshape(-1)
        coset_list = [
            _get_cached(cosets, flip_set.tobytes(), _MAX_COSETS, self._get_accepted_coset, flip_set)
            for flip_set in distinct_flip_sets
        ]

        # the closing index of the last bin and the coset of each sequence
        pairs, tuple_indices = np.unique(
            np.column_stack([tuple_cosets, tuples[:, -1]]), axis=0, return_inverse=True
        )
        index_list = [
            _get_cached(
                indices,
                coset_list[coset][1:].tobytes() + last_bin.tobytes(),
                _MAX_INDICES,
                _get_closing_index,
                coset_list[coset],
                bins,
                last_bin,
            )
            for coset, last_bin in pairs
        ]

        # the cosets and closing indices, packed into arrays
        num_gamma_words = bins.gammas.shape[1]
        padded_cosets = np.zeros(
            (len(coset_list), 1 + len(self._gamma_pivots), num_gamma_words), dtype=np.uint64
        )
        for coset, rows in zip(padded_cosets, coset_list):
            coset[: len(rows)] = rows
        coset_ranks = np.array([len(rows) - 1 for rows in coset_list], dtype=np.int64)
        index_starts = np.cumsum([0] + [len(values) for _, values in index_list])
        index_keys = np.concatenate(
            [np.empty((0, num_gamma_words), dtype=np.uint64)] + [keys for keys, _ in index_list]
        )
        index_values = np.concatenate(
            [np.empty(0, dtype=np.int64)] + [values for _, values in index_list]
        )
        return (
            tuple_cosets,
            padded_cosets,
            coset_ranks,
            tuple_indices.reshape(-1),
            index_starts,
            index_keys,
            index_values,
        )

    def _get_accepted_coset(self, flip_set: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
        """The accepted coset of a flip set, given by its words, as ``_get_coset`` describes."""
        axes = np.flatnonzero(unpack_bits(flip_set[None, :], self._num_t_gates)[0])
        return _get_coset(
            axes,
            self._axis_stabilizer_words,
            self._axis_gamma_words,
            self._flipped_axes,
            len(self._gamma_pivots),
        )


@dataclasses.dataclass(frozen=True)
class _Bins:
    """The bins and values of some classes, ranked, as the module docstring describes.

    Bins are ranked by their numbers of values, then by their smallest classes, and the values of a
    bin by their smallest classes.  The values of bin ``b`` are ``value_starts[b]`` to
    ``value_starts[b + 1] - 1``, and the classes of value ``v``, in increasing order, are
    ``classes[class_starts[v] : class_starts[v + 1]]``.  ``rhos`` and ``flips`` hold ``ρ`` and the
    flip set of each bin, and ``gammas`` and ``extended_flags`` hold ``γ(f)`` and the extended flags
    of each value, all as rows of words.  Probing with representatives replaces ``flips`` and
    ``gammas``.  The violation search also replaces ``extended_flags`` above weight one.
    """

    value_starts: npt.NDArray[np.int64]
    rhos: npt.NDArray[np.uint64]
    flips: npt.NDArray[np.uint64]
    gammas: npt.NDArray[np.uint64]
    extended_flags: npt.NDArray[np.uint64]
    class_starts: npt.NDArray[np.int64]
    classes: npt.NDArray[np.int64]

    @staticmethod
    def build(
        classes: npt.NDArray[np.int64],
        rho_words: npt.NDArray[np.uint64],
        flip_words: npt.NDArray[np.uint64],
        flag_words: npt.NDArray[np.uint64],
        gamma_words: npt.NDArray[np.uint64],
    ) -> _Bins:
        """Group some classes, in increasing order, given by the words of all classes."""
        groups: dict[bytes, dict[bytes, list[int]]] = {}
        for index in classes.tolist():
            key = rho_words[index].tobytes() + flip_words[index].tobytes()
            groups.setdefault(key, {}).setdefault(flag_words[index].tobytes(), []).append(index)
        # rank bins by their numbers of values, then by their first classes, which are the smallest
        ranked = sorted(groups.values(), key=lambda bin_: (len(bin_), next(iter(bin_.values()))[0]))
        values = [members for bin_ in ranked for members in bin_.values()]
        bin_firsts = [next(iter(bin_.values()))[0] for bin_ in ranked]
        value_firsts = [members[0] for members in values]
        return _Bins(
            value_starts=np.cumsum([0] + [len(bin_) for bin_ in ranked]),
            rhos=rho_words[bin_firsts],
            flips=flip_words[bin_firsts],
            gammas=gamma_words[value_firsts],
            extended_flags=np.concatenate([flag_words, flip_words], axis=1)[value_firsts],
            class_starts=np.cumsum([0] + [len(members) for members in values]),
            classes=np.array([index for members in values for index in members], dtype=np.int64),
        )


def _get_cached(
    cache: OrderedDict[bytes, _Value],
    key: bytes,
    max_entries: int,
    compute: Callable[..., _Value],
    *args: object,
) -> _Value:
    """An entry of a cache, computed if missing, after dropping the least recently used if full."""
    value = cache.get(key)
    if value is None:
        if len(cache) >= max_entries:
            cache.popitem(last=False)
        value = cache[key] = compute(*args)
    else:
        cache.move_to_end(key)
    return value


def _get_closing_index(
    coset: npt.NDArray[np.uint64], bins: _Bins, last_bin: np.int64
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.int64]]:
    """The reduced ``γ(f)`` of the values of a bin, sorted with ties in value order, and the values.

    The reduction is modulo the basis of an accepted coset from ``_get_coset``.
    """
    start, end = bins.value_starts[last_bin], bins.value_starts[last_bin + 1]
    keys = _reduce_rows(bins.gammas[start:end], coset[1:])
    order = np.lexsort(keys.T[::-1])
    return keys[order], start + order


def _pack(bits: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint64]:
    """Pack binary rows into words, as ``pack_bits`` does, with at least one word per row."""
    words = pack_bits(bits)
    return words if words.shape[1] else np.zeros((len(bits), 1), dtype=np.uint64)


def _read_only(array: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """An array, made read-only."""
    array.flags.writeable = False
    return array


def _to_words(values: list[int], num_bits: int) -> npt.NDArray[np.uint64]:
    """Nonnegative integers below ``2**num_bits`` as rows of words, with at least one word."""
    num_words = max(1, (num_bits + 63) // 64)
    words = np.zeros((len(values), num_words), dtype=np.uint64)
    for row, value in enumerate(values):
        words[row] = int_to_words(value, num_words)
    return words


####################################################################################################
# compiled kernels


@always_compiled
def _get_coset(
    axes: npt.NDArray[np.int64],
    axis_stabilizer_words: npt.NDArray[np.uint64],
    axis_gamma_words: npt.NDArray[np.uint64],
    flipped_axes: npt.NDArray[np.uint8],
    num_pivots: int,
) -> npt.NDArray[np.uint64]:
    """The accepted coset of the flip set with the given axes, in the coordinates ``γ``.

    ``axes``, ``axis_stabilizer_words``, and ``flipped_axes`` have the meanings given in
    ``_get_affine_space``.
    Each row of ``axis_gamma_words`` holds the detector bits of one axis at the pivots of ``Γ``,
    in increasing order.  ``num_pivots`` can be zero even though each row occupies at least one
    word.  See ``certification.md#sec-closing``.

    Returns:
        Rows of packed words.  The first row is ``γ(o_L)`` reduced modulo ``γ(B_L)``.  The
        remaining rows form a reduced basis of ``γ(B_L)``, ordered by increasing pivot.  Each
        pivot is the lowest set bit of its row.
    """
    offset, rows, pivots = _get_affine_space(
        axes, axis_stabilizer_words, axis_gamma_words, flipped_axes, num_pivots
    )
    coset = np.empty((1 + len(rows), len(offset)), dtype=np.uint64)
    coset[0] = offset
    for index, row in enumerate(np.argsort(pivots)):
        coset[1 + index] = rows[row]
    return coset


@always_compiled
def _reduce_rows(
    vectors: npt.NDArray[np.uint64], basis: npt.NDArray[np.uint64]
) -> npt.NDArray[np.uint64]:
    """Reduce rows of words modulo a basis in reduced row echelon form, as ``_reduce`` does."""
    reduced = vectors.copy()
    for row in range(len(reduced)):
        _reduce(reduced[row], basis)
    return reduced


@always_compiled
def _reduce(vector: npt.NDArray[np.uint64], basis: npt.NDArray[np.uint64]) -> None:
    """Reduce a vector in place modulo a basis whose pivots are the lowest set bits of its rows.

    The pivot of each row of the basis must be set in no other row.
    """
    for row in range(len(basis)):
        word = 0
        while not basis[row, word]:
            word += 1
        shift = np.uint64(trailing_zeros_word(basis[row, word]))
        if vector[word] >> shift & np.uint64(1):
            for index in range(len(vector)):
                vector[index] ^= basis[row, index]


####################################################################################################
# search-only bin pair exclusions


def _pair_ids_fit(num_bins: int) -> bool:
    """Can 16 bits index every bin?"""
    return num_bins <= 2**16


def _label_sum(x: _Label, y: _Label) -> _Label:
    """Add all three fields, including the measured bits outside the selected detectors."""
    return x[0] ^ y[0], x[1] ^ y[1], x[2] ^ y[2]


def _index_wide_pairs(
    labels: tuple[_Label, ...],
    channels: npt.NDArray[np.int64],
    channel_classes: npt.NDArray[np.int64],
    bins: _Bins,
    num_detectors: int,
    pairs: npt.NDArray[np.int64],
    budget: int,
) -> None:
    """Index verified pairs without repacking the labels (``certification.md#sec-search-rank``).

    Entries for each channel must be contiguous, with ``channel_classes`` in matching order.
    """
    # The caller charged one pass over the labels.  Share the original integer triples.
    targets = set(labels)
    targets.add((0, 0, 0))
    for i, channel in enumerate(channels):
        x = labels[channel_classes[i]]
        for j in range(i - 1, -1, -1):
            if channels[j] != channel:
                break
            budget -= 1
            if budget < 0 or _label_sum(x, labels[channel_classes[j]]) not in targets:
                return

    # Charge even occupied slots: a label may identify many bins.  Publish a pair only
    # after checking the entire product, including all values of a repeated bin.
    starts = bins.class_starts[bins.value_starts]
    members = bins.classes

    def try_pair(a: int, b: int) -> bool:
        """Try one ordered pair.  Return False if the work budget runs out."""
        nonlocal budget
        budget -= 1
        if budget < 0:
            return False
        slot = _pair_slot(a, b, len(pairs))
        if pairs[slot] >= 0:
            return True
        for i in members[starts[a] : starts[a + 1]]:
            for j in members[starts[b] : starts[b + 1]]:
                budget -= 1
                if budget < 0:
                    return False
                if _label_sum(labels[i], labels[j]) not in targets:
                    return True
        pairs[slot] = _pack_pair(a, b)
        return True

    # Give priority to equal remainders, including bins without a usable detector bit.
    prior: dict[bytes, list[int]] = {}
    for b, rho in enumerate(bins.rhos):
        group = prior.setdefault(rho.tobytes(), [])
        for a in group:
            if not try_pair(a, b):
                return
        if starts[b + 1] - starts[b] >= 2 and not try_pair(b, b):
            return
        group.append(b)
    del prior

    # Charge one insertion per bin, then reserve a target test and both partner lookups
    # for each pivot match.  Keep the bin lists, not a reference to a previous sum.
    budget -= len(starts) - 1
    if budget < 0:
        return
    first = [labels[i] for i in members[starts[:-1]]]
    partners: dict[_Label, list[int]] = {}
    for a, x in enumerate(first):
        partners.setdefault(x, []).append(a)
    for a, y in _pivot_matches(labels, first, num_detectors):
        budget -= 3
        if budget < 0:
            return
        z = _label_sum(first[a], y)
        if z in targets:
            for candidates in (partners.get(y, ()), partners.get(z, ())):
                for b in candidates:
                    if a != b and not try_pair(min(a, b), max(a, b)):
                        return


def _pivot_matches(
    labels: tuple[_Label, ...], first: list[_Label], num_detectors: int
) -> Iterator[tuple[int, _Label]]:
    """Yield bins with labels sharing their pivot (``certification.md#sec-search-rank``)."""
    # Retire dense columns as we go, bounding visits as well as stored incidences.
    width = min(num_detectors, _MAX_PAIR_BITS // _MAX_PIVOT_CLASSES)
    mask = (1 << width) - 1
    columns: list[list[_Label]] = [[] for _ in range(width)]
    for label in labels:
        bits = label[1] & mask
        while bits:
            bit = bits & -bits
            bits ^= bit
            column = columns[bit.bit_length() - 1]
            if len(column) == _MAX_PIVOT_CLASSES:
                mask ^= bit
                column.clear()
            else:
                column.append(label)

    # Choose the least frequent remaining bit of each first class.
    for a, x in enumerate(first):
        bits = x[1] & mask
        pivot: list[_Label] = []
        while bits:
            bit = bits & -bits
            bits ^= bit
            column = columns[bit.bit_length() - 1]
            if not pivot or len(column) < len(pivot):
                pivot = column
        for y in pivot:
            yield a, y


@always_compiled
def _index_pairs(
    words: npt.NDArray[np.uint64],
    hashes: npt.NDArray[np.int64],
    channels: npt.NDArray[np.int64],
    channel_classes: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
    bin_classes: npt.NDArray[np.int64],
    pairs: npt.NDArray[np.int64],
    budget: int,
) -> bool:
    """Return whether the index contains any verified pairs after checking every channel.

    Entries for each channel must be contiguous, with ``channel_classes`` in matching order.
    """
    # Check all distinct classes on each channel, including those outside the higher-weight bins.
    targets = {hashes[i]: i for i in range(len(words))}
    for i in range(len(channels)):
        for j in range(i - 1, -1, -1):
            if channels[i] != channels[j]:
                break
            budget -= 1
            x, y = channel_classes[i], channel_classes[j]
            if budget < 0 or _target(x, y, words, hashes, targets) < 0:
                return False

    # Only first classes can identify a partner bin, but any class can supply a replacement.
    indexed = False
    first_class_to_bin = np.full(len(words), -1, dtype=np.int64)
    first_class_to_bin[bin_classes[starts[:-1]]] = np.arange(len(starts) - 1)
    offsets, indices = _xor_join.get_bit_index(words)
    for a in range(len(starts) - 1):
        # Choose a least frequent set bit of the first class as the pivot.
        x = bin_classes[starts[a]]
        pivot, least = -1, len(words) + 1
        for column in range(words.shape[1]):
            bits = words[x, column]
            while bits:
                bit = 64 * column + int(trailing_zeros_word(bits))
                count = offsets[bit + 1] - offsets[bit]
                if count < least:
                    pivot, least = bit, count
                bits &= bits - np.uint64(1)
        if pivot < 0:
            continue

        # Exactly one of the partner and the replacement has the pivot.  Try both roles.
        for y in indices[offsets[pivot] : offsets[pivot + 1]]:
            budget -= 1
            if budget < 0:
                return indexed
            z = _target(x, y, words, hashes, targets)
            if z < 0:
                continue

            # Verify every cross product, including within one repeated bin.  Pairing a
            # class with itself always gives zero.  Charge the whole product before testing.
            for b in (first_class_to_bin[y], first_class_to_bin[z]):
                if b < a:
                    continue
                budget -= (starts[a + 1] - starts[a]) * (starts[b + 1] - starts[b])
                if budget < 0:
                    return indexed
                left = bin_classes[starts[a] : starts[a + 1]]
                right = bin_classes[starts[b] : starts[b + 1]]
                if _all_shorten(left, right, words, hashes, targets):
                    pairs[_pair_slot(a, b, len(pairs))] = _pack_pair(a, b)
                    indexed = True
    return indexed


@always_compiled
def _all_shorten(
    left: npt.NDArray[np.int64],
    right: npt.NDArray[np.int64],
    words: npt.NDArray[np.uint64],
    hashes: npt.NDArray[np.int64],
    targets: dict[np.int64, int],
) -> bool:
    """Can every choice of one class from each bin be replaced by at most one class?"""
    for i in left:
        for j in right:
            if _target(i, j, words, hashes, targets) < 0:
                return False
    return True


@always_compiled
def _target(
    i: int,
    j: int,
    words: npt.NDArray[np.uint64],
    hashes: npt.NDArray[np.int64],
    targets: dict[np.int64, int],
) -> int:
    """Return the row equal to the sum, or -1 if none is found.

    The final row represents zero, so a match there deletes the pair.  A hash collision can
    hide a match but cannot produce a false one.
    """
    key = hashes[i] ^ hashes[j]
    if key not in targets:
        return -1
    k = targets[key]
    for column in range(words.shape[1]):
        if words[i, column] ^ words[j, column] != words[k, column]:
            return -1
    return k


@always_compiled(inline=True)
def _pack_pair(a: int, b: int) -> int:
    """Pack two 16-bit bin indices into one key."""
    return (a << 16) | b


@always_compiled(inline=True)
def _pair_slot(a: int, b: int, size: int) -> int:
    """Mix the two bin indices before reducing to a slot in the pair table."""
    return ((a * 73856093) ^ (b * 19349663)) % size


@always_compiled
def _keep_sequences(
    tuples: npt.NDArray[np.int64], pairs: npt.NDArray[np.int64]
) -> npt.NDArray[np.bool_]:
    """Keep the nondecreasing bin sequences with no indexed pair."""
    keep = np.ones(len(tuples), dtype=np.bool_)
    for row, bins in enumerate(tuples):
        for j in range(1, len(bins)):
            b = bins[j]
            for i in range(j):
                a = bins[i]
                if pairs[_pair_slot(a, b, len(pairs))] == _pack_pair(a, b):
                    keep[row] = False
                    break
            if not keep[row]:
                break
    return keep


####################################################################################################
# ordered weight-four join


def _join_four_bins(
    rhos: npt.NDArray[np.uint64], value_starts: npt.NDArray[np.int64], budget: int
) -> Iterator[npt.NDArray[np.int64]]:
    """Index the zero sums of four remainders before returning batches in bin order.

    A zero sum either has four distinct remainders or cancels in two equal pairs.  At weight
    four a bin can occur at most once per value.  Apply only that bound here: the values, flip
    sets, and channels still have to pass the same tests as for the half table.

    Charge the join's array storage, not Python objects, array headers, or sort internals.  The
    pair table and the index for expansion need not coexist.  No limit can interrupt expansion.
    """
    # Reserve sixteen words per bin for grouping, hashing, and indexing, plus fixed-size group
    # offsets and one batch.  The pair index bound also lets us pack three bin ranks in 48 bits.
    n = len(rhos)
    base = 128 * n + 2048 + 32 * _BATCH
    if not _xor_join.pair_indices_fit(n) or base + rhos.nbytes > budget:
        raise FaultEnumerationLimitError("Too many bins for the weight-four join")

    # Group by all words of ρ, retaining every bin even if its remainder occurs many times.
    by_key: dict[bytes, int] = {}
    labels = np.empty(n, dtype=np.int64)
    first: list[int] = []
    for i, row in enumerate(rhos):
        label = by_key.setdefault(row.tobytes(), len(by_key))
        if label == len(first):
            first.append(i)
        labels[i] = label
    del by_key

    # Reserve up to 16 MiB for matches, leaving at least three quarters of a smaller budget
    # for other tables.  The matcher writes directly into this index, one pass at a time.
    m = len(first)
    slots = min(math.comb(m, 4), 2**21, budget // 32)
    fixed = base + 8 * slots
    # Charge a cold hash cache and both the plain and the hash-prefixed keys.
    width = rhos.shape[1]
    if m >= 4:
        fixed += _xor_join.hash_table_bytes(width)
    table_budget = budget - fixed - 16 * m * width
    if table_budget < 0:
        raise FaultEnumerationLimitError("Not enough space for the weight-four keys")
    storage = np.empty((slots, 4), dtype=np.uint16)
    count = 0
    if m >= 4:
        keys = rhos[first]
        rows = np.column_stack((_xor_join.hash_words(keys), keys))
        matched = _xor_join.match_four(rows, m, table_budget, storage)
        if matched is None:
            raise FaultEnumerationLimitError(
                "Matching four distinct remainders exceeded its limits"
            )
        count = matched
        del keys, rows

    # Each match needs four 32-bit links, one for each possible first remainder.  Each pair
    # of bins with equal remainder needs two 32-bit indices.  Include a self-pair only if
    # the bin has at least two values.
    capacities = np.diff(value_starts)
    sizes = np.bincount(labels, minlength=m)
    pair_count = int(sizes @ sizes - n) // 2 + int(np.count_nonzero(capacities >= 2))
    fixed += 16 * count + 8 * pair_count
    if fixed > budget:
        raise FaultEnumerationLimitError("Too many links or equal pairs for the weight-four join")

    # For a fixed first bin, each match contributes at most the product of the other three
    # group sizes.  In the paired case each possible mate can join at most every equal pair.
    matches = storage[:count]
    starts, links, bounds = _index_matches(matches, sizes)
    limit = int(np.max(bounds + sizes * pair_count, initial=0))
    if fixed + 8 * limit > budget:
        raise FaultEnumerationLimitError("Not enough space to sort one bin's weight-four matches")
    members = np.argsort(labels, kind="stable")
    offsets = np.cumsum([0, *sizes], dtype=np.int64)
    pairs = _equal_pairs(members, offsets, capacities, pair_count)
    suffixes = np.empty(limit, dtype=np.int64)
    batch = np.empty((_BATCH, 4), dtype=np.int64)

    def batches() -> Iterator[npt.NDArray[np.int64]]:
        """Sort the suffixes of each first bin and yield views valid until the next batch."""
        used = 0
        for i in range(n):
            size = _expand_first_bin(
                i, labels, capacities, members, offsets, matches, starts, links, pairs, suffixes
            )
            suffixes[:size].sort()
            pos = 0
            while pos < size:
                take = min(size - pos, len(batch) - used)
                _unpack_suffixes(i, suffixes[pos : pos + take], batch[used:])
                used += take
                pos += take
                if used == len(batch):
                    yield batch
                    used = 0
        if used:
            yield batch[:used]

    return batches()


@always_compiled
def _index_matches(
    matches: npt.NDArray[np.uint16], sizes: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.int64]]:
    """Index matches by each of their four remainders and bound each first bin's expansion."""
    counts = np.zeros(len(sizes), dtype=np.int64)
    bounds = np.zeros(len(sizes), dtype=np.int64)
    for row in matches:
        product = np.int64(1)
        for label in row:
            product *= sizes[label]
        for label in row:
            counts[label] += 1
            bounds[label] += product // sizes[label]

    # Fill one contiguous list of match indices per remainder.
    starts = np.empty(len(sizes) + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = np.cumsum(counts)
    positions = starts[:-1].copy()
    links = np.empty(4 * len(matches), dtype=np.int32)
    for index, row in enumerate(matches):
        for label in row:
            links[positions[label]] = index
            positions[label] += 1
    return starts, links, bounds


@always_compiled
def _equal_pairs(
    members: npt.NDArray[np.int64],
    offsets: npt.NDArray[np.int64],
    capacities: npt.NDArray[np.int64],
    count: int,
) -> npt.NDArray[np.int32]:
    """List nondecreasing pairs of bins with equal remainders and enough values."""
    pairs = np.empty((count, 2), dtype=np.int32)
    pos = 0
    for label in range(len(offsets) - 1):
        for u in range(offsets[label], offsets[label + 1]):
            a = members[u]
            for v in range(u + int(capacities[a] < 2), offsets[label + 1]):
                pairs[pos, 0], pairs[pos, 1] = a, members[v]
                pos += 1
    return pairs


@always_compiled
def _expand_first_bin(
    i: int,
    labels: npt.NDArray[np.int64],
    capacities: npt.NDArray[np.int64],
    members: npt.NDArray[np.int64],
    offsets: npt.NDArray[np.int64],
    matches: npt.NDArray[np.uint16],
    starts: npt.NDArray[np.int64],
    links: npt.NDArray[np.int32],
    pairs: npt.NDArray[np.int32],
    suffixes: npt.NDArray[np.int64],
) -> int:
    """Write the packed suffixes of all sequences starting with bin ``i`` and return their count."""
    # Distinct remainders: the ranks of the bins need not follow the order of their remainders.
    x = labels[i]
    used = 0
    for link in range(starts[x], starts[x + 1]):
        row = matches[links[link]]
        pos = 0
        while row[pos] != x:
            pos += 1
        y, z, t = row[(pos + 1) % 4], row[(pos + 2) % 4], row[(pos + 3) % 4]
        for u in range(offsets[y], offsets[y + 1]):
            a = members[u]
            if a <= i:
                continue
            for v in range(offsets[z], offsets[z + 1]):
                b = members[v]
                if b <= i:
                    continue
                for w in range(offsets[t], offsets[t + 1]):
                    c = members[w]
                    if c > i:
                        suffixes[used] = _pack_suffix(a, b, c)
                        used += 1

    # Equal pairs: choose i's mate a and a second pair b, c.  If all remainders agree,
    # only the second bin in sorted order can be the mate.  Then only a = b can repeat a
    # bin across the split, and we must count its occurrences on both sides.
    for u in range(offsets[x], offsets[x + 1]):
        a = members[u]
        if a < i or (a == i and capacities[i] < 2):
            continue
        for b, c in pairs:
            if b < i:
                continue
            if labels[b] == x:
                if a > b:
                    continue
                if a == b and 2 + int(i == a) + int(b == c) > capacities[a]:
                    continue
            suffixes[used] = _pack_suffix(a, b, c)
            used += 1
    return used


@always_compiled(inline=True)
def _pack_suffix(a: int, b: int, c: int) -> int:
    """Sort and pack three 16-bit bin ranks so integer order is lexicographic order."""
    if b < a:
        a, b = b, a
    if c < b:
        b, c = c, b
    if b < a:
        a, b = b, a
    return int((np.int64(a) << 32) | (np.int64(b) << 16) | np.int64(c))


@always_compiled
def _unpack_suffixes(i: int, suffixes: npt.NDArray[np.int64], out: npt.NDArray[np.int64]) -> None:
    """Write bin sequences starting at ``i`` into the batch."""
    for pos, code in enumerate(suffixes):
        out[pos, 0] = i
        out[pos, 1] = code >> 32
        out[pos, 2] = (code >> 16) & 65535
        out[pos, 3] = code & 65535


####################################################################################################
# joining halves


def _join_bins(
    rhos: npt.NDArray[np.uint64], weight: int, half_length: int, num_halves: int
) -> Iterator[npt.NDArray[np.int64]]:
    """Join batches of bin sequences with a half table sorted by sums of ρ, then first bins."""
    halves, keys = _get_half_table(rhos, half_length, num_halves)
    order = np.lexsort([halves[:, 0], *keys.T[::-1]])
    halves, keys = halves[order], keys[order]
    del order  # which the generator would otherwise keep
    batch = np.empty((_BATCH, weight), dtype=np.int64)

    # At weight three, try indexing the bins by set bit before scanning every pair.
    if weight == 3:
        plan = _plan_three_bins(rhos, halves, keys)
        if plan is not None:
            yield from _join_three_bins(rhos, halves, keys, batch, *plan)
            return

    # Stream the ordinary prefixes, retaining the same table and batch on fallback.
    state = np.zeros(2 + weight - half_length, dtype=np.int64)
    while state[0] != _DONE:
        count = _join_halves(halves, keys, rhos, state, batch)
        yield batch[:count]


@always_compiled
def _get_half_table(
    rhos: npt.NDArray[np.uint64], length: int, count: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.uint64]]:
    """The ``count`` nondecreasing sequences of ``length`` bins, and their sums of ``ρ``."""
    halves = np.empty((count, length), dtype=np.int64)
    keys = np.zeros((count, rhos.shape[1]), dtype=np.uint64)
    choices = np.empty(length, dtype=np.int64)
    starts = np.zeros(length, dtype=np.int64)
    ends = np.full(length, len(rhos), dtype=np.int64)
    links = np.zeros(length, dtype=np.int64)
    _first_choice(choices, starts, ends, links, 0)
    for half in range(count):
        halves[half] = choices
        for position in range(length):
            for word in range(rhos.shape[1]):
                keys[half, word] ^= rhos[choices[position], word]
        _next_choice(choices, starts, ends, links)
    return halves, keys


@always_compiled
def _join_halves(
    halves: npt.NDArray[np.int64],
    keys: npt.NDArray[np.uint64],
    rhos: npt.NDArray[np.uint64],
    state: npt.NDArray[np.int64],
    batch: npt.NDArray[np.int64],
) -> int:
    """Join left halves with the right halves of the sorted half table, into a batch.

    The left halves are the nondecreasing sequences of ``len(state) - 2`` bins, in lexicographic
    order, and each joins the right halves with its key that start at or after its last bin.  The
    empty left half, the only one at weight 1, joins every right half with key 0.  The
    state holds the progress, the next right half or -1, and the current left half, and is updated
    so that the next call continues where this one stopped.

    Returns:
        The number of joined sequences written to the batch.
    """
    left_length = len(state) - 2
    num_bins = len(rhos)
    left = state[2:]
    starts = np.zeros(left_length, dtype=np.int64)
    ends = np.full(left_length, num_bins, dtype=np.int64)
    links = np.zeros(left_length, dtype=np.int64)
    key = np.empty(rhos.shape[1], dtype=np.uint64)
    if state[0] == _NOT_STARTED:
        _first_choice(left, starts, ends, links, 0)
        state[0], state[1] = _STARTED, -1
    num_joined = 0
    while True:
        # the right halves with the key of the left half, from its last bin on
        key[:] = 0
        for position in range(left_length):
            for word in range(len(key)):
                key[word] ^= rhos[left[position], word]
        last = left[left_length - 1] if left_length else 0
        right = state[1] if state[1] >= 0 else _find_half(halves, keys, key, last)
        end = _find_half(halves, keys, key, num_bins)
        while right < end:
            if num_joined == len(batch):
                state[1] = right
                return num_joined
            batch[num_joined, :left_length] = left
            batch[num_joined, left_length:] = halves[right]
            num_joined += 1
            right += 1
        state[1] = -1
        if not _next_choice(left, starts, ends, links):
            state[0] = _DONE
            return num_joined


@always_compiled
def _find_half(
    halves: npt.NDArray[np.int64],
    keys: npt.NDArray[np.uint64],
    key: npt.NDArray[np.uint64],
    bin_: int,
) -> int:
    """The insertion position of ``(key, bin_)`` in the half table sorted by key, then first bin."""
    low, high = 0, len(halves)
    while low < high:
        middle = (low + high) // 2
        below = halves[middle, 0] < bin_
        for word in range(len(key)):
            if keys[middle, word] != key[word]:
                below = keys[middle, word] < key[word]
                break
        if below:
            low = middle + 1
        else:
            high = middle
    return low


####################################################################################################
# joining three bins by a shared bit


def _plan_three_bins(
    rhos: npt.NDArray[np.uint64], halves: npt.NDArray[np.int64], keys: npt.NDArray[np.uint64]
) -> tuple[npt.NDArray[np.int64], int] | None:
    """Plan the chosen set bit, its suffix frequency, and the next bin with the same remainder.

    For a zero remainder, store the suffix length instead of a frequency.  Return the plan and
    pair buffer size, or None if space is insufficient or the estimated work exceeds half the
    ordinary join's number of prefixes.
    See ``certification.md#sec-three-bins`` for the work estimate and the storage bounds.
    """
    n, words = rhos.shape
    bits = 64 * words
    # Budget half the ordinary pair count to require a clear estimated saving from indexing.
    # Charge one unit per bin and per packed word on each of three passes (plan, count, fill),
    # plus one per bit position to compute offsets and one to copy them into cursors.
    work = n * (n + 1) // 4 - 3 * n * (words + 1) - 2 * bits

    # Count 64-bit entries: singleton table, batch, plan, multiplicities, bit frequencies,
    # offsets and cursors for the bit index, and a temporary lookup key.
    space = _MAX_HALF_BYTES // 8 - halves.size - keys.size - 3 * _BATCH
    space -= 4 * n + 3 * bits + 1 + words
    if work <= 0 or space <= 0:
        return None

    # The admitted singleton table bounds n and n * words by 2**25.  In particular n**2,
    # every packed pair, and the total number of set bits all fit in signed 64-bit integers.
    plan = np.empty((n, 3), dtype=np.int64)
    size = _size_three_bins(rhos, halves, keys, plan, work, space)
    return None if size < 0 else (plan, size)


@always_compiled
def _size_three_bins(
    rhos: npt.NDArray[np.uint64],
    halves: npt.NDArray[np.int64],
    keys: npt.NDArray[np.uint64],
    plan: npt.NDArray[np.int64],
    work: int,
    space: int,
) -> int:
    """Plan the join in reverse bin order, returning -1 if either budget runs out."""
    # The table orders equal keys by bin index.  Count each bin and its equal-key successors.
    n, words = rhos.shape
    multiplicity = np.ones(n, dtype=np.int64)
    plan[:, 2] = -1
    for pos in range(n - 2, -1, -1):
        if _is_equal(keys[pos], keys[pos + 1]):
            i, j = halves[pos, 0], halves[pos + 1, 0]
            plan[i, 2] = j
            multiplicity[i] += multiplicity[j]

    # Each set bit costs one visit here and two to build the index.  Choose the least
    # frequent set bit among bins at or after i, counting i itself.
    frequencies = np.zeros(64 * words, dtype=np.int64)
    equal_pairs = largest = size = 0
    for i in range(n - 1, -1, -1):
        equal_pairs += multiplicity[i]
        largest = max(largest, multiplicity[i])
        pivot, count = -1, n + 1
        for word in range(words):
            remaining = rhos[i, word]
            while remaining:
                work -= 3
                space -= 1
                if work < 0 or space < 0:
                    return -1
                bit = 64 * word + int(trailing_zeros_word(remaining))
                frequencies[bit] += 1
                if frequencies[bit] < count:
                    pivot, count = bit, int(frequencies[bit])
                remaining &= remaining - np.uint64(1)

        # Charge lookups and possible outputs.  Reserve space once for the largest pair
        # buffer needed by any first bin, including sorting space.  Subtract as we go
        # rather than summing cubic bounds.
        if pivot < 0:
            count, bound = n - i, equal_pairs
        else:
            bound = count * min(n - i - count, largest)
        plan[i, 0], plan[i, 1] = pivot, count
        size = max(size, bound)
        work -= count + bound
        if work < 0 or 3 * size > space:
            return -1
    return int(size)


def _join_three_bins(
    rhos: npt.NDArray[np.uint64],
    halves: npt.NDArray[np.int64],
    keys: npt.NDArray[np.uint64],
    batch: npt.NDArray[np.int64],
    plan: npt.NDArray[np.int64],
    size: int,
) -> Iterator[npt.NDArray[np.int64]]:
    """Stream triples in lexicographic order, buffering pairs for one first bin at a time."""
    # Reuse the same lookup key and pair buffer for every first bin.
    offsets, indices = _xor_join.get_bit_index(rhos)
    target = np.empty(rhos.shape[1], dtype=np.uint64)
    pairs = np.empty(size, dtype=np.int64)
    n = len(rhos)

    # A batch can span several first bins, and one first bin can fill several batches.
    used = 0
    emitted = False
    for i in range(n):
        count = _three_bin_pairs(i, rhos, halves, keys, plan, offsets, indices, target, pairs)
        start = 0
        while start < count:
            take = min(count - start, len(batch) - used)
            out = batch[used : used + take]
            out[:, 0] = i
            out[:, 1], out[:, 2] = np.divmod(pairs[start : start + take], n)
            start += take
            used += take
            if used == len(batch):
                yield batch
                emitted = True
                used = 0

    # Yield an empty batch only if there were no triples.
    if used or not emitted:
        yield batch[:used]


@always_compiled
def _three_bin_pairs(
    i: int,
    rhos: npt.NDArray[np.uint64],
    halves: npt.NDArray[np.int64],
    keys: npt.NDArray[np.uint64],
    plan: npt.NDArray[np.int64],
    offsets: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
    target: npt.NDArray[np.uint64],
    pairs: npt.NDArray[np.int64],
) -> int:
    """Write the ordered suffixes of triples starting at i, encoding (j, k) as j*n + k."""
    n = len(rhos)
    pivot, count = plan[i, 0], plan[i, 1]
    used = 0
    if pivot < 0:
        # A zero first remainder needs equal partners, including a bin paired with itself.
        for j in range(i, n):
            k = j
            while k >= 0:
                pairs[used] = j * n + k
                used += 1
                k = plan[k, 2]
        return used

    # Exactly one partner has the pivot bit.  It can be the last bin, so the lower bound
    # for the other partner is i, not j.  The bit index lists bins in increasing order.
    end = offsets[pivot + 1]
    for pos in range(end - count, end):
        j = indices[pos]
        for word in range(len(target)):
            target[word] = rhos[i, word] ^ rhos[j, word]
        match = _find_half(halves, keys, target, i)
        while match < n and _is_equal(keys[match], target):
            k = halves[match, 0]
            pairs[used] = min(j, k) * n + max(j, k)
            used += 1
            match += 1
    pairs[:used].sort()
    return used


####################################################################################################
# probing and expanding bin sequences


@always_compiled
def _find_hits(
    tuples: npt.NDArray[np.int64],
    tuple_cosets: npt.NDArray[np.int64],
    cosets: npt.NDArray[np.uint64],
    coset_ranks: npt.NDArray[np.int64],
    tuple_indices: npt.NDArray[np.int64],
    index_starts: npt.NDArray[np.int64],
    index_keys: npt.NDArray[np.uint64],
    index_values: npt.NDArray[np.int64],
    value_starts: npt.NDArray[np.int64],
    gammas: npt.NDArray[np.uint64],
    extended_flags: npt.NDArray[np.uint64],
    state: npt.NDArray[np.int64],
    hits: npt.NDArray[np.int64],
) -> int:
    """Find the value tuples of bin sequences that are accepted and pass the rank test.

    Steps 3 and 4 of the listing in the module docstring, up to the rank test.  The state holds the
    next sequence, the next match in its closing index or -1, and the current values of the first
    ``w - 1`` bins, and is updated so that the next call continues where this one stopped.

    Returns:
        The number of value tuples written to ``hits``.
    """
    num_tuples, weight = tuples.shape
    num_words = gammas.shape[1]
    reduced = np.empty_like(gammas)
    target = np.empty(num_words, dtype=np.uint64)
    vectors = np.empty((weight, extended_flags.shape[1]), dtype=np.uint64)
    starts = np.empty(weight - 1, dtype=np.int64)
    ends = np.empty(weight - 1, dtype=np.int64)
    links = np.empty(weight - 1, dtype=np.int64)
    choices = state[2:]
    num_hits = 0
    while state[0] < num_tuples:
        bins = tuples[state[0]]
        coset = cosets[tuple_cosets[state[0]], : 1 + coset_ranks[tuple_cosets[state[0]]]]
        index = tuple_indices[state[0]]
        index_end = index_starts[index + 1]

        # bound the values of the first w - 1 bins, increasing within a bin, and reduce them
        for position in range(weight - 1):
            starts[position] = value_starts[bins[position]]
            ends[position] = value_starts[bins[position] + 1]
            links[position] = 1 if position and bins[position] == bins[position - 1] else -1
            if links[position] < 0:
                for value in range(starts[position], ends[position]):
                    reduced[value] = gammas[value]
                    _reduce(reduced[value], coset[1:])

        # the last value must follow the previous one in the same bin, or equal it at w = 2
        follows = weight > 1 and bins[weight - 1] == bins[weight - 2]
        least_step = 1 if weight > 2 else 0
        if state[1] < 0 and not _first_choice(choices, starts, ends, links, 0):
            state[0] += 1
            continue
        while True:
            # probe the closing index for the target γ(o_L) + Σ γ(f), reduced
            target[:] = coset[0]
            for position in range(weight - 1):
                for word in range(num_words):
                    target[word] ^= reduced[choices[position], word]
            match = state[1]
            if match < 0:
                match = _find_key(index_keys, index_starts[index], index_end, target)
            while match < index_end and _is_equal(index_keys[match], target):
                value = index_values[match]
                if follows and value < choices[weight - 2] + least_step:
                    match += 1
                    continue
                if num_hits == len(hits):
                    state[1] = match
                    return num_hits
                vectors[: weight - 1] = extended_flags[choices]
                vectors[weight - 1] = extended_flags[value]
                if _passes_rank_test(vectors):
                    hits[num_hits, : weight - 1] = choices
                    hits[num_hits, weight - 1] = value
                    num_hits += 1
                match += 1
            state[1] = -1
            if not _next_choice(choices, starts, ends, links):
                break
        state[0] += 1
    return num_hits


@always_compiled
def _find_key(
    keys: npt.NDArray[np.uint64], low: int, high: int, key: npt.NDArray[np.uint64]
) -> int:
    """The first of the sorted rows ``low`` to ``high - 1`` of ``keys`` not below a key, or high."""
    while low < high:
        middle = (low + high) // 2
        below = False
        for word in range(len(key)):
            if keys[middle, word] != key[word]:
                below = keys[middle, word] < key[word]
                break
        if below:
            low = middle + 1
        else:
            high = middle
    return low


@always_compiled
def _is_equal(first: npt.NDArray[np.uint64], second: npt.NDArray[np.uint64]) -> bool:
    """Whether two rows of words are equal."""
    for word in range(len(first)):
        if first[word] != second[word]:
            return False
    return True


@always_compiled
def _passes_rank_test(vectors: npt.NDArray[np.uint64]) -> bool:
    """Whether the rows have rank ``w``, or rank ``w - 1`` and sum 0, for ``w`` rows.

    The rows are reduced in place.
    """
    num_rows, num_words = vectors.shape
    total = np.zeros(num_words, dtype=np.uint64)
    for row in range(num_rows):
        for word in range(num_words):
            total[word] ^= vectors[row, word]
    rank = 0
    for row in range(num_rows):
        word = 0
        while word < num_words and not vectors[row, word]:
            word += 1
        if word == num_words:
            continue
        rank += 1
        bit = np.uint64(1) << np.uint64(trailing_zeros_word(vectors[row, word]))
        for other in range(row + 1, num_rows):
            if vectors[other, word] & bit:
                for index in range(num_words):
                    vectors[other, index] ^= vectors[row, index]
    return rank == num_rows or (rank == num_rows - 1 and not total.any())


@always_compiled
def _expand_hits(
    hits: npt.NDArray[np.int64],
    class_starts: npt.NDArray[np.int64],
    classes: npt.NDArray[np.int64],
    channels: npt.NDArray[np.int64],
    state: npt.NDArray[np.int64],
    rows: npt.NDArray[np.int64],
    num_rows: int,
) -> int:
    """Expand value tuples into the realizable choices of classes, sorted, as rows.

    One class of each value is chosen, with distinct classes of a value that is repeated.
    ``channels`` holds the channels of each class to use, padded with -1.  The state holds the next
    value tuple, whether its expansion has started, and the current classes, as positions in
    ``classes``, and is updated so that the next call continues where this one stopped.

    Returns:
        The number of rows filled, counting the ``num_rows`` filled before.
    """
    num_hits, weight = hits.shape
    starts = np.empty(weight, dtype=np.int64)
    ends = np.empty(weight, dtype=np.int64)
    links = np.empty(weight, dtype=np.int64)
    chosen = np.empty(weight, dtype=np.int64)
    table = np.empty((weight, channels.shape[1]), dtype=np.int64)
    columns = np.empty(weight, dtype=np.int64)
    choices = state[2:]
    while state[0] < num_hits:
        values = hits[state[0]]
        for position in range(weight):
            starts[position] = class_starts[values[position]]
            ends[position] = class_starts[values[position] + 1]
            links[position] = 1 if position and values[position] == values[position - 1] else -1
        if not state[1]:
            if not _first_choice(choices, starts, ends, links, 0):
                state[0] += 1
                continue
            state[1] = 1
        while True:
            if num_rows == len(rows):
                return num_rows
            chosen[:] = classes[choices]
            table[:] = channels[chosen]
            if _find_matching(table, columns):
                rows[num_rows] = np.sort(chosen)
                num_rows += 1
            if not _next_choice(choices, starts, ends, links):
                break
        state[0] += 1
        state[1] = 0
    return num_rows


@always_compiled
def _find_matching(channels: npt.NDArray[np.int64], columns: npt.NDArray[np.int64]) -> bool:
    """Match rows to distinct channels by augmenting paths, if possible.

    Row ``i`` of ``channels`` holds the channels that row ``i`` may take, padded with -1.  Rows are
    matched in order, each trying its channels in order, so the result is deterministic.

    Args:
        channels: The channels of each row.
        columns: Filled with the column of ``channels`` of the channel of each row.

    Returns:
        Whether a matching exists.
    """
    num_rows, width = channels.shape
    parents = np.empty(num_rows, dtype=np.int64)
    parent_columns = np.empty(num_rows, dtype=np.int64)
    queue = np.empty(num_rows, dtype=np.int64)
    seen = np.empty(num_rows, dtype=np.bool_)
    for root in range(num_rows):
        # search the rows reachable by alternating paths, breadth first, for a free channel
        seen[:] = False
        seen[root] = True
        queue[0], head, tail = root, 0, 1
        found = False
        while head < tail and not found:
            row = queue[head]
            head += 1
            for column in range(width):
                channel = channels[row, column]
                if channel < 0:
                    break
                owner = -1
                for other in range(root):
                    if channels[other, columns[other]] == channel:
                        owner = other
                        break
                if owner < 0:
                    # move the channels along the path, and give the free one to its last row
                    while row != root:
                        columns[row], column = column, parent_columns[row]
                        row = parents[row]
                    columns[root] = column
                    found = True
                    break
                if not seen[owner]:
                    seen[owner] = True
                    parents[owner], parent_columns[owner] = row, column
                    queue[tail] = owner
                    tail += 1
        if not found:
            return False
    return True


@always_compiled
def _first_choice(
    choices: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
    ends: npt.NDArray[np.int64],
    links: npt.NDArray[np.int64],
    first: int,
) -> bool:
    """Set the positions from ``first`` on to their least choices, if each has one.

    Position ``i`` chooses from ``starts[i]`` to ``ends[i] - 1``.  If ``i > 0`` and ``links[i]`` is
    0 or 1, its range must be that of position ``i - 1``, and it chooses at least
    ``choices[i - 1] + links[i]``.
    """
    for position in range(first, len(choices)):
        least = starts[position]
        if position and links[position] >= 0:
            least = choices[position - 1] + links[position]
        if least >= ends[position]:
            return False
        choices[position] = least
    return True


@always_compiled
def _next_choice(
    choices: npt.NDArray[np.int64],
    starts: npt.NDArray[np.int64],
    ends: npt.NDArray[np.int64],
    links: npt.NDArray[np.int64],
) -> bool:
    """Advance the choices of ``_first_choice`` to the next in lexicographic order, if any."""
    for position in range(len(choices) - 1, -1, -1):
        choices[position] += 1
        if choices[position] < ends[position] and _first_choice(
            choices, starts, ends, links, position + 1
        ):
            return True
    return False
