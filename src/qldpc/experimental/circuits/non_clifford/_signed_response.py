# SPDX-License-Identifier: Apache-2.0

"""Signed affine responses to rotation flips (certification.md#sec-joint-response)."""

from __future__ import annotations

import dataclasses

from qldpc._binary import words_to_int

from ._fault_analysis import FaultAnalyzer


@dataclasses.dataclass(frozen=True)
class Response:
    """Joint measured and logical support for one flip set, with measured bits first.

    Each detector pivot lifts to a joint direction.  If two terms survive at the same
    measured point, ``translation`` is their difference and ``witness`` determines their
    relative phase together with ``phase``.
    """

    offset: int
    directions: dict[int, int]
    translation: int
    witness: int
    phase: int

    def lift(self, flags: int, mask: int) -> int | None:
        """One surviving joint point at the specified selected outcomes, or None if rejected."""
        point = self.offset
        mismatch = flags ^ (point & mask)
        while mismatch:
            direction = self.directions.get(mismatch & -mismatch)
            if direction is None:
                return None
            point ^= direction
            mismatch ^= direction & mask
        return point


class SignedFrame:
    """Common signed axis coordinates and relative-phase calibration for one search."""

    def __init__(
        self, analyzer: FaultAnalyzer, columns: tuple[tuple[int, int], ...], basis: dict[int, int]
    ) -> None:
        self._analyzer = analyzer
        self._columns = columns
        self._basis = basis
        # Skip nonpivot bits in every flag without scanning the basis again.
        self._pivot_mask = sum(basis)
        self._templates: dict[int, int] = {}

    @staticmethod
    def build(analyzer: FaultAnalyzer) -> SignedFrame | None:
        """Require the selected detector bits to determine the full measured axis sum."""
        if analyzer.code.num_logical_qubits > 1:
            return None
        width = analyzer._num_measured
        mask = analyzer._detector_mask
        axes = analyzer._axis_bits
        basis: dict[int, int] = {}
        columns = []
        for index, words in enumerate(analyzer._axis_measured_words):
            measured = words_to_int(words)
            logical = axes[index][1] if axes is not None else 0
            sign = 1 - 2 * int(analyzer._flipped_axes[index])
            columns.append((measured | (logical << width), sign))

            # Carry even discarded and unselected records through detector elimination.
            while measured & mask:
                pivot = measured & -measured
                if pivot not in basis:
                    basis[pivot] = measured
                    break
                measured ^= basis[pivot]
            else:
                if measured:
                    return None
        if not (2.0 ** -len(basis)):
            return None
        return SignedFrame(analyzer, tuple(columns), basis)

    def remainder(self, flags: int) -> int:
        """Canonical remainder modulo the selected detector span."""
        # Clearing the lowest active pivot can set or cancel higher pivots.
        while active := flags & self._pivot_mask:
            pivot = active & -active
            flags ^= self._basis[pivot] & self._analyzer._detector_mask
        return flags

    def compile(self, flips: int) -> Response:
        """Eliminate the joint polar matrix, carrying its signed kernel equations."""
        # Group only the flipped occurrences, in order of first appearance.
        counts: dict[int, int] = {}
        while flips:
            bit = flips & -flips
            flips ^= bit
            column, sign = self._columns[bit.bit_length() - 1]
            counts[column] = (counts.get(column, 0) + sign) % 4

        # Keep a triangular basis of the possible shifts, including columns with count
        # two.  Their polar contribution vanishes, but their phase can force an offset.
        active = [(column, count) for column, count in counts.items() if column and count]
        basis: dict[int, int] = {}
        for column, _ in active:
            while column:
                bit = column & -column
                if bit not in basis:
                    basis[bit] = column
                    break
                column ^= basis[bit]

        # Only pivot coordinates are needed to distinguish points in this span.  Keep
        # the full rows so that elimination also recovers the unselected outcomes.
        offset = 0
        directions: dict[int, int] = {}
        preimages: dict[int, int] = {}
        translation = witness = phase = 0
        for bit in sorted(basis):
            row = 0
            for column, count in active:
                if count & 1 and column & bit:
                    row ^= column
            combination = bit
            while row:
                pivot = row & -row
                if pivot not in preimages:
                    preimages[pivot] = combination
                    if pivot & self._analyzer._detector_mask:
                        directions[pivot] = row
                    else:
                        # Injectivity on measured changes leaves only the invisible logical.
                        assert not translation and not row & (
                            (1 << self._analyzer._num_measured) - 1
                        )
                        translation, witness = row, combination
                        phase = _signed_count(active, witness)
                    break
                row ^= directions.get(pivot, translation)
                combination ^= preimages[pivot]
            else:
                exponent = _signed_count(active, combination)
                assert not exponent & 1
                if ((combination & offset).bit_count() ^ (exponent >> 1)) & 1:
                    offset ^= basis[bit]
        return Response(offset, directions, translation, witness, phase)

    def restoration(self, flips: int, response: Response, point: int) -> int | None:
        """The logical label restoring a supported point, or None for a signed obstruction."""
        width = self._analyzer._num_measured
        label = point >> width
        if not response.translation:
            return label
        phase = (response.phase + 2 * (point & response.witness).bit_count()) % 4
        if not phase & 1:
            return None

        # Calibrate both imaginary ratios once, as in certification.md#sec-phase.  This uses
        # the general signed test directly, without populating the ordered search's caches.
        if not self._templates:
            entry = self._analyzer._get_flip_set_entry(flips)
            measured = point & ((1 << width) - 1)
            assert entry.contains(measured)
            for candidate in range(4):
                if self._analyzer._test_general(entry, measured, candidate):
                    self._templates[phase] = candidate ^ label
                    self._templates[phase ^ 2] = candidate ^ label ^ (response.translation >> width)
                    break
            else:
                return None
        return label ^ self._templates[phase]


def _signed_count(active: list[tuple[int, int]], witness: int) -> int:
    """The signed parity sum modulo four, weighted by the signed count of each column."""
    return sum(count for column, count in active if (column & witness).bit_count() & 1) % 4
