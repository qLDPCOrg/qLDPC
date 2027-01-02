# SPDX-License-Identifier: Apache-2.0

"""Admission and pair exclusions for wide scalar searches (certification.md#sec-wide-scalar)."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from ._fault_analysis import FaultAnalyzer

_Flag = tuple[int, int]


@dataclasses.dataclass(frozen=True)
class Shortening:
    """Complete representative labels by extended flag, after checking channel closure."""

    groups: dict[_Flag, list[int]]
    targets: set[int]

    @staticmethod
    def build(
        analyzer: FaultAnalyzer,
        representatives: tuple[tuple[int, int, int], ...],
        kept: npt.NDArray[np.bool_],
        classes: npt.NDArray[np.int64],
        charge: Callable[[int], None],
    ) -> Shortening | None:
        """Require every pair of retained classes sharing a channel to shorten."""
        # Include all measured bits, even outside outcomes not used for residual weight.
        charge(len(classes) + len(representatives))
        groups: dict[_Flag, list[int]] = {}
        labels = []
        for flips, measured, logical in representatives:
            label = ((flips << analyzer._num_measured | measured) << 2) | logical
            labels.append(label)
            groups.setdefault((flips, measured & analyzer._detector_mask), []).append(label)
        targets = set(labels) | {0}

        # Check all circuit errors.  Equal labels need no pair test since they sum to zero.
        retained = np.where(kept, np.cumsum(kept) - 1, -1)[classes]
        channels: dict[int, set[int]] = {}
        for cid, host in zip(retained, analyzer.table.error_channels, strict=True):
            if cid >= 0:
                channels.setdefault(int(host), set()).add(labels[cid])
        for group in channels.values():
            for x, y in itertools.combinations(group, 2):
                charge(1)
                if x ^ y not in targets:
                    return None
        return Shortening(groups, targets)

    def excludes(self, left: _Flag, right: _Flag, charge: Callable[[int], None]) -> bool:
        """A universal exclusion, usable only after every smaller weight has passed."""
        a, b = self.groups[left], self.groups[right]
        charge(len(a) * len(b))
        if left == right:
            return all(x ^ y in self.targets for x, y in itertools.combinations(a, 2))
        return all(x ^ y in self.targets for x in a for y in b)


def fits_workspace(
    events: int, columns: int, rotations: int, measured: int, qubits: int, workspace: int
) -> bool:
    """Check the larger of the two workspace estimates, not process memory usage."""
    if events > 2**18 or rotations > 1024 or max(columns, measured, qubits) > 2**14:
        return False
    # Estimate sorting, masking, and copying circuit error keys, then skeleton commutations,
    # packed rows, Python integers, and grouping containers at one class per circuit error.
    key = 8 * ((columns + 63) // 64 + (rotations + 63) // 64)
    label = 8 * ((rotations + measured + 65) // 64)
    merge = events * (6 * key + 128)
    group = 4 * qubits * (measured + rotations + qubits) + events * (6 * label + 2048)
    return max(merge, group) <= workspace
