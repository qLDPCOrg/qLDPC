# SPDX-License-Identifier: Apache-2.0

"""Exact counts of the logical operators of a given weight in binary CSS codes.

:class:`CSSLogicalCounter` states the conventions of the counts.  :guide:`Counting logical operators
<codes/distance/brouwer_zimmermann.md#sec-counting>` explains the Brouwer-Zimmermann method, full
Pauli counts, and the counters of deformed codes.  :guide:`The MacWilliams method
<codes/distance/problems.md#sec-macwilliams>` explains the MacWilliams method.

``compile_search_setup`` is here because it serves programs that make very many counts, and it
compiles by running counts of a small code.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, SupportsIndex

import numpy as np
import numpy.typing as npt

from qldpc._binary import get_independent_rows, get_kernel, pack_bits
from qldpc._compilation import set_on_request_functions_compiled

from ._brouwer_zimmermann.distance import get_distance_brouwer_zimmermann
from ._brute_force import get_nested_distance_brute_force
from ._code_matrices import (
    as_binary_matrix_pair,
    as_integer,
    get_css_stabilizers,
    get_nested_code_basis,
)
from ._counting import local_cliffords, macwilliams, scan
from ._information_sets import basis_families
from ._method_names import validate_method
from ._tuning import DEFAULT_TUNING, SearchTuning, get_tuning
from .distances import NO_DISTANCE, NoDistance

# codes.common imports this package, so code classes are imported only where they are used.
if TYPE_CHECKING:
    from ..common import CSSCode


# The basis of a homogeneous sector, and its quotient labels.
_Sector = tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]

LogicalCountMethod = Literal["auto", "brouwer_zimmermann", "macwilliams", "brute_force"]
"""The methods of exact counts of logical operators.

- ``"auto"`` (the default): a choice of the methods below.  It takes ``"brouwer_zimmermann"``.  The
  choice can depend on the version of qLDPC.
- ``"brouwer_zimmermann"``: a scan, in several information sets, of the words up to the counted
  weight.
- ``"macwilliams"``: the weight distributions of the spaces of the checks, through the MacWilliams
  identities.  It does not support subsystem codes, full Pauli counts of codes that are not
  self-dual, or X or Z checks of rank above 63 in codes that encode qubits.
- ``"brute_force"``: the enumeration of every word, for small codes and tests.
"""

# The method that a count runs, once ``"auto"`` has chosen one.
_ChosenLogicalCountMethod = Literal["brouwer_zimmermann", "macwilliams", "brute_force"]

# The distance searches that a count runs to find its default weight.
_CountDistanceMethod = Literal["brouwer_zimmermann", "brute_force"]


####################################################################################################
# results and entry points


@dataclass(frozen=True, eq=False)
class CSSLogicalCounts:
    """Counts of the nontrivial logical operators of one weight in a binary CSS code.

    Attributes:
        weight: The weight of the counted operators.  If no weight was requested, this is the
            distance of the code, or ``NO_DISTANCE`` (see :class:`~qldpc.codes.distance.NoDistance`)
            if the code encodes no qubits, and so has no distance.
        count_x: The number of X-only nontrivial logical operators of weight ``weight``.
        count_z: The number of Z-only nontrivial logical operators of weight ``weight``.
        count_pauli: The number of nontrivial logical Pauli operators of weight ``weight``,
            ignoring phase, or None if it was not requested.  It includes the X-only and Z-only
            operators counted by ``count_x`` and ``count_z``, as well as Y and mixed operators.

    Two counts of exactly the same class are equal if their attributes are, and ``NO_DISTANCE``
    equals itself here, although as a ``nan`` it does not equal itself elsewhere.
    """

    weight: int | Literal[NoDistance.NAN]
    count_x: int
    count_z: int
    count_pauli: int | None

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        # Tuples compare identical items as equal, so NO_DISTANCE equals itself.
        return self._as_tuple() == other._as_tuple()

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def _as_tuple(self) -> tuple[int | float | None, ...]:
        return self.weight, self.count_x, self.count_z, self.count_pauli


class CSSLogicalCounter:
    """Exact counter of the logical operators of a given weight in a binary CSS code.

    The rows of ``checks_x``, or ``H_X``, are the X-type checks of the code, which detect Z errors.
    The rows of ``checks_z``, or ``H_Z``, are its Z-type checks, which detect X errors.  In a
    stabilizer code, the nontrivial X logicals are the words of ``ker(H_Z)`` outside ``row(H_X)``,
    and likewise for Z with X and Z exchanged.  At a weight ``w`` that defaults to the distance
    ``d``, :meth:`count_logical_ops` counts:

    - ``count_x`` and ``count_z``: the X-only and Z-only nontrivial logical operators of weight
      ``w``;
    - optionally ``count_pauli``: all nontrivial logical operators of weight ``w``, including Y and
      mixed operators.  This count is supported only for ``w <= d``, and is zero for ``w < d``.

    Counts are of physical operators ignoring phase, not of logical classes.  At the default weight,
    ``d`` is the minimum over both sectors, so ``count_x`` or ``count_z`` may be zero.  Counting
    generally takes exponential time.  A counter remembers the distance that the Brouwer-Zimmermann
    or brute-force method finds, so later counts at the default weight by that method do not search
    again.

    In a subsystem code, the checks ``H_X`` and ``H_Z`` generate the gauge group.  The rows of
    ``S_X`` and ``S_Z`` span the X and Z stabilizers: the gauge operators that commute with every
    gauge operator.  The counted logicals are dressed: the nontrivial X logicals are the words of
    ``ker(S_Z)`` outside ``row(H_X)``, and likewise for Z.

    Counters of codes deformed by local CSS-preserving Cliffords (see :meth:`deformed`) reuse the
    sectors and basis families of this counter where the gate allows, but search for the distance
    again, and the MacWilliams method walks their checks again.

    Args:
        checks_x: The X-type checks ``H_X``, which may be redundant, as the rows of a binary matrix:
            a NumPy array, a nested list, a ``galois`` array over GF(2), or a SciPy sparse matrix.
            A single vector is one check.
        checks_z: The Z-type checks ``H_Z``, which may be redundant, in any of the same forms, with
            as many columns as ``checks_x``.  If either matrix is an empty list or has shape
            ``(0, 0)``, it takes the width of the other.

    Raises:
        TypeError: If ``checks_x`` or ``checks_z`` is not array-like, as when a code is given
            instead of its checks (see :meth:`from_code`).
        ValueError: If the checks are not binary or have more than two dimensions, if they have
            different numbers of columns, or if both are empty lists, which have no width.
    """

    def __init__(self, checks_x: npt.ArrayLike, checks_z: npt.ArrayLike) -> None:
        # Validate the checks, and reduce them to independent bases in reduced row echelon form.
        matrix_x, matrix_z = as_binary_matrix_pair(checks_x, checks_z, ("checks_x", "checks_z"))
        self._code: CSSCode | None = None
        self._num_qubits = matrix_x.shape[1]
        self._gauge_x = get_independent_rows(matrix_x)
        self._gauge_z = get_independent_rows(matrix_z)
        # Reduced row echelon form is unique, so the X and Z checks span the same space exactly when
        # these arrays are equal.  A self-dual code then shares one array for each X/Z pair.
        self._self_dual = np.array_equal(self._gauge_x, self._gauge_z)
        if self._self_dual:
            self._gauge_z = self._gauge_x

        # Identify the stabilizers among the gauge operators, which fixes the number of logicals.
        self._stabilizers_x, self._stabilizers_z = get_css_stabilizers(self._gauge_x, self._gauge_z)
        if self._self_dual:
            self._stabilizers_z = self._stabilizers_x
        self._dimension = self._num_qubits - len(self._gauge_x) - len(self._stabilizers_z)

        # Work that is done on demand and kept for later counts.
        self._forget_kept_work()
        self._canonical: tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]] | None = (
            self._gauge_x,
            self._gauge_z,
        )

    @classmethod
    def from_code(cls, code: CSSCode) -> CSSLogicalCounter:
        """Build a counter from the X and Z checks of a binary CSS code.

        The counter keeps the code, which its :attr:`code` property returns.

        Args:
            code: A binary CSS code, which may be a subsystem code and may have redundant checks.

        Returns:
            A counter for the code.

        Raises:
            TypeError: If the code is not a :class:`~qldpc.codes.CSSCode`.
            ValueError: If the code is not binary.
        """
        from ..common import CSSCode, QuditCode

        if not isinstance(code, CSSCode):
            hint = "; convert it with code.to_css()" if isinstance(code, QuditCode) else ""
            raise TypeError(f"Expected a CSSCode, not {type(code).__name__}{hint}")
        counter = cls(code.matrix_x, code.matrix_z)
        counter._code = code
        return counter

    @property
    def num_qubits(self) -> int:
        """The number of physical qubits of the code."""
        return self._num_qubits

    @property
    def dimension(self) -> int:
        """The number of logical qubits that the code encodes."""
        return self._dimension

    @property
    def code(self) -> CSSCode:
        """The code whose logical operators are counted.

        For a counter built by :meth:`from_code`, this is the given code.  Otherwise, it is a new
        :class:`~qldpc.codes.CSSCode` with the counter's independent checks, built on first access.
        """
        if self._code is None:
            from ..common import CSSCode

            self._code = CSSCode(self._gauge_x.astype(np.int_), self._gauge_z.astype(np.int_))
        return self._code

    @property
    def checks_x(self) -> npt.NDArray[np.uint8]:
        """A copy of an independent basis of the X checks, in reduced row echelon form."""
        return self._get_canonical_checks()[0].copy()

    @property
    def checks_z(self) -> npt.NDArray[np.uint8]:
        """A copy of an independent basis of the Z checks, in reduced row echelon form."""
        return self._get_canonical_checks()[1].copy()

    @property
    def is_self_dual(self) -> bool:
        """Whether the X and Z checks span the same row space."""
        return self._self_dual or np.array_equal(*self._get_canonical_checks())

    def count_logical_ops(
        self,
        weight: SupportsIndex | None = None,
        *,
        method: LogicalCountMethod = "auto",
        count_pauli: bool = False,
        within_distance: bool = False,
    ) -> CSSLogicalCounts:
        """Count the nontrivial logical operators of a given weight.

        Without a ``weight``, a count by ``"auto"`` or ``"brouwer_zimmermann"`` first searches for
        the distance.  That search runs its costly parts on several threads (see
        ``help(qldpc)``).

        A program that makes very many counts can call
        :func:`~qldpc.codes.distance.compile_search_setup` first.

        Args:
            weight: Weight of the operators to count, between zero and the number of qubits.  If
                None (the default), count the operators whose weight is the distance of the code
                (see "Returns" for a code that encodes no qubits).
            method: ``"auto"`` (the default), ``"brouwer_zimmermann"``, ``"macwilliams"``, or
                ``"brute_force"``.  :data:`LogicalCountMethod` describes the methods, and what the
                MacWilliams method does not support.  The MacWilliams method keeps the weight
                distributions of the checks for later counts of this counter.
            count_pauli: If True, also count full Pauli operators, including Y and mixed operators.
                The weight must then be at most the distance, or the count raises an error (see
                :class:`CSSLogicalCounter`).  Defaults to False.
            within_distance: If True, raise an error when the weight is above the distance, that
                is, when some nontrivial X-only or Z-only logical operator is lighter than the
                weight.  Defaults to False.

        Returns:
            The counted weight and the counts.  If no weight is given and the code encodes no
            qubits, the returned weight is ``NO_DISTANCE`` and every count is zero.

        Raises:
            TypeError: If the weight is not an integer, or is a bool.
            ValueError: If the weight is not between zero and the number of qubits, if the method
                is unknown, if the weight is above the distance and ``count_pauli`` or
                ``within_distance`` is set, or if the MacWilliams method does not support the code
                or the request.
        """
        # Validate the inputs, and choose a method for "auto".
        method = _get_logical_count_method(method)
        if weight is not None:
            weight = as_integer(weight, "weight")
            if not 0 <= weight <= self.num_qubits:
                raise ValueError(
                    f"The weight must be between zero and {self.num_qubits}, not {weight}"
                )
        if method == "macwilliams":
            self._validate_macwilliams_request(count_pauli)
        # Every search of this count uses one tuning.
        tuning = get_tuning()
        # Full Pauli counts, and counts within the distance, raise an error at a nontrivial word
        # lighter than the weight.
        reject_lighter = count_pauli or within_distance

        # A code without logicals needs no scan, and the MacWilliams method needs no sectors.
        if not self.dimension:
            empty_pauli = 0 if count_pauli else None
            return CSSLogicalCounts(
                NO_DISTANCE if weight is None else int(weight), 0, 0, empty_pauli
            )
        if method == "macwilliams":
            return self._count_with_macwilliams(
                weight,
                count_pauli=count_pauli,
                reject_lighter=reject_lighter,
                shared_walk_rank=tuning.macwilliams_shared_walk_rank,
                chunk_size=tuning.macwilliams_chunk_size,
            )
        return self._count_by_scan(
            weight, method, count_pauli=count_pauli, reject_lighter=reject_lighter, tuning=tuning
        )

    def deformed(self, targets: Sequence[int], matrix_x: npt.ArrayLike) -> CSSLogicalCounter:
        """Return a counter for this code deformed by a local CSS-preserving Clifford.

        The Clifford maps an X support ``x`` on the targets, as a column vector, to ``matrix_x @ x``
        and a Z support ``z`` to ``matrix_z @ z``, where ``matrix_z = (matrix_x^-1)^T`` over GF(2)
        preserves commutation.

        Args:
            targets: Between one and 64 distinct qubit indices on which the Clifford acts, in order.
            matrix_x: Invertible binary matrix whose rows and columns are indexed by the targets.

        Returns:
            A new counter.  This counter is not modified.

        Raises:
            TypeError: If the targets are not a collection of integer qubit indices.
            ValueError: If the targets are not 1 to 64 distinct, in-range indices, or if
                ``matrix_x`` is not an invertible binary matrix that matches the number of targets.
        """
        positions = self._get_positions(targets)
        local_x, local_z = local_cliffords.get_local_matrices(matrix_x, len(positions))
        return self._deformed(positions, local_x, local_z)

    def deformed_cnot(self, control: int, target: int) -> CSSLogicalCounter:
        """Return a counter for this code deformed by a CNOT on zero-based qubit indices.

        The CNOT acts as Stim's ``CX control target``: it maps X on the control to X on the control
        and target, and Z on the target to Z on the control and target.

        Args:
            control: The control qubit.
            target: The target qubit, distinct from the control.

        Returns:
            A new counter.  This counter is not modified.

        Raises:
            TypeError: If a qubit is not an integer index.
            ValueError: If the qubits are not distinct, in-range indices.
        """
        return self._deformed(self._get_positions([control, target]), *local_cliffords.CNOT)

    def deformed_swel(
        self, qubit_0: int, qubit_1: int, qubit_2: int, qubit_3: int
    ) -> CSSLogicalCounter:
        """Return a counter for this code deformed by a four-qubit SWEL-preserving Clifford.

        The Clifford applies the same binary matrix, whose rows have weight three, to X and Z
        supports on the four targets.  It therefore maps self-dual codes to self-dual codes, and
        preserves the self-dual-with-equivalent-logicals (SWEL) property that
        :attr:`CSSCode.is_swel <qldpc.codes.common.CSSCode.is_swel>` tests.  It is valid for any CSS
        code.

        Args:
            qubit_0: The qubit of the first matrix row.
            qubit_1: The qubit of the second matrix row.
            qubit_2: The qubit of the third matrix row.
            qubit_3: The qubit of the fourth matrix row.

        Returns:
            A new counter.  This counter is not modified.

        Raises:
            TypeError: If a qubit is not an integer index.
            ValueError: If the qubits are not distinct, in-range indices.
        """
        positions = self._get_positions([qubit_0, qubit_1, qubit_2, qubit_3])
        return self._deformed(positions, *local_cliffords.SWEL)

    def _get_positions(self, targets: Sequence[int]) -> npt.NDArray[np.int64]:
        """Validate deformation targets."""
        try:
            positions = list(targets)
        except TypeError as error:
            raise TypeError(
                f"Clifford targets must be a collection of qubit indices (got {targets!r})"
            ) from error
        positions = [as_integer(index, "a Clifford target") for index in positions]
        if (
            not 1 <= len(positions) <= 64
            or any(not 0 <= index < self.num_qubits for index in positions)
            or len(set(positions)) != len(positions)
        ):
            raise ValueError(
                "Clifford targets must be 1 to 64 distinct qubit indices in"
                f" range({self.num_qubits}) (got {positions})"
            )
        return np.array(positions, dtype=np.int64)

    def _deformed(
        self,
        positions: npt.NDArray[np.int64],
        local_x: npt.NDArray[np.uint64],
        local_z: npt.NDArray[np.uint64],
    ) -> CSSLogicalCounter:
        """Apply validated, packed local matrices to every stored X-type and Z-type matrix.

        The sectors, with their quotient labels, follow the gate, and so do the kept basis families
        where they can (``brouwer_zimmermann.md#sec-deformed-counters``).  The checks lose their
        reduced row echelon form, which is recomputed only if needed.
        """
        counter = CSSLogicalCounter.__new__(CSSLogicalCounter)
        counter._num_qubits, counter._dimension = self._num_qubits, self._dimension
        counter._code, counter._canonical = None, None

        # A gate that acts identically on X and Z keeps a self-dual code self-dual.
        shared = self._self_dual and (local_x is local_z or np.array_equal(local_x, local_z))
        counter._self_dual = shared
        counter._gauge_x = local_cliffords.apply_local(self._gauge_x, positions, local_x)
        counter._gauge_z = (
            counter._gauge_x
            if shared
            else local_cliffords.apply_local(self._gauge_z, positions, local_z)
        )
        # Stabilizer codes share their gauge and stabilizer arrays.
        counter._stabilizers_x = (
            counter._gauge_x
            if self._stabilizers_x is self._gauge_x
            else local_cliffords.apply_local(self._stabilizers_x, positions, local_x)
        )
        if self._stabilizers_z is self._gauge_z:
            counter._stabilizers_z = counter._gauge_z
        elif shared:
            counter._stabilizers_z = counter._stabilizers_x
        else:
            counter._stabilizers_z = local_cliffords.apply_local(
                self._stabilizers_z, positions, local_z
            )

        # Transform the kept work where the gate allows it, and drop the rest, such as the distances
        # and weight distributions, which a gate can change.
        counter._forget_kept_work()
        if self._sectors is not None:
            (basis_x, labels_x), (basis_z, labels_z) = self._sectors
            sector_x = (local_cliffords.apply_local(basis_x, positions, local_x), labels_x)
            sector_z = (
                sector_x
                if shared
                else (local_cliffords.apply_local(basis_z, positions, local_z), labels_z)
            )
            counter._sectors = (sector_x, sector_z)

            # A family that cannot follow the gate is built again when its sector is next counted.
            # A self-dual code keeps one family, for both of its sectors.
            for (
                source,
                random_column_orders,
            ), basis_family in self._disjoint_basis_families.items():
                for index in (0, 1) if self._self_dual else (source,):
                    if shared and index == 1:
                        continue
                    moved = scan.transport_basis_family(
                        basis_family,
                        positions,
                        local_x if index == 0 else local_z,
                        counter._sectors[index][0],
                    )
                    if moved is not None:
                        counter._disjoint_basis_families[index, random_column_orders] = moved
        return counter

    def _forget_kept_work(self) -> None:
        """Drop the work that is done on demand and kept for later counts."""
        self._distances: dict[_CountDistanceMethod, int] = {}
        self._sectors: tuple[_Sector, _Sector] | None = None
        # Disjoint basis families, by sector and number of column orders.
        self._disjoint_basis_families: dict[tuple[int, int], basis_families.BasisFamily] = {}
        self._enumerators: macwilliams.CheckEnumerators | None = None

    def _validate_macwilliams_request(self, count_pauli: bool) -> None:
        """Reject codes and requests that the MacWilliams method does not support.

        A code is a subsystem code exactly when its X stabilizers span fewer dimensions than its X
        gauge operators.
        """
        if len(self._stabilizers_x) < len(self._gauge_x):
            raise ValueError(
                "The MacWilliams method does not support subsystem codes; use"
                " 'brouwer_zimmermann' or 'brute_force'"
            )
        if count_pauli and not self.is_self_dual:
            raise ValueError(
                "The MacWilliams method counts full Pauli operators only for self-dual codes;"
                " use 'brouwer_zimmermann' or 'brute_force'"
            )

    def _count_with_macwilliams(
        self,
        weight: int | None,
        *,
        count_pauli: bool,
        reject_lighter: bool,
        shared_walk_rank: int,
        chunk_size: int,
    ) -> CSSLogicalCounts:
        """Count logical operators by the weight distributions of the checks of a stabilizer code.

        ``problems.md#sec-macwilliams`` derives the counts.  The checks of a self-dual code may
        share one distribution, even if a deformation gave them different bases, since equal spaces
        have equal distributions.
        """
        # Walk the check spaces once per counter.
        if self._enumerators is None:
            rank = len(self._gauge_x)
            # A full Pauli count has already been validated as self-dual.
            share = (
                count_pauli
                or self._self_dual
                or (rank == len(self._gauge_z) >= shared_walk_rank and self.is_self_dual)
            )
            self._enumerators = macwilliams.CheckEnumerators(
                self._gauge_x, self._gauge_x if share else self._gauge_z, chunk_size
            )
        enumerators = self._enumerators

        # Find the distance, or make sure that no nontrivial logical is lighter than the weight.
        if weight is None:
            target = next(
                candidate
                for candidate in range(1, self.num_qubits + 1)
                if any(enumerators.count_logical_ops(candidate))
            )
        else:
            target = int(weight)
            if reject_lighter and any(
                any(enumerators.count_logical_ops(lighter)) for lighter in range(1, target)
            ):
                raise _get_above_distance_error(target)

        count_x, count_z = enumerators.count_logical_ops(target)
        return CSSLogicalCounts(target, count_x, count_z, 3 * count_x if count_pauli else None)

    def _count_by_scan(
        self,
        weight: int | None,
        method: _CountDistanceMethod,
        *,
        count_pauli: bool,
        reject_lighter: bool,
        tuning: SearchTuning,
    ) -> CSSLogicalCounts:
        """Count logical operators by scanning the sectors, by Brouwer-Zimmermann or brute force.

        Brute force scans the whole basis of a sector, and the Brouwer-Zimmermann method scans
        basis families (``brouwer_zimmermann.md#sec-counting``).  Without a weight, the count is at
        the distance, which a search by the same method finds.
        """
        sector_x, sector_z = self._get_sectors()
        # The distance search and the scans start from the disjoint basis families of this counter.
        get_disjoint_basis_families = [
            functools.partial(
                self._get_disjoint_basis_family, index, tuning.disjoint_random_column_orders
            )
            for index in range(2)
        ]
        target = self._get_weight_to_count(weight, method, get_disjoint_basis_families, tuning)

        # Unless the counter knows its code to be self-dual, full Pauli counts need the rank of the
        # checks restricted to the support of each counted word, or to its complement
        # (``brouwer_zimmermann.md#sec-pauli-counts``).
        count_masked_ranks = count_pauli and not self._self_dual
        no_rows = self._gauge_x[:0]

        # Scan each sector, or only the X sector of a self-dual code.
        counts_x = scan.count_words(
            *sector_x,
            target,
            pack_bits(self._stabilizers_x if count_masked_ranks else no_rows),
            brute_force=method == "brute_force",
            complement=False,
            max_exponent=target if count_masked_ranks else 0,
            reject_lighter=reject_lighter,
            get_disjoint_basis_family=get_disjoint_basis_families[0],
            tuning=tuning,
        )
        if counts_x is None:
            raise _get_above_distance_error(target)
        counts_z: npt.NDArray[np.int64] | None
        if self._self_dual:
            counts_z = counts_x
        else:
            counts_z = scan.count_words(
                *sector_z,
                target,
                pack_bits(self._gauge_x if count_masked_ranks else no_rows),
                brute_force=method == "brute_force",
                complement=True,
                max_exponent=len(self._gauge_x) if count_masked_ranks else 0,
                reject_lighter=reject_lighter,
                get_disjoint_basis_family=get_disjoint_basis_families[1],
                tuning=tuning,
            )
        if counts_z is None:
            raise _get_above_distance_error(target)

        # Sum the histograms, and derive the full Pauli count.
        count_x, count_z = int(counts_x.sum()), int(counts_z.sum())
        num_pauli = None
        if count_pauli and self._self_dual:
            num_pauli = 3 * count_x
        elif count_pauli:
            num_pauli = sum(
                int(count) << exponent
                for counts in (counts_x, counts_z)
                for exponent, count in enumerate(counts)
            )
        return CSSLogicalCounts(target, count_x, count_z, num_pauli)

    def _get_weight_to_count(
        self,
        weight: int | None,
        method: _CountDistanceMethod,
        get_disjoint_basis_families: Sequence[Callable[[], basis_families.BasisFamily]],
        tuning: SearchTuning,
    ) -> int:
        """The weight that a scan counts: the given weight, or else the distance by the method.

        Each search method remembers its own distance, so that brute force stays an independent
        reference for the Brouwer-Zimmermann search.
        """
        if weight is not None:
            return int(weight)
        if method not in self._distances:
            # The two sectors of a self-dual code are the same, so one of them suffices.
            sector_x, sector_z = self._get_sectors()
            sectors = [sector_x] if self._self_dual else [sector_x, sector_z]
            self._distances[method] = _get_distance(
                sectors, method, get_disjoint_basis_families, tuning
            )
        return self._distances[method]

    def _get_sectors(self) -> tuple[_Sector, _Sector]:
        """The X and Z sectors: normalizer bases whose first rows span the gauge operators."""
        if self._sectors is None:
            sector_x = get_nested_code_basis(get_kernel(self._stabilizers_z), self._gauge_x)
            sector_z = (
                sector_x
                if self._self_dual
                else get_nested_code_basis(get_kernel(self._stabilizers_x), self._gauge_z)
            )
            self._sectors = (sector_x, sector_z)
        return self._sectors

    def _get_disjoint_basis_family(
        self, index: int, random_column_orders: int
    ) -> basis_families.BasisFamily:
        """The disjoint basis family of a sector, which is the first stage of its basis families.

        It does not depend on the counted weight, so it is built once for each
        ``random_column_orders``, which a count takes from its tuning.
        """
        key = (index, random_column_orders)
        if key not in self._disjoint_basis_families:
            self._disjoint_basis_families[key] = basis_families.get_disjoint_family(
                *self._get_sectors()[index], random_column_orders=random_column_orders
            )
        return self._disjoint_basis_families[key]

    def _get_canonical_checks(self) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """The checks in reduced row echelon form, which deformation does not preserve."""
        if self._canonical is None:
            self._canonical = (
                get_independent_rows(self._gauge_x),
                get_independent_rows(self._gauge_z),
            )
        return self._canonical


def count_logical_ops_css(
    checks_x: npt.ArrayLike,
    checks_z: npt.ArrayLike,
    weight: SupportsIndex | None = None,
    *,
    method: LogicalCountMethod = "auto",
    count_pauli: bool = False,
    within_distance: bool = False,
) -> CSSLogicalCounts:
    """Count the nontrivial logical operators of a given weight in a binary CSS code.

    This is shorthand for ``CSSLogicalCounter(checks_x, checks_z).count_logical_ops(...)``; see
    :class:`CSSLogicalCounter` and :meth:`CSSLogicalCounter.count_logical_ops` for the arguments and
    conventions.

    Returns:
        The counted weight and the counts.

    Raises:
        TypeError: If the checks are not valid for :class:`CSSLogicalCounter`, or if the weight is
            not an integer, or is a bool.
        ValueError: If the checks are not valid for :class:`CSSLogicalCounter`, or for invalid
            arguments as described in :meth:`CSSLogicalCounter.count_logical_ops`.
    """
    return CSSLogicalCounter(checks_x, checks_z).count_logical_ops(
        weight,
        method=method,
        count_pauli=count_pauli,
        within_distance=within_distance,
    )


def compile_search_setup() -> None:
    """Compile the code that sets up Brouwer-Zimmermann searches and drives counts.

    Numba compiles the inner loops of exact searches when they are first used, and caches them on
    disk.  This function also compiles two parts that otherwise run as plain Python: the loop that
    drives the scan of a count, and the code that sets up distance searches, coset searches, and
    counts by the Brouwer-Zimmermann method.  It changes no result, and does not affect the
    MacWilliams and connected-cluster methods.

    Call it once, at the start of a program that makes very many counts of similar codes, such as a
    search over many deformed codes.  The compiled code is cached on disk with the inner loops (see
    ``help(qldpc)``), so a later process that calls this function loads it rather than compiling it
    again, unless qLDPC's source files have changed.  This function switches to the compiled code in
    the process that calls it, and in processes forked from it afterwards.  A pool that spawns its
    workers needs a call in each worker.  The first compilation takes long, so it does not pay off
    for a few counts.  Counters may be created before or after the call.
    """
    set_on_request_functions_compiled(True)
    try:
        _warm_up_compiled_functions()
    except BaseException:
        # Do not leave a process that was refused, or interrupted, partly compiled.
        set_on_request_functions_compiled(False)
        raise


def _get_logical_count_method(method: LogicalCountMethod) -> _ChosenLogicalCountMethod:
    """Validate a logical-count method, and return the method that the count runs.

    ``"auto"`` takes the Brouwer-Zimmermann method.
    """
    validate_method(method, LogicalCountMethod, "logical-count")
    return "brouwer_zimmermann" if method == "auto" else method


def _get_above_distance_error(weight: int) -> ValueError:
    """The error for counts that the distance makes unsupported."""
    return ValueError(
        "Counts above the distance are not supported here: the distance is less than"
        f" weight {weight}"
    )


def _warm_up_compiled_functions() -> None:
    """Compile the compiled-on-request functions by running them on a small code.

    Later calls of these functions compile them again only for arguments of other types, such as
    arrays in Fortran order.
    """
    # The X and Z checks of the Steane code are those of the [7, 4] Hamming code, whose column j
    # holds the binary digits of j + 1.
    hamming = np.array(
        [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8
    )
    counter = CSSLogicalCounter(hamming, hamming)
    counter.count_logical_ops(method="brouwer_zimmermann")
    counter.deformed_cnot(0, 1).count_logical_ops(method="brouwer_zimmermann")

    # The distance search of so small a code ends before some of its stages, so call them here.
    # These calls only compile, so any upper bound serves, and the default tuning keeps them
    # independent of the active one.
    basis, labels = counter._get_sectors()[0]
    upper_bound = 4
    basis_family = basis_families.prune_family(
        basis_families.get_disjoint_family(
            basis, labels, random_column_orders=DEFAULT_TUNING.disjoint_random_column_orders
        ),
        upper_bound,
    )
    basis_families.get_overlapping_family(
        basis,
        labels,
        basis_family,
        upper_bound,
        basis_families.get_overlapping_family_policy(DEFAULT_TUNING, len(basis)),
    )


####################################################################################################
# distances of the sectors


def _get_distance(
    sectors: Sequence[_Sector],
    method: _CountDistanceMethod,
    get_disjoint_basis_families: Sequence[Callable[[], basis_families.BasisFamily]],
    tuning: SearchTuning,
) -> int:
    """Minimum weight of a nontrivial word in any of the given sectors.

    ``get_disjoint_basis_families`` holds, for each sector, a function that returns the disjoint
    basis family from which the Brouwer-Zimmermann search starts.
    """
    if method == "brute_force":
        return min(
            get_nested_distance_brute_force(
                basis,
                labels,
                cutoff=0,
                batch_exponent=tuning.enumeration_batch_exponent,
                symplectic=False,
            )
            for basis, labels in sectors
        )
    return get_distance_brouwer_zimmermann(
        sectors,
        cutoff=0,
        get_disjoint_basis_families=get_disjoint_basis_families[: len(sectors)],
        tuning=tuning,
    )
