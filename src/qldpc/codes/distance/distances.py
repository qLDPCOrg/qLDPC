# SPDX-License-Identifier: Apache-2.0

"""Exact binary distances of codes given by plain arrays, and the methods that compute them."""

from __future__ import annotations

import enum
import functools
import math
from collections.abc import Callable, Sequence
from typing import Literal, SupportsIndex

import numpy as np
import numpy.typing as npt

from qldpc._binary import get_independent_rows, get_kernel, multiply_binary
from qldpc.objects import PAULIS_XZ, Pauli, PauliXZ, PauliXZLike

from ._auto import BrouwerZimmermannProblem, is_cheap_to_enumerate, search_by_cost
from ._brouwer_zimmermann.distance import get_distance_brouwer_zimmermann
from ._brute_force import get_nested_distance_brute_force
from ._code_matrices import (
    as_binary_matrix,
    as_binary_matrix_pair,
    as_integer,
    get_css_stabilizers,
    get_nested_code_basis,
    get_pauli_stabilizers,
    swap_pauli_halves,
    symplectic_to_hamming,
)
from ._connected_cluster.search import get_distance_connected_cluster
from ._connected_cluster.sparse_checks import get_row_weights, get_sparser_rows
from ._method_names import validate_method
from ._sector_maps import get_sector_map
from ._tuning import SearchTuning, get_tuning

DistanceMethod = Literal["auto", "brouwer_zimmermann", "connected_cluster", "brute_force"]
"""The methods of exact distance searches.

- ``"auto"`` (the default of distance searches): a choice of the methods below, made for each
  search, which aims to avoid a method that is very slow on the search, rather than to find the
  fastest.  It takes ``"brute_force"`` if that is cheap.  Otherwise, a search of binary words that
  excludes no nonzero word, as for a classical code, takes ``"brouwer_zimmermann"``.  Any other
  search, as for a quantum code or a circuit, runs ``"connected_cluster"``, and switches to
  ``"brouwer_zimmermann"`` if that is predicted to cost less.  A short ``"brouwer_zimmermann"``
  probe may give the result first, or cap the connected-cluster search (:guide:`Choosing a method
  <codes/distance/problems.md#sec-choosing-a-method>` in ``problems.md`` of the distance
  package).  Functions that take generators choose between ``"brute_force"`` and
  ``"brouwer_zimmermann"``.  Which method ``"auto"`` takes can depend on the tuning (see
  :doc:`/exact_search_tuning`) and on the version of qLDPC.  Every method gives the same result,
  unless the search exits early at a ``cutoff`` (see :func:`get_distance_from_generators`).
- ``"brouwer_zimmermann"``: the :guide:`Brouwer-Zimmermann algorithm
  <codes/distance/brouwer_zimmermann.md>`,
  which enumerates words of increasing weight in several information sets, and stops once a lower
  bound that the sets prove meets the lightest word found.
- ``"connected_cluster"``: the :guide:`connected-cluster algorithm
  <codes/distance/connected_cluster.md>` of Dumer, Kovalev, and Pryadko (`arXiv:1611.07164
  <https://arxiv.org/abs/1611.07164>`_), with the branch and bound of Okada and Kasai
  (`arXiv:2607.14091 <https://arxiv.org/abs/2607.14091>`_).  It searches the words whose supports
  the parity checks of a code connect, so it can be fast only if the checks are sparse, and
  functions that take generators reject it.  On quantum LDPC codes it is often much faster than
  ``"brouwer_zimmermann"``, but it can be much slower on some of them, and on classical LDPC codes
  whose checks are only moderately sparse.  For a subsystem code, :func:`get_distance_css` and
  :func:`get_distance_pauli` search sparser generators of the stabilizers that they derive; a caller
  who knows sparse ones can pass them to :func:`get_distance_from_checks`.
- ``"brute_force"``: the enumeration of every word, for small codes and tests.  It is also fastest
  for classical codes of low dimension whose distance is a large fraction of their length, on which
  the time and setup memory of ``"brouwer_zimmermann"`` can grow with the square of the length.

Searches of coset leaders take a :data:`~qldpc.codes.distance.CosetMethod`, and counts of logical
operators a :data:`~qldpc.codes.distance.LogicalCountMethod`.  :doc:`/exact_search_tuning` says how
to make costly searches faster.
"""


class NoDistance(float, enum.ReprEnum):
    """The distance of an object with no nontrivial logical operator to minimize over.

    A code that encodes nothing, or a circuit with no fault that flips a logical observable without
    flipping a detector, has no distance, and qLDPC then returns ``NO_DISTANCE``, the only member
    of this enum.  It behaves as a float ``nan``:

    - It prints as ``nan``, also in the representation of a tuple.
    - It equals nothing, not even itself, and ordering comparisons with it are False.
    - Arithmetic with it gives ``nan``, and NumPy and pandas treat it as missing.

    Test for it with ``distance is NO_DISTANCE``, or with ``math.isnan(distance)``, which also
    catches ``nan`` from arithmetic.  Results that can be ``NO_DISTANCE`` are annotated
    ``int | Literal[NoDistance.NAN]``, which type checkers narrow to ``int`` once
    ``distance is NO_DISTANCE`` is ruled out.
    """

    NAN = math.nan

    def __repr__(self) -> str:
        return float.__repr__(self)

    @classmethod
    def _missing_(cls, value: object) -> NoDistance | None:
        # Pickling and copying look the member up by its value, which differs from itself.
        return cls.NAN if isinstance(value, float) and math.isnan(value) else None


NO_DISTANCE = NoDistance.NAN
"""The distance returned for an object without one, the only member of :class:`NoDistance`.

It behaves as a float ``nan``.  Test for it with ``distance is NO_DISTANCE``.
"""

####################################################################################################
# exact binary distances


def get_distance_from_generators(
    generators: npt.ArrayLike,
    excluded: npt.ArrayLike | None = None,
    *,
    symplectic: bool = False,
    cutoff: int = 1,
    method: DistanceMethod = "auto",
    max_weight: SupportsIndex | None = None,
    automorphisms: npt.ArrayLike | Callable[[], npt.ArrayLike | None] | None = None,
) -> int | Literal[NoDistance.NAN]:
    """The minimum weight of a nontrivial word in the row space of ``generators`` and ``excluded``.

    The words are the sums of rows of ``generators`` and ``excluded``, and a word is trivial if it
    is a sum of rows of ``excluded`` alone.  Rows may be redundant.

    For a classical code, pass its generator matrix to get its distance.  For a quantum code, pass
    its logical operators, and exclude its stabilizers.  For a subsystem code, excluding its gauge
    generators, such as the rows of the ``matrix`` of a :class:`~qldpc.codes.QuditCode`, gives its
    distance, which is dressed.  With bare logical operators as generators, such as those of
    :meth:`~qldpc.codes.common.QuditCode.get_logical_ops`, excluding only the stabilizers gives the
    bare distance instead (:func:`get_distance_from_checks` defines both).

    Args:
        generators: A binary matrix whose rows, together with those of ``excluded``, span the words.
        excluded: A binary matrix with as many columns, whose rows span the trivial words.  By
            default, only the zero word is trivial.  If either matrix is an empty list or has shape
            ``(0, 0)``, it takes the width of the other.
        symplectic: If False (the default), each row is a binary word, which weighs its number of
            nonzero entries.  If True, each row is a Pauli string on ``n`` qubits, whose ``2 n``
            entries are the supports of its X part and then of its Z part, and which weighs the
            number of qubits on which it acts nontrivially.
        cutoff: Exit early once a nontrivial word of weight at most ``cutoff`` is found (see
            "Returns").
        method: ``"auto"`` (the default), ``"brouwer_zimmermann"``, or ``"brute_force"`` (see
            :data:`DistanceMethod`).  Here ``"auto"`` chooses between ``"brute_force"`` and
            ``"brouwer_zimmermann"``.
            ``"connected_cluster"`` needs parity checks: use :func:`get_distance_from_checks`.
        max_weight: If given, a nonnegative integer limit on the weights to search (see "Returns").
            The search stops once it proves that every nontrivial word is heavier than the limit,
            which can be much faster than finding a large distance exactly.  The limit caps
            ``cutoff``, so that an early exit still returns the weight of a word within the limit.
            Pass ``cutoff=max_weight`` as well to stop at the first such word.
        automorphisms: Permutations of the bits, or of the qubits if ``symplectic`` is True, that
            map the row space of ``excluded``, and that of both matrices together, onto themselves.
            Pass an array whose row ``p`` maps bit or qubit ``j`` to ``p[j]``, or a function that
            returns such an array or None.  A search asks for them only once it predicts enough work
            that they could help (see "Routes and the names that control them" in
            :doc:`/exact_search_tuning`), and calls a function at most once.  The Brouwer-Zimmermann
            method then verifies that they are automorphisms, and uses them to search fewer
            information sets.  The brute-force method ignores them.

    Returns:
        The minimum weight of a nontrivial word.  Once the lightest nontrivial word found weighs at
        most ``cutoff``, the search stops early and returns its weight, an upper bound on the
        distance in ``[distance, cutoff]``.  Which such word it finds can depend on the method, the
        tuning, and, for a Brouwer-Zimmermann search on several threads, the timing of the threads.
        With the default ``cutoff=1``, the result is always exact, since a nontrivial word weighs at
        least one; pass ``cutoff=0`` to make that explicit.  If ``max_weight`` is given, the result
        is the smaller of this value and ``max_weight + 1``, so ``max_weight + 1`` means that every
        nontrivial word is heavier than ``max_weight``.  Inputs without nontrivial words give
        ``NO_DISTANCE`` (see :class:`NoDistance`), whatever ``cutoff`` and ``max_weight`` are.

    Raises:
        TypeError: If ``cutoff`` or ``max_weight`` is not an integer, or is a bool, or if
            ``generators`` or ``excluded`` is not array-like, as when a code is given instead of a
            matrix.
        ValueError: If the method is unknown or is ``"connected_cluster"``, if ``max_weight`` is
            negative, if the matrices are not binary matrices with the same number of columns, if
            neither has a width (``generators`` is an empty list, and ``excluded`` is one too or is
            not given), if ``symplectic`` is True and the number of columns is odd, if
            ``automorphisms`` are not permutations of the bits or qubits, or if a search finds that
            one of them is not an automorphism.
    """
    method = _reject_connected_cluster(_validate_distance_method(method))
    cutoff, upper_bound = _get_weight_limit(cutoff, max_weight)
    generator_matrix, excluded_matrix = _as_matrix_and_excluded(generators, excluded, "generators")
    num_variables = _get_num_variables(generator_matrix.shape[1], symplectic)
    return _search(
        [(generator_matrix, excluded_matrix)],
        from_generators=True,
        symplectic=symplectic,
        cutoff=cutoff,
        upper_bound=upper_bound,
        method=method,
        get_automorphisms=_get_automorphism_getter(automorphisms, num_variables),
        tuning=get_tuning(),
    )


def get_distance_from_checks(
    checks: npt.ArrayLike,
    excluded: npt.ArrayLike | None = None,
    *,
    symplectic: bool = False,
    cutoff: int = 1,
    method: DistanceMethod = "auto",
    max_weight: SupportsIndex | None = None,
    automorphisms: npt.ArrayLike | Callable[[], npt.ArrayLike | None] | None = None,
) -> int | Literal[NoDistance.NAN]:
    """The minimum weight of a nontrivial word that satisfies the checks.

    A binary word satisfies a check if their dot product is zero modulo two, and a Pauli string
    satisfies a check if they commute.  A word is trivial if it is in the row space of ``excluded``.
    For a classical code, pass its parity check matrix to get its distance.  For the X logical
    operators of a CSS stabilizer code, pass its Z checks, and exclude its X checks.  Checks may be
    redundant, which can speed up the connected-cluster method.

    The distance of a subsystem code is dressed: its logical operators may be multiplied by gauge
    operators.  This function finds it with the stabilizers as the checks and the gauge generators
    as ``excluded``, and :func:`get_distance_css` and :func:`get_distance_pauli` find it from the
    gauge generators.  With these roles exchanged, this function finds the bare distance instead:
    the minimum weight of a nontrivial logical operator that commutes with every gauge operator.
    For a stabilizer code, both are its distance.  The bare distance of a binary quantum code
    ``code``, whose ``matrix`` holds its gauge generators, is::

        get_distance_from_checks(code.matrix, code.get_stabilizer_ops(), symplectic=True)

    For a CSS code, two smaller classical searches give it too.  The bare X-distance is::

        get_distance_from_checks(code.matrix_z, code.get_stabilizer_ops(Pauli.X))

    The bare Z-distance exchanges X and Z, and the bare distance is the smaller of the two.

    Excluding nothing, or only some stabilizers, counts stabilizers as logical operators.  For a
    subsystem code, passing stabilizers as both the checks and ``excluded``, such as Z-type
    stabilizers as checks and X-type ones excluded, counts gauge operators that are not stabilizers
    as logical operators.

    Args:
        checks: A binary matrix whose rows are the checks.
        excluded: A binary matrix with as many columns, whose rows satisfy the checks and span the
            trivial words.  By default, only the zero word is trivial.  It is required if
            ``symplectic`` is True, since the stabilizers of a quantum code satisfy its checks but
            are trivial.  If either matrix is an empty list or has shape ``(0, 0)``, it takes the
            width of the other.
        symplectic: Whether each row is a Pauli string rather than a binary word (see
            :func:`get_distance_from_generators`).
        cutoff: Exit early once a nontrivial word of weight at most ``cutoff`` is found (see
            :func:`get_distance_from_generators`).
        method: ``"auto"`` (the default), ``"brouwer_zimmermann"``, ``"connected_cluster"``, or
            ``"brute_force"`` (see :data:`DistanceMethod`).
        max_weight: If given, a nonnegative integer limit on the weights to search (see
            :func:`get_distance_from_generators`).
        automorphisms: Permutations of the bits, or of the qubits if ``symplectic`` is True, that
            map the row space of ``checks``, and that of ``excluded``, onto themselves, given as for
            :func:`get_distance_from_generators`.  The Brouwer-Zimmermann and connected-cluster
            methods verify that they are automorphisms, and use them to search less.  The
            brute-force method ignores them.

    Returns:
        The minimum weight of a nontrivial word, or ``NO_DISTANCE`` if there is none, with the
        early exit at ``cutoff`` and the limit ``max_weight`` of
        :func:`get_distance_from_generators`.

    Raises:
        TypeError: If ``cutoff`` or ``max_weight`` is not an integer, or is a bool, or if
            ``checks`` or ``excluded`` is not array-like, as when a code is given instead of a
            matrix.
        ValueError: If the method is unknown, if ``max_weight`` is negative, if the matrices are not
            binary matrices with the same number of columns, if neither has a width (``checks`` is
            an empty list, and ``excluded`` is one too or is not given), if ``symplectic`` is True
            and the number of columns is odd or ``excluded`` is not given, if a row of ``excluded``
            does not satisfy the checks, if ``automorphisms`` are not permutations of the bits or
            qubits, or if a search finds that one of them is not an automorphism.
    """
    method = _validate_distance_method(method)
    cutoff, upper_bound = _get_weight_limit(cutoff, max_weight)
    check_matrix, excluded_matrix = _as_matrix_and_excluded(checks, excluded, "checks")
    num_variables = _get_num_variables(check_matrix.shape[1], symplectic)
    if symplectic and excluded is None:
        raise ValueError(
            "Symplectic checks need excluded rows, which satisfy the checks but are trivial.  For"
            " the distance of a stabilizer or subsystem code, use get_distance_pauli; for the bare"
            " distance of a subsystem code, pass its gauge generators as the checks and its"
            " stabilizers as excluded (see get_distance_from_checks)"
        )
    dot_checks = swap_pauli_halves(check_matrix) if symplectic else check_matrix
    if np.any(multiply_binary(excluded_matrix, dot_checks.T)):
        raise ValueError(
            "Every row of excluded must satisfy the checks.  For the distance of a subsystem code,"
            " which is dressed, use get_distance_css or get_distance_pauli; for its bare distance,"
            " pass its gauge generators as the checks and its stabilizers as excluded (see"
            " get_distance_from_checks)"
        )
    return _search(
        [(check_matrix, excluded_matrix)],
        symplectic=symplectic,
        cutoff=cutoff,
        upper_bound=upper_bound,
        method=method,
        get_automorphisms=_get_automorphism_getter(automorphisms, num_variables),
        tuning=get_tuning(),
    )


def get_distance_css(
    checks_x: npt.ArrayLike,
    checks_z: npt.ArrayLike,
    pauli: PauliXZLike | None = None,
    *,
    cutoff: int = 1,
    method: DistanceMethod = "auto",
    max_weight: SupportsIndex | None = None,
    automorphisms: npt.ArrayLike | Callable[[], npt.ArrayLike | None] | None = None,
) -> int | Literal[NoDistance.NAN]:
    """The distance of a binary CSS code, or of its X or Z logical operators, from its checks.

    The rows of ``checks_x`` are the supports of the X-type checks of the code, which detect Z
    errors, and the rows of ``checks_z`` are those of its Z-type checks.  If the checks commute,
    they generate the stabilizer group.  An X logical operator then has its support in the null
    space of ``checks_z``, and is trivial if its support is in the row space of ``checks_x``, and
    likewise for Z.  If the checks do not all commute, they generate the gauge group of a subsystem
    code.  An X logical operator then commutes with every Z-type stabilizer, and is trivial if it is
    an X-type gauge operator, so the result is the dressed distance (see
    :func:`get_distance_from_checks`, which also gives the bare distance).
    To ensure a stabilizer code, build ``CSSCode(checks_x, checks_z, is_subsystem_code=False)``,
    which raises an error if the checks do not commute.

    Args:
        checks_x: A binary matrix of the X-type checks, which may be redundant.
        checks_z: A binary matrix of the Z-type checks, with as many columns, which may be
            redundant.  If either matrix is an empty list or has shape ``(0, 0)``, it takes the
            width of the other.
        pauli: ``Pauli.X`` (or ``"X"``) for the X-distance, the minimum weight of a nontrivial X
            logical operator, or ``Pauli.Z`` (or ``"Z"``) for the Z-distance.  If None (the
            default), the result is the distance of the code, the smaller of the two, which the
            Brouwer-Zimmermann and connected-cluster methods find faster than two calls would.
        cutoff: Exit early once a nontrivial logical operator of weight at most ``cutoff`` is found
            (see :func:`get_distance_from_generators`).
        method: ``"auto"`` (the default), ``"brouwer_zimmermann"``, ``"connected_cluster"``, or
            ``"brute_force"`` (see :data:`DistanceMethod`, which also covers subsystem codes).
        max_weight: If given, a nonnegative integer limit on the weights to search (see
            :func:`get_distance_from_generators`).
        automorphisms: Permutations of the qubits that map the row space of ``checks_x``, and that
            of ``checks_z``, onto themselves, given as for :func:`get_distance_from_generators`.
            The Brouwer-Zimmermann and connected-cluster methods verify that they are automorphisms,
            and use them to search less.  The brute-force method ignores them.

    Returns:
        The minimum weight of a nontrivial logical operator of the requested types, with the early
        exit at ``cutoff`` and the limit ``max_weight`` of :func:`get_distance_from_generators`, or
        ``NO_DISTANCE`` for a code that encodes no qubits.

    Raises:
        TypeError: If ``cutoff`` or ``max_weight`` is not an integer, or is a bool, or if
            ``checks_x`` or ``checks_z`` is not array-like, as when a code is given instead of its
            checks.
        ValueError: If the method is unknown, if ``max_weight`` is negative, if the checks are not
            binary matrices with the same number of columns, if both are empty lists, which have no
            width, if ``pauli`` is not X, Z, or None, if ``automorphisms`` are not permutations of
            the qubits, or if a search finds that one of them is not an automorphism.
    """
    method = _validate_distance_method(method)
    cutoff, upper_bound = _get_weight_limit(cutoff, max_weight)
    gauge_x, gauge_z = as_binary_matrix_pair(checks_x, checks_z, ("checks_x", "checks_z"))
    paulis = PAULIS_XZ if pauli is None else [Pauli.coerce_xz(pauli)]
    get_automorphisms = _get_automorphism_getter(automorphisms, gauge_x.shape[1])
    return _search_css(
        gauge_x,
        gauge_z,
        paulis,
        cutoff=cutoff,
        upper_bound=upper_bound,
        method=method,
        get_automorphisms=get_automorphisms,
        tuning=get_tuning(),
    )


def get_distance_pauli(
    checks: npt.ArrayLike,
    *,
    cutoff: int = 1,
    method: DistanceMethod = "auto",
    max_weight: SupportsIndex | None = None,
    automorphisms: npt.ArrayLike | Callable[[], npt.ArrayLike | None] | None = None,
) -> int | Literal[NoDistance.NAN]:
    """The distance of a binary stabilizer or subsystem code, from its parity check matrix.

    Each row of ``checks`` is a Pauli string on ``n`` qubits, ``[P_x|P_z]`` with the supports
    ``P_x`` and ``P_z`` of its X and Z parts, as in :class:`~qldpc.codes.QuditCode`.  A Pauli string
    weighs the number of qubits on which it acts nontrivially.  If the rows commute, they generate
    the stabilizer group, and the distance is the minimum weight of a Pauli string that commutes
    with every row but is not a stabilizer.  Otherwise, they generate the gauge group of a subsystem
    code, whose stabilizers are the gauge operators that commute with every gauge operator, and the
    result is its dressed distance: the minimum weight of a Pauli string that commutes with every
    stabilizer but is not a gauge operator.  :func:`get_distance_from_checks` says how to find the
    bare distance instead.  To ensure a stabilizer code, build
    ``QuditCode(checks, is_subsystem_code=False)``, which raises an error if the rows do not
    commute.

    If X-type and Z-type operators generate the group that the rows generate, even if the rows mix
    X and Z, this function searches the code as :func:`get_distance_css` does, which is faster.

    Args:
        checks: A binary matrix whose rows represent Pauli strings, which may be redundant.
        cutoff: Exit early once a nontrivial logical operator of weight at most ``cutoff`` is found
            (see :func:`get_distance_from_generators`).
        method: ``"auto"`` (the default), ``"brouwer_zimmermann"``, ``"connected_cluster"``, or
            ``"brute_force"`` (see :data:`DistanceMethod`, which also covers subsystem codes).
        max_weight: If given, a nonnegative integer limit on the weights to search (see
            :func:`get_distance_from_generators`).
        automorphisms: Permutations of the qubits that map the row space of ``checks`` onto itself,
            given as for :func:`get_distance_from_generators`.  The Brouwer-Zimmermann and
            connected-cluster methods verify that they are automorphisms, and use them to search
            less.  The brute-force method ignores them.

    Returns:
        The minimum weight of a nontrivial logical operator, with the early exit at ``cutoff`` and
        the limit ``max_weight`` of :func:`get_distance_from_generators`, or ``NO_DISTANCE`` for a
        code that encodes no qubits.

    Raises:
        TypeError: If ``cutoff`` or ``max_weight`` is not an integer, or is a bool, or if
            ``checks`` is not array-like, as when a code is given instead of its checks.
        ValueError: If the method is unknown, if ``max_weight`` is negative, if the checks are not a
            binary matrix with an even number of columns, if they are an empty list, which has no
            width, if ``automorphisms`` are not permutations of the qubits, or if a search finds
            that one of them is not an automorphism.
    """
    method = _validate_distance_method(method)
    cutoff, upper_bound = _get_weight_limit(cutoff, max_weight)
    gauge = as_binary_matrix(checks, "checks")
    num_qubits = _get_num_variables(gauge.shape[1], symplectic=True)
    get_automorphisms = _get_automorphism_getter(automorphisms, num_qubits)
    tuning = get_tuning()

    # Each row is the product of its X part, a row of gauge_x, and its Z part, a row of gauge_z.
    # The group of all of these parts holds the group of the rows, and has rank rank(gauge_x) +
    # rank(gauge_z).  The rows generate a CSS group exactly if they generate the group of the parts,
    # so exactly if their rank is that sum.  Then search the CSS code of the parts, whose two
    # sectors of n bits are much cheaper to search than one of 2n bits.
    gauge_x, gauge_z = gauge[:, :num_qubits], gauge[:, num_qubits:]
    rank = len(get_independent_rows(gauge))
    if rank == len(get_independent_rows(gauge_x)) + len(get_independent_rows(gauge_z)):
        return _search_css(
            gauge_x,
            gauge_z,
            PAULIS_XZ,
            cutoff=cutoff,
            upper_bound=upper_bound,
            method=method,
            get_automorphisms=get_automorphisms,
            tuning=tuning,
        )

    stabilizers = get_pauli_stabilizers(gauge)

    # For a subsystem code, a connected-cluster search takes sparser checks that span the derived
    # stabilizers, joined by the gauge generators that are stabilizers
    # (``connected_cluster.md#sec-sparser-stabilizers``).  get_pauli_stabilizers returns gauge
    # itself for a stabilizer code.  The code has one sector, so the count of sectors to search
    # needs no slicing.
    def get_cluster_sectors(
        count: int,
    ) -> list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]]:
        overlaps = multiply_binary(gauge, swap_pauli_halves(gauge).T)
        kept_stabilizers = gauge[~np.any(overlaps, axis=1)]
        cluster_checks = _get_sparser_stabilizers(
            stabilizers, kept_stabilizers, symplectic=True, tuning=tuning
        )
        return [(cluster_checks, gauge)]

    return _search(
        [(stabilizers, gauge)],
        symplectic=True,
        cutoff=cutoff,
        upper_bound=upper_bound,
        method=method,
        get_automorphisms=get_automorphisms,
        tuning=tuning,
        get_cluster_sectors=None if stabilizers is gauge else get_cluster_sectors,
    )


def _search_css(
    gauge_x: npt.NDArray[np.uint8],
    gauge_z: npt.NDArray[np.uint8],
    paulis: list[PauliXZ],
    *,
    cutoff: int,
    upper_bound: int | None,
    method: DistanceMethod,
    get_automorphisms: Callable[[], npt.NDArray[np.int_] | None] | None,
    tuning: SearchTuning,
) -> int | Literal[NoDistance.NAN]:
    """Search the requested sectors of a CSS code, given its X-type and Z-type gauge generators.

    The arguments are those of ``get_distance_css``, validated, but ``upper_bound`` is
    ``max_weight + 1`` or None (see ``_get_weight_limit``), ``get_automorphisms`` comes from
    ``_get_automorphism_getter``, and ``tuning`` is the tuning that the search reads when it starts.
    """
    # Each sector takes the stabilizers of the other type as checks, and excludes the gauge
    # generators of its own type (connected_cluster.md#sec-problem).  get_css_stabilizers returns
    # gauge_x and gauge_z themselves unless the code is a subsystem code.
    stabilizers_x, stabilizers_z = get_css_stabilizers(gauge_x, gauge_z)
    subsystem = stabilizers_x is not gauge_x
    sector_of_type = {Pauli.X: (stabilizers_z, gauge_x), Pauli.Z: (stabilizers_x, gauge_z)}
    sectors = [sector_of_type[sector_pauli] for sector_pauli in paulis]

    # A qubit permutation that maps the X sector onto the Z sector leaves only the X sector to
    # search (``problems.md#sec-one-sector``).
    def has_sector_map() -> bool:
        basis_x = get_independent_rows(gauge_x)
        return get_sector_map(gauge_x, gauge_z, basis_x) is not None

    return _search(
        sectors,
        symplectic=False,
        cutoff=cutoff,
        upper_bound=upper_bound,
        method=method,
        get_automorphisms=get_automorphisms,
        tuning=tuning,
        get_cluster_sectors=lambda count: _get_css_cluster_sectors(
            gauge_x, gauge_z, paulis[:count], sectors[:count], subsystem, tuning
        ),
        has_sector_map=has_sector_map if len(sectors) == 2 and tuning.sector_maps else None,
    )


def _search(
    sectors: Sequence[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]],
    *,
    symplectic: bool,
    cutoff: int,
    upper_bound: int | None,
    method: DistanceMethod,
    get_automorphisms: Callable[[], npt.NDArray[np.int_] | None] | None,
    tuning: SearchTuning,
    from_generators: bool = False,
    get_cluster_sectors: Callable[[int], list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]]]
    | None = None,
    has_sector_map: Callable[[], bool] | None = None,
) -> int | Literal[NoDistance.NAN]:
    """Search the nontrivial words of the sectors of a code, and return their least weight.

    Each sector is a pair ``(checks, excluded)``.  Its words satisfy the checks, and are trivial if
    they are in the row space of ``excluded``, whose rows satisfy the checks.  The sectors are those
    of one code, so either all of them or none have nontrivial words.

    If ``from_generators`` is True, the only sector is a pair ``(generators, excluded)`` instead.
    Its words are the sums of rows of both matrices, and ``method`` is not ``"connected_cluster"``.

    ``get_cluster_sectors(count)`` returns the first ``count`` sectors with the checks that a
    connected-cluster search takes.  By default, a connected-cluster search takes the sectors
    themselves.

    ``has_sector_map``, if given, tells whether a qubit permutation maps the first of two sectors
    onto the second.  Then only the first is searched.

    ``symplectic`` is as for ``get_distance_from_checks``, and the other arguments are as for
    ``_search_css``.  For ``method="auto"``, this chooses the method of each search
    (``problems.md#sec-choosing-a-method``).
    """
    width = sectors[0][1].shape[1]

    # Return NO_DISTANCE if the first sector has no nontrivial word.  The nontrivial words of the
    # sectors of one code, modulo trivial ones, span spaces of one dimension (the number of logical
    # qubits of a CSS code), so the first sector shows whether any has one.  A connected-cluster
    # search builds no nested basis.  The words that satisfy the checks span a space of dimension
    # width - rank(checks), which holds the row space of the excluded rows, so equal dimensions
    # leave no nontrivial word.
    first_basis = None
    if method == "connected_cluster":
        checks, excluded = sectors[0]
        if width - len(get_independent_rows(checks)) == len(get_independent_rows(excluded)):
            return NO_DISTANCE
    else:
        first_basis = _get_sector_basis(
            sectors[0], from_generators=from_generators, symplectic=symplectic
        )
        if first_basis is None:
            return NO_DISTANCE

    # "auto" enumerates the words if that is cheap.  The basis of the first sector is built, and the
    # others are measured by rank, since a sector map may leave them unsearched.
    if method == "auto":
        assert first_basis is not None
        dimensions = [len(first_basis[0])]
        dimensions += [width - len(get_independent_rows(checks)) for checks, _ in sectors[1:]]
        if is_cheap_to_enumerate(dimensions, width, tuning):
            method = "brute_force"

    # Search only the first sector if a qubit permutation maps it onto the second, except by brute
    # force (``problems.md#sec-one-sector``).  The later steps build bases and checks only for the
    # sectors left here.
    if method != "brute_force" and has_sector_map is not None and has_sector_map():
        sectors = sectors[:1]

    # If "auto" did not take brute force, it takes the Brouwer-Zimmermann method or searches by
    # cost, by the rule of DistanceMethod.  A search by cost starts as a connected-cluster search.
    by_cost = False
    if method == "auto":
        by_cost = not from_generators and (
            symplectic or any(np.any(excluded) for _, excluded in sectors)
        )
        method = "connected_cluster" if by_cost else "brouwer_zimmermann"

    # Brute force, the Brouwer-Zimmermann method, and a search by cost take the nested bases of the
    # sectors left to search.
    # Only a connected-cluster search that "auto" did not choose has no basis of the first sector.
    def get_sector_bases() -> list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]]:
        assert first_basis is not None
        return _get_sector_bases(
            first_basis, sectors[1:], from_generators=from_generators, symplectic=symplectic
        )

    # Search the sectors at once, except by brute force, which searches each in turn.
    if method == "brute_force":
        return min(
            _search_by_brute_force(
                basis,
                labels,
                symplectic=symplectic,
                cutoff=cutoff,
                upper_bound=upper_bound,
                tuning=tuning,
            )
            for basis, labels in get_sector_bases()
        )
    if method == "brouwer_zimmermann":
        return _search_by_brouwer_zimmermann(
            _get_brouwer_zimmermann_problem(
                get_sector_bases(), symplectic=symplectic, get_automorphisms=get_automorphisms
            ),
            cutoff=cutoff,
            upper_bound=upper_bound,
            tuning=tuning,
        )

    # Connected-cluster searches, alone or within a search by cost, take the checks of
    # get_cluster_sectors.
    cluster_sectors = (
        list(sectors) if get_cluster_sectors is None else get_cluster_sectors(len(sectors))
    )
    if by_cost:
        return search_by_cost(
            cluster_sectors,
            _get_brouwer_zimmermann_problem(
                get_sector_bases(), symplectic=symplectic, get_automorphisms=get_automorphisms
            ),
            symplectic=symplectic,
            cutoff=cutoff,
            upper_bound=upper_bound,
            get_automorphisms=get_automorphisms,
            tuning=tuning,
        )
    return get_distance_connected_cluster(
        cluster_sectors,
        cutoff=cutoff,
        upper_bound=upper_bound,
        symplectic=symplectic,
        get_automorphisms=get_automorphisms,
        tuning=tuning,
    )


def _get_css_cluster_sectors(
    gauge_x: npt.NDArray[np.uint8],
    gauge_z: npt.NDArray[np.uint8],
    paulis: list[PauliXZ],
    sectors: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]],
    subsystem: bool,
    tuning: SearchTuning,
) -> list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]]:
    """The sectors of ``_search_css``, with the checks that a connected-cluster search takes.

    The derived stabilizers of a subsystem code can be dense, so its sectors take sparser checks
    with the same span (``connected_cluster.md#sec-sparser-stabilizers``).  Other sectors are
    unchanged.
    """
    if not subsystem:
        return sectors
    overlaps = multiply_binary(gauge_x, gauge_z.T)
    kept_stabilizers = {
        Pauli.X: gauge_z[~np.any(overlaps, axis=0)],
        Pauli.Z: gauge_x[~np.any(overlaps, axis=1)],
    }
    return [
        (
            _get_sparser_stabilizers(
                checks, kept_stabilizers[sector_pauli], symplectic=False, tuning=tuning
            ),
            excluded,
        )
        for sector_pauli, (checks, excluded) in zip(paulis, sectors, strict=True)
    ]


def _get_sparser_stabilizers(
    stabilizers: npt.NDArray[np.uint8],
    kept_stabilizers: npt.NDArray[np.uint8],
    *,
    symplectic: bool,
    tuning: SearchTuning,
) -> npt.NDArray[np.uint8]:
    """Checks that span the stabilizers of a subsystem code, for a connected-cluster search.

    ``stabilizers`` is the basis that ``get_css_stabilizers`` or ``get_pauli_stabilizers`` derives,
    and ``kept_stabilizers`` holds the gauge generators that are stabilizers.  The checks are
    ``stabilizers`` made sparser in up to ``max_distance_sparsifying_rounds`` rounds, preceded by
    the rows of ``kept_stabilizers`` no heavier than the heaviest sparser row
    (``connected_cluster.md#sec-sparser-stabilizers``).
    """
    rows = stabilizers
    if tuning.max_distance_sparsifying_rounds:
        rows, _ = get_sparser_rows(
            stabilizers,
            symplectic=symplectic,
            max_rounds=tuning.max_distance_sparsifying_rounds,
            rounds_without_improvement=tuning.sparsifying_rounds_without_improvement,
        )

    # Kept rows heavier than every sparser row would slow the search, and the sparser rows alone
    # span the stabilizers.
    max_sparser_weight = get_row_weights(rows, symplectic=symplectic).max(initial=0)
    light = get_row_weights(kept_stabilizers, symplectic=symplectic) <= max_sparser_weight
    return np.vstack([kept_stabilizers[light], rows])


def _get_sector_basis(
    sector: tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]],
    *,
    from_generators: bool,
    symplectic: bool,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]] | None:
    """The nested basis of the words of a sector and its labels, or None if every word is trivial.

    The sector is a pair ``(checks, excluded)``, whose words satisfy the checks, or with
    ``from_generators`` a pair ``(generators, excluded)``, whose words are the sums of rows of both
    matrices.  With ``symplectic``, the rows are Pauli strings, which satisfy a check if they
    commute with it.  The words in the row space of ``excluded`` are trivial.  The basis and its
    labels are those of ``_get_nested_basis``.
    """
    matrix, excluded = sector
    if from_generators:
        return _get_nested_basis(matrix, excluded)
    kernel = get_kernel(swap_pauli_halves(matrix) if symplectic else matrix)
    return _get_nested_basis(kernel, excluded)


def _get_sector_bases(
    first_basis: tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]],
    other_sectors: Sequence[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]],
    *,
    from_generators: bool,
    symplectic: bool,
) -> list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]]:
    """The nested bases of the words of sectors and their labels, given the basis of the first.

    The other sectors are those of the same code as the first, which has nontrivial words, so they
    have some too.  The other arguments are as for ``_get_sector_basis``.
    """
    bases = [first_basis]
    for sector in other_sectors:
        basis = _get_sector_basis(sector, from_generators=from_generators, symplectic=symplectic)
        assert basis is not None
        bases.append(basis)
    return bases


def _search_by_brouwer_zimmermann(
    problem: BrouwerZimmermannProblem, *, cutoff: int, upper_bound: int | None, tuning: SearchTuning
) -> int:
    """Search a BZ problem, and return the distance in the weights of the original words.

    The BZ words weigh ``problem.weight_scale`` times the original words that they stand for, so
    the cutoff and the upper bound are scaled up, and the distance that the search returns is scaled
    down.  Otherwise the arguments and the result are as for ``get_distance_brouwer_zimmermann``.
    """
    scale = problem.weight_scale
    distance = get_distance_brouwer_zimmermann(
        problem.sectors,
        cutoff=cutoff * scale,
        weight_divisor=problem.weight_divisor,
        upper_bound=None if upper_bound is None else upper_bound * scale,
        get_automorphisms=problem.get_automorphisms,
        tuning=tuning,
    )
    return distance // scale


def _search_by_brute_force(
    basis: npt.NDArray[np.uint8],
    labels: npt.NDArray[np.uint8],
    *,
    symplectic: bool,
    cutoff: int,
    upper_bound: int | None,
    tuning: SearchTuning,
) -> int:
    """Search a nested basis by brute force, and cap the distance by the upper bound.

    The basis and its labels are those of ``_get_nested_basis``, and the other arguments are as for
    ``_search``.
    """
    distance = get_nested_distance_brute_force(
        basis,
        labels,
        cutoff=cutoff,
        batch_exponent=tuning.enumeration_batch_exponent,
        symplectic=symplectic,
    )
    return distance if upper_bound is None else min(distance, upper_bound)


def _get_nested_basis(
    generators: npt.NDArray[np.uint8], excluded: npt.NDArray[np.uint8]
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]] | None:
    """A basis of the span of both matrices' rows and its labels, or None if every word is trivial.

    The trivial words are those in the row space of the excluded rows.  With excluded rows, the
    basis is adapted to them (``brouwer_zimmermann.md#sec-quotient-labels``).  Without excluded
    rows, the labels have no columns, which exclude nothing.
    """
    if len(excluded):
        basis, labels = get_nested_code_basis(generators, excluded)
        return None if labels.shape[1] == 0 else (basis, labels)
    basis = get_independent_rows(generators)
    if not len(basis):
        return None
    return basis, np.empty((len(basis), 0), dtype=np.uint8)


def _get_brouwer_zimmermann_problem(
    sectors: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]],
    *,
    symplectic: bool,
    get_automorphisms: Callable[[], npt.NDArray[np.int_] | None] | None,
) -> BrouwerZimmermannProblem:
    """The problem of a BZ search of sectors, given by their nested bases and labels.

    A Pauli string weighs half the Hamming weight of its image under ``symplectic_to_hamming``
    (``brouwer_zimmermann.md#sec-pauli-weight``), so for Pauli strings the bases are mapped to those
    images, and the automorphisms are lifted to their coordinates.
    """
    if not symplectic:
        return BrouwerZimmermannProblem(sectors, get_automorphisms=get_automorphisms)
    num_qubits = sectors[0][0].shape[1] // 2
    if get_automorphisms is not None:
        get_automorphisms = functools.partial(
            _get_lifted_automorphisms, get_automorphisms, num_qubits
        )
    return BrouwerZimmermannProblem(
        [(symplectic_to_hamming(basis), labels) for basis, labels in sectors],
        weight_scale=2,
        weight_divisor=2,
        get_automorphisms=get_automorphisms,
    )


def _as_matrix_and_excluded(
    matrix: npt.ArrayLike, excluded: npt.ArrayLike | None, name: str
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """Check a matrix and the excluded rows, and return them as binary matrices of one width.

    ``name`` names the matrix in errors.  Without ``excluded``, the excluded matrix has no rows.
    """
    if excluded is None:
        binary_matrix = as_binary_matrix(matrix, name)
        return binary_matrix, np.empty((0, binary_matrix.shape[1]), dtype=np.uint8)
    return as_binary_matrix_pair(matrix, excluded, (name, "excluded"))


def _get_num_variables(num_cols: int, symplectic: bool) -> int:
    """The number of bits, or of qubits if the rows of a matrix are symplectic."""
    if not symplectic:
        return num_cols
    if num_cols % 2:
        raise ValueError("Symplectic rows must have an even number of columns")
    return num_cols // 2


def _get_automorphism_getter(
    automorphisms: npt.ArrayLike | Callable[[], npt.ArrayLike | None] | None, num_variables: int
) -> Callable[[], npt.NDArray[np.int_] | None] | None:
    """A function that returns the given automorphisms, checked to be permutations, or None.

    If the caller gives a function, it is called at most once, when a search first asks for
    automorphisms.
    """
    if automorphisms is None:
        return None
    if not callable(automorphisms):
        permutations = _as_permutations(automorphisms, num_variables)
        return lambda: permutations

    get_automorphisms = automorphisms

    @functools.cache
    def get_permutations() -> npt.NDArray[np.int_] | None:
        result = get_automorphisms()
        return None if result is None else _as_permutations(result, num_variables)

    return get_permutations


def _as_permutations(automorphisms: npt.ArrayLike, num_variables: int) -> npt.NDArray[np.int_]:
    """Check that the rows of an array are permutations of the variables, and return the array."""
    array = np.asarray(automorphisms)
    if (
        array.ndim != 2
        or array.shape[1] != num_variables
        or not np.array_equal(
            np.sort(array, axis=1), np.broadcast_to(np.arange(num_variables), array.shape)
        )
    ):
        raise ValueError(
            "The automorphisms must be a two-dimensional array whose rows are permutations of"
            f" range({num_variables})"
        )
    return array.astype(np.int_)


def _get_weight_limit(cutoff: int, max_weight: SupportsIndex | None) -> tuple[int, int | None]:
    """The cutoff, capped by a weight limit, and the upper bound ``max_weight + 1`` (or None)."""
    cutoff = as_integer(cutoff, "cutoff")
    if max_weight is None:
        return cutoff, None
    max_weight = as_integer(max_weight, "max_weight")
    if max_weight < 0:
        raise ValueError(f"max_weight must be nonnegative, not {max_weight}")
    return min(cutoff, max_weight), max_weight + 1


def _get_lifted_automorphisms(
    get_automorphisms: Callable[[], npt.NDArray[np.int_] | None], num_qubits: int
) -> npt.NDArray[np.int_] | None:
    """Call a function that returns qubit permutations, and lift them to Hamming coordinates.

    The coordinates are ``(x | z | x + z)``, as in ``symplectic_to_hamming``
    (``brouwer_zimmermann.md#sec-pauli-weight``).  Verifying a lifted permutation checks the
    original one (``brouwer_zimmermann.md#sec-automorphism-sources``).  The result is None if
    ``get_automorphisms`` returns None.
    """
    automorphisms = get_automorphisms()
    if automorphisms is None:
        return None
    return np.hstack([automorphisms + block * num_qubits for block in range(3)])


####################################################################################################
# coset weights of vectors


def _get_coset_weight(
    checks: npt.NDArray[np.uint8],
    generators: npt.NDArray[np.uint8],
    vector: npt.NDArray[np.uint8],
    *,
    cutoff: int,
    method: DistanceMethod,
) -> int:
    """The minimum weight of the coset of a vector that is not a word of a binary classical code.

    The code has the parity checks ``checks`` and the generators ``generators``.  The syndrome of
    ``vector`` must be nonzero.  A search of the coset stops at the first vector that weighs at most
    ``cutoff``, and returns that weight, an upper bound.  An automorphism of the code need not map
    the coset of the vector onto itself, so the searches of the coset use no automorphisms.
    ``README.md#sec-grid`` says which methods find the weight, and how.
    """
    if method == "connected_cluster":
        # The vector itself is within the cutoff, or bounds the weight of its coset.
        weight = int(np.count_nonzero(vector))
        if weight <= cutoff:
            return weight
        # With H the checks, v the vector, and G_C the generators, the distance search of the checks
        # [H | Hv] and the excluded rows [G_C | 0] finds the weight of the coset plus one
        # (``connected_cluster.md#sec-syndromes``).
        augmented_checks = np.hstack([checks, (checks @ vector)[:, None] % 2])
        code_words = np.hstack([generators, np.zeros((len(generators), 1), dtype=generators.dtype)])
        found = get_distance_from_checks(
            augmented_checks, code_words, cutoff=cutoff + 1, method=method, max_weight=weight
        )
        return int(found) - 1

    # Search the words v + c, for code words c: the vector is the only generator, and the code words
    # are excluded.
    return int(get_distance_from_generators([vector], generators, cutoff=cutoff, method=method))


####################################################################################################
# method selectors


def _validate_distance_method(method: DistanceMethod) -> DistanceMethod:
    """Validate the name of a distance method, and return it."""
    validate_method(method, DistanceMethod, "distance")
    return method


def _reject_connected_cluster(
    method: DistanceMethod,
) -> Literal["auto", "brouwer_zimmermann", "brute_force"]:
    """Return the method, unless it is ``"connected_cluster"``, which needs parity checks."""
    if method == "connected_cluster":
        raise ValueError(
            "The 'connected_cluster' distance method searches parity checks rather than"
            " generators: use get_distance_from_checks, get_distance_css, or get_distance_pauli"
        )
    return method
