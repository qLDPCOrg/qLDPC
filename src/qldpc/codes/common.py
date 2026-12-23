# SPDX-License-Identifier: Apache-2.0

"""General error-correcting code classes and methods."""

from __future__ import annotations

import abc
import collections
import copy
import functools
import itertools
import numbers
import operator
import random
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import Any, Literal, Self, TypeVar, get_args

import galois
import networkx as nx
import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.sparse
import stim

from qldpc import _deprecations, abstract, decoders, external, math
from qldpc._binary import get_independent_rows, get_rank_packed, multiply_binary, pack_bits
from qldpc._deprecations.decoders import (
    merge_legacy_css_decoder_args,
    merge_legacy_decoder_args,
    selects_legacy_decoder,
)
from qldpc._utils import format_docstring, get_external_caller_stacklevel
from qldpc.decoders._capabilities import is_prebuilt_decoder, is_prebuilt_observable_decoder
from qldpc.decoders._resolution import build_error_decoder, reject_prebuilt_decoder
from qldpc.external import _bliss, _codes
from qldpc.math import IntegerArray, resolve_field
from qldpc.objects import (
    PAULIS_XZ,
    Node,
    Pauli,
    PauliXZ,
    PauliXZLike,
    QuditPauli,
    TannerGraph,
)

from ._code_capacity import CodeCapacityDecoder, get_code_capacity_decoder
from .distance import (
    NO_DISTANCE,
    DistanceMethod,
    NoDistance,
    get_distance_css,
    get_distance_from_checks,
    get_distance_from_generators,
    get_distance_pauli,
)
from .distance._code_matrices import (
    get_css_stabilizers,
    get_pauli_stabilizers,
    infer_field,
)
from .distance.distances import _get_coset_weight, _validate_distance_method
from .monte_carlo import ErrorRateFunc

Slice = slice | npt.NDArray[np.int_] | list[int]

DistanceBackend = Literal["auto", "decoder", "gap", "sqetch"]
"""The backends with which the ``get_distance_bound`` methods of codes bound a distance from above.

- ``"auto"``, the default: an available backend that the code supports.
- ``"decoder"``: a decoder, which classical codes and CSS codes support.
- ``"gap"``: the QDistRnd package of GAP, which quantum codes support.
- ``"sqetch"``: the optional GPU estimator sqetch, which binary CSS codes support.
"""

_GAP_DISTANCE_BOUND_KWARGS = frozenset({"maxav"})
_SQETCH_DISTANCE_BOUND_KWARGS = frozenset({"d_target", "k_sub", "batch_size", "seed", "device"})


# reasons why methods reject prebuilt decoders, which complete the sentence "A prebuilt decoder
# cannot be passed as decoder= here because {reason}."
_CLASSICAL_DISTANCE_BOUND_REASON = (
    "distance bounds decode an internal effective check matrix that stacks the parity checks and"
    " generators of the code"
)
_CSS_DISTANCE_BOUND_REASON = (
    "decoder-based distance bounds decode an internal effective check matrix that stacks the"
    " stabilizers and logical operators of the code"
)
_QUDIT_SYNDROME_MATRIX_REASON = "errors are decoded against an internal syndrome matrix"


# a decoder, a check matrix, and a syndrome for the decoder to decode
_DecodingProblem = tuple[decoders.ErrorDecoder, galois.FieldArray, galois.FieldArray]

_ArrayT = TypeVar("_ArrayT", bound=npt.NDArray[Any])

# the number of spare decoding problems that a randomized decoder search draws to replace failed
# ones, an arbitrary limit that keeps a hopeless search finite
_NUM_SPARE_DECODING_PROBLEMS = 100
_DECODING_FAILURE_MESSAGE = (
    "The decoder failed to infer an error that reproduces its syndrome in every decoding problem"
    " that it attempted.  Try a more thorough decoder, such as"
    " decoder=decoders.bp_osd(osd_method='OSD_CS', osd_order=5)"
)


####################################################################################################
# template error-correcting code class


class AbstractCode(abc.ABC):
    """Base class for error-correcting codes.

    The base field is ``field`` if given.  Otherwise, it is the field of ``matrix`` if that is a
    code or a finite-field array, and ``F_2`` if not.  An explicit field must match the field of a
    code.  The field of a finite-field array must be the base field or its prime subfield.  Rows
    over a finite field that are given in a list or tuple, possibly nested, follow the same rule,
    with their field read from the first row.  Unlike finite-field arrays, such rows need an
    explicit field unless they are over ``F_2``.  The code keeps a copy of an array that it is
    given, so later changes to the array do not change the code.  Over a field whose order is not
    prime, such as ``F_4``, an integer entry names a field element by its ``galois`` integer
    representation.  Arithmetic is that of the field, not of integers modulo the field order: in
    ``F_4``, ``galois.GF(4)(2) * galois.GF(4)(2) == 3``.  So transform a code's matrix as an array
    of its ``galois`` field, not as an integer array.  Make each scalar an element of that field
    too: over ``F_4``, ``matrix * 2`` adds ``matrix`` to itself, which gives zero.

    Some built-in families and online lookups, such as :meth:`QuditCode.from_qecdb_id
    <qldpc.codes.common.QuditCode.from_qecdb_id>`, record a distance known from their construction
    or source.  A code-distance calculation returns a recorded distance without verifying it.  To
    compute a distance afresh, first call ``forget_distance``, which discards recorded distances and
    bounds.
    """

    _name: str
    _matrix: galois.FieldArray
    _field: type[galois.FieldArray]
    _dimension: int | None = None
    _distance: int | Literal[NoDistance.NAN] | None = None
    # the best known upper bound on distance
    _distance_bound: int | Literal[NoDistance.NAN] | None = None

    _is_canonicalized: bool = False

    def __init__(
        self,
        matrix: AbstractCode | IntegerArray | Sequence[Sequence[int]],
        field: int | type[galois.FieldArray] | None = None,
    ) -> None:
        """Construct a code from a parity check matrix over a finite field."""
        if isinstance(matrix, AbstractCode):
            self._matrix = getattr(matrix, "_matrix", matrix.matrix)
            self._field = matrix._field
            self._dimension = matrix._dimension
            self._distance = matrix._distance
            self._distance_bound = matrix._distance_bound

            if field is not None and resolve_field(field) is not matrix._field:
                raise ValueError(
                    f"Field argument {field} is inconsistent with the given code, which is defined"
                    f" over F_{self._field.order}"
                )

            self._is_canonicalized = matrix._is_canonicalized

        elif isinstance(matrix, galois.FieldArray):
            # preserve or canonically embed explicitly typed finite-field arrays
            matrix_field = type(matrix)
            self._field = resolve_field(field) if field is not None else type(matrix)
            if self._field is matrix_field:
                self._matrix = matrix.copy()
            elif (
                matrix_field.degree == 1
                and matrix_field.characteristic == self._field.characteristic
            ):
                self._matrix = self._field(matrix)
            else:
                raise ValueError(
                    f"Field argument {field} is incompatible with a matrix over GF"
                    f"({matrix_field.order}); only identical fields and canonical prime-subfield"
                    " embeddings are supported"
                )

        else:
            self._field = resolve_field(field)
            # NumPy drops the field of listed rows, so check it as for finite-field arrays above
            rows_field = infer_field(matrix) or self._field
            if rows_field is not self._field and (
                rows_field.degree > 1 or rows_field.characteristic != self._field.characteristic
            ):
                raise ValueError(
                    f"The rows of the matrix are over GF({rows_field.order}), which is incompatible"
                    f" with the field GF({self._field.order}) of this code; pass the field of the"
                    " rows as the field argument"
                )
            if scipy.sparse.issparse(matrix):
                matrix = matrix.todense()  # type:ignore[union-attr]  # issparse does not narrow
            array = np.array(matrix)
            if array.dtype == bool or not array.size:
                # galois rejects bool dtypes and the float dtype that NumPy gives empty lists, so
                # cast booleans and empty arrays to an integer dtype of the field
                array = array.astype(self._field.dtypes[0])
            self._matrix = array.view(self.field)

        if self._matrix.ndim != 2:
            raise ValueError(
                f"A parity check matrix must be two-dimensional, not of shape {self._matrix.shape};"
                " pass one row per check or, for no checks, an array of shape (0, n) with n columns"
            )
        _mark_read_only(self._matrix)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a copied or unpickled code, and mark its parity check matrix read-only again."""
        self.__dict__.update(state)
        for name in ("_matrix", "matrix"):  # CSSCode caches its matrix as the property "matrix"
            if name in state:
                _mark_read_only(state[name])

    @property
    def name(self) -> str:
        """The name of this code."""
        return getattr(self, "_name", type(self).__name__)

    @property
    def field(self) -> type[galois.FieldArray]:
        """Base field over which this code is defined."""
        return self._field

    @property
    def field_name(self) -> str:
        """The name of the base field of this code."""
        characteristic = self.field.characteristic
        degree = self.field.degree
        order = str(characteristic) + (f"^{degree}" if degree > 1 else "")
        return f"GF({order})"

    @abc.abstractmethod
    def __eq__(self, other: object) -> bool:
        """Equality test between two code instances."""

    @abc.abstractmethod
    def __str__(self) -> str:
        """Human-readable representation of this code."""

    @property
    def matrix(self) -> galois.FieldArray:
        """Parity check matrix of this code."""
        return self._matrix

    def matrix_as_string(self) -> str:
        """The parity check matrix of this code as a string."""
        checks = ["[" + ",".join(map(str, line)) + "]" for line in self.matrix]
        return "[" + ",".join(checks) + "]"

    @functools.cached_property
    @abc.abstractmethod
    def canonicalized(self) -> AbstractCode:
        """The same code with its parity matrix in reduced row echelon form."""

    @staticmethod
    def equiv(code_a: AbstractCode, code_b: AbstractCode) -> bool:
        """Are the two codes equivalent?

        Two codes are equivalent if they are over the same field, and the rows of their parity check
        matrices span the same space, even if their parity checks differ.  Codes that differ by a
        permutation of their (qu)dits, which the literature also calls equivalent, need not be
        equivalent in this sense.
        """
        return code_a.field is code_b.field and np.array_equal(
            code_a.canonicalized.matrix, code_b.canonicalized.matrix
        )

    def is_equiv_to(self, other: AbstractCode) -> bool:
        """Is this code equivalent to another, as the equiv method of its class decides?

        By default, two codes are equivalent if they are over the same field, and the rows of their
        parity check matrices span the same space, even if their parity checks differ (see
        AbstractCode.equiv).
        """
        return self.equiv(self, other)

    @abc.abstractmethod
    def __len__(self) -> int:
        """The block length of this code."""

    @property
    def num_checks(self) -> int:
        """Number of parity checks in this code."""
        return self.matrix.shape[0]

    @functools.cached_property
    def rank(self) -> int:
        """Rank of this code's parity check matrix."""
        return len(self.canonicalized.matrix)

    @property
    def graph(self) -> TannerGraph:
        """Tanner graph of this code, which subclasses define."""
        matrix_to_graph = getattr(type(self), "matrix_to_graph", None)
        if matrix_to_graph is not None:  # DEPRECATED: see qldpc._deprecations
            _deprecations.warn_deprecated(
                f"{type(self).__name__}.matrix_to_graph is deprecated; define the graph property"
                " instead, for example with qldpc.objects.TannerGraph.from_matrix",
                stacklevel=get_external_caller_stacklevel(),
            )
            return matrix_to_graph(self.matrix)
        raise NotImplementedError(f"{type(self).__name__} does not define its Tanner graph")

    @functools.cached_property
    @abc.abstractmethod
    def dimension(self) -> int:
        """The number of logical (qu)dits encoded by this code."""

    def forget_distance(self) -> Self:
        """Forget the known distance (and known distance bounds) of this code."""
        self._distance = self._distance_bound = None
        return self

    def _reject_nonbinary_connected_cluster(self, method: DistanceMethod) -> None:
        """Raise an error if the method is ``"connected_cluster"``, and this code is not binary."""
        if method == "connected_cluster" and self.field is not galois.GF2:
            raise ValueError("The 'connected_cluster' distance method is only for binary codes")


####################################################################################################
# classical codes


class ClassicalCode(AbstractCode):
    """Classical linear error-correcting code over a finite field ``F_q``.

    A classical code ``C = {x}`` is a set of vectors x (with entries in ``F_q``) called code words.
    We consider only linear codes, for which any linear combination of code words is also a code
    word.

    Operationally, we define a classical code by a parity check matrix H with dimensions
    (num_checks, num_bits).  Each row of H represents a linear constraint (a "check") that code
    words must satisfy.  A vector x is a code word iff ``H @ x = 0``.
    """

    _generator: galois.FieldArray | None = None

    def __init__(
        self,
        matrix: AbstractCode | IntegerArray | Sequence[Sequence[int]],
        field: int | type[galois.FieldArray] | None = None,
    ) -> None:
        """Construct a classical code from a parity check matrix over a finite field."""
        super().__init__(matrix, field)

        if isinstance(matrix, ClassicalCode):
            self._generator = matrix._generator

    def __eq__(self, other: object) -> bool:
        """Equality test between two code instances."""
        return (
            isinstance(other, ClassicalCode)
            and self.field is other.field
            and np.array_equal(self.matrix, other.matrix)
        )

    def __str__(self) -> str:
        """Human-readable representation of this code."""
        text = ""
        if self.field is galois.GF2:
            text += f"{self.name} on {len(self)} bits"
        else:
            text += f"{self.name} on {len(self)} symbols over {self.field_name}"
        text += f", with parity check matrix\n{self.matrix}"
        return text

    def __contains__(
        self, words: npt.NDArray[np.int_] | Sequence[int] | Sequence[Sequence[int]]
    ) -> bool:
        """Does this code contain the given word(s)?"""
        return not np.any(self.matrix @ np.asanyarray(words).view(self.field).T)

    @functools.cached_property
    def canonicalized(self) -> ClassicalCode:
        """The same code with its parity matrix in reduced row echelon form."""
        if self._is_canonicalized:
            return self
        matrix = _get_row_space(self.matrix)
        code = ClassicalCode(matrix, self.field)
        code._dimension = len(self) - len(matrix)
        code._distance = self._distance
        code._distance_bound = self._distance_bound
        code._is_canonicalized = True
        return code

    def __len__(self) -> int:
        """The block length of this code."""
        return self.matrix.shape[1]

    @property
    def num_bits(self) -> int:
        """Number of data bits in this code."""
        return len(self)

    @functools.cached_property
    def rank(self) -> int:
        """Rank of this code's parity check matrix."""
        if self._dimension is not None:
            return len(self) - self._dimension
        return super().rank

    @functools.cached_property
    def graph(self) -> TannerGraph:
        """Tanner graph of this code."""
        return nx.freeze(TannerGraph.from_matrix(self.matrix))

    def get_weight(self) -> int:
        """Compute the weight of the largest parity check, or 0 if there are no parity checks."""
        return int(np.max(np.count_nonzero(self.matrix.view(np.ndarray), axis=1), initial=0))

    @functools.cached_property
    def dimension(self) -> int:
        """The number of logical bits encoded by this code."""
        if self._dimension is not None:
            return self._dimension
        return len(self) - self.rank

    @property
    def generator(self) -> galois.FieldArray:
        """Generator of this code, a matrix whose rows span this code.

        Its rows need not be linearly independent.  This code keeps a matrix given to set_generator
        or from_generator as is, so it can have more rows than the dimension of this code.
        """
        if self._generator is None:
            self._generator = self.matrix.null_space()
        return _mark_read_only(self._generator)

    def set_generator(self, generator: npt.NDArray[np.int_] | Sequence[Sequence[int]]) -> Self:
        """Set the generator matrix of this code."""
        generator = np.array(generator).view(self.field)
        if np.any(self.matrix @ generator.T):
            raise ValueError("Provided generator matrix has nontrivial syndromes")

        required_rank = len(self) - self.rank
        generator_rank = np.linalg.matrix_rank(generator)
        if generator_rank != required_rank:
            raise ValueError(
                f"Provided generator matrix has incorrect rank ({generator_rank} instead of"
                f" {required_rank})"
            )
        self._generator = generator
        return self

    def iter_words(self, skip_zero: bool = False) -> Iterator[galois.FieldArray]:
        """Iterate over the code words of this code, each once."""
        # combinations of linearly dependent rows of the generator would list words more than once
        generator = self.generator
        if len(generator) > self.dimension:
            generator = generator.row_reduce()[: self.dimension]
        vectors = itertools.product(self.field.elements, repeat=len(generator))
        if skip_zero:
            # skip the all-0 vector
            next(vectors)
        for vector in vectors:
            yield self.field(vector) @ generator

    def get_random_word(self, *, seed: int | None = None) -> galois.FieldArray:
        """Random code word: a sum of all generating words with random field coefficients."""
        num_words = self.generator.shape[0]
        return _get_random_array(self.field, num_words, seed=seed) @ self.generator

    def dual(self) -> ClassicalCode:
        """Dual to this code.

        The dual code ``~C`` is the set of bitstrings orthogonal to C:

            ``~C = { y : x @ y = 0 for all x in C }``.

        The generator of C (i.e., the matrix whose rows span C) is the parity check matrix of
        ``~C``.
        """
        return ClassicalCode(self.generator)

    def __invert__(self) -> ClassicalCode:
        return self.dual()

    @staticmethod
    def tensor_product(code_a: ClassicalCode, code_b: ClassicalCode) -> ClassicalCode:
        """Tensor product ``C_a ⨂ C_b`` of two codes ``C_a`` and ``C_b``.

        Let ``G_a`` and ``G_b`` respectively denote the generators ``C_a`` and ``C_b``.  Definition:
        ``C_a ⨂ C_b`` is the code whose generators are ``G_a ⨂ G_b``.

        Observation: ``G_a ⨂ G_b`` is the check matrix of ``~(C_a ⨂ C_b)``.  We therefore construct
        ``~(C_a ⨂ C_b)`` and return its dual ``~~(C_a ⨂ C_b) = C_a ⨂ C_b``.
        """
        if code_a.field is not code_b.field:
            raise ValueError("Cannot take tensor product of codes over different fields")
        gen_a: npt.NDArray[np.int_] = code_a.generator
        gen_b: npt.NDArray[np.int_] = code_b.generator
        return ~ClassicalCode(np.kron(gen_a, gen_b))

    def get_code_params(
        self,
        *,
        bound: int | bool | None = None,
        decoder: decoders.DeferredErrorDecoderInput = None,
        **bound_kwargs: Any,
    ) -> tuple[int, int, int | Literal[NoDistance.NAN]]:
        """Compute the parameters of this code: ``[n,k,d]``.

        Args:
            bound: If False, 0, or None (the default), compute the exact code distance.  Otherwise,
                compute an upper bound on code distance by minimizing over int(bound) independent
                randomized upper bounds; see help(get_distance_bound).
            decoder: Decoder input used to bound distance; see help(get_distance_bound).
            **bound_kwargs: Keyword arguments to pass to get_distance_bound.

        Returns:
            A tuple ``(n, k, d)``, where:
                - n is the number of data bits
                - k is the number of encoded ("logical") bits
                - d is the code distance (or an upper bound on code distance), an integer, or
                  ``NO_DISTANCE`` if the code encodes nothing.
        """
        dimension = self.dimension
        distance = self.get_distance(bound=bound, vector=None, decoder=decoder, **bound_kwargs)
        return len(self), dimension, distance

    def get_distance(
        self,
        *,
        bound: int | bool | None = None,
        vector: Sequence[int] | npt.NDArray[np.int_] | None = None,
        decoder: decoders.ErrorDecoderInput = None,
        method: DistanceMethod = "auto",
        **bound_kwargs: Any,
    ) -> int | Literal[NoDistance.NAN]:
        """Compute (or upper bound) the minimum Hamming weight of nontrivial code words.

        Args:
            bound: If False, 0, or None (the default), compute the exact code distance.  Otherwise,
                compute an upper bound on code distance by minimizing over int(bound) independent
                randomized upper bounds; see help(get_distance_bound).
            vector: If not None, rather than computing the code distance, compute the minimum
                Hamming distance between this vector and a code word.  Default: None.
            decoder: Decoder input used to bound distance; see help(get_distance_bound).
            method: The exact-distance method for a binary code (see
                :data:`~qldpc.codes.distance.DistanceMethod`), also used for vector distances, but
                not when bounding the distance.  Nonbinary calculations use exhaustive enumeration,
                and reject ``"connected_cluster"``.
            **bound_kwargs: Keyword arguments to pass to get_distance_bound.

        Returns:
            An integer distance (or bound) if it is defined, and ``NO_DISTANCE`` otherwise.

        Raises:
            ValueError: If the method is unknown, or is ``"connected_cluster"`` for a nonbinary
                code.
        """
        method = _validate_distance_method(method)
        self._reject_nonbinary_connected_cluster(method)
        if not bound:
            if decoder is not None or bound_kwargs:
                warnings.warn(
                    "Distance bounding arguments are ignored when computing an exact distance",
                    stacklevel=get_external_caller_stacklevel(),
                )
            return self.get_distance_exact(vector=vector, method=method)
        return self.get_distance_bound(
            num_trials=int(bound), vector=vector, decoder=decoder, **bound_kwargs
        )

    def get_distance_exact(
        self,
        *,
        vector: Sequence[int] | npt.NDArray[np.int_] | None = None,
        cutoff: int = 1,
        method: DistanceMethod = "auto",
    ) -> int | Literal[NoDistance.NAN]:
        """Compute the exact minimum Hamming weight of nontrivial code words.

        The cost of this computation generally grows exponentially with the size of the code.  The
        computed code distance is remembered for later calls unless cutoff is greater than 1.
        Vector distances are never remembered.  The Brouwer-Zimmermann and connected-cluster
        searches of the distance of a binary code can use the known bit permutations that preserve
        it (see :meth:`get_known_permutation_automorphism_group`) to search less.

        Args:
            vector: If not None, rather than computing the code distance, compute the minimum
                Hamming distance between this vector and a code word.  Default: None.
            cutoff: Exit and return once an upper bound on distance falls to or below this cutoff.
                Deprecated: a float or a bool warns, and acts as its floor or its integer; pass an
                integer instead.
            method: The exact-distance method for a binary code (see
                :data:`~qldpc.codes.distance.DistanceMethod`), also used for vector distances.
                Nonbinary calculations use exhaustive enumeration, and reject
                ``"connected_cluster"``.

        Returns:
            An integer distance if it is defined, or ``NO_DISTANCE`` otherwise.  With a cutoff
            greater than 1, a result at or below the cutoff may be only an upper bound on distance,
            while a result above it is exact.

        Raises:
            ValueError: If the method is unknown, or is ``"connected_cluster"`` for a nonbinary
                code.
        """
        cutoff = _deprecations.as_integer_cutoff(cutoff)  # DEPRECATED: see qldpc._deprecations
        method = _validate_distance_method(method)
        self._reject_nonbinary_connected_cluster(method)
        if (known_distance := self.get_distance_if_known(vector)) is not None:
            return known_distance

        # we do not know the exact distance, so compute it
        distance: int | Literal[NoDistance.NAN]
        if vector is None and method == "connected_cluster":
            distance = get_distance_from_checks(
                self.matrix,
                cutoff=cutoff,
                method=method,
                automorphisms=lambda: self._known_permutation_automorphisms,
            )
            if cutoff <= 1:
                self._distance = int(distance)

        elif self.field is galois.GF2 and vector is None:
            distance = get_distance_from_generators(
                self.generator,
                cutoff=cutoff,
                method=method,
                automorphisms=lambda: self._known_permutation_automorphisms,
            )
            if cutoff <= 1:
                self._distance = int(distance)

        elif vector is None:
            distance = len(self)
            for word in self.iter_words(skip_zero=True):
                distance = min(distance, int(np.count_nonzero(word)))
                if distance <= cutoff:
                    break
            if cutoff <= 1:
                self._distance = int(distance)

        else:
            # The distance of the vector from the code is the least weight of its coset.  It is zero
            # for a code word.  Otherwise a search of the coset finds it for a binary code, and an
            # enumeration of the code words for any other field.  The search of the coset needs a
            # vector with a nonzero syndrome.
            vector = np.asanyarray(vector).view(self.field)
            if not np.any(self.matrix @ vector):
                return 0
            if self.field is galois.GF2:
                return _get_coset_weight(
                    self.matrix.view(np.ndarray).astype(np.uint8),
                    self.generator.view(np.ndarray).astype(np.uint8),
                    vector.view(np.ndarray).astype(np.uint8),
                    cutoff=cutoff,
                    method=method,
                )
            distance = int(np.count_nonzero(vector))
            for word in self.iter_words(skip_zero=True):
                distance = min(distance, int(np.count_nonzero(word - vector)))
                if distance <= cutoff:
                    break

        return distance

    def get_distance_if_known(
        self, vector: Sequence[int] | npt.NDArray[np.int_] | None = None
    ) -> int | Literal[NoDistance.NAN] | None:
        """Retrieve a distance, or None if it is not known.

        Args:
            vector: If None (the default) retrieve the code distance.  Otherwise, retrieve the
                minimum distance of this vector from a code word.
        """
        if vector is not None:
            return int(np.count_nonzero(vector)) if self.dimension == 0 else None

        # the distance of dimension-0 codes is undefined
        if self.dimension == 0:
            self._distance = NO_DISTANCE

        return self._distance

    def get_distance_bound(
        self,
        num_trials: int | None = None,
        *,
        cutoff: int | None = None,
        vector: Sequence[int] | npt.NDArray[np.int_] | None = None,
        decoder: decoders.ErrorDecoderInput = None,
        backend: DistanceBackend = "auto",
        **decoder_kwargs: Any,  # DEPRECATED: see qldpc._deprecations
    ) -> int | Literal[NoDistance.NAN]:
        """Use a randomized algorithm to compute an upper bound on code distance.

        The code distance is the minimum Hamming distance between two code words, or equivalently
        the minimum Hamming weight of nonzero code words.  To find a light nonzero code word, each
        trial draws random nonzero coefficients ``v`` for a basis of the code.  The trial then
        decodes a trivial (all-0) syndrome, together with the requirement that the decoded word have
        overlap 1 with the combination ``v`` of a dual basis.  The code words that meet this
        requirement are those whose coefficients in the basis have overlap 1 with ``v``.  They make
        up a fraction 1/q of all code words for a field of order q, and exclude the all-0 word.  The
        decoder searches them for a light one, whose weight is an upper bound on distance.

        Coefficients that are equal up to a scalar factor define equivalent decoding problems, so
        each problem is decoded at most once.  If the decoder fails on a problem, its trial moves on
        to another problem.  At most 100 problems beyond ``num_trials`` are drawn in total.

        If bounding the minimum distance between a vector and a code word, we can interpret the
        vector as an error, and find a minimal-weight correction from decoding the syndrome induced
        by this vector.  This is a single decoding problem, so it is decoded at most once.

        Args:
            num_trials: Minimize over this many independent upper bounds, or fewer if there are
                fewer distinct decoding problems, as explained above.  If ``None`` (the default),
                return the best known upper bound on distance, or compute a single upper bound if no
                bound is known.
            cutoff: Exit early once the upper bound falls to or below this cutoff.
            vector: If not None, rather than bounding the code distance, bound the minimum Hamming
                distance between this vector and a code word.  Default: None.
            decoder: An error-decoder specification such as ``decoders.bp_osd(...)``, or None to
                select BP+OSD for a binary code and GUF otherwise.  It is built for this code's
                parity-check matrix if vector is provided, and otherwise for an internal effective
                check matrix in each trial.  A prebuilt error decoder is accepted only together with
                vector, and must decode this code's parity-check matrix.
            backend: Distance-bound backend.  Classical codes use only the decoder path, selected
                by ``"auto"`` (the default) or ``"decoder"``; this argument is accepted for
                compatibility with shared distance-bound workflows.
            **decoder_kwargs: Deprecated decoder-selection options; pass a specification as
                ``decoder=`` instead.

        Returns:
            An upper bound on distance if it is defined, or ``NO_DISTANCE`` otherwise.  If the exact
            distance is already known, it is returned.  When bounding code distance, the returned
            bound is never worse than the best bound already known for this code, and the best bound
            is remembered for later calls.

        Raises:
            TypeError: If num_trials is not an integer or None.
            ValueError: If backend is not ``"auto"`` or ``"decoder"``, if a prebuilt decoder is
                given without vector, or if the decoder fails to infer an error that reproduces its
                syndrome in every decoding problem that it attempts.
        """
        _validate_distance_backend(backend)
        _validate_num_trials(num_trials)
        if backend not in ("auto", "decoder"):
            raise ValueError(
                f"ClassicalCode only supports the 'decoder' distance backend (provided: {backend!r})"
            )
        if vector is None:
            reject_prebuilt_decoder(decoder, _CLASSICAL_DISTANCE_BOUND_REASON)
        if (known_distance := self.get_distance_if_known(vector)) is not None:
            return known_distance
        known_bound = None if vector is not None else self._distance_bound
        if num_trials is None and known_bound is not None:
            return known_bound
        num_trials = 1 if num_trials is None else num_trials
        if decoder_kwargs:  # DEPRECATED: see qldpc._deprecations
            decoder = merge_legacy_decoder_args(self.matrix, decoder, decoder_kwargs)

        def get_problems() -> Iterator[_DecodingProblem]:
            """Get decoding problems whose solutions bound distance, building decoders lazily."""
            if vector is not None:
                syndrome = self.matrix @ np.asanyarray(vector).view(self.field)
                yield build_error_decoder(self.matrix, decoder=decoder), self.matrix, syndrome
                return
            # a generator matrix may have dependent rows, so dualize a basis of the code instead
            dual_basis = math.get_dual_basis(self.generator.row_reduce()[: self.dimension])
            syndrome = self.field.Zeros(len(self.matrix) + 1)
            syndrome[-1] = 1
            num_draws = num_trials + _NUM_SPARE_DECODING_PROBLEMS
            for coefficients in _get_random_directions(self.field, self.dimension, num_draws):
                check_matrix = np.vstack([self.matrix, coefficients @ dual_basis]).view(self.field)
                yield build_error_decoder(check_matrix, decoder=decoder), check_matrix, syndrome

        min_bound = len(self) if known_bound is None else int(known_bound)
        min_bound = _minimize_decoded_weight(get_problems(), num_trials, min_bound, cutoff or 0)
        if vector is None:
            self._distance_bound = min_bound
        return min_bound

    @staticmethod
    def random(
        bits: int,
        checks: int,
        field: int | type[galois.FieldArray] | None = None,
        *,
        seed: int | None = None,
    ) -> ClassicalCode:
        """Construct a random linear code with the given number of bits and checks.

        Reject any code with trivial checks or unchecked bits, identified by an all-zero row or
        column in the code's parity check matrix.

        Raises:
            ValueError: If exactly one of bits and checks is zero, so that every code has trivial
                checks or unchecked bits.
        """
        if (bits == 0) != (checks == 0):
            raise ValueError(
                f"A random code needs both bits and checks, or neither (bits={bits}, checks={checks})"
            )
        field = resolve_field(field)

        def nontrivial(matrix: galois.FieldArray) -> bool:
            """Return True iff all rows and columns are nonzero."""
            return all(np.any(row) for row in matrix) and all(np.any(col) for col in matrix.T)

        matrix = _get_random_array(field, (checks, bits), satisfy=nontrivial, seed=seed)
        return ClassicalCode(matrix)

    @staticmethod
    def from_generator(
        generator: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        field: int | type[galois.FieldArray] | None = None,
    ) -> ClassicalCode:
        """Construct a ClassicalCode from a generator matrix, which it keeps as its generator."""
        dual_code = ClassicalCode(generator, field)
        return (~dual_code).set_generator(dual_code.matrix)

    @staticmethod
    def from_name(name: str, *, refresh: bool = False) -> ClassicalCode:
        """Named code in the GAP computer algebra system.

        The name is a GAP expression that constructs a code with GAP's GUAVA package, such as
        ``"HammingCode(3, GF(2))"``.  Retrieving the code runs GAP in process if ``passagemath-gap``
        is installed, and otherwise as a separate program that qLDPC starts as
        help(qldpc.external.gap) describes.  If GUAVA is missing, this method asks for confirmation
        on standard input and then downloads and installs GUAVA, which requires network access.  If
        GAP cannot be called at all, this method asks on standard input whether to proceed manually.
        If so, it prints GAP statements, first to check for GUAVA and then to retrieve the code,
        copies them to the system clipboard, and reads GAP's output from standard input.  Retrieved
        codes are cached on disk, in qLDPC's user cache directory, so they persist between sessions:
        later calls with the same name return the cached code without running GAP, unless they pass
        ``refresh=True``.  See help(qldpc.external.gap.get_output) and
        help(qldpc.external.gap.require_package) for details and the errors that GAP can raise.

        Args:
            name: A GAP expression that constructs a code with GUAVA.
            refresh: If True, run GAP even if the code is cached, and replace the cached code.
        """
        standardized_name = name.strip().replace(" ", "")  # strip whitespace
        get_guava_code = _codes.get_guava_code
        retrieve = get_guava_code.refresh if refresh else get_guava_code
        matrix, field = retrieve(standardized_name)
        code = ClassicalCode(matrix, field)
        code._name = name
        return code

    def get_permutation_automorphism_group(self, *, with_magma: bool = False) -> abstract.Group:
        """Get the permutation automorphism group of this code.

        The permutation automorphism group of a classical linear code is the group of permutations
        of bits that preserve the code space.  For a binary code, it is the automorphism group of
        the code.  For a nonbinary code, it is a subgroup of the automorphism group, which also
        contains maps that multiply bits by nonzero field elements.

        This computation may take a long time.  It may run GAP, install GAP packages, access
        GroupNames.org, or prompt on standard input, or with ``with_magma=True`` prompt for MAGMA
        output on standard input; see help(qldpc.abstract.Group.from_name).
        """
        matrix = self.canonicalized.matrix.view(np.ndarray)

        def get_matrix_str(elements: Sequence[str]) -> str:
            """The parity check matrix, with each entry v written as elements[v]."""
            rows = ("[" + ",".join(elements[value] for value in row) + "]" for row in matrix)
            return "[" + ",".join(rows) + "]"

        # GAP and MAGMA read integers by conventions that differ from those of galois outside prime
        # fields, so write the elements of other fields as these systems do
        if with_magma:
            definition, field_name, elements = _codes.get_magma_field(self.field)
            magma_matrix = f"Matrix({field_name}, {len(matrix)}, {matrix.shape[1]}, "
            magma_matrix += get_matrix_str(elements) + ")"
            # MAGMA's AutomorphismGroup of a nonbinary code is its monomial automorphism group,
            # which acts on n * (q - 1) points, so ask for its PermutationGroup, on n points
            magma_group = f"{definition}PermutationGroup(LinearCode({magma_matrix}));"
            return abstract.Group.from_name(magma_group, from_magma=True)

        warning = (
            "Attempting to compute a permutation automorphism group with GAP, which may take a long"
            " time.  If this calculation takes too long, try computing the group with MAGMA by"
            ' passing the argument "with_magma=True" to the method that needs to compute the group.'
        )

        gap_elements = (
            [str(value) for value in range(self.field.order)]
            if self.field.degree == 1
            else _codes.get_gap_field_elements(self.field)
        )
        code_str = f"CheckMatCode({get_matrix_str(gap_elements)}, GF({self.field.order}))"

        def get_group(gap_function: str) -> abstract.Group:
            """Compute the permutation automorphism group of this code with a GAP/GUAVA function."""
            return abstract.Group.from_name(
                f"{gap_function}({code_str})", warning_to_raise_if_calling_gap=warning
            )

        # For a binary code, the automorphism group is the permutation automorphism group, so try
        # GAP/GUAVA's AutomorphismGroup method, which handles only binary codes, and fall back to
        # its PermutationAutomorphismGroup method if GAP fails to compute that group.
        if self.field is galois.GF2:
            try:
                return get_group("AutomorphismGroup")
            except external.gap.GAPError:
                return get_group("PermutationAutomorphismGroup")
        return get_group("PermutationAutomorphismGroup")

    def get_matrix_automorphism_group(self) -> abstract.Group:
        """Get the automorphism group of the parity check matrix of this code.

        An automorphism of an ``m × n`` parity check matrix ``H`` is a permutation ``p`` of the
        ``m`` checks and ``n`` bits (in that order) that leaves ``H`` invariant, in the sense that
        ``H[p_checks][:, p_bits] == H`` for ``p_checks = p.array_form[:m]`` and
        ``p_bits = [bit - m for bit in p.array_form[m:]]``.  Unlike the permutation automorphism
        group of a code (see :meth:`get_permutation_automorphism_group`), the automorphism group of
        a parity check matrix depends on the choice of parity checks.  The bit permutations of its
        members are permutation automorphisms of this code, and
        :class:`~qldpc.codes.quantum.balanced_product.BalancedProductCode` uses its members to
        construct balanced product codes.  Computing this group requires the optional ``pybliss``
        package, which can be installed with ``pip install 'qldpc[bliss]'``.
        """
        generators = _bliss.get_matrix_automorphism_generators(self.matrix)
        size = sum(self.matrix.shape)
        return abstract.Group(
            *[abstract.GroupMember(perm) for perm in generators or [list(range(size))]]
        )

    def get_known_permutation_automorphism_group(self) -> abstract.Group:
        """Get a group of bit permutations that preserve this code.

        The group is generated by the bit permutations that this code knows:

        - with the optional pybliss package (``pip install 'qldpc[bliss]'``), the bit permutations
          of the automorphisms of the parity check matrix (see
          :meth:`get_matrix_automorphism_group`); and
        - permutations that the construction of this code provides, if any, such as the cyclic
          shifts of a cyclic code.

        Each of these permutations maps the row space of the parity check matrix onto itself, so it
        preserves the code.  For binary codes, the Brouwer-Zimmermann and connected-cluster
        searches of exact distances can use the same permutations to search less.

        The group can be a proper subgroup of the permutation automorphism group of the code, which
        :meth:`get_permutation_automorphism_group` computes with GAP or MAGMA.  Bliss finds only
        permutations that map the parity checks onto themselves, so it can miss permutations of the
        construction, and the group can depend on the parity checks and on whether pybliss is
        installed.

        Returns:
            A group of permutations of the bits ``range(len(self))``, in which a member p maps bit
            j to bit ``p(j)``.  The group is trivial if this code knows no permutations.
        """
        generators = self._known_permutation_automorphisms
        if generators is None:
            return abstract.Group(abstract.GroupMember(list(range(len(self)))))
        return abstract.Group(
            *[abstract.GroupMember(generator.tolist()) for generator in generators]
        )

    @staticmethod
    def stack(codes: Sequence[ClassicalCode]) -> ClassicalCode:
        """Stack the given classical codes.

        The stacked code is obtained by having the input codes act on disjoint sets of bits.
        Stacking two codes with parameters ``[n_1, k_1, d_1]`` and ``[n_2, k_2, d_2]``, for example,
        results in a single code with parameters ``[n_1 + n_2, k_1 + k_2, min(d_1, d_2)]``.
        """
        fields = [code.field for code in codes]
        if len(set(fields)) > 1:
            raise ValueError("Cannot stack codes over different fields")
        matrices = [code.matrix for code in codes]
        return ClassicalCode(scipy.linalg.block_diag(*matrices), field=fields[0].order)

    def punctured(self, bits: Collection[int]) -> ClassicalCode:
        """Delete the specified bits from a code.

        To delete bits from a code, we can remove the corresponding columns from its generator
        matrix (whose rows span the code).

        Puncturing a code is equivalent to shortening its dual code (Prop. 2.5 of arXiv:2308.15746).
        Shortening a code at a bit keeps only the code words that are zero at that bit.  To shorten
        a code at a bit, we can
        (1) row-reduce the generator matrix at that bit,
        (2) delete the pivot row for that bit, and then
        (3) delete the column for that bit.

        Since we represent codes by their parity check matrices, it's computationally cheaper for us
        to modify parity check matrices (without converting to/from generator matrices).
        Altogether, we puncture this code by shortening its dual code, applying the shortening steps
        above to the parity check matrix of the code.
        """
        new_matrix = self.matrix.copy()
        for bit in reversed(_get_sorted_unique_bits(bits, len(self))):
            nonzero_rows = np.flatnonzero(new_matrix[:, bit])
            if nonzero_rows.size:
                pivot_row, rows_to_reduce = nonzero_rows[0], nonzero_rows[1:]
                if rows_to_reduce.size:
                    if self.field is galois.GF2:
                        new_matrix[rows_to_reduce] -= new_matrix[pivot_row]
                    else:
                        prefactors = new_matrix[rows_to_reduce, bit] / new_matrix[pivot_row, bit]
                        rows_to_subtract = np.outer(prefactors, new_matrix[pivot_row])
                        new_matrix[rows_to_reduce] -= rows_to_subtract
                new_matrix = np.delete(new_matrix, pivot_row, axis=0).view(self.field)
            new_matrix = np.delete(new_matrix, bit, axis=1).view(self.field)
        return ClassicalCode(new_matrix)

    def shortened(self, bits: Collection[int]) -> ClassicalCode:
        """Shorten a code to the words that are zero on the specified bits, and delete those bits.

        Shortening a code is equivalent to puncturing the dual code; see the docstring for
        ClassicalCode.punctured for additional information.

        Altogether, to shorten this code at the given bits, we remove the corresponding columns from
        its parity check matrix.
        """
        bits = _get_sorted_unique_bits(bits, len(self))
        new_matrix = np.delete(self.matrix, bits, axis=1).view(self.field)
        return ClassicalCode(new_matrix)

    def get_logical_error_rate_func(
        self,
        num_samples: int,
        max_error_rate: float = 0.1,
        *,
        min_error_weight: int = 1,
        decoder: decoders.DecoderInput = None,
        seed: np.random.Generator | int | None = None,
        **decoder_kwargs: Any,  # DEPRECATED: see qldpc._deprecations
    ) -> ErrorRateFunc:
        """Construct a function from physical --> logical error rate in a code capacity model.

        Alongside the logical error rate, the constructed function returns an uncertainty in that
        rate: a posterior standard deviation covering statistical error alone.  An error bar that
        also covers the errors too heavy for the sample budget to have reached is asymmetric, and
        should be drawn from ``max(value - error - func.truncation_error_bound(p), 0)`` up to
        ``value + error``, because such errors are all treated as failures, which makes the rate a
        high estimate.  See help(qldpc.codes.ErrorRateFunc).

        If the decoder is known to correct every error of weight below min_error_weight, saying so
        skips sampling those weights and drops their contribution to the reported uncertainty, which
        otherwise dominates that uncertainty at small physical error rates while carrying no
        information.  The claim is taken on trust and understates the reported failure or discard
        rate if it is false; it is a claim about the decoder rather than about the code, and cannot
        be read off the code distance.  See help(qldpc.codes.ErrorRateFunc) for the full caveats.

        The physical error rate provided to the constructed function is the probability with which
        each bit experiences an error, which is a bit flip for a binary code, and adds a uniformly
        random nonzero field element otherwise.  The constructed function will throw an error if
        given a physical error rate larger than max_error_rate.

        The logical error rate returned by the constructed function is the probability that a code
        error (obtained by sampling independent errors on all bits) is decoded incorrectly, given
        that the decoder does not discard it.  Without discards, it is simply the probability that
        the code error is decoded incorrectly.

        Here each error location is an observable, so decoding succeeds only if the decoder predicts
        the error at every location.  Pass a decoder specification such as ``decoders.bp_osd(...)``
        as ``decoder=``.  With no specification, the default is BP+OSD for binary codes and GUF
        otherwise.  For a binary code, a specification that predicts observables natively is built
        as an observable decoder for the code-capacity detector error model, which has one error
        mechanism per bit.  If that build raises a ValueError, an ObservableDecodingFallbackWarning
        is emitted and the specification decodes errors instead; wrap it as
        ``decoders.from_matrix(spec.build)`` to select error decoding explicitly.  A Sinter-style
        decoder is compiled for the same detector error model.  A prebuilt error decoder must decode
        the parity-check matrix of this code, and a prebuilt observable decoder must be built for
        the syndromes and observables of this code.

        The basic idea in this method, written here for a decoder that never discards, is to think
        of the fidelity

            ``F(p) = 1 - logical_error_rate(p)``

        as a function of the physical error rate p, and decompose

            ``F(p) = sum_k q_k(p) F_k``,

        where

            ``q_k(p) = (n choose k) p**k (1-p)**(n-k)``

        is the probability of a weight-k error (here n is total number of bits in the code), and
        ``F_k`` is the probability with which a weight-k error is corrected by the decoder.
        Importantly, ``F_k`` is independent of p.  We therefore use our sample budget to compute
        estimates of ``F_k`` (according to some allocation of samples to each weight k, which
        depends on the max_error_rate), and then recycle the values of ``F_k`` to compute each
        ``F(p)``.

        There is one more minor trick, which is that we can use the fact that ``F_0 = 1`` to
        simplify

            ``F(p) = q_0(p) + sum_(k>0) q_k(p) F_k``.

        We thereby only need to sample errors of weight ``k > 0``, or of weight
        ``k >= min_error_weight`` when a caller sets that higher, since ``F_k = 1`` for every weight
        declared to be decoded perfectly.  The sum runs only as far as the heaviest weight the
        budget reached, and ``F_k = 0`` is assumed above that.

        With a decoder that discards, ``F_k`` is instead the probability that a weight-k error is
        corrected or discarded, and the reported rate is ``(1 - F(p)) / (1 - D(p))``, where ``D(p)``
        is the discard rate; see help(qldpc.codes.ErrorRateFunc).

        Args:
            num_samples: The total number of errors to sample, apportioned among error weights
                according to their largest probabilities at physical error rates up to
                max_error_rate.  Every sampled weight gets at least one sample, so a small budget
                spread over many weights can be exceeded.
            max_error_rate: The largest physical error rate at which the constructed function can
                be evaluated.  Default: 0.1.
            min_error_weight: The smallest error weight to sample; lighter errors are taken on
                trust to be decoded perfectly, as explained above.  Default: 1.
            decoder: A decoder specification such as ``decoders.bp_osd(...)``, a Sinter-style
                decoder, a prebuilt decoder, or None to select the default, as explained above.
            seed: An integer to seed a local random number generator for sampling errors, or a
                numpy.random.Generator to use (and advance).  If None (the default), sampling uses
                NumPy's global random number generator.  Decoder randomness is separate.
            **decoder_kwargs: Deprecated decoder-selection options; pass a specification as
                ``decoder=`` instead.

        Returns:
            An ErrorRateFunc that maps a physical error rate to a logical error rate and its
            uncertainty, or with ``discard_rate=True`` to a discard rate and its uncertainty.
        """
        if decoder_kwargs:  # DEPRECATED: see qldpc._deprecations
            decoder = merge_legacy_decoder_args(self.matrix, decoder, decoder_kwargs)
        code_capacity_decoder = get_code_capacity_decoder(self.matrix, None, decoder)

        # sample errors of fixed weight and record failure/discard counts
        return ErrorRateFunc.from_sampler(
            functools.partial(
                self._sample_failure_and_discard_counts,
                decoder=code_capacity_decoder,
                rng=None if seed is None else np.random.default_rng(seed),
            ),
            num_samples,
            len(self),
            max_error_rate,
            min_error_weight,
        )

    def _get_permutation_automorphisms(self) -> npt.NDArray[np.int_] | None:
        """Generators of a group of bit permutations that preserve this code, if known.

        Subclasses whose construction comes with such a group return an array of its generators.
        Row ``i`` of the array maps bit ``j`` to bit ``row[j]``.  Each generator maps the row space
        of the parity check matrix onto itself.  Together with the permutations that bliss finds
        (see ``_known_permutation_automorphisms``), these generators generate the group of
        :meth:`get_known_permutation_automorphism_group`.  Exact distance searches of binary codes
        can use the same permutations to search less.
        """
        return None

    @functools.cached_property
    def _known_permutation_automorphisms(self) -> npt.NDArray[np.int_] | None:
        """Generators of a group of bit permutations that preserve this code, or None.

        With the optional pybliss package, bliss finds the automorphisms of the parity check matrix,
        each of which permutes the checks and the bits and leaves the matrix unchanged.  So its bit
        permutation maps the row space of the parity check matrix onto itself.

        The result holds these bit permutations, followed by the generators from
        ``_get_permutation_automorphisms``, without repeats or the identity, in an array whose row
        ``i`` maps bit ``j`` to bit ``row[j]``.  The result is None if there are no generators.

        Raises:
            ValueError: If a generator from ``_get_permutation_automorphisms`` does not map the row
                space of the parity check matrix onto itself.
        """
        found = []
        if _bliss.is_installed():
            matrix = self.matrix.view(np.ndarray).astype(int)
            if bliss_generators := _bliss.get_matrix_automorphism_generators(matrix):
                found.append(np.array(bliss_generators, dtype=int)[:, len(matrix) :] - len(matrix))
        return _combine_automorphisms(
            found,
            self._get_permutation_automorphisms(),
            self.matrix,
            len(self),
            f"{type(self).__name__}._get_permutation_automorphisms",
        )

    def _sample_failure_and_discard_counts(
        self,
        error_weight: int,
        num_samples: int,
        decoder: CodeCapacityDecoder,
        rng: np.random.Generator | None,
    ) -> tuple[int, int]:
        """Sample and correct errors of a fixed weight.

        Return logical error and discard counts.
        """
        num_failures = 0
        num_discards = 0
        choice = np.random.choice if rng is None else rng.choice
        for _ in range(num_samples):
            # construct an error
            error_locations = choice(range(len(self)), size=error_weight, replace=False)
            error = self.field.Zeros(len(self))
            error[error_locations] = choice(self.field.elements[1:], size=error_weight)

            # decode the error
            failure, erasure = decoder.get_failure_and_erasure(error)
            num_failures += failure
            num_discards += erasure

        return num_failures, num_discards


def _get_sorted_unique_bits(bits: Collection[int], num_bits: int) -> list[int]:
    """Sort and deduplicate bit indices, rejecting any outside of range(num_bits)."""
    if invalid := sorted({bit for bit in bits if not 0 <= bit < num_bits}):
        raise ValueError(f"Bit indices must lie in range({num_bits}); invalid indices: {invalid}")
    return sorted(set(bits))


####################################################################################################
# quantum codes


class QuditCode(AbstractCode):
    """Quantum code for Galois qudits with dimension ``q = p^m`` for prime p and integer m.

    A QuditCode is initialized from a parity check matrix H whose rows represent Pauli strings.  If
    all of these Pauli strings commute, then the QuditCode is a stabilizer code, and the rows of H
    are generators of the code's stabilizer group.  Otherwise, the QuditCode is a subsystem code,
    which is equivalent to a stabilizer code in which some logical qudits are promoted to "gauge
    qudits".  In this case, the rows of H are generators of the code's gauge group.

    More specifically, for a QuditCode with block length num_qudits, each row of H is a symplectic
    vector P = ``[P_x|P_z]`` of length ``2 * num_qudits``, where each of ``P_x`` and ``P_z`` are
    vectors of length num_qudits that indicate the support of X-type and Z-type Pauli operators on
    the physical qudits of the QuditCode.  If ``P_x[j] = r_x`` and ``P_z[j] = r_z``, where ``r_x``
    and ``r_z`` are elements of the Galois field ``GF(q)`` (for example, ``GF(2) ~ {0, 1}`` for
    qubits), then the Pauli string P addresses physical qudit j by the qudit operator
    ``X(r_x) Z(r_z)``, where

    - ``X(r) = sum_{k=0}^{q-1} |k+r><k|`` is a shift operator, and
    - ``Z(r) = sum_{k=0}^{q-1} w^{k r} |k><k|`` is a phase operator, with ``w = exp(2 pi i / q)``.

    Here r and k are not integers, but elements of the Galois field ``GF(q)``, which has special
    rules for addition and multiplication when q is not a prime number.

    The matrix H is a "parity check matrix" in the sense that its null space with respect to the
    symplectic inner product ``⟨P,Q⟩_s = P_x @ Q_z - P_z @ Q_x = P @ symplectic_conjugate(Q)`` is
    the space of logical Pauli operators of the QuditCode.

    ``is_subsystem_code`` records whether the parity checks fail to commute, making this a subsystem
    code.  If omitted, it is computed when first needed.  An explicit ``True`` is a trusted hint,
    not verified.  A stabilizer code treated as a subsystem code has no gauge qudits and the same
    distances, but functions and methods that reject subsystem codes, such as memory experiments,
    reject it too.  An explicit ``False`` is verified, and raises a ValueError if some parity checks
    do not commute.

    References:

    - https://errorcorrectionzoo.org/c/galois_into_galois
    - https://errorcorrectionzoo.org/c/galois_stabilizer
    - https://errorcorrectionzoo.org/c/oecc
    - https://www.youtube.com/watch?v=JWg4zrNAF-g
    """

    _stabilizer_ops: galois.FieldArray | None = None
    _gauge_ops: galois.FieldArray | None = None
    _logical_ops: galois.FieldArray | None = None
    _is_subsystem_code: bool | None = None

    def __init__(
        self,
        matrix: AbstractCode | IntegerArray | Sequence[Sequence[int]],
        field: int | type[galois.FieldArray] | None = None,
        *,
        is_subsystem_code: bool | None = None,
    ) -> None:
        """Construct a qudit code from a parity check matrix over a finite field."""
        super().__init__(matrix, field)

        if isinstance(matrix, QuditCode):
            self._stabilizer_ops = matrix._stabilizer_ops
            self._gauge_ops = matrix._gauge_ops
            self._logical_ops = matrix._logical_ops
            self._is_subsystem_code = matrix._is_subsystem_code
            if matrix._is_subsystem_code and is_subsystem_code is False:
                raise ValueError("is_subsystem_code=False contradicts the subsystem code provided")

        if is_subsystem_code:
            self._is_subsystem_code = True
        elif is_subsystem_code is not None and self.is_subsystem_code:
            raise ValueError("is_subsystem_code=False, but some parity checks do not commute")

    def __eq__(self, other: object) -> bool:
        """Equality test between two code instances."""
        return (
            isinstance(other, QuditCode)
            and self.field is other.field
            and np.array_equal(self.matrix, other.matrix)
        )

    def __str__(self) -> str:
        """Human-readable representation of this code."""
        text = f"{self.name} on {len(self)}"
        if self.field is galois.GF2:
            text += " qubits"
        else:
            text += f" qudits over {self.field_name}"
        text += f", with parity check matrix\n{self.matrix}"
        return text

    @property
    def is_subsystem_code(self) -> bool:
        """Is this code a subsystem code?

        That is, do some parity checks fail to commute with each other?
        """
        if self._is_subsystem_code is None:
            self._is_subsystem_code = bool(
                np.any(self.matrix @ math.symplectic_conjugate(self.matrix).T)
            )
        return self._is_subsystem_code

    @functools.cached_property
    def canonicalized(self) -> QuditCode:
        """The same code with its parity matrix in reduced row echelon form."""
        # Row-reduce the parity matrix, unless it is already reduced, and record the subsystem flag
        # and, for a stabilizer code, the dimension, which the rank gives.
        if self._is_canonicalized:
            return self
        is_subsystem_code = self.is_subsystem_code
        matrix = _get_row_space(self.matrix)
        code = QuditCode(matrix, self.field)
        code._is_subsystem_code = is_subsystem_code  # known, so not re-verified
        if not is_subsystem_code:
            code._dimension = len(code) - len(matrix)

        # Keep the known distance, distance bound, and operators, which row reduction leaves
        # unchanged, and mark the code as reduced.
        code._distance = self._distance
        code._distance_bound = self._distance_bound
        code._stabilizer_ops = self._stabilizer_ops
        code._gauge_ops = self._gauge_ops
        code._logical_ops = self._logical_ops
        code._is_canonicalized = True
        return code

    @functools.cached_property
    def graph(self) -> TannerGraph:
        """Tanner graph of this code."""
        return nx.freeze(TannerGraph.from_matrix(self.matrix, symplectic=True))

    def maybe_to_css(self) -> QuditCode:
        """Try to convert this QuditCode into a CSSCode.

        Return self if we fail.
        """
        # Split the checks into X and Z checks, unless some check has both.
        matrix_x = self.matrix[:, : len(self)]
        matrix_z = self.matrix[:, len(self) :]
        xs = np.any(matrix_x, axis=1)
        zs = np.any(matrix_z, axis=1)
        if np.any(xs & zs):
            return self
        code = CSSCode(matrix_x[xs], matrix_z[zs])

        # Keep the known subsystem flag, dimension, distance, and distance bound.
        code._is_subsystem_code = self._is_subsystem_code  # known, so not re-verified
        code._dimension = self._dimension
        code._distance = self._distance
        code._distance_bound = self._distance_bound
        return code

    def to_css(self) -> CSSCode:
        """Try to convert this QuditCode into a CSSCode.

        Throw an error if we fail.
        """
        code = self.maybe_to_css()
        if not isinstance(code, CSSCode):
            raise TypeError(
                "Failed to convert a QuditCode into a CSSCode."
                "\nSome parity checks have both X and Z support:"
                f"\n{self}"
            )
        return code

    def maybe_to_swel(self) -> QuditCode:
        """Try to convert this QuditCode into a CSSCode with SWEL logical operators.

        Return self if we fail.
        """
        code = self.maybe_to_css()
        if not isinstance(code, CSSCode) or not code.is_swel:
            return self
        return code.set_swel_logical_ops()

    def to_swel(self) -> CSSCode:
        """Convert this QuditCode into a CSSCode with SWEL logical operators.

        Throw an error if we fail.
        """
        return self.to_css().set_swel_logical_ops()

    def get_syndrome_subgraphs(self, *, strategy: str = "smallest_last") -> tuple[nx.DiGraph, ...]:
        """Sequence of subgraphs of the Tanner graph that induces a syndrome extraction sequence.

        This contract is defined only for stabilizer codes.  Subsystem-code gauge checks need a
        separate gauge-fixing schedule and therefore are rejected explicitly.

        Every edge of the Tanner graph is associated with a two-qubit gate that needs to be applied
        to "write" parity checks onto ancilla qubits (i.e., for syndrome extraction).  The sequence
        of subgraphs returned by this method induces a (possibly partial) ordering on these gates,
        which is used by qldpc.circuits.EdgeColoring to construct a syndrome measurement circuit.

        Subclasses of QuditCode can override this method to define a code-specific syndrome
        measurement sequence, so long as the following requirements are satisfied:

        1. Any pair of subgraphs must be edge-disjoint.
        2. Every edge of the Tanner graph of the code must belong to one of the subgraphs.  Vertices
           need not be covered: an isolated vertex, be it a check that addresses no qudits or a
           qudit that no check addresses, has no two-qubit gate to schedule.
        3. For every subgraph, all two-qubit gates associated with its edges must commute.
        4. The sequence of subgraphs must correspond to a valid syndrome extraction circuit.

        The sequence here colors parity checks in such a way that any two parity checks with
        overlapping support have different colors.  Each color induces a subgraph of all edges
        incident to that color.  These subgraphs are returned in arbitrary order.

        Args:
            strategy: The strategy used by nx.greedy_color to color parity checks.  Default:
                "smallest_last".
        """
        if self.is_subsystem_code:
            raise ValueError("Syndrome subgraphs are undefined for subsystem codes")
        # build a graph whose vertices are checks, and edges connect checks with overlapping support
        check_graph = nx.Graph()
        # seed every check that appears in the Tanner graph, so that a check whose support overlaps
        # no other check still gets colored (and its edges collected) below
        check_graph.add_nodes_from(node for node in self.graph if not node.is_data)
        for qubit in range(len(self)):
            data_node = Node(qubit, is_data=True)
            check_nodes = self.graph.predecessors(data_node)
            check_graph.add_edges_from(itertools.combinations(check_nodes, 2))
        coloring = nx.greedy_color(check_graph, strategy)

        # collect all edges incident to each color, and return the corresponding subgraphs
        color_to_edges: dict[int, list[tuple[Node, Node]]] = collections.defaultdict(list)
        for check_node, color in coloring.items():
            color_to_edges[color].extend(self.graph.edges(check_node))
        return tuple(self.graph.edge_subgraph(edges) for edges in color_to_edges.values())

    def get_strings(self) -> list[str]:
        """Parity checks checks of this code, represented by strings."""
        _Pauli = Pauli if self.field is galois.GF2 else QuditPauli

        matrix = self.matrix.reshape(self.num_checks, 2, self.num_qudits)
        checks = []
        for check in range(self.num_checks):
            ops = []
            for qudit in range(self.num_qudits):
                val_x = matrix[check, Pauli.X, qudit]
                val_z = matrix[check, Pauli.Z, qudit]
                vals_xz = (val_x, val_z)
                ops.append(str(_Pauli(vals_xz)))
            checks.append(" ".join(ops))
        return checks

    @staticmethod
    def from_strings(
        checks: Sequence[str], field: int | type[galois.FieldArray] | None = None
    ) -> QuditCode:
        """Construct a QuditCode from the provided parity checks.

        Strings such as "Z_YX" and "Z I Y X" are both recognized, but a string like "ZI Y X" is not.

        Pauli-X/Y/Z operators for qudit codes with ``field > 2`` must be annotated by an element of
        the Galois field ``GF(field)``, such as "Z(1) _ Y(3) X(2)".  In this case "Y(a)" is an alias
        for "X(a)*Z(a)", and strings such as "Z(1) _ X(1)*Z(3) X(2)" are also valid.
        """
        field = resolve_field(field)
        operator: type[Pauli | QuditPauli] = Pauli if field is galois.GF2 else QuditPauli

        def parse_check(check: str) -> list[str]:
            check = check.replace("_", "I")
            if all(char in ["I", "X", "Y", "Z"] for char in check):
                check = " ".join(check)
            return check.split()

        if not checks:
            raise ValueError("Cannot build a QuditCode from an empty collection of parity checks")

        check_ops = [parse_check(check) for check in checks]

        num_checks = len(checks)
        num_qudits = len(check_ops[0])
        matrix = np.zeros((num_checks, 2, num_qudits), dtype=int)
        for index, check_op in enumerate(check_ops):
            if len(check_op) != num_qudits:
                raise ValueError(
                    f"Parity checks 0 and {index} have different lengths"
                    f" ({num_qudits} and {len(check_op)})"
                )
            for qudit, op in enumerate(check_op):
                matrix[index, :, qudit] = operator.from_string(op).value

        return QuditCode(matrix.reshape(num_checks, 2 * num_qudits), field)

    @staticmethod
    def from_qecdb_id(code_id: str, *, refresh: bool = False) -> QuditCode:
        """Retrieve a code by ID from qecdb.org.

        This method queries QECDB's API at https://qecdb.org, so it requires network access.  The
        code is a CSSCode if QECDB marks it as CSS, and it remembers the distance that QECDB
        reports, if any.  Retrieved data is cached on disk, in qLDPC's user cache directory, so it
        persists between sessions: later calls with the same ID return the cached data without
        accessing the network, even if QECDB has changed since, unless they pass ``refresh=True``.

        Args:
            code_id: The ID of the code on qecdb.org.
            refresh: If True, retrieve the latest data from QECDB even if data for this ID is
                cached, and replace the cached data.

        Raises:
            RuntimeError: If qecdb.org cannot be accessed.
            ValueError: If QECDB has no stabilizer data for the code.
        """
        get_qecdb_code = _codes.get_qecdb_code
        retrieve = get_qecdb_code.refresh if refresh else get_qecdb_code
        strings, distance, is_css = retrieve(code_id)
        code = QuditCode.from_strings(strings, field=2)
        if is_css:
            code = code.to_css()
        code._distance = distance
        return code

    @staticmethod
    def from_qldpc_challenge_id(code_id: str, *, refresh: bool = False) -> QuditCode:
        """Retrieve a code by ID from the Unitary Foundation qLDPC Challenge.

        This method fetches the data that the challenge publishes at
        https://unitaryfoundation.github.io/qldpc-challenge/codes/, so it requires network access.
        The code is a CSSCode if the challenge lists it as CSS.  The code remembers the upper bounds
        on distance from its submission, but a submitted distance is only an upper bound, so the
        exact distance is recorded only if the challenge has certified it.  Until then the distance
        is unknown (``None``), and :meth:`get_distance` computes it when asked.  Retrieved data is
        cached on disk, in qLDPC's user cache directory, so it persists between sessions: later
        calls with the same ID return the cached data without accessing the network, and so miss a
        distance that the challenge has certified since, unless they pass ``refresh=True``.

        Args:
            code_id: The ID of the code in the qLDPC Challenge.
            refresh: If True, retrieve the latest data from the challenge even if data for this ID
                is cached, and replace the cached data.

        Raises:
            RuntimeError: If the challenge data cannot be accessed.
            ValueError: If the challenge data for the code cannot be parsed.
        """
        get_challenge_code = _codes.get_qldpc_challenge_code
        retrieve = get_challenge_code.refresh if refresh else get_challenge_code
        matrix, distance, is_css, distance_bounds = retrieve(code_id)
        code = QuditCode(matrix)
        if is_css:
            css_code = code.to_css()
            css_code._distance_bound_x, css_code._distance_bound_z = distance_bounds
            code = css_code
        else:
            (code._distance_bound,) = distance_bounds
        code._distance = distance
        return code

    def __len__(self) -> int:
        """The block length of this code."""
        return self.matrix.shape[1] // 2

    @property
    def num_qudits(self) -> int:
        """Number of data qudits in this code."""
        return len(self)

    @property
    def num_qubits(self) -> int:
        """Number of data qubits in this code."""
        if self.field is not galois.GF2:
            raise ValueError(
                "You asked for the number of qubits in this code, but this code is built out of "
                f"{self.field.order}-dimensional qudits.  Try calling"
                f" {type(self).__name__}.num_qudits."
            )
        return len(self)

    def get_weight(self) -> int:
        """Compute the weight of the largest parity check, or 0 if there are no parity checks."""
        matrix_x = self.matrix[:, : len(self)].view(np.ndarray)
        matrix_z = self.matrix[:, len(self) :].view(np.ndarray)
        return int(np.max(np.count_nonzero(matrix_x | matrix_z, axis=1), initial=0))

    def get_logical_ops(
        self, pauli: PauliXZLike | None = None, *, recompute: bool = False, symplectic: bool = True
    ) -> galois.FieldArray:
        """Basis of nontrivial logical Pauli operators for this code.

        Logical operators are represented by a matrix logical_ops with shape ``(2 * k, 2 * n)``,
        where k and n are, respectively, the numbers of logical and physical qudits in this code.
        Each row of logical_ops is a vector that represents a logical operator.  The first
        (respectively, second) n entries of this vector indicate the support of _physical_ X-type
        (respectively, Z-type) operators.  Similarly, the first (second) k rows correspond to
        _logical_ X-type (Z-type) operators.  The logical operators at rows j and ``j+k`` are dual
        to each other, which is to say that the logical operator at row j commutes with the logical
        operators in all other rows except row ``j+k``.

        If this method is passed a pauli operator (Pauli.X or Pauli.Z), it returns only the logical
        operators of that type.

        For a non-subsystem code, logical X-type operators have X-support and may additionally have
        Z-support, while logical Z-type operators have only Z-support and no X-support.  These
        logical operators are constructed with a method similar to that in Section 4.1 of
        Gottesman's thesis (arXiv:9705052): fix the values of the logical operator matrix in the GL
        sector of the parity check matrix when written in standard form (see
        QuditCode.get_standard_form_data), and fill in the remaining entries of the logical operator
        matrix as required by commutation constraints.

        For a subsystem code, logical operators are constructed as a symplectic basis of the gauge
        group's centralizer, whose symplectic radical is the stabilizer group.  These logical
        operators make no guarantees on their physical support.  They are bare: they commute with
        every gauge operator, so they can be heavier than the distance, which is dressed (see
        get_distance).

        The symplectic argument is provided for compatibility with CSSCode.get_logical_ops, and must
        always be True for a non-CSS code.  CSSCode defaults it to False, which keeps only the
        columns of the given Pauli type, so callers that may receive a CSSCode should pass
        ``symplectic=True`` to get symplectic vectors from any code.
        """
        _require_symplectic(symplectic)
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)

        # if requested, retrieve logical operators of one type only
        if pauli is not None:
            ops = self.get_logical_ops(recompute=recompute)
            return ops.reshape(2, len(ops) // 2, 2 * len(self))[pauli]

        # return logical operators if known and not asked to recompute
        if not (self._logical_ops is None or recompute):
            return _mark_read_only(self._logical_ops)

        # For a subsystem code, extract the logical operators as a symplectic basis of the gauge
        # group's centralizer C(G): the operators commuting with every gauge generator.  The
        # symplectic radical of C(G) is the stabilizer group, so a symplectic (hyperbolic) basis of
        # C(G) is exactly the k dual pairs of logical operators.
        if self.is_subsystem_code:
            centralizer = math.symplectic_conjugate(self.canonicalized.matrix).null_space()
            logical_ops, _radical = math.symplectic_gram_schmidt(
                centralizer, promise_full_rank=True
            )
            self._logical_ops = logical_ops
            return _mark_read_only(self._logical_ops)

        # construct the standard-form parity check matrix
        (
            matrix,
            qudit_locs,
            (rows_sx, _rows_gx, rows_sz, _rows_gz),
            (cols_sx, _cols_gx, cols_lx, cols_sz, _cols_gz, cols_lz),
        ) = self.get_standard_form_data()
        matrix_x = matrix[:, 0, :]
        matrix_z = matrix[:, 1, :]

        # X/Z support of X/Z logical operators, as column vectors
        logicals_xx = self.field.Zeros((len(self), self.dimension))
        logicals_zz = self.field.Zeros((len(self), self.dimension))

        # "seed" the logical operators in the GL sector
        logicals_xx[cols_lz] = self.field.Identity(self.dimension)
        logicals_zz[cols_lx] = self.field.Identity(self.dimension)

        # fill in remaining entries by enforcing parity check constraints
        logicals_xx[cols_sz] = -matrix_z[rows_sz] @ logicals_xx
        logicals_zz[cols_sx] = -matrix_x[rows_sx] @ logicals_zz

        # Z support of X-type logicals, as column vectors
        logicals_xz = self.field.Zeros((len(self), self.dimension))
        logicals_xz[cols_lx] = self.field.Identity(self.dimension)
        logicals_xz[cols_sx] = -matrix_x[rows_sx] @ logicals_xz + matrix_z[rows_sx] @ logicals_xx

        # full X and Z logicals as row vectors
        logicals_x = np.vstack([logicals_xx, logicals_xz]).T
        logicals_z = np.vstack([np.zeros_like(logicals_zz), logicals_zz]).T

        # move qudits back to their original locations
        permutation = np.argsort(qudit_locs)
        logicals_x = _permute_qudits(logicals_x, permutation, len(self))
        logicals_z = _permute_qudits(logicals_z, permutation, len(self))
        logical_ops = np.vstack([logicals_x, logicals_z]).view(self.field)

        self._logical_ops = logical_ops
        return _mark_read_only(logical_ops)

    def get_standard_form_data(
        self,
    ) -> tuple[
        npt.NDArray[np.int_],  # standard-form matrix, with shape (-1, 2, len(self))
        npt.NDArray[np.int_],  # qudit locations
        tuple[slice, slice, slice, slice],  # row sectors
        tuple[slice, Slice, Slice, slice, Slice, Slice],  # column sectors
    ]:
        """Construct the standard form of the parity check matrix with Gaussian elimination.

        The standard form of the parity check is the block matrix::

            ⌈  I   ·   ·   ·  |  ·   ·   ·   ·  ⌉ S_X --> rows_sx (X-type stabilizers)
            |      ·   I   ·  |  ·   ·   ·   ·  | G_X --> rows_gx (X-type gauge ops)
            |                 |  ·   I   ·   ·  | S_Z --> rows_sz (Z-type stabilizers)
            ⌊                 |  ·       I   ·  ⌋ G_Z --> rows_gz (Z-type gauge ops)
              S_X S_Z G_X L_X   S_X S_Z G_Z L_Z
               |   |   |   |     |   |   |   |
               |   |   |   |     |   |   |   └----------> cols_lz (~ number of logical qudits)
               |   |   |   |     |   |   └--------------> cols_gz (Z-type gauge pivots)
               |   |   |   |     |   └------------------> cols_sz (Z-type stabilizer pivots)
               |   |   |   |     └----------------------> cols_sx (X-type stabilizer pivots)
               |   |   |   └----------------------------> cols_lx (~ number of logical qudits)
               |   |   └--------------------------------> cols_gx (X-type gauge pivots)
               |   └------------------------------------> cols_sz (Z-type stabilizer pivots)
               └----------------------------------------> cols_sx (X-type stabilizer pivots)

        Here I is an identity matrix of an appropriate size, and dots (·) indicate nonzero blocks of
        the matrix.  Each row sector is associated with sets of linearly independent stabilizers or
        gauge operators, though the gauge operators are generally not necessarily sorted into
        conjugate pairs (as in self.get_gauge_ops() and self.get_logical_ops()).

        For convenience, the standard-form matrix is returned with shape (-1, 2, len(self)), such
        that, for example, ``matrix[r, 1, :]`` indicates the Pauli-Z support of parity check r.

        In addition to the standard-form matrix, this method returns a 1-D array qudit_locs, for
        which ``qudit_locs[j]`` is the location of qudit j in the standard-form matrix.  The
        original parity check matrix (modulo elementary row operations and array reshaping) is
        matrix[:, :, np.argsort(qudit_locs)].  As a sanity check, the following test should pass::

            matrix_2d = matrix[:, :, np.argsort(qudit_locs)].reshape(-1, 2 * len(self))
            assert np.array_equal(matrix_2d.row_space(), self.canonicalized.matrix)

        Finally, this method also returns slices (index sets) for all row and column sectors, which
        enables selecting blocks of the parity check matrix with, say,
        ``matrix[rows_sx, 1, cols_lz]``.

        One subtlety to note is that columns of the standard-form matrix may not be in the same
        order as that suggested by the visualization above, but blocks retrieved by the index sets
        are guaranteed to be consistent with the placement of identity matrices, which is to say
        that each of::

            matrix[rows_sx, 0, cols_sx]
            matrix[rows_gx, 0, cols_gx]
            matrix[rows_sz, 1, cols_sz]
            matrix[rows_gz, 1, cols_gz]

        is guaranteed to be an identity matrix.
        """
        if self.is_subsystem_code:
            return self._get_subsystem_standard_form_data()
        return self._get_stabilizer_standard_form_data()

    def set_logical_ops(
        self,
        logical_ops: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        *,
        skip_validation: bool = False,
    ) -> Self:
        """Set the logical operators of this code to the provided logical operators."""
        logical_ops = np.array(logical_ops).view(self.field)
        if not skip_validation:
            dimension = len(logical_ops) // 2
            # A valid logical basis has symplectic Gram matrix equal to the block anti-diagonal
            # [[0, I], [-I, 0]]: the X-type logicals mutually commute, the Z-type logicals mutually
            # commute, and logical j anticommutes only with its dual logical j + dimension.
            gram = logical_ops @ math.symplectic_conjugate(logical_ops).T
            expected_gram = self.field.Zeros((2 * dimension, 2 * dimension))
            expected_gram[:dimension, dimension:] = self.field.Identity(dimension)
            expected_gram[dimension:, :dimension] = -self.field.Identity(dimension)
            if not np.array_equal(gram, expected_gram):
                raise ValueError("The given logical operators have incorrect commutation relations")
            if np.any(self.matrix @ math.symplectic_conjugate(logical_ops).T):
                raise ValueError("The given logical operators violate parity checks")
            if dimension != self.dimension:
                raise ValueError("An incorrect number of logical operators was provided")
        self._logical_ops = logical_ops
        self._dimension = len(logical_ops) // 2
        return self

    def set_logical_ops_x(
        self,
        logicals_ops_x: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        *,
        skip_validation: bool = False,
    ) -> Self:
        """Set the X-type logical operators of this code.

        Determine suitable Z-type logical operators automatically.  This choice is unique mod
        stabilizers.

        Let (Kx, Kz) and (Lx, Lz) denote the matrices of "old" and "new" logical operators of this
        code, each with shape ``(k, 2*n)``.  We know Kx, Kz, and Lx.  To find a suitable choice of
        Lz, we write
        (1) ``Lz = M @ Kz`` for some basis-change matrix ``M in GL(k)``, and note that
        (2) ``Lz @ Ω.T @ Lx.T = I_k``.
        Here Ω is the symplectic form, and ``I_k`` is the ``k × k`` identity matrix.

        Plugging (1) into (2), we find ``M = (Kz @ Ω.T @ Lx.T)**-1``, and in turn plug M into (1) to
        get ``Lz = (Kz @ Ω.T @ Lx.T)**-1 @ Kz``.

        The X-type logical operators are given by a matrix with shape ``(k, 2*n)``.  As a
        convenience, a matrix with shape ``(k, n)`` is also accepted, in which case its entries are
        taken to be the X-type support of X-only logical operators (that is, with zero Z-type
        support).
        """
        logicals_ops_x = np.asanyarray(logicals_ops_x).view(self.field)
        self._validate_logical_ops_shape(logicals_ops_x)
        if logicals_ops_x.shape[1] == len(self):
            # the given logical operators have only X-type support
            logicals_ops_x = np.hstack(
                [logicals_ops_x, self.field.Zeros((self.dimension, len(self)))]
            ).view(self.field)
        old_logicals_z = self.get_logical_ops(Pauli.Z, symplectic=True)
        basis_change = np.linalg.inv(math.symplectic_conjugate(old_logicals_z) @ logicals_ops_x.T)
        new_logicals_z = basis_change @ old_logicals_z
        return self.set_logical_ops(
            np.vstack([logicals_ops_x, new_logicals_z]), skip_validation=skip_validation
        )

    def set_logical_ops_z(
        self,
        logicals_ops_z: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        *,
        skip_validation: bool = False,
    ) -> Self:
        """Set the Z-type logical operators of this code.

        Determine suitable X-type logical operators automatically.  This choice is unique mod
        stabilizers.

        Let (Kx, Kz) and (Lx, Lz) denote the matrices of "old" and "new" logical operators of this
        code, each with shape ``(k, 2*n)``.  We know Kx, Kz, and Lz.  To find a suitable choice of
        Lx, we write
        (1) ``Lx = M @ Kx`` for some basis-change matrix ``M in GL(k)``, and note that
        (2) ``Lx @ Ω @ Lz.T = I_k``.
        Here Ω is the symplectic form, and ``I_k`` is the ``k × k`` identity matrix.

        Plugging (1) into (2), we find ``M = (Kx @ Ω @ Lz.T)**-1``, and in turn plug M into (1) to
        get ``Lx = (Kx @ Ω @ Lz.T)**-1 @ Kx``.

        The Z-type logical operators are given by a matrix with shape ``(k, 2*n)``.  As a
        convenience, a matrix with shape ``(k, n)`` is also accepted, in which case its entries are
        taken to be the Z-type support of Z-only logical operators (that is, with zero X-type
        support).
        """
        logicals_ops_z = np.asanyarray(logicals_ops_z).view(self.field)
        self._validate_logical_ops_shape(logicals_ops_z)
        if logicals_ops_z.shape[1] == len(self):
            # the given logical operators have only Z-type support
            logicals_ops_z = np.hstack(
                [self.field.Zeros((self.dimension, len(self))), logicals_ops_z]
            ).view(self.field)
        old_logicals_x = self.get_logical_ops(Pauli.X, symplectic=True)
        basis_change = np.linalg.inv(old_logicals_x @ math.symplectic_conjugate(logicals_ops_z).T)
        new_logicals_x = basis_change @ old_logicals_x
        return self.set_logical_ops(
            np.vstack([new_logicals_x, logicals_ops_z]), skip_validation=skip_validation
        )

    def get_stabilizer_ops(
        self,
        pauli: PauliXZLike | None = None,
        *,
        canonicalized: bool = False,
        recompute: bool = False,
        symplectic: bool = True,
    ) -> galois.FieldArray:
        """Basis of stabilizer group generators for this code.

        If ``canonicalized is True``, guarantee that the stabilizer matrix is canonicalized (i.e.,
        row reduced) such that its rows are a minimal generating set for the stabilizer group.

        If a Pauli is provided, return the stabilizer generators whose first nonzero entry lies in
        the X-type (for Pauli.X) or Z-type (for Pauli.Z) half of their symplectic vectors.  When
        ``canonicalized is True``, the Pauli.Z generators are therefore exactly the Z-type
        generators of a canonical generating set, and the Pauli.X generators are the remainder.

        The symplectic argument is provided for compatibility with CSSCode.get_stabilizer_ops, and
        must always be True for a non-CSS code.  CSSCode defaults it to False, which keeps only the
        columns of the given Pauli type, so callers that may receive a CSSCode should pass
        ``symplectic=True`` to get symplectic vectors from any code.
        """
        _require_symplectic(symplectic)
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)

        # if requested, retrieve stabilizer operators of one type only
        if pauli is not None:
            stabilizer_ops = self.get_stabilizer_ops(
                canonicalized=canonicalized, recompute=recompute
            )
            pivots_x = math.first_nonzero_cols(stabilizer_ops) < len(self)
            return stabilizer_ops[pivots_x if pauli is Pauli.X else ~pivots_x]

        if not self.is_subsystem_code:
            return self.canonicalized.matrix if canonicalized else self.matrix

        if self._stabilizer_ops is None or recompute:
            if self.field.order == 2:
                # the bit-packed GF(2) routines are much faster than galois
                matrix = self.matrix
                stabilizers = get_pauli_stabilizers(matrix.view(np.ndarray).astype(np.uint8))
                # a hinted stabilizer code gets back its checks, which may be redundant
                self._stabilizer_ops = (
                    get_independent_rows(stabilizers).astype(matrix.dtype).view(self.field)
                )
            else:
                # keep gauge combinations that commute with every gauge as stabilizers
                stabs_and_gauges = self.canonicalized.matrix
                stabs_and_logs = math.symplectic_conjugate(stabs_and_gauges).null_space()
                stabs_and_gauges_and_logs = np.vstack([stabs_and_gauges, stabs_and_logs])
                assert isinstance(stabs_and_gauges_and_logs, galois.FieldArray)
                self._stabilizer_ops = math.symplectic_conjugate(
                    stabs_and_gauges_and_logs
                ).null_space()

        if canonicalized and not _is_row_reduced(self._stabilizer_ops):
            self._stabilizer_ops = self.get_stabilizer_ops(recompute=True)

        return _mark_read_only(self._stabilizer_ops)

    def get_gauge_ops(
        self,
        pauli: PauliXZLike | None = None,
        *,
        recompute: bool = False,
        symplectic: bool = True,
    ) -> galois.FieldArray:
        """Basis of nontrivial logical Pauli operators for the gauge qudits of this code.

        Nontrivial logical Pauli operators for the gauge qudits are organized similarly to the
        logical Pauli operators computed by QuditCode.get_logical_ops.  If passed a Pauli, return
        only the operators of that type.  If ``recompute is True``, recompute these operators rather
        than returning cached values.

        The symplectic argument is provided for compatibility with CSSCode.get_gauge_ops, and must
        always be True for a non-CSS code.  CSSCode defaults it to False, which keeps only the
        columns of the given Pauli type, so callers that may receive a CSSCode should pass
        ``symplectic=True`` to get symplectic vectors from any code.
        """
        _require_symplectic(symplectic)
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)

        if not self.is_subsystem_code:
            return self.field.Zeros((0, 2 * len(self)))

        # if requested, retrieve gauge operators of one type only
        if pauli is not None:
            ops = self.get_gauge_ops(recompute=recompute)
            return ops.reshape(2, len(ops) // 2, 2 * len(self))[pauli]

        if self._gauge_ops is None or recompute:
            self._gauge_ops = self.dual().get_logical_ops(recompute=recompute)
        return _mark_read_only(self._gauge_ops)

    def get_destabilizer_ops(
        self, pauli: PauliXZLike | None = None, *, symplectic: bool = True
    ) -> galois.FieldArray:
        """The destabilizers of this code.

        Destabilizers are defined relative to a specific minimal choice of stabilizer generators.
        This method first considers the stabilizer matrix built by ``self.get_stabilizer_ops()``.
        If that choice is overcomplete, this method uses
        ``self.get_stabilizer_ops(canonicalized=True)``.

        If a pauli (Pauli.X or Pauli.Z) is provided, return only the destabilizers whose leading
        (first nonzero) entry has that type.  Since each destabilizer anticommutes with the single
        stabilizer generator it is paired with, these are the destabilizers dual to the stabilizer
        generators of the opposite type: Pauli.X selects the destabilizers dual to the Z-type
        stabilizers, and Pauli.Z those dual to the X-type stabilizers.

        The symplectic argument is provided for compatibility with CSSCode.get_destabilizer_ops, and
        must always be True for a non-CSS code.  CSSCode defaults it to False, which keeps only the
        columns of the given Pauli type, so callers that may receive a CSSCode should pass
        ``symplectic=True`` to get symplectic vectors from any code.
        """
        _require_symplectic(symplectic)
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)

        # if requested, retrieve destabilizer operators of one type only
        if pauli is not None:
            destabilizer_ops = self.get_destabilizer_ops()
            pivots_x = math.first_nonzero_cols(destabilizer_ops) < len(self)
            return destabilizer_ops[pivots_x if pauli is Pauli.X else ~pivots_x]

        # identify logical and gauge operators
        logical_ops = self.get_logical_ops()
        gauge_ops = self.get_gauge_ops()

        # identify a minimal generating set of stabilizers
        stab_ops = self.get_stabilizer_ops()
        if len(stab_ops) != len(self) - self.dimension - self.gauge_dimension:
            stab_ops = self.get_stabilizer_ops(canonicalized=True)

        # Build "candidate" destabilizers that have correct pair-wise (anti-)commutation relations
        # with the stabilizers, but may contain extra stabilizer, logical, or gauge factors.
        destab_ops = math.get_dual_basis(math.symplectic_conjugate(stab_ops))

        # Remove logical and gauge operator components.  The logical (gauge) operators are in
        # standard symplectic form, so symplectic_conjugate(ops.T).T is their symplectic dual basis:
        # projecting destab_ops's overlaps with the operators back onto this dual removes the
        # logical/gauge component, while preserving the (anti-)commutation with the stabilizers,
        # which commute with the logical/gauge operators.
        for ops in [logical_ops, gauge_ops]:
            if len(ops):
                overlaps = destab_ops @ math.symplectic_conjugate(ops).T
                destab_ops += overlaps @ math.symplectic_conjugate(ops.T).T

        # Make the destabilizers D_i commute using their paired stabilizers S_i.  For i < j,
        # adding <D_i, D_j> S_j to D_i cancels their pairing since <S_j, D_j> = -1.  It changes
        # no other pairing: S_j commutes with every other destabilizer and every stabilizer.
        # So apply all corrections at once.
        pairings = destab_ops @ math.symplectic_conjugate(destab_ops).T
        destab_ops += np.triu(pairings, k=1).view(self.field) @ stab_ops
        return destab_ops

    def dual(self) -> QuditCode:
        """Dual to this code, which swaps the roles of logical and gauge operators.

        The dual of a quantum code is defined almost identically to the dual a classical code.

        In the classical case, a code C is defined as a set of bitstrings, ``{ x : x in C }``.  The
        dual code ``~C`` is then the set of bitstrings that are orthogonal to C::

            ~C = { y : x @ y = 0 for all x in C }.

        This definition is equivalent to saying that the generator of C (a matrix whose rows span C)
        is the parity check matrix of ``~C``, and vice versa.

        To analogously define the dual of a quantum code, we need to:
        (1) Represent Pauli strings by symplectic vectors that indicate the support of

            (single-qudit) X and Z Pauli operators.

        (2) Replace the ordinary inner product ``x @ y`` by the symplectic inner product,

            ``x @ symplectic_conjugate(y)``, which is zero iff x and y represent a pair of Pauli
            strings that commute.

        A quantum code C can be defined as the set of all symplectic vectors that represent the
        logical Pauli operators of the code.  The dual code ``~C`` is then

            ``~C = { y : x @ symplectic_conjugate(y) = 0 for all x in C }``.

        In words, the dual code consists of all operators that commute with the logical operators of
        the original code.  The logical operators of the dual code are therefore the stabilizers and
        gauge operators of the original code.
        """
        matrix = np.vstack([self.get_stabilizer_ops(), self.get_logical_ops()])
        code = QuditCode(matrix)
        code._is_subsystem_code = self.dimension != 0  # logical operators do not all commute
        code._stabilizer_ops = self._stabilizer_ops
        code._logical_ops = self._gauge_ops
        code._gauge_ops = self._logical_ops
        return code

    @functools.cached_property
    def dimension(self) -> int:
        """The number of logical qudits encoded by this code."""
        if self._dimension is not None:
            return self._dimension
        if self._logical_ops is not None:
            return len(self._logical_ops) // 2
        if not self.is_subsystem_code:
            return len(self) - self.rank
        num_stabs = len(_get_row_space(self.get_stabilizer_ops()))
        return len(self) - (self.rank + num_stabs) // 2

    @functools.cached_property
    def gauge_dimension(self) -> int:
        """The number of gauge qudits in this code."""
        if not self.is_subsystem_code:
            return 0
        num_stabs = len(_get_row_space(self.get_stabilizer_ops()))
        return (self.rank - num_stabs) // 2

    def get_code_params(
        self, *, bound: int | bool | None = None, **bound_kwargs: Any
    ) -> tuple[int, int, int | Literal[NoDistance.NAN]]:
        """Compute the parameters of this code: ``[n,k,d]``.

        Args:
            bound: If False, 0, or None (the default), compute the exact code distance.  Otherwise,
                compute an upper bound on code distance by minimizing over int(bound) independent
                randomized upper bounds; see help(get_distance_bound).
            **bound_kwargs: Keyword arguments to pass to get_distance_bound.

        Returns:
            A tuple ``(n, k, d)``, where:
                - n is the number of data qudits
                - k is the number of encoded ("logical") qudits
                - d is the code distance (or an upper bound on code distance), an integer, or
                  ``NO_DISTANCE`` if the code encodes nothing.  For a subsystem code, it is dressed
                  (see :meth:`get_distance`).
        """
        dimension = self.dimension
        distance = self.get_distance(bound=bound, **bound_kwargs)
        return len(self), dimension, distance

    def get_distance(
        self,
        *,
        bound: int | bool | None = None,
        method: DistanceMethod = "auto",
        **bound_kwargs: Any,
    ) -> int | Literal[NoDistance.NAN]:
        """Compute (or upper bound) the minimum weight of nontrivial logical operators.

        For a subsystem code, logical operators are dressed: they may be multiplied by gauge
        operators.  :func:`~qldpc.codes.distance.get_distance_from_checks` says how to find the bare
        distance instead, if the code is binary.

        Args:
            bound: If False, 0, or None (the default), compute the exact code distance.  Otherwise,
                compute an upper bound on code distance by minimizing over int(bound) independent
                randomized upper bounds; see help(get_distance_bound).
            method: The exact-distance method for a binary code (see
                :data:`~qldpc.codes.distance.DistanceMethod`), unused when bounding the distance.
                Nonbinary calculations use exhaustive enumeration, and reject
                ``"connected_cluster"``.
            **bound_kwargs: Keyword arguments to pass to get_distance_bound.

        Returns:
            An integer distance (or bound) if it is defined, and ``NO_DISTANCE`` otherwise.

        Raises:
            ValueError: If the method is unknown, or is ``"connected_cluster"`` for a nonbinary
                code.
        """
        method = _validate_distance_method(method)
        self._reject_nonbinary_connected_cluster(method)
        if not bound:
            if bound_kwargs:
                warnings.warn(
                    "Distance bounding arguments are ignored when computing an exact distance",
                    stacklevel=get_external_caller_stacklevel(),
                )
            return self.get_distance_exact(method=method)
        return self.get_distance_bound(num_trials=int(bound), **bound_kwargs)

    def get_distance_exact(
        self,
        *,
        cutoff: int = 1,
        method: DistanceMethod = "auto",
    ) -> int | Literal[NoDistance.NAN]:
        """Compute the exact minimum weight of nontrivial logical operators.

        The weight of an operator is the number of qudits on which it acts nontrivially.  For a
        subsystem code, logical operators are dressed: they may be multiplied by gauge operators.
        :func:`~qldpc.codes.distance.get_distance_from_checks` says how to find the bare distance
        instead, if the code is binary.  The cost of this computation generally grows exponentially
        with the size of the code.  The computed distance is remembered for later calls unless
        cutoff is greater than 1.

        Args:
            cutoff: Exit and return once an upper bound on distance falls to or below this cutoff.
                Deprecated: a float or a bool warns, and acts as its floor or its integer; pass an
                integer instead.
            method: The exact-distance method for a binary code (see
                :data:`~qldpc.codes.distance.DistanceMethod`).  Nonbinary calculations use
                exhaustive enumeration, and reject ``"connected_cluster"``.

        Returns:
            An integer distance if it is defined, or ``NO_DISTANCE`` otherwise.  With a cutoff
            greater than 1, a result at or below the cutoff may be only an upper bound on distance,
            while a result above it is exact.

        Raises:
            ValueError: If the method is unknown, or is ``"connected_cluster"`` for a nonbinary
                code.
        """
        cutoff = _deprecations.as_integer_cutoff(cutoff)  # DEPRECATED: see qldpc._deprecations
        method = _validate_distance_method(method)
        self._reject_nonbinary_connected_cluster(method)
        if (known_distance := self.get_distance_if_known()) is not None:
            return known_distance

        # we do not know the exact distance, so compute it
        distance: int | Literal[NoDistance.NAN]
        if self.field is galois.GF2:
            distance = get_distance_pauli(
                self.matrix,
                cutoff=cutoff,
                method=method,
                automorphisms=lambda: self._known_permutation_automorphisms,
            )

        else:
            warnings.warn(
                "Computing the exact distance of a non-binary code may take a (very) long time",
                stacklevel=get_external_caller_stacklevel(),
            )
            logical_ops, stabilizers = self._get_logical_ops_and_trivial_ops()
            distance = len(self)
            code_logical_ops = ClassicalCode.from_generator(logical_ops)
            code_stabilizers = ClassicalCode.from_generator(stabilizers)
            for word_l, word_s in itertools.product(
                code_logical_ops.iter_words(skip_zero=True),
                code_stabilizers.iter_words(),
            ):
                word = word_l + word_s
                support_x = word[: len(self)].view(np.ndarray)
                support_z = word[len(self) :].view(np.ndarray)
                distance = min(distance, int(np.count_nonzero(support_x | support_z)))
                if distance <= cutoff:
                    break

        if cutoff <= 1:
            self._distance = int(distance)
        return distance

    def get_distance_if_known(self) -> int | Literal[NoDistance.NAN] | None:
        """Retrieve a distance, if known.

        Otherwise, return None.
        """
        # the distance of dimension-0 codes is undefined
        if self.dimension == 0:
            self._distance = NO_DISTANCE

        return self._distance

    @format_docstring(gap_options=sorted(_GAP_DISTANCE_BOUND_KWARGS))
    def get_distance_bound(
        self,
        num_trials: int | None = None,
        *,
        cutoff: int | None = None,
        backend: DistanceBackend = "auto",
        **bound_kwargs: Any,
    ) -> int | Literal[NoDistance.NAN]:
        """Use a randomized algorithm to compute an upper bound on code distance.

        With ``backend="auto"`` or ``"gap"``, use GAP's QDistRnd package to bound the distance of a
        stabilizer code.  By default, ``backend="auto"`` uses GAP only if a GAP binding or
        executable can be called (see :func:`qldpc.external.gap.is_callable`), and raises an error
        otherwise.  An explicit ``backend="gap"`` instead falls back to a manual workflow when GAP
        cannot be called: after asking on standard input whether to proceed, it prints GAP commands,
        copies them to the system clipboard, and reads GAP's output from standard input (see
        :func:`qldpc.external.gap.get_output`).  With either backend, GAP may ask on standard input
        before installing a missing GUAVA or QDistRnd package.

        A subsystem code is CSS if X-type and Z-type operators generate its gauge group, even if its
        checks mix X and Z.  This method bounds a CSS subsystem code with
        :meth:`CSSCode.get_distance_bound <qldpc.codes.common.CSSCode.get_distance_bound>`, whose
        ``backend="auto"`` can also choose sqetch or a decoder.

        Args:
            num_trials: Minimize over this many independent upper bounds.  If ``None`` (the
                default), return the best known upper bound on distance, or compute a single upper
                bound if no bound is known.
            cutoff: Exit early once the upper bound falls to or below this cutoff.
            backend: Distance-bound backend.  ``"auto"`` (the default) and ``"gap"`` work as
                described above.  ``"decoder"`` and ``"sqetch"`` bound the code with
                ``CSSCode.get_distance_bound``, and need X-type and Z-type operators to generate the
                group of its checks.
            **bound_kwargs: Keyword arguments to pass to GAP/QDistRnd, or to
                ``CSSCode.get_distance_bound`` with ``"decoder"`` or ``"sqetch"``.  Recognized GAP
                options are {gap_options}; see https://qec-pages.github.io/QDistRnd/doc/chap4.html.

        Returns:
            An upper bound on distance if it is defined, or ``NO_DISTANCE`` otherwise.  The returned
            bound is never worse than the best bound already known for this code, and the best bound
            is remembered for later calls.

        Raises:
            NotImplementedError: If GAP cannot be called with ``backend="auto"`` for a stabilizer
                code, or if the manual workflow is declined with ``backend="gap"``.
            TypeError: If num_trials is not an integer or None.
            ValueError: If backend is unknown, if given options that the backend does not
                recognize, if given options for GAP with ``backend="auto"`` when GAP cannot be
                called, or if X-type and Z-type operators do not generate the group of the checks,
                and the code is a subsystem code or backend is ``"decoder"`` or ``"sqetch"``.
        """
        _validate_distance_backend(backend)
        _validate_num_trials(num_trials)
        if (known_distance := self.get_distance_if_known()) is not None:
            return known_distance
        known_bound = self._distance_bound
        if num_trials is None and known_bound is not None:
            return known_bound
        num_trials = 1 if num_trials is None else num_trials
        best_bound = len(self) if known_bound is None else known_bound
        if num_trials == 0 or (cutoff is not None and best_bound <= cutoff):
            return best_bound

        # Check GAP's options here, and leave those of the decoder and sqetch backends to
        # CSSCode.get_distance_bound.
        css_only_backend = backend in ("decoder", "sqetch")
        if not css_only_backend and (
            unknown_gap := sorted(set(bound_kwargs) - _GAP_DISTANCE_BOUND_KWARGS)
        ):
            raise ValueError(f"Arguments not recognized by GAP/QDistRnd: {unknown_gap}")

        # Bound a subsystem code, and any code with the decoder or sqetch backend, as a CSSCode,
        # which needs checks that generate a CSS group.  They do exactly if the ranks of their X and
        # Z parts add up to theirs.
        if css_only_backend or self.is_subsystem_code:
            matrix_x, matrix_z = self.matrix[:, : len(self)], self.matrix[:, len(self) :]
            if self.rank != np.linalg.matrix_rank(matrix_x) + np.linalg.matrix_rank(matrix_z):
                if css_only_backend:
                    raise ValueError(
                        f"The {backend!r} distance backend needs checks that generate a CSS group"
                    )
                raise ValueError(
                    "No distance-bound backend supports a subsystem code whose gauge group is not"
                    " CSS; get_distance_exact computes its exact distance"
                )
            css_code = CSSCode(
                matrix_x, matrix_z, self.field, is_subsystem_code=self._is_subsystem_code
            )
            bound = css_code.get_distance_bound(
                num_trials, cutoff=cutoff, backend=backend, **bound_kwargs
            )
            self._distance_bound = min(best_bound, bound)
            return self._distance_bound

        if _resolve_distance_backend(backend, bound_kwargs, is_binary=False) != "gap":
            raise NotImplementedError(
                'With backend="auto", bounding the distance of a QuditCode that is not a CSSCode'
                ' requires GAP/QDistRnd, but GAP cannot be called; pass backend="gap" to use GAP'
                ' manually, or backend="decoder" if its checks generate a CSS group'
            )
        if not external.gap.is_installed():
            raise NotImplementedError(
                'Bounding the distance of a QuditCode that is not a CSSCode with backend="gap" is'
                " not supported without GAP"
            )

        maxav = bound_kwargs.get("maxav", "fail")
        bound = _codes.get_qdistrnd_distance_bound(
            self.matrix, num_trials, cutoff=cutoff, maxav=maxav
        )
        self._distance_bound = min(best_bound, bound)
        return self._distance_bound

    def get_known_permutation_automorphism_group(self) -> abstract.Group:
        """Get a group of qudit permutations that preserve this code.

        The group is generated by the qudit permutations that this code knows:

        - with the optional pybliss package (``pip install 'qldpc[bliss]'``), automorphisms of the
          Tanner graph of the parity checks, in which each edge is colored by the Pauli operator of
          its check on its qudit;
        - with pybliss, automorphisms of the Tanner graphs of other sets of checks that span the
          same space, if the class of this code supplies any, such as the canonical local checks of
          a QTCode; and
        - permutations that the construction of this code provides, if any, such as the translations
          of a group-algebra code.

        Each of these permutations maps the row space of the parity check matrix onto itself, so it
        preserves the stabilizer group (or, for a subsystem code, the gauge group).  For binary
        codes, the Brouwer-Zimmermann and connected-cluster searches of exact distances can use the
        same permutations to search less.

        The group can be a proper subgroup of the group of all qudit permutations that preserve the
        code.  Bliss finds only permutations that map a set of checks that it searches onto itself,
        so it can miss permutations of the construction, and the group can depend on the sets of
        checks that bliss searches and on whether pybliss is installed.

        Returns:
            A group of permutations of the qudits ``range(len(self))``, in which a member p maps
            qudit j to qudit ``p(j)``.  The group is trivial if this code knows no permutations.
        """
        generators = self._known_permutation_automorphisms
        if generators is None:
            return abstract.Group(abstract.GroupMember(list(range(len(self)))))
        return abstract.Group(
            *[abstract.GroupMember(generator.tolist()) for generator in generators]
        )

    def conjugated(self, qudits: slice | Sequence[int] | None = None) -> QuditCode:
        """Apply local Fourier transforms, swapping X-type and Z-type operators.

        Args:
            qudits: The qudits to transform.  If None, transform all qudits.
        """
        if qudits is None:
            qudits = range(len(self))

        def transform_ops(ops: galois.FieldArray) -> galois.FieldArray:
            """Fourier-transform the given Pauli strings on the chosen qudits."""
            result = ops.copy().reshape(-1, 2, len(self))
            conjugated = math.symplectic_conjugate(ops).reshape(-1, 2, len(self))
            result[:, :, qudits] = conjugated[:, :, qudits]
            return result.reshape(-1, 2 * len(self)).view(self.field)

        # transform the parity check matrix, and any other operators that are already known
        code = QuditCode(transform_ops(self.matrix))
        code._is_subsystem_code = self._is_subsystem_code  # preserved by the transformation
        if self._logical_ops is not None:
            code._logical_ops = transform_ops(self.get_logical_ops())
        if self._stabilizer_ops is not None:
            code._stabilizer_ops = transform_ops(self.get_stabilizer_ops())
        if self._gauge_ops is not None:
            code._gauge_ops = transform_ops(self.get_gauge_ops())
        code._dimension = self._dimension
        code._distance = self._distance
        code._distance_bound = self._distance_bound
        return code

    def deformed(
        self, circuit: str | stim.Circuit, *, preserve_logicals: bool = False
    ) -> QuditCode:
        """Deform a qubit code by the given circuit.

        Args:
            circuit: The circuit to apply to the data qubits of this code.
            preserve_logicals: If True, set the logical operators of the deformed code to those of
                the original code, throwing an error if the original logical operators are invalid
                for the deformed code.  Default: False.
        """
        if self.field is not galois.GF2:
            raise ValueError("Code deformation is only supported for qubit codes")

        # convert the physical circuit into a tableau
        identity = stim.Circuit(f"I {len(self) - 1}")  # to ensure the correct number of qubits
        circuit = stim.Circuit(circuit) if isinstance(circuit, str) else circuit
        tableau = (circuit + identity).to_tableau()

        def transform_ops(ops: galois.FieldArray) -> galois.FieldArray:
            """Transform the given Pauli strings."""
            new_ops = []
            for op in ops:
                string = math.op_to_string(op)
                xs_zs = tableau(string).to_numpy()
                new_ops.append(np.concatenate(xs_zs))
            return self.field(new_ops)

        code = QuditCode(transform_ops(self.matrix))
        code._is_subsystem_code = self._is_subsystem_code  # preserved by the transformation

        # preserve or update logical operators, as applicable
        if preserve_logicals:
            code.set_logical_ops(self.get_logical_ops())
        elif self._logical_ops is not None:
            code._logical_ops = transform_ops(self.get_logical_ops())

        # update the stabilizers and gauge operators, if known
        if self._stabilizer_ops is not None:
            code._stabilizer_ops = transform_ops(self.get_stabilizer_ops())
        if self._gauge_ops is not None:
            code._gauge_ops = transform_ops(self.get_gauge_ops())

        code._dimension = self._dimension
        return code

    @staticmethod
    def stack(codes: Sequence[QuditCode], inherit_logicals: bool = True) -> QuditCode:
        """Stack the given qudit codes.

        The stacked code is obtained by having the input codes act on disjoint sets of bits.
        Stacking two codes with parameters ``[n_1, k_1, d_1]`` and ``[n_2, k_2, d_2]``, for example,
        results in a single code with parameters ``[n_1 + n_2, k_1 + k_2, min(d_1, d_2)]``.
        """
        codes_x = [ClassicalCode(code.matrix.reshape(-1, 2, len(code))[:, 0, :]) for code in codes]
        codes_z = [ClassicalCode(code.matrix.reshape(-1, 2, len(code))[:, 1, :]) for code in codes]
        code_x = ClassicalCode.stack(codes_x)
        code_z = ClassicalCode.stack(codes_z)
        matrix = np.hstack([code_x.matrix, code_z.matrix])
        is_subsystem_code = any(code.is_subsystem_code for code in codes)
        code = QuditCode(matrix)
        code._is_subsystem_code = is_subsystem_code  # known, so not re-verified
        if inherit_logicals:
            logicals_xx = [
                code.get_logical_ops(Pauli.X, symplectic=True)[:, : len(code)] for code in codes
            ]
            logicals_zx = [
                code.get_logical_ops(Pauli.Z, symplectic=True)[:, : len(code)] for code in codes
            ]
            logicals_xz = [
                code.get_logical_ops(Pauli.X, symplectic=True)[:, len(code) :] for code in codes
            ]
            logicals_zz = [
                code.get_logical_ops(Pauli.Z, symplectic=True)[:, len(code) :] for code in codes
            ]
            logical_ops = np.block(
                [
                    [scipy.linalg.block_diag(*logicals_xx), scipy.linalg.block_diag(*logicals_xz)],
                    [scipy.linalg.block_diag(*logicals_zx), scipy.linalg.block_diag(*logicals_zz)],
                ]
            )
            code.set_logical_ops(logical_ops)
        return code

    @staticmethod
    def concatenate(
        outer: QuditCode,
        inner: QuditCode,
        inner_physical_to_outer_logical: Mapping[int, int] | Sequence[int] | None = None,
        *,
        inherit_logicals: bool = True,
    ) -> QuditCode:
        """Concatenate two qudit codes.

        The concatenated code uses the logical qudits of the "outer" code as the physical qudits of
        the "inner" code, with inner_physical_to_outer_logical defining the map from inner physical
        qudit index to outer logical qudit index.

        This method nominally assumes that len(inner_physical_to_outer_logical) is equal to both the
        number of logical qudits of the outer code and the number of physical qudits of the inner
        code.  If len(inner_physical_to_outer_logical) is larger than the number of outer logicals
        or inner physicals, then copies of the outer and inner codes are used (stacked together) to
        match the expected number of "intermediate" qudits.  If no inner_physical_to_outer_logical
        mapping is provided, then this method "interleaves" intermediate qubits, using each logical
        qubit of an outer block as a physical qubit of a different inner code block.

        If ``inherit_logicals is True``, use the logical operators of the inner code as the logical
        operators of the concatenated code.  Otherwise, logical operators of the concatenated code
        get recomputed from scratch.
        """
        # stack copies of the outer and inner codes (if necessary) and permute outer logicals
        outer, inner = QuditCode._standardize_concatenation_inputs(
            outer, inner, inner_physical_to_outer_logical
        )
        is_subsystem_code = outer.is_subsystem_code or inner.is_subsystem_code

        """
        Parity checks inherited from the inner code are nominally defined in terms of their support
        on logical operators of the outer code.  Expand these parity checks into their support on
        the physical qudits of the outer code.
        """
        inner_checks = inner.matrix @ outer.get_logical_ops()

        # combine parity checks of the outer and inner codes
        code = QuditCode(np.vstack([outer.matrix, inner_checks]))
        code._is_subsystem_code = is_subsystem_code  # known, so not re-verified

        if inherit_logicals:
            code._logical_ops = inner.get_logical_ops() @ outer.get_logical_ops()
        return code

    def get_logical_error_rate_func(
        self,
        num_samples: int,
        max_error_rate: float = 0.1,
        pauli_bias: Sequence[float] | None = None,
        *,
        min_error_weight: int = 1,
        decoder: decoders.DeferredDecoderInput = None,
        seed: np.random.Generator | int | None = None,
        **decoder_kwargs: Any,  # DEPRECATED: see qldpc._deprecations
    ) -> ErrorRateFunc:
        """Construct a function from physical --> logical error rate in a code capacity model.

        In addition to the logical error rate, the constructed function returns an uncertainty in
        that logical error rate: a posterior standard deviation covering statistical error alone
        (see help(qldpc.codes.ErrorRateFunc)).

        The physical error rate provided to the constructed function is the probability with which
        each qudit experiences a Pauli error.  The constructed function will throw an error if given
        a physical error rate larger than max_error_rate.  If a pauli_bias is provided, it is
        treated as the relative probabilities of an X, Y, and Z error on each qudit; otherwise,
        these errors occur with equal probability, corresponding to a depolarizing error.  For
        qudits of dimension q > 2, each nonzero X-type and Z-type component of an error is a
        uniformly random nonzero element of the field of the code.

        The logical error rate returned by the constructed function is the probability that a code
        error (obtained by sampling independent errors on all qudits) is converted into a logical
        error by the decoder, given that the decoder does not discard it.

        Decoding succeeds if the decoder predicts the logical action of the sampled error, that is,
        its symplectic products with the logical operators of the code.  Pass a decoder
        specification such as ``decoders.bp_osd(...)`` as ``decoder=``.  With no specification, the
        default is BP+OSD for binary codes and GUF otherwise.  For a binary code, a specification
        that predicts observables natively is built as an observable decoder for the code-capacity
        detector error model, which has one X, Z, and Y error mechanism per qubit.  If that build
        raises a ValueError, an ObservableDecodingFallbackWarning is emitted and the specification
        decodes errors instead; wrap it as ``decoders.from_matrix(spec.build)`` to select error
        decoding explicitly.  A Sinter-style decoder is compiled for the same detector error model.
        Prebuilt decoders are rejected, because errors are decoded against an internal syndrome
        matrix.

        For a subsystem code, errors are decoded against the stabilizer generators of the code, so a
        syndrome has one entry per stabilizer generator.  These generators can be high-weight (for
        example, the stabilizers of a Bacon-Shor code have weight proportional to the code's linear
        size), which general-purpose decoders may handle poorly.  The estimate is still computed
        correctly, but it can overestimate the logical error rate achievable with a decoder tailored
        to the code.

        Errors of weight below min_error_weight are taken to be decoded perfectly and are not
        sampled; the claim is taken on trust.  An error's weight here is the number of qudits it
        acts on, so a single-qudit error has weight one whichever Pauli it applies.

        Errors heavier than the sample budget could reach go unsampled and are all treated as
        failures, making the reported rate a high estimate by an amount the constructed function's
        truncation_error_bound method reports.  See help(qldpc.codes.ErrorRateFunc).

        See help(qldpc.codes.ClassicalCode.get_logical_error_rate_func) for more details about how
        this method works.

        Args:
            num_samples: The total number of errors to sample, apportioned among error weights
                according to their largest probabilities at physical error rates up to
                max_error_rate.  Every sampled weight gets at least one sample, so a small budget
                spread over many weights can be exceeded.
            max_error_rate: The largest physical error rate at which the constructed function can
                be evaluated.  Default: 0.1.
            pauli_bias: The relative probabilities of X, Y, and Z errors, which need not be
                normalized, or None (the default) for equal probabilities.
            min_error_weight: The smallest error weight to sample; lighter errors are taken on
                trust to be decoded perfectly, as explained above.  Default: 1.
            decoder: A decoder specification such as ``decoders.bp_osd(...)``, a Sinter-style
                decoder, or None to select the default, as explained above.
            seed: An integer to seed a local random number generator for sampling errors, or a
                numpy.random.Generator to use (and advance).  If None (the default), sampling uses
                NumPy's global random number generator.  Decoder randomness is separate.
            **decoder_kwargs: Deprecated decoder-selection options; pass a specification as
                ``decoder=`` instead.

        Returns:
            An ErrorRateFunc that maps a physical error rate to a logical error rate and its
            uncertainty, or with ``discard_rate=True`` to a discard rate and its uncertainty.

        Raises:
            ValueError: If pauli_bias does not have three entries, or if decoder is prebuilt.
        """
        pauli_bias_zxy = _as_pauli_bias_zxy(pauli_bias)

        # Build the matrices that take an error to its syndrome against the stabilizer generators of
        # the code, and to its observable values against the logical operators of the code.  The
        # syndrome of an error e against a generator s is their symplectic product
        # ``s @ symplectic_conjugate(e)``, which equals ``-symplectic_conjugate(s) @ e``, and
        # likewise for logical operators.  An error decoder is built to invert the syndrome matrix,
        # so a decoded error is a solution to the syndrome it was handed.  The matrix is a field
        # array, from which the default decoder is selected appropriately to the field.
        syndrome_matrix = -math.symplectic_conjugate(self.get_stabilizer_ops())
        observable_matrix = -math.symplectic_conjugate(self.get_logical_ops())

        # A detector error model uses single-qudit X, Z, and Y error mechanisms.  Their fixed
        # relative probabilities match the requested bias; their overall placeholder scale is
        # independent of the physical rates at which the returned estimator is evaluated.
        dem_error_weights = None
        if pauli_bias_zxy is not None:
            weights_xzy = 3 * pauli_bias_zxy[[1, 0, 2]]
            dem_error_weights = np.repeat(weights_xzy, len(self))
        if decoder_kwargs:  # DEPRECATED: see qldpc._deprecations
            decoder = merge_legacy_decoder_args(syndrome_matrix, decoder, decoder_kwargs)
        code_capacity_decoder = get_code_capacity_decoder(
            syndrome_matrix,
            observable_matrix,
            decoder,
            symplectic_dem_errors=True,
            dem_error_weights=dem_error_weights,
            prebuilt_rejection_reason=_QUDIT_SYNDROME_MATRIX_REASON,
        )

        # sample errors of fixed weight and record failure/discard counts
        return ErrorRateFunc.from_sampler(
            functools.partial(
                self._sample_failure_and_discard_counts,
                decoder=code_capacity_decoder,
                pauli_bias_zxy=pauli_bias_zxy,
                rng=None if seed is None else np.random.default_rng(seed),
            ),
            num_samples,
            len(self),
            max_error_rate,
            min_error_weight,
        )

    def _get_stabilizer_standard_form_data(
        self,
    ) -> tuple[
        npt.NDArray[np.int_],  # standard-form matrix, with shape (-1, 2, len(self))
        npt.NDArray[np.int_],  # qudit locations
        tuple[slice, slice, slice, slice],  # row sectors
        tuple[slice, Slice, Slice, slice, Slice, Slice],  # column sectors
    ]:
        """Construct the standard form of the parity check matrix of a stabilizer code.

        See help(QuditCode.get_standard_form_data).
        """
        # keep track of qudit locations as we swap them around
        qudit_locs: npt.NDArray[np.int_] = np.arange(len(self), dtype=int)

        # row reduce and identify pivots in the X sector
        matrix: npt.NDArray[np.int_] = self.canonicalized.matrix
        all_pivots_x = math.first_nonzero_cols(matrix)
        pivots_x = all_pivots_x[all_pivots_x < len(self)]

        # move the X pivots to the back
        other_x = [qq for qq in range(len(self)) if qq not in pivots_x]
        permutation = other_x + list(pivots_x)
        matrix = _permute_qudits(matrix, permutation, len(self))
        qudit_locs = qudit_locs[permutation]

        # row reduce and identify pivots in the Z sector
        sub_matrix = matrix[len(pivots_x) :, len(self) :]
        sub_matrix = ClassicalCode(sub_matrix).canonicalized.matrix
        matrix[len(pivots_x) :, len(self) :] = sub_matrix
        all_pivots_z = math.first_nonzero_cols(sub_matrix)
        pivots_z = all_pivots_z[: len(self) - len(pivots_x) - self.dimension]

        # move the stabilizer Z pivots to the back
        other_z = [qq for qq in range(len(self)) if qq not in pivots_z]
        permutation = other_z + list(pivots_z)
        matrix = _permute_qudits(matrix, permutation, len(self))
        qudit_locs = qudit_locs[permutation]

        # some helpful numbers
        num_stabs_x = len(pivots_x)
        num_stabs_z = len(pivots_z)
        num_logicals = len(self) - num_stabs_x - num_stabs_z

        # row/column sectors of the parity check matrix
        rows_sx = slice(num_stabs_x)
        rows_sz = slice(rows_sx.stop, rows_sx.stop + num_stabs_z)
        cols_lx = cols_lz = slice(num_logicals)
        cols_sx = slice(cols_lx.stop, cols_lx.stop + num_stabs_x)
        cols_sz = slice(cols_sx.stop, cols_sx.stop + num_stabs_z)

        # fill in empty gauge sectors
        rows_gx = rows_gz = cols_gx = cols_gz = slice(0)

        return (
            matrix.reshape(len(matrix), 2, len(self)),
            qudit_locs,
            (rows_sx, rows_gx, rows_sz, rows_gz),
            (cols_sx, cols_gx, cols_lx, cols_sz, cols_gz, cols_lz),
        )

    def _get_subsystem_standard_form_data(
        self,
    ) -> tuple[
        npt.NDArray[np.int_],  # standard-form matrix, with shape (-1, 2, len(self))
        npt.NDArray[np.int_],  # qudit locations
        tuple[slice, slice, slice, slice],  # row sectors
        tuple[slice, Slice, Slice, slice, Slice, Slice],  # column sectors
    ]:
        """Construct the standard form of the parity check matrix of a subsystem code.

        See help(QuditCode.get_standard_form_data).
        """
        cols_lx: Slice
        cols_lz: Slice

        # X-type and Z-type stabilizers in standard form
        stabilizer_ops = self.get_stabilizer_ops()
        code = QuditCode(stabilizer_ops)
        code._is_subsystem_code = False  # stabilizers commute
        (
            standard_stabilizer_ops,
            qudit_locs,
            (rows_sx, _, rows_sz, _),
            (cols_sx, _, _, cols_sz, _, cols_gl),
        ) = code.get_standard_form_data()
        stabilizers_x = standard_stabilizer_ops[rows_sx]
        stabilizers_x = stabilizers_x.reshape(len(stabilizers_x), 2 * len(self))
        stabilizers_z = standard_stabilizer_ops[rows_sz, 1, :]
        cols_gl = _join_slices(cols_gl)  # convert into an indexable array

        # some helpful numbers
        num_stabs_x = len(stabilizers_x)
        num_stabs_z = len(stabilizers_z)
        num_gauges = self.gauge_dimension

        # canonicalized parity check matrices with qudits in the same order as above
        checks = _permute_qudits(self.canonicalized.matrix, qudit_locs, len(self))
        checks_x = checks[: num_stabs_x + num_gauges]
        checks_z = checks[num_stabs_x + num_gauges :, len(self) :]

        # row reduce X-type stabilizers + parity checks to place gauge ops at the bottom
        permutation_x = _join_slices(cols_sx, cols_gl, cols_sz)
        matrix_x = _permute_qudits(np.vstack([stabilizers_x, checks_x]), permutation_x, len(self))
        matrix_x = ClassicalCode(matrix_x).canonicalized.matrix[: num_stabs_x + num_gauges]
        pivots_gx = math.first_nonzero_cols(matrix_x)[num_stabs_x:] - num_stabs_x
        matrix_x = _permute_qudits(matrix_x, np.argsort(permutation_x), len(self))

        # row reduce Z-type stabilizers + parity checks to place gauge ops at the bottom
        permutation_z = _join_slices(cols_sz, cols_gl, cols_sx)
        matrix_z = _permute_qudits(np.vstack([stabilizers_z, checks_z]), permutation_z, len(self))
        matrix_z = ClassicalCode(matrix_z).canonicalized.matrix
        pivots_gz = math.first_nonzero_cols(matrix_z)[num_stabs_z:] - num_stabs_z
        matrix_z = _permute_qudits(matrix_z, np.argsort(permutation_z), len(self))

        # Row reducing the combined stabilizer + gauge matrices added gauge ops to stabilizers to
        # zero out entries above the gauge-pivot columns.  Remove the added gauge operators.
        matrix_x[:num_stabs_x] += stabilizers_x[:num_stabs_x, pivots_gx] @ matrix_x[num_stabs_x:]
        matrix_z[:num_stabs_z] += stabilizers_z[:num_stabs_z, pivots_gz] @ matrix_z[num_stabs_z:]

        # full parity check matrix in standard form
        matrix = np.vstack([matrix_x, np.hstack([np.zeros_like(matrix_z), matrix_z])])

        # identify row sectors for the standard-form matrix
        rows_sx = slice(num_stabs_x)
        rows_gx = slice(rows_sx.stop, rows_sx.stop + num_gauges)
        rows_sz = slice(rows_gx.stop, rows_gx.stop + num_stabs_z)
        rows_gz = slice(rows_sz.stop, rows_sz.stop + num_gauges)

        # split logical vs. gauge column sectors
        cols_gx = cols_gl[pivots_gx]
        cols_gz = cols_gl[pivots_gz]
        cols_lx = [qq for qq in cols_gl if qq not in cols_gx]
        cols_lz = [qq for qq in cols_gl if qq not in cols_gz]

        return (
            matrix.reshape(len(matrix), 2, len(self)),
            qudit_locs,
            (rows_sx, rows_gx, rows_sz, rows_gz),
            (cols_sx, cols_gx, cols_lx, cols_sz, cols_gz, cols_lz),
        )

    def _get_logical_ops_and_trivial_ops(
        self, pauli: PauliXZ | None = None
    ) -> tuple[galois.FieldArray, galois.FieldArray]:
        """The logical operators, and the operators that act trivially on the logical qudits.

        The trivial operators are the stabilizers, and the gauge operators of a subsystem code, so
        that the logical operators are dressed.  Pass ``pauli`` only for a CSS code, to restrict
        both to operators of that type.
        """
        logical_ops = self.get_logical_ops(pauli)
        stabilizers = self.get_stabilizer_ops(pauli, canonicalized=True)
        if self.is_subsystem_code:
            stabilizers = np.vstack([stabilizers, self.get_gauge_ops(pauli)]).view(self.field)
        return logical_ops, stabilizers

    def _validate_logical_ops_shape(self, logical_ops: galois.FieldArray) -> None:
        """Require a 2D matrix with one row per logical qudit."""
        if logical_ops.ndim != 2 or len(logical_ops) != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} logical operators, got an array of shape "
                f"{logical_ops.shape}"
            )

    @staticmethod
    def _standardize_concatenation_inputs(
        outer: QuditCode,
        inner: QuditCode,
        inner_physical_to_outer_logical: Mapping[int, int] | Sequence[int] | None,
    ) -> tuple[QuditCode, QuditCode]:
        """Helper function for code concatenation.

        This method...
        - stacks copies of the outer and inner codes as necessary to make the number of logical
          qudits of the outer code equal to the number of physical qudits of the inner code, and
        - permutes logical qudits of the outer code according to inner_physical_to_outer_logical.
          If no inner_physical_to_outer_logical mapping is provided, then this method "interleaves"
          intermediate qubits, using each logical qubit of an outer block as a physical qubit of a
          different inner code block.
        """
        if outer.field is not inner.field:
            raise ValueError("Cannot concatenate codes over different fields")

        # convert inner_physical_to_outer_logical into a tuple that we can use to permute an array
        if inner_physical_to_outer_logical is None:
            inner_physical_to_outer_logical = tuple(
                np.arange(len(inner) * outer.dimension, dtype=int)
                .reshape(len(inner), outer.dimension)
                .T.ravel()
            )
        else:
            num_qudits = len(inner_physical_to_outer_logical)
            if num_qudits % outer.dimension or num_qudits % len(inner):
                raise ValueError(
                    "Code concatenation requires the number of qudits mapped by"
                    f" inner_physical_to_outer_logical ({num_qudits}) to be divisible by the number"
                    f" of logical qudits of the outer code ({outer.dimension}) and the number of"
                    f" physical qudits of the inner code ({len(inner)})"
                )
            try:
                inner_physical_to_outer_logical = tuple(
                    operator.index(inner_physical_to_outer_logical[qq]) for qq in range(num_qudits)
                )
            except (KeyError, TypeError) as error:
                raise ValueError(
                    "Code concatenation requires inner_physical_to_outer_logical to map every"
                    " intermediate qudit with an integer index"
                ) from error
            if sorted(inner_physical_to_outer_logical) != list(range(num_qudits)):
                raise ValueError(
                    "Code concatenation requires inner_physical_to_outer_logical to be a"
                    f" permutation of the intermediate qudit indices 0 through {num_qudits - 1}"
                )

        # stack copies of the outer and inner codes, if necessary
        if (num_outer_blocks := len(inner_physical_to_outer_logical) // outer.dimension) > 1:
            outer = outer.stack([outer] * num_outer_blocks)
        if (num_inner_blocks := len(inner_physical_to_outer_logical) // len(inner)) > 1:
            inner = inner.stack([inner] * num_inner_blocks)

        # permute logical operators of the outer code, working on a copy so that the caller's code
        # object is left unmodified
        outer = copy.copy(outer)
        outer._logical_ops = (
            outer.get_logical_ops()
            .reshape(2, outer.dimension, -1)[:, inner_physical_to_outer_logical, :]
            .reshape(2 * outer.dimension, -1)
        ).view(outer.field)

        return outer, inner

    def _get_permutation_automorphisms(self) -> npt.NDArray[np.int_] | None:
        """Generators of a group of qudit permutations that preserve this code, if known.

        Subclasses whose construction comes with such a group return an array of its generators.
        Row ``i`` of the array maps qudit ``j`` to qudit ``row[j]``.  Each generator maps the row
        space of the parity check matrix onto itself.  For a CSS code, a generator does so if it
        maps the row spaces of both ``matrix_x`` and ``matrix_z`` onto themselves.  Together with
        the permutations that bliss finds (see ``_known_permutation_automorphisms``), these
        generators generate the group of :meth:`get_known_permutation_automorphism_group`.  Exact
        distance searches of binary codes can use the same permutations to search less.
        """
        return None

    def _get_permutation_automorphism_search_matrices(self) -> tuple[galois.FieldArray, ...]:
        """Sets of checks, whose Tanner graphs bliss searches for permutation automorphisms.

        By default, the only matrix is the parity check matrix.  Bliss finds only qudit permutations
        that map the rows of a matrix onto themselves.  A permutation automorphism of this code maps
        the row space of the parity check matrix onto itself, but it can map parity checks to other
        words of that space, and then bliss cannot find it among the parity checks.  A subclass can
        let bliss find such permutation automorphisms by adding a set of checks that the structure
        of the code determines, rather than a choice of basis, such as the canonical local checks of
        a QTCode.

        Each matrix must meet two requirements:

        - It has as many columns as the parity check matrix, in the same layout, so that each of its
          rows is a check.
        - Its rows span the row space of the parity check matrix, no more and no less.  A qudit
          permutation that maps these rows onto themselves then maps the row space onto itself, so
          it preserves this code.

        ``_known_permutation_automorphisms`` checks each qudit permutation that bliss finds in a
        matrix other than the parity check matrix, as it checks the permutations of
        ``_get_permutation_automorphisms``, and raises a ValueError if one does not map the row
        space of the parity check matrix onto itself.  Bliss searches each matrix, so return few.
        """
        return (self.matrix,)

    @functools.cached_property
    def _known_permutation_automorphisms(self) -> npt.NDArray[np.int_] | None:
        """Generators of a group of qudit permutations that preserve this code, or None.

        With the optional pybliss package, bliss searches each matrix of checks from
        ``_get_permutation_automorphism_search_matrices``, which by default is the parity check
        matrix of this code.  It finds the automorphisms of the Tanner graph of the matrix, whose
        edges are colored by the Pauli operators of the checks.  Each automorphism permutes the
        checks and the qudits, and leaves the matrix unchanged.  So its qudit permutation maps the
        row space of the matrix onto itself, which for the parity check matrix means that it
        preserves this code.  The permutations that bliss finds in other matrices are checked
        against the parity check matrix.

        The result holds these qudit permutations, followed by the generators from
        ``_get_permutation_automorphisms``, without repeats or the identity, in an array whose row
        ``i`` maps qudit ``j`` to qudit ``row[j]``.  The result is None if there are no generators.

        Raises:
            ValueError: If a generator from ``_get_permutation_automorphisms``, or a permutation
                that bliss finds in a matrix other than the parity check matrix, does not map the
                row space of the parity check matrix onto itself.
        """
        # check permutations against the parity check matrix, computing its rank at most once
        get_rank = functools.cache(lambda: _get_rank(self.matrix))

        found = []
        if _bliss.is_installed():
            for search_matrix in self._get_permutation_automorphism_search_matrices():
                # value each entry by its Pauli operator, x + q z for the field order q, so that the
                # values of X, Z, and Y on qubits are 1, 2, and 3
                matrix = search_matrix.view(np.ndarray).astype(int)
                paulis = matrix[:, : len(self)] + self.field.order * matrix[:, len(self) :]

                # find the automorphisms of the Tanner graph, and keep their qudit permutations,
                # which bliss numbers after the checks
                bliss_generators = _bliss.get_matrix_automorphism_generators(paulis)
                if not bliss_generators:
                    continue
                qudit_generators = np.array(bliss_generators, dtype=int)[:, len(paulis) :]
                qudit_generators -= len(paulis)

                # Permutations found in another matrix preserve the code only if that matrix spans
                # the row space of the parity check matrix, so check them.  Matrices are compared by
                # value, since a subclass can return the parity check matrix at any position.
                if not np.array_equal(search_matrix, self.matrix):
                    for generator in qudit_generators:
                        if not _preserves_row_space(self.matrix, generator, len(self), get_rank()):
                            raise ValueError(
                                "A qudit permutation that bliss found in a matrix from"
                                f" {type(self).__name__}."
                                "_get_permutation_automorphism_search_matrices is not an"
                                " automorphism of the code, so the rows of that matrix do not span"
                                " the row space of the parity check matrix"
                            )
                found.append(qudit_generators)
        return _combine_automorphisms(
            found,
            self._get_permutation_automorphisms(),
            self.matrix,
            len(self),
            f"{type(self).__name__}._get_permutation_automorphisms",
            get_rank,
        )

    def _sample_failure_and_discard_counts(
        self,
        error_weight: int,
        num_samples: int,
        decoder: CodeCapacityDecoder,
        pauli_bias_zxy: npt.NDArray[np.floating] | None,
        rng: np.random.Generator | None,
    ) -> tuple[int, int]:
        """Sample and correct errors of a fixed weight.

        Syndromes are computed with the syndrome matrix of the decoder, which is built from the
        stabilizer generators of the code.  For a subsystem code, these are a strict subset of the
        parity checks (the gauge generators), so a syndrome vector has one entry per stabilizer
        generator rather than one per gauge generator.

        Return logical error and discard counts.
        """
        num_failures = 0
        num_discards = 0
        choice = np.random.choice if rng is None else rng.choice
        for _ in range(num_samples):
            # construct an error
            error_locations = choice(range(len(self)), size=error_weight, replace=False)
            error_paulis = choice([1, 2, 3], size=error_weight, p=pauli_bias_zxy)

            # decode errors
            error_locs_x = error_locations[error_paulis > 1]
            error_x = np.zeros(len(self), dtype=int)
            error_x[error_locs_x] = choice(range(1, self.field.order), size=len(error_locs_x))
            error_locs_z = error_locations[(error_paulis % 2).astype(bool)]
            error_z = np.zeros(len(self), dtype=int)
            error_z[error_locs_z] = choice(range(1, self.field.order), size=len(error_locs_z))

            error = np.concatenate([error_x, error_z]).view(self.field)
            failure, erasure = decoder.get_failure_and_erasure(error)
            num_failures += failure
            num_discards += erasure

        return num_failures, num_discards


class CSSCode(QuditCode):
    r"""QuditCode with separate X-type and Z-type parity checks.

    A CSSCode is defined from two classical codes with parity check matrices ``H_x`` and ``H_z``,
    whose rows indicate, respectively, the support of X-type Pauli strings that witness Z-type
    errors, and Z-type Pauli strings that witness X-type errors.  The full parity check matrix of a
    CSSCode is::

        ⌈ H_x,  0  ⌉
        ⌊  0 , H_z ⌋.

    If all parity checks of a CSSCode commute, ``H_x @ H_z.T == 0``, then the CSSCode is a
    stabilizer code; otherwise, the CSSCode is a subsystem code.

    Given a Pauli type, methods such as ``get_logical_ops``, ``get_stabilizer_ops``, and
    ``get_gauge_ops`` default to ``symplectic=False`` for a CSSCode, returning matrices with one
    column per qudit, whereas a QuditCode only supports ``symplectic=True``, which returns matrices
    with two columns per qudit.

    ``is_subsystem_code`` records whether some X-type and Z-type parity checks fail to commute,
    making this a subsystem code.  If omitted, it is computed when first needed.  An explicit
    ``True`` is a trusted hint, not verified.  A stabilizer code treated as a subsystem code has no
    gauge qudits and the same distances, but functions that reject subsystem codes, such as memory
    experiments, reject it too.  An explicit ``False`` is verified, and raises a ValueError if some
    parity checks do not commute.

    If ``promise_equal_distance_xz is True``, the X-type and Z-type logical operators are assumed to
    have equal minimum weight, which lets the code distance be computed from one type alone.  This
    promise is trusted rather than verified: passing ``True`` when it does not hold makes
    get_distance return an incorrect (and compute-order-dependent) distance.

    The checks of one type may be an empty list or tuple, which takes the number of qudits and the
    field of the checks of the other type.

    References:

    - https://errorcorrectionzoo.org/c/galois_subsystem_css
    - https://errorcorrectionzoo.org/c/galois_css
    """

    _code_x: ClassicalCode
    _code_z: ClassicalCode
    _distance_x: int | Literal[NoDistance.NAN] | None = None
    _distance_z: int | Literal[NoDistance.NAN] | None = None
    _distance_bound_x: int | Literal[NoDistance.NAN] | None = None
    _distance_bound_z: int | Literal[NoDistance.NAN] | None = None

    _equal_distance_xz: bool  # are the X and Z distances promised to be equal?

    # qubits to Hadamard-transform for bias tailoring, as in the XZZX code and arXiv:2202.01702
    bias_tailoring_qubits: Sequence[int] | slice = ()

    def __init__(
        self,
        code_x: ClassicalCode | npt.NDArray[np.int_] | Sequence[Sequence[int]],
        code_z: ClassicalCode | npt.NDArray[np.int_] | Sequence[Sequence[int]],
        field: int | type[galois.FieldArray] | None = None,
        *,
        is_subsystem_code: bool | None = None,
        promise_equal_distance_xz: bool = False,  # do X and Z logicals have equal minimum weight?
    ) -> None:
        """Build a CSSCode from classical subcodes that specify X-type and Z-type parity checks."""
        if isinstance(code_x, list | tuple) and not code_x:
            code_x = ClassicalCode(code_z, field).matrix[:0]
        if isinstance(code_z, list | tuple) and not code_z:
            code_z = ClassicalCode(code_x, field).matrix[:0]
        self._code_x = ClassicalCode(code_x, field)  # X-type parity checks, measuring Z-type errors
        self._code_z = ClassicalCode(code_z, field)  # Z-type parity checks, measuring X-type errors
        self._field = self.code_x.field
        if len(self.code_x) != len(self.code_z) or self.code_x.field is not self.code_z.field:
            raise ValueError("The sub-codes provided for this CSSCode are incompatible")

        self._is_subsystem_code = None
        if is_subsystem_code:
            self._is_subsystem_code = True
        elif is_subsystem_code is not None and self.is_subsystem_code:
            raise ValueError("is_subsystem_code=False, but some parity checks do not commute")
        self._equal_distance_xz = promise_equal_distance_xz or self.code_x == self.code_z

    def __eq__(self, other: object) -> bool:
        """Equality test between two code instances."""
        return (
            isinstance(other, type(self))
            and self.field is other.field
            and np.array_equal(self.code_x.matrix, other.code_x.matrix)
            and np.array_equal(self.code_z.matrix, other.code_z.matrix)
        )

    def __str__(self) -> str:
        """Human-readable representation of this code."""
        text = ""
        if self.field is galois.GF2:
            text += f"{self.name} on {len(self)} qubits"
        else:
            text += f"{self.name} on {len(self)} qudits over {self.field_name}"
        text += f"\nX-type parity checks:\n{self.matrix_x}"
        text += f"\nZ-type parity checks:\n{self.matrix_z}"
        return text

    @staticmethod
    def classical(
        code: ClassicalCode | npt.NDArray[np.int_] | Sequence[Sequence[int]],
        pauli: PauliXZLike,
        field: int | type[galois.FieldArray] | None = None,
    ) -> CSSCode:
        """Construct a CSSCode of only X-type or Z-type stabilizers."""
        pauli = Pauli.coerce_xz(pauli)
        code_xz = ClassicalCode(code, field)
        code_zx = code_xz.field.Zeros((0, len(code_xz)))
        return CSSCode(code_xz, code_zx) if pauli is Pauli.X else CSSCode(code_zx, code_xz)

    @property
    def code_x(self) -> ClassicalCode:
        """The classical code of X-type parity checks."""
        return self._code_x

    @property
    def code_z(self) -> ClassicalCode:
        """The classical code of Z-type parity checks."""
        return self._code_z

    @property
    def matrix_x(self) -> galois.FieldArray:
        """X-type parity checks."""
        return self.code_x.matrix

    @property
    def matrix_z(self) -> galois.FieldArray:
        """Z-type parity checks."""
        return self.code_z.matrix

    def get_code(self, pauli: PauliXZLike) -> ClassicalCode:
        """Retrieve the classical code of stabilizers of a given type."""
        pauli = Pauli.coerce_xz(pauli)
        return self.code_x if pauli is Pauli.X else self.code_z

    def get_matrix(self, pauli: PauliXZLike) -> galois.FieldArray:
        """Retrieve the classical code of stabilizers of a given type."""
        pauli = Pauli.coerce_xz(pauli)
        return self.matrix_x if pauli is Pauli.X else self.matrix_z

    @functools.cached_property
    def matrix(self) -> galois.FieldArray:
        """Overall parity check matrix."""
        matrix = scipy.linalg.block_diag(self.matrix_x, self.matrix_z).view(self.field)
        return _mark_read_only(matrix)

    @property
    def graph_x(self) -> nx.DiGraph:
        """Subgraph of the Tanner graph for X-type parity checks."""
        data_nodes = [Node(index, is_data=True) for index in range(len(self))]
        check_nodes = [Node(index, is_data=False) for index in range(self.num_checks_x)]
        return self.graph.subgraph(data_nodes + check_nodes)

    @property
    def graph_z(self) -> nx.DiGraph:
        """Subgraph of the Tanner graph for Z-type parity checks."""
        data_nodes = [Node(index, is_data=True) for index in range(len(self))]
        check_nodes = [
            Node(index, is_data=False) for index in range(self.num_checks_x, self.num_checks)
        ]
        return self.graph.subgraph(data_nodes + check_nodes)

    def get_graph(self, pauli: PauliXZLike) -> nx.DiGraph:
        """Subgraph of the Tanner graph for pauli-type parity checks."""
        pauli = Pauli.coerce_xz(pauli)
        return self.graph_x if pauli is Pauli.X else self.graph_z

    def get_syndrome_subgraphs(self, *, strategy: str = "") -> tuple[nx.DiGraph, ...]:
        """Sequence of subgraphs of the Tanner graph that induces a syndrome extraction sequence.

        The sequence here enforces that X-type stabilizers are read out before Z-type stabilizers.
        See help(qldpc.codes.QuditCode.get_syndrome_subgraphs) for additional information.

        The 'strategy' argument to this method is only included for compatibility with
        QuditCode.get_syndrome_subgraphs.
        """
        if strategy:
            raise ValueError(
                f"{type(self)}.get_syndrome_subgraphs does not use an edge coloration strategy"
                f" (provided: {strategy})"
            )
        if self.is_subsystem_code:
            raise ValueError("Syndrome subgraphs are undefined for subsystem codes")
        return self.graph_x, self.graph_z

    @staticmethod
    def from_strings(
        checks: Sequence[str], field: int | type[galois.FieldArray] | None = None
    ) -> CSSCode:
        """Construct a CSSCode from the provided parity checks.

        Alias for QuditCode.from_strings(checks, field).to_css().  See help(QuditCode.from_strings).
        """
        return QuditCode.from_strings(checks, field).to_css()

    @staticmethod
    def from_qecdb_id(code_id: str, *, refresh: bool = False) -> CSSCode:
        """Retrieve a CSS code by ID from qecdb.org.

        This method requires network access, and caches retrieved data on disk, where it persists
        between sessions until a call passes ``refresh=True``.  See help(QuditCode.from_qecdb_id).

        Args:
            code_id: The ID of the code on qecdb.org.
            refresh: If True, retrieve the latest data from QECDB even if data for this ID is
                cached, and replace the cached data.
        """
        return QuditCode.from_qecdb_id(code_id, refresh=refresh).to_css()

    @staticmethod
    def from_qldpc_challenge_id(code_id: str, *, refresh: bool = False) -> CSSCode:
        """Retrieve a CSS code by ID from the Unitary Foundation qLDPC Challenge.

        This method requires network access, and caches retrieved data on disk, where it persists
        between sessions until a call passes ``refresh=True``.  The distance of the code is unknown
        (``None``) until the challenge has certified it.  See
        help(QuditCode.from_qldpc_challenge_id).

        Args:
            code_id: The ID of the code in the qLDPC Challenge.
            refresh: If True, retrieve the latest data from the challenge even if data for this ID
                is cached, and replace the cached data.
        """
        return QuditCode.from_qldpc_challenge_id(code_id, refresh=refresh).to_css()

    @property
    def is_subsystem_code(self) -> bool:
        """Is this code a subsystem code?

        That is, do some parity checks fail to commute with each other?
        """
        if self._is_subsystem_code is None:
            if self.field.order == 2:
                # multiply_binary is much faster than galois
                matrix_x = self.matrix_x.view(np.ndarray).astype(np.uint8)
                matrix_z = self.matrix_z.view(np.ndarray).astype(np.uint8)
                overlaps = multiply_binary(matrix_x, matrix_z.T)
            else:
                overlaps = self.matrix_x @ self.matrix_z.T
            self._is_subsystem_code = bool(np.any(overlaps))
        return self._is_subsystem_code

    @property
    def is_self_dual(self) -> bool:
        """Is this code self-dual?

        That is, do its X-type and Z-type parity checks span the same space?  For a stabilizer code,
        these are its stabilizers, and for a subsystem code, its gauge generators.
        """
        return np.array_equal(self.canonicalized.matrix_x, self.canonicalized.matrix_z)

    @property
    def is_swel(self) -> bool:
        """Is this code self-dual with equivalent logicals (SWEL)?

        A SWEL code is a self-dual CSS code for which there exists a basis of logical operators
        ``(Lx, Lz)`` with ``Lx = Lz``; that is, Hadamard-transforming any single-qudit logical Pauli
        X (in some logical Pauli basis) recovers the associated logical Pauli Z.

        In the case of stabilizer (non-subsystem) codes over a field with characteristic 2 (that is,
        over ``GF(2**m)``, which includes qubits with ``m = 1``), a self-dual CSS code is SWEL iff
        it has odd block length (Corollary 1 of arXiv:2503.19790), or at least one row of Lx (in any
        basis) has nonzero self-overlap (Theorem 1 of arXiv:2503.19790).

        This method first checks special cases covered by arXiv:2503.19790, and otherwise directly
        checks the existence of a logical operator basis ``(Lx, Lz)`` with ``Lx = Lz``.
        """
        if not self.is_self_dual:
            return False
        ops_x = self.get_logical_ops(Pauli.X)
        if not self.is_subsystem_code and self.field.characteristic == 2:
            return len(self) % 2 == 1 or any(op @ op for op in ops_x)
        return math.get_orthonormal_basis(ops_x, promise_full_rank=True) is not None

    def get_swel_logical_ops(self) -> galois.FieldArray:
        """Find a self-dual basis of logical operators for this code: (Lx, Lz) = (L, L).  Return L.

        Raise a ValueError if no such basis exists (see CSSCode.is_swel).
        """
        supports = (
            math.get_orthonormal_basis(self.get_logical_ops(Pauli.X), promise_full_rank=True)
            if self.is_self_dual
            else None
        )
        if supports is None:
            raise ValueError(
                "This code has no self-dual logical operator basis; it must be self-dual, and its"
                " logical operators must admit an orthonormal basis"
            )
        return supports

    def set_swel_logical_ops(self) -> Self:
        """Set the logical operators of this code to those of a self-dual logical operator basis.

        Raise a ValueError if this code is not SWEL (see CSSCode.is_swel).
        """
        supports = self.get_swel_logical_ops()
        return self.set_logical_ops_xz(supports, supports)

    @functools.cached_property
    def canonicalized(self) -> CSSCode:
        """The same code with its parity matrices in reduced row echelon form."""
        # Row-reduce the parity matrices, unless they are already reduced, and record the
        # subsystem flag and, for a stabilizer code, the dimension, which the ranks give.
        if self._is_canonicalized:
            return self
        is_subsystem_code = self.is_subsystem_code
        code = CSSCode(self.code_x.canonicalized, self.code_z.canonicalized)
        code._is_subsystem_code = is_subsystem_code  # known, so not re-verified
        if not is_subsystem_code:
            code._dimension = len(self) - code.num_checks

        # Keep the known distances, distance bounds, and operators, which row reduction leaves
        # unchanged, and mark the code as reduced.
        code._distance = self._distance
        code._distance_x = self._distance_x
        code._distance_z = self._distance_z
        code._distance_bound = self._distance_bound
        code._distance_bound_x = self._distance_bound_x
        code._distance_bound_z = self._distance_bound_z
        code._stabilizer_ops = self._stabilizer_ops
        code._gauge_ops = self._gauge_ops
        code._logical_ops = self._logical_ops
        code._is_canonicalized = True
        return code

    @staticmethod
    def equiv(code_a: AbstractCode, code_b: AbstractCode) -> bool:
        """Are the two codes equivalent?

        Two CSS codes are equivalent if they are over the same field, the rows of their X-type
        parity check matrices span the same space, and so do the rows of their Z-type parity check
        matrices.  Other codes are equivalent as AbstractCode.equiv decides.
        """
        if isinstance(code_a, CSSCode) and isinstance(code_b, CSSCode):
            return ClassicalCode.equiv(code_a.code_x, code_b.code_x) and ClassicalCode.equiv(
                code_a.code_z, code_b.code_z
            )
        return AbstractCode.equiv(code_a, code_b)

    def __len__(self) -> int:
        """Number of data qudits in this code."""
        return self.matrix_x.shape[1]

    @property
    def num_checks_x(self) -> int:
        """Number of X-type parity checks in this code."""
        return self.matrix_x.shape[0]

    @property
    def num_checks_z(self) -> int:
        """Number of Z-type parity checks in this code."""
        return self.matrix_z.shape[0]

    @property
    def num_checks(self) -> int:
        """Number of parity checks in this code."""
        return self.num_checks_x + self.num_checks_z

    @functools.cached_property
    def rank(self) -> int:
        """Rank of this code's parity check matrix.

        Equivalently, the number of linearly independent parity checks in this code.
        """
        return self.code_x.rank + self.code_z.rank

    def get_logical_ops(
        self, pauli: PauliXZLike | None = None, *, recompute: bool = False, symplectic: bool = False
    ) -> galois.FieldArray:
        """Basis of nontrivial logical Pauli operators for this code.

        Logical operators are represented by a matrix logical_ops with shape ``(2 * k, 2 * n)``,
        where k and n are, respectively, the numbers of logical and physical qudits in this code.
        Each row of logical_ops is a vector that represents a logical operator.  The first
        (respectively, second) n entries of this vector indicate the support of _physical_ X-type
        (respectively, Z-type) operators.  Similarly, the first (second) k rows correspond to
        _logical_ X-type (Z-type) operators.  The logical operators at rows j and ``j+k`` are dual
        to each other, which is to say that the logical operator at row j commutes with the logical
        operators in all other rows except row ``j+k``.

        If this method is passed a pauli operator (Pauli.X or Pauli.Z), it returns only the logical
        operators of that type.  This matrix has shape ``(k, n)`` by default, but is expanded into a
        matrix with shape ``(k, 2 * n)`` if this method is called with ``symplectic=True``.

        Logical X-type operators only address physical qudits by physical X-type operators, and
        logical Z-type operators only address physical qudits by physical Z-type operators.

        Logical operators are constructed with a method similar to that in Section 4.1 of
        Gottesman's thesis (arXiv:9705052), generalized for subsystem qudit codes.  The basic
        strategy is to fix the values of the logical operator matrix in the GL sector of the parity
        check matrix when written in standard form (see QuditCode.get_standard_form_data), and then
        fill in the remaining entries of the logical operator matrix as required by parity check
        constraints.

        For a subsystem code, these logical operators are bare: they commute with every gauge
        operator, so they can be heavier than the distance, which is dressed (see get_distance).
        """
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)

        # if requested, retrieve logical operators of one type only
        if pauli is not None:
            shape: tuple[int, ...]
            index: list[PauliXZ | slice]
            if symplectic:
                shape = (2, self.dimension, 2 * len(self))
                index = [pauli, slice(None), slice(None)]
            else:
                shape = (2, self.dimension, 2, len(self))
                index = [pauli, slice(None), pauli, slice(None)]
            return (
                self.get_logical_ops(recompute=recompute)
                .reshape(shape)[tuple(index)]
                .view(self.field)
            )

        # return logical operators if known and not asked to recompute
        if not (self._logical_ops is None or recompute):
            return _mark_read_only(self._logical_ops)

        # construct the standard-form parity check matrices
        (
            matrix_x,
            matrix_z,
            qudit_locs,
            (rows_sx, rows_gx, rows_sz, rows_gz),
            (cols_sx, cols_gx, cols_lx, cols_sz, _cols_gz, cols_lz),
        ) = self.get_standard_form_data_xz()

        # X/Z support of X/Z logical operators, as column vectors
        logicals_x = self.field.Zeros((len(self), self.dimension))
        logicals_z = self.field.Zeros((len(self), self.dimension))

        # "seed" the logical operators in the GL sector
        if not self.is_subsystem_code:
            logicals_x[cols_lz] = self.field.Identity(self.dimension)
            logicals_z[cols_lx] = self.field.Identity(self.dimension)

        else:
            # Restrict to the gauge-qudit rows (constraints) and define
            #   A = matrix_z[rows_gz, cols_gl] and
            #   B = matrix_x[rows_gx, cols_gl].
            # The GL-sector components of the logical operators,
            #   U = logicals_x[cols_gl] and
            #   V = logicals_z[cols_gl],
            # must satisfy
            #   (1) A @ U = 0,
            #   (2) B @ V = 0, and
            #   (3) U.T @ V = I.
            # Setting
            #   U = null_space(A).T and
            #   V = null_space(B).T @ M for some M
            # satisfies (1) and (2), and setting
            #   M = inv(U.T @ W) with W = null_space(B).T
            # satisfies (3), since U.T @ V = U.T @ W @ M = I.
            cols_gl = np.sort(_join_slices(cols_gx, cols_lx))
            mat_U = matrix_z[rows_gz, cols_gl].view(self.field).null_space().T
            mat_W = matrix_x[rows_gx, cols_gl].view(self.field).null_space().T
            mat_M = np.linalg.inv(mat_U.T @ mat_W)
            logicals_x[cols_gl] = mat_U
            logicals_z[cols_gl] = mat_W @ mat_M

        # fill in remaining entries by enforcing parity check constraints
        logicals_x[cols_sz] = -matrix_z[rows_sz] @ logicals_x
        logicals_z[cols_sx] = -matrix_x[rows_sx] @ logicals_z

        # move qudits back to their original locations, save logicals, and return
        permutation = np.argsort(qudit_locs)
        logicals_x = logicals_x[permutation]
        logicals_z = logicals_z[permutation]
        logical_ops = scipy.linalg.block_diag(logicals_x.T, logicals_z.T).view(self.field)

        self._logical_ops = logical_ops
        return _mark_read_only(logical_ops)

    def get_standard_form_data_xz(
        self,
    ) -> tuple[
        npt.NDArray[np.int_],  # standard-form matrix_x, with shape (self.dimension, len(self))
        npt.NDArray[np.int_],  # standard-form matrix_z, with shape (self.dimension, len(self))
        npt.NDArray[np.int_],  # qudit locations
        tuple[slice, slice, slice, slice],  # row sectors
        tuple[slice, Slice, Slice, slice, Slice, Slice],  # column sectors
    ]:
        """Construct the standard form X/Z parity check matrices with Gaussian elimination.

        See help(qldpc.codes.QuditCode.get_standard_form_data) for additional information.  The
        primary difference here is that this method returns the standard forms of matrix_x and
        matrix_z separately.
        """
        cols_lx: Slice
        cols_lz: Slice
        cols_gx: Slice
        cols_gz: Slice

        if not self.is_subsystem_code:
            # keep track of qudit locations as we swap them around
            qudit_locs: npt.NDArray[np.int_] = np.arange(len(self), dtype=int)

            # initialize matrix_x and matrix_z
            matrix_x = self.canonicalized.matrix_x.copy()
            matrix_z = self.canonicalized.matrix_z.copy()

            # identify pivots in the X sector, and move X pivots to the back
            pivots_x = math.first_nonzero_cols(matrix_x)
            other_x = [qq for qq in range(len(self)) if qq not in pivots_x]
            permutation: list[int] = other_x + list(pivots_x)
            matrix_x = matrix_x[:, permutation]
            matrix_z = matrix_z[:, permutation]
            qudit_locs = qudit_locs[permutation]

            # row reduce and identify pivots in the Z sector, and move Z pivots to the back
            matrix_z = matrix_z.row_reduce()
            pivots_z = math.first_nonzero_cols(matrix_z)
            other_z = [qq for qq in range(len(self)) if qq not in pivots_z]
            permutation = other_z + list(pivots_z)
            matrix_x = matrix_x[:, permutation]
            matrix_z = matrix_z[:, permutation]
            qudit_locs = qudit_locs[permutation]

            # some helpful numbers
            num_stabs_x = len(pivots_x)
            num_stabs_z = len(pivots_z)
            num_logicals = len(self) - num_stabs_x - num_stabs_z

            # row/column sectors of the parity check matrix
            rows_sx = slice(num_stabs_x)
            rows_sz = slice(num_stabs_z)
            cols_lx = cols_lz = slice(num_logicals)
            cols_sx = slice(cols_lx.stop, cols_lx.stop + num_stabs_x)
            cols_sz = slice(cols_sx.stop, cols_sx.stop + num_stabs_z)

            # fill in empty gauge sectors
            rows_gx = rows_gz = cols_gx = cols_gz = slice(0)

        else:
            # X-type and Z-type stabilizers in standard form
            stabilizers_x: npt.NDArray[np.int_] = self.get_stabilizer_ops(Pauli.X)
            stabilizers_z: npt.NDArray[np.int_] = self.get_stabilizer_ops(Pauli.Z)
            code = CSSCode(stabilizers_x, stabilizers_z)
            code._is_subsystem_code = False  # stabilizers commute
            (
                stabilizers_x,
                stabilizers_z,
                qudit_locs,
                (rows_sx, _, rows_sz, _),
                (cols_sx, _, _, cols_sz, _, cols_gl),
            ) = code.get_standard_form_data_xz()
            cols_gl = _join_slices(cols_gl)  # convert into indexable array

            # some helpful numbers
            num_stabs_x = len(stabilizers_x)
            num_stabs_z = len(stabilizers_z)
            num_gauges = self.gauge_dimension

            # canonicalized parity check matrices with qudits in the same order as above
            checks_x = self.canonicalized.matrix_x.copy()[:, qudit_locs]
            checks_z = self.canonicalized.matrix_z.copy()[:, qudit_locs]

            # row reduce X-type stabilizers + parity checks to ensure that gauge ops at the bottom
            permutation_x = _join_slices(cols_sx, cols_gl, cols_sz)
            matrix_x = np.vstack([stabilizers_x, checks_x])[:, permutation_x].view(self.field)
            matrix_x = ClassicalCode(matrix_x).canonicalized.matrix
            pivots_gx = math.first_nonzero_cols(matrix_x)[num_stabs_x:] - num_stabs_x
            matrix_x = matrix_x[:, np.argsort(permutation_x)]

            # row reduce Z-type stabilizers + parity checks to ensure that gauge ops at the bottom
            permutation_z = _join_slices(cols_sz, cols_gl, cols_sx)
            matrix_z = np.vstack([stabilizers_z, checks_z])[:, permutation_z].view(self.field)
            matrix_z = ClassicalCode(matrix_z).canonicalized.matrix
            pivots_gz = math.first_nonzero_cols(matrix_z)[num_stabs_z:] - num_stabs_z
            matrix_z = matrix_z[:, np.argsort(permutation_z)]

            """
            Row reducing the combiner stabilizer + gauge matrices added gauge ops to stabilizers to
            zero out entries above the gauge-pivot columns.  Remove the added gauge operators.
            """
            matrix_x[:num_stabs_x] += (
                stabilizers_x[:num_stabs_x, pivots_gx] @ matrix_x[num_stabs_x:]
            )
            matrix_z[:num_stabs_z] += (
                stabilizers_z[:num_stabs_z, pivots_gz] @ matrix_z[num_stabs_z:]
            )

            # identify row sectors for gauge ops
            rows_gx = slice(rows_sx.stop, rows_sx.stop + num_gauges)
            rows_gz = slice(rows_sz.stop, rows_sz.stop + num_gauges)

            # split logical vs. gauge column sectors
            cols_gx = cols_gl[pivots_gx]
            cols_gz = cols_gl[pivots_gz]
            cols_lx = [qq for qq in cols_gl if qq not in cols_gx]
            cols_lz = [qq for qq in cols_gl if qq not in cols_gz]

        return (
            matrix_x,
            matrix_z,
            qudit_locs,
            (rows_sx, rows_gx, rows_sz, rows_gz),
            (cols_sx, cols_gx, cols_lx, cols_sz, cols_gz, cols_lz),
        )

    def set_logical_ops_xz(
        self,
        logicals_ops_x: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        logicals_ops_z: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        *,
        skip_validation: bool = False,
    ) -> Self:
        """Set the logical operators of this code to the provided logical operators."""
        logical_ops = scipy.linalg.block_diag(logicals_ops_x, logicals_ops_z)
        return self.set_logical_ops(logical_ops, skip_validation=skip_validation)

    def set_logical_ops(
        self,
        logical_ops: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        *,
        skip_validation: bool = False,
    ) -> Self:
        """Set CSS-form logical operators for this CSS code."""
        logical_ops = np.asanyarray(logical_ops).view(self.field)
        dimension = self.dimension
        if logical_ops.ndim != 2 or logical_ops.shape != (2 * dimension, 2 * len(self)):
            raise ValueError(
                f"Expected logical operators with shape {(2 * dimension, 2 * len(self))}, "
                f"got {logical_ops.shape}"
            )
        if np.any(logical_ops[:dimension, len(self) :]) or np.any(
            logical_ops[dimension:, : len(self)]
        ):
            raise ValueError("CSS logical operators must be X-only followed by Z-only")
        return super().set_logical_ops(logical_ops, skip_validation=skip_validation)

    def set_logical_ops_x(
        self,
        logicals_ops_x: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        *,
        skip_validation: bool = False,
    ) -> Self:
        """Set the X-type logical operators of this code.

        Determine suitable Z-type logical operators automatically.  This choice is unique mod
        stabilizers.

        Let (Kx, Kz) and (Lx, Lz) denote the matrices of "old" and "new" logical operators of this
        code, each with shape ``(k, n)``.  We know Kx, Kz, and Lx.  To find a suitable choice of Lz,
        we write
        (1) ``Lz = M @ Kz`` for some basis-change matrix ``M in GL(k)``, and note that
        (2) ``Lz @ Lx.T = I_k``.
        Here ``I_k`` is the ``k × k`` identity matrix.

        Plugging (1) into (2), we find ``M = (Kz @ Lx.T)**-1``, and in turn plug M into (1) to get
        ``Lz = (Kz @ Lx.T)**-1 @ Kz``.
        """
        logicals_ops_x = np.asanyarray(logicals_ops_x).view(self.field)
        self._validate_logical_ops_shape(logicals_ops_x)
        old_logicals_z = self.get_logical_ops(Pauli.Z)
        new_logicals_z = np.linalg.inv(old_logicals_z @ logicals_ops_x.T) @ old_logicals_z
        return self.set_logical_ops_xz(
            logicals_ops_x, new_logicals_z, skip_validation=skip_validation
        )

    def set_logical_ops_z(
        self,
        logicals_ops_z: npt.NDArray[np.int_] | Sequence[Sequence[int]],
        *,
        skip_validation: bool = False,
    ) -> Self:
        """Set the Z-type logical operators of this code.

        Determine suitable X-type logical operators automatically.  This choice is unique mod
        stabilizers.

        Let (Kx, Kz) and (Lx, Lz) denote the matrices of "old" and "new" logical operators of this
        code, each with shape ``(k, n)``.  We know Kx, Kz, and Lz.  To find a suitable choice of Lx,
        we write
        (1) ``Lx = M @ Kx`` for some basis-change matrix ``M in GL(k)``, and note that
        (2) ``Lx @ Lz.T = I_k``.
        Here ``I_k`` is the ``k × k`` identity matrix.

        Plugging (1) into (2), we find ``M = (Kx @ Lz.T)**-1``, and in turn plug M into (1) to get
        ``Lx = (Kx @ Lz.T)**-1 @ Kx``.
        """
        logicals_ops_z = np.asanyarray(logicals_ops_z).view(self.field)
        self._validate_logical_ops_shape(logicals_ops_z)
        old_logicals_x = self.get_logical_ops(Pauli.X)
        new_logicals_x = np.linalg.inv(old_logicals_x @ logicals_ops_z.T) @ old_logicals_x
        return self.set_logical_ops_xz(
            new_logicals_x, logicals_ops_z, skip_validation=skip_validation
        )

    def get_stabilizer_ops(
        self,
        pauli: PauliXZLike | None = None,
        *,
        canonicalized: bool = False,
        recompute: bool = False,
        symplectic: bool = False,
    ) -> galois.FieldArray:
        """Basis of stabilizer group generators for this code.

        If ``canonicalized is True``, guarantee that the stabilizer matrix is canonicalized (i.e.,
        row-reduced) such that its rows are a minimal generating set for the stabilizer group.

        If passed a Pauli (Pauli.X or Pauli.Z), return only the generators of that type, with
        ``len(self)`` columns by default, or ``2 * len(self)`` if ``symplectic=True``.
        """
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)
        if self._stabilizer_ops is None and self.is_subsystem_code:
            if self.field.order == 2:
                # the bit-packed GF(2) routines are much faster than galois
                stabs_x, stabs_z = get_css_stabilizers(
                    self.matrix_x.view(np.ndarray).astype(np.uint8),
                    self.matrix_z.view(np.ndarray).astype(np.uint8),
                )
                # a hinted stabilizer code gets back its checks, which may be redundant
                stabilizer_ops = scipy.linalg.block_diag(
                    get_independent_rows(stabs_x), get_independent_rows(stabs_z)
                )
                dtype = np.result_type(self.matrix_x.dtype, self.matrix_z.dtype)
                self._stabilizer_ops = stabilizer_ops.astype(dtype).view(self.field)
            else:
                # keep gauge combinations in each sector that commute with the opposite sector
                stabs_and_gauges_x = self.canonicalized.get_matrix(Pauli.X)
                stabs_and_gauges_z = self.canonicalized.get_matrix(Pauli.Z)
                stabs_and_logs_x = stabs_and_gauges_z.null_space()
                stabs_and_logs_z = stabs_and_gauges_x.null_space()
                stabs_and_gauges_and_logs_x = np.vstack([stabs_and_gauges_x, stabs_and_logs_x])
                stabs_and_gauges_and_logs_z = np.vstack([stabs_and_gauges_z, stabs_and_logs_z])
                assert isinstance(stabs_and_gauges_and_logs_x, galois.FieldArray)
                assert isinstance(stabs_and_gauges_and_logs_z, galois.FieldArray)

                stabs_x = stabs_and_gauges_and_logs_z.null_space()
                stabs_z = stabs_and_gauges_and_logs_x.null_space()
                self._stabilizer_ops = scipy.linalg.block_diag(stabs_x, stabs_z).view(self.field)

        stabilizer_ops = QuditCode.get_stabilizer_ops(
            self, pauli, recompute=recompute, canonicalized=canonicalized
        )
        if symplectic or pauli is None:
            return stabilizer_ops
        num_ops = len(stabilizer_ops)
        return stabilizer_ops.reshape(num_ops, 2, len(self))[:, pauli, :].view(self.field)

    def get_gauge_ops(
        self, pauli: PauliXZLike | None = None, *, recompute: bool = False, symplectic: bool = False
    ) -> galois.FieldArray:
        """Basis of nontrivial logical Pauli operators for the gauge qudits of this code.

        Nontrivial logical Pauli operators for the gauge qudits are organized similarly to the
        logical Pauli operators computed by CSSCode.get_logical_ops.  If passed a Pauli, return only
        the operators of that type, with ``len(self)`` columns by default, or ``2 * len(self)`` if
        ``symplectic=True``.
        """
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)
        gauge_ops = QuditCode.get_gauge_ops(self, pauli, recompute=recompute)
        if symplectic or pauli is None:
            return gauge_ops
        return gauge_ops.reshape(len(gauge_ops), 2, len(self))[:, pauli, :].view(self.field)

    def get_destabilizer_ops(
        self, pauli: PauliXZLike | None = None, *, symplectic: bool = False
    ) -> galois.FieldArray:
        """The destabilizers of this code.

        See help(qldpc.codes.QuditCode.get_destabilizer_ops) for an explanation of destabilizers.
        If passed a Pauli, return only the destabilizers of that type, with ``len(self)`` columns by
        default, or ``2 * len(self)`` if ``symplectic=True``.
        """
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)
        destabilizer_ops = QuditCode.get_destabilizer_ops(self, pauli)
        if symplectic or pauli is None:
            return destabilizer_ops
        num_ops = len(destabilizer_ops)
        return destabilizer_ops.reshape(num_ops, 2, len(self))[:, pauli, :].view(self.field)

    def dual(self) -> CSSCode:
        """The dual of this code, which swaps the roles of logical and gauge operators.

        See help(qldpc.codes.QuditCode.dual) for an explanation.
        """
        matrix_x = np.vstack([self.get_stabilizer_ops(Pauli.X), self.get_logical_ops(Pauli.X)])
        matrix_z = np.vstack([self.get_stabilizer_ops(Pauli.Z), self.get_logical_ops(Pauli.Z)])
        code = CSSCode(matrix_x, matrix_z)
        code._is_subsystem_code = self.dimension != 0  # logical operators do not all commute
        code._stabilizer_ops = self._stabilizer_ops
        code._logical_ops = self._gauge_ops
        code._gauge_ops = self._logical_ops
        return code

    def get_code_params(
        self,
        *,
        bound: int | bool | None = None,
        decoder: decoders.DeferredErrorDecoderInput = None,
        **bound_kwargs: Any,
    ) -> tuple[int, int, int | Literal[NoDistance.NAN]]:
        """Compute the parameters of this code: ``[n,k,d]``.

        Args:
            bound: If False, 0, or None (the default), compute the exact code distance.  Otherwise,
                compute an upper bound on code distance by minimizing over int(bound) independent
                randomized upper bounds; see help(get_distance_bound).
            decoder: Decoder input used to bound distance; see help(get_distance_bound).
            **bound_kwargs: Keyword arguments to pass to get_distance_bound.

        Returns:
            A tuple ``(n, k, d)``, where:
                - n is the number of data qudits
                - k is the number of encoded ("logical") qudits
                - d is the code distance (or an upper bound on code distance), an integer, or
                  ``NO_DISTANCE`` if the code encodes nothing.  For a subsystem code, it is dressed
                  (see :meth:`get_distance`).
        """
        dimension = self.dimension
        distance = self.get_distance(bound=bound, decoder=decoder, **bound_kwargs)
        return len(self), dimension, distance

    def get_distance(
        self,
        pauli: PauliXZLike | None = None,
        *,
        bound: int | bool | None = None,
        decoder: decoders.DeferredErrorDecoderInput = None,
        method: DistanceMethod = "auto",
        **bound_kwargs: Any,
    ) -> int | Literal[NoDistance.NAN]:
        """Compute (or upper bound) the minimum weight of nontrivial logical operators.

        For a subsystem code, logical operators are dressed: they may be multiplied by gauge
        operators.  :func:`~qldpc.codes.distance.get_distance_from_checks` says how to find the bare
        distance instead, if the code is binary.

        Args:
            pauli: If passed qldpc.objects.Pauli.X, compute the X-distance (minimum weight of an
                X-type logical operator).  If passed qldpc.objects.Pauli.Z, compute the Z-distance.
                The strings "X" and "Z" (case-insensitive) are also accepted.  If None (the
                default), minimize over X and Z.
            bound: If False, 0, or None (the default), compute the exact code distance.  Otherwise,
                compute an upper bound on code distance by minimizing over int(bound) independent
                randomized upper bounds; see help(get_distance_bound).
            decoder: Decoder input used to bound distance; see help(get_distance_bound).
            method: The exact-distance method for a binary code (see
                :data:`~qldpc.codes.distance.DistanceMethod`, and :meth:`get_distance_exact` for
                closed forms), unused when bounding the distance.  Nonbinary calculations use
                exhaustive enumeration, and reject ``"connected_cluster"``.
            **bound_kwargs: Keyword arguments to pass to get_distance_bound.

        Returns:
            An integer distance (or bound) if it is defined, and ``NO_DISTANCE`` otherwise.

        Raises:
            ValueError: If the method is unknown, or is ``"connected_cluster"`` for a nonbinary
                code.
        """
        method = _validate_distance_method(method)
        self._reject_nonbinary_connected_cluster(method)
        if not bound:
            if decoder is not None or bound_kwargs:
                warnings.warn(
                    "Distance bounding arguments are ignored when computing an exact distance",
                    stacklevel=get_external_caller_stacklevel(),
                )
            return self.get_distance_exact(pauli, method=method)
        return self.get_distance_bound(
            num_trials=int(bound), pauli=pauli, decoder=decoder, **bound_kwargs
        )

    def get_distance_exact(
        self,
        pauli: PauliXZLike | None = None,
        *,
        cutoff: int = 1,
        method: DistanceMethod = "auto",
    ) -> int | Literal[NoDistance.NAN]:
        """Compute the exact minimum weight of nontrivial logical operators.

        For a subsystem code, logical operators are dressed: they may be multiplied by gauge
        operators.  :func:`~qldpc.codes.distance.get_distance_from_checks` says how to find the bare
        distance instead, if the code is binary.  The cost of this computation generally grows
        exponentially with the size of the code.  A distance that a search computes is remembered
        for later calls unless cutoff is greater than 1.

        Args:
            pauli: If passed qldpc.objects.Pauli.X, compute the X-distance (minimum weight of an
                X-type logical operator).  If passed qldpc.objects.Pauli.Z, compute the Z-distance.
                The strings "X" and "Z" (case-insensitive) are also accepted.  If None (the
                default), minimize over X and Z.
            cutoff: Exit and return once an upper bound on distance falls to or below this cutoff.
                Deprecated: a float or a bool warns, and acts as its floor or its integer; pass an
                integer instead.
            method: The exact-distance method for a binary code (see
                :data:`~qldpc.codes.distance.DistanceMethod`).  Closed forms that search classical
                codes, such as those of hypergraph product codes, search them with the same method.
                Nonbinary calculations use exhaustive enumeration, and reject
                ``"connected_cluster"``.

        Returns:
            An integer distance if it is defined, or ``NO_DISTANCE`` otherwise.  With a cutoff
            greater than 1, a result at or below the cutoff may be only an upper bound on distance,
            while a result above it is exact.

        Raises:
            ValueError: If the method is unknown, or is ``"connected_cluster"`` for a nonbinary
                code.
        """
        cutoff = _deprecations.as_integer_cutoff(cutoff)  # DEPRECATED: see qldpc._deprecations
        method = _validate_distance_method(method)
        self._reject_nonbinary_connected_cluster(method)
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)
        if (known_distance := self.get_distance_if_known(pauli)) is not None:
            return known_distance

        if (distance := self._get_distance_exact(pauli, method=method)) is not NotImplemented:
            self._distance_x = distance if pauli is Pauli.X else self._distance_x
            self._distance_z = distance if pauli is Pauli.Z else self._distance_z
            self._distance = distance if pauli is None else self._distance
            return distance

        # Subclasses with specialized formulas keep control of their exact-distance calculation.
        # Brute force searches the two sectors separately, so it may as well remember both.
        if (
            pauli is None
            and method != "brute_force"
            and self.field is galois.GF2
            and type(self)._get_distance_exact is CSSCode._get_distance_exact
        ):
            if self._equal_distance_xz:
                return self.get_distance_exact(Pauli.X, cutoff=cutoff, method=method)

            # At most one sector is known, since the distance would be known otherwise.  A known
            # sector caps the search of the other.
            known_x = self.get_distance_if_known(Pauli.X)
            known_z = self.get_distance_if_known(Pauli.Z)
            sector: PauliXZ | None = None
            upper_bound: int | None = None
            if known_x is not None:
                sector, upper_bound = Pauli.Z, int(known_x)
            elif known_z is not None:
                sector, upper_bound = Pauli.X, int(known_z)
            distance = self._get_distance_of_sectors(
                sector, method, cutoff=cutoff, upper_bound=upper_bound
            )
            if cutoff <= 1:
                # The joint search proves only the minimum, not either individual sector distance.
                self._distance = distance
            return distance

        if pauli is None:
            return min(
                self.get_distance_exact(Pauli.X, cutoff=cutoff, method=method),
                self.get_distance_exact(Pauli.Z, cutoff=cutoff, method=method),
            )

        # we do not know the exact distance, so compute it
        if self.field is galois.GF2:
            distance = self._get_distance_of_sectors(pauli, method, cutoff=cutoff)

        else:
            warnings.warn(
                "Computing the exact distance of a non-binary code may take a (very) long time",
                stacklevel=get_external_caller_stacklevel(),
            )
            distance = len(self)
            logical_ops, stabilizers = self._get_logical_ops_and_trivial_ops(pauli)
            code_logical_ops = ClassicalCode.from_generator(logical_ops)
            code_stabilizers = ClassicalCode.from_generator(stabilizers)
            for word_l, word_s in itertools.product(
                code_logical_ops.iter_words(skip_zero=True),
                code_stabilizers.iter_words(),
            ):
                distance = min(distance, int(np.count_nonzero(word_l + word_s)))
                if distance <= cutoff:
                    break

        if cutoff <= 1:
            # save the exact distance
            if pauli is Pauli.X or self._equal_distance_xz:
                self._distance_x = distance
            if pauli is Pauli.Z or self._equal_distance_xz:
                self._distance_z = distance
            if self._distance_x is not None and self._distance_z is not None:
                self._distance = min(self._distance_x, self._distance_z)

        return distance

    def get_distance_if_known(
        self, pauli: PauliXZLike | None = None
    ) -> int | Literal[NoDistance.NAN] | None:
        """Retrieve a distance, if known.

        Otherwise, return None.
        """
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)

        # the distances of dimension-0 codes are undefined
        if self.dimension == 0:
            self._distance = self._distance_x = self._distance_z = NO_DISTANCE

        if pauli is Pauli.X:
            return self._distance_x
        elif pauli is Pauli.Z:
            return self._distance_z
        return (
            min(self._distance_x, self._distance_z)
            if self._distance_x is not None and self._distance_z is not None
            else self._distance
        )

    @format_docstring(
        gap_options=sorted(_GAP_DISTANCE_BOUND_KWARGS),
        sqetch_options=sorted(_SQETCH_DISTANCE_BOUND_KWARGS),
    )
    def get_distance_bound(
        self,
        num_trials: int | None = None,
        pauli: PauliXZLike | None = None,
        *,
        cutoff: int | None = None,
        decoder: decoders.DeferredErrorDecoderInput = None,
        backend: DistanceBackend = "auto",
        **bound_kwargs: Any,
    ) -> int | Literal[NoDistance.NAN]:
        """Estimate an upper bound on code distance with a randomized algorithm.

        Set ``backend="gap"`` to use GAP's QDistRnd package or ``backend="sqetch"`` to use the
        optional GPU-accelerated random-ISD estimator.  By default, ``backend="auto"`` chooses the
        first applicable backend in this order: an installed sqetch for binary CSS codes,
        GAP/QDistRnd if a GAP binding or executable can be called (see
        :func:`qldpc.external.gap.is_callable`), then the decoder-based algorithm.  Automatic
        selection therefore never falls back to the manual copy/paste GAP workflow, which requires
        ``backend="gap"``, but GAP may still ask on standard input before installing a missing
        GUAVA or QDistRnd package.

        Every backend gives an upper bound on the distance, which is dressed for a subsystem code.
        The decoder-based algorithm may need more trials for subsystem codes whose stabilizers are
        much heavier than their gauge generators, such as subsystem hypergraph product codes.

        Args:
            num_trials: Minimize over this many independent upper bounds.  If ``None`` (the
                default), return the best known upper bound on distance, or compute a single upper
                bound if no bound is known.
            pauli: If passed qldpc.objects.Pauli.X, compute the X-distance (minimum weight of an
                X-type logical operator).  If passed qldpc.objects.Pauli.Z, compute the Z-distance.
                The strings "X" and "Z" (case-insensitive) are also accepted.  If None (the
                default), minimize over X and Z, splitting the num_trials trials between them.
            cutoff: Exit early once the upper bound falls to or below this cutoff.
            decoder: Decoder input for the decoder-based algorithm; see
                help(get_distance_bound_with_decoder).  Providing a decoder selects the
                ``"decoder"`` backend when ``backend="auto"``.
            backend: ``"auto"`` (the default), ``"gap"``, ``"sqetch"``, or ``"decoder"``.  Explicit
                ``"gap"`` always requests QDistRnd and never silently falls back.  ``"sqetch"``
                requires the optional dependency and a CUDA-capable GPU.  The ``"gap"`` and
                ``"sqetch"`` backends cannot be combined with ``decoder``.
            **bound_kwargs: Keyword arguments to pass to the downstream distance bounding method.
                For ``"gap"``, recognized options are {gap_options}.  For ``"sqetch"``, recognized
                options are {sqetch_options}.  With ``"auto"``, options for sqetch or GAP select
                that backend, and raise a ValueError if it is unavailable.

        Returns:
            An upper bound on distance if it is defined, or ``NO_DISTANCE`` otherwise.  If the exact
            distance is already known, it is returned.  The returned bound is never worse than the
            best bound already known for this code, and the best bound is remembered for later
            calls.

        Raises:
            NotImplementedError: If the manual GAP workflow is declined with ``backend="gap"``.
            TypeError: If num_trials is not an integer or None.
            ValueError: If backend is not ``"auto"``, ``"decoder"``, ``"gap"``, or ``"sqetch"``, if
                decoder is prebuilt or is combined with the ``"gap"`` or ``"sqetch"`` backend, if
                given options that the selected backend does not recognize, if options select an
                unavailable backend with ``backend="auto"``, or if the decoder-based algorithm fails
                to find a logical operator.
        """
        _validate_distance_backend(backend)
        _validate_num_trials(num_trials)
        pauli = None if pauli is None else Pauli.coerce_xz(pauli)
        reject_prebuilt_decoder(decoder, _CSS_DISTANCE_BOUND_REASON)
        if (known_distance := self.get_distance_if_known(pauli)) is not None:
            return known_distance
        known_bound = self._get_distance_bound_if_known(pauli)
        if num_trials is None and known_bound is not None:
            return known_bound
        num_trials = 1 if num_trials is None else num_trials
        best_bound = len(self) if known_bound is None else known_bound
        if num_trials == 0 or (cutoff is not None and best_bound <= cutoff):
            return best_bound

        if decoder is not None:
            if backend not in ("auto", "decoder"):
                raise ValueError(
                    f"decoder cannot be combined with the {backend!r} distance backend"
                )
            backend = "decoder"

        if pauli is None:
            # minimize over X and Z bounds with roughly half the number of trials each
            num_trials_xz = [num_trials // 2, (num_trials + 1) // 2]
            random.shuffle(num_trials_xz)
            sector_bounds = [
                self.get_distance_bound(
                    num_trials=num_trials,
                    pauli=pauli,
                    cutoff=cutoff,
                    decoder=decoder,
                    backend=backend,
                    **bound_kwargs,
                )
                for pauli, num_trials in zip(PAULIS_XZ, num_trials_xz)
            ]
            return min(best_bound, *sector_bounds)

        backend = _resolve_distance_backend(
            backend, bound_kwargs, is_binary=self.field is galois.GF2
        )

        if backend == "decoder":
            bound = self.get_distance_bound_with_decoder(
                pauli, num_trials, cutoff=cutoff, decoder=decoder, **bound_kwargs
            )
            return self._update_distance_bound(bound, pauli)

        if backend == "sqetch":
            if unknown := set(bound_kwargs) - _SQETCH_DISTANCE_BOUND_KWARGS:
                raise ValueError(f"Arguments not recognized by sqetch: {sorted(unknown)}")
            bound = external.sqetch.get_distance_bound(
                self, num_trials, pauli, cutoff=cutoff, **bound_kwargs
            )
            return self._update_distance_bound(bound, pauli)

        if unknown_gap := sorted(set(bound_kwargs) - _GAP_DISTANCE_BOUND_KWARGS):
            raise ValueError(f"Arguments not recognized by GAP/QDistRnd: {unknown_gap}")
        if not external.gap.is_installed():
            raise NotImplementedError(
                "GAP/QDistRnd was explicitly requested but GAP 4 is not installed."
            )

        # GAP estimates the Z-distance of CSS codes, so flip X/Z if necessary
        code = self
        if pauli is not Pauli.Z:
            code = CSSCode(self.matrix_z, self.matrix_x)
            code._is_subsystem_code = self._is_subsystem_code  # known, so not re-verified
        maxav = bound_kwargs.get("maxav", "fail")
        bound = _codes.get_qdistrnd_distance_bound(
            code.get_stabilizer_ops(Pauli.X),
            num_trials,
            matrix_z=code.matrix_z,
            cutoff=cutoff,
            maxav=maxav,
        )
        return self._update_distance_bound(bound, pauli)

    def get_distance_bound_with_decoder(
        self,
        pauli: PauliXZLike,
        num_trials: int = 1,
        *,
        cutoff: int | None = None,
        decoder: decoders.DeferredErrorDecoderInput = None,
        **decoder_kwargs: Any,  # DEPRECATED: see qldpc._deprecations
    ) -> int | Literal[NoDistance.NAN]:
        r"""Use a randomized algorithm to compute an upper bound on code distance.

        Specifically, use the algorithm described in arXiv:2308.07915, also explained below.  For a
        subsystem code, it finds dressed logical operators (see get_distance).  Subsystem codes
        whose stabilizers are much heavier than their gauge generators, such as subsystem hypergraph
        product codes, may need more trials.

        Args:
            pauli: If passed qldpc.objects.Pauli.X, compute the X-distance (minimum weight of an
                X-type logical operator).  If passed qldpc.objects.Pauli.Z, compute the Z-distance.
            num_trials: Minimize over this many independent upper bounds, or fewer if there are
                fewer distinct decoding problems, as explained below.
            cutoff: Exit early once the upper bound falls to or below this cutoff.
            decoder: An error-decoder specification such as ``decoders.bp_osd(...)``, or None to
                select the default.  It is built for an internal effective check matrix.
            **decoder_kwargs: Deprecated decoder-selection options; pass a specification as
                ``decoder=`` instead.

        For ease of language, we henceforth assume without loss of generality that we are computing
        an X-distance, and tentatively assume that `num_trials == 1`.

        Pick a random Z-type logical operator ``Z(w_z)`` whose support is indicated by the bitstring
        ``w_z``.  We now wish to find a low-weight Pauli-X string ``X(w_x)`` that

            (a) has a trivial syndrome, and
            (b) anti-commutes with ``Z(w_z)``,

        which together would imply that ``X(w_x)`` is a nontrivial X-type logical operator.
        Mathematically, these conditions are equivalent to requiring that

            (a) ``H_z @ w_x = 0``, and
            (b) ``w_z @ w_x = 1``,

        where ``H_z`` is the parity check matrix of the Z-type subcode that witnesses X-type errors.

        For a subsystem code, ``H_z`` is instead a basis of its Z-type stabilizers, and ``Z(w_z)``
        is a bare logical operator from get_logical_ops, which commutes with every gauge operator.
        A solution ``X(w_x)`` then commutes with the stabilizers, and is not a gauge operator, since
        it anti-commutes with ``Z(w_z)``: it is a dressed logical operator.  Conversely, every
        dressed logical X operator anti-commutes with some bare logical Z operator.

        Conditions (a) and (b) can be combined into the single block-matrix equation::

            ⌈ H_z   ⌉         ⌈ 0 ⌉
            ⌊ w_z.T ⌋ @ w_x = ⌊ 1 ⌋,

        where the "0" on the top right is interpreted as a zero vector.  This equation can be solved
        by decoding the syndrome ``[ 0, 0, ..., 0, 1 ].T`` for the parity check matrix
        ``[ H_z; w_z.T ]``.  If the decoder succeeds in finding a solution ``w_x``, this solution
        corresponds to a logical X type operator ``X(w_x)`` -- and presumably one of low Hamming
        weight, assuming that the decoder tries to find low-weight solutions to the decoding
        problem.  The Hamming weight ``|w_x|`` is then our upper bound on the X-distance of this
        code.  If the decoder fails to find a solution, try again with a new random logical
        operator ``Z(w_z)``.

        In practice, we want to minimize over many randomized trials that compute an upper bound.
        To avoid constructing a new decoder for every trial, we set the effective parity check
        matrix to ``[ H_z; L_z ]``, where ``L_z`` is a matrix whose rows are a minimal basis for
        nontrivial logical Z-type operators.  In each trial, we then construct an effective syndrome
        by enforcing that it has trivial stabilizers and that it anti-commutes with a random nonzero
        choice of the logical operators in ``L_z``.  Choices that are equal up to a scalar factor
        define equivalent decoding problems, so each problem is decoded at most once.  At most 100
        problems beyond ``num_trials`` are drawn to replace problems on which the decoder fails.

        A code without logical qudits has no distance, and gives ``NO_DISTANCE``.

        Raises:
            ValueError: If the decoder fails to infer an error that reproduces its syndrome in every
                decoding problem that it attempts.
        """
        pauli = Pauli.coerce_xz(pauli)
        reject_prebuilt_decoder(decoder, _CSS_DISTANCE_BOUND_REASON)
        cutoff = cutoff or 0
        if self.dimension == 0:
            return NO_DISTANCE

        # pretend without loss of generality that we are computing the X-distance
        pauli_z: PauliXZ = Pauli.Z if pauli is Pauli.X else Pauli.X
        # dressed logical operators need only commute with the stabilizers
        matrix_z = (
            self.get_stabilizer_ops(pauli_z) if self.is_subsystem_code else self.get_matrix(pauli_z)
        )
        logical_ops_z = self.get_logical_ops(pauli_z)

        # initialize a decoder for an effective check matrix
        effective_check_matrix = np.vstack([matrix_z, logical_ops_z]).view(self.field)
        if decoder_kwargs:  # DEPRECATED: see qldpc._deprecations
            decoder = merge_legacy_decoder_args(effective_check_matrix, decoder, decoder_kwargs)
        error_decoder = build_error_decoder(effective_check_matrix, decoder=decoder)

        def get_problems() -> Iterator[_DecodingProblem]:
            """Get decoding problems for random X-type logical operators."""
            num_draws = num_trials + _NUM_SPARE_DECODING_PROBLEMS
            for coefficients in _get_random_directions(self.field, self.dimension, num_draws):
                effective_syndrome = self.field.Zeros(len(effective_check_matrix))
                effective_syndrome[-self.dimension :] = coefficients
                yield error_decoder, effective_check_matrix, effective_syndrome

        return _minimize_decoded_weight(get_problems(), num_trials, len(self), cutoff)

    def forget_distance(self) -> Self:
        """Forget the known distances (and known distance bounds) of this code."""
        self._distance_x = self._distance_z = self._distance = None
        self._distance_bound_x = self._distance_bound_z = self._distance_bound = None
        return self

    def conjugated(self, qudits: slice | Sequence[int] | None = None) -> QuditCode:
        """Apply local Fourier transforms, swapping X-type and Z-type operators.

        Args:
            qudits: The qudits to transform.  If None, transform all qudits.
        """
        code = super().conjugated(qudits).maybe_to_css()
        code._distance_bound = self._get_distance_bound_if_known()
        if isinstance(code, CSSCode):
            conjugated = np.zeros(len(self), dtype=bool)
            conjugated[slice(None) if qudits is None else qudits] = True
            # conjugating all qudits swaps the roles of X-type and Z-type operators
            if conjugated.all():
                code._distance_x, code._distance_z = self._distance_z, self._distance_x
                code._distance_bound_x = self._distance_bound_z
                code._distance_bound_z = self._distance_bound_x
        return code

    def deformed(
        self, circuit: str | stim.Circuit, *, preserve_logicals: bool = False
    ) -> QuditCode:
        """Deform a qubit code by the given circuit.

        Args:
            circuit: The circuit to apply to the data qubits of this code.
            preserve_logicals: If True, set the logical operators of the deformed code to those of
                the original code, throwing an error if the original logical operators are invalid
                for the deformed code.  Default: False.
        """
        deformed = super().deformed(circuit, preserve_logicals=preserve_logicals)
        code = deformed.maybe_to_css()
        if preserve_logicals and isinstance(code, CSSCode):
            # The original logicals are in CSS form and already validated against the new checks.
            code._logical_ops = deformed._logical_ops
        return code

    @staticmethod
    def stack(codes: Sequence[QuditCode], inherit_logicals: bool = True) -> CSSCode:
        """Stack the given CSS codes.

        The stacked code is obtained by having the input codes act on disjoint sets of bits.
        Stacking two codes with parameters ``[n_1, k_1, d_1]`` and ``[n_2, k_2, d_2]``, for example,
        results in a single code with parameters ``[n_1 + n_2, k_1 + k_2, min(d_1, d_2)]``.
        """
        css_codes = [code for code in codes if isinstance(code, CSSCode)]
        if len(css_codes) != len(codes):
            raise TypeError("CSSCode.stack requires CSSCode inputs")
        code_x = ClassicalCode.stack([code.code_x for code in css_codes])
        code_z = ClassicalCode.stack([code.code_z for code in css_codes])
        is_subsystem_code = any(code.is_subsystem_code for code in codes)
        code = CSSCode(
            code_x,
            code_z,
            promise_equal_distance_xz=all(code._equal_distance_xz for code in css_codes),
        )
        code._is_subsystem_code = is_subsystem_code  # known, so not re-verified
        if inherit_logicals:
            logicals_x = [code.get_logical_ops(Pauli.X) for code in css_codes]
            logicals_z = [code.get_logical_ops(Pauli.Z) for code in css_codes]
            code.set_logical_ops_xz(
                scipy.linalg.block_diag(*logicals_x),
                scipy.linalg.block_diag(*logicals_z),
            )
        return code

    @staticmethod
    def concatenate(
        outer: QuditCode,
        inner: QuditCode,
        inner_physical_to_outer_logical: Mapping[int, int] | Sequence[int] | None = None,
        *,
        inherit_logicals: bool = True,
    ) -> CSSCode:
        """Concatenate two CSS codes.

        The concatenated code uses the logical qudits of the "outer" code as the physical qudits of
        the "inner" code, with inner_physical_to_outer_logical defining the map from inner physical
        qudit index to outer logical qudit index.

        This method nominally assumes that len(inner_physical_to_outer_logical) is equal to both the
        number of logical qudits of the outer code and the number of physical qudits of the inner
        code.  If len(inner_physical_to_outer_logical) is larger than the number of outer logicals
        or inner physicals, then copies of the outer and inner codes are used (stacked together) to
        match the expected number of "intermediate" qudits.  If no inner_physical_to_outer_logical
        mapping is provided, then this method "interleaves" intermediate qubits, using each logical
        qubit of an outer block as a physical qubit of a different inner code block.

        If ``inherit_logicals is True``, use the logical operators of the inner code as the logical
        operators of the concatenated code.  Otherwise, logical operators of the concatenated code
        get recomputed from scratch.
        """
        if not isinstance(outer, CSSCode) or not isinstance(inner, CSSCode):
            raise TypeError("CSSCode.concatenate requires CSSCode inputs")

        # stack copies of the outer and inner codes (if necessary) and permute outer logicals
        outer, inner = QuditCode._standardize_concatenation_inputs(
            outer, inner, inner_physical_to_outer_logical
        )
        assert isinstance(outer, CSSCode) and isinstance(inner, CSSCode)

        """
        Parity checks inherited from the inner code are nominally defined in terms of their support
        on logical operators of the outer code.  Expand these parity checks into their support on
        the physical qudits of the outer code.
        """
        inner_checks_x = inner.matrix_x @ outer.get_logical_ops(Pauli.X)
        inner_checks_z = inner.matrix_z @ outer.get_logical_ops(Pauli.Z)

        # combine parity checks of the outer and inner codes
        code = CSSCode(
            np.vstack([outer.matrix_x, inner_checks_x]),
            np.vstack([outer.matrix_z, inner_checks_z]),
        )

        if inherit_logicals:
            code._logical_ops = inner.get_logical_ops() @ outer.get_logical_ops()
        return code

    def get_logical_error_rate_func(
        self,
        num_samples: int,
        max_error_rate: float = 0.1,
        pauli_bias: Sequence[float] | None = None,
        *,
        min_error_weight: int = 1,
        decoder: decoders.DecoderInput = None,
        decoder_x: decoders.DecoderInput = None,
        decoder_z: decoders.DecoderInput = None,
        seed: np.random.Generator | int | None = None,
        decoder_x_kwargs: dict[str, Any] | None = None,  # DEPRECATED: see qldpc._deprecations
        decoder_z_kwargs: dict[str, Any] | None = None,  # DEPRECATED: see qldpc._deprecations
        **decoder_kwargs: Any,  # DEPRECATED: see qldpc._deprecations
    ) -> ErrorRateFunc:
        """Construct a function from physical --> logical error rate in a code capacity model.

        In addition to the logical error rate, the constructed function returns an uncertainty in
        that logical error rate: a posterior standard deviation covering statistical error alone
        (see help(qldpc.codes.ErrorRateFunc)).

        The physical error rate provided to the constructed function is the probability with which
        each qudit experiences a Pauli error.  The constructed function will throw an error if given
        a physical error rate larger than max_error_rate.  If a pauli_bias is provided, it is
        treated as the relative probabilities of an X, Y, and Z error on each qudit; otherwise,
        these errors occur with equal probability, corresponding to a depolarizing error.  For
        qudits of dimension q > 2, each nonzero X-type and Z-type component of an error is a
        uniformly random nonzero element of the field of the code.  The bias changes only the
        sampled errors: the decoders of the X and Z sectors are each built once, by default with a
        uniform prior on each qudit that depends neither on pauli_bias nor on the physical error
        rate at which the constructed function is evaluated.  Replacing it with another uniform
        prior does not change the output of decoders that minimize error weight, such as MWPM, or of
        min-sum belief propagation.  To choose sector-specific priors anyway, pass specifications
        such as ``decoders.bp_osd(error_channel=...)`` as ``decoder_x=`` and ``decoder_z=``.

        The logical error rate returned by the constructed function is the probability that a code
        error (obtained by sampling independent errors on all qudits) is converted into a logical
        error by the decoder, given that the decoder does not discard it.

        The X and Z sectors are decoded independently: the X-type part of an error is decoded from
        its syndrome against the Z-type stabilizers, and the Z-type part from its syndrome against
        the X-type stabilizers.  Decoding fails if it fails in either sector, and a sample is
        discarded if either sector is discarded.  Pass a decoder specification such as
        ``decoders.bp_osd(...)`` as ``decoder=`` for both sectors, or set ``decoder_x=`` (for X-type
        errors) and ``decoder_z=`` (for Z-type errors) separately.  An omitted sector uses the
        shared ``decoder=`` specification.  With no specification, the default is BP+OSD for binary
        codes and GUF otherwise.  For a binary code, a specification that predicts observables
        natively is built as an observable decoder for the code-capacity detector error model of
        each sector, which has one error mechanism per qubit.  If that build raises a ValueError, an
        ObservableDecodingFallbackWarning is emitted and the specification decodes errors instead;
        wrap it as ``decoders.from_matrix(spec.build)`` to select error decoding explicitly.  A
        Sinter-style decoder is compiled for the detector error model of each sector, and a prebuilt
        decoder must be built for the syndromes and observables of the sector that it decodes.

        For a subsystem code, errors are decoded against the stabilizer generators of the code, so a
        syndrome has one entry per stabilizer generator.  These generators can be high-weight (for
        example, the stabilizers of a Bacon-Shor code have weight proportional to the code's linear
        size), which general-purpose decoders may handle poorly.  The estimate is still computed
        correctly, but it can overestimate the logical error rate achievable with a decoder tailored
        to the code.

        Errors of weight below min_error_weight are taken to be decoded perfectly and are not
        sampled; the claim is taken on trust.  An error's weight here is the number of qudits it
        acts on, so a single-qudit error has weight one whichever Pauli it applies.

        Errors heavier than the sample budget could reach go unsampled and are all treated as
        failures, making the reported rate a high estimate by an amount the constructed function's
        truncation_error_bound method reports.  See help(qldpc.codes.ErrorRateFunc).

        See help(qldpc.codes.ClassicalCode.get_logical_error_rate_func) for more details about how
        this method works.

        Args:
            num_samples: The total number of errors to sample, apportioned among error weights
                according to their largest probabilities at physical error rates up to
                max_error_rate.  Every sampled weight gets at least one sample, so a small budget
                spread over many weights can be exceeded.
            max_error_rate: The largest physical error rate at which the constructed function can
                be evaluated.  Default: 0.1.
            pauli_bias: The relative probabilities of X, Y, and Z errors, which need not be
                normalized, or None (the default) for equal probabilities.
            min_error_weight: The smallest error weight to sample; lighter errors are taken on
                trust to be decoded perfectly, as explained above.  Default: 1.
            decoder: A decoder input for both sectors, as explained above, or None to select the
                default.
            decoder_x: A decoder input for X-type errors, overriding decoder.
            decoder_z: A decoder input for Z-type errors, overriding decoder.
            seed: An integer to seed a local random number generator for sampling errors, or a
                numpy.random.Generator to use (and advance).  If None (the default), sampling uses
                NumPy's global random number generator.  Decoder randomness is separate.
            decoder_x_kwargs: Deprecated; pass a specification as ``decoder_x=`` instead.
            decoder_z_kwargs: Deprecated; pass a specification as ``decoder_z=`` instead.
            **decoder_kwargs: Deprecated decoder-selection options; pass a specification as
                ``decoder=`` instead.

        Returns:
            An ErrorRateFunc that maps a physical error rate to a logical error rate and its
            uncertainty, or with ``discard_rate=True`` to a discard rate and its uncertainty.

        Raises:
            ValueError: If pauli_bias does not have three entries, or if a shared prebuilt decoder
                cannot decode both sectors.
        """
        pauli_bias_zxy = _as_pauli_bias_zxy(pauli_bias)

        stabilizer_ops_x = self.get_stabilizer_ops(Pauli.X, canonicalized=False)
        stabilizer_ops_z = self.get_stabilizer_ops(Pauli.Z, canonicalized=False)

        # reject a shared prebuilt decoder that would decode both sectors.  A Sinter-style decoder
        # is compiled for each sector, so it is not prebuilt.
        if (
            decoder_x is None
            and decoder_z is None
            and is_prebuilt_decoder(decoder)
            and not np.array_equal(stabilizer_ops_x, stabilizer_ops_z)
        ):
            raise ValueError(
                "A shared prebuilt decoder cannot decode both CSS sectors, whose stabilizer"
                " matrices differ.  Pass decoder_x= and decoder_z= with decoders built for their"
                " respective sectors, or pass a decoder specification such as"
                " decoder=decoders.bp_osd(...)"
            )

        # Construct decoders.  Sector-specific decoder inputs override the shared input, and the two
        # decoders can be shared when their matrices and decoder inputs coincide.
        decoder_x_input = decoder if decoder_x is None else decoder_x
        decoder_z_input = decoder if decoder_z is None else decoder_z
        # DEPRECATED: see qldpc._deprecations
        if decoder_kwargs or decoder_x_kwargs or decoder_z_kwargs:
            decoder_x_input, decoder_z_input = merge_legacy_css_decoder_args(
                stabilizer_ops_z,
                stabilizer_ops_x,
                decoder_x_input,
                decoder_z_input,
                decoder_kwargs,
                decoder_x_kwargs,
                decoder_z_kwargs,
            )

        # identify logical operators
        logicals_x = self.get_logical_ops(Pauli.X)
        logicals_z = self.get_logical_ops(Pauli.Z)

        same_x_and_z = (
            np.array_equal(stabilizer_ops_x, stabilizer_ops_z)
            and decoder_x_input is decoder_z_input
        )
        code_capacity_decoder_x = get_code_capacity_decoder(
            stabilizer_ops_z, logicals_z, decoder_x_input
        )
        code_capacity_decoder_z = (
            code_capacity_decoder_x.reuse_for(stabilizer_ops_x, logicals_x)
            if same_x_and_z
            else None
        )
        if code_capacity_decoder_z is None:
            if same_x_and_z and is_prebuilt_observable_decoder(decoder_z_input):
                raise ValueError(
                    "A shared prebuilt observable decoder cannot decode both CSS sectors, whose"
                    " logical operators differ.  Pass decoder_x= and decoder_z= with observable"
                    " decoders built for their respective sectors, or pass a decoder specification"
                    " such as decoder=decoders.bp_osd(...)"
                )
            code_capacity_decoder_z = get_code_capacity_decoder(
                stabilizer_ops_x, logicals_x, decoder_z_input
            )

        # sample errors of fixed weight and record failure/discard counts
        return ErrorRateFunc.from_sampler(
            functools.partial(
                self._sample_css_failure_and_discard_counts,
                decoder_x=code_capacity_decoder_x,
                decoder_z=code_capacity_decoder_z,
                pauli_bias_zxy=pauli_bias_zxy,
                rng=None if seed is None else np.random.default_rng(seed),
            ),
            num_samples,
            len(self),
            max_error_rate,
            min_error_weight,
        )

    def _get_distance_of_sectors(
        self,
        pauli: PauliXZ | None,
        method: DistanceMethod,
        *,
        cutoff: int,
        upper_bound: int | None = None,
    ) -> int | Literal[NoDistance.NAN]:
        """The X-distance or the Z-distance of this code over GF(2), or the smaller of the two.

        Brouwer-Zimmermann and connected-cluster searches can use the permutation automorphisms that
        this code knows.  ``upper_bound``, if given, is the weight of a known logical operator of
        the other type, which ends the search if it is at most ``cutoff``, and otherwise limits it.
        A result at or below ``cutoff`` can be an upper bound.
        """
        if upper_bound is not None and upper_bound <= cutoff:
            return upper_bound
        return get_distance_css(
            self.matrix_x,
            self.matrix_z,
            pauli,
            cutoff=cutoff,
            method=method,
            max_weight=None if upper_bound is None else upper_bound - 1,
            automorphisms=lambda: self._known_permutation_automorphisms,
        )

    def _get_distance_exact(
        self, pauli: PauliXZ | None, *, method: DistanceMethod
    ) -> int | Literal[NoDistance.NAN]:
        """Method for subclasses to compute specialized exact distance calculations.

        Args:
            pauli: Pauli.X or Pauli.Z for the X-distance or Z-distance, or None for the distance.
            method: The exact-distance method of any search that the calculation needs.
        """
        return NotImplemented

    def _get_distance_bound_if_known(
        self, pauli: PauliXZ | None = None
    ) -> int | Literal[NoDistance.NAN] | None:
        """Retrieve the best known upper bound on (X-, Z-, or ordinary) distance, or ``None``."""
        if pauli is Pauli.X:
            candidates = [self._distance_x, self._distance_bound_x]
        elif pauli is Pauli.Z:
            candidates = [self._distance_z, self._distance_bound_z]
        else:
            candidates = [
                self._distance,
                self._distance_bound,
                self._distance_x,
                self._distance_z,
                self._distance_bound_x,
                self._distance_bound_z,
            ]
        return min((bound for bound in candidates if bound is not None), default=None)

    def _update_distance_bound(
        self, bound: int | Literal[NoDistance.NAN], pauli: PauliXZ
    ) -> int | Literal[NoDistance.NAN]:
        """Remember an upper bound on the X-distance or Z-distance, and return the best bound."""
        known_bound = self._get_distance_bound_if_known(None if self._equal_distance_xz else pauli)
        bound = bound if known_bound is None else min(bound, known_bound)
        if pauli is Pauli.X or self._equal_distance_xz:
            self._distance_bound_x = bound
        if pauli is Pauli.Z or self._equal_distance_xz:
            self._distance_bound_z = bound
        return bound

    def _sample_css_failure_and_discard_counts(
        self,
        error_weight: int,
        num_samples: int,
        decoder_x: CodeCapacityDecoder,
        decoder_z: CodeCapacityDecoder,
        pauli_bias_zxy: npt.NDArray[np.floating] | None,
        rng: np.random.Generator | None,
    ) -> tuple[int, int]:
        """Sample and correct errors of a fixed weight.

        Syndromes are computed against the stabilizer generators of the sector of each decoder: the
        Z-type stabilizers for decoder_x, and the X-type stabilizers for decoder_z.  For a subsystem
        code the stabilizer generators are a strict subset of the parity checks (the gauge
        generators), so a syndrome vector has one entry per stabilizer generator rather than one per
        gauge generator.

        Return logical error and discard counts.
        """
        num_failures = 0
        num_discards = 0
        choice = np.random.choice if rng is None else rng.choice
        for _ in range(num_samples):
            # construct an error
            error_locations = choice(range(len(self)), size=error_weight, replace=False)
            error_paulis = choice([1, 2, 3], size=error_weight, p=pauli_bias_zxy)

            # decode Z-type errors
            error_locs_z = error_locations[(error_paulis % 2).astype(bool)]
            error_z = self.field.Zeros(len(self))
            error_z[error_locs_z] = choice(range(1, self.field.order), size=len(error_locs_z))

            # Complete seeded errors before decoding so early exits cannot change later samples.
            error_x = None
            if rng is not None:
                error_locs_x = error_locations[error_paulis > 1]
                error_x = self.field.Zeros(len(self))
                error_x[error_locs_x] = choice(range(1, self.field.order), size=len(error_locs_x))

            failure_z, erasure = decoder_z.get_failure_and_erasure(error_z)
            if erasure:
                num_discards += 1
                continue

            if not decoder_x.can_discard and failure_z:
                # If we are _not_ post-selecting and there _was_ a decoding failure, then there is
                # no need to consider X-type errors, because we will record one failure either way.
                num_failures += 1
                continue

            # decode X-type errors
            if error_x is None:
                error_locs_x = error_locations[error_paulis > 1]
                error_x = self.field.Zeros(len(self))
                error_x[error_locs_x] = choice(range(1, self.field.order), size=len(error_locs_x))
            failure_x, erasure = decoder_x.get_failure_and_erasure(error_x)
            if erasure:
                num_discards += 1
                continue
            if failure_z or failure_x:
                num_failures += 1

        return num_failures, num_discards


def _join_slices(*sectors: Slice) -> npt.NDArray[np.int_]:
    """Join index slices together into one slice."""
    return np.concatenate(
        [
            np.arange(sector.start or 0, sector.stop, sector.step or 1, dtype=int)
            if isinstance(sector, slice)
            else sector
            for sector in sectors
        ]
    ).astype(int)


def _permute_qudits(
    matrix: npt.NDArray[np.int_], permutation: Slice, num_qudits: int
) -> npt.NDArray[np.int_]:
    """Permute the qudits of a matrix whose rows are blocks of num_qudits columns each."""
    if num_qudits == 0:
        return matrix.copy()  # nothing to permute, and NumPy cannot infer the number of blocks
    return matrix.reshape(-1, num_qudits)[:, permutation].reshape(matrix.shape)


def _preserves_row_space(
    matrix: galois.FieldArray,
    permutation: npt.NDArray[np.int_],
    num_qudits: int,
    rank: int | None = None,
) -> bool:
    """Does a permutation of the qudits map the row space of a matrix onto itself?

    The rows of the matrix are blocks of num_qudits columns each, which the permutation permutes
    alike.  The permutation maps the row space into itself exactly if the permuted rows add nothing
    to its rank, and then onto itself.  A caller that checks several permutations of one matrix can
    compute the rank of the matrix once with _get_rank, and pass it.
    """
    if not np.array_equal(np.sort(permutation), np.arange(num_qudits)):
        return False
    if not matrix.size:
        return True
    permuted = _permute_qudits(matrix, permutation, num_qudits).view(type(matrix))
    stacked = np.vstack([matrix, permuted]).view(type(matrix))
    return bool(_get_rank(stacked) == (_get_rank(matrix) if rank is None else rank))


def _get_rank(matrix: galois.FieldArray) -> int:
    """The rank of a matrix over a finite field."""
    if not matrix.size:
        return 0
    if type(matrix) is galois.GF2:
        # packed binary arithmetic is much faster than galois for binary matrices
        return int(get_rank_packed(pack_bits(matrix.view(np.ndarray).astype(np.uint8))))
    return int(np.linalg.matrix_rank(matrix))


def _is_row_reduced(matrix: npt.NDArray[np.int_]) -> bool:
    """Is the provided matrix in reduced row echelon form, with no zero rows?"""
    pivots = math.first_nonzero_cols(matrix)
    return bool(
        np.all(pivots < matrix.shape[1])
        and np.all(np.diff(pivots) > 0)
        and np.all(matrix[np.arange(len(pivots)), pivots] == 1)
        and np.all(np.sum(matrix[:, pivots] != 0, axis=0) == 1)
    )


def _as_pauli_bias_zxy(
    pauli_bias: Sequence[float] | None,
) -> npt.NDArray[np.floating] | None:
    """Normalize an (X, Y, Z) error bias into the (Z, X, Y) order the samplers draw in.

    That order is the one the Pauli enum assigns, reading each Pauli's (x, z) components as a
    two-bit number.
    """
    if pauli_bias is None:
        return None
    if len(pauli_bias) != 3:
        raise ValueError(f"pauli_bias must have three entries (provided: {len(pauli_bias)})")
    pauli_bias_zxy = np.array([pauli_bias[2], pauli_bias[0], pauli_bias[1]], dtype=float)
    return pauli_bias_zxy / np.sum(pauli_bias_zxy)


def _resolve_distance_backend(
    backend: DistanceBackend,
    bound_kwargs: Mapping[str, object],
    *,
    is_binary: bool,
) -> DistanceBackend:
    """Resolve the automatic distance-bound backend.

    Automatic selection only uses GAP when a GAP binding or executable can be called, so that the
    default backend never falls back to the manual copy/paste GAP workflow, which is available by
    requesting ``backend="gap"`` explicitly.  Options that only sqetch or only GAP accepts select
    that backend, and raise a ValueError if it is unavailable.
    """
    if backend != "auto":
        return backend

    if selects_legacy_decoder(bound_kwargs):  # DEPRECATED: see qldpc._deprecations
        return "decoder"
    options = set(bound_kwargs)
    backend_specific = options & (_SQETCH_DISTANCE_BOUND_KWARGS | _GAP_DISTANCE_BOUND_KWARGS)
    if backend_specific and not (
        options <= _SQETCH_DISTANCE_BOUND_KWARGS or options <= _GAP_DISTANCE_BOUND_KWARGS
    ):
        raise ValueError(
            f"Distance-bound options {sorted(options)} mix options of different backends; pass"
            " options of one backend (sqetch, GAP/QDistRnd, or the decoder) at a time"
        )
    if is_binary and options <= _SQETCH_DISTANCE_BOUND_KWARGS and external.sqetch.is_installed():
        return "sqetch"
    if options <= _GAP_DISTANCE_BOUND_KWARGS and external.gap.is_callable():
        return "gap"
    if options and options <= _SQETCH_DISTANCE_BOUND_KWARGS:
        reason = "sqetch is not installed" if is_binary else "sqetch only supports binary codes"
        raise ValueError(f"sqetch options {sorted(options)} were given, but {reason}")
    if options and options <= _GAP_DISTANCE_BOUND_KWARGS:
        raise ValueError(
            f"GAP/QDistRnd options {sorted(options)} were given, but GAP cannot be called; pass"
            ' backend="gap" to use GAP manually'
        )
    return "decoder"


def _require_symplectic(symplectic: bool) -> None:
    """Reject non-symplectic operator layouts, which only CSS codes support."""
    if not symplectic:
        raise ValueError("Non-CSS codes only support symplectic=True; use a CSSCode instead")


####################################################################################################
# helper methods


def _combine_automorphisms(
    found: Sequence[npt.NDArray[np.int_]],
    construction_generators: npt.NDArray[np.int_] | None,
    matrix: galois.FieldArray,
    num_coordinates: int,
    source: str,
    get_rank: Callable[[], int] | None = None,
) -> npt.NDArray[np.int_] | None:
    """Combine the permutations that bliss found with those of a construction, verifying the latter.

    The permutations act on ``num_coordinates`` coordinates, and permute each block of that many
    columns of the matrix alike (see ``_preserves_row_space``).  The result holds the found
    permutations, then the construction generators, without repeats or the identity, or None if
    there are none.  Raises a ValueError that names ``source`` if a construction generator does not
    map the row space of the matrix onto itself.  A caller that may also need the rank of the matrix
    can pass a cached function that returns it, so that the rank is computed at most once.
    """
    generators = np.empty((0, num_coordinates), dtype=int)
    for permutations in found:
        generators = np.vstack([generators, permutations])

    # verify the permutations of the construction, which bliss does not provide
    if construction_generators is not None:
        rank = get_rank() if get_rank is not None else _get_rank(matrix)
        for generator in construction_generators:
            if not _preserves_row_space(matrix, np.asarray(generator), num_coordinates, rank):
                raise ValueError(f"A permutation from {source} is not an automorphism of the code")
        generators = np.vstack([generators, construction_generators]).astype(int)

    # drop the identity and repeated generators, keeping the others in order
    generators = generators[np.any(generators != np.arange(num_coordinates), axis=1)]
    indices = np.sort(np.unique(generators, axis=0, return_index=True)[1])
    return generators[indices] if len(indices) else None


def _mark_read_only(array: _ArrayT) -> _ArrayT:
    """Mark an array as read-only, and return it.

    Codes mark their parity check matrices, generator matrices, and logical, stabilizer, and gauge
    operators read-only, since changing one in place would leave the code's cached properties stale.
    A parity check matrix is marked when it is built, and again when its code is copied or
    unpickled.  Generator matrices and operators are marked by the getters that return them, since
    many methods store them.  Some code families, such as HGPCode, also mark the arrays that their
    constructors store as public attributes.
    """
    array.flags.writeable = False
    return array


def _get_row_space(matrix: galois.FieldArray) -> galois.FieldArray:
    """Return the reduced row echelon form of a matrix over a finite field, without zero rows.

    This is ``matrix.row_space()``, computed over GF(2) by the bit-packed routines of
    ``qldpc._binary``, which are much faster than galois.
    """
    if type(matrix).order != 2:
        return matrix.row_space()
    rows = get_independent_rows(matrix.view(np.ndarray).astype(np.uint8))
    return rows.astype(matrix.dtype).view(type(matrix))


def _get_random_array(
    field: type[galois.FieldArray],
    shape: int | tuple[int, ...],
    *,
    satisfy: Callable[[galois.FieldArray], bool | np.bool_] = lambda _: True,
    seed: int | None = None,
) -> galois.FieldArray:
    """Get a random array over a given finite field with a given shape.

    If passed a condition that the array must satisfy, re-sample until the condition is met.
    """
    seed = _get_scrambled_seed(seed) if seed is not None else None
    while not satisfy(array := field.Random(shape, seed=seed)):
        seed = seed + 1 if seed is not None else None
    return array


def _get_random_directions(
    field: type[galois.FieldArray], dimension: int, num_draws: int
) -> galois.FieldArray:
    """Draw random nonzero vectors, normalize their first nonzero entries to 1, and drop repeats.

    Scaling the coefficients that define a decoding problem scales its solutions without changing
    their weights, so vectors that are equal up to scaling define equivalent decoding problems.  The
    remaining vectors are in the order in which they were first drawn.
    """
    vectors = field.Zeros((num_draws, dimension))
    for vector in vectors:
        vector[:] = _get_random_array(field, dimension, satisfy=lambda vec: vec.any())
    vectors /= vectors[np.arange(num_draws), np.argmax(vectors != 0, axis=1)][:, None]
    _, first_indices = np.unique(vectors.view(np.ndarray), axis=0, return_index=True)
    return vectors[np.sort(first_indices)]


def _decode(
    decoder: decoders.ErrorDecoder, check_matrix: galois.FieldArray, syndrome: galois.FieldArray
) -> galois.FieldArray | None:
    """Decode a syndrome, or return None if the decoder fails to infer an error that reproduces it.

    The decoder also fails if it signals erasure.
    """
    error, erased = decoders.get_error_and_erasure(decoder, syndrome)
    if erased or not np.array_equal(check_matrix @ error, syndrome):
        return None
    return error


def _minimize_decoded_weight(
    problems: Iterator[_DecodingProblem], num_trials: int, min_weight: int, cutoff: int
) -> int:
    """Minimize the weights of errors that solve decoding problems, starting from a given minimum.

    Each problem is decoded once, and a problem whose decoding fails is skipped.  Problems are
    decoded until num_trials of them are solved, the minimum falls to or below the cutoff, or the
    problems run out.

    Raises:
        ValueError: If the decoder fails on every problem that it decodes.
    """
    if num_trials <= 0 or min_weight <= cutoff:
        return min_weight
    num_solved = 0
    for decoder, check_matrix, syndrome in problems:
        if (error := _decode(decoder, check_matrix, syndrome)) is None:
            continue
        num_solved += 1
        min_weight = min(min_weight, int(np.count_nonzero(error)))
        if num_solved == num_trials or min_weight <= cutoff:
            break
    if not num_solved:
        raise ValueError(_DECODING_FAILURE_MESSAGE)
    return min_weight


def _validate_distance_backend(backend: DistanceBackend) -> None:
    """Validate a distance-bound backend selector."""
    if backend not in get_args(DistanceBackend):
        raise ValueError(
            f"Unknown distance backend {backend!r}; choose from 'auto', 'decoder', 'gap', or "
            "'sqetch'."
        )


def _validate_num_trials(num_trials: object) -> None:
    """Reject a non-integer number of trials, such as a Pauli sector passed positionally."""
    if num_trials is not None and not isinstance(num_trials, numbers.Integral):
        raise TypeError(
            f"num_trials must be an integer or None, not {num_trials!r}; to bound the distance of"
            " a single Pauli sector, pass it by keyword as pauli=..."
        )


def _get_scrambled_seed(seed: int) -> int:
    """Scramble a seed, allowing us to safely increment seeds in repeat-until-success protocols."""
    state = np.random.get_state()
    np.random.seed(seed)
    new_seed = np.random.randint(np.iinfo(np.int32).max + 1)
    np.random.set_state(state)
    return new_seed
