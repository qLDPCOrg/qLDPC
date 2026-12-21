# SPDX-License-Identifier: Apache-2.0

"""Bit-packed linear algebra over GF(2), shared by qLDPC's subpackages.

A packed binary matrix stores each row in a row of uint64 words: bit ``j`` of the row is bit
``j % 64`` of word ``j // 64``, and the unused high bits of the last word are zero.  Row operations
then combine 64 entries at a time by bitwise XOR.

The packing functions, the functions on packed rows, and ``get_inverse``, which takes a binary
matrix with one uint8 entry per bit, are compiled with ``always_compiled`` from
``qldpc._compilation``, so they can be called from Python and from other compiled code.  In compiled
code, ``popcount_word`` and ``trailing_zeros_word`` become single LLVM instructions.  The functions
``row_reduce_binary``, ``get_independent_rows``, ``get_kernel``, and ``multiply_binary`` are
Python-level wrappers for binary matrices with one uint8 entry per bit, which pack and unpack around
the compiled functions, though ``multiply_binary`` multiplies small matrices through BLAS instead.
``row_ints`` packs the rows of a binary matrix into Python integers, and ``words_to_int`` and
``int_to_words`` convert packed rows to and from them, with bit ``j`` of a row in bit ``j`` of its
integer.  ``get_num_words`` counts the words of a packed row.

NumPy has no linear algebra over GF(2), and ``galois`` provides it only for unpacked arrays at the
Python level.  NumPy's ``packbits`` and ``bitwise_count`` resemble ``pack_bits`` and
``popcount_word``, but numba cannot compile them, so one compiled implementation of the packed
layout serves both compiled and Python callers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from llvmlite import ir
from numba import types
from numba.extending import lower_builtin, type_callable

from qldpc._compilation import always_compiled

if TYPE_CHECKING:
    from numba.core.base import BaseContext
    from numba.core.typing.context import BaseContext as TypingContext
    from numba.core.typing.templates import Signature

# The default ``max_rank`` of ``row_reduce_packed`` and ``get_rank_packed``, which no rank reaches.
_NO_RANK_LIMIT = 2**63 - 1

# Products with at least this many rows and columns use the Method of Four Russians.  Its tables pay
# off only over many rows, and each of its additions covers only as many columns as the product has.
# If either dimension is smaller, float32 BLAS can be several times faster, and otherwise the Method
# of Four Russians is usually faster.
_MIN_FOUR_RUSSIANS_SIZE = 512

####################################################################################################
# linear algebra of unpacked binary matrices


def row_reduce_binary(
    matrix: npt.NDArray[np.uint8],
    labels: npt.NDArray[np.uint8] | None = None,
    *,
    columns: npt.NDArray[np.int_] | None = None,
) -> tuple[
    npt.NDArray[np.uint8],
    npt.NDArray[np.uint8] | None,
    npt.NDArray[np.int_],
]:
    """Row-reduce a binary matrix over selected columns, transforming labels in parallel.

    Pivots are taken in the order of ``columns`` (by default, every column in order), each from the
    first remaining row with a one in that column, and every other row is cleared in that column.
    The inputs are not modified.  Returns the reduced matrix and the transformed labels, as uint8
    arrays with the shapes of the inputs, and the pivot columns.
    """
    width = matrix.shape[1]
    columns = np.arange(width) if columns is None else np.asarray(columns)
    if len(columns) and (columns.min() < 0 or columns.max() >= width):
        raise IndexError("Row-reduction columns are out of range")
    tags = np.empty((len(matrix), 0), dtype=np.uint8) if labels is None else labels
    # Pack C-ordered arrays, so that inputs in any memory layout share compiled specializations.
    rows, packed_tags, pivots = row_reduce_packed(
        pack_bits(np.ascontiguousarray(matrix)),
        pack_bits(np.ascontiguousarray(tags)),
        columns.astype(np.int64),
    )
    reduced_tags = None if labels is None else unpack_bits(packed_tags, tags.shape[1])
    return unpack_bits(rows, width), reduced_tags, pivots.astype(int)


def get_independent_rows(matrix: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Return a row-reduced basis for the row space of a binary matrix."""
    reduced, _, pivots = row_reduce_binary(matrix)
    return reduced[: len(pivots)]


def get_kernel(matrix: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Return a basis of the null space of a binary matrix, from its reduced row echelon form."""
    reduced, _, pivots = row_reduce_binary(matrix)
    free = np.setdiff1d(np.arange(matrix.shape[1]), pivots)
    basis = np.zeros((len(free), matrix.shape[1]), dtype=np.uint8)
    basis[:, free] = np.eye(len(free), dtype=np.uint8)
    basis[:, pivots] = reduced[: len(pivots), free].T
    return basis


def multiply_binary(
    left: npt.NDArray[np.uint8], right: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """The product over GF(2) of two matrices of zeros and ones, as a uint8 array.

    A product with at least ``_MIN_FOUR_RUSSIANS_SIZE`` rows and columns adds packed rows by the
    Method of Four Russians (see ``multiply_packed``).  Any other product multiplies the matrices in
    float32 through BLAS, which is exact while their inner dimension is below ``2**24``, and faster
    than in integers.

    Raises:
        ValueError: If ``left`` has a different number of columns than ``right`` has rows.
    """
    if left.shape[1] != len(right):
        raise ValueError(
            f"Cannot multiply a matrix with {left.shape[1]} columns by one with {len(right)} rows"
        )
    if min(len(left), right.shape[1]) >= _MIN_FOUR_RUSSIANS_SIZE:
        # Pack C-ordered arrays, so that inputs in any memory layout share compiled specializations.
        packed = multiply_packed(
            pack_bits(np.ascontiguousarray(left)), pack_bits(np.ascontiguousarray(right))
        )
        return unpack_bits(packed, right.shape[1])
    assert left.shape[1] < 2**24
    # The float32 entries are exact integers, which reduce modulo two several times faster as int32
    # than as floats.
    product = left.astype(np.float32) @ right.astype(np.float32)
    return (product.astype(np.int32) & 1).astype(np.uint8)


####################################################################################################
# compiled linear algebra


@always_compiled
def pack_bits(matrix: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint64]:
    """Pack binary rows into uint64 words, with column j in bit j % 64 of word j // 64.

    Entries must be 0 or 1.
    """
    num_rows, width = matrix.shape
    num_words = (width + 63) // 64
    packed = np.empty((num_rows, num_words), dtype=np.uint64)
    for row in range(num_rows):
        for word in range(num_words):
            # Assemble each word in a register rather than updating memory once per bit.
            value = np.uint64(0)
            start = 64 * word
            for bit in range(min(64, width - start)):
                value |= np.uint64(matrix[row, start + bit]) << np.uint64(bit)
            packed[row, word] = value
    return packed


@always_compiled
def unpack_bits(packed: npt.NDArray[np.uint64], width: int) -> npt.NDArray[np.uint8]:
    """Unpack binary rows with ``width`` columns from uint64 words, inverting ``pack_bits``.

    Each row of ``packed`` must have at least ``ceil(width / 64)`` words; bits past ``width`` are
    ignored.
    """
    matrix = np.empty((len(packed), width), dtype=np.uint8)
    one = np.uint64(1)
    for row in range(len(packed)):
        for word in range((width + 63) // 64):
            # Load each word once, rather than once per bit.
            value = packed[row, word]
            start = 64 * word
            for bit in range(min(64, width - start)):
                matrix[row, start + bit] = (value >> np.uint64(bit)) & one
    return matrix


@always_compiled
def row_reduce_packed(
    rows: npt.NDArray[np.uint64],
    labels: npt.NDArray[np.uint64],
    columns: npt.NDArray[np.int64],
    max_rank: int = _NO_RANK_LIMIT,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.int64]]:
    """Row-reduce packed rows over the given columns, transforming packed labels in parallel.

    This is ``row_reduce_binary`` on packed rows, without its checks or its defaults for ``labels``
    and ``columns``: every column must be in range, and ``labels`` must have one row per row of
    ``rows``, with no words if there are no labels.  The inputs are not modified.  Returns the
    reduced rows and labels, and the pivot columns.  Rows after the pivot rows vanish on the given
    columns, so if the columns are ``0, 1, ..., width - 1`` in order, ``reduced[: len(pivots)]`` is
    the reduced row echelon form without zero rows.

    ``max_rank``, which must be nonnegative, caps the number of pivots; by default there is no cap.
    The pivots found are the first ones of the full reduction.  A reduction that the cap stops
    promises only these pivots, not its rows or labels.
    """
    # Reduce copies of the rows and labels one column at a time, until the pivots reach the cap.
    words, tags = rows.copy(), labels.copy()
    num_rows = len(words)
    pivots = np.empty(min(num_rows, len(columns), max_rank), dtype=np.int64)
    rank = 0
    for column in columns:
        if rank == len(pivots):
            break

        # Find the first row, from the pivot row down, that has a 1 in the column, or skip the
        # column if there is none.
        word = column // 64
        bit = np.uint64(1) << np.uint64(column % 64)
        source = rank
        while source < num_rows and not words[source, word] & bit:
            source += 1
        if source == num_rows:
            continue

        # Move that row and its labels to the pivot row.
        if source != rank:
            for index in range(words.shape[1]):
                words[rank, index], words[source, index] = words[source, index], words[rank, index]
            for index in range(tags.shape[1]):
                tags[rank, index], tags[source, index] = tags[source, index], tags[rank, index]

        # Clear the column in every other row, and record the pivot.
        for row in range(num_rows):
            if row != rank and words[row, word] & bit:
                for index in range(words.shape[1]):
                    words[row, index] ^= words[rank, index]
                for index in range(tags.shape[1]):
                    tags[row, index] ^= tags[rank, index]
        pivots[rank] = column
        rank += 1
    return words, tags, pivots[:rank]


@always_compiled
def multiply_packed(
    left: npt.NDArray[np.uint64], right: npt.NDArray[np.uint64]
) -> npt.NDArray[np.uint64]:
    """Multiply packed binary matrices over GF(2) by the Method of Four Russians.

    Row ``i`` of the product is the sum of the rows ``j`` of ``right`` for which bit ``j`` of row
    ``i`` of ``left`` is set.  The rows of ``left`` must have at least ``ceil(len(right) / 64)``
    words, and their bits past ``len(right)`` are ignored.  For each group of up to 8 consecutive
    rows of ``right``, the method tabulates the sums of all subsets of the group, and then adds to
    row ``i`` of the product the entry that the group's bits of row ``i`` of ``left`` select.  One
    addition of packed rows thus replaces up to 8, and the table costs at most 255 additions per
    group, a cost that pays off when ``left`` has many rows.  This is the basic product
    of the M4RI library ("M4RM"), without its further optimizations: M. Albrecht, G. Bard, and W.
    Hart, "Algorithm 898: Efficient multiplication of dense matrices over GF(2)",
    https://arxiv.org/abs/0811.1714.

    Raises:
        ValueError: If the rows of ``left`` have too few words.
    """
    num_inner, num_words = right.shape
    if 64 * left.shape[1] < num_inner:
        raise ValueError("The left rows need a word for every 64 rows of the right matrix")
    product = np.zeros((len(left), num_words), dtype=np.uint64)
    table = np.zeros((256, num_words), dtype=np.uint64)
    for start in range(0, num_inner, 8):
        group_size = min(8, num_inner - start)

        # Tabulate the sum of each subset of the group, as the sum of a smaller subset and a row.
        for subset in range(1, 1 << group_size):
            row = start + trailing_zeros_word(np.uint64(subset))
            smaller = subset & (subset - 1)
            for word in range(num_words):
                table[subset, word] = table[smaller, word] ^ right[row, word]

        # Add to each row of the product the sum of the rows that its bits in the group select.
        # The group starts at a multiple of 8, so its bits lie in one word of ``left``.
        word_index, shift = start // 64, np.uint64(start % 64)
        mask = np.uint64((1 << group_size) - 1)
        for product_row in range(len(left)):
            selection = (left[product_row, word_index] >> shift) & mask
            if selection:
                for word in range(num_words):
                    product[product_row, word] ^= table[selection, word]
    return product


@always_compiled
def get_rank_packed(rows: npt.NDArray[np.uint64], max_rank: int = _NO_RANK_LIMIT) -> int:
    """Return the rank of packed rows over GF(2), or ``max_rank`` if that is smaller.

    ``max_rank`` must be nonnegative.  The function stops row-reducing once it finds that many
    pivots, so a small ``max_rank`` saves time.
    """
    labels = np.empty((len(rows), 0), dtype=np.uint64)
    _, _, pivots = row_reduce_packed(rows, labels, np.arange(64 * rows.shape[1]), max_rank)
    return len(pivots)


@always_compiled
def get_inverse(matrix: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Return the inverse of a square binary matrix over GF(2), with one uint8 entry per bit.

    Raises:
        ValueError: If the matrix is not square, or not invertible over GF(2).
    """
    size = len(matrix)
    if matrix.shape[1] != size:
        raise ValueError("Only square matrices have inverses")
    identity = pack_bits(np.eye(size, dtype=np.uint8))
    _, inverse, pivots = row_reduce_packed(pack_bits(matrix), identity, np.arange(size))
    if len(pivots) < size:
        raise ValueError("The matrix is not invertible over GF(2)")
    return unpack_bits(inverse, size)


####################################################################################################
# packed rows: word counts and Python integers


def get_num_words(num_bits: int) -> int:
    """The number of 64-bit words that hold ``num_bits`` bits, as in a row of ``pack_bits``."""
    return (num_bits + 63) // 64


def row_ints(matrix: npt.NDArray[np.uint8]) -> tuple[int, ...]:
    """Pack each row of a binary matrix into an integer, with entry ``j`` in bit ``j``."""
    return tuple(map(words_to_int, pack_bits(matrix)))


def words_to_int(row: npt.NDArray[np.uint64]) -> int:
    """Convert a row of 64-bit words into an integer, with word ``j`` in bits ``64 j`` and up."""
    return sum(int(word) << (64 * jj) for jj, word in enumerate(row))


def int_to_words(value: int, num_words: int) -> npt.NDArray[np.uint64]:
    """Split an integer into ``num_words`` 64-bit words, with word ``j`` in bits ``64 j`` and up."""
    return np.frombuffer(value.to_bytes(8 * num_words, "little"), dtype="<u8").astype(np.uint64)


####################################################################################################
# native word intrinsics


def popcount_word(value: np.uint64) -> np.int64:
    """Count the set bits of one 64-bit word.

    Compiled code calls LLVM's population-count instruction instead of this Python fallback.
    """
    return np.int64(int(value).bit_count())


def count_shared_bits(a0: np.uint64, a1: np.uint64, b0: np.uint64, b1: np.uint64) -> np.int64:
    """Count the set bits common to two pairs of words, comparing corresponding words."""
    return popcount_word(a0 & b0) + popcount_word(a1 & b1)


def trailing_zeros_word(value: np.uint64 | int) -> np.int64:
    """Count the trailing zero bits of one nonzero 64-bit word.

    Compiled code calls LLVM's count-trailing-zeros instruction instead of this Python fallback.
    """
    return np.int64(count_trailing_zeros(int(value)))


def count_trailing_zeros(val: int) -> int:
    """Return the position of the least significant 1 in the binary representation of ``val``."""
    return (val & -val).bit_length() - 1


@type_callable(popcount_word)
def _type_popcount_word(context: TypingContext) -> Callable[[types.Type], types.Type | None]:
    """Declare that compiled code may call ``popcount_word`` on a uint64 word."""

    def typer(value: types.Type) -> types.Type | None:
        return types.int64 if value == types.uint64 else None

    return typer


@lower_builtin(popcount_word, types.uint64)
def _lower_popcount_word(
    context: BaseContext, builder: ir.IRBuilder, signature: Signature, arguments: list[ir.Value]
) -> ir.Value:
    """Compile ``popcount_word`` to LLVM's population-count instruction.

    The count is at most 64, so the 64-bit result is the same as a signed integer.
    """
    return builder.ctpop(arguments[0])


@type_callable(count_shared_bits)
def _type_count_shared_bits(
    context: TypingContext,
) -> Callable[[types.Type, types.Type, types.Type, types.Type], types.Type | None]:
    """Declare that compiled code may call ``count_shared_bits`` on four uint64 words."""

    def typer(a0: types.Type, a1: types.Type, b0: types.Type, b1: types.Type) -> types.Type | None:
        return types.int64 if a0 == a1 == b0 == b1 == types.uint64 else None

    return typer


@lower_builtin(count_shared_bits, types.uint64, types.uint64, types.uint64, types.uint64)
def _lower_count_shared_bits(
    context: BaseContext, builder: ir.IRBuilder, signature: Signature, arguments: list[ir.Value]
) -> ir.Value:
    """Give LLVM a vector AND followed by one population count, without changing compiler flags."""

    def pair(x: ir.Value, y: ir.Value) -> ir.Value:
        empty = ir.Constant(ir.VectorType(ir.IntType(64), 2), None)
        first = builder.insert_element(empty, x, ir.Constant(ir.IntType(32), 0))
        return builder.insert_element(first, y, ir.Constant(ir.IntType(32), 1))

    a0, a1, b0, b1 = arguments
    shared = builder.and_(pair(a0, a1), pair(b0, b1))
    # The bitcast preserves every bit regardless of byte order.  The count is at most 128.
    count = builder.ctpop(builder.bitcast(shared, ir.IntType(128)))
    return builder.trunc(count, ir.IntType(64))


@type_callable(trailing_zeros_word)
def _type_trailing_zeros_word(
    context: TypingContext,
) -> Callable[[types.Type], types.Type | None]:
    """Declare that compiled code may call ``trailing_zeros_word`` on a uint64 word."""

    def typer(value: types.Type) -> types.Type | None:
        return types.int64 if value == types.uint64 else None

    return typer


@lower_builtin(trailing_zeros_word, types.uint64)
def _lower_trailing_zeros_word(
    context: BaseContext, builder: ir.IRBuilder, signature: Signature, arguments: list[ir.Value]
) -> ir.Value:
    """Compile ``trailing_zeros_word`` to LLVM's count-trailing-zeros instruction."""
    return builder.cttz(arguments[0], ir.Constant(ir.IntType(1), 0))
