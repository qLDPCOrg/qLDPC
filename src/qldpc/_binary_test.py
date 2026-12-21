# SPDX-License-Identifier: Apache-2.0

"""Unit tests for bit-packed linear algebra over GF(2)."""

from __future__ import annotations

import galois
import numpy as np
import numpy.typing as npt
import pytest
from llvmlite import ir
from numba import njit, types
from numba.core.registry import cpu_target

from qldpc import _binary as binary

####################################################################################################
# linear algebra of unpacked binary matrices


@pytest.mark.parametrize("height, width", [(5, 130), (0, 7), (3, 0)])
def test_row_reduction_and_rank_match_galois(height: int, width: int) -> None:
    """In the default column order, row reduction gives the reduced row echelon form."""
    matrix = np.random.default_rng(width).integers(0, 2, (height, width), dtype=np.uint8)
    if height:
        matrix[-1] = matrix[0] ^ matrix[1]
    expected = galois.GF2(matrix).row_reduce()
    reduced, labels, _ = binary.row_reduce_binary(matrix)
    np.testing.assert_array_equal(reduced, expected)
    assert labels is None
    rank = binary.get_rank_packed(binary.pack_bits(matrix))
    assert rank == np.count_nonzero(expected.any(axis=1))


@pytest.mark.parametrize("columns", ["subset", "repeated"])
def test_row_reduction_over_selected_columns(columns: str) -> None:
    """Pivots come from the selected columns, and labels undergo the same row operations."""
    rng = np.random.default_rng(65)
    matrix = rng.integers(0, 2, (7, 65), dtype=np.uint8)
    labels = np.eye(7, dtype=np.uint8)
    order = rng.permutation(65)[:30] if columns == "subset" else np.tile(np.arange(65), 2)
    original_matrix = matrix.copy()

    reduced, transform, pivots = binary.row_reduce_binary(matrix, labels, columns=order)
    assert transform is not None
    np.testing.assert_array_equal(transform.astype(int) @ matrix % 2, reduced)
    rank = len(pivots)
    assert rank == np.linalg.matrix_rank(galois.GF2(matrix[:, np.unique(order)]))
    assert len(set(pivots.tolist())) == rank and set(pivots.tolist()) <= set(order.tolist())
    np.testing.assert_array_equal(reduced[:rank][:, pivots], np.eye(rank, dtype=np.uint8))
    assert not np.any(reduced[rank:][:, order])
    np.testing.assert_array_equal(matrix, original_matrix)
    np.testing.assert_array_equal(labels, np.eye(7, dtype=np.uint8))


def test_row_reduction_rejects_out_of_range_columns() -> None:
    for columns in (np.array([-1]), np.array([2])):
        with pytest.raises(IndexError, match="out of range"):
            binary.row_reduce_binary(np.eye(2, dtype=np.uint8), columns=columns)


def test_get_independent_rows() -> None:
    matrix = np.array([[0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 0, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(binary.get_independent_rows(matrix), [[1, 0, 1], [0, 1, 1]])


@pytest.mark.parametrize("shape", [(0, 4), (4, 70)])
def test_get_kernel(shape: tuple[int, int]) -> None:
    """The kernel basis is independent, annihilated by the matrix, and of full nullity."""
    matrix = np.random.default_rng(shape[1]).integers(0, 2, shape, dtype=np.uint8)
    matrix[-1:] = matrix[:1]
    kernel = binary.get_kernel(matrix)
    rank = np.linalg.matrix_rank(galois.GF2(matrix)) if len(matrix) else 0
    assert kernel.dtype == np.uint8 and kernel.shape == (shape[1] - rank, shape[1])
    assert not np.any(matrix.astype(int) @ kernel.T % 2)
    assert np.linalg.matrix_rank(galois.GF2(kernel)) == len(kernel)


@pytest.mark.parametrize("shape, four_russians", [((5, 70, 4), False), ((1024, 9, 1024), True)])
def test_binary_products(
    shape: tuple[int, int, int], four_russians: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Binary products match products of integers, reduced modulo two.

    The small product is computed in floats, and the large one by the Method of Four Russians.
    Matrices whose inner dimensions differ cannot be multiplied by either.
    """
    calls: list[object] = []
    multiply_packed = binary.multiply_packed

    def record(*args: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
        calls.append(args)
        return multiply_packed(*args)

    monkeypatch.setattr(binary, "multiply_packed", record)
    num_rows, num_inner, num_cols = shape
    rng = np.random.default_rng(0)
    left = rng.integers(2, size=(num_rows, num_inner), dtype=np.uint8)
    # Callers often pass transposes, which are not C-ordered.
    right = rng.integers(2, size=(num_cols, num_inner), dtype=np.uint8).T
    product = binary.multiply_binary(left, right)
    assert product.dtype == np.uint8
    np.testing.assert_array_equal(product, left.astype(int) @ right.astype(int) % 2)
    assert bool(calls) == four_russians
    with pytest.raises(ValueError, match="Cannot multiply"):
        binary.multiply_binary(left, right[1:])


####################################################################################################
# compiled linear algebra


@pytest.mark.parametrize("width", [0, 64, 65, 130])
def test_pack_bits(width: int) -> None:
    """Column j goes to bit j % 64 of word j // 64, and unpacking inverts packing."""
    matrix = np.random.default_rng(width).integers(0, 2, (3, width), dtype=np.uint8)
    packed = binary.pack_bits(matrix)
    for row, words in zip(matrix, packed, strict=True):
        integer = sum(int(bit) << column for column, bit in enumerate(row))
        expected = [(integer >> (64 * index)) & (2**64 - 1) for index in range(len(words))]
        assert words.tolist() == expected
    np.testing.assert_array_equal(binary.unpack_bits(packed, width), matrix)


def test_multiply_packed() -> None:
    """Packed products match products of integers, and ignore bits past the inner dimension.

    The inner dimension ends inside a group of 8 rows, in the second word of the left rows.  Left
    rows need a word for every 64 rows of the right matrix, which an exact multiple of 64 fills.
    """
    rng = np.random.default_rng(0)
    left = rng.integers(0, 2, (5, 128), dtype=np.uint8)
    right = rng.integers(0, 2, (70, 9), dtype=np.uint8)
    product = binary.multiply_packed(binary.pack_bits(left), binary.pack_bits(right))
    expected = left[:, :70].astype(int) @ right % 2
    np.testing.assert_array_equal(binary.unpack_bits(product, 9), expected)
    product = binary.multiply_packed(binary.pack_bits(left[:, :64]), binary.pack_bits(right[:64]))
    expected = left[:, :64].astype(int) @ right[:64] % 2
    np.testing.assert_array_equal(binary.unpack_bits(product, 9), expected)
    ones = binary.pack_bits(np.ones((1, 1), dtype=np.uint8))
    assert binary.unpack_bits(binary.multiply_packed(ones, ones), 1).tolist() == [[1]]
    with pytest.raises(ValueError, match="word for every 64 rows"):
        binary.multiply_packed(binary.pack_bits(left[:, :64]), binary.pack_bits(right))


def test_get_inverse() -> None:
    """The inverse of a product of unitriangular matrices and a permutation inverts it."""
    rng = np.random.default_rng(70)
    size = 70
    lower = np.tril(rng.integers(0, 2, (size, size)), -1) + np.eye(size, dtype=int)
    upper = np.triu(rng.integers(0, 2, (size, size)), 1) + np.eye(size, dtype=int)
    matrix = (lower @ upper % 2)[rng.permutation(size)].astype(np.uint8)
    inverse = binary.get_inverse(matrix)
    assert inverse.dtype == np.uint8
    np.testing.assert_array_equal(inverse.astype(int) @ matrix % 2, np.eye(size))
    np.testing.assert_array_equal(matrix.astype(int) @ inverse % 2, np.eye(size))
    # a fixed case that swaps rows and clears a column
    assert binary.get_inverse(np.array([[0, 1], [1, 1]], dtype=np.uint8)).tolist() == [
        [1, 1],
        [1, 0],
    ]

    matrix[-1] = matrix[0] ^ matrix[1]
    with pytest.raises(ValueError, match="not invertible"):
        binary.get_inverse(matrix)
    with pytest.raises(ValueError, match="square"):
        binary.get_inverse(matrix[:-1])


def test_rank_and_row_reduction_stop_at_max_rank() -> None:
    """A rank is capped at ``max_rank``, and a reduction that it stops finds the first pivots."""
    matrix = np.random.default_rng(6).integers(0, 2, (6, 70), dtype=np.uint8)
    matrix[-1] = matrix[0] ^ matrix[1]
    rank = np.linalg.matrix_rank(galois.GF2(matrix))
    packed, labels, columns = binary.pack_bits(matrix), np.empty((6, 0), np.uint64), np.arange(70)
    _, _, pivots = binary.row_reduce_packed(packed, labels, columns)
    for max_rank in (0, 2, rank, rank + 1):
        assert binary.get_rank_packed(packed, max_rank) == min(rank, max_rank)
        _, _, first_pivots = binary.row_reduce_packed(packed, labels, columns, max_rank)
        np.testing.assert_array_equal(first_pivots, pivots[:max_rank])


####################################################################################################
# packed rows as Python integers


def test_rows_pack_into_integers_and_back(pytestconfig: pytest.Config) -> None:
    """Entry ``j`` of a row is bit ``j`` of its integer, which splits back into its packed words.

    A row of ``n`` bits packs into ``ceil(n / 64)`` words.
    """
    rng = np.random.default_rng(pytestconfig.getoption("randomly_seed"))
    matrix = rng.integers(0, 2, (5, 130), dtype=np.uint8)
    values = binary.row_ints(matrix)
    assert values == tuple(sum(int(bit) << jj for jj, bit in enumerate(row)) for row in matrix)
    packed = binary.pack_bits(matrix)
    assert [binary.get_num_words(num_bits) for num_bits in (0, 1, 64, 65)] == [0, 1, 1, 2]
    for row, value in zip(packed, values, strict=True):
        assert binary.words_to_int(row) == value
        np.testing.assert_array_equal(binary.int_to_words(value, packed.shape[1]), row)


####################################################################################################
# native word intrinsics


@njit
def _popcounts(values: npt.NDArray[np.uint64]) -> npt.NDArray[np.int64]:
    counts = np.empty(len(values), dtype=np.int64)
    for index, value in enumerate(values):
        counts[index] = binary.popcount_word(value)
    return counts


@njit
def _trailing_zeros(values: npt.NDArray[np.uint64]) -> npt.NDArray[np.int64]:
    counts = np.empty(len(values), dtype=np.int64)
    for index, value in enumerate(values):
        counts[index] = binary.trailing_zeros_word(value)
    return counts


def test_popcount_word() -> None:
    rng = np.random.default_rng(78)
    values = np.concatenate(
        [
            np.array([0, 1, 2**63, 2**64 - 1], dtype=np.uint64),
            rng.integers(0, 2**64, 100, np.uint64),
        ]
    )
    expected = [int(value).bit_count() for value in values]
    np.testing.assert_array_equal(_popcounts(values), expected)
    # The Python implementation calls the Python fallback, and lets coverage trace the helper.
    np.testing.assert_array_equal(_popcounts.py_func(values), expected)


@njit
def _shared_counts(values: npt.NDArray[np.uint64]) -> npt.NDArray[np.int64]:
    counts = np.empty(len(values), dtype=np.int64)
    for index, row in enumerate(values):
        counts[index] = binary.count_shared_bits(row[0], row[1], row[2], row[3])
    return counts


def test_count_shared_bits() -> None:
    """The high bit of each intersected word counts, and the sum fits when all 128 bits are set."""
    words = np.array([0, 1, 2**63, 2**64 - 1], dtype=np.uint64)
    values = np.array(np.meshgrid(words, words, words, words)).reshape(4, -1).T.copy()
    expected = [int(x & u).bit_count() + int(y & v).bit_count() for x, y, u, v in values]
    np.testing.assert_array_equal(_shared_counts(values), expected)
    np.testing.assert_array_equal(_shared_counts.py_func(values), expected)
    typer = binary._type_count_shared_bits(cpu_target.typing_context)
    assert typer(types.uint64, types.uint64, types.uint64, types.int64) is None


def test_trailing_zeros_word() -> None:
    """Shift odd words by every amount, so the shift is the number of trailing zeros."""
    shifts = np.arange(64, dtype=np.uint64)
    odd = np.random.default_rng(79).integers(0, 2**64, 64, np.uint64) | np.uint64(1)
    values = np.left_shift(odd, shifts)
    np.testing.assert_array_equal(_trailing_zeros(values), shifts)
    np.testing.assert_array_equal(_trailing_zeros.py_func(values), shifts)


@pytest.mark.parametrize("name", ["popcount", "trailing_zeros"])
def test_word_lowering(name: str) -> None:
    """Exercise compiler hooks directly, since coverage cannot trace cached native calls."""
    typer = getattr(binary, f"_type_{name}_word")(cpu_target.typing_context)
    assert typer(types.uint64) == types.int64
    assert typer(types.int64) is None
    word = ir.IntType(64)
    function = ir.Function(ir.Module(), ir.FunctionType(word, [word]), name)
    builder = ir.IRBuilder(function.append_basic_block())
    arguments: list[ir.Value] = [function.args[0]]
    signature = types.int64(types.uint64)
    lowered = getattr(binary, f"_lower_{name}_word")(
        cpu_target.target_context, builder, signature, arguments
    )
    assert lowered.type == word
