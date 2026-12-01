# SPDX-License-Identifier: Apache-2.0

"""Tests for the instances of the affine BZ search."""

from __future__ import annotations

import itertools

import numpy as np
import numpy.typing as npt
import pytest

from qldpc._binary import row_reduce_binary, unpack_bits

from .._information_sets import basis_families, certificates
from ..conftest import get_random_full_rank_matrix
from . import affine_instance


def test_coset_bounds_hold_for_every_unvisited_word(pytestconfig: pytest.Config) -> None:
    """Every word of a coset that a step leaves unvisited weighs at least the bound of that step."""
    rng = np.random.default_rng(pytestconfig.getoption("randomly_seed"))
    for _ in range(40):
        # Draw a random code, extended to an even code half of the time, a weight factor, and a
        # family of its information sets.
        num_rows = int(rng.integers(1, 6))
        generators = get_random_full_rank_matrix(rng, num_rows, int(rng.integers(num_rows, 11)))
        if rng.integers(2):
            generators = np.hstack([generators, generators.sum(axis=1, keepdims=True) % 2])
        factor = int(rng.integers(1, 3))
        num_sets = int(rng.integers(2, 5))
        sets = [
            row_reduce_binary(generators, None, columns=rng.permutation(generators.shape[1]))
            for _ in range(num_sets)
        ]
        pivots = np.array([found for *_, found in sets], dtype=np.int64)
        overlapping = basis_families.BasisFamily(
            np.array([rows for rows, *_ in sets]),
            np.zeros((num_sets, num_rows, 0), dtype=np.uint8),
            pivots,
            np.full(num_sets, num_rows, dtype=np.int64),
            1,
            int(np.bincount(pivots.ravel()).max()),
        )

        # Check the bounds of a coset instance and a coset family instance on a random coset.
        instances = [
            affine_instance.get_coset_instance(
                generators, random_column_orders=0, weight_factor=factor
            ),
            affine_instance.get_coset_family_instance(overlapping, weight_factor=factor),
        ]
        offset = np.asarray(rng.integers(2, size=generators.shape[1]), dtype=np.uint8)
        even = not np.any(generators.sum(axis=1) % 2)
        for instance in instances:
            bounds = instance.get_weight_bounds(int(offset.sum()) % 2 if even else None)
            for step, minimum in _get_unvisited_minima(instance, generators, offset).items():
                assert -(-minimum // factor) >= bounds[step]


def test_coset_bounds_round_up_to_the_parity_of_each_coset() -> None:
    """The bounds of the cosets of an even code round up to the parity of each coset."""
    generators = np.kron(np.eye(3), np.ones((1, 2))).astype(np.uint8)
    instance = affine_instance.get_coset_instance(
        generators, random_column_orders=0, weight_factor=1
    )
    for parity, offset in enumerate(([0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0])):
        bounds = instance.get_weight_bounds(parity)
        minima = _get_unvisited_minima(instance, generators, np.array(offset, dtype=np.uint8))
        # Once the first set has completed layer one, step (1, 1), the coset of ``100000`` has
        # unvisited words of weight three, where rounding to the even divisor of the code would give
        # four.  The check leaves out entry (0, 0), before the first step.
        assert minima[1, 1] == 4 - parity
        assert all(bounds[step] == minimum for step, minimum in minima.items() if step != (0, 0))


def test_distance_instances_delete_pivot_columns(pytestconfig: pytest.Config) -> None:
    """A distance instance packs each set without its pivot columns, and keeps the certificate."""
    # Build a distance instance from the disjoint family of a random basis.
    rng = np.random.default_rng(pytestconfig.getoption("randomly_seed"))
    basis = get_random_full_rank_matrix(rng, 4, 70)
    labels = np.eye(4, dtype=np.uint8)
    family = basis_families.get_disjoint_family(basis, labels, random_column_orders=0)
    certificate = family.certificate
    instance = affine_instance.get_distance_instance(family, certificate)

    # Check its fields, and each set packed without its pivot columns.
    assert instance.certificate is certificate
    assert instance.weight_factor == 1
    assert np.array_equal(instance.ranks, family.ranks)
    assert np.array_equal(instance.pivots, family.pivots)
    assert instance.labels.shape[2] == 1
    for index, (rows, set_labels, pivots, rank) in enumerate(
        zip(family.generators, family.labels, family.pivots, family.ranks, strict=True)
    ):
        kept = np.delete(rows, pivots[:rank], axis=1)
        width = instance.widths[index]
        assert width == (kept.shape[1] + 63) // 64
        assert np.array_equal(
            unpack_bits(instance.generators[index, :, :width], kept.shape[1]), kept
        )
        assert np.array_equal(unpack_bits(instance.labels[index], 4), set_labels)


def test_coset_instances_keep_every_column(pytestconfig: pytest.Config) -> None:
    """A coset instance packs the full rows of its sets, and the empty code has one set."""
    rng = np.random.default_rng(pytestconfig.getoption("randomly_seed"))
    generators = get_random_full_rank_matrix(rng, 5, 70)
    family = basis_families.get_disjoint_family(generators, None, random_column_orders=0)
    instance = affine_instance.get_coset_instance(
        generators, random_column_orders=0, weight_factor=2
    )
    assert instance.weight_factor == 2
    assert np.array_equal(instance.ranks, family.ranks)
    assert np.array_equal(instance.pivots, family.pivots)
    assert instance.certificate == certificates.Certificate(5, tuple(family.ranks.tolist()))
    assert np.array_equal(instance.widths, [2] * len(family.ranks))
    for rows, packed in zip(family.generators, instance.generators, strict=True):
        assert np.array_equal(unpack_bits(packed, 70), rows)
    assert instance.labels.shape == (len(family.ranks), 5, 0)

    # An instance of two information sets that share a pivot column keeps their coverage of two.
    first = family.pivots[0]
    order = np.concatenate([first[:1], np.setdiff1d(np.arange(70), first)])
    reduced, _, second = row_reduce_binary(generators, None, columns=order)
    overlapping = basis_families.BasisFamily(
        np.stack([family.generators[0], reduced]),
        np.zeros((2, 5, 0), dtype=np.uint8),
        np.stack([first, second]),
        np.full(2, 5, dtype=np.int64),
        1,
        2,
    )
    instance = affine_instance.get_coset_family_instance(overlapping, weight_factor=1)
    assert np.array_equal(instance.pivots, overlapping.pivots)
    assert instance.certificate == certificates.Certificate(5, (5, 5), max_coverage=2)
    for rows, packed in zip(overlapping.generators, instance.generators, strict=True):
        assert np.array_equal(unpack_bits(packed, 70), rows)

    empty = affine_instance.get_coset_instance(
        np.zeros((0, 70), dtype=np.uint8), random_column_orders=0, weight_factor=2
    )
    assert empty.generators.shape == (1, 0, 2)
    assert np.array_equal(empty.widths, [2])
    assert empty.pivots.shape == (1, 0)
    assert np.array_equal(empty.ranks, [0])
    assert np.array_equal(empty.get_weight_bounds(), [[0, certificates.NO_WORD_BOUND]])


def _get_unvisited_minima(
    instance: affine_instance.AffineInstance,
    generators: npt.NDArray[np.uint8],
    offset: npt.NDArray[np.uint8],
) -> dict[tuple[int, int], int]:
    """The least Hamming weight of the words of a coset that each step leaves unvisited.

    After step ``(w, j)``, a word is unvisited if the first ``j`` sets have it in layers above
    ``w``, and the other sets in layers above ``w - 1``.  Steps that leave no word unvisited are
    omitted.
    """
    # List the layer of each word of the coset in each set.
    num_rows, num_columns = generators.shape
    layers: dict[bytes, list[int]] = {}
    for rows, pivots, rank in zip(
        instance.generators, instance.pivots, instance.ranks, strict=True
    ):
        rows = unpack_bits(rows, num_columns)
        set_offset = offset.copy()
        for row, pivot in zip(rows[:rank], pivots[:rank], strict=True):
            if set_offset[pivot]:
                set_offset ^= row
        assert not set_offset[pivots[:rank]].any()
        for coefficients in itertools.product((0, 1), repeat=num_rows):
            word = (set_offset + np.array(coefficients) @ rows) % 2
            layers.setdefault(word.astype(np.uint8).tobytes(), []).append(sum(coefficients))

    # Take the least weight of the words that each step leaves unvisited.
    minima: dict[tuple[int, int], int] = {}
    num_sets = len(instance.ranks)
    for key, word_layers in layers.items():
        assert len(word_layers) == num_sets
        weight = int(np.frombuffer(key, dtype=np.uint8).sum())
        for layer, num_completed in itertools.product(range(num_rows + 1), range(num_sets + 1)):
            completed = [layer if index < num_completed else layer - 1 for index in range(num_sets)]
            if all(item > done for item, done in zip(word_layers, completed, strict=True)):
                step = (layer, num_completed)
                minima[step] = min(minima.get(step, weight), weight)
    return minima
