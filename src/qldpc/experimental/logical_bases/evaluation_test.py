# SPDX-License-Identifier: Apache-2.0

"""Unit tests for checking bases of logical operators and measuring their weights and overlaps."""

import galois
import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse

from qldpc import codes
from qldpc.objects import Pauli, PauliXZ

from .evaluation import LogicalOpsMetrics, evaluate_logical_ops


def test_metrics() -> None:
    """Weights, loads, and overlaps are counted from the supports of the operators."""
    metrics = LogicalOpsMetrics._from_valid_ops(
        np.array([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1]])
    )
    np.testing.assert_array_equal(metrics.weights, [2, 3, 2])
    np.testing.assert_array_equal(metrics.loads, [2, 2, 2, 1])
    assert (metrics.max_weight, metrics.total_weight, metrics.max_load) == (3, 7, 2)
    assert metrics.num_overlapping_pairs == 2

    metrics = LogicalOpsMetrics._from_valid_ops(np.zeros((0, 3), dtype=np.uint8))
    assert (metrics.max_weight, metrics.total_weight, metrics.max_load) == (0, 0, 0)


def test_evaluate_code_basis(stabilizer_code: codes.CSSCode) -> None:
    """By default, the code's own basis is evaluated, complete or one Pauli type at a time."""
    metrics = evaluate_logical_ops(stabilizer_code)
    # the two Pauli types differ, so that swapping x and z would fail
    assert not np.array_equal(metrics.x.overlaps, metrics.z.overlaps)
    paulis_and_metrics: list[tuple[PauliXZ, LogicalOpsMetrics]] = [
        (Pauli.X, metrics.x),
        (Pauli.Z, metrics.z),
    ]
    for pauli, metrics_of_type in paulis_and_metrics:
        ops = stabilizer_code.get_logical_ops(pauli).view(np.ndarray)
        np.testing.assert_array_equal(metrics_of_type.overlaps, ops.astype(int) @ ops.T.astype(int))
        single = LogicalOpsMetrics.from_ops(stabilizer_code, pauli)
        np.testing.assert_array_equal(single.overlaps, metrics_of_type.overlaps)

    # sparse input gives the same metrics
    sparse_ops = scipy.sparse.csr_array(stabilizer_code.get_logical_ops().view(np.ndarray))
    np.testing.assert_array_equal(
        evaluate_logical_ops(stabilizer_code, sparse_ops).x.overlaps, metrics.x.overlaps
    )

    # a code without logical qubits has an empty basis
    code = codes.CSSCode([[1, 1]], [[1, 1]])
    metrics = evaluate_logical_ops(code)
    assert metrics.x.weights.shape == metrics.z.weights.shape == (0,)


def test_evaluate_invalid_bases(stabilizer_code: codes.CSSCode) -> None:
    """Matrices that are not bases of logical operators, or not paired, are rejected."""
    k, n = stabilizer_code.dimension, len(stabilizer_code)
    ops = stabilizer_code.get_logical_ops().view(np.ndarray).copy()

    with pytest.raises(ValueError, match="shape"):
        evaluate_logical_ops(stabilizer_code, ops[:, :n])

    # with k = 0, every other check passes for an extra row, so only the shape check rejects it
    with pytest.raises(ValueError, match="shape"):
        evaluate_logical_ops(codes.CSSCode([[1, 1]], [[1, 1]]), np.zeros((1, 4), dtype=int))
    # with a repeated row, the classes still span all k logical qubits, so only the shape check
    # rejects it
    with pytest.raises(ValueError, match="shape"):
        LogicalOpsMetrics.from_ops(stabilizer_code, Pauli.X, np.vstack([ops[:k, :n], ops[:1, :n]]))

    # Only the field of the last entry changes, not its value.
    nested = tuple(ops.tolist())
    nested[-1][-1] = galois.GF2(ops[-1, -1])
    evaluate_logical_ops(stabilizer_code, nested)
    nested[-1][-1] = galois.GF(3)(ops[-1, -1])
    gf3_rows = [galois.GF(3)(row) for row in ops]
    not_binary_ops: list[npt.ArrayLike] = [
        2 * ops,
        -ops.astype(int),
        scipy.sparse.csr_matrix(ops.astype(int) + 256),  # narrowing to uint8 would recover ops
        galois.GF(4)(ops),
        gf3_rows,
        nested,
    ]
    for not_binary in not_binary_ops:
        with pytest.raises(ValueError, match="binary"):
            evaluate_logical_ops(stabilizer_code, not_binary)
    for row, other_half in [(0, slice(n, None)), (k, slice(None, n))]:
        mixed = ops.copy()
        mixed[row, other_half] = 1
        with pytest.raises(ValueError, match="first k logical operators"):
            evaluate_logical_ops(stabilizer_code, mixed)

    # flip a bit of the last Z-type operator on the support of an X-type stabilizer, so that a check
    # of only the first row of each type would miss it
    not_logical = ops.copy()
    not_logical[-1, n + np.flatnonzero(stabilizer_code.matrix_x[0])[0]] ^= 1
    with pytest.raises(ValueError, match="Z-type operators are not logical"):
        evaluate_logical_ops(stabilizer_code, not_logical)

    # the rows of a basis of one type stay independent, but two of them now have the same class
    dependent = ops[:k, :n].copy()
    dependent[1] = dependent[0] ^ stabilizer_code.matrix_x.view(np.ndarray)[0]
    with pytest.raises(ValueError, match="independent"):
        LogicalOpsMetrics.from_ops(stabilizer_code, Pauli.X, dependent)

    # each half is still a basis, but X-type operator 0 now anticommutes with Z-type operator 1
    unpaired = ops.copy()
    unpaired[0] ^= unpaired[1]
    with pytest.raises(ValueError, match="anticommute"):
        evaluate_logical_ops(stabilizer_code, unpaired)


def test_evaluate_dressed_ops(subsystem_code: codes.CSSCode) -> None:
    """Dressed operators pair by their classes, and bare bases besides the code's are accepted."""
    k, n = subsystem_code.dimension, len(subsystem_code)
    ops = subsystem_code.get_logical_ops().view(np.ndarray).copy()
    gauge_x = subsystem_code.get_gauge_ops(Pauli.X).view(np.ndarray)[0]
    gauge_z = subsystem_code.get_gauge_ops(Pauli.Z).view(np.ndarray)[0]
    assert gauge_x @ gauge_z % 2 == 1
    ops[0, :n] ^= gauge_x
    ops[k, n:] ^= gauge_z

    # X-type operator 0 and Z-type operator 0 now commute physically, but their classes anticommute
    assert ops[0, :n] @ ops[k, n:] % 2 == 0
    evaluate_logical_ops(subsystem_code, ops)

    # each half of the dressed operators is rejected when bare operators are required
    original = subsystem_code.get_logical_ops().view(np.ndarray)
    for row, name in [(0, "X"), (k, "Z")]:
        one_half = original.copy()
        one_half[row] = ops[row]
        with pytest.raises(ValueError, match=f"{name}-type operators are not logical"):
            evaluate_logical_ops(subsystem_code, one_half, logicals="bare")

    # the X-type half of these dressed operators is likewise accepted as a basis of one type, and
    # rejected when bare operators are required
    ops_x = ops[:k, :n]
    LogicalOpsMetrics.from_ops(subsystem_code, Pauli.X, ops_x)
    with pytest.raises(ValueError, match="X-type operators are not logical"):
        LogicalOpsMetrics.from_ops(subsystem_code, Pauli.X, ops_x, logicals="bare")

    # a bare basis other than the code's own is accepted when bare operators are required, and by
    # set_logical_ops
    bare = original.copy()
    bare[0] ^= bare[1]
    bare[k + 1] ^= bare[k]
    bare[0, :n] ^= subsystem_code.get_stabilizer_ops(Pauli.X).view(np.ndarray)[0].astype(bare.dtype)
    assert not np.array_equal(bare, original)
    evaluate_logical_ops(subsystem_code, bare, logicals="bare")
    LogicalOpsMetrics.from_ops(subsystem_code, Pauli.X, bare[:k, :n], logicals="bare")
    subsystem_code.set_logical_ops(bare)
