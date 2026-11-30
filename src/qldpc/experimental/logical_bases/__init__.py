# SPDX-License-Identifier: Apache-2.0

"""Check and find bases of logical operators of binary CSS codes for parallel logical operations.

EXPERIMENTAL: this subpackage is under active development; its public API is unstable and may change
without notice or deprecation.

Logical operators that share no physical qubits can be acted on at the same time, for example by
parallel lattice surgery, so a basis whose operators are light and overlap little allows more
parallel logical operations.  This subpackage measures the weights and overlaps of a basis, finds
the smallest weights that a basis of one Pauli type can have, searches for a complete basis with low
weights, and chooses an operator in each logical class of a basis so that the chosen operators can
be acted on in few parallel rounds.
"""

from __future__ import annotations

from .evaluation import LogicalBasisMetrics, LogicalOpsMetrics, evaluate_logical_ops
from .lightest_basis import LightestLogicalBasis, get_lightest_logical_basis
from .optimization import OptimizedLogicalBasis, WeightObjective, optimize_logical_basis
from .rounds import LogicalOpsRounds, OptimizedLogicalRounds, optimize_logical_rounds

__all__ = [
    "LightestLogicalBasis",
    "LogicalBasisMetrics",
    "LogicalOpsMetrics",
    "LogicalOpsRounds",
    "OptimizedLogicalBasis",
    "OptimizedLogicalRounds",
    "WeightObjective",
    "evaluate_logical_ops",
    "get_lightest_logical_basis",
    "optimize_logical_basis",
    "optimize_logical_rounds",
]
