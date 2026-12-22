# SPDX-License-Identifier: Apache-2.0

"""Exact distances of binary codes, counts of their logical operators, and coset-leader searches.

For the distance of a binary code in ``qldpc.codes``, call its ``get_distance`` method.  For the
distance of a vector from a binary classical code, call ``code.get_distance_exact(vector=...)``.
To work directly with binary matrices:

- For the distance of a classical code, use ``get_distance_from_checks`` with a parity-check
  matrix or ``get_distance_from_generators`` with a generator matrix.
- For the distance of a quantum code, use ``get_distance_css`` with separate X and Z checks or
  ``get_distance_pauli`` with Pauli checks.
- To find a lightest Pauli error with a given syndrome on a stabilizer state, use
  ``CosetLeaderSearch``.
- To count logical operators of a CSS code, use ``count_logical_ops_css`` for one count or
  ``CSSLogicalCounter`` for repeated counts.

Matrices are binary: NumPy arrays, nested lists, ``galois`` arrays over GF(2), or SciPy sparse
matrices.  A single vector is treated as one row.  A Pauli string on ``n`` qubits is a row
``[P_x|P_z]`` of ``2 n`` entries, the supports of its X and Z parts.  The ``method`` argument takes
a ``DistanceMethod`` for distance searches, a ``CosetMethod`` for the coset-leader search, and a
``LogicalCountMethod`` for counts.  Each type lists only the methods that its problem supports, and
its ``"auto"`` value chooses among them.

Batch queries of ``CosetLeaderSearch`` and distance searches other than brute force can use several
threads.  This includes distance searches that a count runs to find its default weight.  qLDPC
caches the compiled code of its searches on disk.  For threading and caching, see ``help(qldpc)``.
Calling ``compile_search_setup`` can speed up Brouwer-Zimmermann counts of logical operators on
many similar codes.

Contributors: see https://github.com/qLDPCOrg/qLDPC/blob/main/src/qldpc/codes/distance/README.md,
which maps the package's modules.
"""

from typing import TYPE_CHECKING

from qldpc import _deprecations

from .coset_leaders import CosetLeaderSearch, CosetMethod
from .distances import (
    NO_DISTANCE,
    DistanceMethod,
    NoDistance,
    get_distance_css,
    get_distance_from_checks,
    get_distance_from_generators,
    get_distance_pauli,
)
from .logical_counts import (
    CSSLogicalCounter,
    CSSLogicalCounts,
    LogicalCountMethod,
    compile_search_setup,
    count_logical_ops_css,
)
from .min_weight_bounds import MinWeightBound

__all__ = [
    "NO_DISTANCE",
    "CSSLogicalCounter",
    "CSSLogicalCounts",
    "CosetLeaderSearch",
    "CosetMethod",
    "DistanceMethod",
    "LogicalCountMethod",
    "MinWeightBound",
    "NoDistance",
    "compile_search_setup",
    "count_logical_ops_css",
    "get_distance_css",
    "get_distance_from_checks",
    "get_distance_from_generators",
    "get_distance_pauli",
]

if not TYPE_CHECKING:  # DEPRECATED: see qldpc._deprecations

    def __getattr__(name: str) -> object:
        return _deprecations.get_deprecated_attribute(__name__, name)
