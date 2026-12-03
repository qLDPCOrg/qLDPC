# SPDX-License-Identifier: Apache-2.0

"""Exact distances of binary codes, counts of their logical operators, and coset-leader searches.

The functions and classes of this package take plain binary arrays rather than code objects.  Most
users instead call the ``get_distance`` method of a code in ``qldpc.codes``, which calls these
functions for binary codes.

Matrices are binary: NumPy arrays, nested lists, ``galois`` arrays over GF(2), or SciPy sparse
matrices.  A single vector is treated as one row.  A Pauli string on ``n`` qubits is a row
``[P_x|P_z]`` of ``2 n`` entries, the supports of its X and Z parts.  The ``method`` argument takes
a ``DistanceMethod`` for distance searches, a ``CosetMethod`` for the coset-leader search, and a
``LogicalCountMethod`` for counts.  Each type lists only the methods that its problem supports, and
its ``"auto"`` value chooses among them.

Distance searches other than brute force, and the batch queries of ``CosetLeaderSearch``, run their
costly parts on several threads.  qLDPC caches the compiled code of its searches on disk.  For
both, see ``help(qldpc)``.  Programs that count the logical operators of very many similar codes
can call ``compile_search_setup`` first, so that each count runs faster.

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
