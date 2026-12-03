# SPDX-License-Identifier: Apache-2.0

"""Abstract algebra: groups, finite rings, ring-valued arrays, and linear algebra over rings.

This package is not optimized for speed.  For heavy computations in abstract algebra, use a computer
algebra system such as GAP, MAGMA, or SageMath.
"""

from typing import TYPE_CHECKING

from qldpc import _deprecations

from . import ring_array as ring_array
from . import rings as rings
from .groups import (
    GL,
    PGL,
    PSL,
    SL,
    AbelianGroup,
    AlternatingGroup,
    CyclicGroup,
    DihedralGroup,
    GeneralLinearGroup,
    Group,
    GroupMember,
    ProjectiveGeneralLinearGroup,
    ProjectiveSpecialLinearGroup,
    QuaternionGroup,
    SmallGroup,
    SpecialLinearGroup,
    SymmetricGroup,
    TrivialGroup,
    WreathProductGroup,
)
from .linalg import (
    block_diag,
    kron,
    matmul,
)
from .matrix_rings import (
    MatrixRing,
)
from .ring_array import (
    RingArray,
)
from .rings import (
    GroupRing,
    Ring,
    RingMember,
)
from .wedderburn_artin import (
    WedderburnArtinComponentTransformer,
    WedderburnArtinTransformer,
)

__all__ = [
    "GL",
    "PGL",
    "PSL",
    "SL",
    "AbelianGroup",
    "AlternatingGroup",
    "CyclicGroup",
    "DihedralGroup",
    "GeneralLinearGroup",
    "Group",
    "GroupMember",
    "GroupRing",
    "MatrixRing",
    "ProjectiveGeneralLinearGroup",
    "ProjectiveSpecialLinearGroup",
    "QuaternionGroup",
    "Ring",
    "RingArray",
    "RingMember",
    "SmallGroup",
    "SpecialLinearGroup",
    "SymmetricGroup",
    "TrivialGroup",
    "WedderburnArtinComponentTransformer",
    "WedderburnArtinTransformer",
    "WreathProductGroup",
    "block_diag",
    "kron",
    "matmul",
]

if not TYPE_CHECKING:  # DEPRECATED: see qldpc._deprecations

    def __getattr__(name: str) -> object:
        return _deprecations.get_deprecated_attribute(__name__, name)
