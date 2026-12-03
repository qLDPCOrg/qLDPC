# SPDX-License-Identifier: Apache-2.0

"""The trivial code: a direct sum of single-qudit codes."""

from __future__ import annotations

import galois

from qldpc.math import resolve_field

from ..common import CSSCode

####################################################################################################
# trivial code


class TrivialCode(CSSCode):
    """The trivial code with single-qudit logical operators.

    The code is a direct sum whose ``size`` qudits are laid out, in order, as

    - ``dimension = size - gauge_dimension - num_stabs_x - num_stabs_z`` logical qudits,
    - ``gauge_dimension`` gauge qudits (each carrying a weight-one X and Z gauge operator),
    - ``num_stabs_x`` qudits each stabilized by a single-qudit X-type operator, and
    - ``num_stabs_z`` qudits each stabilized by a single-qudit Z-type operator.

    If ``self_dual is True``, then ``num_stabs_x`` and ``num_stabs_z`` must be equal, and the X-type
    and Z-type stabilizers are paired into weight-two XX and ZZ operators on shared qudits, so that
    ``matrix_x == matrix_z``.  It is enough to specify just one of ``num_stabs_x`` and
    ``num_stabs_z`` in this case; the other defaults to the same value.  The paired operators
    commute only over fields of characteristic 2, so over other fields, ``self_dual=True`` with
    stabilizers raises a ValueError.
    """

    def __init__(
        self,
        size: int,
        num_stabs_x: int = 0,
        num_stabs_z: int = 0,
        *,
        gauge_dimension: int = 0,
        self_dual: bool = False,
        field: int | type[galois.FieldArray] | None = None,
    ) -> None:
        """Initialize a trivial code from single-qudit stabilizers and gauge operators."""
        field = resolve_field(field)

        if self_dual:
            if num_stabs_x and num_stabs_z and num_stabs_x != num_stabs_z:
                raise ValueError(
                    "Self-dual trivial codes must have an equal number of X-type and Z-type"
                    " stabilizers"
                )
            num_stabs_x = num_stabs_z = num_stabs_x or num_stabs_z
            if num_stabs_x and field.characteristic != 2:
                raise ValueError(
                    "Self-dual trivial codes with stabilizers require a field of characteristic 2"
                    f" (provided: {field.name})"
                )

        dimension = size - gauge_dimension - num_stabs_x - num_stabs_z
        if dimension < 0:
            raise ValueError(
                f"size ({size}) is too small for gauge_dimension + num_stabs_x + num_stabs_z"
                f" ({gauge_dimension + num_stabs_x + num_stabs_z})"
            )

        num_checks_x = gauge_dimension + num_stabs_x
        num_checks_z = gauge_dimension + num_stabs_z
        matrix_x = field.Zeros((num_checks_x, size))
        matrix_z = field.Zeros((num_checks_z, size))

        gauge_qubits = range(dimension, dimension + gauge_dimension)
        stab_x_qubits = range(size - num_stabs_x - num_stabs_z, size - num_stabs_z)
        stab_z_qubits = range(size - num_stabs_z, size)

        matrix_x[range(gauge_dimension), gauge_qubits] = 1
        matrix_z[range(gauge_dimension), gauge_qubits] = 1

        # add stabilizers, paired into XX and ZZ operators if self-dual
        matrix_x[range(gauge_dimension, num_checks_x), stab_x_qubits] = 1
        matrix_z[range(gauge_dimension, num_checks_z), stab_z_qubits] = 1
        if self_dual:
            matrix_x[range(gauge_dimension, num_checks_x), stab_z_qubits] = 1
            matrix_z[range(gauge_dimension, num_checks_z), stab_x_qubits] = 1

        super().__init__(matrix_x, matrix_z, promise_equal_distance_xz=True)
        self._is_subsystem_code = bool(gauge_dimension)  # known by construction
