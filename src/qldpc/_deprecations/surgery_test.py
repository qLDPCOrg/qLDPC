# SPDX-License-Identifier: Apache-2.0

"""Tests of the joint surgery builder that infers the layout from the source gadgets."""

from __future__ import annotations

import numpy as np
import pytest

from qldpc import codes
from qldpc.circuits import DepolarizingNoiseModel
from qldpc.experimental import surgery
from qldpc.experimental.surgery.conftest import (
    _webster_x_bar_operator,
    build_generalised_bicycle_code,
    load_webster_seed_set,
)
from qldpc.objects import Pauli


@pytest.mark.parametrize("shared", [True, False])
def test_deprecated_joint_layout(shared: bool) -> None:
    """Equal codes share a data block only when the two gadgets use the same code object."""
    from qldpc.experimental.surgery import build_joint_ppm_circuit  # type: ignore[attr-defined]

    left = codes.ToricCode(4)
    right = left if shared else codes.ToricCode(4)
    g_l = surgery.build_gadget(left, left.get_logical_ops(Pauli.X)[0], basis=Pauli.X)
    g_r = surgery.build_gadget(right, right.get_logical_ops(Pauli.X)[1], basis=Pauli.X)
    bridge = surgery.build_bridge(g_l, g_r)
    builder = (
        surgery.build_intrablock_ppm_circuit if shared else surgery.build_interblock_ppm_circuit
    )
    noise = DepolarizingNoiseModel(0.001)
    with pytest.warns(DeprecationWarning, match=builder.__name__) as caught:
        circuit, merged = build_joint_ppm_circuit(
            g_l, g_r, bridge, rounds=2, noise_model=noise, data_init="0"
        )
    assert len(caught) == 1 and caught[0].filename == __file__
    assert merged.dimension == (1 if shared else 2) * left.dimension - 1
    expected, code = builder(bridge, rounds=2, noise_model=noise, data_init="0")
    assert circuit == expected
    np.testing.assert_array_equal(merged.matrix_x, code.matrix_x)
    np.testing.assert_array_equal(merged.matrix_z, code.matrix_z)


def test_deprecated_joint_builder_checks_inputs() -> None:
    """Reject the wrong operator even at the same shape, and a boost made after the bridge."""
    from qldpc.experimental.surgery.circuit import (  # type: ignore[attr-defined]
        build_joint_ppm_circuit,
    )

    data = load_webster_seed_set(0)
    code = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    g_l = surgery.build_gadget(code, _webster_x_bar_operator(data, "X_bar_1"), basis=Pauli.X)
    g_r = surgery.build_gadget(code, _webster_x_bar_operator(data, "X_bar_k2p1"), basis=Pauli.X)
    bridge = surgery.build_bridge(g_l, g_r)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="rounds"):
        build_joint_ppm_circuit(g_l, g_r, bridge, rounds=0)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="g_r"):
        build_joint_ppm_circuit(g_l, g_l, bridge, rounds=1)
    boosted = surgery.boost_gadget(g_l, method="combinatorial", target=2.0, seed=0)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="g_l"):
        build_joint_ppm_circuit(boosted, g_r, bridge, rounds=1)

    rebuilt = surgery.build_bridge(boosted, g_r)
    with pytest.warns(DeprecationWarning):
        circuit, _ = build_joint_ppm_circuit(boosted, g_r, rebuilt, rounds=1)
    expected, _ = surgery.build_intrablock_ppm_circuit(rebuilt, rounds=1)
    assert circuit == expected
