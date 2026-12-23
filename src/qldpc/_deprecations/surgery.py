# SPDX-License-Identifier: Apache-2.0

"""The joint surgery builder that inferred the data layout from code object identity."""

from __future__ import annotations

import numpy as np
import stim

from qldpc import _deprecations
from qldpc._utils import get_external_caller_stacklevel
from qldpc.circuits.noise_model import NoiseModel
from qldpc.codes.common import CSSCode
from qldpc.experimental.surgery import Bridge, GadgetLayout
from qldpc.experimental.surgery.circuit import _build_joint_ppm_circuit


def build_joint_ppm_circuit(
    g_l: GadgetLayout,
    g_r: GadgetLayout,
    bridge: Bridge,
    *,
    rounds: int,
    noise_model: NoiseModel | None = None,
    data_init: str | tuple[str, ...] | list[str] | None = None,
) -> tuple[stim.Circuit, CSSCode]:
    """Measure a product on one block if the gadgets share a code object, otherwise on two."""
    shared = g_l.code is g_r.code
    replacement = "build_intrablock_ppm_circuit" if shared else "build_interblock_ppm_circuit"
    _deprecations.warn_deprecated(
        "build_joint_ppm_circuit is deprecated and will be removed in a future release."
        f"  Use {replacement}(bridge, ...) for this layout instead.",
        stacklevel=get_external_caller_stacklevel(),
    )
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}.")

    # Only the old API accepts both the source gadgets and a bridge.  Check that the bridge
    # includes any boosts to the sources, before the rows added by the bridge itself.
    for side, gadget, augmented, extra in (
        ("l", g_l, bridge.g_l_aug, bridge.extra_ancilla_l),
        ("r", g_r, bridge.g_r_aug, bridge.extra_ancilla_r),
    ):
        source_rows = len(augmented.incidence) - len(extra)
        if not (
            source_rows >= 0
            and gadget.code is augmented.code
            and gadget.basis is augmented.basis
            and np.array_equal(gadget.x, augmented.x)
            and gadget.support == augmented.support
            and np.array_equal(gadget.incidence, augmented.incidence[:source_rows])
        ):
            raise ValueError(
                f"bridge does not match supplied g_{side}. Rebuild the bridge from the gadgets "
                "passed to build_joint_ppm_circuit, after applying any boosts."
            )

    return _build_joint_ppm_circuit(
        bridge, intercode=not shared, rounds=rounds, noise_model=noise_model, data_init=data_init
    )
