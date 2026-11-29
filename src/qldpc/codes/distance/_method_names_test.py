# SPDX-License-Identifier: Apache-2.0

"""Tests of the check of the names of methods."""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np
import pytest

from qldpc.codes.distance import CosetMethod, DistanceMethod, LogicalCountMethod

from ._method_names import validate_method


def test_validate_method_accepts_exactly_the_names() -> None:
    """Every name of a method type passes, and other objects fail, even if they equal a name."""
    method_type = Literal["auto", "fast"]
    for method in ("auto", "fast"):
        validate_method(method, method_type, "test")
    for unknown in ("slow", "Auto", np.array(["auto"])):
        with pytest.raises(ValueError, match="Unknown test method"):
            validate_method(unknown, method_type, "test")


@pytest.mark.parametrize(
    ("method_type", "kind", "message"),
    [
        (
            DistanceMethod,
            "distance",
            (
                "Unknown distance method 'other'; choose from 'auto', 'brouwer_zimmermann',"
                " 'connected_cluster', 'brute_force'."
            ),
        ),
        (
            CosetMethod,
            "coset",
            (
                "Unknown coset method 'other'; choose from 'auto', 'brouwer_zimmermann',"
                " 'connected_cluster'."
            ),
        ),
        (
            LogicalCountMethod,
            "logical-count",
            (
                "Unknown logical-count method 'other'; choose from 'auto', 'brouwer_zimmermann',"
                " 'macwilliams', 'brute_force'."
            ),
        ),
    ],
)
def test_validate_method_names_the_kind_and_the_methods(
    method_type: Any, kind: str, message: str
) -> None:
    """The error of each kind of method names the unknown method, and lists the known ones."""
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        validate_method("other", method_type, kind)
