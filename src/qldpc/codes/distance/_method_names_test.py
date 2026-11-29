# SPDX-License-Identifier: Apache-2.0

"""Tests of the check of the names of methods."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from ._method_names import validate_method


def test_validate_method_accepts_exactly_the_names() -> None:
    """Every name of a method type passes, and other objects fail, even if they equal a name."""
    method_type = Literal["auto", "fast"]
    for method in ("auto", "fast"):
        validate_method(method, method_type, "test")
    for unknown in ("slow", "Auto", np.array(["auto"])):
        with pytest.raises(ValueError, match="Unknown test method"):
            validate_method(unknown, method_type, "test")


def test_validate_method_names_the_kind_and_the_methods() -> None:
    """The error names the kind of method, the unknown method, and each method of the type."""
    with pytest.raises(ValueError) as error:
        validate_method("slow", Literal["auto", "fast", "exact"], "test")
    message = str(error.value)
    assert "test method" in message
    assert all(repr(name) in message for name in ("slow", "auto", "fast", "exact"))
