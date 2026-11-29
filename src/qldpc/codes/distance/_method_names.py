# SPDX-License-Identifier: Apache-2.0

"""The check of a method's name against a problem's ``Literal`` method type.

A problem names its methods in a ``Literal`` type, such as ``DistanceMethod`` in ``distances.py``.
"""

from __future__ import annotations

from typing import get_args


def validate_method(method: object, method_type: object, kind: str) -> None:
    """Raise an error unless a method is one of the names of a ``Literal`` type of methods.

    Args:
        method: The method to check.  Only a ``str`` can be a name, so an object that compares
            equal to a name, such as a NumPy array of one name, is rejected.
        method_type: A ``Literal`` type whose arguments are the names of the methods.
        kind: The kind of the methods, which the error names, such as ``"distance"``.

    Raises:
        ValueError: If the method is not one of the names, with a message that lists them.
    """
    names = get_args(method_type)
    if not isinstance(method, str) or method not in names:
        raise ValueError(
            f"Unknown {kind} method {method!r}; choose from {', '.join(map(repr, names))}."
        )
