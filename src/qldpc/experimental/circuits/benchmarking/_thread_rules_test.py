# SPDX-License-Identifier: Apache-2.0

"""Check the requirements for running circuit benchmarks on threads."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

from qldpc import conftest
from qldpc.codes.distance import _threads, _tuning
from qldpc.codes.distance import conftest as distance_conftest


def test_entry_points_cite_thread_requirements() -> None:
    """Every entry point without the lock must cite acceptance.md#sec-thread-requirements."""
    entry_points = conftest.get_entry_points_without_the_lock(Path(__file__).parent)
    assert (f"{__package__}._acceptance_threads", "_numerator") in entry_points
    assert (f"{__package__}._signed_threads", "_chunk") in entry_points
    for module, name in entry_points:
        function = getattr(importlib.import_module(module), name)
        docstring = inspect.getdoc(getattr(function, "py_func", function)) or ""
        assert "acceptance.md#sec-thread-requirements" in docstring, f"{module}.{name}"


def test_workers_cannot_read_tuning() -> None:
    """Check that the fixture enforces acceptance.md#sec-thread-requirements on workers."""

    def read_tuning(start: int, end: int) -> None:
        _tuning.get_tuning()

    def run() -> None:
        with pytest.raises(AssertionError, match="get_tuning"):
            _threads.run_work_items(2, 2, lambda stop: read_tuning)

    distance_conftest.run_on_a_thread(run)
