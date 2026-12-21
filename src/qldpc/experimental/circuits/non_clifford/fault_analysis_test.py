# SPDX-License-Identifier: Apache-2.0

"""Tests for the syndrome sectors and errors of the exact analysis of faults."""

from __future__ import annotations

from qldpc.experimental.circuits.non_clifford.fault_analysis import (
    FaultAnalysisError,
    FaultEnumerationLimitError,
    MaxWeightTooLargeError,
    NonCssCodeError,
    TooManyBranchesError,
)


def test_error_hierarchy() -> None:
    """Errors of the analysis are value errors, and the memory limit of listings a runtime error."""
    assert issubclass(FaultAnalysisError, ValueError)
    for error in (NonCssCodeError, MaxWeightTooLargeError, TooManyBranchesError):
        assert issubclass(error, FaultAnalysisError)
    assert issubclass(FaultEnumerationLimitError, RuntimeError)
