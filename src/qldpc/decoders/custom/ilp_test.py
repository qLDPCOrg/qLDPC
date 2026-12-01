# SPDX-License-Identifier: Apache-2.0

"""Tests for the integer-linear-program decoder."""

from __future__ import annotations

import itertools
import unittest.mock
from typing import cast

import galois
import numpy as np
import pytest
import scipy.sparse

from qldpc import decoders
from qldpc.conftest import fail_import
from qldpc.decoders._resolution import build_error_decoder
from qldpc.decoders.conftest import ToyProblem
from qldpc.decoders.custom import ilp
from qldpc.decoders.custom.ilp import _get_decoder_ilp


def test_ilp_decoder(toy_problem: ToyProblem) -> None:
    """Decode using an integer linear program."""
    matrix, error, syndrome = toy_problem
    decoder = decoders.custom.ILPDecoder(scipy.sparse.csc_matrix(matrix))
    assert np.array_equal(error, decoder.decode(syndrome))
    detailed = decoder.decode_errors_detailed(syndrome)
    assert np.array_equal(detailed.error, error)
    assert detailed.diagnostics["ilp.status"] == "optimal"
    assert detailed.diagnostics["ilp.objective_value"] == np.count_nonzero(error)


def test_ilp_decoder_minimum_weight(pytestconfig: pytest.Config) -> None:
    """An integer linear program returns a minimum-weight error that reproduces the syndrome."""
    rng = np.random.default_rng(pytestconfig.getoption("randomly_seed"))

    for order in [2, 5]:
        field = galois.GF(order)
        for _ in range(4):
            num_checks, num_bits = rng.integers(2, 4), rng.integers(2, 4)
            matrix = field(rng.integers(order, size=(num_checks, num_bits)))
            error = field(rng.integers(order, size=num_bits))
            syndrome = matrix @ error

            candidates = [
                field(vector)
                for vector in itertools.product(range(order), repeat=int(num_bits))
                if np.array_equal(matrix @ field(vector), syndrome)
            ]
            min_weight = min(np.count_nonzero(candidate) for candidate in candidates)

            decoded = decoders.custom.ILPDecoder(matrix).decode(np.asarray(syndrome, dtype=int))
            assert np.array_equal(matrix @ field(decoded), syndrome)
            assert np.count_nonzero(decoded) == min_weight


def test_ilp_decoder_early_termination() -> None:
    """An integer program that stops early rejects or erases an unusable error."""
    pytest.importorskip("highspy")
    matrix = np.array([[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 0]])
    syndrome = np.array([1, 0, 1])

    decoder = decoders.custom.ILPDecoder(matrix, solver="HIGHS", time_limit=1e-9)
    with (
        pytest.warns(UserWarning, match="inaccurate"),
        pytest.raises(ValueError, match="does not reproduce the syndrome"),
    ):
        decoder.decode(syndrome)

    decoder = decoders.custom.ILPDecoder(
        matrix, add_erasure_bit=True, solver="HIGHS", time_limit=1e-9
    )
    with pytest.warns(UserWarning, match="inaccurate"):
        decoded = decoder.decode(syndrome)
    assert len(decoded) == matrix.shape[1] + 1
    assert decoded[-1] == 1


def test_ilp_decoder_unreproducible_syndrome() -> None:
    """A syndrome that no error reproduces is rejected, or erased with a warning."""
    matrix = np.array([[1], [1]])
    syndrome = np.array([0, 1])

    with pytest.raises(ValueError, match="could not be found"):
        decoders.custom.ILPDecoder(matrix).decode(syndrome)
    with pytest.warns(UserWarning, match="could not be found"):
        assert decoders.custom.ILPDecoder(matrix).decode_errors_detailed(syndrome).erasure

    decoder = decoders.custom.ILPDecoder(matrix, add_erasure_bit=True)
    with pytest.warns(UserWarning, match="could not be found"):
        decoded = decoder.decode(syndrome)
    assert len(decoded) == matrix.shape[1] + 1
    assert decoded[-1] == 1
    with pytest.warns(UserWarning, match="could not be found"):
        detailed = decoder.decode_errors_detailed(syndrome)
    assert np.array_equal(detailed.error, decoded)


def test_ilp_decoder_without_columns() -> None:
    """A matrix without columns explains only a trivial syndrome, with an empty error."""
    matrix = np.zeros((2, 0), dtype=int)

    decoder = decoders.custom.ILPDecoder(matrix)
    detailed = decoder.decode_errors_detailed(np.array([0, 0]))
    assert detailed.error.shape == (0,)
    assert not detailed.erasure
    assert detailed.diagnostics == {"ilp.status": "optimal", "ilp.objective_value": 0.0}

    # a boolean syndrome, whose dtype an erased error does not take
    with pytest.warns(UserWarning, match="could not be found"):
        detailed = decoder.decode_errors_detailed(np.array([False, True]))
    assert detailed.erasure
    assert detailed.diagnostics == {"ilp.status": "infeasible"}
    assert detailed.error.dtype == int


def test_ilp_decoder_syndrome_shape() -> None:
    """A syndrome without one entry per check is rejected, even by a decoder with an erasure bit."""
    decoder = decoders.custom.ILPDecoder(np.eye(2, dtype=int), add_erasure_bit=True)
    for syndrome in [[1], [1, 0, 0]]:
        with pytest.raises(ValueError, match="Expected a syndrome of shape"):
            decoder.decode(np.array(syndrome))


def test_ilp_decoder_solver_error() -> None:
    """A SolverError erases the syndrome with a warning where erasure can be reported."""
    import cvxpy

    matrix = np.array([[1, 1]])
    syndrome = np.array([True])

    decoder = decoders.custom.ILPDecoder(matrix, solver="NOT_A_SOLVER")
    with pytest.raises(cvxpy.error.SolverError):
        decoder.decode(syndrome)
    with pytest.warns(UserWarning, match="could not be found"):
        detailed = decoder.decode_errors_detailed(syndrome)
    assert detailed.erasure
    assert detailed.diagnostics == {"ilp.status": "solver_error"}
    assert detailed.error.dtype == int

    decoder = decoders.custom.ILPDecoder(matrix, add_erasure_bit=True, solver="NOT_A_SOLVER")
    with pytest.warns(UserWarning, match="could not be found"):
        assert np.array_equal(decoder.decode(syndrome), [0, 0, 1])


def test_ilp_decoder_solver_options() -> None:
    """Every solve gets all solver options, although scipy's MILP solver removes some of them."""
    import cvxpy

    solve = cvxpy.Problem.solve
    options_of_solves: list[dict[str, object]] = []

    def record_options_then_solve(problem: cvxpy.Problem, **kwargs: object) -> object:
        """Record the options of a solve, then solve."""
        scipy_options = cast(dict[str, object], kwargs["scipy_options"])
        assert scipy_options["node_limit"] is node_limit
        options_of_solves.append(dict(scipy_options))
        return solve(problem, **kwargs)

    class Limit(int):
        """An int whose copies are distinct objects, unlike those of an int."""

    # a limit that a copy would duplicate, since options such as a solver license environment must
    # be shared
    node_limit = Limit(100)
    options = {"node_limit": node_limit}
    decoder = decoders.custom.ILPDecoder(
        np.eye(2, dtype=int), solver="SCIPY", scipy_options=options
    )
    with unittest.mock.patch.object(cvxpy.Problem, "solve", record_options_then_solve):
        for _ in range(2):
            decoder.decode(np.array([1, 0]))
    assert options_of_solves == [options, options]

    # option containers are copied even when nested, as in cvxpy's solver_path option
    solver_path = [("SCIPY", {"scipy_options": {"node_limit": 1}})]
    copied_path = ilp._copy_containers(solver_path)
    assert copied_path == solver_path
    assert copied_path[0][1]["scipy_options"] is not solver_path[0][1]["scipy_options"]


def test_ilp_decoder_early_stop_with_solution() -> None:
    """A heavier error that reproduces the syndrome, from a solver stopped early, is not erased."""
    import cvxpy

    matrix = np.array([[1, 1, 0], [0, 1, 1]])
    syndrome = np.array([1, 1])
    decoder = decoders.custom.ILPDecoder(matrix)
    solve = cvxpy.Problem.solve

    def solve_then_stop_early(problem: cvxpy.Problem, **kwargs: object) -> object:
        """Solve, then report a heavier solution the way a solver stopped by a limit might."""
        result = solve(problem, **kwargs)
        decoder._variables.value = np.array([1.0, 0.0, 1.0])
        problem._status = cvxpy.USER_LIMIT
        return result

    with unittest.mock.patch.object(cvxpy.Problem, "solve", solve_then_stop_early):
        assert np.array_equal(decoder.decode(syndrome), [1, 0, 1])
        detailed = decoder.decode_errors_detailed(syndrome)
    assert not detailed.erasure
    assert detailed.diagnostics["ilp.status"] == "user_limit"


def test_ilp_decoder_near_integral_values() -> None:
    """A mixed integer solver's near-integral values are rounded, not truncated."""
    import cvxpy

    matrix = np.array([[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 0]])
    syndrome = np.array([1, 0, 1])
    decoder = decoders.custom.ILPDecoder(matrix)
    expected = decoder.decode(syndrome)

    solve = cvxpy.Problem.solve

    def solve_then_perturb(problem: cvxpy.Problem, **kwargs: object) -> object:
        """Solve, then report the solution the way a solver at its tolerance would."""
        result = solve(problem, **kwargs)
        decoder._variables.value = np.asarray(decoder._variables.value) - 4e-16
        return result

    with unittest.mock.patch.object(cvxpy.Problem, "solve", solve_then_perturb):
        assert np.array_equal(expected, decoder.decode(syndrome))

    field = galois.GF(3)
    decoder = decoders.custom.ILPDecoder(field([[1, 1], [0, 1]]), add_erasure_bit=True)
    decoded = decoder.decode(np.array([0, 1], dtype=bool))
    assert np.array_equal(decoded, [2, 1, 0])
    assert np.array_equal(field([[1, 1], [0, 1]]) @ field(decoded[:-1]), [0, 1])


def test_invalid_ilp() -> None:
    """ILP decoding rejects a field that is not prime."""
    matrix = np.ones((2, 2), dtype=int)
    syndrome = np.array([0, 1], dtype=int)
    with pytest.raises(ValueError, match="ILP decoding only supports prime number fields"):
        build_error_decoder(galois.GF(4)(matrix), decoder=decoders.ilp()).decode(syndrome)


def test_ilp_requires_cvxpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing cvxpy gets an install hint, but a module missing inside cvxpy is reported as is."""
    with (
        unittest.mock.patch.dict("sys.modules", {"cvxpy": None}),
        pytest.raises(ModuleNotFoundError, match=r"qldpc\[ilp\]"),
    ):
        decoders.custom.ILPDecoder(np.eye(2, dtype=int))
    nested_error = ModuleNotFoundError("No module named 'nested'", name="nested")
    fail_import(monkeypatch, "cvxpy", nested_error)
    with pytest.raises(ModuleNotFoundError, match="nested"):
        ilp._get_cvxpy()


def test_ilp_builder() -> None:
    """The ILP builder decodes matrices and detector error models with optional erasure."""
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int32)
    dem = decoders.DetectorErrorModelArrays.from_arrays(matrix, None, 0.1).to_dem()
    error = np.array([1, 0, 0])
    syndrome = matrix @ error % 2

    for pcm_or_dem in [matrix, dem]:
        decoder = _get_decoder_ilp(pcm_or_dem, add_erasure_bit=True)
        decoded = decoder.decode(syndrome)
        assert decoded.shape == (error.size + 1,)
        assert decoded[-1] == 0
        assert np.array_equal(matrix @ decoded[:-1] % 2, syndrome)

    field = galois.GF(3)
    matrix = -matrix.view(field)
    error = -error.view(field)
    decoder = decoders.custom.ILPDecoder(matrix)
    assert np.array_equal(error, decoder.decode(syndrome))
