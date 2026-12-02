# SPDX-License-Identifier: Apache-2.0

"""Integer-linear-program decoder."""

from __future__ import annotations

import types
import warnings
from typing import TYPE_CHECKING, TypeVar, cast

import galois
import numpy as np
import numpy.typing as npt
import scipy.sparse
import stim

from qldpc._utils import get_external_caller_stacklevel
from qldpc.math import IntegerArray

from ..common import _erasure_bit_support, _to_pcm, with_erasure_bits
from ..construction.specs import decoder_spec
from ..protocols import ErrorDecoder, ErrorDecodeResult

if TYPE_CHECKING:
    import cvxpy

_Value = TypeVar("_Value")


class ILPDecoder(ErrorDecoder):
    """Decoder based on solving an integer linear program (ILP).

    An integer program that is allowed to run to completion either finds an error that reproduces
    the syndrome, of minimum weight up to the optimality gap that the solver tolerates, or proves
    that no error reproduces it.  So an inferred error that does not reproduce the syndrome means
    that the solver stopped early, at a point it never proved feasible.

    A solver that stops early, or that tolerates a loose optimality gap, may also return an error
    that reproduces the syndrome but does not have minimum weight, and the decoder accepts such an
    error.  When the solver stops at a limit, such as the HiGHS options ``time_limit`` and
    ``mip_max_nodes``, cvxpy warns that the solution may be inaccurate, and
    ``decode_errors_detailed`` reports the solver status, such as ``user_limit``.  When it stops
    within a loose gap tolerance, set by the HiGHS options ``mip_rel_gap`` and ``mip_abs_gap``, the
    status is ``optimal`` and nothing warns.

    If initialized with ``add_erasure_bit=True``, this decoder appends a bit to all decoded errors:
    1 to erase a syndrome that the decoder cannot explain, and 0 otherwise.  Without that bit,
    ``decode`` cannot report such a syndrome, so it raises an error instead.
    ``decode_errors_detailed`` always reports it in its erasure flag.

    A syndrome goes unexplained in three cases:

    - The inferred error does not reproduce it.
    - The program reports no solution.  When the decoder erases such a syndrome, it warns, since a
      program reports no solution both when it proves that no error reproduces the syndrome and
      when it fails.
    - cvxpy raises a ``SolverError``.  It does so for a solver that is not installed or cannot solve
      integer programs.  Some solvers, such as scipy's, also make cvxpy raise one when they fail,
      even on reaching a limit.  ``decode_errors_detailed``, and ``decode`` with an erasure bit,
      then warn and erase the syndrome, while ``decode`` without one lets the ``SolverError``
      propagate.  So with a solver that is not installed or cannot solve integer programs,
      ``decode_errors_detailed`` and ``decode`` with an erasure bit erase every syndrome that the
      decoder passes to the solver.

    All remaining keyword arguments are passed to `cvxpy.Problem.solve`, with fresh copies of any
    dicts, lists, and tuples among them for each solve, since some solvers modify their options.
    """

    def __init__(
        self, matrix: IntegerArray, *, add_erasure_bit: bool = False, **decoder_args: object
    ) -> None:
        cvxpy = _get_cvxpy()

        self.has_erasure_bit = add_erasure_bit

        self.modulus = type(matrix).order if isinstance(matrix, galois.FieldArray) else 2
        if not galois.is_prime(self.modulus):
            raise ValueError("ILP decoding only supports prime number fields")

        if isinstance(matrix, galois.FieldArray):
            matrix = matrix.view(np.ndarray)
        elif isinstance(matrix, scipy.sparse.spmatrix):
            matrix = matrix.todense()

        self.matrix = np.asarray(matrix, dtype=int) % self.modulus
        _num_checks, num_variables = self.matrix.shape
        self._decoder_args = decoder_args

        # set up the program's variables and objective
        self._variable_constraints = []
        # a matrix without columns needs no variables, since _solve handles it without cvxpy, and
        # some releases of cvxpy reject empty variables
        if not num_variables:
            return
        if self.modulus == 2:
            self._variables = cvxpy.Variable(num_variables, boolean=True)
            self._objective = cvxpy.Minimize(cvxpy.norm(self._variables, 1))
        else:
            self._variables = cvxpy.Variable(num_variables, integer=True)
            nonzero_variable_flags = cvxpy.Variable(num_variables, boolean=True)
            self._variable_constraints += [var >= 0 for var in iter(self._variables)]
            self._variable_constraints += [var <= self.modulus - 1 for var in iter(self._variables)]
            self._variable_constraints += [self.modulus * nonzero_variable_flags >= self._variables]
            self._objective = cvxpy.Minimize(cvxpy.norm(nonzero_variable_flags, 1))

    def decode_errors(self, syndrome: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
        """Decode an error syndrome and return an inferred error."""
        error, erased, _, _ = self._solve(syndrome, self.has_erasure_bit)
        return with_erasure_bits(error, erased) if self.has_erasure_bit else error

    def decode_errors_detailed(self, syndrome: npt.NDArray[np.int_]) -> ErrorDecodeResult:
        """Decode one syndrome and report the solver status and objective value.

        The erasure flag is set if the inferred error does not reproduce the syndrome, or (with a
        warning) if the solver reports no solution or cvxpy raises a ``SolverError``.
        """
        error, erased, status, objective_value = self._solve(syndrome, signal_erasure=True)
        if self.has_erasure_bit:
            error = with_erasure_bits(error, erased)
        diagnostics: dict[str, object] = {"ilp.status": status}
        if isinstance(objective_value, float) and np.isfinite(objective_value):
            diagnostics["ilp.objective_value"] = objective_value
        return ErrorDecodeResult(error, erased, diagnostics)

    def _cvxpy_constraints_for_syndrome(
        self, syndrome: npt.NDArray[np.int_]
    ) -> list[cvxpy.Constraint]:
        """Build cvxpy constraints of the form ``matrix @ variables == syndrome (mod q)``.

        This method relaxes each constraint of the form ``expression = val mod q`` to
        ``expression = val + q t``, where t is a nonnegative integer built out of boolean variables
        {b_j} as ``t = sum_j 2^j b_j``.

        Since the variables are nonnegative and val is reduced mod q, ``expression - val`` is a
        nonnegative multiple of q, so t is nonnegative, and it is bounded above by the largest value
        that ``expression`` can take, less val, in units of q.  Enough bits to reach that bound
        reach every value below it too, since a binary expansion represents every integer in range.
        """
        import cvxpy

        syndrome = np.asarray(syndrome, dtype=int) % self.modulus

        constraints = []
        for check, syndrome_bit in zip(self.matrix, syndrome):
            max_offset = int(sum(check) * (self.modulus - 1) - syndrome_bit)

            num_bits = (max_offset // self.modulus).bit_length() if max_offset > 0 else 0
            if not num_bits:
                zero_mod_q: int | cvxpy.Expression = 0
            else:
                slack_bits = cvxpy.Variable(num_bits, boolean=True)
                zero_mod_q = [self.modulus * 2**jj for jj in range(num_bits)] @ slack_bits

            constraint = check @ self._variables == syndrome_bit + zero_mod_q
            constraints.append(constraint)

        return constraints

    def _solve(
        self, syndrome: npt.NDArray[np.int_], signal_erasure: bool
    ) -> tuple[npt.NDArray[np.int_], bool, str, object]:
        """Solve the integer linear program.

        Return its error, erasure flag, solver status, and objective value.  If not signaling
        erasure, raise an error instead of returning an erased result.
        """
        import cvxpy

        # a syndrome without one entry per check would otherwise be erased, or rejected with a
        # message about the solver's result rather than the syndrome's shape
        if np.shape(syndrome) != (self.matrix.shape[0],):
            raise ValueError(
                f"Expected a syndrome of shape ({self.matrix.shape[0]},), but got"
                f" {np.shape(syndrome)}"
            )

        syndrome_mod_q = np.asarray(syndrome, dtype=int) % self.modulus

        # solve the program with cvxpy, except for a matrix without columns: that program has no
        # variables, and cvxpy cannot handle it
        if self.matrix.shape[1]:
            constraints = self._variable_constraints + self._cvxpy_constraints_for_syndrome(
                syndrome
            )
            problem = cvxpy.Problem(self._objective, constraints)
            try:
                objective_value = problem.solve(**_copy_containers(self._decoder_args))
            except cvxpy.error.SolverError as solver_error:
                # a solver error leaves no solution, so erase the syndrome if signaling erasure, and
                # otherwise re-raise the error
                if not signal_erasure:
                    raise
                warnings.warn(
                    "Optimal solution to integer linear program could not be found!"
                    f"\nSolver error: {solver_error}",
                    stacklevel=get_external_caller_stacklevel(),
                )
                return np.zeros(self.matrix.shape[1], dtype=int), True, cvxpy.SOLVER_ERROR, None
            status, solution = str(problem.status), self._variables.value
        else:
            # the only candidate error is empty, which reproduces only a trivial syndrome
            if np.any(syndrome_mod_q):
                objective_value, status, solution = np.inf, cvxpy.INFEASIBLE, None
            else:
                objective_value, status, solution = 0.0, cvxpy.OPTIMAL, np.zeros(0)

        if (
            not isinstance(objective_value, float)
            or not np.isfinite(objective_value)
            or solution is None
        ):
            message = (
                "Optimal solution to integer linear program could not be found!"
                f"\nSolver output: {objective_value}"
            )
            if not signal_erasure:
                raise ValueError(message)
            warnings.warn(message, stacklevel=get_external_caller_stacklevel())
            return np.zeros(self.matrix.shape[1], dtype=int), True, status, objective_value

        error = (np.rint(solution) % self.modulus).astype(int)

        reproduces_syndrome = np.array_equal(self.matrix @ error % self.modulus, syndrome_mod_q)
        if not signal_erasure and not reproduces_syndrome:
            raise ValueError(
                "Integer linear program returned an error that does not reproduce the syndrome!"
                f"\nSolver status: {status}"
            )
        return error, not reproduces_syndrome, status, objective_value


@_erasure_bit_support("ILP", supported=True)
def _get_decoder_ilp(
    pcm_or_dem: IntegerArray | stim.DetectorErrorModel,
    *,
    add_erasure_bit: bool = False,
    **decoder_args: object,
) -> ILPDecoder:
    """Build an ILP decoder; see ``decoders.ilp`` for its options."""
    return ILPDecoder(_to_pcm(pcm_or_dem), add_erasure_bit=add_erasure_bit, **decoder_args)


ilp = decoder_spec(
    "ilp",
    _get_decoder_ilp,
    signature_source=ILPDecoder,
    doc="""Configure integer-linear-program (ILP) decoding.

Args:
    add_erasure_bit: Append to each decoded error a flag that is set when the solver cannot find
        an error reproducing the syndrome, including when cvxpy raises a ``SolverError``, as it
        does for a solver that is not installed.  Without the flag, ``decode`` raises an error for
        such a syndrome.
    **decoder_args: Options passed to ``cvxpy.Problem.solve``, such as a solver and its limits.  A
        solver stopped early by a limit, or one that tolerates a loose optimality gap, may return
        an error that reproduces the syndrome but does not have minimum weight, which the decoder
        accepts, as :class:`~qldpc.decoders.custom.ilp.ILPDecoder` describes.

Returns:
    A decoder specification.  ``build(pcm_or_dem)`` returns an
    :class:`~qldpc.decoders.custom.ilp.ILPDecoder` over a prime field; a DEM is decoded through
    its dense detector-flip matrix.
""",
)


def _get_cvxpy() -> types.ModuleType:
    """Import the optional cvxpy package or raise an actionable error."""
    try:
        import cvxpy
    except ModuleNotFoundError as error:
        if error.name != "cvxpy":
            raise
        raise ModuleNotFoundError(
            "The ILP decoder requires the optional 'cvxpy' package.  Install it with"
            " `pip install 'qldpc[ilp]'`"
        ) from error
    return cvxpy


def _copy_containers(value: _Value) -> _Value:
    """Copy the dicts, lists, and tuples in a nested value, sharing every other object.

    Solvers may modify the option dicts that they are given, but other options, such as a solver
    license environment, may not support copying.
    """
    if isinstance(value, dict):
        return cast(_Value, {key: _copy_containers(item) for key, item in value.items()})
    if isinstance(value, list):
        return cast(_Value, [_copy_containers(item) for item in value])
    if isinstance(value, tuple):
        return cast(_Value, tuple(_copy_containers(item) for item in value))
    return value
