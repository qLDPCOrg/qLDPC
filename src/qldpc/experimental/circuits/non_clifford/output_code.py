# SPDX-License-Identifier: Apache-2.0

"""The code of the noiseless output of a Clifford+T circuit whose end-frame axes commute.

The rewritten circuit of a ``CircuitErrorPropagationTable``, which ``circuit_error_propagation``
defines, has the noiseless unitary ``U = W D``.  Here ``D`` is its Clifford skeleton, and
``W = R_{π/4}(a_{m-1}) ··· R_{π/4}(a_0)`` applies the π/4 rotations about the end-frame axes ``a_l``
of its ``m`` T gates, which ``circuit_error_propagation`` writes ``a'_l``.  Rotations are
``R_θ(P) = exp(-iθP/2)``.  The noiseless output is the state ``|Ψ> = W|s>`` of all ``n`` qubits of
the rewritten circuit, where the skeleton state ``|s> = D|0>`` has the ``n`` independent skeleton
stabilizers ``S_i = D Z_i D†``, with signs.  The *data qubits* are the qubits whose state, the
*prepared state*, is the result of the circuit; the other qubits must be in ``Z`` eigenstates.  By
default, the data qubits are the qubits of the rewritten circuit that are neither measured at its
end nor discarded.  If the end-frame axes commute, ``get_output_code`` finds the following from the
propagation table alone, with linear algebra over GF(2) on Pauli strings and no state vector:

* the Pauli stabilizer group of ``|Ψ>``, with signs;
* the detectors, signed by their noiseless values, and the ``Z`` eigenvalue of each qubit outside
  the data qubits, after checking that all of them are deterministic;
* the stabilizer group of the prepared state on the data qubits, with signs, and a logical basis of
  its code.

It does not identify which logical state the prepared state is: ``|Ψ>`` is described only as
``W|s>``, by the skeleton stabilizers and the signed end-frame axes.  The cost is polynomial in the
numbers of qubits and π/4 rotations.

**Construction.**  Write ``A(P)`` for the set of end-frame axes that anticommute with a Pauli string
``P``, ``a_M = ∏_{l ∈ M} a_l`` for a set ``M`` of end-frame axes, and
``R_N = ∏_{l ∈ N} R_{π/2}(a_l)``.  Sets of axes are identified with their indicator vectors over
GF(2), so that they have sums ``⊕``, spans, and inner products.  The axes commute, so
``W† P W = P R_{A(P)}``, and ``P`` stabilizes ``|Ψ>`` up to sign if and only if ``R_N|s> ∝ P|s>``
for ``N = A(P)``.

1. Products of skeleton stabilizers that commute with every axis commute with ``W``, so they
   stabilize ``|Ψ>`` with their signs on ``|s>``.
2. Since ``P|s>`` has the stabilizers ``S_i`` up to signs, ``R_N|s> ∝ P|s>`` requires ``R_N|s>`` to
   have them up to signs too.  Let ``C_li = 1`` if ``a_l`` anticommutes with ``S_i``, and
   ``C_li = 0`` otherwise, so that column ``i`` of ``C`` is ``A(S_i)``.  Conjugation by ``R_N`` maps
   ``S_i`` to ``i^{|h_i|} S_i a_{h_i}``, where ``h_i = N ∩ A(S_i)``.  So ``R_N|s>`` has the
   stabilizers of ``|s>`` up to signs if and only if every ``a_{h_i}`` commutes with every ``S_j``,
   which is the linear condition ``Σ_l N_l C_li C_lj = 0`` over GF(2) for all ``i`` and ``j``.  For
   ``i = j``, it says that every ``|h_i|`` is even.
3. The products ``a_M`` that commute with every ``S_i`` are stabilizers of ``|s>`` up to sign; their
   sets ``M`` form a subspace ``K``.
   Since the axes commute and square to the identity, ``a_M a_{M'} = a_{M ⊕ M'}``, so these signs
   are multiplicative in ``M``, and they are ``∏_{l ∈ M} χ_l`` for some choice of signs
   ``χ_l = ±1`` of the axes, which is found by solving a linear system.  Under the condition of
   step 2, each ``a_{h_i}`` is such a product, with sign ``∏_{l ∈ h_i} χ_l`` on ``|s>``, so the sign
   of ``S_i`` on ``R_N|s>`` is ``(-1)^{|h_i|/2} ∏_{l ∈ h_i} χ_l``.  The sign of ``S_i`` on ``P|s>``
   is -1 exactly if ``P`` anticommutes with ``S_i``, so ``P|s> ∝ R_N|s>`` if and only if ``P``
   anticommutes with exactly the ``S_i`` of sign -1 on ``R_N|s>``.  Let ``P_N`` be a Pauli string
   with those commutation bits, so that ``P_N|s> ∝ R_N|s>``.  Each product ``a_M`` that stabilizes
   ``|s>`` up to sign commutes with ``R_N``, so it has the same sign on ``P_N|s>`` as on ``|s>``,
   and commutes with ``P_N``.  So ``A(P_N)`` is orthogonal to every such ``M``, which puts it in the
   span of the ``A(S_i)``.  The Pauli strings with the commutation bits of ``P_N`` are the ``P_N g``
   for products ``g`` of skeleton stabilizers, whose sets ``A(g)`` make up that span, and
   ``A(P_N g) = N`` if and only if ``A(g) = N ⊕ A(P_N)``.  Since ``A(P_N)`` lies in the span, such a
   ``g`` exists if and only if ``N`` lies in the span too.  So the sets ``A(P)`` of the stabilizers
   ``P`` of ``|Ψ>`` are the sets ``N`` that satisfy the condition of step 2 and lie in the span of
   the ``A(S_i)``.
4. For such a ``P``, ``W† P W |s> = P R_N |s> = λ|s>`` for a sign ``λ = ±1``, and ``λ P``
   stabilizes ``|Ψ>``.  Since ``<s|P R_N|s> ≠ 0`` and ``R_N`` is a linear combination of the
   ``a_M`` with ``M ⊆ N``, there are sets ``M`` for which ``P a_M`` commutes with every ``S_i``;
   take any of them, not necessarily a subset of ``N``.  Write ``P a_M = ν O``, where ``ν`` is a
   phase and ``O`` is a Hermitian Pauli string that stabilizes ``|s>`` up to a sign ``e``.  The sign
   is ``λ = ν e ∏_{l ∈ M} χ_l ∏_{l ∈ N} exp(-iπχ_l/4)``, computed exactly, in powers of
   ``exp(iπ/4)``.
   To see this, expand ``R_N = ∏_{l ∈ N} (1 - i a_l)/√2`` into terms ``a_{M'}`` with ``M' ⊆ N``,
   and group them by the coset of ``M'`` modulo ``K``.  The terms of a coset map ``|s>`` to
   multiples of one state, and these states are orthogonal for distinct cosets, so
   ``P R_N|s> = λ|s>`` implies that the terms of every coset other than that of ``M`` together
   annihilate ``|s>``, and that the terms of the coset of ``M`` map ``|s>`` to
   ``λ ν^{-1} e a_M|s>``.  On the coset of a set ``M_c``, ``a_{M'}|s> = χ_{M'} χ_{M_c} a_{M_c}|s>``
   with ``χ_{M'} = ∏_{l ∈ M'} χ_l``, so replacing each ``a_l`` by ``χ_l`` turns the sum of the terms
   of the coset into ``χ_{M_c}`` times their coefficient on ``a_{M_c}|s>``: 0 for every coset other
   than that of ``M``, and ``λ ν^{-1} e χ_M`` for the coset of ``M``.  Since
   ``(1 - iχ_l)/√2 = exp(-iπχ_l/4)``, the formula follows.  The products of step 1, with one such
   ``λ P`` for each set ``N`` of a basis of the sets ``N`` found in step 3, generate the stabilizer
   group of ``|Ψ>``.
5. The detectors and the ``Z`` operators of the qubits outside the data qubits are decomposed into
   the signed generators of steps 1 to 4.  If neither one of them nor its negative is in the
   stabilizer group of ``|Ψ>``, an error is raised.  Otherwise those ``Z`` operators are in the
   stabilizer group up to sign, so each generator commutes with them and acts on those qubits only
   as ``I`` or ``Z``.  Multiplying it by the signed ``Z`` operators of the qubits on which it acts
   as ``Z`` leaves a Pauli string on the data qubits.  These Pauli strings generate the stabilizer
   group of the code on the data qubits, and ``QuditCode.get_logical_ops`` gives a logical basis of
   that code.
"""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import stim

from qldpc._binary import (
    get_independent_rows,
    get_kernel,
    multiply_binary,
    row_reduce_binary,
)
from qldpc._compilation import always_compiled
from qldpc.codes import QuditCode
from qldpc.experimental.objects import _packed_paulis as packed

from .circuit_error_propagation import (
    CircuitErrorPropagationTable,
    _get_measured_qubits,
    _get_z_supports,
)

####################################################################################################
# the code of the output


@dataclasses.dataclass(frozen=True, eq=False)
class OutputCode:
    """The code of the noiseless output ``|Ψ> = W|s>`` of a circuit whose end-frame axes commute.

    The notation is that of the module docstring.  The output is a state of all ``n`` qubits of the
    rewritten circuit of a propagation table, before its terminal measurements.  It is the product
    of the prepared state on the data qubits and ``Z`` eigenstates on the other qubits.

    The prepared state lies in the code space of the stabilizer code of its Pauli stabilizer group,
    which has ``k`` logical qubits; ``k`` is 0 exactly if the prepared state is a stabilizer state.
    Pauli strings on the data qubits act on ``len(data_qubits)`` qubits, of which qubit ``i`` is
    ``data_qubits[i]``.

    The logical operators are those that ``QuditCode.get_logical_ops`` returns for
    ``QuditCode(stabilizers)``, in the order that it returns them, with sign +1.  They need not have
    minimum weight in their logical classes.  The logical Z operators are pure Z, and the logical X
    operators may have Z support too.

    The Pauli strings are mutable stim objects, which must not be modified.

    Attributes:
        data_qubits: The data qubits, in the order of the Pauli strings on them.
        stabilizers: Independent generators of the stabilizer group of the prepared state, with
            their signs.  If that group is generated by pure-X and pure-Z Pauli strings, each of
            these generators is pure X or pure Z, and the pure-X ones come first.
        logical_xs: The logical X operators of the logical qubits, on the data qubits.
        logical_zs: The logical Z operators of the logical qubits, on the data qubits.  Each
            ``logical_zs[j]`` anticommutes with ``logical_xs[j]`` and commutes with every other
            logical operator, and the logical X operators commute with each other.
        detectors: The detectors, each the product of ``Z`` on the qubits of its measurement
            records, as Pauli strings on all qubits, with sign ``(-1)^v``, where ``v`` is the
            noiseless parity of the detector.  A detector fires when its parity differs from ``v``.
        other_signs: The eigenvalue ``±1`` of ``Z_q`` on ``|Ψ>`` for each qubit ``q`` of
            ``other_qubits``, in that order.
        output_stabilizers: Independent generators of the Pauli stabilizer group of ``|Ψ>``, with
            their signs, as Pauli strings on all qubits.  There are ``n - k`` of them.
        skeleton_stabilizers: The stabilizers ``S_i`` of the skeleton state ``|s>``, with signs.
        end_frame_t_axes: The end-frame axes ``a_l`` of the π/4 rotations of ``W``, with signs, so
            that the output is ``|Ψ> = W|s>``.
    """

    data_qubits: tuple[int, ...]
    stabilizers: tuple[stim.PauliString, ...]
    logical_xs: tuple[stim.PauliString, ...]
    logical_zs: tuple[stim.PauliString, ...]
    detectors: tuple[stim.PauliString, ...]
    other_signs: tuple[int, ...]
    output_stabilizers: tuple[stim.PauliString, ...]
    skeleton_stabilizers: tuple[stim.PauliString, ...]
    end_frame_t_axes: tuple[stim.PauliString, ...]

    @property
    def num_qubits(self) -> int:
        """The number ``n`` of qubits of the rewritten circuit."""
        return len(self.skeleton_stabilizers)

    @property
    def num_logical_qubits(self) -> int:
        """The number ``k`` of logical qubits."""
        return len(self.logical_xs)

    @property
    def other_qubits(self) -> tuple[int, ...]:
        """The qubits outside the data qubits, in increasing order."""
        data = set(self.data_qubits)
        return tuple(qubit for qubit in range(self.num_qubits) if qubit not in data)


def get_output_code(
    table: CircuitErrorPropagationTable, data_qubits: Sequence[int] | None = None
) -> OutputCode:
    """Find the code of the noiseless output of a circuit whose end-frame axes commute.

    The construction is described in the module docstring.

    Args:
        table: The propagation table of the circuit.
        data_qubits: The qubits that hold the prepared state; qubit ``i`` of the Pauli strings on
            the data qubits is ``data_qubits[i]``.  Every other qubit must be in a ``Z`` eigenstate.
            Default: the qubits of the rewritten circuit that are neither measured at its end nor
            discarded, in increasing order.

    Returns:
        The code of the output, with its detectors and its stabilizer group.

    Raises:
        NoncommutingAxesError: If two end-frame axes anticommute.
        NondeterministicDetectorError: If a detector is not deterministic without noise.
        NondeterministicQubitError: If a qubit outside the data qubits is not in a ``Z``
            eigenstate in the noiseless output.
        TypeError: If a data qubit is not an integer.
        ValueError: If the data qubits are not distinct qubits of the rewritten circuit.
    """
    num_qubits = len(table.skeleton_stabilizers)
    num_axes = table.num_t_gates

    # the end-frame axes must commute
    axis_commutation = table.t_gate_bits[:, :num_axes]
    if axis_commutation.any():
        first, second = (int(index) for index in np.argwhere(np.triu(axis_commutation))[0])
        raise NoncommutingAxesError(
            f"The end-frame axes of T gates {first} and {second}, in the order of the propagation"
            " table, anticommute; the code of the output is only supported for circuits whose"
            " end-frame axes commute"
        )

    # the data qubits, and the qubits outside them
    measured, detector_qubits, _ = _get_measured_qubits(table.circuit)
    if data_qubits is None:
        excluded = measured | set(table.discarded_qubits)
        data = [qubit for qubit in range(num_qubits) if qubit not in excluded]
    else:
        data = [operator.index(qubit) for qubit in data_qubits]
        if len(set(data)) != len(data) or not all(0 <= qubit < num_qubits for qubit in data):
            raise ValueError(
                f"The data qubits must be distinct qubits of the {num_qubits}-qubit rewritten"
                f" circuit, not {data}"
            )
    data_set = set(data)
    others = [qubit for qubit in range(num_qubits) if qubit not in data_set]

    # the stabilizer group of the output, which decomposes Pauli strings into its generators
    skeleton_stabilizers, axes = table.skeleton_stabilizers, table.end_frame_t_axes
    generators, generator_phases = _get_output_stabilizers(skeleton_stabilizers, axes, num_qubits)
    output_group = _PauliGroup(generators, generator_phases, num_qubits)

    # the detectors and Z of the qubits outside the data qubits, which must be deterministic
    detector_words = _get_z_products(detector_qubits, num_qubits)
    detector_signs = output_group.get_signs(
        detector_words, np.zeros(len(detector_words), dtype=np.int64)
    )
    undetermined = np.flatnonzero(detector_signs == 0)
    if len(undetermined):
        raise NondeterministicDetectorError(
            f"Detector {undetermined[0]} is not deterministic in the noiseless circuit: neither it"
            " nor its negative stabilizes the output"
        )
    other_words = _get_z_products([[qubit] for qubit in others], num_qubits)
    other_signs = output_group.get_signs(other_words, np.zeros(len(others), dtype=np.int64))
    undetermined = np.flatnonzero(other_signs == 0)
    if len(undetermined):
        raise NondeterministicQubitError(
            f"Qubit {others[undetermined[0]]} is not a data qubit, but its Z value is not"
            " deterministic in the noiseless output: the qubits outside the data qubits must be in"
            " Z eigenstates (pass data_qubits to include it in the data qubits)"
        )

    # the code on the data qubits, and a logical basis
    code_bits, code_phases = _get_data_code(generators, generator_phases, data, others, other_signs)
    num_data = len(data)
    num_logical = num_data - len(code_bits)
    logical_ops = np.asarray(QuditCode(code_bits).get_logical_ops(), dtype=np.uint8)
    # phases as in _packed_paulis: a Pauli string with sign +1 has phase |x ∧ z|, its number of Y
    # letters
    logical_phases = (logical_ops[:, :num_data] & logical_ops[:, num_data:]).sum(1) % 4
    logical_phases = logical_phases.astype(np.int64)

    def to_data_strings(
        bits: npt.NDArray[np.uint8], phases: npt.NDArray[np.int64]
    ) -> tuple[stim.PauliString, ...]:
        words = packed.pack(bits[:, :num_data], bits[:, num_data:])
        return packed.to_stim_strings(words, phases, num_data)

    return OutputCode(
        data_qubits=tuple(data),
        stabilizers=to_data_strings(code_bits, code_phases),
        logical_xs=to_data_strings(logical_ops[:num_logical], logical_phases[:num_logical]),
        logical_zs=to_data_strings(logical_ops[num_logical:], logical_phases[num_logical:]),
        detectors=packed.to_stim_strings(detector_words, 1 - detector_signs, num_qubits),
        other_signs=tuple(int(sign) for sign in other_signs),
        output_stabilizers=packed.to_stim_strings(generators, generator_phases, num_qubits),
        skeleton_stabilizers=tuple(skeleton_stabilizers),
        end_frame_t_axes=tuple(axes),
    )


class OutputCodeError(ValueError):
    """``get_output_code`` cannot find the code of the output of the circuit.

    Either the circuit is not supported, or its noiseless output does not meet the requirements of
    ``get_output_code``.
    """


class NoncommutingAxesError(OutputCodeError):
    """Two end-frame axes of the circuit anticommute."""


class NondeterministicDetectorError(OutputCodeError):
    """A detector of the circuit is not deterministic without noise."""


class NondeterministicQubitError(OutputCodeError):
    """A qubit outside the data qubits is not in a ``Z`` eigenstate in the noiseless output."""


def _get_z_products(
    qubit_lists: Sequence[Sequence[int]], num_qubits: int
) -> npt.NDArray[np.uint64]:
    """The words of the products of ``Z`` on lists of qubits, in which a repeated qubit cancels."""
    zs = _get_z_supports(qubit_lists, num_qubits)
    return packed.pack(np.zeros_like(zs), zs)


def _unpack(words: npt.NDArray[np.uint64], num_qubits: int) -> npt.NDArray[np.uint8]:
    """The X bits followed by the Z bits of packed Pauli strings, one row per string."""
    xs, zs = packed.unpack(words, num_qubits)
    return np.concatenate([xs, zs], axis=1).astype(np.uint8)


def _multiply(first: npt.ArrayLike, second: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """The integer product of two matrices of integers."""
    return np.asarray(first, dtype=np.int64) @ np.asarray(second, dtype=np.int64)


def _solve(
    rows: npt.NDArray[np.uint8], targets: npt.NDArray[np.uint8]
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    """Combinations ``c`` of rows with ``c @ rows = t`` over GF(2), for targets ``t``.

    The rows need not be independent.  Returns the combinations, one per target, and whether each
    target is in the row space; the combination of a target outside the row space is meaningless.
    """
    identity = np.eye(len(rows), dtype=np.uint8)
    reduced, tags, pivots = row_reduce_binary(rows, identity)
    assert tags is not None
    rank = len(pivots)
    coefficients = targets[:, pivots]
    solved = np.all(multiply_binary(coefficients, reduced[:rank]) == targets, axis=1)
    return multiply_binary(coefficients, tags[:rank]), solved


def _get_output_stabilizers(
    skeleton_stabilizers: Sequence[stim.PauliString],
    axes: Sequence[stim.PauliString],
    num_qubits: int,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.int64]]:
    """Signed generators of the stabilizer group of ``|Ψ>``.

    They are found by steps 1 to 4 of the module docstring.
    """
    words, phases = packed.from_stim_strings(skeleton_stabilizers, num_qubits)
    axis_words, axis_phases = packed.from_stim_strings(axes, num_qubits)
    skeleton = _PauliGroup(words, phases, num_qubits)
    num_axes = len(axes)
    commutation = _get_anticommutation(axis_words, words)  # C_li, shape (axes, stabilizers)

    # step 1: products of skeleton stabilizers that commute with every axis
    kept = get_kernel(commutation)
    kept_words, kept_phases = _multiply_selected(words, phases, kept)

    # step 3 (signs): signs χ_l of the axes
    flipped = _get_flipped_axes(axis_words, axis_phases, commutation, skeleton)

    # step 2: the sets N of axes for which R_N|s> has the stabilizers of |s> up to signs; the
    # condition is bilinear in the columns of C, so imposing it on pairs of basis columns suffices
    _, _, basis_columns = row_reduce_binary(commutation)
    basis = commutation[:, basis_columns]
    conditions = np.zeros((0, num_axes), dtype=np.uint8)
    for first in range(len(basis_columns)):  # conditions (first, second) with first <= second
        conditions = np.concatenate([conditions, (basis[:, first, None] & basis[:, first:]).T])
        if len(conditions) > 2 * num_axes:  # keep only a basis, which bounds the memory
            conditions = get_independent_rows(conditions)
    candidates = get_kernel(conditions)

    # step 3 (sets): the sets N of step 2 in the span of the A(S_i), which are the columns of C
    combinations = get_kernel(np.concatenate([candidates, commutation.T]).T)
    selections = combinations[:, : len(candidates)]
    _, _, independent = row_reduce_binary(selections.T)
    realized = multiply_binary(selections[independent], candidates)

    # step 3 (strings): P = P_N g, where P_N anticommutes with exactly the S_i of sign -1 on R_N|s>,
    # and A(g) = N ⊕ A(P_N); the commutation bit of a Pauli string p with S_i is p · c(S_i), where
    # c(S_i) is the symplectic conjugate of S_i, which over GF(2) swaps its X and Z bits
    bits = _unpack(words, num_qubits)
    duals = np.concatenate([bits[:, num_qubits:], bits[:, :num_qubits]], axis=1)
    sign_bits = _get_sign_bits(realized, commutation, flipped)
    p_n_bits, solved = _solve(duals.T, sign_bits)
    assert np.all(solved)
    p_n_words = packed.pack(p_n_bits[:, :num_qubits], p_n_bits[:, num_qubits:])
    shifts = realized ^ _get_anticommutation(p_n_words, axis_words)
    factors, _ = _solve(commutation.T, shifts)
    factor_words, _ = _multiply_selected(words, phases, factors)
    extra_words = p_n_words ^ factor_words
    assert np.array_equal(_get_anticommutation(extra_words, axis_words), realized)

    # step 4: the signs λ = ν e ∏_{l ∈ M} χ_l ∏_{l ∈ N} exp(-iπχ_l/4) of the new generators, from
    # P a_M = ν O, as powers of exp(iπ/4)
    extra_phases = np.array([packed.count_y(row) for row in extra_words], dtype=np.int64) % 4
    axis_sets, solved = _solve(commutation, _get_anticommutation(extra_words, words))
    assert np.all(solved)
    axis_products, axis_product_phases = _multiply_selected(axis_words, axis_phases, axis_sets)
    proxy_words = axis_products.copy()  # P a_M, with P on the left
    proxy_phases = _multiply_rows(proxy_words, axis_product_phases, extra_words, extra_phases)
    hermitian_phases = np.array([packed.count_y(row) for row in proxy_words], dtype=np.int64) % 4
    proxy_signs = skeleton.get_signs(proxy_words, hermitian_phases)
    sizes = realized.astype(np.int64).sum(1)
    # the last two terms give ∏_{l ∈ N} exp(-iπχ_l/4), since
    # Σ_{l ∈ N} χ_l = |N| - 2 |N ∩ {χ_l = -1}|
    exponents = (
        2 * (proxy_phases - hermitian_phases)  # ν
        + 2 * (1 - proxy_signs)  # e
        + 4 * multiply_binary(axis_sets, flipped[:, None])[:, 0]  # ∏_{l ∈ M} χ_l
        - sizes
        + 2 * _multiply(realized, flipped[:, None])[:, 0]
    ) % 8
    assert np.all(exponents % 4 == 0)  # λ = ±1
    extra_phases = (extra_phases + exponents // 2) % 4
    return np.concatenate([kept_words, extra_words]), np.concatenate([kept_phases, extra_phases])


def _get_flipped_axes(
    axis_words: npt.NDArray[np.uint64],
    axis_phases: npt.NDArray[np.int64],
    commutation: npt.NDArray[np.uint8],
    skeleton: _PauliGroup,
) -> npt.NDArray[np.uint8]:
    """The signs ``χ_l`` of step 3, as bits that are 1 for the axes with ``χ_l = -1``.

    ``commutation`` is the matrix ``C`` of step 2.
    """
    products = get_kernel(commutation.T)
    product_words, product_phases = _multiply_selected(axis_words, axis_phases, products)
    negative = (skeleton.get_signs(product_words, product_phases) < 0).astype(np.uint8)
    (flipped,), solved = _solve(products.T, negative[None])
    assert solved[0]
    return flipped


def _get_sign_bits(
    sets: npt.NDArray[np.uint8], commutation: npt.NDArray[np.uint8], flipped: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """For each set ``N``, bits that mark the ``S_i`` of sign -1 on ``R_N|s>``, by step 3.

    The sign is ``(-1)^{|h_i|/2} ∏_{l ∈ h_i} χ_l`` with ``h_i = N ∩ A(S_i)``, and ``flipped`` marks
    the axes with ``χ_l = -1``.
    """
    sizes = _multiply(sets, commutation)
    assert np.all(sizes % 2 == 0)
    flips = _multiply(sets & flipped, commutation)
    return ((sizes % 4 == 2) ^ (flips % 2 == 1)).astype(np.uint8)


def _get_data_code(
    generators: npt.NDArray[np.uint64],
    phases: npt.NDArray[np.int64],
    data: list[int],
    others: list[int],
    other_signs: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int64]]:
    """The bits and phases of independent generators of the code on the data qubits, by step 5.

    The lists ``data`` and ``others`` partition the qubits, and ``other_signs[i]`` is the eigenvalue
    of ``Z`` on qubit ``others[i]``.  If the stabilizer group of the code is generated by pure-X and
    pure-Z Pauli strings, each returned generator is pure X or pure Z, and the pure-X ones come
    first.
    """
    num_data, num_qubits = len(data), len(data) + len(others)

    # clear the Z support of the generators on the qubits outside the data qubits: they have no X
    # support there, so multiplying by Z_q with sign s adds 1 - s to the phase, as in
    # _packed_paulis, and clears a Z bit, which restricting to the data qubits drops; then keep
    # independent generators on the data qubits
    bits = _unpack(generators, num_qubits)
    assert not bits[:, others].any()
    clearing = bits[:, num_qubits:][:, others].astype(np.int64)
    phases = (phases + clearing @ (1 - other_signs)) % 4
    columns = [*data, *(num_qubits + qubit for qubit in data)]
    _, _, independent = row_reduce_binary(bits[:, columns].T)
    code_bits, phases = bits[independent][:, columns], phases[independent]
    assert len(code_bits) == num_data - num_qubits + len(generators)  # num_data - k generators

    # pure-X and pure-Z generators, if they generate the group
    code_words = packed.pack(code_bits[:, :num_data], code_bits[:, num_data:])
    x_type = get_kernel(code_bits[:, num_data:].T)
    z_type = get_kernel(code_bits[:, :num_data].T)
    if len(x_type) + len(z_type) == len(code_bits):
        selection = np.concatenate([x_type, z_type])
        code_words, phases = _multiply_selected(code_words, phases, selection)
        code_bits = _unpack(code_words, num_data)
    return code_bits, phases


class _PauliGroup:
    """A group generated by independent, commuting, Hermitian Pauli strings with signs.

    ``get_signs`` decomposes Hermitian Pauli strings into the generators, by linear algebra over
    GF(2) and multiplication of the generators with their phases.
    """

    def __init__(
        self, words: npt.NDArray[np.uint64], phases: npt.NDArray[np.int64], num_qubits: int
    ) -> None:
        self.words, self.phases, self.num_qubits = words, phases, num_qubits
        self.bits = _unpack(words, num_qubits)

    def get_signs(
        self, words: npt.NDArray[np.uint64], phases: npt.ArrayLike
    ) -> npt.NDArray[np.int64]:
        """For each Hermitian Pauli string ``P``, ``±1`` if ``±P`` is in the group, and 0 if not.

        The Pauli strings are given by their words and phases, as in ``_packed_paulis``.
        """
        combinations, solved = _solve(self.bits, _unpack(words, self.num_qubits))
        _, product_phases = _multiply_selected(self.words, self.phases, combinations)
        differences = (np.asarray(phases, dtype=np.int64) - product_phases) % 4
        return np.where(solved, 1 - differences, 0).astype(np.int64)


####################################################################################################
# compiled kernels


@always_compiled
def _get_anticommutation(
    first: npt.NDArray[np.uint64], second: npt.NDArray[np.uint64]
) -> npt.NDArray[np.uint8]:
    """The anticommutation matrix of two lists of Pauli strings.

    Its entry ``(i, j)`` is 1 if ``first[i]`` and ``second[j]`` anticommute, and 0 otherwise.
    """
    result = np.zeros((len(first), len(second)), dtype=np.uint8)
    for row in range(len(first)):
        for column in range(len(second)):
            if packed.anticommutes(first[row], second[column]):
                result[row, column] = 1
    return result


@always_compiled
def _multiply_selected(
    words: npt.NDArray[np.uint64], phases: npt.NDArray[np.int64], selection: npt.NDArray[np.uint8]
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.int64]]:
    """Products of the Pauli strings that each row of ``selection`` selects.

    The product of the strings ``j_1 < ... < j_r`` is ``w_{j_r} ··· w_{j_1}``; if the selected
    strings commute, the order does not matter.  Returns the words and phases of the products, one
    per row of ``selection``.
    """
    products = np.zeros((len(selection), words.shape[1]), dtype=np.uint64)
    product_phases = np.zeros(len(selection), dtype=np.int64)
    for row in range(len(selection)):
        phase = 0
        for index in range(len(words)):
            if selection[row, index]:
                phase = packed.left_multiply(products[row], phase, words[index], phases[index])
        product_phases[row] = phase
    return products, product_phases


@always_compiled
def _multiply_rows(
    words: npt.NDArray[np.uint64],
    phases: npt.NDArray[np.int64],
    factors: npt.NDArray[np.uint64],
    factor_phases: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Replace each row of ``words`` by the product of the row of ``factors`` with it, in place.

    The product is ``factors[row] · words[row]``.  Returns the phases of the products.
    """
    result = np.zeros(len(words), dtype=np.int64)
    for row in range(len(words)):
        result[row] = packed.left_multiply(
            words[row], phases[row], factors[row], factor_phases[row]
        )
    return result
