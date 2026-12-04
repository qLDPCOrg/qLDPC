# SPDX-License-Identifier: Apache-2.0

"""The code of the noiseless output of a Clifford+T circuit whose end-frame axes commute.

The noiseless unitary of the rewritten circuit of a ``CircuitErrorPropagationTable`` is ``U = W D``,
where ``D`` is its Clifford skeleton and ``W = R_{π/4}(a_m) ··· R_{π/4}(a_1)`` applies the π/4
rotations about the end-frame axes ``a_l`` of the circuit (see ``circuit_error_propagation``), with
``R_θ(P) = exp(-iθP/2)``.  The noiseless output is ``|Ψ> = W|s>``, where the skeleton state
``|s> = D|0>`` has the skeleton stabilizers ``S_i``.  If the end-frame axes commute,
``get_output_code`` finds, from the circuit alone and with linear algebra over GF(2) on Pauli
strings, without any state vector:

* the Pauli stabilizer group of ``|Ψ>``, with signs;
* the detectors, signed by their noiseless values, and the ``Z`` eigenvalue of each qubit outside
  the data, after checking that all of them are deterministic;
* the stabilizer code on the data qubits that holds the output, with signs, and a logical basis.

The logical state stays implicit: ``|Ψ> = W|s>`` is given by the skeleton stabilizers and the signed
end-frame axes.  The cost is polynomial in the numbers of qubits and π/4 rotations, with no
exponential in the number ``k`` of logical qubits.  ``MinimumWeightTable`` tabulates corrections of
minimum weight for the syndromes of the code, up to a maximum weight ``t``, and checks the one-class
precondition of certifying bounded fault propagation up to fault weight ``t``: no syndrome has two
logical classes of weight at most ``t``.

**Construction.**  Write ``A(P)`` for the set of end-frame axes that anticommute with a Pauli string
``P``, and ``R_N = ∏_{l ∈ N} R_{π/2}(a_l)`` for a set ``N`` of end-frame axes.  The axes commute, so
``W† P W = P R_{A(P)}``, and ``P`` stabilizes ``|Ψ>`` up to sign exactly if ``R_N|s> ∝ P|s>`` for
``N = A(P)``.

1. Products of skeleton stabilizers that commute with every axis commute with ``W``, so they
   stabilize ``|Ψ>`` with their signs on ``|s>``.
2. Conjugation by ``R_N`` maps ``S_i`` to ``i^{|h_i|} S_i ∏_{l ∈ h_i} a_l``, where
   ``h_i = N ∩ A(S_i)``, so ``R_N|s>`` has the stabilizers of ``|s>`` up to signs exactly if every
   ``∏_{l ∈ h_i} a_l`` commutes with every ``S_j``: with ``C_li = 1`` if ``a_l`` anticommutes with
   ``S_i``, the linear condition ``Σ_l N_l C_li C_lj = 0`` for all ``i`` and ``j``.  It makes every
   ``|h_i|`` even.
3. The products ``∏_{l ∈ T} a_l`` that commute with every ``S_i`` are stabilizers of ``|s>`` up to
   sign, and their signs are ``∏_{l ∈ T} χ_l`` for one choice of signs ``χ_l = ±1`` of the axes,
   found by solving a linear system.  So the sign of ``S_i`` on ``R_N|s>`` is
   ``(-1)^{|h_i|/2} ∏_{l ∈ h_i} χ_l``.  A Pauli string ``P`` with ``A(P) = N`` commutes with
   ``∏_{l ∈ h_i} a_l``, since ``|h_i|`` is even, so ``P`` stabilizes ``|Ψ>`` up to sign exactly if
   it anticommutes with the ``S_i`` of sign -1.  Such a ``P`` is ``P_N g``, for a Pauli string
   ``P_N`` with those commutation bits and a product ``g`` of skeleton stabilizers with
   ``A(g) = N ⊕ A(P_N)``, so it exists exactly if ``N ⊕ A(P_N)`` lies in the span of the ``A(S_i)``.
   The map ``N ↦ N ⊕ A(P_N)`` is linear modulo that span, since ``P_{N ⊕ N'}`` is ``P_N P_{N'}``
   up to products of axes and stabilizers of ``|s>``, and products of axes commute with every axis.
   So the sets ``N`` of the stabilizers of ``|Ψ>`` form its kernel.
4. For such a ``P``, a product ``A_T = ∏_{l ∈ T} a_l`` for which ``P A_T`` commutes with every
   ``S_i`` gives ``P A_T = ν O``, with a phase ``ν`` and a Hermitian Pauli string ``O`` that
   stabilizes ``|s>`` up to a sign ``e``.  Then ``W† P W |s> = P R_N |s> = λ|s>``, with
   ``λ = ν e ∏_{l ∈ T} χ_l ∏_{l ∈ N} exp(-iπχ_l/4)``, evaluated exactly in powers of
   ``exp(iπ/4)``, and ``λ P`` stabilizes ``|Ψ>``.
5. Detectors and ``Z`` of the qubits outside the data are decomposed into these generators.  The
   generators of the data code follow by clearing their ``Z`` parts outside the data with those
   signed ``Z``, and a logical basis is a symplectic basis of the Pauli strings on the data that
   commute with every generator, modulo the generators.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import stim

from qldpc._binary import get_kernel, row_reduce_binary
from qldpc._compilation import always_compiled
from qldpc.experimental.objects import _packed_paulis as packed
from qldpc.math import symplectic_conjugate

from .circuit_error_propagation import CircuitErrorPropagationTable, _get_measured_qubits

####################################################################################################
# errors


class OutputCodeError(ValueError):
    """The circuit, or a request about the code of its output, is not supported."""


class NoncommutingAxesError(OutputCodeError):
    """Two end-frame axes of the circuit anticommute."""


class NondeterministicDetectorError(OutputCodeError):
    """A detector of the circuit is not deterministic without noise."""


class NondeterministicQubitError(OutputCodeError):
    """A qubit outside the data is not in a ``Z`` eigenstate in the noiseless output."""


class OneClassError(OutputCodeError):
    """A syndrome has two logical classes of weight at most the maximum weight of a table."""


####################################################################################################
# the code of the output


@dataclasses.dataclass(frozen=True, eq=False)
class OutputCode:
    """The code of the noiseless output ``|Ψ> = W|s>`` of a circuit whose end-frame axes commute.

    The output acts on all ``n`` qubits of the rewritten circuit of a propagation table, before its
    terminal measurements.  It is the product of a state on the data qubits and ``Z`` eigenstates
    on the other qubits, and the state on the data qubits lies in the code space of a stabilizer
    code with ``k`` logical qubits.  Pauli strings on the data qubits act on ``len(data_qubits)``
    qubits, of which qubit ``i`` is ``data_qubits[i]``.  The logical operators are representatives
    of their classes, not necessarily of minimum weight, and need not have X type and Z type.  The
    Pauli strings are mutable stim objects, which must not be modified.

    Attributes:
        data_qubits: The qubits that hold the output, in the order of the Pauli strings on them.
        stabilizers: Independent generators of the stabilizer group of the state on the data
            qubits, with their signs.  If that group has generators of X type and of Z type only,
            the generators have those types, X type first.
        logical_xs: The logical X operators of the logical qubits, on the data qubits.
        logical_zs: The logical Z operators of the logical qubits, on the data qubits.  Each
            ``logical_zs[j]`` anticommutes with ``logical_xs[j]`` and commutes with every other
            logical operator.
        detectors: The detectors, each the product of ``Z`` on the qubits of its measurement
            records, as Pauli strings on all qubits, with the signs of their noiseless values: a
            detector fires when its parity differs from the eigenvalue of its Pauli string.
        other_signs: The eigenvalue ``±1`` of ``Z_q`` on ``|Ψ>`` for each qubit ``q`` of
            ``other_qubits``, in that order.
        output_stabilizers: Independent generators of the Pauli stabilizer group of ``|Ψ>``, with
            their signs, as Pauli strings on all qubits.  There are ``n - k`` of them.
        skeleton_stabilizers: The stabilizers ``S_i`` of the skeleton state ``|s>``, with signs.
        end_frame_axes: The end-frame axes ``a_l`` of the π/4 rotations of ``W``, with signs, so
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
    end_frame_axes: tuple[stim.PauliString, ...]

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
        """The qubits outside the data, in increasing order."""
        data = set(self.data_qubits)
        return tuple(qubit for qubit in range(self.num_qubits) if qubit not in data)


def get_output_code(
    table: CircuitErrorPropagationTable, data_qubits: Sequence[int] | None = None
) -> OutputCode:
    """Find the code of the noiseless output of a circuit whose end-frame axes commute.

    The construction is described in the module docstring.  It uses the skeleton stabilizers, the
    end-frame axes and their commutation bits, the discarded qubits, and the terminal measurements
    and detectors of the rewritten circuit of the table.

    Args:
        table: The propagation table of the circuit.
        data_qubits: The qubits that hold the output.  Default: the qubits of the rewritten circuit
            that are neither measured at its end nor discarded.

    Returns:
        The code of the output, with its detectors and its stabilizer group.

    Raises:
        NoncommutingAxesError: If two end-frame axes anticommute.
        NondeterministicDetectorError: If a detector is not deterministic without noise.
        NondeterministicQubitError: If ``Z`` of a qubit outside the data is not deterministic in
            the noiseless output.
        OutputCodeError: If the data qubits are not distinct qubits of the rewritten circuit.
    """
    num_qubits = len(table.skeleton_stabilizers)
    num_axes = table.num_t_gates
    bits = table.t_gate_bits[:, :num_axes]
    if bits.any():
        first, second = (int(index) for index in np.argwhere(np.triu(bits))[0])
        raise NoncommutingAxesError(
            f"The end-frame axes of π/4 rotations {first} and {second}, in the order of the"
            " propagation table, anticommute; the code of the output is only supported for circuits"
            " whose end-frame axes commute"
        )
    measured, detector_qubits, _ = _get_measured_qubits(table.circuit)
    if data_qubits is None:
        excluded = measured | set(table.discarded_qubits)
        data = [qubit for qubit in range(num_qubits) if qubit not in excluded]
    else:
        data = [int(qubit) for qubit in data_qubits]
        if len(set(data)) != len(data) or not all(0 <= qubit < num_qubits for qubit in data):
            raise OutputCodeError(
                f"The data qubits must be distinct qubits of the {num_qubits}-qubit rewritten"
                f" circuit, not {data}"
            )
    others = [qubit for qubit in range(num_qubits) if qubit not in set(data)]

    # the stabilizer group of the output, and its decompositions
    stabilizers, axes = table.skeleton_stabilizers, table.end_frame_t_axes
    generators, generator_phases = _get_output_stabilizers(stabilizers, axes, num_qubits)
    output_group = _PauliGroup(generators, generator_phases, num_qubits)

    # the detectors and Z of the qubits outside the data, which must be deterministic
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
            f"Qubit {others[undetermined[0]]} is not a data qubit, but its Z is not deterministic"
            " in the noiseless output: the qubits outside the data must be in Z eigenstates (pass"
            " data_qubits to include it in the data)"
        )

    # the code on the data qubits, and a logical basis
    code_bits, code_phases = _get_data_code(
        generators, generator_phases, other_words, 1 - other_signs, num_qubits, data
    )
    logical_xs, logical_zs = _get_logical_basis(code_bits)
    num_data = len(data)

    def to_stim(
        words: npt.NDArray[np.uint64], phases: npt.NDArray[np.int64], size: int
    ) -> tuple[stim.PauliString, ...]:
        return tuple(packed.to_stim(row, int(phase), size) for row, phase in zip(words, phases))

    def from_bits(rows: npt.NDArray[np.uint8]) -> tuple[stim.PauliString, ...]:
        return tuple(
            stim.PauliString.from_numpy(xs=row[:num_data] == 1, zs=row[num_data:] == 1)
            for row in rows
        )

    code_words = packed.pack(code_bits[:, :num_data], code_bits[:, num_data:])
    return OutputCode(
        data_qubits=tuple(data),
        stabilizers=to_stim(code_words, code_phases, num_data),
        logical_xs=from_bits(logical_xs),
        logical_zs=from_bits(logical_zs),
        detectors=to_stim(detector_words, 1 - detector_signs, num_qubits),
        other_signs=tuple(int(sign) for sign in other_signs),
        output_stabilizers=to_stim(generators, generator_phases, num_qubits),
        skeleton_stabilizers=tuple(stabilizers),
        end_frame_axes=tuple(axes),
    )


####################################################################################################
# minimum-weight tables


class MinimumWeightTable:
    """Corrections of minimum weight for the syndromes of the code of an output, to a weight.

    For a maximum weight ``t``, the table holds, for each syndrome that some Pauli string of weight
    at most ``t`` on the data qubits has, one such Pauli string of minimum weight.  The *syndrome*
    of a Pauli string has bit ``i`` equal to 1 if it anticommutes with ``code.stabilizers[i]``.  The
    weight is the physical weight, the number of qubits on which a Pauli string acts, or the CSS
    weight ``max(|x|, |z|)``, where ``x`` and ``z`` are the X and Z parts of the Pauli string.  For
    CSS weight, the generators of the code must have X type or Z type, and the X and Z parts are
    tabulated separately, by the syndromes of the generators of Z type and of X type.

    Building the table checks the *one-class precondition*: the Pauli strings of weight at most
    ``t`` with any syndrome are in a single logical class.  Equivalently, no nontrivial logical
    operator has weight at most ``2t``: a product of two Pauli strings of weight at most ``t`` has
    weight at most ``2t``, and a logical operator of weight at most ``2t`` is such a product.  The
    precondition holds exactly if the distance of the code exceeds ``2t``.  The table enumerates
    ``Σ_{w ≤ t} C(n, w) 3^w`` Pauli strings on ``n`` data qubits for physical weight, or
    ``2 Σ_{w ≤ t} C(n, w)`` for CSS weight, and stops at the first violation.

    Args:
        code: The code of an output.
        max_weight: The maximum weight ``t``, a nonnegative integer.
        css_weight: True for CSS weight, False for physical weight.  Default: CSS weight if every
            generator of the code has X type or Z type, and physical weight otherwise.

    Attributes:
        code: The code of the output.
        max_weight: The maximum weight.
        css_weight: Whether weights are CSS weights, rather than physical weights.

    Raises:
        ValueError: If ``max_weight`` is negative.
        OutputCodeError: If CSS weight is requested for a code whose generators are not of X type
            and Z type.
        OneClassError: If the one-class precondition fails.
    """

    def __init__(
        self, code: OutputCode, max_weight: int, *, css_weight: bool | None = None
    ) -> None:
        if max_weight < 0:
            raise ValueError(f"The maximum weight must be nonnegative, not {max_weight}")
        num_data = len(code.data_qubits)
        stabilizers = _get_bits(code.stabilizers, num_data)
        logicals = _get_bits((*code.logical_xs, *code.logical_zs), num_data)
        x_type = ~stabilizers[:, num_data:].any(1)
        z_type = ~stabilizers[:, :num_data].any(1)
        is_css = bool(np.all(x_type | z_type))
        css_weight = is_css if css_weight is None else css_weight
        if css_weight and not is_css:
            raise OutputCodeError(
                "CSS weight needs a code whose generators have X type or Z type, but a generator"
                " has both X and Z parts"
            )
        self.code = code
        self.max_weight = max_weight
        self.css_weight = css_weight
        self._num_data = num_data
        self._num_stabilizers = len(stabilizers)

        # the syndromes and logical classes of X, Y, and Z on each data qubit
        x_bits, z_bits = stabilizers[:, :num_data], stabilizers[:, num_data:]
        logical_x, logical_z = logicals[:, :num_data], logicals[:, num_data:]
        letters = {
            "X": (z_bits.T, logical_z.T),
            "Y": (x_bits.T ^ z_bits.T, logical_x.T ^ logical_z.T),
            "Z": (x_bits.T, logical_x.T),
        }
        self._masks: tuple[npt.NDArray[np.bool_], ...] = (
            (z_type, x_type) if css_weight else (np.ones(self._num_stabilizers, dtype=bool),)
        )
        parts = ("X", "Z") if css_weight else ("XYZ",)
        self._tables = [
            self._tabulate(
                part,
                np.stack([letters[letter][0] for letter in part], axis=1),
                np.stack([letters[letter][1] for letter in part], axis=1),
            )
            for part in parts
        ]

    def get_correction(self, syndrome: npt.ArrayLike) -> stim.PauliString | None:
        """A Pauli string of minimum weight with a syndrome, or None if above the maximum weight.

        Args:
            syndrome: The bits of the syndrome, one for each generator of the code.

        Returns:
            A Pauli string on the data qubits, with sign +1, of minimum weight among those with the
            syndrome, or None if every Pauli string with the syndrome has weight above
            ``max_weight``.

        Raises:
            ValueError: If the syndrome does not have one bit for each generator of the code.
        """
        bits = np.asarray(syndrome, dtype=bool)
        if bits.shape != (self._num_stabilizers,):
            raise ValueError(
                f"The syndrome must have {self._num_stabilizers} bits, not shape {bits.shape}"
            )
        xs = np.zeros(self._num_data, dtype=bool)
        zs = np.zeros(self._num_data, dtype=bool)
        for (letters, levels, table), mask in zip(self._tables, self._masks):
            entry = table.get(np.packbits(bits & mask).tobytes())
            if entry is None:
                return None
            qubits, choice = _get_pauli_string(levels, entry[:2])
            for qubit, letter in zip(qubits, choice):
                xs[qubit] ^= letters[letter] in "XY"
                zs[qubit] ^= letters[letter] in "YZ"
        return stim.PauliString.from_numpy(xs=xs, zs=zs)

    def _tabulate(
        self, letters: str, syndromes: npt.NDArray[np.uint8], classes: npt.NDArray[np.uint8]
    ) -> tuple[str, list[_Level], dict[bytes, tuple[int, int, bytes]]]:
        """A table from packed syndromes to Pauli strings of minimum weight with those syndromes.

        The Pauli strings have letters among ``letters``, and ``syndromes`` and ``classes`` hold
        the syndrome and the commutation bits with the logical operators of each letter on each
        qubit, with shapes ``(num_data, len(letters), bits)``.  The Pauli strings of each weight are
        indexed by their supports and their letters (see ``_get_pauli_string``), and the table
        maps each syndrome to the weight and index of the first such Pauli string, and its packed
        logical class.  Raises OneClassError at the first syndrome with two logical classes.
        """
        levels: list[_Level] = []
        table: dict[bytes, tuple[int, int, bytes]] = {}
        for weight in range(self.max_weight + 1):
            support_list = list(itertools.combinations(range(self._num_data), weight))
            choice_list = list(itertools.product(range(len(letters)), repeat=weight))
            supports = np.array(support_list, dtype=np.int64).reshape(len(support_list), weight)
            choices = np.array(choice_list, dtype=np.int64).reshape(len(choice_list), weight)
            levels.append((supports, choices))
            shape = (len(supports), len(choices))
            syndrome = np.zeros((*shape, syndromes.shape[2]), dtype=np.uint8)
            logical = np.zeros((*shape, classes.shape[2]), dtype=np.uint8)
            for position in range(weight):
                qubits = supports[:, position][:, None]
                picks = choices[:, position][None, :]
                syndrome ^= syndromes[qubits, picks]
                logical ^= classes[qubits, picks]
            keys = _to_bytes(syndrome.reshape(shape[0] * shape[1], syndromes.shape[2]))
            values = _to_bytes(logical.reshape(shape[0] * shape[1], classes.shape[2]))
            for index, (key, value) in enumerate(zip(keys, values)):
                entry = table.setdefault(key, (weight, index, value))
                if entry[2] != value:
                    first = self._to_stim(letters, levels, entry[:2])
                    second = self._to_stim(letters, levels, (weight, index))
                    raise OneClassError(
                        "The data code has a nontrivial logical operator of weight at most"
                        f" {entry[0] + weight} <= 2 * max_weight = {2 * self.max_weight} (the"
                        f" product of the Pauli strings {first} and {second} on the data qubits),"
                        " so a syndrome can have two logical classes of low weight; certification"
                        " with 2 * max_weight >= distance is not supported"
                    )
        return letters, levels, table

    def _to_stim(
        self, letters: str, levels: list[_Level], entry: tuple[int, int]
    ) -> stim.PauliString:
        string = stim.PauliString(self._num_data)
        for qubit, letter in zip(*_get_pauli_string(levels, entry)):
            string[int(qubit)] = letters[letter]
        return string


####################################################################################################
# helpers

# The supports and the letter choices of the Pauli strings of one weight in a minimum-weight table.
_Level = tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]


def _get_pauli_string(
    levels: list[_Level], entry: tuple[int, int]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The qubits and letter choices of the Pauli string of weight ``w`` and index ``i``.

    The Pauli strings of weight ``w`` are indexed by support, then by choice of letters.
    """
    supports, choices = levels[entry[0]]
    support, choice = divmod(entry[1], len(choices))
    return supports[support], choices[choice]


def _to_bytes(rows: npt.NDArray[np.uint8]) -> list[bytes]:
    """The packed bits of each row of a binary matrix, as bytes."""
    packed_rows = np.ascontiguousarray(np.packbits(rows, axis=1))
    if not packed_rows.shape[1]:
        return [b""] * len(rows)
    return [bytes(row) for row in packed_rows.view(np.dtype((np.void, packed_rows.shape[1])))[:, 0]]


def _get_z_products(
    qubit_lists: Sequence[Sequence[int]], num_qubits: int
) -> npt.NDArray[np.uint64]:
    """The words of the products of ``Z`` on lists of qubits, in which repeated qubits cancel."""
    zs = np.zeros((len(qubit_lists), num_qubits), dtype=bool)
    for row, qubits in enumerate(qubit_lists):
        for qubit in qubits:
            zs[row, qubit] ^= True
    return packed.pack(np.zeros_like(zs), zs)


def _get_bits(strings: Sequence[stim.PauliString], num_qubits: int) -> npt.NDArray[np.uint8]:
    """The X bits followed by the Z bits of Pauli strings, one row per string."""
    rows = np.zeros((len(strings), 2 * num_qubits), dtype=np.uint8)
    for row, string in enumerate(strings):
        xs, zs = string.to_numpy()
        rows[row, : len(xs)] = xs
        rows[row, num_qubits : num_qubits + len(zs)] = zs
    return rows


def _unpack(words: npt.NDArray[np.uint64], num_qubits: int) -> npt.NDArray[np.uint8]:
    """The X bits followed by the Z bits of packed Pauli strings, one row per string."""
    xs, zs = packed.unpack(words, num_qubits)
    return np.concatenate([xs, zs], axis=1).astype(np.uint8)


def _multiply(first: npt.ArrayLike, second: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """The integer product of two matrices of small nonnegative integers, exactly."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    return np.rint(first @ second).astype(np.int64).reshape(len(first), second.shape[1])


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
    solved = np.all(_multiply(coefficients, reduced[:rank]) % 2 == targets, axis=1)
    return (_multiply(coefficients, tags[:rank]) % 2).astype(np.uint8), solved


def _get_output_stabilizers(
    stabilizers: Sequence[stim.PauliString], axes: Sequence[stim.PauliString], num_qubits: int
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.int64]]:
    """Signed generators of the stabilizer group of ``W|s>``, by steps 1 to 4 of the docstring."""
    words, phases = packed.pack_axes(stabilizers, num_qubits)
    axis_words, axis_phases = packed.pack_axes(axes, num_qubits)
    skeleton = _PauliGroup(words, phases, num_qubits)
    num_axes = len(axes)
    commutation = _get_anticommutation(axis_words, words)  # C_li, shape (axes, stabilizers)

    # step 1: products of skeleton stabilizers that commute with every axis
    kept = get_kernel(commutation)
    kept_words, kept_phases = _multiply_selected(words, phases, kept)

    # step 3, first: signs χ_l of the axes, from the products of axes that stabilize |s> up to sign
    products = get_kernel(commutation.T.copy())
    product_words, product_phases = _multiply_selected(axis_words, axis_phases, products)
    negative = (skeleton.get_signs(product_words, product_phases) < 0).astype(np.uint8)
    _, labels, pivots = row_reduce_binary(products, negative[:, None])
    assert labels is not None
    flipped = np.zeros(num_axes, dtype=np.uint8)  # 1 for the axes with χ_l = -1
    flipped[pivots] = labels[: len(pivots), 0]

    # step 2: the sets N of axes for which R_N|s> has the stabilizers of |s> up to signs, from the
    # coordinates of the commutation bits C_l in a basis of their span
    _, _, basis_columns = row_reduce_binary(commutation)
    coordinates = commutation[:, basis_columns]
    conditions = np.zeros((0, num_axes), dtype=np.uint8)
    for first in range(len(basis_columns)):  # conditions (first, second) with first <= second
        block = (coordinates[:, first, None] & coordinates[:, first:]).T
        conditions = np.concatenate([conditions, block])
    candidates = get_kernel(conditions)

    # step 3, then: Pauli strings P_N with the sign bits as commutation bits, and the kernel of the
    # map N -> N ⊕ A(P_N) modulo the span of the A(S_i)
    inverse = _RightInverse(words, num_qubits)
    images = inverse.find(_get_sign_bits(candidates, commutation, flipped))
    shifts = candidates ^ _get_anticommutation(images, axis_words)
    combinations = get_kernel(np.concatenate([shifts, commutation.T]).T.copy())
    selections = combinations[:, : len(candidates)]
    _, _, independent = row_reduce_binary(selections.T.copy())
    realized = (_multiply(selections[independent], candidates) % 2).astype(np.uint8)

    # P = P_N g, with A(P) = N for each realized N
    images = inverse.find(_get_sign_bits(realized, commutation, flipped))
    shifts = realized ^ _get_anticommutation(images, axis_words)
    factors, _ = _solve(commutation.T.copy(), shifts)
    factor_words, _ = _multiply_selected(words, phases, factors)
    extra_words = images ^ factor_words
    assert np.array_equal(_get_anticommutation(extra_words, axis_words), realized)

    # step 4: the signs λ of the new generators, from P A_T = ν O, as powers of exp(iπ/4)
    extra_phases = np.array([packed.count_y(row) for row in extra_words], dtype=np.int64) % 4
    axes_of, solved = _solve(commutation, _get_anticommutation(extra_words, words))
    assert np.all(solved)
    axis_products, axis_product_phases = _multiply_selected(axis_words, axis_phases, axes_of)
    proxy_words = axis_products.copy()  # P A_T, with P on the left
    proxy_phases = _multiply_rows(proxy_words, axis_product_phases, extra_words, extra_phases)
    hermitian_phases = np.array([packed.count_y(row) for row in proxy_words], dtype=np.int64) % 4
    proxy_signs = skeleton.get_signs(proxy_words, hermitian_phases)
    sizes = realized.astype(np.int64).sum(1)
    exponents = (
        2 * (proxy_phases - hermitian_phases)  # ν
        + 2 * (1 - proxy_signs)  # e
        + 4 * (_multiply(axes_of, flipped[:, None])[:, 0] % 2)  # ∏_{l ∈ T} χ_l
        - sizes  # Σ_{l ∈ N} χ_l = |N| - 2 |N ∩ {l : χ_l = -1}|
        + 2 * _multiply(realized, flipped[:, None])[:, 0]
    ) % 8
    assert np.all(exponents % 4 == 0)  # λ = ±1
    extra_phases = (extra_phases + exponents // 2) % 4
    return np.concatenate([kept_words, extra_words]), np.concatenate([kept_phases, extra_phases])


def _get_sign_bits(
    sets: npt.NDArray[np.uint8], commutation: npt.NDArray[np.uint8], flipped: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """Bit ``i`` is 1 if ``S_i`` has sign -1 on ``R_N|s>``, for each set ``N``, by step 3.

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
    other_words: npt.NDArray[np.uint64],
    other_phases: npt.NDArray[np.int64],
    num_qubits: int,
    data: list[int],
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int64]]:
    """The bits and phases of independent generators of the code on the data qubits.

    Multiplying each generator of the output by the signed ``Z`` of the qubits outside the data on
    which it acts as ``Z`` leaves a Pauli string on the data qubits, since every such ``Z`` commutes
    with it.  If the resulting group has generators of X type and Z type only, those are returned,
    X type first.
    """
    num_data = len(data)
    others = [qubit for qubit in range(num_qubits) if qubit not in set(data)]
    bits = _unpack(generators, num_qubits)
    clearing = bits[:, num_qubits:][:, others]
    product_words, product_phases = _multiply_selected(other_words, other_phases, clearing)
    words = generators.copy()
    phases = _multiply_rows(words, phases.copy(), product_words, product_phases)
    columns = [*data, *(num_qubits + qubit for qubit in data)]
    bits = _unpack(words, num_qubits)
    assert not bits[:, [*others, *(num_qubits + qubit for qubit in others)]].any()
    _, _, independent = row_reduce_binary(bits[:, columns].T.copy())
    code_bits, phases = bits[independent][:, columns], phases[independent]
    assert len(code_bits) == num_data - num_qubits + len(generators)  # n_d - k generators

    # generators of X type and of Z type, if they generate the group
    code_words = packed.pack(code_bits[:, :num_data], code_bits[:, num_data:])
    x_type = get_kernel(code_bits[:, num_data:].T.copy())
    z_type = get_kernel(code_bits[:, :num_data].T.copy())
    if len(x_type) + len(z_type) == len(code_bits):
        selection = np.concatenate([x_type, z_type])
        code_words, phases = _multiply_selected(code_words, phases, selection)
        code_bits = _unpack(code_words, num_data)
    return code_bits, phases


def _get_logical_basis(
    stabilizers: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """A symplectic basis of the logical operators of a code, as bits of X and Z operators.

    The logical operators are the Pauli strings that commute with every stabilizer, modulo the
    stabilizers.  Pairs are split off by symplectic Gram-Schmidt: each X operator anticommutes with
    its Z operator and commutes with every other operator of the basis.
    """
    num_qubits = stabilizers.shape[1] // 2
    duals = (symplectic_conjugate(stabilizers.astype(np.int64)) % 2).astype(np.uint8)
    centralizer = get_kernel(duals)
    reduced, _, pivots = row_reduce_binary(stabilizers)
    coefficients = centralizer[:, pivots]
    centralizer ^= (_multiply(coefficients, reduced[: len(pivots)]) % 2).astype(np.uint8)
    _, _, independent = row_reduce_binary(centralizer.T.copy())
    pool = centralizer[independent].astype(np.int64)
    xs, zs = [], []
    while len(pool):
        first, rest = pool[0], pool[1:]
        partner = int(np.flatnonzero(rest @ symplectic_conjugate(first) % 2)[0])
        second = rest[partner]
        rest = np.delete(rest, partner, axis=0)
        rest ^= np.outer(rest @ symplectic_conjugate(second) % 2, first)
        rest ^= np.outer(rest @ symplectic_conjugate(first) % 2, second)
        pool = rest
        xs.append(first)
        zs.append(second)
    shape = (len(xs), 2 * num_qubits)
    return np.array(xs, dtype=np.uint8).reshape(shape), np.array(zs, dtype=np.uint8).reshape(shape)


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


class _RightInverse:
    """Pauli strings with prescribed commutation bits with independent Pauli strings ``g_i``.

    The commutation bit of ``p`` with ``g_i`` is ``p · c(g_i)`` over GF(2), where ``c`` is the
    symplectic conjugate.  Row reduction of the ``c(g_i)`` gives rows ``r_k = Σ_i T_ki c(g_i)`` with
    pivots ``q_k``, so the unit vector at ``q_k`` has commutation bits given by column ``k`` of
    ``T^{-1}``; a sum of those unit vectors with coefficients ``T b`` has commutation bits ``b``.
    """

    def __init__(self, words: npt.NDArray[np.uint64], num_qubits: int) -> None:
        self.num_qubits = num_qubits
        duals = symplectic_conjugate(_unpack(words, num_qubits).astype(np.int64)) % 2
        identity = np.eye(len(words), dtype=np.uint8)
        _, tags, self.pivots = row_reduce_binary(duals.astype(np.uint8), identity)
        assert tags is not None
        self.tags = tags

    def find(self, bits: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint64]:
        """The words of Pauli strings with given commutation bits, one row of bits per string."""
        coefficients = _multiply(bits, self.tags.T) % 2
        rows = np.zeros((len(bits), 2 * self.num_qubits), dtype=bool)
        rows[:, self.pivots] = coefficients
        return packed.pack(rows[:, : self.num_qubits], rows[:, self.num_qubits :])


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

    The product of the strings ``j_1 < ... < j_r`` is ``w_{j_r} ··· w_{j_1}``; every caller selects
    strings that commute, for which the order does not matter.  Returns the words and phases of the
    products, one per row of ``selection``.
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
