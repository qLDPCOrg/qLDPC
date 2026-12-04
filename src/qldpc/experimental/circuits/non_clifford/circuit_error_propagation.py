# SPDX-License-Identifier: Apache-2.0

"""Commutation bits that describe how circuit errors of Clifford+T circuits propagate to the end.

A Pauli error in a noisy Clifford+T circuit reaches the end of the circuit as a Pauli string times
another operator.  The Pauli string is the error pushed through the circuit without its T gates, and
pushing the axis of each T gate to the end in the same way gives its end-frame axis.  The other
operator depends only on which of the later T gates have end-frame axes that anticommute with the
Pauli string.  When the end-frame axes of all later T gates commute with each other, that operator
is, up to a phase, a product of rotations by -π/2, one about each of the end-frame axes that
anticommute with the Pauli string.  ``get_circuit_error_propagation_table`` computes these Pauli
strings, and which end-frame axes they anticommute with, for all circuit errors of a circuit at
once.  It returns them as a ``CircuitErrorPropagationTable``, from which the operators of faults
follow.  The rest of this docstring defines these terms and derives the operators.

Following tsim, π/4 rotations about Pauli strings are encoded as ``S``, ``S_DAG``, ``SPP``, and
``SPP_DAG`` instructions with the tag ``T`` or ``T:<label>``, as described in the docstring of
``qldpc.experimental.objects.RotatedPauliString``.  As in that docstring, the rotation by an angle
``θ`` about a Hermitian Pauli string ``a`` is ``R_θ(a) = exp(-iθa/2)``, so that
``R_{π/4}(a)² = R_{π/2}(a)``.  Here a *T gate* is one such π/4 rotation: each target group of a
T-tagged instruction is a T gate.  A circuit is first rewritten in deferred-measurement form (see
``get_circuit_error_propagation_table``), so that it is a unitary circuit, with noise, acting on
``|0...0>``, followed by measurements.  A *location* is the index of an instruction in the rewritten
circuit.  The *Clifford skeleton* ``D`` of the circuit is its noiseless unitary with every T gate
deleted, and ``D_{>t}`` is the part of the skeleton after location ``t``.

Each target group of a stochastic Pauli noise instruction, such as ``DEPOLARIZE1(p) 0 1``, is an
independent noise channel, which applies one Pauli string, chosen at random.  A *circuit error* is
one outcome of one channel whose Pauli string is not the identity.  A *fault* of the circuit is a
set of its circuit errors that occur together, at most one of each channel, since the outcomes of a
channel are mutually exclusive.  In ``qldpc.circuits.certify_bounded_fault_propagation``, a fault is
instead a set of error mechanisms of a detector error model (see :guide:`Faults
<circuits/certification/fault_propagation.md#sec-faults>`).

Let T gate ``j`` at location ``τ_j`` rotate about the axis ``a_j``.  Its *end-frame axis* is
``a'_j = D_{>τ_j} a_j D_{>τ_j}†``, so that ``D_{>τ_j} R_{π/4}(a_j) = R_{π/4}(a'_j) D_{>τ_j}``.
Moving every T gate after location ``t`` to the end in this way writes the noiseless unitary
``U_{>t}`` of the circuit after location ``t`` as ``U_{>t} = W_{>t} D_{>t}``, where ``W_{>t}``
applies, in order, the π/4 rotations about the end-frame axes of those T gates.  So a circuit error
that applies the Pauli string ``E`` at location ``t`` leaves the operator
``E' = U_{>t} E U_{>t}† = W_{>t} P W_{>t}†`` at the end of the noiseless circuit, where
``P = D_{>t} E D_{>t}†`` is its *skeleton Pauli string*: ``E`` pushed through the skeleton to the
end.  Moving ``P`` past a rotation negates the axis of the rotation if ``P`` anticommutes with the
axis, and leaves the rotation unchanged otherwise, so ``E' = P W'_{>t} W_{>t}†``, where ``W'_{>t}``
is ``W_{>t}`` with these axes negated.  So ``E'`` is ``P`` times an operator that depends only on
the *flip set* of the circuit error: the T gates after ``t`` whose end-frame axes anticommute with
``P``.

For an axis ``a`` that anticommutes with ``P``, ``R_{π/4}(a) P R_{π/4}(a)† = P R_{π/2}(-a)``.  When
the end-frame axes of the T gates after ``t`` commute with each other, the rotations about the other
axes cancel in ``W'_{>t} W_{>t}†``, so ``E' ∝ P · ∏_{l ∈ L} R_{π/2}(-a'_l)``, where ``L`` is the
flip set.  A fault leaves the product of the operators of its circuit errors, with later circuit
errors to the left.  Of two circuit errors of a fault, the flip set of the later one holds only T
gates after the earlier one.  So moving the skeleton Pauli string of the earlier one to the left,
past the π/2 rotations of the later one, negates exactly the axes in both flip sets.  The two π/2
rotations about each such axis then cancel.  So, when all end-frame axes commute, the fault leaves
``P_F · ∏_{l ∈ L_F} R_{π/2}(-a'_l)`` up to a phase, where ``P_F`` is the product of the skeleton
Pauli strings of its circuit errors and ``L_F`` is the symmetric difference of their flip sets.  The
commutation bits of ``P_F`` and the flip set ``L_F`` are the sums modulo 2 of those of its circuit
errors.

A ``CircuitErrorPropagationTable`` holds the skeleton Pauli strings of all circuit errors.  It also
holds the commutation bits of these strings and of the end-frame axes with Pauli operators at the
end of the circuit: the end-frame axes, the detectors and observables, and the stabilizers of the
output of the skeleton.  ``get_circuit_error_propagation_table`` computes them with a forward pass
over the skeleton and one backward sweep, like the one with which stim computes detector error
models.  A detector error model cannot provide these bits.  Its bits are defined only for
deterministic detectors and observables, but a measurement of an end-frame axis need not be
deterministic.  Such models also merge circuit errors with equal effects.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TypeVar

import numpy as np
import numpy.typing as npt
import stim

from qldpc._binary import get_num_words, pack_bits, trailing_zeros_word, unpack_bits
from qldpc._compilation import always_compiled
from qldpc.experimental.objects import _packed_circuits
from qldpc.experimental.objects import _packed_paulis as packed

from .. import transforms
from .._circuit_errors import get_circuit_errors

_Array = TypeVar("_Array", bound=npt.NDArray[np.generic])

####################################################################################################
# propagation tables


@dataclasses.dataclass(frozen=True, eq=False)
class CircuitErrorPropagationTable:
    """Commutation bits of the circuit errors and T gates of a circuit, propagated to its end.

    The bits refer to ``circuit``, the circuit in deferred-measurement form into which
    ``get_circuit_error_propagation_table`` rewrites its input.  The table's *columns* are Pauli
    operators at the end of the circuit, before its terminal measurements, in this order:

    1. ``T0, T1, ...``: the end-frame axes ``a'_j`` of the T gates, in the order in which they act.
    2. ``D0, D1, ...``: the detectors, each the product of ``Z`` on the qubits of its measurement
       records.
    3. ``L0, L1, ...``: the observables, in the same way.
    4. ``S0, S1, ...``: the stabilizers ``S_q = D Z_q D†`` of the output ``D|0>`` of the Clifford
       skeleton ``D``, for each qubit ``q``.  The noiseless circuit prepares ``W D|0>``, where
       ``W = R_{π/4}(a'_{m-1}) ··· R_{π/4}(a'_0)`` applies the rotations about the end-frame axes
       of its ``m`` T gates, so its stabilizers are the operators ``W S_q W†``, which need not be
       Pauli strings.

    The table has a *row* of bits for each T gate and for each circuit error of ``circuit``.  The
    bit of a circuit error and a column ``O`` is 1 if its skeleton Pauli string
    ``P = D_{>t} E D_{>t}†`` anticommutes with ``O``, and 0 otherwise, where ``E`` is the Pauli
    string of the circuit error, ``t`` is its location, and ``D_{>t}`` is the part of the skeleton
    after ``t`` (see the module docstring).  Since a circuit error with a nonempty flip set leaves
    ``P`` times rotations about end-frame axes, its bits with the detectors and observables need not
    say whether it flips them.  The bit of T gate ``j`` and a column ``O`` is 1 if ``a'_j``
    anticommutes with ``O``, so the bits of the T gates with the T columns form the commutation
    matrix of the end-frame axes.

    The circuit errors are in the order of their noise instructions, then of the target groups of
    each instruction, then of the outcomes of each channel in the order of the arguments of
    ``PAULI_CHANNEL_1`` or ``PAULI_CHANNEL_2`` (``X, Y, Z`` or ``IX, IY, IZ, XI, ..., ZZ``).  The
    table refers to a circuit error by its index in this order, and ``get_error_pauli`` gives its
    Pauli string ``E``.

    Only the T gates after a circuit error act on its Pauli string, and its *signature* is its row
    with the bits of the T gates before it set to 0, so the T bits of its signature are its flip
    set.

    If two circuit errors have equal rows, the product of their skeleton Pauli strings commutes with
    every column: with the S columns, so it stabilizes ``D|0>`` up to phase, and with the T columns,
    so it commutes with ``W`` and stabilizes the noiseless output ``W D|0>`` up to phase.  If they
    also have equal signatures, and so equal flip sets, the operators that they leave at the end of
    the circuit, alone or in a fault, differ only by that stabilizer and a global phase.  So such
    circuit errors are interchangeable in faults, and ``get_merged_circuit_errors`` groups them,
    much as ``qldpc.circuits.certify_bounded_fault_propagation`` keeps one primitive fault for each
    distinct nonzero signature, the pair of its flags and syndrome (see :guide:`Duplicate and zero
    signatures can be dropped
    <circuits/certification/fault_propagation.md#sec-dropped-signatures>`).

    Equal signatures alone do not suffice.  Unlike a primitive fault of zero signature in that
    certifier, a circuit error with an all-zero signature cannot always be dropped.  For example, in
    the two-qubit circuit ``H 0``, ``S[T] 0``, an ``X`` error on qubit 0 after the T gate has the
    all-zero signature of a ``Z`` error on the idle qubit 1, but changes the output.

    Bits are stored in 64-bit words, with column ``c`` in bit ``c % 64`` of word ``c // 64`` of
    each row.

    Printing a table shows the signature of each circuit error, one line per circuit error:
    ``error(p)`` followed by the labels of the columns whose bits are 1.  The printout borrows only
    the syntax of a stim detector error model.  Unlike a detector error model:

    * it does not merge circuit errors;
    * the S columns appear even for Clifford circuits;
    * its ``D`` and ``L`` labels mark the bits defined above, which need not be flips;
    * a line without labels can still change the output, since a signature drops the bits of earlier
      T gates.

    Rewriting a reset moves the previous state of the qubit, with any error that the reset does not
    erase, onto a fresh ancilla qubit, unless the only instructions that have acted on the qubit are
    noise that resets erase (see ``transforms.defer_resets``).  Nothing acts on such an ancilla
    qubit afterward, and it is never measured; it is *discarded*.  The qubits that hold the output
    of the input circuit are those that are neither measured nor discarded.  Columns and Pauli
    strings act on all qubits of ``circuit``, including the discarded qubits and the fresh ancilla
    qubits that rewriting adds for measurements.

    Tables are made by ``get_circuit_error_propagation_table``, and own their arrays, which are
    read-only.  Their circuits and Pauli strings are mutable stim objects, which must not be
    modified.

    Attributes:
        circuit: The circuit that the table refers to: unitary gates and noise, followed by
            noiseless ``M`` measurements of distinct qubits, detectors, and observables.  It is
            flat, so locations are indices of its instructions.
        error_locations: For each circuit error, the location of its noise instruction.
        error_channels: For each circuit error, the index of its channel among all channels of
            ``circuit``, which are the target groups of its noise instructions other than
            ``I_ERROR`` and ``II_ERROR``.
        error_probabilities: For each circuit error, its probability.
        packed_error_bits: The bits of the circuit errors with the columns, as an array of shape
            ``(num_circuit_errors, ceil(num_columns / 64))``.
        t_locations: For each T gate, the location of its instruction.
        end_frame_t_axes: The end-frame axis ``a'_j`` of each T gate, with its sign.
        packed_t_gate_bits: The bits of the T gates with the columns, as an array of shape
            ``(num_t_gates, ceil(num_columns / 64))``.
        skeleton_stabilizers: The stabilizers ``S_q`` of the output of the skeleton, with their
            signs, for each qubit ``q``.
        packed_skeleton_paulis: The skeleton Pauli string ``P`` of each circuit error, without its
            phase, as an array of shape ``(num_circuit_errors, 2 ceil(n / 64))`` for ``n`` qubits.
            The X bit of ``P`` on qubit ``q`` is bit ``q % 64`` of word ``q // 64``, and its Z bit
            is the same bit of word ``ceil(n / 64) + q // 64``.
        discarded_qubits: The discarded qubits of ``circuit``, in increasing order: the qubits
            that are not qubits of the input circuit, and are never measured.
    """

    circuit: stim.Circuit
    error_locations: npt.NDArray[np.int64]
    error_channels: npt.NDArray[np.int64]
    error_probabilities: npt.NDArray[np.float64]
    packed_error_bits: npt.NDArray[np.uint64]
    t_locations: npt.NDArray[np.int64]
    end_frame_t_axes: tuple[stim.PauliString, ...]
    packed_t_gate_bits: npt.NDArray[np.uint64]
    skeleton_stabilizers: tuple[stim.PauliString, ...]
    packed_skeleton_paulis: npt.NDArray[np.uint64]
    discarded_qubits: tuple[int, ...]
    # the Pauli string E of each circuit error, packed as packed_skeleton_paulis
    _packed_error_paulis: npt.NDArray[np.uint64] = dataclasses.field(repr=False)

    @property
    def num_circuit_errors(self) -> int:
        """The number of circuit errors."""
        return len(self.error_locations)

    @property
    def num_t_gates(self) -> int:
        """The number of T gates, counting each target group of a T-tagged instruction."""
        return len(self.t_locations)

    @property
    def num_detectors(self) -> int:
        """The number of detectors of ``circuit``."""
        return self.circuit.num_detectors

    @property
    def num_observables(self) -> int:
        """The number of observables of ``circuit``."""
        return self.circuit.num_observables

    @property
    def num_t_gates_before(self) -> npt.NDArray[np.int64]:
        """For each circuit error, the number of T gates before its location."""
        return np.searchsorted(self.t_locations, self.error_locations).astype(np.int64)

    @property
    def num_columns(self) -> int:
        """The number of columns: T gates, detectors, observables, and skeleton stabilizers."""
        return sum(self._column_counts)

    @property
    def column_labels(self) -> list[str]:
        """The labels of the columns, such as ``T0``, ``D0``, ``L0``, and ``S0``, in order."""
        return [
            f"{prefix}{index}"
            for prefix, count in zip("TDLS", self._column_counts)
            for index in range(count)
        ]

    @functools.cached_property
    def error_bits(self) -> npt.NDArray[np.bool_]:
        """The bits of the circuit errors with the columns, unpacked and read-only.

        The array has the shape ``(num_circuit_errors, num_columns)``, and is computed once.
        """
        return _read_only(unpack_bits(self.packed_error_bits, self.num_columns).astype(bool))

    @functools.cached_property
    def t_gate_bits(self) -> npt.NDArray[np.bool_]:
        """The bits of the T gates with the columns, unpacked and read-only.

        The array has the shape ``(num_t_gates, num_columns)``, and is computed once.
        """
        return _read_only(unpack_bits(self.packed_t_gate_bits, self.num_columns).astype(bool))

    def get_error_pauli(self, index: int) -> stim.PauliString:
        """The Pauli string ``E`` that a circuit error applies at its location, with sign +1.

        Args:
            index: The index of the circuit error, which may be negative, as for a sequence.

        Returns:
            The Pauli string, on all qubits of ``circuit``, which is the product of the letters of
            its outcome up to phase.

        Raises:
            IndexError: If there is no circuit error with the index.
        """
        index = range(self.num_circuit_errors)[index]
        pauli = packed.to_stim(self._packed_error_paulis[index], 0, self.circuit.num_qubits)
        pauli.sign = 1
        return pauli

    def get_merged_circuit_errors(
        self,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Classes of interchangeable circuit errors: those with equal rows and equal signatures.

        Circuit errors in one class leave the same operator at the end of the circuit, up to a
        global phase and a Pauli stabilizer of the noiseless output.  So replacing a circuit error
        of a fault by another member of its class leaves the same output up to a phase, though the
        result is a fault only if its circuit errors still come from distinct channels.  A fault
        made of two members of one class, from distinct channels, leaves the noiseless output
        unchanged up to a phase.

        The classes come from the unpacked bits and signatures, which the table caches at about
        ``2 N c`` bytes for ``N`` circuit errors and ``c`` columns.  Computing the classes peaks at
        about ``2 N c + 4 N (c + m)`` bytes for ``m`` T gates, including the cache, so at most about
        ``10 N c``.

        Returns:
            The index of the first circuit error of each class, in increasing order, and the class
            of each circuit error, an index into the first array.
        """
        # key each circuit error by its row and the T bits of its signature, its flip set
        flip_sets = self._signature_bits[:, : self.num_t_gates]
        keys = np.concatenate([self.error_bits, flip_sets], axis=1)
        _, first, labels = np.unique(keys, axis=0, return_index=True, return_inverse=True)

        # number the classes in the order of their first circuit errors
        order = np.argsort(first, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        return first[order].astype(np.int64), ranks[labels].astype(np.int64)

    def __str__(self) -> str:
        labels = self.column_labels
        lines = []
        for probability, signature in zip(self.error_probabilities, self._signature_bits):
            columns = np.flatnonzero(signature)
            lines.append(
                " ".join([f"error({float(probability)!r})"] + [labels[c] for c in columns])
            )
        return "\n".join(lines)

    @property
    def _column_counts(self) -> tuple[int, int, int, int]:
        """The numbers of T, detector, observable, and stabilizer columns."""
        return (
            self.num_t_gates,
            self.num_detectors,
            self.num_observables,
            len(self.skeleton_stabilizers),
        )

    @functools.cached_property
    def _signature_bits(self) -> npt.NDArray[np.bool_]:
        """The signatures of the circuit errors: their rows with earlier T bits set to 0."""
        earlier = np.arange(self.num_columns) < self.num_t_gates_before[:, None]
        return _read_only(self.error_bits & ~earlier)


def get_circuit_error_propagation_table(circuit: stim.Circuit) -> CircuitErrorPropagationTable:
    """Compute the commutation bits of the circuit errors and T gates of a Clifford+T circuit.

    The circuit is first rewritten in deferred-measurement form by
    ``transforms.to_deferred_measurement_form``, which removes resets, moves all measurements to the
    end, and turns readout errors into ``X_ERROR`` instructions.  Rewriting can leave fewer qubits
    than the input has, as when it adds no qubits and the only instructions on the last qubits of
    the input are annotations, ``R`` resets, and the noise that those resets erase.  The rewritten
    circuit then starts with an ``I`` instruction on the last qubit of the input, so that it keeps
    all qubits of the input.  The table refers to the rewritten circuit (see
    ``CircuitErrorPropagationTable``).  Its circuit errors are those of the input circuit, with one
    ``X_ERROR`` circuit error for each readout error.  They leave out outcomes of probability zero,
    and the noise channels after which each of their qubits is reset before anything other than
    noise acts on it, since the resets erase that noise.

    Let ``n``, ``m``, ``N``, ``d``, and ``o`` be the numbers of qubits after rewriting, T gates,
    circuit errors, detectors, and observables, and ``c = m + d + o + n`` the number of columns.
    With ``w`` the weight of the Pauli string of a circuit error, of the end-frame axis of a T gate,
    or of the axis of a π/2 rotation, the costs in word operations are about:

    * the forward pass over the skeleton: ``n + m`` per one- or two-qubit gate, and
      ``(n + m) n / 64`` per π/2 rotation (untagged ``SPP`` and ``SPP_DAG``);
    * the backward sweep: ``(c + 2n) / 64`` per one- or two-qubit gate,
      ``n / 64 + w (c + 2n) / 64`` per π/2 rotation, and the same for each circuit error and each T
      gate, whose bits it reads off;
    * setting up the columns: about ``n c``, a bit at a time.

    The peak memory in bytes is about the sum of:

    * the rows of the sweep, two rows of ``c + 2n`` bits per qubit: ``n (c + 2n) / 4``;
    * the bits of the circuit errors and T gates with the columns and their Pauli strings, together
      with the table's copies of them: about ``(N + m) (c + 2n) / 4``;
    * packed Pauli strings, ``(2N + 3m + n) n / 4``: those of the circuit errors twice, those of
      the T gates three times, and those of the ``n`` stabilizers of the forward pass once;
    * the columns as arrays of booleans, and the temporary arrays that set them up and pack them:
      about ``2 n c + n max(c, 4n, 4m)``;
    * the Python and stim objects that describe the circuit errors while they are enumerated: about
      0.5 kB per circuit error, and up to ``n / 4`` bytes more for each circuit error on a qubit
      with a high index, such as a readout error.

    The table keeps about ``(N + m) c / 8 + N n / 2`` bytes of these, the rewritten circuit, and the
    end-frame axes and skeleton stabilizers as stim objects.  A cache of recently packed circuits
    also keeps the text and packed arrays of the unitary part of the circuit after the call returns.

    Enumerating circuit errors and rewriting the circuit run in Python, at a cost per instruction
    and per circuit error.

    Args:
        circuit: A noisy Clifford+T circuit, with π/4 rotations encoded as described in the module
            docstring.  Its noise instructions may be ``X_ERROR``, ``Y_ERROR``, ``Z_ERROR``,
            ``DEPOLARIZE1``, ``DEPOLARIZE2``, ``PAULI_CHANNEL_1``, ``PAULI_CHANNEL_2``, ``E``
            (``CORRELATED_ERROR``), ``I_ERROR``, and ``II_ERROR``, and its measurements may have
            readout errors.

    Returns:
        The propagation table of the rewritten circuit.

    Raises:
        ValueError: If rewriting would need more qubits than stim allows, or if the circuit has an
            observable with qubit targets, ``ELSE_CORRELATED_ERROR``, heralded noise, an instruction
            that ``transforms.to_deferred_measurement_form`` does not support, or a unitary
            instruction that ``qldpc.experimental.objects.RotatedPauliString.after`` does not
            support, such as a T-tagged instruction that is not a π/4 rotation.
    """
    # rewrite the circuit, split it into packed unitary operations and terminal measurements, and
    # find the T gates among the operations
    num_input_qubits = circuit.num_qubits
    circuit = transforms.to_deferred_measurement_form(circuit)
    if circuit.num_qubits < num_input_qubits:
        # keep the last qubits of the input, which rewriting drops if it adds no qubits and only
        # annotations, R resets, and noise that the resets erase address them
        circuit.insert(0, stim.CircuitInstruction("I", [num_input_qubits - 1]))
    num_qubits = circuit.num_qubits
    packed_circuit, num_operations_before, operation_locations = _pack_unitary_part(circuit)
    measured_qubits, detector_qubits, observable_qubits = _get_measured_qubits(circuit)
    t_operations = np.flatnonzero(packed_circuit.operation_types == _packed_circuits.T_ROTATION)
    num_t_gates = len(t_operations)
    conjugation_tables = packed.get_conjugation_tables()

    # Propagate the Z operators of all qubits forward through the whole skeleton, and the axis of
    # each T gate through the part of the skeleton after it, with their signs, in one compiled pass.
    # A stim tableau of the skeleton would give the stabilizers, but the end-frame axes would need a
    # tableau of the rest of the skeleton, or a stim propagation from Python, for each T gate.
    num_qubit_words = packed.get_num_words(num_qubits)
    qubits = np.arange(num_qubits)
    qubit_words = qubits // 64
    qubit_masks = np.left_shift(np.uint64(1), (qubits % 64).astype(np.uint64))
    paulis = np.zeros((num_qubits + num_t_gates, 2 * num_qubit_words), np.uint64)
    paulis[qubits, num_qubit_words + qubit_words] = qubit_masks  # Z_q
    phases = np.zeros(num_qubits + num_t_gates, dtype=np.int64)
    _propagate_forward(
        paulis,
        phases,
        num_qubits,
        *packed_circuit.get_arrays(),
        conjugation_tables.images,
        conjugation_tables.image_phases,
    )
    packed_stabilizers, packed_end_frame_axes = paulis[:num_qubits], paulis[num_qubits:]

    # the columns, as Pauli strings at the end of the circuit
    detector_and_observable_qubits = [*detector_qubits, *observable_qubits]
    num_columns = num_t_gates + len(detector_and_observable_qubits) + num_qubits
    column_xs = np.zeros((num_columns, num_qubits), dtype=bool)
    column_zs = np.zeros((num_columns, num_qubits), dtype=bool)
    column_xs[:num_t_gates], column_zs[:num_t_gates] = packed.unpack(
        packed_end_frame_axes, num_qubits
    )
    for column, column_qubits in enumerate(detector_and_observable_qubits, start=num_t_gates):
        for qubit in column_qubits:
            column_zs[column, qubit] ^= True  # a record included twice cancels
    column_xs[num_columns - num_qubits :], column_zs[num_columns - num_qubits :] = packed.unpack(
        packed_stabilizers, num_qubits
    )

    # The qubit rows of the sweep hold, for each qubit q, the bits with which X_q and Z_q, applied
    # at the current position (see _sweep_backward) and pushed through the rest of the skeleton,
    # anticommute with the table's columns and with 2n extra columns.  The extra columns are the Z_q
    # of all qubits, then the X_q of all qubits, and they give the X and Z bits of a Pauli string.
    # The table's columns take num_column_words words of each half of a qubit row, and the extra
    # columns start at the next word, so that the bits of a Pauli string are the words of its table
    # bits followed by the words of the packed string.  At the end, X_q anticommutes with the
    # columns that have Z or Y on q and with the extra column Z_q, and Z_q with the columns that
    # have X or Y on q and with the extra column X_q.
    num_column_words = get_num_words(num_columns)
    num_half_words = num_column_words + 2 * num_qubit_words
    qubit_rows = np.zeros((num_qubits, 2, num_half_words), dtype=np.uint64)
    qubit_rows[:, 0, :num_column_words] = pack_bits(np.ascontiguousarray(column_zs.T, np.uint8))
    qubit_rows[:, 1, :num_column_words] = pack_bits(np.ascontiguousarray(column_xs.T, np.uint8))
    qubit_rows[qubits, 0, num_column_words + qubit_words] = qubit_masks
    qubit_rows[qubits, 1, num_column_words + num_qubit_words + qubit_words] = qubit_masks

    # enumerate the circuit errors, then sweep back through the skeleton, reading off the bits of
    # their Pauli strings at their locations and of the end-frame axes of the T gates at the end
    errors = get_circuit_errors(circuit)
    num_errors = len(errors)
    error_paulis, _ = packed.pack_axes(
        [stim.PauliString(dict(zip(error.qubits, error.letters))) for error in errors], num_qubits
    )
    error_locations = np.array([error.location for error in errors], dtype=np.int64)
    item_paulis = np.concatenate([error_paulis, packed_end_frame_axes])
    item_positions = np.concatenate(
        [
            num_operations_before[error_locations],
            np.full(num_t_gates, len(packed_circuit.operation_types), dtype=np.int64),
        ]
    )
    item_rows = np.zeros((len(item_paulis), num_half_words), dtype=np.uint64)
    _sweep_backward(
        qubit_rows.reshape(num_qubits, 2 * num_half_words),
        item_paulis,
        item_positions,
        item_rows,
        packed_circuit.operation_types,
        packed_circuit.operation_qubits,
        packed_circuit.operation_indices,
        packed_circuit.rotation_axes,
        conjugation_tables.images,
    )

    # convert the axes and stabilizers to stim, and assemble the read-only table
    return CircuitErrorPropagationTable(
        circuit=circuit,
        error_locations=_read_only(error_locations),
        error_channels=_read_only(np.array([error.channel for error in errors], dtype=np.int64)),
        error_probabilities=_read_only(
            np.array([error.probability for error in errors], dtype=np.float64)
        ),
        packed_error_bits=_read_only(item_rows[:num_errors, :num_column_words].copy()),
        t_locations=_read_only(operation_locations[t_operations]),
        end_frame_t_axes=_to_stim(packed_end_frame_axes, phases[num_qubits:], num_qubits),
        packed_t_gate_bits=_read_only(item_rows[num_errors:, :num_column_words].copy()),
        skeleton_stabilizers=_to_stim(packed_stabilizers, phases[:num_qubits], num_qubits),
        packed_skeleton_paulis=_read_only(item_rows[:num_errors, num_column_words:].copy()),
        discarded_qubits=tuple(
            qubit for qubit in range(num_input_qubits, num_qubits) if qubit not in measured_qubits
        ),
        _packed_error_paulis=_read_only(error_paulis),
    )


def _pack_unitary_part(
    circuit: stim.Circuit,
) -> tuple[_packed_circuits.PackedCircuit, npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Pack the unitary instructions of a flat circuit into a packed circuit.

    Returns:
        The packed circuit, the number of its operations before each instruction, and the location
        of each operation.

    Raises:
        ValueError: If ``_packed_circuits.get_packed_circuit`` rejects an instruction.
    """
    # TEMPORARY until stim>=1.17: see circuits/stim_workarounds.md#sec-circuit-append.
    # Build the unitary circuit from text, which in stim 1.16 is about 20 to 50 times faster than
    # appending instructions to it.
    unitary_lines: list[str] = []
    num_operations_before = np.zeros(len(circuit), dtype=np.int64)
    operation_locations: list[int] = []
    for location, instruction in enumerate(circuit):
        num_operations_before[location] = len(operation_locations)
        if stim.gate_data(instruction.name).is_unitary:
            unitary_lines.append(str(instruction))
            operation_locations.extend([location] * len(instruction.target_groups()))
    unitary_circuit = stim.Circuit("\n".join(unitary_lines))
    packed_circuit = _packed_circuits.get_packed_circuit(unitary_circuit, circuit.num_qubits)
    return packed_circuit, num_operations_before, np.array(operation_locations, dtype=np.int64)


def _get_measured_qubits(
    circuit: stim.Circuit,
) -> tuple[set[int], list[list[int]], list[list[int]]]:
    """The measured qubits of a flat circuit, and those of each of its detectors and observables.

    The circuit measures with ``M`` instructions only, as circuits in deferred-measurement form do.

    Returns:
        The set of measured qubits, and the measured qubits of the records of each detector and of
        each observable, by index.

    Raises:
        ValueError: If an observable has qubit targets.
    """
    record_qubits: list[int] = []
    detectors: list[list[int]] = []
    observables: dict[int, list[int]] = {}
    for instruction in circuit:
        name = instruction.name
        targets = instruction.targets_copy()
        if name == "M":
            record_qubits.extend(target.value for target in targets)
        elif name == "DETECTOR":
            detectors.append(
                [record_qubits[len(record_qubits) + target.value] for target in targets]
            )
        elif name == "OBSERVABLE_INCLUDE":
            if not all(target.is_measurement_record_target for target in targets):
                raise ValueError(f"Observables with qubit targets are not supported: {instruction}")
            observable = observables.setdefault(int(instruction.gate_args_copy()[0]), [])
            observable.extend(
                record_qubits[len(record_qubits) + target.value] for target in targets
            )
    num_observables = max(observables, default=-1) + 1
    return (
        set(record_qubits),
        detectors,
        [observables.get(index, []) for index in range(num_observables)],
    )


def _read_only(array: _Array) -> _Array:
    """Make an array read-only, and return it."""
    array.flags.writeable = False
    return array


def _to_stim(
    words: npt.NDArray[np.uint64], phases: npt.NDArray[np.int64], num_qubits: int
) -> tuple[stim.PauliString, ...]:
    """Convert packed Pauli strings with phases to stim Pauli strings."""
    return tuple(packed.to_stim(row, int(phase), num_qubits) for row, phase in zip(words, phases))


####################################################################################################
# compiled kernels


@always_compiled
def _propagate_forward(
    paulis: npt.NDArray[np.uint64],
    phases: npt.NDArray[np.int64],
    num_initial: int,
    operation_types: npt.NDArray[np.int64],
    operation_qubits: npt.NDArray[np.int64],
    operation_indices: npt.NDArray[np.int64],
    rotation_axes: npt.NDArray[np.uint64],
    rotation_axis_phases: npt.NDArray[np.int64],
    conjugation_table_images: npt.NDArray[np.int64],
    conjugation_table_image_phases: npt.NDArray[np.int64],
) -> None:
    """Conjugate Pauli strings by the Clifford skeleton of a packed circuit, in place.

    The first ``num_initial`` rows of ``paulis`` are conjugated by the whole skeleton.  The axis of
    each π/4 rotation of the packed circuit is copied into the next row when the rotation is
    reached, and conjugated by the rest of the skeleton.  The arguments after ``num_initial`` are
    the arrays returned by ``PackedCircuit.get_arrays``, followed by the images and image phases of
    the shared conjugation tables of ``_packed_paulis.get_conjugation_tables``.
    """
    num_active = num_initial
    for operation in range(len(operation_types)):
        operation_type = operation_types[operation]
        operation_index = operation_indices[operation]
        if operation_type == _packed_circuits.T_ROTATION:
            paulis[num_active] = rotation_axes[operation_index]
            phases[num_active] = rotation_axis_phases[operation_index]
            num_active += 1
        elif operation_type == _packed_circuits.S_ROTATION:
            for row in range(num_active):
                phases[row] = packed.conjugate_by_s_rotation(
                    paulis[row],
                    phases[row],
                    rotation_axes[operation_index],
                    rotation_axis_phases[operation_index],
                )
        else:
            gate_qubits = _packed_circuits.get_gate_qubits(operation_qubits, operation)
            for row in range(num_active):
                phases[row] = packed.conjugate_by_local_gate(
                    paulis[row],
                    phases[row],
                    gate_qubits,
                    conjugation_table_images[operation_index],
                    conjugation_table_image_phases[operation_index],
                )


@always_compiled
def _sweep_backward(
    qubit_rows: npt.NDArray[np.uint64],
    item_paulis: npt.NDArray[np.uint64],
    item_positions: npt.NDArray[np.int64],
    item_rows: npt.NDArray[np.uint64],
    operation_types: npt.NDArray[np.int64],
    operation_qubits: npt.NDArray[np.int64],
    operation_indices: npt.NDArray[np.int64],
    rotation_axes: npt.NDArray[np.uint64],
    conjugation_table_images: npt.NDArray[np.int64],
) -> None:
    """Pull qubit rows back through the Clifford skeleton, and read off the bits of Pauli strings.

    A *position* is a point between the operations of the packed circuit, numbered by the
    operations before it.  The *qubit row* ``q`` of ``qubit_rows`` holds the bits with which
    ``X_q`` (its first half of words) and ``Z_q`` (its second half), applied at the current
    position and pushed through the rest of the skeleton, anticommute with the columns, and the
    sweep starts with their values at the end of the circuit.  When the sweep reaches the position
    ``item_positions[i]`` of the packed Pauli string ``item_paulis[i]``, it sets the row
    ``item_rows[i]`` to the bits of the string, which are the XOR of the qubit rows of its letters
    (see ``_read_off_pauli``).  The positions must not decrease with ``i``.

    The sweep skips π/4 rotations.  The other arguments are the arrays of a
    ``_packed_circuits.PackedCircuit``, without its axis phases, which do not affect commutation,
    followed by the images of the shared conjugation tables of
    ``_packed_paulis.get_conjugation_tables``.
    """
    num_half_words = qubit_rows.shape[1] // 2
    new_rows = np.empty((4, num_half_words), dtype=np.uint64)  # X and Z rows of 2 gate qubits
    syndrome = np.empty(num_half_words, dtype=np.uint64)
    item = len(item_positions) - 1
    for position in range(len(operation_types), -1, -1):
        # read off the bits of the Pauli strings at this position
        while item >= 0 and item_positions[item] == position:
            _read_off_pauli(qubit_rows, item_paulis[item], item_rows[item])
            item -= 1
        if position == 0:
            break

        # pull the rows back through the operation before this position
        operation_type = operation_types[position - 1]
        operation_index = operation_indices[position - 1]
        if operation_type == _packed_circuits.S_ROTATION:
            _undo_s_rotation(qubit_rows, rotation_axes[operation_index], syndrome)
        elif operation_type == _packed_circuits.LOCAL_GATE:
            gate_qubits = _packed_circuits.get_gate_qubits(operation_qubits, position - 1)
            _undo_gate(qubit_rows, gate_qubits, conjugation_table_images[operation_index], new_rows)


@always_compiled(inline=True)
def _read_off_pauli(
    qubit_rows: npt.NDArray[np.uint64], pauli: npt.NDArray[np.uint64], out: npt.NDArray[np.uint64]
) -> None:
    """Set ``out`` to the bits with which a packed Pauli string anticommutes with the columns.

    The bits are the XOR of the qubit rows of its letters, where a ``Y`` letter counts as ``X`` and
    ``Z``.  The function visits only the qubits on which the Pauli string acts, and every word of
    the string.
    """
    num_qubit_words = len(pauli) // 2
    out[:] = 0
    for half in range(2):
        for word in range(num_qubit_words):
            remaining = pauli[half * num_qubit_words + word]
            while remaining:
                qubit = 64 * word + int(trailing_zeros_word(remaining))
                _xor_row(out, qubit_rows, qubit, half)
                remaining &= remaining - np.uint64(1)


@always_compiled(inline=True)
def _undo_s_rotation(
    qubit_rows: npt.NDArray[np.uint64],
    axis: npt.NDArray[np.uint64],
    syndrome: npt.NDArray[np.uint64],
) -> None:
    """Pull the qubit rows back through a π/2 rotation about a Pauli string ``a``.

    The rotation maps a Pauli string ``v`` to ``v`` if ``v`` commutes with ``a``, and to ``a v`` up
    to phase otherwise (a symplectic transvection).  So the row of ``X_q`` or ``Z_q`` gains the bits
    of ``a`` with the columns, its *syndrome*, if ``a`` anticommutes with that letter.
    """
    num_half_words = len(syndrome)
    num_qubit_words = len(axis) // 2
    _read_off_pauli(qubit_rows, axis, syndrome)
    for half in range(2):
        for word in range(num_qubit_words):
            # X_q anticommutes with the Z bit of a, and Z_q with its X bit
            remaining = axis[(1 - half) * num_qubit_words + word]
            while remaining:
                qubit = 64 * word + int(trailing_zeros_word(remaining))
                for column_word in range(num_half_words):
                    qubit_rows[qubit, half * num_half_words + column_word] ^= syndrome[column_word]
                remaining &= remaining - np.uint64(1)


@always_compiled(inline=True)
def _xor_row(
    out: npt.NDArray[np.uint64], qubit_rows: npt.NDArray[np.uint64], qubit: int, half: int
) -> None:
    """XOR the row of ``X_q`` (``half == 0``) or ``Z_q`` (``half == 1``) into ``out``."""
    num_half_words = len(out)
    for column_word in range(num_half_words):
        out[column_word] ^= qubit_rows[qubit, half * num_half_words + column_word]


@always_compiled(inline=True)
def _undo_gate(
    qubit_rows: npt.NDArray[np.uint64],
    gate_qubits: npt.NDArray[np.int64],
    images: npt.NDArray[np.int64],
    new_rows: npt.NDArray[np.uint64],
) -> None:
    """Pull the qubit rows of the qubits of a local gate back through the gate.

    The new row of each generator ``X_k`` or ``Z_k`` of the gate's qubits is the XOR of the rows of
    the letters of its image under the gate, given by its conjugation table (see
    ``_packed_paulis.get_conjugation_table``).  ``new_rows`` holds the new rows until all are known.
    """
    num_half_words = qubit_rows.shape[1] // 2
    num_gate_qubits = len(gate_qubits)
    for generator in range(2 * num_gate_qubits):
        image = images[1 << generator]
        new_rows[generator] = 0
        for bit in range(2 * num_gate_qubits):
            if (image >> bit) & 1:
                qubit = gate_qubits[bit % num_gate_qubits]
                _xor_row(new_rows[generator], qubit_rows, qubit, bit // num_gate_qubits)
    for generator in range(2 * num_gate_qubits):
        start = (generator // num_gate_qubits) * num_half_words
        qubit_rows[gate_qubits[generator % num_gate_qubits], start : start + num_half_words] = (
            new_rows[generator]
        )
