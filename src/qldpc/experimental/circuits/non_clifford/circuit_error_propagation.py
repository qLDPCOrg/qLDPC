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
``qldpc.experimental.objects.RotatedPauliString``.  The following conventions hold throughout:

* The rotation by an angle ``θ`` about a Hermitian Pauli string ``a`` is ``R_θ(a) = exp(-iθa/2)``,
  as in that docstring, so that ``R_{π/4}(a)² = R_{π/2}(a)``.
* A *T gate* is one such π/4 rotation: each target group of a T-tagged instruction is a T gate.
* A circuit is first rewritten in deferred-measurement form (see
  ``get_circuit_error_propagation_table``), so that it is a unitary circuit, with noise, acting on
  ``|0...0>``, followed by measurements.  A *location* is the index of an instruction in the
  rewritten circuit.
* The *Clifford skeleton* ``D`` of the circuit is its noiseless unitary with every T gate deleted,
  and ``D_{>t}`` is the part of the skeleton after location ``t``.

Each target group of a stochastic Pauli noise instruction, such as ``DEPOLARIZE1(p) 0 1``, is an
independent noise channel, which applies one Pauli string, chosen at random.  A *circuit error* is
one outcome of one channel whose Pauli string is not the identity.  A *fault* of the circuit is a
set of its circuit errors that occur together, at most one of each channel, since the outcomes of a
channel are mutually exclusive.  In ``qldpc.circuits.certify_bounded_fault_propagation``, a fault is
instead a set of error mechanisms of a detector error model (see :guide:`Faults
<circuits/certification/fault_propagation.md#sec-faults>`).

Let T gate ``j`` at location ``τ_j`` rotate about the axis ``a_j``.  Its *end-frame axis* is
``a'_j = D_{>τ_j} a_j D_{>τ_j}†``, so that ``D_{>τ_j} R_{π/4}(a_j) = R_{π/4}(a'_j) D_{>τ_j}``.  Let
a circuit error apply the Pauli string ``E`` at location ``t``.  The operator ``E'`` that it leaves
at the end of the noiseless circuit follows in three steps:

1. Moving every T gate after ``t`` to the end in this way writes the noiseless unitary ``U_{>t}``
   of the circuit after ``t`` as ``U_{>t} = W_{>t} D_{>t}``, where ``W_{>t}`` applies, in order,
   the π/4 rotations about the end-frame axes of those T gates.  So
   ``E' = U_{>t} E U_{>t}† = W_{>t} P W_{>t}†``, where ``P = D_{>t} E D_{>t}†`` is the *skeleton
   Pauli string* of the circuit error: ``E`` pushed through the skeleton to the end.
2. Moving ``P`` past a rotation negates the axis of the rotation if ``P`` anticommutes with the
   axis, and leaves the rotation unchanged otherwise.  So ``E' = P W'_{>t} W_{>t}†``, where
   ``W'_{>t}`` is ``W_{>t}`` with the axes that anticommute with ``P`` negated.  Hence ``E'`` is
   ``P`` times an operator that depends only on the *flip set* ``L`` of the circuit error: the T
   gates after ``t`` whose end-frame axes anticommute with ``P``.
3. When the end-frame axes of the T gates after ``t`` commute with each other, the rotations about
   the axes outside ``L`` cancel in ``W'_{>t} W_{>t}†``, and each T gate ``l`` in ``L`` contributes
   ``R_{π/4}(-a'_l) R_{π/4}(a'_l)† = R_{π/2}(-a'_l)``.  So
   ``E' ∝ P · ∏_{l ∈ L} R_{π/2}(-a'_l)``.

A fault leaves the product of the operators of its circuit errors, with later circuit errors to the
left.  When all end-frame axes commute, the operator of a fault follows in two more steps:

4. Let two circuit errors of a fault, at locations ``t_1 ≤ t_2``, have skeleton Pauli strings
   ``P_1`` and ``P_2`` and flip sets ``L_1`` and ``L_2``.  ``L_2`` holds only T gates after ``t_2``,
   and so after ``t_1``, so an axis in ``L_2`` anticommutes with ``P_1`` exactly when it is in
   ``L_1``.  Hence moving ``P_1`` to the left, past the π/2 rotations about the axes in ``L_2``,
   negates exactly the axes in ``L_1 ∩ L_2``, and the two π/2 rotations about each such axis
   cancel.
5. So the fault leaves ``P_F · ∏_{l ∈ L_F} R_{π/2}(-a'_l)`` up to a phase, where ``P_F`` is the
   product of the skeleton Pauli strings of its circuit errors and ``L_F`` is the symmetric
   difference of their flip sets.  The commutation bits of ``P_F`` and the flip set ``L_F`` are
   the sums modulo 2 of those of its circuit errors.

``get_circuit_error_propagation_table`` computes the table with a forward pass over the skeleton and
one backward sweep, like the one with which stim computes detector error models.  Stim's detector
error models cannot provide these bits.  They require deterministic detectors, but a measurement of
an end-frame axis need not be deterministic.  They also merge circuit errors whose detector and
observable bits are equal, which this table keeps apart.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import TypeVar

import numpy as np
import numpy.typing as npt
import stim

from qldpc._binary import get_num_words, pack_bits, trailing_zeros_word, unpack_bits
from qldpc._compilation import always_compiled
from qldpc.experimental.objects import _packed_circuits
from qldpc.experimental.objects import _packed_paulis as packed

from .._circuit_errors import get_circuit_errors
from ..transforms.deferred_measurement import _to_deferred_measurement_form_with_sources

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
    after ``t`` (see the module docstring).  Since a circuit error whose skeleton Pauli string
    anticommutes with the end-frame axis of a later T gate leaves ``P`` times rotations about
    end-frame axes, its bits with the detectors and observables need not
    say whether it flips them.  The bit of T gate ``j`` and a column ``O`` is 1 if ``a'_j``
    anticommutes with ``O``, so the bits of the T gates with the T columns form the commutation
    matrix of the end-frame axes.  Bits are stored in 64-bit words, with column ``c`` in bit
    ``c % 64`` of word ``c // 64`` of each row.

    The circuit errors are in the order of their noise instructions, then of the target groups of
    each instruction, then of the outcomes of each channel in the order of the arguments of
    ``PAULI_CHANNEL_1`` or ``PAULI_CHANNEL_2`` (``X, Y, Z`` or ``IX, IY, IZ, XI, ..., ZZ``).  The
    table refers to a circuit error by its index in this order, and ``get_error_pauli`` gives its
    Pauli string ``E``.

    ``channel_sources`` locates the channels of ``circuit`` in the input circuit ``C`` of
    ``get_circuit_error_propagation_table``.  It is indexed by channel, not by circuit error: a
    channel can have several circuit errors, as a ``DEPOLARIZE1`` channel does, or none, as a
    channel of probability zero does.  Circuit error ``e`` comes from the target group
    ``channel_sources[error_channels[e]]`` of ``C``.  Each of these *sources* is a pair
    ``(path, group)`` of zero-based indices:

    * ``path`` starts with the index ``i`` of an instruction ``C[i]``.  Stim fuses consecutive
      compatible instructions when it builds a circuit, so ``i`` need not count the lines of the
      text of ``C``.  While the instruction is a ``REPEAT`` block, the path continues with an
      iteration of the block and the index of an instruction in its body.
    * ``group`` is an index into the ``target_groups()`` of the instruction that ``path`` reaches.

    For example, ``((2, 1, 0), 3)`` is the fourth target group of the first instruction in the body
    of the block ``C[2]``, in its second iteration.  If the instruction of a source is noise, the
    channel applies the same outcomes to the same qubits as its target group.  If it is a
    measurement, the channel is the ``X_ERROR`` that replaces its readout error, which flips the
    record of its target group, and may act on a fresh ancilla qubit.

    The *signature* of a circuit error is its row with its bits in the columns of earlier T gates
    set to 0, since only later T gates act on its Pauli string.  The T bits of its signature are
    its flip set.  ``get_merged_circuit_errors`` groups circuit errors with equal rows and equal
    signatures, which are interchangeable in faults.  Sets of circuit errors whose output
    signatures (``output_signature_bits``) have equal sums modulo 2 leave the same state up to a
    global phase.

    Printing a table shows the signature of each circuit error, one line per circuit error:
    ``error(p)`` followed by the labels of the columns whose bits are 1.  The printout borrows only
    the syntax of a stim detector error model.  Unlike a detector error model:

    * it does not merge circuit errors;
    * it has T and S columns, which detector error models lack;
    * its ``D`` and ``L`` labels mark the bits defined above, which need not be flips;
    * a line without labels can still change the output, since a signature drops the bits of earlier
      T gates.

    Rewriting a reset moves the previous state of the qubit, with any error that the reset does not
    erase, onto a fresh ancilla qubit (see ``transforms.defer_resets``).  It does not do so if the
    only instructions that have acted on the qubit are noise that resets erase.  Nothing acts on
    such an ancilla qubit afterward, and it is never measured; it is *discarded*.  The qubits that
    hold the output of the input circuit are those that are neither measured nor discarded.  Columns
    and Pauli strings act on all qubits of ``circuit``, including the discarded qubits and the fresh
    ancilla qubits that rewriting adds for measurements.

    Tables are made by ``get_circuit_error_propagation_table``, and own their arrays, which are
    read-only.  Their fields ``circuit``, ``end_frame_t_axes``, and ``skeleton_stabilizers`` hold
    mutable stim objects, which must not be modified.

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
        channel_sources: The source ``(path, group)`` of each channel of ``circuit``, indexed by
            channel number (see above).
    """

    circuit: stim.Circuit = dataclasses.field(repr=False)
    error_locations: npt.NDArray[np.int64]
    error_channels: npt.NDArray[np.int64]
    error_probabilities: npt.NDArray[np.float64]
    packed_error_bits: npt.NDArray[np.uint64]
    t_locations: npt.NDArray[np.int64]
    end_frame_t_axes: tuple[stim.PauliString, ...] = dataclasses.field(repr=False)
    packed_t_gate_bits: npt.NDArray[np.uint64]
    skeleton_stabilizers: tuple[stim.PauliString, ...] = dataclasses.field(repr=False)
    packed_skeleton_paulis: npt.NDArray[np.uint64]
    discarded_qubits: tuple[int, ...]
    # the Pauli string E of each circuit error, packed as packed_skeleton_paulis
    _packed_error_paulis: npt.NDArray[np.uint64] = dataclasses.field(repr=False)
    channel_sources: tuple[tuple[tuple[int, ...], int], ...] = dataclasses.field(repr=False)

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

    @functools.cached_property
    def output_signature_bits(self) -> npt.NDArray[np.bool_]:
        """The output signatures of the circuit errors, which determine the states that they leave.

        The *output signature* of a circuit error is its *T part* followed by its *S part*.  The T
        part is its bits in the T columns, with those of later T gates set to 0.  The S part is its
        bits in the S columns.  Unlike its signature, it keeps the bits of earlier T gates rather
        than later ones, and has no D or L bits.  The array has the shape
        ``(num_circuit_errors, num_t_gates + n)`` for the ``n`` qubits of ``circuit``, is read-only,
        and is computed once.

        The state that a set of circuit errors leaves is the state of the qubits of ``circuit``
        before its terminal measurements when those circuit errors, and no others, occur.  Two sets
        whose output signatures have equal sums modulo 2 leave the same state up to a global phase.
        Unlike steps 3 to 5 of the module docstring, this holds whether or not the end-frame axes
        commute.  In particular, removing a circuit error whose output signature is 0 from a fault
        leaves its state unchanged up to a global phase, and so does replacing a circuit error by
        another of equal output signature from a channel that the rest of the fault does not use.
        The other members of its class in ``get_merged_circuit_errors`` have equal output
        signatures.  The converse fails: in the circuit ``S[T] 0`` on ``|0>``, an ``X`` circuit
        error just before the T gate and one just after it both leave ``|1>`` up to phase, though
        their output signatures differ.

        The claim follows in two steps, with the notation of the module and class docstrings.  Let
        ``W_{(s, t]}`` apply, in order, the π/4 rotations about the end-frame axes of the T gates
        after location ``s`` and up to location ``t``, and let ``W_{≤t}`` and ``W_{>t}`` apply
        those up to ``t`` and after ``t``.

        1. Let the circuit errors apply ``E_1, ..., E_k`` at locations ``t_1 ≤ ... ≤ t_k``, with
           skeleton Pauli strings ``P_i = D_{>t_i} E_i D_{>t_i}†``.  As in step 1 of the module
           docstring, ``D_{>t} U_{(s, t]} = W_{(s, t]} D_{>s}`` for the noiseless unitary
           ``U_{(s, t]}`` of the circuit between ``s`` and ``t``, where ``D_{>s} = D`` for ``s``
           before the circuit and ``D_{>t}`` is the identity for ``t`` at its end.  So the state
           is ``W_{>t_k} P_k W_{(t_{k-1}, t_k]} ··· P_1 W_{≤t_1} D|0>``.
        2. Moving each ``P_i`` to the right, past the rotations of the T gates before ``t_i``,
           negates exactly the axes in the T part of circuit error ``i``.  So the state is
           ``W' P_k ··· P_1 D|0>`` up to phase, where ``W'`` is ``W`` with the axes in the sum of
           the T parts negated.  Since the ``S_q`` generate the stabilizers of ``D|0>``,
           ``P_k ··· P_1 D|0>`` is determined up to phase by the sum of the S parts.
        """
        num_t_gates = self.num_t_gates
        earlier = np.arange(num_t_gates) < self.num_t_gates_before[:, None]
        num_s_columns = len(self.skeleton_stabilizers)
        bits = self.error_bits
        return _read_only(
            np.concatenate(
                [bits[:, :num_t_gates] & earlier, bits[:, self.num_columns - num_s_columns :]],
                axis=1,
            )
        )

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

        If two circuit errors have equal rows, the product of their skeleton Pauli strings commutes
        with every column: with the S columns, so it stabilizes ``D|0>`` up to phase, and with the T
        columns, so it commutes with ``W`` and stabilizes the noiseless output ``W D|0>`` up to
        phase.  If they also have equal signatures, and so equal flip sets, the operators that they
        leave at the end of the circuit, alone or in a fault, differ only by that stabilizer and a
        global phase.  So replacing a circuit error of a fault by another member of its class leaves
        the same output up to a phase, though the result is a fault only if its circuit errors still
        come from distinct channels.  A fault made of two members of one class, from distinct
        channels, leaves the noiseless output unchanged up to a phase.

        In ``qldpc.circuits.certify_bounded_fault_propagation``, faults with equal signatures (flags
        and syndrome) are interchangeable, and faults with all-zero signatures can be dropped (see
        :guide:`Duplicate and zero signatures can be dropped
        <circuits/certification/fault_propagation.md#sec-dropped-signatures>`).  Neither holds for
        the signatures of circuit errors here.  For example, in a circuit on qubits 0 and 1 that
        applies ``H 0`` and then ``S[T] 0``, an ``X`` error on qubit 0 after the T gate has the
        all-zero signature of a ``Z`` error on the idle qubit 1, but changes the output.  Output
        signatures have both properties for the states that faults leave (see
        ``output_signature_bits``).

        The table caches the unpacked bits and signatures from which it computes the classes.

        Returns:
            The index of the first circuit error of each class, in increasing order, and the class
            of each circuit error, an index into the first array.
        """
        # key each circuit error by its row and the T bits of its signature, its flip set
        flip_sets = self._signature_bits[:, : self.num_t_gates]
        keys = np.concatenate([self.error_bits, flip_sets], axis=1)
        _, first, labels = np.unique(keys, axis=0, return_index=True, return_inverse=True)

        # number the classes in the order of their first circuit errors
        order = np.argsort(first)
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

    This function starts from the same rewrite into deferred-measurement form as
    ``transforms.to_deferred_measurement_form``: the rewritten circuit has no resets, has all of its
    measurements at the end, and has ``X_ERROR`` instructions in place of readout errors.  The table
    refers to the rewritten circuit (see ``CircuitErrorPropagationTable``).  Compared with the input
    circuit:

    * Its circuit errors are those of the input circuit, with one ``X_ERROR`` circuit error for each
      readout error.  They leave out outcomes of probability zero.  They also leave out each noise
      channel whose qubits are all reset before anything other than noise acts on them, since the
      resets erase that noise.  The table's ``channel_sources`` gives the target group of the input
      circuit from which the channel of each circuit error comes.
    * Rewriting can leave fewer qubits than the input has, as when it adds no qubits and the only
      instructions on the last qubits of the input are annotations, ``R`` resets, and the noise
      that those resets erase.  This function then starts the rewritten circuit with an ``I``
      instruction on the last qubit of the input, so that it keeps all qubits of the input.

    Let ``n``, ``m``, ``d``, and ``o`` be the numbers of qubits after rewriting, T gates, detectors,
    and observables, and ``c = m + d + o + n`` the number of columns.  With ``w`` the weight of the
    Pauli string of a circuit error, of the end-frame axis of a T gate, or of the axis of a π/2
    rotation, the costs in word operations are about:

    * the forward pass over the skeleton: ``n + m`` per one- or two-qubit gate, and
      ``(n + m) n / 64`` per π/2 rotation (untagged ``SPP`` and ``SPP_DAG``);
    * the backward sweep: ``(c + 2n) / 64`` per one- or two-qubit gate,
      ``n / 64 + w (c + 2n) / 64`` per π/2 rotation, and the same for each circuit error and each T
      gate, whose bits it reads off;
    * setting up the columns: about ``n c``, a bit at a time.

    A cache of recently packed circuits keeps the unitary part of the rewritten circuit, with the
    axes of its rotations, after the call returns.  Rewriting the circuit and enumerating its
    circuit errors run in Python.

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
            observable with qubit targets, a detector or observable that refers to a measurement
            before the first, ``ELSE_CORRELATED_ERROR``, heralded noise, an instruction
            that ``transforms.to_deferred_measurement_form`` does not support, or a unitary
            instruction that ``qldpc.experimental.objects.RotatedPauliString.after`` does not
            support, such as a T-tagged instruction that is not a π/4 rotation.
    """
    # rewrite the circuit, split it into packed unitary operations and terminal measurements, and
    # find the T gates among the operations
    num_input_qubits = circuit.num_qubits
    circuit, channel_sources = _to_deferred_measurement_form_with_sources(circuit)
    if circuit.num_qubits < num_input_qubits:
        # keep the last qubits of the input, which rewriting drops if it adds no qubits and only
        # annotations, R resets, and noise that those resets erase act on them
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
    num_qubit_words = get_num_words(num_qubits)
    diagonal = np.eye(num_qubits, dtype=bool)
    no_letters = np.zeros_like(diagonal)
    paulis = np.zeros((num_qubits + num_t_gates, 2 * num_qubit_words), np.uint64)
    paulis[:num_qubits] = packed.pack(no_letters, diagonal)  # Z_q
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
    # a record included twice cancels
    column_zs[num_t_gates : num_columns - num_qubits] = _get_z_supports(
        detector_and_observable_qubits, num_qubits
    )
    column_xs[num_columns - num_qubits :], column_zs[num_columns - num_qubits :] = packed.unpack(
        packed_stabilizers, num_qubits
    )

    # The sweep keeps a qubit row for each letter X_q and Z_q:
    # - qubit_rows[q, 0] and qubit_rows[q, 1] hold the bits with which X_q and Z_q, applied at the
    #   current position (see _sweep_backward) and pushed through the rest of the skeleton,
    #   anticommute with the table's columns and with 2 num_qubits extra columns;
    # - the extra columns are the Z_q of all qubits, then the X_q of all qubits, so they give the X
    #   and Z bits of the Pauli string pushed to the end;
    # - the table's columns take the first num_column_words words of a row and the extra columns
    #   the rest, so the bits of a Pauli string are its table bits followed by its packed words;
    # - at the end, X_q anticommutes with the columns that have Z or Y on q and with the extra
    #   column Z_q, and Z_q with the columns that have X or Y on q and with the extra column X_q.
    num_column_words = get_num_words(num_columns)
    num_row_words = num_column_words + 2 * num_qubit_words
    qubit_rows = np.zeros((num_qubits, 2, num_row_words), dtype=np.uint64)
    qubit_rows[:, 0, :num_column_words] = pack_bits(np.ascontiguousarray(column_zs.T, np.uint8))
    qubit_rows[:, 1, :num_column_words] = pack_bits(np.ascontiguousarray(column_xs.T, np.uint8))
    qubit_rows[:, 0, num_column_words:] = packed.pack(diagonal, no_letters)  # X_q
    qubit_rows[:, 1, num_column_words:] = packed.pack(no_letters, diagonal)  # Z_q

    # enumerate the circuit errors, then sweep back through the skeleton, reading off the bits of
    # their Pauli strings at their locations and of the end-frame axes of the T gates at the end
    errors = get_circuit_errors(circuit)
    num_errors = len(errors)
    error_paulis, _ = packed.from_stim_strings(
        [stim.PauliString(dict(zip(error.qubits, error.letters))) for error in errors], num_qubits
    )
    error_locations = np.array([error.location for error in errors], dtype=np.int64)
    pauli_strings = np.concatenate([error_paulis, packed_end_frame_axes])
    pauli_positions = np.concatenate(
        [
            num_operations_before[error_locations],
            np.full(num_t_gates, len(packed_circuit.operation_types), dtype=np.int64),
        ]
    )
    pauli_bits = np.zeros((len(pauli_strings), num_row_words), dtype=np.uint64)
    _sweep_backward(
        qubit_rows,
        pauli_strings,
        pauli_positions,
        pauli_bits,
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
        packed_error_bits=_read_only(pauli_bits[:num_errors, :num_column_words].copy()),
        t_locations=_read_only(operation_locations[t_operations]),
        end_frame_t_axes=packed.to_stim_strings(
            packed_end_frame_axes, phases[num_qubits:], num_qubits
        ),
        packed_t_gate_bits=_read_only(pauli_bits[num_errors:, :num_column_words].copy()),
        skeleton_stabilizers=packed.to_stim_strings(
            packed_stabilizers, phases[:num_qubits], num_qubits
        ),
        packed_skeleton_paulis=_read_only(pauli_bits[:num_errors, num_column_words:].copy()),
        discarded_qubits=tuple(
            qubit for qubit in range(num_input_qubits, num_qubits) if qubit not in measured_qubits
        ),
        _packed_error_paulis=_read_only(error_paulis),
        channel_sources=channel_sources,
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
            # the packed circuit has one operation for each target group of the instruction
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
        ValueError: If an observable has qubit targets, or a detector or observable refers to a
            measurement before the first.
    """
    record_qubits: list[int] = []
    detectors: list[list[int]] = []
    observables: dict[int, list[int]] = {}

    def get_record_qubits(instruction: stim.CircuitInstruction) -> list[int]:
        lookbacks = [target.value for target in instruction.targets_copy()]
        if any(-lookback > len(record_qubits) for lookback in lookbacks):
            raise ValueError(f"A record refers to a measurement before the first: {instruction}")
        return [record_qubits[len(record_qubits) + lookback] for lookback in lookbacks]

    for instruction in circuit:
        name = instruction.name
        targets = instruction.targets_copy()
        if name == "M":
            record_qubits.extend(target.value for target in targets)
        elif name == "DETECTOR":
            detectors.append(get_record_qubits(instruction))
        elif name == "OBSERVABLE_INCLUDE":
            if not all(target.is_measurement_record_target for target in targets):
                raise ValueError(f"Observables with qubit targets are not supported: {instruction}")
            observables.setdefault(int(instruction.gate_args_copy()[0]), []).extend(
                get_record_qubits(instruction)
            )
    num_observables = max(observables, default=-1) + 1
    return (
        set(record_qubits),
        detectors,
        [observables.get(index, []) for index in range(num_observables)],
    )


def _get_z_supports(qubit_lists: Sequence[Sequence[int]], num_qubits: int) -> npt.NDArray[np.bool_]:
    """The supports of the products of ``Z`` on lists of qubits; a repeated qubit cancels."""
    zs = np.zeros((len(qubit_lists), num_qubits), dtype=bool)
    for row, qubits in enumerate(qubit_lists):
        for qubit in qubits:
            zs[row, qubit] ^= True
    return zs


def _read_only(array: _Array) -> _Array:
    """Make an array read-only, and return it."""
    array.flags.writeable = False
    return array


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
    pauli_strings: npt.NDArray[np.uint64],
    pauli_positions: npt.NDArray[np.int64],
    pauli_bits: npt.NDArray[np.uint64],
    operation_types: npt.NDArray[np.int64],
    operation_qubits: npt.NDArray[np.int64],
    operation_indices: npt.NDArray[np.int64],
    rotation_axes: npt.NDArray[np.uint64],
    conjugation_table_images: npt.NDArray[np.int64],
) -> None:
    """Pull qubit rows back through the Clifford skeleton, and read off the bits of Pauli strings.

    A *position* is a point between the operations of the packed circuit, numbered by the count of
    operations before it.  The *qubit rows* ``qubit_rows[q, 0]`` and ``qubit_rows[q, 1]`` hold the
    bits with which ``X_q`` and ``Z_q``, applied at the current position and pushed through the rest
    of the skeleton, anticommute with the columns of the qubit rows (the table's columns and the
    extra columns that ``get_circuit_error_propagation_table`` adds), and the sweep starts with
    their values at the end of the circuit.  When the sweep reaches the position
    ``pauli_positions[i]`` of the packed Pauli string ``pauli_strings[i]``, it sets
    ``pauli_bits[i]`` to the bits of the string, which are the XOR of the qubit rows of its letters
    (see ``_read_off_pauli``).  The positions must not decrease with ``i``.

    The sweep skips π/4 rotations.  The other arguments are the arrays of a
    ``_packed_circuits.PackedCircuit``, without its axis phases, which do not affect commutation,
    followed by the images of the shared conjugation tables of
    ``_packed_paulis.get_conjugation_tables``.
    """
    num_row_words = qubit_rows.shape[2]
    new_rows = np.empty((4, num_row_words), dtype=np.uint64)  # X and Z rows of 2 gate qubits
    syndrome = np.empty(num_row_words, dtype=np.uint64)
    index = len(pauli_positions) - 1
    for position in range(len(operation_types), -1, -1):
        # read off the bits of the Pauli strings at this position
        while index >= 0 and pauli_positions[index] == position:
            _read_off_pauli(qubit_rows, pauli_strings[index], pauli_bits[index])
            index -= 1
        if position == 0:
            break

        # pull the rows back through the operation before this position
        operation_type = operation_types[position - 1]
        operation_index = operation_indices[position - 1]
        if operation_type == _packed_circuits.S_ROTATION:
            _pull_back_through_s_rotation(qubit_rows, rotation_axes[operation_index], syndrome)
        elif operation_type == _packed_circuits.LOCAL_GATE:
            gate_qubits = _packed_circuits.get_gate_qubits(operation_qubits, position - 1)
            images = conjugation_table_images[operation_index]
            _pull_back_through_gate(qubit_rows, gate_qubits, images, new_rows)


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
    for letter in range(2):
        for word in range(num_qubit_words):
            remaining = pauli[letter * num_qubit_words + word]
            while remaining:
                qubit = 64 * word + int(trailing_zeros_word(remaining))
                out ^= qubit_rows[qubit, letter]
                remaining &= remaining - np.uint64(1)


@always_compiled(inline=True)
def _pull_back_through_s_rotation(
    qubit_rows: npt.NDArray[np.uint64],
    axis: npt.NDArray[np.uint64],
    syndrome: npt.NDArray[np.uint64],
) -> None:
    """Pull the qubit rows back through a π/2 rotation about a Pauli string ``a``.

    The rotation maps a Pauli string ``v`` to ``v`` if ``v`` commutes with ``a``, and to ``a v`` up
    to phase otherwise (a symplectic transvection).  So the row of ``X_q`` or ``Z_q`` gains the bits
    of ``a`` with the columns (the *syndrome* of ``a``) if ``a`` anticommutes with that letter.
    """
    num_qubit_words = len(axis) // 2
    _read_off_pauli(qubit_rows, axis, syndrome)
    for letter in range(2):
        for word in range(num_qubit_words):
            # X_q anticommutes with a if a has a Z bit on q, and Z_q if a has an X bit on q
            remaining = axis[(1 - letter) * num_qubit_words + word]
            while remaining:
                qubit = 64 * word + int(trailing_zeros_word(remaining))
                qubit_rows[qubit, letter] ^= syndrome
                remaining &= remaining - np.uint64(1)


@always_compiled(inline=True)
def _pull_back_through_gate(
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
    num_gate_qubits = len(gate_qubits)
    for generator in range(2 * num_gate_qubits):
        image = images[1 << generator]
        new_rows[generator] = 0
        for bit in range(2 * num_gate_qubits):
            if (image >> bit) & 1:
                qubit, letter = gate_qubits[bit % num_gate_qubits], bit // num_gate_qubits
                new_rows[generator] ^= qubit_rows[qubit, letter]
    for generator in range(2 * num_gate_qubits):
        qubit, letter = gate_qubits[generator % num_gate_qubits], generator // num_gate_qubits
        qubit_rows[qubit, letter] = new_rows[generator]
