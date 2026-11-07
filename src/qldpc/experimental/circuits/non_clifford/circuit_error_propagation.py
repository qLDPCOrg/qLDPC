# SPDX-License-Identifier: Apache-2.0

"""Commutation bits that describe how the circuit errors of Clifford+T circuits reach their end.

The operator that a fault of a noisy Clifford+T circuit leaves on the output of the circuit is
determined by a few commutation bits of each of its circuit errors.
``get_circuit_error_propagation_table`` computes these bits for all circuit errors of a circuit at
once, as a ``CircuitErrorPropagationTable``, which is the starting point for analyzing the faults of
the circuit.

Following tsim, T gates and other π/4 rotations about Pauli strings are encoded as ``S``,
``S_DAG``, ``SPP``, and ``SPP_DAG`` instructions with the tag ``T``, as described in the docstring
of ``qldpc.experimental.objects.RotatedPauliString``.  As there, the rotation by an angle ``θ``
about a Hermitian Pauli string ``a`` is ``R_θ(a) = exp(-iθa/2)``, so that
``R_{π/4}(a)² = R_{π/2}(a)``.  Here a *T gate* is one π/4 rotation: each target group of a T-tagged
instruction is a T gate.  A *location* is the index of an instruction in the flattened circuit.
The *Clifford skeleton* ``D`` of a circuit is its noiseless unitary with every T gate deleted, and
``D_{>t}`` is the part of the skeleton after location ``t``.

Each target group of a stochastic Pauli noise instruction, such as ``DEPOLARIZE1(p) 0 1``, is an
independent noise channel, which applies one Pauli string, chosen at random.  A *circuit error* is
one outcome of one channel whose Pauli string is not the identity.  A *fault* of the circuit is a
set of its circuit errors that occur together, at most one of each channel, since the outcomes of a
channel are mutually exclusive.  Faults of detector error models, in
``qldpc/circuits/certification/fault_propagation.md``, are sets of error mechanisms instead.

Let T gate ``j`` at location ``τ_j`` rotate about the axis ``a_j``.  Its *end-frame axis* is
``a'_j = D_{>τ_j} a_j D_{>τ_j}†``, so that ``D_{>τ_j} R_{π/4}(a_j) = R_{π/4}(a'_j) D_{>τ_j}``.
Moving every T gate after location ``t`` to the end in this way writes the noiseless unitary
``U_{>t}`` of the circuit after location ``t`` as ``U_{>t} = W_{>t} D_{>t}``, where ``W_{>t}``
applies, in order, the π/4 rotations about the end-frame axes of those T gates.  So a circuit error
that applies the Pauli string ``E`` at location ``t`` leaves the operator
``E' = U_{>t} E U_{>t}† = W_{>t} P W_{>t}†`` at the end of the noiseless circuit, where
``P = D_{>t} E D_{>t}†`` is its *skeleton Pauli string*: ``E`` pushed through the skeleton to the
end.  Moving ``P`` past a rotation negates the axis of the rotation if ``P`` anticommutes with the
axis, and leaves the rotation unchanged otherwise.  So ``E'`` is ``P`` times an operator that
depends only on the *flip set* of the circuit error: the T gates after ``t`` whose end-frame axes
anticommute with ``P``.

For an axis ``a`` that anticommutes with ``P``, ``R_{π/4}(a) P R_{π/4}(a)† = P R_{π/2}(-a)``.  When
the end-frame axes commute with each other, the rotations about the other axes cancel, so
``E' ∝ P · ∏_{l ∈ L} R_{π/2}(-a'_l)``, where ``L`` is the flip set.  A fault leaves the product of
the operators of its circuit errors in time order, which is ``P_F · ∏_{l ∈ L_F} R_{π/2}(-a'_l)`` up
to a phase, where ``P_F`` is the product of their skeleton Pauli strings and ``L_F`` is the
symmetric difference of their flip sets.  So the commutation bits of ``P_F`` and the flip set
``L_F`` of a fault are the sums modulo 2 of those of its circuit errors.

A ``CircuitErrorPropagationTable`` holds the commutation bits of the skeleton Pauli strings of all
circuit errors, and of the end-frame axes, with Pauli operators at the end of the circuit: the
end-frame axes, the detectors and observables, and the stabilizers of the output of the skeleton.
``get_circuit_error_propagation_table`` computes them with a forward pass over the skeleton and one
backward sweep, like the one with which stim computes detector error models.  Stim's detector error
models do not provide these bits, for two reasons.  The end-frame axes are not deterministic
measurements of the output of the skeleton, so stim rejects them as detectors, or, if gauge
detectors are allowed, reports them as ``error(0.5)`` mechanisms without the bits of the circuit
errors.  Detector error models also merge circuit errors with equal effects, which loses the bits
and the channel of each circuit error.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TypeVar

import numpy as np
import numpy.typing as npt
import stim

from qldpc._binary import trailing_zeros_word, unpack_bits
from qldpc._compilation import always_compiled
from qldpc.experimental.objects import _packed_circuits
from qldpc.experimental.objects import _packed_paulis as packed

from .. import transforms
from .._circuit_errors import BITS_TO_LETTER, LETTER_BITS, CircuitError, get_circuit_errors

_Array = TypeVar("_Array", bound=npt.NDArray[np.generic])

####################################################################################################
# propagation tables


@dataclasses.dataclass(frozen=True, eq=False)
class CircuitErrorPropagationTable:
    """Commutation bits of the circuit errors and T gates of a circuit, propagated to its end.

    The bits refer to the rewritten circuit ``circuit`` of ``get_circuit_error_propagation_table``.
    The table's *columns* are Pauli operators at the end of the circuit, before its terminal
    measurements, in this order:

    1. ``T0, T1, ...``: the end-frame axes ``a'_j`` of the T gates, in the order in which they act.
    2. ``D0, D1, ...``: the detectors, each the product of ``Z`` on the qubits of its measurement
       records.
    3. ``L0, L1, ...``: the observables, in the same way.
    4. ``S0, S1, ...``: the stabilizers ``S_q = D Z_q D†`` of the output ``D|0>`` of the Clifford
       skeleton ``D``, for each qubit ``q``.  The noiseless circuit prepares ``W D|0>``, where
       ``W = R_{π/4}(a'_m) ··· R_{π/4}(a'_1)`` applies the rotations about the end-frame axes, so
       its stabilizers are the operators ``W S_q W†``, which need not be Pauli strings.

    The table has a *row* of bits for each T gate and for each circuit error of ``circuit``.  The
    bit of a circuit error and a column ``O`` is 1 if its skeleton Pauli string
    ``P = D_{>t} E D_{>t}†`` anticommutes with ``O``, and 0 otherwise.  The bit of T gate ``j`` and
    a column ``O`` is 1 if ``a'_j`` anticommutes with ``O``, so the bits of the T gates with the T
    columns form the commutation matrix of the end-frame axes.  The circuit errors are in the order
    of their noise instructions, then of the target groups of each instruction, then of the outcomes
    of each channel in the order of the instruction's arguments.  The table refers to a circuit
    error by its index in this order, and ``get_error_pauli`` gives its Pauli string ``E``.

    A circuit error meets only the T gates after it, and its *signature* is its row without the T
    gates before it, so the T bits of its signature are its flip set.  If two circuit errors have
    equal rows, the product of their skeleton Pauli strings commutes with every column: with the S
    columns, so it stabilizes ``D|0>`` up to phase, and with the T columns, so it commutes with
    ``W`` and stabilizes the noiseless output ``W D|0>`` up to phase.  If they also have equal
    signatures, and so equal flip sets, the operators that they leave at the end of the circuit,
    alone or in a fault, differ only by that stabilizer and a global phase.  So such circuit errors
    are interchangeable in faults, like primitive faults with equal signatures in
    ``qldpc/circuits/certification/fault_propagation.md``, and ``get_merged_circuit_errors`` groups
    them.  Equal signatures alone do not suffice: in ``H 0``, ``S[T] 0``, an ``X`` error on qubit 0
    after the T gate has an all-zero signature, but changes the output.

    Bits are stored in 64-bit words, with column ``c`` in bit ``c % 64`` of word ``c // 64`` of
    each row.

    Printing a table shows the signature of each circuit error, one line per circuit error:
    ``error(p)`` followed by the labels of the columns whose bits are 1, in the syntax of a stim
    detector error model.  The syntax is only a presentation: the printout does not merge circuit
    errors, and the S columns appear even for Clifford circuits.

    Rewriting a reset of a qubit that something has acted on moves the previous state of the qubit,
    with any error on it, onto a fresh *discarded* qubit, which nothing acts on afterward and which
    is never measured (see ``transforms.defer_resets``).  The qubits that hold the output of the
    input circuit are those that are neither measured nor discarded.  Columns and Pauli strings act
    on all qubits of ``circuit``, including the discarded qubits and the fresh qubits that rewriting
    adds for mid-circuit measurements.

    A table owns its arrays, which are read-only.  Its circuit and Pauli strings are mutable stim
    objects, which must not be modified.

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
        t_axes: The axis ``a_j`` of each T gate, with its sign, where it is in the circuit.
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
    t_axes: tuple[stim.PauliString, ...]
    end_frame_t_axes: tuple[stim.PauliString, ...]
    packed_t_gate_bits: npt.NDArray[np.uint64]
    skeleton_stabilizers: tuple[stim.PauliString, ...]
    packed_skeleton_paulis: npt.NDArray[np.uint64]
    discarded_qubits: tuple[int, ...]
    # the supports of the Pauli strings of the circuit errors (see _get_supports)
    _error_qubits: npt.NDArray[np.int64]
    _error_letters: npt.NDArray[np.int64]
    _error_starts: npt.NDArray[np.int64]

    @property
    def num_circuit_errors(self) -> int:
        """The number of circuit errors."""
        return len(self.error_locations)

    @property
    def num_t_gates(self) -> int:
        """The number of T gates, counting each target group of a T-tagged instruction."""
        return len(self.t_axes)

    @property
    def num_detectors(self) -> int:
        """The number of detectors of ``circuit``."""
        return self.circuit.num_detectors

    @property
    def num_observables(self) -> int:
        """The number of observables of ``circuit``."""
        return self.circuit.num_observables

    @property
    def num_t_before(self) -> npt.NDArray[np.int64]:
        """For each circuit error, the number of T gates before its location."""
        return np.searchsorted(self.t_locations, self.error_locations).astype(np.int64)

    @property
    def num_columns(self) -> int:
        """The number of columns: T gates, detectors, observables, and skeleton stabilizers."""
        return (
            self.num_t_gates
            + self.num_detectors
            + self.num_observables
            + len(self.skeleton_stabilizers)
        )

    @property
    def column_labels(self) -> list[str]:
        """The labels of the columns, such as ``T0``, ``D0``, ``L0``, and ``S0``, in order."""
        counts = (
            self.num_t_gates,
            self.num_detectors,
            self.num_observables,
            len(self.skeleton_stabilizers),
        )
        return [
            f"{prefix}{index}" for prefix, count in zip("TDLS", counts) for index in range(count)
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
        pauli = stim.PauliString(self.circuit.num_qubits)
        for entry in range(self._error_starts[index], self._error_starts[index + 1]):
            pauli[int(self._error_qubits[entry])] = BITS_TO_LETTER[self._error_letters[entry]]
        return pauli

    def get_merged_circuit_errors(
        self,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Classes of interchangeable circuit errors: those with equal rows and equal signatures.

        Circuit errors in one class leave the same operator at the end of the circuit, up to a
        global phase and a Pauli stabilizer of the noiseless output.  So replacing a circuit error
        of a fault by another member of its class leaves the same output up to a phase, though the
        result is a fault only if its circuit errors still come from distinct channels.  Two
        members of one class from distinct channels leave the noiseless output unchanged up to a
        phase.

        Returns:
            The index of the first circuit error of each class, in increasing order, and the class
            of each circuit error, an index into the first array.
        """
        # key each circuit error by its row and the T bits of its signature, its flip set
        bits = self.error_bits
        flip_sets = bits[:, : self.num_t_gates] & (
            np.arange(self.num_t_gates) >= self.num_t_before[:, None]
        )
        keys = np.concatenate([bits, flip_sets], axis=1)
        _, first, labels = np.unique(keys, axis=0, return_index=True, return_inverse=True)

        # number the classes in the order of their first circuit errors
        order = np.argsort(first, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        return first[order].astype(np.int64), ranks[labels.reshape(-1)].astype(np.int64)

    def __str__(self) -> str:
        labels = self.column_labels
        lines = []
        for probability, bits, num_t_before in zip(
            self.error_probabilities, self.error_bits, self.num_t_before
        ):
            # T columns come first, so the filter skips the T gates before the circuit error
            columns = [column for column in np.flatnonzero(bits) if column >= num_t_before]
            lines.append(
                " ".join([f"error({float(probability)!r})"] + [labels[c] for c in columns])
            )
        return "\n".join(lines)


def get_circuit_error_propagation_table(circuit: stim.Circuit) -> CircuitErrorPropagationTable:
    """Compute the commutation bits of the circuit errors and T gates of a Clifford+T circuit.

    The circuit is first rewritten in deferred-measurement form by
    ``transforms.to_deferred_measurement_form``, which removes resets, moves all measurements to the
    end, and turns readout errors into ``X_ERROR`` instructions.  The table refers to the rewritten
    circuit (see ``CircuitErrorPropagationTable``), whose circuit errors are those of the input
    circuit, except for noise whose qubits are all reset next, which the resets erase.

    With ``n`` qubits after rewriting, ``m`` T gates, ``d`` detectors, ``o`` observables,
    ``c = m + d + o + n`` columns, and ``w`` the weight of the Pauli string of a circuit error or of
    the axis of a rotation, the costs in word operations are about:

    * the forward pass over the skeleton: ``n + m`` per local gate, and ``(n + m) n / 64`` per π/2
      rotation (untagged ``SPP``);
    * the backward sweep: ``(c + 2n) / 64`` per local gate, ``n / 64 + w (c + 2n) / 64`` per π/2
      rotation, and ``w (c + 2n) / 64`` per circuit error and per T gate, visiting only the qubits
      on which the Pauli string or axis acts;
    * setting up the columns: ``n c / 64``, with temporary boolean arrays of ``2 n c`` bytes.

    Enumerating circuit errors and rewriting the circuit run in Python, at a cost per instruction
    and per circuit error.

    Args:
        circuit: A noisy Clifford+T circuit, with T gates encoded as described in the module
            docstring.  Its noise instructions may be ``X_ERROR``, ``Y_ERROR``, ``Z_ERROR``,
            ``DEPOLARIZE1``, ``DEPOLARIZE2``, ``PAULI_CHANNEL_1``, ``PAULI_CHANNEL_2``, ``E``
            (``CORRELATED_ERROR``), ``I_ERROR``, and ``II_ERROR``, and its measurements may have
            readout errors.

    Returns:
        The propagation table of the rewritten circuit.

    Raises:
        ValueError: If the circuit has an observable with qubit targets, ``ELSE_CORRELATED_ERROR``
            or heralded noise, or an instruction that ``transforms.to_deferred_measurement_form`` or
            the parsing of T gates does not support.
    """
    # rewrite the circuit, split it into its packed unitary operations and its terminal
    # measurements, and find the T gates among the operations
    num_input_qubits = circuit.num_qubits
    circuit = transforms.to_deferred_measurement_form(circuit)
    num_qubits = circuit.num_qubits
    (
        packed_circuit,
        num_operations_before,
        operation_locations,
        measured_qubits,
        detectors,
        observables,
    ) = _parse(circuit)
    t_operations = np.flatnonzero(packed_circuit.operation_types == _packed_circuits.T_ROTATION)
    t_axis_indices = packed_circuit.operation_indices[t_operations]
    num_t_gates = len(t_operations)
    conjugation_tables = packed.get_conjugation_tables()

    # Propagate the T axes, and the Z operators of all qubits, forward through the skeleton, with
    # their signs, in one compiled pass, at O(1) word operations per Pauli string and local gate,
    # and O(n / 64) per Pauli string and π/2 rotation.  A stim tableau of the skeleton would give
    # the stabilizers, but the end-frame axes would need a tableau of the rest of the skeleton, or
    # a stim propagation from Python, for each T gate.
    num_words = packed.get_num_words(num_qubits)
    qubits = np.arange(num_qubits)
    qubit_words = qubits // 64
    qubit_bits = np.left_shift(np.uint64(1), (qubits % 64).astype(np.uint64))
    paulis = np.zeros((num_qubits + num_t_gates, 2 * num_words), np.uint64)
    paulis[qubits, num_words + qubit_words] = qubit_bits  # Z_q
    phases = np.zeros(num_qubits + num_t_gates, dtype=np.int64)
    _propagate_forward(
        paulis,
        phases,
        num_qubits,
        *packed_circuit.get_arrays(),
        conjugation_tables.images,
        conjugation_tables.image_phases,
    )
    stabilizers, end_frame_t_axes = paulis[:num_qubits], paulis[num_qubits:]

    # the columns, as Pauli strings at the end of the circuit
    measured_qubits_of_columns = [*detectors, *observables]
    num_columns = num_t_gates + len(measured_qubits_of_columns) + num_qubits
    column_xs = np.zeros((num_columns, num_qubits), dtype=bool)
    column_zs = np.zeros((num_columns, num_qubits), dtype=bool)
    column_xs[:num_t_gates], column_zs[:num_t_gates] = packed.unpack(end_frame_t_axes, num_qubits)
    for column, column_qubits in enumerate(measured_qubits_of_columns, start=num_t_gates):
        for qubit in column_qubits:
            column_zs[column, qubit] ^= True
    column_xs[num_columns - num_qubits :], column_zs[num_columns - num_qubits :] = packed.unpack(
        stabilizers, num_qubits
    )

    # The qubit rows of the sweep hold, for each qubit q, the bits with which X_q and Z_q at the
    # current time anticommute with the columns, and with 2n more columns, Z_q and X_q for each
    # qubit q, which give the X and Z bits of a Pauli string.  At the end, X_q anticommutes with
    # the columns that have Z or Y on q, and with the column Z_q, and Z_q with the columns that
    # have X or Y on q, and with the column X_q.  The table's columns take W_c words, so the extra
    # columns start at word W_c, and the bits of a circuit error are the words of its table bits
    # followed by the words of its packed skeleton Pauli string.
    num_column_words = packed.get_num_words(num_columns)
    num_row_words = num_column_words + 2 * num_words
    table_rows = packed.pack(column_zs.T, column_xs.T)
    rows = np.zeros((num_qubits, 2 * num_row_words), dtype=np.uint64)
    rows[:, :num_column_words] = table_rows[:, :num_column_words]
    rows[:, num_row_words : num_row_words + num_column_words] = table_rows[:, num_column_words:]
    rows[qubits, num_column_words + qubit_words] = qubit_bits  # X_q anticommutes with Z_q
    rows[qubits, num_row_words + num_column_words + num_words + qubit_words] = qubit_bits

    # The bits of a T gate are those of its end-frame axis at the end of the circuit.  The sweep
    # reads off the bits of each circuit error when it reaches the position of the error, the
    # number of operations before its noise instruction, having pulled the rows back through all
    # later operations of the skeleton; the circuit errors are in the order of their positions.
    t_gate_bits = np.zeros((num_t_gates, num_row_words), dtype=np.uint64)
    _read_off_paulis(rows, end_frame_t_axes, t_gate_bits)
    errors = get_circuit_errors(circuit)
    error_qubits, error_letters, error_starts = _get_supports(errors)
    error_locations = np.array([error.location for error in errors], dtype=np.int64)
    error_bits = np.zeros((len(errors), num_row_words), dtype=np.uint64)
    _sweep_backward(
        rows,
        error_qubits,
        error_letters,
        error_starts,
        num_operations_before[error_locations],
        error_bits,
        packed_circuit.operation_types,
        packed_circuit.operation_qubits,
        packed_circuit.operation_indices,
        packed_circuit.rotation_axes,
        conjugation_tables.images,
    )

    # convert the axes and stabilizers to stim, and assemble the read-only table
    t_phases = packed_circuit.rotation_axis_phases[t_axis_indices]
    return CircuitErrorPropagationTable(
        circuit=circuit,
        error_locations=_read_only(error_locations),
        error_channels=_read_only(np.array([error.channel for error in errors], dtype=np.int64)),
        error_probabilities=_read_only(
            np.array([error.probability for error in errors], dtype=np.float64)
        ),
        packed_error_bits=_read_only(error_bits[:, :num_column_words].copy()),
        t_locations=_read_only(operation_locations[t_operations]),
        packed_t_gate_bits=_read_only(t_gate_bits[:, :num_column_words].copy()),
        packed_skeleton_paulis=_read_only(error_bits[:, num_column_words:].copy()),
        t_axes=_to_stim(packed_circuit.rotation_axes[t_axis_indices], t_phases, num_qubits),
        end_frame_t_axes=_to_stim(end_frame_t_axes, phases[num_qubits:], num_qubits),
        skeleton_stabilizers=_to_stim(stabilizers, phases[:num_qubits], num_qubits),
        discarded_qubits=tuple(
            qubit for qubit in range(num_input_qubits, num_qubits) if qubit not in measured_qubits
        ),
        _error_qubits=_read_only(error_qubits),
        _error_letters=_read_only(error_letters),
        _error_starts=_read_only(error_starts),
    )


def _parse(
    circuit: stim.Circuit,
) -> tuple[
    _packed_circuits.PackedCircuit,
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    set[int],
    list[list[int]],
    list[list[int]],
]:
    """Split a flat circuit with terminal measurements into packed operations and measurements.

    Returns the packed circuit of the unitary instructions, the number of its operations before each
    instruction, the location of each operation, and the measurements of ``_get_measurements``.
    The unitary circuit is built from text, which is much faster than appending instructions to it.

    Raises:
        ValueError: If an observable has qubit targets.
    """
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
    locations = np.array(operation_locations, dtype=np.int64)
    return packed_circuit, num_operations_before, locations, *_get_measurements(circuit)


def _get_measurements(circuit: stim.Circuit) -> tuple[set[int], list[list[int]], list[list[int]]]:
    """The measured qubits of a flat circuit, and those of each of its detectors and observables.

    The circuit measures with ``M`` instructions only, as circuits in deferred-measurement form do.
    Returns the set of measured qubits, and the measured qubits of the records of each detector and
    of each observable, by index.

    Raises:
        ValueError: If an observable has qubit targets.
    """
    records: list[int] = []
    detectors: list[list[int]] = []
    observables: dict[int, list[int]] = {}
    for instruction in circuit:
        name = instruction.name
        targets = instruction.targets_copy()
        if name == "M":
            records.extend(target.value for target in targets)
        elif name == "DETECTOR":
            detectors.append([records[len(records) + target.value] for target in targets])
        elif name == "OBSERVABLE_INCLUDE":
            if not all(target.is_measurement_record_target for target in targets):
                raise ValueError(f"Observables with qubit targets are not supported: {instruction}")
            observable = observables.setdefault(int(instruction.gate_args_copy()[0]), [])
            observable.extend(records[len(records) + target.value] for target in targets)
    num_observables = max(observables, default=-1) + 1
    return (
        set(records),
        detectors,
        [observables.get(index, []) for index in range(num_observables)],
    )


def _get_supports(
    errors: list[CircuitError],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The qubits, letters, and starts of the supports of the Pauli strings of circuit errors.

    The letters are their X and Z bits, as in ``_circuit_errors.LETTER_BITS``.  The support of
    circuit error ``i`` has the entries ``starts[i]:starts[i + 1]``.
    """
    qubits: list[int] = []
    letters: list[int] = []
    starts = [0]
    for error in errors:
        qubits.extend(error.qubits)
        letters.extend(LETTER_BITS[letter] for letter in error.letters)
        starts.append(len(qubits))
    return (
        np.array(qubits, dtype=np.int64),
        np.array(letters, dtype=np.int64),
        np.array(starts, dtype=np.int64),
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
    rows: npt.NDArray[np.uint64],
    error_qubits: npt.NDArray[np.int64],
    error_letters: npt.NDArray[np.int64],
    error_starts: npt.NDArray[np.int64],
    error_positions: npt.NDArray[np.int64],
    error_bits: npt.NDArray[np.uint64],
    operation_types: npt.NDArray[np.int64],
    operation_qubits: npt.NDArray[np.int64],
    operation_indices: npt.NDArray[np.int64],
    rotation_axes: npt.NDArray[np.uint64],
    conjugation_table_images: npt.NDArray[np.int64],
) -> None:
    """Pull qubit rows back through the Clifford skeleton, and read off the bits of circuit errors.

    The *qubit row* ``q`` of ``rows`` holds the bits with which ``X_q`` (its first half of words)
    and ``Z_q`` (its second half) at the current time anticommute with the columns, and the sweep
    starts with their values at the end of the circuit.  Circuit error ``i`` applies the Pauli
    string whose letters ``error_letters`` on the qubits ``error_qubits``, both in the entries
    ``error_starts[i]:error_starts[i + 1]``, hold their X and Z bits as in
    ``_circuit_errors.LETTER_BITS``.  Its *position* ``error_positions[i]`` is the number of
    operations of the packed circuit before it, and positions must not decrease with ``i``.  When
    the sweep reaches the position of a circuit error, it sets the row ``error_bits[i]``, which must
    be zero, to the XOR of the halves of the qubit rows of its letters.

    The sweep skips π/4 rotations.  The other arguments are the arrays of a
    ``_packed_circuits.PackedCircuit``, without its axis phases, which do not affect commutation,
    followed by the images of the shared conjugation tables of
    ``_packed_paulis.get_conjugation_tables``.
    """
    num_words = rows.shape[1] // 2
    new_rows = np.empty((4, num_words), dtype=np.uint64)  # for the 2 qubits of a local gate
    syndrome = np.empty(num_words, dtype=np.uint64)
    error = len(error_positions) - 1
    for position in range(len(operation_types), -1, -1):
        # read off the bits of the circuit errors at this position
        while error >= 0 and error_positions[error] == position:
            for entry in range(error_starts[error], error_starts[error + 1]):
                for half in range(2):
                    if (error_letters[entry] >> half) & 1:
                        _xor_row(error_bits[error], rows, error_qubits[entry], half)
            error -= 1
        if position == 0:
            break

        # pull the rows back through the operation before this position
        operation_type = operation_types[position - 1]
        operation_index = operation_indices[position - 1]
        if operation_type == _packed_circuits.S_ROTATION:
            _undo_s_rotation(rows, rotation_axes[operation_index], syndrome)
        elif operation_type == _packed_circuits.LOCAL_GATE:
            gate_qubits = _packed_circuits.get_gate_qubits(operation_qubits, position - 1)
            _undo_gate(rows, gate_qubits, conjugation_table_images[operation_index], new_rows)


@always_compiled
def _read_off_paulis(
    rows: npt.NDArray[np.uint64], paulis: npt.NDArray[np.uint64], bits: npt.NDArray[np.uint64]
) -> None:
    """Set each row of ``bits`` to the bits of the packed Pauli string in that row of ``paulis``.

    The bits are those of ``_read_off_pauli`` with the qubit rows ``rows``.
    """
    for row in range(len(paulis)):
        _read_off_pauli(rows, paulis[row], bits[row])


@always_compiled(inline=True)
def _read_off_pauli(
    rows: npt.NDArray[np.uint64], pauli: npt.NDArray[np.uint64], out: npt.NDArray[np.uint64]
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
                _xor_row(out, rows, qubit, half)
                remaining &= remaining - np.uint64(1)


@always_compiled(inline=True)
def _undo_s_rotation(
    rows: npt.NDArray[np.uint64], axis: npt.NDArray[np.uint64], syndrome: npt.NDArray[np.uint64]
) -> None:
    """Pull the qubit rows back through a π/2 rotation about a Pauli string ``a``.

    The rotation maps a Pauli string ``v`` to ``v`` if ``v`` commutes with ``a``, and to ``a v`` up
    to phase otherwise (a symplectic transvection).  So the row of ``X_q`` or ``Z_q`` gains the bits
    of ``a`` with the columns, its *syndrome*, if ``a`` anticommutes with that letter.
    """
    num_words = len(syndrome)
    num_qubit_words = len(axis) // 2
    _read_off_pauli(rows, axis, syndrome)
    for half in range(2):
        for word in range(num_qubit_words):
            # X_q anticommutes with the Z bit of a, and Z_q with its X bit
            remaining = axis[(1 - half) * num_qubit_words + word]
            while remaining:
                qubit = 64 * word + int(trailing_zeros_word(remaining))
                for column_word in range(num_words):
                    rows[qubit, half * num_words + column_word] ^= syndrome[column_word]
                remaining &= remaining - np.uint64(1)


@always_compiled(inline=True)
def _xor_row(
    out: npt.NDArray[np.uint64], rows: npt.NDArray[np.uint64], qubit: int, half: int
) -> None:
    """XOR the row of ``X_q`` (``half == 0``) or ``Z_q`` (``half == 1``) into ``out``."""
    num_words = len(out)
    for column_word in range(num_words):
        out[column_word] ^= rows[qubit, half * num_words + column_word]


@always_compiled(inline=True)
def _undo_gate(
    rows: npt.NDArray[np.uint64],
    gate_qubits: npt.NDArray[np.int64],
    images: npt.NDArray[np.int64],
    new_rows: npt.NDArray[np.uint64],
) -> None:
    """Pull the qubit rows of the qubits of a local gate back through the gate.

    The new row of each generator ``X_j`` or ``Z_j`` of the gate's qubits is the XOR of the rows of
    the letters of its image under the gate, given by its conjugation table (see
    ``_packed_paulis.get_conjugation_table``).  ``new_rows`` holds the new rows until all are known.
    """
    num_words = rows.shape[1] // 2
    num_gate_qubits = len(gate_qubits)
    for generator in range(2 * num_gate_qubits):
        image = images[1 << generator]
        new_rows[generator] = 0
        for bit in range(2 * num_gate_qubits):
            if (image >> bit) & 1:
                qubit = gate_qubits[bit % num_gate_qubits]
                start = (bit // num_gate_qubits) * num_words
                for column_word in range(num_words):
                    new_rows[generator, column_word] ^= rows[qubit, start + column_word]
    for generator in range(2 * num_gate_qubits):
        start = (generator // num_gate_qubits) * num_words
        rows[gate_qubits[generator % num_gate_qubits], start : start + num_words] = new_rows[
            generator
        ]
