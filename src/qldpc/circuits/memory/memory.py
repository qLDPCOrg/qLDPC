# SPDX-License-Identifier: Apache-2.0

"""Circuit construction utilities for quantum error-corrected memory experiments."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import NamedTuple

import numpy as np
import stim

from qldpc import codes
from qldpc._utils import format_docstring
from qldpc.objects import Node, Pauli, PauliXZ, PauliXZLike, TannerGraph

from ..bookkeeping import DetectorRecord, MeasurementRecord, QubitIDs
from ..common import _restrict_to_qubits, get_pauli_product_measurements
from ..encoding import get_encoding_circuit
from ..noise_model import (
    DEFAULT_IMMUNE_OP_TAG,
    DEFAULT_IMMUNE_QUBIT_TAG,
    NoiseModel,
    as_noiseless_circuit,
)
from ..noise_model._operations import GATE_OP_TYPES, op_type
from ..transforms import with_remapped_qubits
from .syndrome_measurement import EdgeColoring, SyndromeMeasurementStrategy

# default strategy used to schedule the two-qubit gates of a syndrome measurement circuit
_DEFAULT_STRATEGY = EdgeColoring()


####################################################################################################
# memory experiments


class MemoryExperimentParts(NamedTuple):
    """Noiseless components of a memory experiment, returned by get_memory_experiment_parts."""

    initialization: stim.Circuit
    qec_cycle: stim.Circuit
    readout: stim.Circuit
    measurement_record: MeasurementRecord
    detector_record: DetectorRecord
    qubit_ids: QubitIDs


@format_docstring(DEFAULT_IMMUNE_OP_TAG=DEFAULT_IMMUNE_OP_TAG)
def get_memory_experiment(
    code: codes.QuditCode | codes.ClassicalCode,
    basis: PauliXZLike | None = Pauli.X,
    num_rounds: int = 1,
    *,
    noise_model: NoiseModel | None = None,
    qubit_ids: QubitIDs | None = None,
    syndrome_measurement_strategy: SyndromeMeasurementStrategy = _DEFAULT_STRATEGY,
) -> stim.Circuit:
    """Construct a circuit for testing the performance of a code as a quantum memory.

    In a nutshell, the circuit constructed by this method performs (generally multiple) rounds of
    quantum error correction (QEC) for the given code.  Each round of QEC measures all parity checks
    of the code, and detectors are added to enforce that

    (a) the syndrome from the first round of QEC is trivial, and
    (b) every subsequent round of QEC yields the same syndrome as the preceding round.

    We refer to ``num_rounds`` rounds of syndrome measurement as one logical QEC cycle.

    If ``basis`` is ``Pauli.X`` or ``Pauli.Z``, then the memory experiment only tracks errors in the
    logical Pauli operators of that type, and the code must be a CSS code.  If ``basis is None``,
    the circuit entangles the code with noiseless reference qubits to track errors in all logical
    Pauli operators.

    More specifically, if ``basis`` is ``Pauli.X`` or ``Pauli.Z`` then the memory experiment
    performs the following:

    1. Initialize all data qubits to a +1 eigenstate of the specified basis: ``|0>`` for Z, ``|+>``
       for X.
    2. Perform an initial round of QEC, adding detectors for the basis-type stabilizers.
    3. Perform ``num_rounds - 1`` additional QEC rounds, adding detectors to enforce that basis-type
       stabilizers have not changed between adjacent rounds of QEC.
    4. Measure all data qubits in the specified basis.
    5. Add detectors for all stabilizers that can be inferred from the data qubit measurements, and
       observables for the basis-type logical operators.

    If a ``noise_model`` is provided, then noise is added to the assembled fixed-basis circuit so
    that moments are accounted for across the initialization, QEC, and readout seams.

    If ``basis is None``, then the memory experiment noiselessly initializes each logical qubit of
    the code in a maximally entangled state with an (unphysical) noiseless reference qubit before
    running a noisy logical QEC cycle.  This initialization makes it possible to meaningfully track
    errors in both X-type and Z-type logical operators of a code.  The probability of an error in
    any logical operator is then essentially the process infidelity (or entanglement infidelity) of
    the logical QEC cycle.

    More specifically, if ``basis is None`` then the memory experiment performs the following:

    1. Prepare each of the first ``k`` data qubits, where ``k`` is the number of logical qubits of
       the code, in a Bell state ``|00> + |11>`` with a reference qubit.
    2. Encode the first ``k`` data qubits into the code with get_encoding_circuit, thereby preparing
       Bell states of the logical qubits of the code with their respective reference qubits.
    3. Perform a logical QEC cycle as before, but now adding detectors for all stabilizers.
    4. Measure all stabilizers (with MPP gates).

    Unlike the fixed-basis experiment, the combined-basis experiment only makes sense when starting
    from the Bell state.  It is also no longer possible to measure out all data qubits to infer all
    stabilizers.  Initialization and readout (measuring final stabilizers) are therefore noiseless:

    - If a ``noise_model`` is provided, then noise is added to the logical QEC cycle alone.
    - Otherwise, the initialization and readout sub-circuits are wrapped in a single-repetition
      stim.CircuitRepeatBlock tagged with "{DEFAULT_IMMUNE_OP_TAG}" to indicate that these
      sub-circuits should be immune to noise added later.

    In either case, tagged coordinate annotations identify the reference qubits as immune to noise.

    Remembering that observables in Stim are formally detectors, or circuit-level parity checks that
    must evaluate to 0 in the absence of errors, the preparation of Bell pairs allows us to annotate
    XX and ZZ observables for each Bell pair.  Here one of the "X"s in XX is a logical X for a
    logical qubit of the code, and the other "X" is a physical X on the associated reference qubit;
    likewise with ZZ.  Since the reference qubit is noiseless, we can attribute an error in XX or ZZ
    to a logical qubit error.

    Having said all of that, we do not actually annotate memory simulation circuits with the XX and
    ZZ observables described above.  Instead, we recognize that Bell-pair XX and ZZ operators are
    exact stabilizers of the circuit immediately after noiseless initialization, which allows us to
    freely multiply the XX and ZZ operators at the end of the circuit by XX and ZZ operators before
    the logical QEC cycle, thereby obtaining two-time XXXX and ZZZZ observables.  The chief (albeit
    perhaps aesthetic) benefit to this trick is that the support of these observables on the
    (noiseless) reference qubits cancels out, leaving us with two-time logical XX and ZZ observables
    supported on the data qubits alone.  Each observable thus compares a logical X or Z operator
    before and after the logical QEC cycle.

    Qubits and detectors are assigned coordinates as follows:

    - The data qubit addressed by column C of the parity check matrix gets coordinate (0, C).
    - The check qubit associated with row R of the parity check matrix gets coordinate (1, R).
    - The reference qubit of logical qubit L of the code gets coordinate (2, L).
    - The K-th detector in measurement round M gets coordinate (M, 0, K), where readout counts as
      the last measurement round.

    Args:
        code: An error-correcting code.  Must be a qubit stabilizer (non-subsystem) code, and a
            CSS code if basis is not None.  If passed a classical code, treat it as a quantum CSS
            code that protects only basis-type logical operators (or X-type logicals, if basis is
            None).
        basis: Pauli.X, Pauli.Z, or None to indicate which type of logical operators to track (where
            "None" means "both X and Z").  The strings "X" and "Z" (case-insensitive) are also
            accepted.  Default: Pauli.X.
        num_rounds: The number of syndrome measurement rounds to perform in one logical QEC cycle.
            Must be at least 1.  Default: 1.
        noise_model: The noise model to apply to the circuit after construction, or None to return a
            noiseless circuit.  Default: None.
        qubit_ids: A QubitIDs object specifying the index of data and check qubits.  Defaults to
            labeling data and check qubits according to their corresponding column/row of the parity
            check matrix, with data qubits numbered from 0 and check qubits numbered from len(code).
            For a combined-basis experiment, ``qubit_ids.reference`` contains noiseless Bell
            reference qubits, one per logical qubit; if it is empty, reference qubits are numbered
            after all other qubits.
        syndrome_measurement_strategy: The syndrome measurement strategy that defines how each round
            of QEC measures the parity checks of the code.  Default: circuits.EdgeColoring().

    Returns:
        stim.Circuit: A circuit ready for simulation via Stim or Sinter.

    Raises:
        TypeError: If basis is not None and the code is not a CSS code.
        ValueError: If basis is not X, Z, or None.
        ValueError: If num_rounds is less than 1.
        ValueError: If the code is a subsystem code or is not a qubit code.
        ValueError: If qubit_ids does not match the code.
        ValueError: If basis is None and the syndrome measurement strategy operates on the
            reference qubits.

    Example::

        from qldpc import circuits, codes
        from qldpc.objects import Pauli

        # Create a 3-qubit repetition code
        rep_code = codes.RepetitionCode(3)

        # Generate 5-round Z-basis memory experiment with depolarizing noise
        noise_model = circuits.DepolarizingNoiseModel(1e-2)
        circuit = circuits.get_memory_experiment(
            rep_code,
            basis=Pauli.Z,
            num_rounds=5,
            noise_model=noise_model,
        )

        # The circuit is ready for simulation!
        # We can now sample detector and observable flips.
        sampler = circuit.compile_detector_sampler()
        detectors, observables = sampler.sample(shots=1000, separate_observables=True)
    """
    basis = None if basis is None else Pauli.coerce_xz(basis)
    initialization, qec_cycle, readout, _, _, qubit_ids = get_memory_experiment_parts(
        code,
        basis=basis,
        num_rounds=num_rounds,
        qubit_ids=qubit_ids,
        syndrome_measurement_strategy=syndrome_measurement_strategy,
    )

    # Add noise to the assembled fixed-basis experiment so the boundaries between initialization,
    # QEC, and readout do not introduce artificial idle moments.
    if basis is not None and noise_model is not None:
        return noise_model.noisy_circuit(initialization + qec_cycle + readout)

    # if tracking all logical operators, only the logical QEC cycle is noisy
    if basis is None:
        if noise_model is not None:
            qec_cycle = noise_model.noisy_circuit(
                qec_cycle,
                system_qubits=qubit_ids.data + qubit_ids.check + qubit_ids.ancilla,
            )
        else:
            # noise may be added later, so make initialization and readout noiseless
            initialization = as_noiseless_circuit(initialization)
            readout = as_noiseless_circuit(readout)

    return initialization + qec_cycle + readout


@_restrict_to_qubits
def get_memory_experiment_parts(
    code: codes.QuditCode | codes.ClassicalCode,
    basis: PauliXZLike | None,
    num_rounds: int = 1,
    *,
    qubit_ids: QubitIDs | None = None,
    syndrome_measurement_strategy: SyndromeMeasurementStrategy = _DEFAULT_STRATEGY,
) -> MemoryExperimentParts:
    """Noiseless components of a memory experiment.

    Concatenating the initialization, qec_cycle, and readout circuits gives a noiseless memory
    experiment.  :func:`get_memory_experiment` describes this experiment, and the arguments that
    both functions share.  Unlike the circuit that :func:`get_memory_experiment` returns without a
    noise model, the readout for ``basis=None`` is not marked immune to noise added later.

    Returns:
        A MemoryExperimentParts named tuple with the following fields:

        - initialization: A circuit that sets qubit coordinates and initializes the data qubits.
          If basis is None, it noiselessly prepares Bell states of logical and reference qubits,
          and annotates the observables at that time.
        - qec_cycle: A circuit for one logical QEC cycle, with num_rounds syndrome measurements.
        - readout: A circuit that measures the data qubits in the given basis, or measures all
          stabilizers if basis is None, and annotates final detectors and observables.
        - measurement_record: A record of all measurements in the qec_cycle and readout circuits.
        - detector_record: A record of all detectors in the qec_cycle and readout circuits.
        - qubit_ids: A QubitIDs object specifying the index of data, check, and reference qubits.
    """
    basis = None if basis is None else Pauli.coerce_xz(basis)
    if isinstance(code, codes.ClassicalCode):
        # wrap classical inputs as one-sided CSS codes for the shared circuit path
        matrix_z = code.matrix if basis is Pauli.Z else code.field.Zeros((0, len(code)))
        matrix_x = code.field.Zeros((0, len(code))) if basis is Pauli.Z else code.matrix
        code = codes.CSSCode(matrix_x, matrix_z)

    if num_rounds < 1:
        raise ValueError("num_rounds must be at least 1")

    if code.is_subsystem_code:
        raise ValueError(
            "Memory simulations currently only support stabilizer (non-subsystem) codes"
        )

    if basis is None:
        return _get_combined_memory_simulation_parts(
            code,
            num_rounds=num_rounds,
            qubit_ids=qubit_ids,
            syndrome_measurement_strategy=syndrome_measurement_strategy,
        )
    return _get_basis_memory_experiment_parts(
        code,
        basis=basis,
        num_rounds=num_rounds,
        qubit_ids=qubit_ids,
        syndrome_measurement_strategy=syndrome_measurement_strategy,
    )


def get_qubit_coordinates(
    data_qubits: Sequence[int] = (),
    check_qubits: Sequence[int] = (),
    ancilla_qubits: Sequence[int] = (),
) -> stim.Circuit:
    """Circuit declaring coordinates for the given qubits.

    Args:
        data_qubits: The indices of data qubits.  data_qubits[kk] gets index (0, kk).
        check_qubits: The indices of check qubits.  check_qubits[kk] gets index (1, kk).
        ancilla_qubits: The indices of ancilla qubits.  ancilla_qubits[kk] gets index (2, kk).

    Returns:
        A circuit declaring qubit coordinates.
    """
    circuit = stim.Circuit()
    for kk, qubit in enumerate(data_qubits):
        circuit.append("QUBIT_COORDS", qubit, (0, kk))
    for kk, qubit in enumerate(check_qubits):
        circuit.append("QUBIT_COORDS", qubit, (1, kk))
    for kk, qubit in enumerate(ancilla_qubits):
        circuit.append("QUBIT_COORDS", qubit, (2, kk))
    return circuit


@_restrict_to_qubits
def get_observables(
    code: codes.QuditCode,
    data_qubits: Sequence[int] | None = None,
    *,
    basis: PauliXZLike | None = None,
    on_measurements: Sequence[stim.GateTarget] | bool = False,
    observable_indices: Sequence[int] | None = None,
) -> stim.Circuit:
    """Construct a circuit of logical observable annotations.

    Args:
        code: The code whose observables we wish to annotate.
        data_qubits: Indices of the data qubits of the code.  Default: the first len(code) integers.
        basis: The type of logical operators whose observables we wish to annotate: Pauli.X,
            Pauli.Z, or None for both.  The strings "X" and "Z" (case-insensitive) are also
            accepted.  Default: None.
        on_measurements: How to define the observables.  Default: False.

            - A sequence of measurement targets: on these measurements, the j-th of which must
              measure data qubit j of the code in the given basis.
            - True: on the last len(code) measurements, which must likewise measure the data
              qubits in order.
            - False: on Pauli targets of the data qubits.

            With a sequence or True, the basis must be Pauli.X or Pauli.Z, and the code a CSS code.
        observable_indices: Indices to use for the observables.  Default: range(num_observables).

    Returns:
        A Stim circuit of OBSERVABLE_INCLUDE instructions.

    Raises:
        ValueError: If basis is not X, Z, or None.
        ValueError: If the code is not a qubit code.
        ValueError: If data_qubits, on_measurements, or observable_indices has the wrong length.
        ValueError: If on_measurements is given for a non-CSS code or with basis None.
    """
    basis = None if basis is None else Pauli.coerce_xz(basis)
    data_qubits = range(len(code)) if data_qubits is None else data_qubits
    if len(data_qubits) != len(code):
        raise ValueError(
            f"data_qubits must contain {len(code)} targets, one for each data qubit of the code,"
            f" but contains {len(data_qubits)}."
        )
    num_observables = code.dimension * (2 if basis is None else 1)
    observable_indices = (
        range(num_observables) if observable_indices is None else observable_indices
    )

    if on_measurements is True:
        on_measurements = [stim.target_rec(mm) for mm in range(-len(code), 0)]

    # consistency checks
    if on_measurements is not False and len(on_measurements) != len(code):
        raise ValueError(
            f"on_measurements must contain {len(code)} targets, one for each data qubit of the"
            f" code, but contains {len(on_measurements)}."
        )
    if len(observable_indices) != num_observables:
        raise ValueError(
            f"observable_indices must contain {num_observables}"
            f" {'index' if num_observables == 1 else 'indices'}, one for each observable, but"
            f" contains {len(observable_indices)}."
        )

    # build a graph of edges directed from observables to the data qubits they address
    logical_ops = code.get_logical_ops(basis, symplectic=True)
    logical_op_graph = TannerGraph.from_matrix(logical_ops, symplectic=True)

    if on_measurements and (not isinstance(code, codes.CSSCode) or basis is None):
        raise ValueError(
            "Defining observables on measurements is only allowed (a) for CSS codes (b) with a"
            " fixed measurement basis (Pauli.X or Pauli.Z)"
        )

    circuit = stim.Circuit()
    for node_index, observable_index in enumerate(observable_indices):
        observable_node = Node(node_index, is_data=False)
        targets = [
            on_measurements[data_node.index]
            if on_measurements
            else stim.target_pauli(data_qubits[data_node.index], str(edge_data[Pauli]))
            for _, data_node, edge_data in logical_op_graph.edges(observable_node, data=True)
        ]
        circuit.append("OBSERVABLE_INCLUDE", targets, [observable_index])

    return circuit


@_restrict_to_qubits
def get_logical_bell_prep(
    code: codes.QuditCode,
    data_qubits: Sequence[int] | None = None,
    reference_qubits: Sequence[int] | None = None,
) -> stim.Circuit:
    """Noiselessly prepare the logical qubits of the given code in Bell states with references.

    Args:
        code: The code for which we are constructing a logical Bell-state preparation circuit.
        data_qubits: Indices of the code's data qubits.  Default: the first len(code) integers.
        reference_qubits: Indices of the reference qubits to entangle with the code's logical
            qubits.  Default: the first code.dimension integers after the data qubit indices.

    Returns:
        A circuit that noiselessly initializes all logical qubits into Bell pairs with references.
    """
    data_qubits = range(len(code)) if data_qubits is None else data_qubits
    reference_qubits = (
        range(max(data_qubits, default=-1) + 1, max(data_qubits, default=-1) + 1 + code.dimension)
        if reference_qubits is None
        else reference_qubits
    )
    if len(data_qubits) != len(code):
        raise ValueError(
            f"data_qubits must contain {len(code)} targets, one for each data qubit of the code,"
            f" but contains {len(data_qubits)}."
        )
    if len(reference_qubits) != code.dimension:
        raise ValueError(
            f"reference_qubits must contain {code.dimension}"
            f" {'target' if code.dimension == 1 else 'targets'}, one for each logical qubit of the"
            f" code, but contains {len(reference_qubits)}."
        )

    # entangle the first code.dimension data qubits with references
    circuit = stim.Circuit()
    circuit.append("H", data_qubits[: code.dimension])
    circuit.append("CX", [qq for pair in zip(data_qubits, reference_qubits) for qq in pair])

    # encode the first code.dimension data qubits
    circuit.append(with_remapped_qubits(get_encoding_circuit(code), data_qubits))

    return as_noiseless_circuit(circuit)


def _get_basis_memory_experiment_parts(
    code: codes.QuditCode,
    basis: PauliXZ,
    num_rounds: int = 1,
    *,
    qubit_ids: QubitIDs | None = None,
    syndrome_measurement_strategy: SyndromeMeasurementStrategy = _DEFAULT_STRATEGY,
) -> MemoryExperimentParts:
    """Components of a memory experiment that tracks logical operators of a fixed type (basis).

    See help(qldpc.circuits.get_memory_experiment) for additional information.
    """
    if not isinstance(code, codes.CSSCode):
        raise TypeError("Memory experiments in a fixed basis only support CSS codes")

    # identify all qubits by index
    qubit_ids = QubitIDs.validated(qubit_ids, code) if qubit_ids else QubitIDs.from_code(code)
    data_ids, check_ids, _ = qubit_ids
    basis_check_ids = qubit_ids.checks_x if basis is Pauli.X else qubit_ids.checks_z

    # set qubit coordinates
    coordinates = get_qubit_coordinates(data_ids, check_ids)

    # reset data qubits to the appropriate basis
    data_reset = stim.Circuit()
    data_reset.append(f"R{basis}", data_ids)

    # build a logical QEC cycle
    qec_cycle, measurement_record, detector_record = _get_qec_cycle(
        code, num_rounds, qubit_ids, basis_check_ids, syndrome_measurement_strategy
    )

    # measure out the data qubits
    readout = stim.Circuit()
    readout.append(f"M{basis}", data_ids)
    measurement_record.append({data_id: mm for mm, data_id in enumerate(data_ids)})
    measurement_count = qec_cycle.num_measurements + readout.num_measurements
    measurement_record.validate_num_measurements(measurement_count)

    # detectors for stabilizers that can be inferred from data qubit measurements
    readout.append("SHIFT_COORDS", [], (1, 0, 0))
    check_support = code.get_matrix(basis)
    for kk, check_id in enumerate(basis_check_ids):
        data_support = np.flatnonzero(check_support[kk])
        readout.append(
            "DETECTOR",
            [measurement_record.get_target_rec(data_ids[qq]) for qq in data_support]
            + [measurement_record.get_target_rec(check_id)],
            (0, 0, kk),
        )
    detector_record.append({check_id: dd for dd, check_id in enumerate(basis_check_ids)})

    # annotate all basis-type observables
    targets = [measurement_record.get_target_rec(data_id) for data_id in data_ids]
    observables = get_observables(code, data_ids, basis=basis, on_measurements=targets)

    return MemoryExperimentParts(
        coordinates + data_reset,
        qec_cycle,
        readout + observables,
        measurement_record,
        detector_record,
        qubit_ids,
    )


def _get_combined_memory_simulation_parts(
    code: codes.QuditCode,
    num_rounds: int = 1,
    *,
    qubit_ids: QubitIDs | None = None,
    syndrome_measurement_strategy: SyndromeMeasurementStrategy = _DEFAULT_STRATEGY,
) -> MemoryExperimentParts:
    """Components of a memory experiment that tracks all logical operators.

    See help(qldpc.circuits.get_memory_experiment) for additional information.
    """
    # identify all qubits by index
    qubit_ids = QubitIDs.validated(qubit_ids, code) if qubit_ids else QubitIDs.from_code(code)
    if qubit_ids.reference and len(qubit_ids.reference) != code.dimension:
        raise ValueError(
            "Combined-basis memory experiments require either no reference qubits or exactly one "
            "reference per logical qubit"
        )
    if not qubit_ids.reference:
        qubit_ids.add_references(code.dimension)
    data_ids, check_ids, _ = qubit_ids
    reference_ids = qubit_ids.reference

    # set qubit coordinates
    coordinates = get_qubit_coordinates(data_ids, check_ids)
    for kk, qubit in enumerate(reference_ids):
        coordinates.append(
            "QUBIT_COORDS",
            qubit,
            (2, kk),
            tag=DEFAULT_IMMUNE_QUBIT_TAG,
        )

    # noiselessly prepare all logical qubits in Bell states with reference qubits
    state_prep = get_logical_bell_prep(code, data_ids, reference_ids)

    # build a logical QEC cycle
    qec_cycle, measurement_record, detector_record = _get_qec_cycle(
        code, num_rounds, qubit_ids, check_ids, syndrome_measurement_strategy
    )
    # reject strategies that would use noiseless Bell reference qubits as work qubits
    operated_qubits = {
        target.qubit_value
        for instruction in qec_cycle.flattened()
        if op_type(instruction.name) in GATE_OP_TYPES
        for target in instruction.targets_copy()
        if target.qubit_value is not None
    }
    if reused_bell_ancillas := sorted(set(reference_ids) & operated_qubits):
        raise ValueError(
            "Syndrome measurement strategies cannot operate on Bell-reference ancillas"
            f" {reused_bell_ancillas}"
        )

    # measure all stabilizers
    readout = with_remapped_qubits(
        get_pauli_product_measurements(code.matrix), qubit_ids.data + qubit_ids.check
    )

    # update the measurement record, add detectors, and update the detector record
    readout.append("SHIFT_COORDS", [], (1, 0, 0))
    measurement_record.append({check_id: mm for mm, check_id in enumerate(check_ids)})
    measurement_count = qec_cycle.num_measurements + readout.num_measurements
    measurement_record.validate_num_measurements(measurement_count)
    for kk, check_id in enumerate(check_ids):
        targets = [
            measurement_record.get_target_rec(check_id, -1),
            measurement_record.get_target_rec(check_id, -2),
        ]
        readout.append("DETECTOR", targets, (0, 0, kk))
    detector_record.append({check_id: dd for dd, check_id in enumerate(check_ids)})

    # annotate all observables
    observables = get_observables(code, data_ids)

    return MemoryExperimentParts(
        coordinates + state_prep + observables,
        qec_cycle,
        readout + observables,
        measurement_record,
        detector_record,
        qubit_ids,
    )


def _get_qec_cycle(
    code: codes.QuditCode,
    num_rounds: int,
    qubit_ids: QubitIDs,
    check_ids: Collection[int],
    syndrome_measurement_strategy: SyndromeMeasurementStrategy,
) -> tuple[stim.Circuit, MeasurementRecord, DetectorRecord]:
    """Build a circuit of num_rounds noiseless syndrome measurements for a given code.

    Args:
        code: The code for which we are building a logical QEC cycle.
        num_rounds: The number of syndrome measurement rounds in one logical QEC cycle.
        qubit_ids: A QubitIDs object specifying the index of data and check qubits.
        check_ids: The check qubits that measure stabilizers to annotate with detectors.  Must be a
            subset of qubit_ids.check (though this requirement is not verified).
        syndrome_measurement_strategy: The syndrome measurement strategy that defines how each round
            of QEC measures the parity checks of the code.

    Returns:
        stim.Circuit: The noiseless circuit of num_rounds syndrome measurements.
        MeasurementRecord: The record of all measurements in the constructed circuit.
        DetectorRecord: The record of all detectors in the constructed circuit.
    """
    one_round, round_measurement_record = syndrome_measurement_strategy.get_circuit(code, qubit_ids)

    circuit = stim.Circuit()
    measurement_record = MeasurementRecord()
    detector_record = DetectorRecord()

    # apply first round of QEC and detectors
    circuit.append(one_round)
    measurement_record.append(round_measurement_record)
    measurement_count = circuit.num_measurements
    measurement_record.validate_num_measurements(measurement_count)
    for kk, check_id in enumerate(check_ids):
        circuit.append(
            "DETECTOR",
            [measurement_record.get_target_rec(check_id)],
            (0, 0, kk),
        )
    detector_record.append({check_id: dd for dd, check_id in enumerate(check_ids)})

    # apply following repeated rounds of QEC and detectors
    if num_rounds > 1:
        repeat_circuit = one_round.copy()
        measurement_record.append(round_measurement_record)
        measurement_count += repeat_circuit.num_measurements
        measurement_record.validate_num_measurements(measurement_count)
        repeat_circuit.append("SHIFT_COORDS", [], (1, 0, 0))
        for kk, check_id in enumerate(check_ids):
            targets = [
                measurement_record.get_target_rec(check_id, -1),
                measurement_record.get_target_rec(check_id, -2),
            ]
            repeat_circuit.append("DETECTOR", targets, (0, 0, kk))
        circuit.append(stim.CircuitRepeatBlock(num_rounds - 1, repeat_circuit))

        # update the measurement and detector records to account for repetitions
        measurement_record.append(round_measurement_record, repeat=num_rounds - 2)
        detector_record.append(
            {check_id: dd for dd, check_id in enumerate(check_ids)}, repeat=num_rounds - 1
        )

    return circuit, measurement_record, detector_record
