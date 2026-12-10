# SPDX-License-Identifier: Apache-2.0

"""Tests for the exact analysis of faults by ``FaultAnalyzer``, against independent oracles."""

from __future__ import annotations

import collections
import dataclasses
import itertools
import random
from collections.abc import Iterator, Sequence

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc.circuits import get_encoding_circuit
from qldpc.codes import C4Code, FiveQubitCode, QuantumHammingCode, QuditCode, SteaneCode
from qldpc.experimental.circuits.non_clifford import (
    CircuitErrorPropagationTable,
    NoncommutingAxesError,
    OutputCode,
    get_circuit_error_propagation_table,
    get_output_code,
)
from qldpc.experimental.circuits.non_clifford._fault_analysis import (
    FaultAggregate,
    FaultAnalysis,
    FaultAnalysisError,
    FaultAnalyzer,
    MaxWeightTooLargeError,
    NonCssCodeError,
    SyndromeSector,
    TooManyBranchesError,
    _restores_output,
)
from qldpc.experimental.circuits.non_clifford.conftest import (
    embed,
    get_noisy_steane_t_state_preparation,
    get_random_commuting_circuit,
)
from qldpc.experimental.conftest import apply_pauli, apply_rotation, get_circuit_state
from qldpc.experimental.objects import _packed_paulis as packed

# The tolerance for probabilities and distances of normalized state vectors.
_TOLERANCE = 1e-6

# The end-frame axes Z_0 and Z_0 X_1 act on |++> as an S gate on qubit 0, so the output |+i>|+> has
# the stabilizer Y_0, which the detector measures.  Its proxy is X_0, and rotating about both axes
# by -π/2 applies Z_0 up to phase, which flips Y_0: the law needs a nonzero offset.  An X error on
# qubit 0 before the T gates has that flip set and also anticommutes with Y_0, so it is accepted.
_FLIPPED_DETECTOR = """
    H 0 1
    X_ERROR(0.1) 0
    S[T] 0
    SPP[T] Z0*X1
    MPP Y0
    DETECTOR rec[-1]
"""

####################################################################################################
# helpers


def get_random_preparation(rng: np.random.Generator, base: stim.Circuit) -> stim.Circuit:
    """A noisy version of a Clifford+T circuit whose end-frame axes commute, with detectors.

    Random Pauli gates at the end give the output's stabilizers random signs.  Noise is then
    inserted after random instructions, and noisy ``MPP`` measurements of up to two random
    stabilizers of the noiseless output follow, each with a detector.
    """
    base = base.copy()
    for qubit in range(base.num_qubits):
        base.append("IXYZ"[rng.integers(4)], [qubit])
    stabilizers = get_output_code(get_circuit_error_propagation_table(base)).output_stabilizers
    circuit = stim.Circuit()
    for instruction in base:
        circuit.append(instruction)
        if rng.random() < 0.3:
            qubits = [target.value for target in instruction.targets_copy()]
            circuit.append("DEPOLARIZE1", qubits, 0.01)
    for _ in range(min(2, len(stabilizers))):
        bits = rng.integers(2, size=len(stabilizers))
        bits[rng.integers(len(stabilizers))] = 1
        stabilizer = stim.PauliString(len(stabilizers[0]))
        for generator in itertools.compress(stabilizers, bits):
            stabilizer *= generator
        circuit.append("MPP", stim.target_combined_paulis(stabilizer), 0.01)
        circuit.append("DETECTOR", [stim.target_rec(-1)])
    return circuit


def get_random_bases(rng: np.random.Generator) -> list[stim.Circuit]:
    """Random Clifford+T circuits whose end-frame axes commute, for ``get_random_preparation``.

    Most are from ``get_random_commuting_circuit``, whose codes on few qubits rarely have distance
    3.  Two encode ``T|+>`` or ``T†|+>`` in the Steane code, whose distance 3 allows the bound 1.
    """
    commuting = [get_random_commuting_circuit(rng, int(rng.integers(2, 5))) for _ in range(6)]
    steane = [
        get_magic_state_preparation(SteaneCode(), ("S", "S_DAG")[rng.integers(2)]) for _ in range(2)
    ]
    return commuting + steane


def get_gottesman_code() -> QuditCode:
    """Gottesman's ``[[8, 3, 3]]`` code, which has more than one logical qubit and distance 3.

    Daniel Gottesman, "Class of quantum error-correcting codes saturating the quantum Hamming
    bound," Physical Review A 54, 1862 (1996), arXiv:quant-ph/9604038.
    """
    rows = ["XXXXXXXX", "ZZZZZZZZ", "_X_XYZYZ", "_XZY_XZY", "_YXZXZ_Y"]
    return QuditCode([np.concatenate(stim.PauliString(row).to_numpy()) for row in rows])


def get_light_paulis(
    num_qubits: int, max_weight: int, css_weight: bool
) -> Iterator[stim.PauliString]:
    """All Pauli strings of physical or CSS weight at most ``max_weight``."""
    supports = [
        support
        for size in range(max_weight + 1)
        for support in itertools.combinations(range(num_qubits), size)
    ]
    if css_weight:
        for x_support, z_support in itertools.product(supports, repeat=2):
            xs, zs = np.zeros(num_qubits, dtype=bool), np.zeros(num_qubits, dtype=bool)
            xs[list(x_support)], zs[list(z_support)] = True, True
            yield stim.PauliString.from_numpy(xs=xs, zs=zs)
        return
    for support in supports:
        for letters in itertools.product("XYZ", repeat=len(support)):
            yield stim.PauliString(dict(zip(support, letters))) * stim.PauliString(num_qubits)


def get_magic_state_preparation(code: QuditCode, injection: str = "S") -> stim.Circuit:
    """Encode ``T|+>``, or ``T†|+>`` for the injection ``"S_DAG"``, on every logical qubit."""
    circuit = stim.Circuit()
    circuit.append("H", range(code.dimension))
    circuit.append(injection, range(code.dimension), tag="T")
    return circuit + get_encoding_circuit(code)


def get_measured_paulis(code: OutputCode) -> list[stim.PauliString]:
    """The measured Paulis, in the order of ``FaultAnalyzer``, with their noiseless signs."""
    num_qubits = code.num_qubits
    others = [
        sign * stim.PauliString({qubit: "Z"}) * stim.PauliString(num_qubits)
        for qubit, sign in zip(code.other_qubits, code.other_signs)
    ]
    stabilizers = [embed(h, code.data_qubits, num_qubits) for h in code.stabilizers]
    return [*code.detectors, *others, *stabilizers]


def project(
    state: npt.NDArray[np.complex128], pauli: stim.PauliString, flipped: bool
) -> npt.NDArray[np.complex128]:
    """Project a state onto the ``-1`` eigenspace of a Pauli string if flipped, else onto ``+1``."""
    return (state + (-1) ** flipped * apply_pauli(state, pauli)) / 2


def get_outcomes(
    state: npt.NDArray[np.complex128], paulis: list[stim.PauliString]
) -> dict[int, npt.NDArray[np.complex128]]:
    """The projections of a state onto the joint outcomes of commuting Pauli strings.

    Outcome bit ``j`` is 1 for the ``-1`` eigenspace of Pauli string ``j``.  Outcomes with zero
    projections are left out.
    """
    projections = {0: state}
    for index, pauli in enumerate(paulis):
        projections = {
            outcome | flipped << index: projected
            for outcome, branch in projections.items()
            for flipped in (0, 1)
            if np.linalg.norm(projected := project(branch, pauli, bool(flipped))) > _TOLERANCE
        }
    return projections


def get_points(analyzer: FaultAnalyzer, flip_set: int) -> set[int]:
    """The points of the affine space ``A_L`` of a flip set, as integers."""
    entry = analyzer._get_flip_set_entry(flip_set)
    points = {entry.offset}
    for row in [row for _, row in entry.detector_rows] + list(entry.branch_rows):
        points |= {point ^ row for point in points}
    return points


def get_steane_preparation_with_more_detectors() -> stim.Circuit:
    """The noisy Steane preparation, with 64 deterministic detectors before its own detector.

    The detectors measure ``Z`` of the fresh qubit 12, so that the pivots of the rows of ``M_L``
    lie past bit 63 of the measured Paulis.
    """
    circuit = stim.Circuit()
    for instruction in get_noisy_steane_t_state_preparation():
        # the measurement of qubit 12 shifts the earlier records by one
        if instruction.name == "DETECTOR":
            circuit.append("M", [12])
            for _ in range(64):
                circuit.append("DETECTOR", [stim.target_rec(-1)])
            circuit.append("DETECTOR", [stim.target_rec(-6)])
        elif instruction.name == "OBSERVABLE_INCLUDE":
            circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-2)], 0)
        else:
            circuit.append(instruction)
    return circuit


def get_state(
    table: CircuitErrorPropagationTable, fault: tuple[int, ...] = ()
) -> npt.NDArray[np.complex128]:
    """The state before the terminal measurements of the rewritten circuit, with a fault."""
    errors = collections.defaultdict(list)
    for index in fault:
        errors[int(table.error_locations[index])].append(table.get_error_pauli(index))
    circuit = stim.Circuit()
    for location, instruction in enumerate(table.circuit):
        for pauli in errors[location]:
            for qubit in pauli.pauli_indices():
                circuit.append("_XYZ"[pauli[qubit]], [qubit])
        if stim.gate_data(instruction.name).is_unitary:
            circuit.append(instruction)
    return get_circuit_state(circuit, table.circuit.num_qubits)


def get_span_basis(
    code: OutputCode, state: npt.NDArray[np.complex128], max_weight: int, css_weight: bool
) -> npt.NDArray[np.complex128]:
    """An orthonormal basis of ``span{E|Ψ>}`` over the Pauli strings ``E`` on the data qubits.

    The Pauli strings have weight at most ``max_weight``, physical or CSS.
    """
    num_data = len(code.data_qubits)
    vectors = []
    for xs in itertools.product((0, 1), repeat=num_data):
        for zs in itertools.product((0, 1), repeat=num_data):
            weights = (sum(xs), sum(zs)) if css_weight else (sum(map(max, xs, zs)),)
            if max(weights) <= max_weight:
                pauli = stim.PauliString.from_numpy(
                    xs=np.array(xs, dtype=bool), zs=np.array(zs, dtype=bool)
                )
                vectors.append(apply_pauli(state, embed(pauli, code.data_qubits, code.num_qubits)))
    left, values, _ = np.linalg.svd(np.array(vectors).T, full_matrices=False)
    return left[:, values > _TOLERANCE]


def get_dense_analysis(
    table: CircuitErrorPropagationTable,
    code: OutputCode,
    fault: tuple[int, ...],
    span_basis: npt.NDArray[np.complex128],
) -> tuple[float, dict[int, tuple[float, bool]]]:
    """The acceptance probability, and the probability and verdict of each sector, by definition.

    A sector is within the bound if the state of each of its branches, with the qubits outside the
    data qubits reset to their noiseless ``Z`` values, lies in the span of ``span_basis``.
    """
    state = get_state(table, fault)
    for detector in code.detectors:
        state = project(state, detector, False)
    acceptance = float(np.vdot(state, state).real)
    if acceptance < _TOLERANCE:
        return 0.0, {}
    measured = get_measured_paulis(code)[len(code.detectors) :]
    others, stabilizers = measured[: len(code.other_qubits)], measured[len(code.other_qubits) :]
    sectors = {}
    for syndrome, sector in get_outcomes(state, stabilizers).items():
        within_bound = True
        for flips, branch in get_outcomes(sector, others).items():
            for index, qubit in enumerate(code.other_qubits):
                if flips >> index & 1:
                    branch = apply_pauli(branch, stim.PauliString({qubit: "X"}))
            branch = branch / np.linalg.norm(branch)
            residual = branch - span_basis @ (span_basis.conj().T @ branch)
            within_bound &= bool(np.linalg.norm(residual) < _TOLERANCE)
        sectors[syndrome] = (float(np.vdot(sector, sector).real) / acceptance, within_bound)
    return acceptance, sectors


def check_against_state_vectors(
    table: CircuitErrorPropagationTable,
    analyzers: list[FaultAnalyzer],
    faults: Sequence[tuple[int, ...]],
) -> None:
    """Check the analyses of faults against ``get_dense_analysis``, with each analyzer's code."""
    noiseless = get_state(table)
    bases = [
        get_span_basis(analyzer.code, noiseless, analyzer.max_weight, analyzer.css_weight)
        for analyzer in analyzers
    ]
    for fault in faults:
        for analyzer, basis in zip(analyzers, bases):
            acceptance, sectors = get_dense_analysis(table, analyzer.code, fault, basis)
            aggregate = analyzer.aggregate(fault)
            result = analyzer.analyze(aggregate)
            assert np.isclose(result.acceptance_probability, acceptance)
            assert np.isclose(analyzer.get_acceptance_probability(aggregate), acceptance)
            assert [sector.syndrome for sector in result.sectors] == sorted(sectors)
            for sector in result.sectors:
                probability, within_bound = sectors[sector.syndrome]
                assert np.isclose(sector.probability, probability)
                assert sector.within_bound == within_bound
            assert result.within_bound == all(within for _, within in sectors.values())


def get_analyzers(table: CircuitErrorPropagationTable) -> list[FaultAnalyzer]:
    """Analyzers in physical weight and, for a CSS code, CSS weight, at the bound 1 if ``2 < d``.

    Otherwise, the bound is 0.
    """
    analyzers = []
    for css_weight in (False, True):
        for max_weight in (1, 0):
            try:
                analyzers.append(FaultAnalyzer(table, max_weight, css_weight=css_weight))
                break
            except (MaxWeightTooLargeError, NonCssCodeError):
                pass
    return analyzers


####################################################################################################
# tests


def test_random_circuits_against_state_vectors(rng: np.random.Generator) -> None:
    """Every single circuit error and random faults of random circuits, against state vectors."""
    for base in get_random_bases(rng):
        table = get_circuit_error_propagation_table(get_random_preparation(rng, base))
        num_errors = table.num_circuit_errors
        faults = [(index,) for index in range(num_errors)] + [
            tuple(int(index) for index in rng.choice(num_errors, size=size, replace=False))
            for size in rng.integers(2, 4, size=10)
            if size <= num_errors
        ]
        check_against_state_vectors(table, get_analyzers(table), faults)


def test_steane_preparation_against_state_vectors(rng: np.random.Generator) -> None:
    """Every single circuit error and random pairs of the Steane preparation, at ``w = 1``.

    A cache of one entry gives the same results as a large one.
    """
    table = get_circuit_error_propagation_table(get_noisy_steane_t_state_preparation())
    num_errors = table.num_circuit_errors
    pairs = [
        tuple(int(index) for index in rng.choice(num_errors, size=2, replace=False))
        for _ in range(30)
    ]
    physical, css = analyzers = get_analyzers(table)
    assert physical.max_weight == css.max_weight == 1 and css.css_weight
    check_against_state_vectors(table, [physical], [(j,) for j in range(num_errors)])
    check_against_state_vectors(table, analyzers, pairs)
    small = FaultAnalyzer(table, 1, max_cache_entries=1)
    for fault in pairs:
        aggregate = physical.aggregate(fault)
        assert small.analyze(aggregate) == physical.analyze(aggregate)
    assert small.cache.max_entries == small.cache.num_flip_sets == small.cache.num_syndromes == 1
    assert small.cache.num_verdicts <= 1
    physical.cache.clear()
    assert physical.cache.num_flip_sets == physical.cache.num_syndromes == 0
    assert physical.cache.num_verdicts == 0
    assert physical.analyze(aggregate) == small.analyze(aggregate)


def test_law_against_state_vectors(rng: np.random.Generator) -> None:
    """The outcomes of the proxies on ``σ_L = R^-_L|s>`` are uniform over the affine space ``A_L``.

    With no fault Pauli, the outcomes of the proxies equal the flips of the measured Paulis on
    ``R^-_L|Ψ>``, which a state vector gives for every flip set ``L``, realized by a fault or not.
    The flip sets of the Steane preparation include some under which code stabilizers have random
    outcomes, such as that of axes 8 and 9, whose rows of ``M_L`` need a full reduction.  With 64
    more detectors, the pivots of these rows lie past bit 63.  The flip set of both axes of
    ``_FLIPPED_DETECTOR`` flips its detector; the random flip sets include all four flip sets of its
    two axes.  The two circuits with 66 T gates test the axes past
    axis 63.  In the first, every axis is ``Z_0``.  In the second, axis 64 is ``-Z_0``, unlike axes
    1 to 63 and 65, so that an axis past 63 has ``χ_l = -1``.
    """
    circuits: list[tuple[stim.Circuit, list[int]]] = [
        (get_random_preparation(rng, base), []) for base in get_random_bases(rng)
    ]
    all_66_axes = (1 << 66) - 1
    fixed = [
        (get_steane_preparation_with_more_detectors(), [0b1100000000]),
        (stim.Circuit(_FLIPPED_DETECTOR), []),
        (stim.Circuit("H 0\n" + "S[T] 0\n" * 66), [all_66_axes]),
        (
            stim.Circuit("H 0 1\nSPP_DAG[T] Z0*X1\n" + "S[T] 0\n" * 63 + "S_DAG[T] 0\nS[T] 0"),
            [all_66_axes],
        ),
    ]
    for circuit, fixed_flip_sets in [*circuits, *fixed]:
        table = get_circuit_error_propagation_table(circuit)
        analyzer = FaultAnalyzer(table, 0)
        code = analyzer.code
        noiseless = get_state(table)
        measured = get_measured_paulis(code)
        axes = code.end_frame_t_axes
        # numpy draws integers of at most 64 bits, but flip sets of more than 64 axes need wider
        # ones, which Python's random draws; with at most 3 axes, as in _FLIPPED_DETECTOR, the
        # random flip sets are all flip sets
        wide_rng = random.Random(int(rng.integers(2**32)))
        random_flip_sets: set[int] = set()
        while len(random_flip_sets) < min(8, 1 << len(axes)):
            random_flip_sets.add(wide_rng.getrandbits(len(axes)))
        for flip_set in [*fixed_flip_sets, *sorted(random_flip_sets)]:
            state = noiseless
            for axis in range(len(axes)):
                if flip_set >> axis & 1:
                    state = apply_rotation(state, -axes[axis], np.pi / 2)
            outcomes = get_outcomes(state, measured)
            points = get_points(analyzer, flip_set)
            assert set(outcomes) == points
            for projection in outcomes.values():
                assert np.isclose(np.vdot(projection, projection).real, 1 / len(points))


@pytest.mark.parametrize(
    ("code", "css_weight", "max_weight"),
    [
        (SteaneCode(), False, 1),
        (SteaneCode(), True, 1),
        (C4Code(), False, 0),
        (FiveQubitCode(), False, 1),
        (get_gottesman_code(), False, 1),
        (QuantumHammingCode(4), True, 1),
    ],
)
def test_corrections_against_brute_force(
    code: QuditCode, css_weight: bool, max_weight: int
) -> None:
    """The logical class of the correction of each syndrome, against all light Pauli strings.

    Each code has ``2w < d`` for ``w = max_weight``, but ``2(w + 1) ≥ d``, so that some syndrome has
    Pauli strings of weight at most ``w + 1`` in two logical classes.  The ``[[15, 7, 3]]`` Hamming
    code tests CSS weight with more than one logical qubit.
    """
    table = get_circuit_error_propagation_table(get_magic_state_preparation(code))
    analyzer = FaultAnalyzer(table, max_weight, css_weight=css_weight)
    output = analyzer.code
    num_data = len(output.data_qubits)
    stabilizers = [h * h.sign for h in output.stabilizers]
    logicals = [*output.logical_xs, *output.logical_zs]

    # the logical classes of the Pauli strings of weight at most w + 1, by syndrome and weight
    classes: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
    for pauli in get_light_paulis(num_data, max_weight + 1, css_weight):
        xs, zs = pauli.to_numpy()
        weight = max(sum(xs), sum(zs)) if css_weight else pauli.weight
        syndrome = sum((not pauli.commutes(h)) << i for i, h in enumerate(stabilizers))
        logical_class = sum((not pauli.commutes(op)) << i for i, op in enumerate(logicals))
        classes[syndrome, weight] |= {logical_class}

    def get_light_classes(syndrome: int, weight: int) -> set[int]:
        return set().union(*(classes[syndrome, w] for w in range(weight + 1)))

    for syndrome in range(2 ** len(stabilizers)):
        light = get_light_classes(syndrome, max_weight)
        assert len(light) <= 1
        assert analyzer._corrections.get_class(syndrome) == (light.pop() if light else None)
    assert any(len(get_light_classes(s, max_weight + 1)) > 1 for s in range(2 ** len(stabilizers)))
    with pytest.raises(MaxWeightTooLargeError, match="not below the distance"):
        FaultAnalyzer(table, max_weight + 1, css_weight=css_weight)


def test_branches() -> None:
    """An X error before T gates on a Bell pair flips ``ZZ`` and makes ``XX`` random.

    The noiseless output is the Bell state ``(|00> + |11>)/√2``, with the stabilizers ``XX`` and
    ``ZZ`` in this order.  ``T ⊗ T†`` acts trivially on it.  The error leaves ``X ⊗ I`` times a π/2
    rotation about ``Z ⊗ I``, so the fault reaches two sectors, neither of which a Pauli string of
    weight 0 corrects.
    """
    circuit = stim.Circuit("RX 0\nR 1\nCX 0 1\nX_ERROR(0.1) 0\nS[T] 0\nS_DAG[T] 1")
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 0)
    result = analyzer.analyze(analyzer.aggregate([0]))
    assert result.acceptance_probability == 1
    assert [(sector.syndrome, sector.probability) for sector in result.sectors] == [
        (2, 0.5),
        (3, 0.5),
    ]
    assert [sector.within_bound for sector in result.sectors] == [False, False]
    assert not result.within_bound
    assert analyzer.aggregate([]) == FaultAggregate(0, 0, 0)
    noiseless = analyzer.analyze(analyzer.aggregate([]))
    assert noiseless.acceptance_probability == 1 and noiseless.within_bound
    # acceptance alone enumerates no branches, so the cap on branches does not limit it
    capped = FaultAnalyzer(table, 0, max_branches=1)
    assert capped.get_acceptance_probability(analyzer.aggregate([0])) == 1
    with pytest.raises(TooManyBranchesError, match="2 branches"):
        capped.analyze(analyzer.aggregate([0]))
    at_cap = FaultAnalyzer(table, 0, max_branches=2)
    assert at_cap.analyze(analyzer.aggregate([0])) == result
    assert at_cap.max_branches == 2 and at_cap.max_weight == 0 and not at_cap.css_weight


@pytest.mark.parametrize(
    ("circuit", "faults", "acceptance", "sectors"),
    [
        # circuit error 0 is a Z error on qubit 1 between the two rotations about Z_0 X_1, and
        # circuit error 1 a Z error on qubit 0 after them; the faults [0] and [0, 1] each reach one
        # sector, whose two branches have different verdicts, in opposite orders for the two faults
        (
            "H 0\nS[T] 0\nSPP[T] Z0*X1\nZ_ERROR(0.1) 1\nSPP_DAG[T] Z0*X1\nZ_ERROR(0.1) 0\nM 1",
            ([0], [0, 1]),
            1.0,
            [(0, 1.0, False)],
        ),
        # a Y error on a Bell pair before T ⊗ T† makes the two detectors of XX random and equal, so
        # that the fault is accepted with probability 1/2, and the detector row has two detector
        # bits
        (
            "RX 0\nR 1\nCX 0 1\nY_ERROR(0.1) 0\nS[T] 0\nS_DAG[T] 1\n"
            + "MPP X0*X1\nDETECTOR rec[-1]\n" * 2,
            ([0],),
            0.5,
            [(2, 1.0, False)],
        ),
        # the two axes multiply to -X_1, so that χ_0 χ_1 = -1, which the offset of the law needs
        (
            "H 0 1\nX_ERROR(0.1) 0\nS[T] 0\nSPP_DAG[T] Z0*X1\nMPP X0\nDETECTOR rec[-1]",
            ([0],),
            1.0,
            [(0, 1.0, True)],
        ),
        # 66 T gates, which make Y_0 deterministic; an X error after the first leaves a flip set of
        # 65 T gates, which makes the detector of Y_0 random; 66 deterministic detectors on qubit 2
        # come first, so that the detector of Y_0 is measured Pauli 66
        (
            "H 0 1\nS[T] 0\nX_ERROR(0.1) 0\nSPP[T] Z0*X1\n"
            + "S[T] 0\nSPP[T] Z0*X1\n" * 32
            + "M 2\n"
            + "DETECTOR rec[-1]\n" * 66
            + "MPP Y0\nDETECTOR rec[-1]",
            ([0],),
            0.5,
            [(0, 1.0, True)],
        ),
    ],
)
def test_fixed_faults(
    circuit: str,
    faults: tuple[list[int], ...],
    acceptance: float,
    sectors: list[tuple[int, float, bool]],
) -> None:
    """Small faults with known acceptance and sectors at ``w = 0``, also against state vectors."""
    table = get_circuit_error_propagation_table(stim.Circuit(circuit))
    analyzer = FaultAnalyzer(table, 0)
    for fault in faults:
        result = analyzer.analyze(analyzer.aggregate(fault))
        assert result.acceptance_probability == acceptance
        assert [dataclasses.astuple(sector) for sector in result.sectors] == sectors
    check_against_state_vectors(table, [analyzer], [tuple(fault) for fault in faults])


def test_more_than_64_measured_paulis() -> None:
    """Repeating the detector of ``_FLIPPED_DETECTOR`` 70 times repeats its bits in ``A_L``.

    Each copy of the detector measures ``Y_0`` through a fresh qubit.  So the 70 detectors have
    equal outcomes, as do the ``Z`` of the 70 qubits outside the data qubits.  The code stabilizers
    come after them.
    """
    copies = 70
    table = get_circuit_error_propagation_table(stim.Circuit(_FLIPPED_DETECTOR))
    repeated = _FLIPPED_DETECTOR.replace("MPP Y0\n    DETECTOR rec[-1]\n", "")
    repeated_table = get_circuit_error_propagation_table(
        stim.Circuit(repeated + "MPP Y0\nDETECTOR rec[-1]\n" * copies)
    )
    analyzer, repeated_analyzer = FaultAnalyzer(table, 0), FaultAnalyzer(repeated_table, 0)
    assert repeated_analyzer.code.data_qubits == analyzer.code.data_qubits == (0, 1)
    every_copy = (1 << copies) - 1

    def repeat(point: int) -> int:
        """A point of ``A_L`` with one detector, with its first two bits repeated."""
        return (
            (point & 1) * every_copy
            | (point >> 1 & 1) * every_copy << copies
            | (point >> 2) << (2 * copies)
        )

    for flip_set in range(4):
        expected = {repeat(point) for point in get_points(analyzer, flip_set)}
        assert get_points(repeated_analyzer, flip_set) == expected
    result = repeated_analyzer.analyze(repeated_analyzer.aggregate([0]))
    assert result == analyzer.analyze(analyzer.aggregate([0]))
    assert result.acceptance_probability == 1 and result.within_bound


def test_rewritten_circuit_with_custom_data_qubits() -> None:
    """A discarded qubit, a measured qubit without a detector, and data qubits given explicitly.

    Resetting qubit 1 after it controls a ``CX`` gate moves its state onto the discarded qubit 3, so
    X and Y errors on qubit 1 before the gate flip the ``Z`` of qubit 3.  Qubit 2 is measured
    without a detector.  The second analyzer takes qubit 2 as a data qubit, and lists the data
    qubits in an order that no symmetry of the code undoes.
    """
    circuit = stim.Circuit(
        "H 0\nS[T] 0\nX 1\nDEPOLARIZE1(0.1) 1\nCX 1 0\nR 1\nH 1\nS_DAG[T] 1\n"
        "DEPOLARIZE1(0.1) 0 1\nCX 0 2\nX_ERROR(0.1) 2\nCX 0 2\nM 2"
    )
    table = get_circuit_error_propagation_table(circuit)
    assert table.discarded_qubits == (3,)
    default, custom = FaultAnalyzer(table, 0), FaultAnalyzer(table, 0, data_qubits=[2, 1, 0])
    assert default.code.data_qubits == (0, 1) and default.code.other_qubits == (2, 3)
    assert custom.code.data_qubits == (2, 1, 0) and custom.code.other_qubits == (3,)
    num_errors = table.num_circuit_errors
    faults = [(index,) for index in range(num_errors)] + list(
        itertools.combinations(range(num_errors), 2)
    )
    check_against_state_vectors(table, [default, custom], faults)


def test_more_than_64_data_qubits() -> None:
    """Errors on the Steane preparation with idle qubits up to 69, which are data qubits too.

    The code is the Steane code with 58 idle qubits, 12 to 69, in ``|0>``: 65 data qubits, 64
    stabilizers, and distance 3, so the search for corrections has syndromes of more than 64 bits.
    A ``Z`` error on qubit 2 and an ``X`` error on qubit 69 at the end each leave a Pauli string of
    weight 1, so each is within the bound.  ``Z_2`` anticommutes with the code's logical X
    operator, which has ``X`` on qubit 2, as its X part does.  So in the search, the syndrome of its
    correction has bit 64, the bit of the logical X operator, set.  Together the errors leave
    ``Z_2 X_69``, whose syndrome no Pauli string of physical weight 1 has, but whose CSS weight is
    1.  So the pair is within the bound only in CSS weight.

    Every other circuit error is one of the Steane preparation, which acts on its 12 qubits alone,
    and is analyzed as in that preparation, whose single faults the state-vector test checks.  With
    the idle qubits, their analyses take logical classes and measured Paulis past bit 63.
    """
    circuit = get_noisy_steane_t_state_preparation() + stim.Circuit(
        "X_ERROR(0.1) 69\nZ_ERROR(0.1) 2"
    )
    table = get_circuit_error_propagation_table(circuit)
    # the appended circuit errors: each is the last circuit error with its Pauli string, since
    # earlier circuit errors of two-qubit channels also apply Z on qubit 2 alone
    paulis = [table.get_error_pauli(index) for index in range(table.num_circuit_errors)]
    x_error, z_error = (
        max(index for index, pauli in enumerate(paulis) if pauli == target)
        for target in (stim.PauliString("_" * 69 + "X"), stim.PauliString("__Z" + "_" * 67))
    )

    # the other circuit errors, in order, are those of the Steane preparation
    steane_table = get_circuit_error_propagation_table(get_noisy_steane_t_state_preparation())
    others = [index for index in range(table.num_circuit_errors) if index not in (x_error, z_error)]
    assert len(others) == steane_table.num_circuit_errors
    for index, steane_index in zip(others, range(steane_table.num_circuit_errors)):
        steane_pauli = steane_table.get_error_pauli(steane_index)
        assert paulis[index] == steane_pauli * stim.PauliString(70)

    def get_summary(result: FaultAnalysis) -> tuple[float, list[tuple[float, bool]]]:
        """The acceptance probability, and the probability and verdict of each sector, sorted."""
        sectors = [(sector.probability, sector.within_bound) for sector in result.sectors]
        return result.acceptance_probability, sorted(sectors)

    for css_weight in (False, True):
        analyzer = FaultAnalyzer(table, 1, css_weight=css_weight)
        assert len(analyzer.code.data_qubits) == 65
        for fault, within_bound in (
            ([x_error], True),
            ([z_error], True),
            ([x_error, z_error], css_weight),
        ):
            result = analyzer.analyze(analyzer.aggregate(fault))
            assert result.acceptance_probability == 1 and len(result.sectors) == 1
            assert result.within_bound == within_bound
        steane_analyzer = FaultAnalyzer(steane_table, 1, css_weight=css_weight)
        for index, steane_index in zip(others, range(steane_table.num_circuit_errors)):
            result = analyzer.analyze(analyzer.aggregate([index]))
            steane_result = steane_analyzer.analyze(steane_analyzer.aggregate([steane_index]))
            assert get_summary(result) == get_summary(steane_result)

    # the logical bits of Z_2: it anticommutes with the logical X operator, bit 0, alone
    assert FaultAnalyzer(table, 1).aggregate([z_error]).logical_bits == 1


def test_flipped_detector() -> None:
    """The fault of ``_FLIPPED_DETECTOR`` is accepted, and leaves the noiseless output."""
    table = get_circuit_error_propagation_table(stim.Circuit(_FLIPPED_DETECTOR))
    analyzer = FaultAnalyzer(table, 0)
    aggregate = analyzer.aggregate([0])
    assert aggregate.flip_set == 0b11 and aggregate.measured_bits & 1
    result = analyzer.analyze(aggregate)
    assert result.acceptance_probability == 1 and result.within_bound
    assert [sector.syndrome for sector in result.sectors] == [0]


def test_no_data_qubits() -> None:
    """When every qubit is measured, the only sector is the empty syndrome of the empty code."""
    table = get_circuit_error_propagation_table(
        stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
    )
    analyzer = FaultAnalyzer(table, 1)
    assert analyzer.analyze(analyzer.aggregate([0])).acceptance_probability == 0
    result = analyzer.analyze(analyzer.aggregate([]))
    assert result.acceptance_probability == 1
    assert result.sectors == (SyndromeSector(0, 1.0, True),)


def test_residual_test_after_a_projection() -> None:
    """A tableau test fails after projecting ``|0>`` onto either eigenstate of ``X``.

    The test checks the rows that changed, so it must count the projected row among them.
    """
    stabilizers, phases = packed.from_stim_strings([stim.PauliString("Z")], 1)
    destabilizers, _ = packed.from_stim_strings([stim.PauliString("X")], 1)
    proxies, proxy_phases = packed.from_stim_strings([stim.PauliString("X")], 1)
    no_axes = np.zeros((0, 2), dtype=np.uint64)
    for outcome in (0, 1):
        assert not _restores_output(
            stabilizers,
            phases,
            destabilizers,
            no_axes,
            np.zeros(0, dtype=np.int64),
            proxies,
            proxy_phases,
            np.zeros(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.array([outcome], dtype=np.uint8),
            np.zeros(2, dtype=np.uint64),
        )


def test_errors() -> None:
    """Invalid arguments and unsupported codes raise the documented errors."""
    for error in (NonCssCodeError, MaxWeightTooLargeError, TooManyBranchesError):
        assert issubclass(error, FaultAnalysisError)
    table = get_circuit_error_propagation_table(
        stim.Circuit(
            "RX 0\nR 1\nCX 0 1\nX_ERROR(0.1) 0\nS[T] 0\nS_DAG[T] 1\nMPP X0*X1\nDETECTOR rec[-1]"
        )
    )
    with pytest.raises(ValueError, match="nonnegative"):
        FaultAnalyzer(table, -1)
    with pytest.raises(TypeError):
        FaultAnalyzer(table, 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FaultAnalyzer(table, True)
    with pytest.raises(ValueError, match="positive"):
        FaultAnalyzer(table, 0, max_branches=0)
    with pytest.raises(TypeError):
        FaultAnalyzer(table, 0, max_branches=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FaultAnalyzer(table, 0, max_cache_entries=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FaultAnalyzer(table, 0, max_branches=True)
    with pytest.raises(TypeError):
        FaultAnalyzer(table, 0, max_cache_entries=True)
    with pytest.raises(ValueError, match="positive"):
        FaultAnalyzer(table, 0, max_cache_entries=0)

    # errors of get_output_code propagate
    with pytest.raises(ValueError, match="distinct qubits"):
        FaultAnalyzer(table, 0, data_qubits=[0, 0])
    noncommuting = get_circuit_error_propagation_table(stim.Circuit("H 0\nS[T] 0\nH 0\nS[T] 0"))
    with pytest.raises(NoncommutingAxesError):
        FaultAnalyzer(noncommuting, 0)

    # the code, the cache, and the settings belong to the analyzer, and cannot be replaced
    analyzer = FaultAnalyzer(table, 0)
    read_only = [
        (analyzer, "code"),
        (analyzer, "cache"),
        (analyzer, "max_weight"),
        (analyzer, "css_weight"),
        (analyzer, "max_branches"),
        (analyzer.cache, "max_entries"),
    ]
    for owner, name in read_only:
        with pytest.raises(AttributeError):
            setattr(owner, name, getattr(owner, name))

    # indices of circuit errors: a repeated index cancels, a negative index counts from the end,
    # and an index past the end is an error
    num_errors = table.num_circuit_errors
    assert analyzer.aggregate([0, 0]) == analyzer.aggregate([])
    assert analyzer.aggregate([-1]) == analyzer.aggregate([num_errors - 1])
    with pytest.raises(IndexError):
        analyzer.aggregate([num_errors])

    # the five-qubit code is not CSS
    table = get_circuit_error_propagation_table(get_magic_state_preparation(FiveQubitCode()))
    with pytest.raises(NonCssCodeError, match="CSS"):
        FaultAnalyzer(table, 1, css_weight=True)
