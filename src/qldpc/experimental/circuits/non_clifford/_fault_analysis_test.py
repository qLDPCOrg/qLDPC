# SPDX-License-Identifier: Apache-2.0

"""Tests of ``FaultAnalyzer`` against independent oracles."""

from __future__ import annotations

import collections
import dataclasses
import itertools
import random
from collections.abc import Iterator, Sequence
from unittest import mock

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc._binary import pack_bits
from qldpc.circuits import get_encoding_circuit, with_remapped_qubits
from qldpc.codes import (
    C4Code,
    CSSCode,
    FiveQubitCode,
    QuantumHammingCode,
    QuditCode,
    SteaneCode,
    ToricCode,
)
from qldpc.codes.distance import CosetLeaderSearch, CosetMethod
from qldpc.experimental.circuits.non_clifford import (
    CircuitErrorPropagationTable,
    NoncommutingAxesError,
    NondeterministicDetectorError,
    OutputCode,
    _fault_analysis,
    get_circuit_error_propagation_table,
    get_output_code,
)
from qldpc.experimental.circuits.non_clifford._fault_analysis import (
    _MAX_PHASE_AXES,
    _MAX_PHASE_MEASURED,
    FaultAggregate,
    FaultAnalysisCache,
    FaultAnalysisError,
    FaultAnalyzer,
    MaxWeightTooLargeError,
    NonCssCodeError,
    SyndromeSector,
    TooManyBranchesError,
    _affine_skeleton_words,
    _Corrections,
    _get_affine_space,
    _PhaseTest,
    _restores_output,
    _SingleLabelMap,
)
from qldpc.experimental.circuits.non_clifford.conftest import (
    embed,
    get_noisy_steane_t_state_preparation,
    get_random_commuting_circuit,
)
from qldpc.experimental.conftest import apply_pauli, apply_rotation, get_circuit_state
from qldpc.experimental.objects import _packed_paulis as packed

_TOLERANCE = 1e-6

# The fault flips the detector, and its rotations flip it back through a nonzero offset of A_L.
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
    """A noisy, randomly signed copy of a circuit, with detectors of random output stabilizers."""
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
    """Circuits with commuting end-frame axes on 2, 3, and 4 qubits, and both Steane injections."""
    commuting = [get_random_commuting_circuit(rng, size) for size in (2, 3, 4)]
    steane = [get_magic_state_preparation(SteaneCode(), gate) for gate in ("S", "S_DAG")]
    return commuting + steane


def get_gottesman_code() -> QuditCode:
    """Gottesman's ``[[8, 3, 3]]`` code.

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


def get_measured_paulis(
    code: OutputCode, detectors: Sequence[int] | None = None
) -> list[stim.PauliString]:
    """The measured Paulis, in the order of ``FaultAnalyzer``, with their noiseless signs.

    ``detectors`` holds the indices of the post-selection detectors, all by default.
    """
    num_qubits = code.num_qubits
    if detectors is None:
        detectors = range(len(code.detectors))
    others = [
        sign * stim.PauliString({qubit: "Z"}) * stim.PauliString(num_qubits)
        for qubit, sign in zip(code.other_qubits, code.other_signs)
    ]
    stabilizers = [embed(h, code.data_qubits, num_qubits) for h in code.stabilizers]
    return [*(code.detectors[index] for index in detectors), *others, *stabilizers]


def get_anticommuting_bits(pauli: stim.PauliString, others: Sequence[stim.PauliString]) -> int:
    """The integer whose bit ``j`` is set if a Pauli string anticommutes with ``others[j]``."""
    return sum((not pauli.commutes(other)) << index for index, other in enumerate(others))


def project(
    state: npt.NDArray[np.complex128], pauli: stim.PauliString, flipped: bool
) -> npt.NDArray[np.complex128]:
    """Project a state onto the ``-1`` eigenspace of a Pauli string if flipped, else onto ``+1``."""
    return (state + (-1) ** flipped * apply_pauli(state, pauli)) / 2


def get_outcomes(
    state: npt.NDArray[np.complex128], paulis: list[stim.PauliString]
) -> dict[int, npt.NDArray[np.complex128]]:
    """The nonzero projections of a state onto the joint outcomes of commuting Pauli strings."""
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
    """The noisy Steane circuit with 64 deterministic detectors before the original detector."""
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
    """An orthonormal basis of the span of ``E|Ψ>`` for light Pauli strings ``E`` on the data."""
    vectors = [
        apply_pauli(state, embed(pauli, code.data_qubits, code.num_qubits))
        for pauli in get_light_paulis(len(code.data_qubits), max_weight, css_weight)
    ]
    left, values, _ = np.linalg.svd(np.array(vectors).T, full_matrices=False)
    return left[:, values > _TOLERANCE]


def get_dense_analysis(
    state: npt.NDArray[np.complex128],
    code: OutputCode,
    detectors: Sequence[int],
    span_bases: Sequence[npt.NDArray[np.complex128]],
) -> tuple[float, dict[int, tuple[float, int | None]]]:
    """The acceptance probability, and the probability and residual weight of each sector.

    By definition, from the state of ``get_state`` with a fault, with post-selection on the given
    detectors: the residual weight is the least ``w`` such that ``span_bases[w]`` contains the state
    of each branch, or None if there is none.
    """
    for index in detectors:
        state = project(state, code.detectors[index], False)
    acceptance = float(np.vdot(state, state).real)
    if acceptance < _TOLERANCE:
        return 0.0, {}
    measured = get_measured_paulis(code, ())
    others, stabilizers = measured[: len(code.other_qubits)], measured[len(code.other_qubits) :]
    sectors = {}
    for syndrome, sector in get_outcomes(state, stabilizers).items():
        within_bound = [True] * len(span_bases)
        for flips, branch in get_outcomes(sector, others).items():
            for index, qubit in enumerate(code.other_qubits):
                if flips >> index & 1:
                    branch = apply_pauli(branch, stim.PauliString({qubit: "X"}))
            branch = branch / np.linalg.norm(branch)
            for weight, basis in enumerate(span_bases):
                residual = branch - basis @ (basis.conj().T @ branch)
                within_bound[weight] &= bool(np.linalg.norm(residual) < _TOLERANCE)
        residual_weight = within_bound.index(True) if any(within_bound) else None
        sectors[syndrome] = (float(np.vdot(sector, sector).real) / acceptance, residual_weight)
    return acceptance, sectors


def check_against_state_vectors(
    table: CircuitErrorPropagationTable,
    analyzers: list[FaultAnalyzer],
    faults: Sequence[tuple[int, ...]],
) -> set[int | None]:
    """Check the analyses of faults against ``get_dense_analysis``, with each analyzer's code.

    Return the residual weights of the sectors.
    """
    noiseless = get_state(table)
    bases = [
        [
            get_span_basis(analyzer.code, noiseless, weight, analyzer.css_weight)
            for weight in range(analyzer.max_weight + 1)
        ]
        for analyzer in analyzers
    ]
    num_qubits = table.circuit.num_qubits
    residual_weights = set()
    for fault in faults:
        skeleton = stim.PauliString(num_qubits)
        for index in fault:
            skeleton *= packed.to_stim(table.packed_skeleton_paulis[index], 0, num_qubits)
        state = get_state(table, fault)
        for analyzer, span_bases in zip(analyzers, bases):
            code, detectors = analyzer.code, analyzer.post_selection_detectors
            acceptance, sectors = get_dense_analysis(state, code, detectors, span_bases)
            aggregate = analyzer.aggregate(fault)
            logicals = [
                embed(op, code.data_qubits, num_qubits)
                for op in (*code.logical_xs, *code.logical_zs)
            ]
            assert aggregate.measured_bits == get_anticommuting_bits(
                skeleton, get_measured_paulis(code, detectors)
            )
            assert aggregate.logical_bits == get_anticommuting_bits(skeleton, logicals)
            result = analyzer.analyze(aggregate)
            assert np.isclose(result.acceptance_probability, acceptance)
            assert np.isclose(analyzer.get_acceptance_probability(aggregate), acceptance)
            assert [sector.syndrome for sector in result.sectors] == sorted(sectors)
            for sector in result.sectors:
                probability, residual_weight = sectors[sector.syndrome]
                assert np.isclose(probability, 1 / len(result.sectors))
                assert sector.residual_weight == residual_weight
                residual_weights.add(residual_weight)
    return residual_weights


def get_analyzers(table: CircuitErrorPropagationTable) -> list[FaultAnalyzer]:
    """Analyzers in physical and, for a CSS code, CSS weight, with the largest valid bound <= 2."""
    analyzers = []
    for css_weight in (False, True):
        for max_weight in (2, 1, 0):
            try:
                analyzers.append(FaultAnalyzer(table, max_weight, css_weight=css_weight))
                break
            except (MaxWeightTooLargeError, NonCssCodeError):
                pass
    return analyzers


####################################################################################################
# tests


def test_random_circuits_against_state_vectors(rng: np.random.Generator) -> None:
    """Every single error and a random pair and triple when available, against state vectors.

    Also with post-selection on a random subset of the detectors.
    """
    for base in get_random_bases(rng):
        table = get_circuit_error_propagation_table(get_random_preparation(rng, base))
        num_errors = table.num_circuit_errors
        faults = [(index,) for index in range(num_errors)] + [
            tuple(int(index) for index in rng.choice(num_errors, size=size, replace=False))
            for size in (2, 3)
            if size <= num_errors
        ]
        num_detectors = len(get_output_code(table).detectors)
        selected = np.flatnonzero(rng.integers(2, size=num_detectors)).tolist()
        subset = FaultAnalyzer(table, 0, post_selection_detectors=selected)
        check_against_state_vectors(table, [*get_analyzers(table), subset], faults)


def test_steane_preparation_against_state_vectors(rng: np.random.Generator) -> None:
    """Single and paired faults of the Steane preparation, also with a one-entry cache."""
    # Noise on the first two CX gates and the readouts gives every residual weight and evicts
    # cache entries.  Also test X on a data qubit between the two layers of Y rotations.
    circuit = stim.Circuit()
    noisy_gates = False
    for instruction in get_noisy_steane_t_state_preparation():
        if instruction.name == "DEPOLARIZE2":
            if noisy_gates:
                continue
            noisy_gates = True
        circuit.append(instruction)
        if instruction.name == "CZ":
            circuit.append("X_ERROR", [3], 0.001)
    table = get_circuit_error_propagation_table(circuit)
    num_errors = table.num_circuit_errors
    # Sample one error per channel so that every pair of distinct channels occurs once.
    errors = [
        int(rng.choice(np.flatnonzero(table.error_channels == channel)))
        for channel in np.unique(table.error_channels)
    ]
    pairs = list(itertools.combinations(errors, 2))
    physical, css = analyzers = get_analyzers(table)
    assert physical.max_weight == css.max_weight == 1 and css.css_weight
    singles = [(j,) for j in range(num_errors)]
    assert check_against_state_vectors(table, [physical], singles) == {0, 1, None}
    check_against_state_vectors(table, analyzers, pairs)
    # the single faults alone evict entries from a one-entry cache, whatever pairs are drawn
    small = FaultAnalyzer(table, 1, max_cache_entries=1)
    for fault in singles + pairs:
        aggregate = physical.aggregate(fault)
        assert small.analyze(aggregate) == physical.analyze(aggregate)
    assert small.cache.max_entries == small.cache.num_flip_sets == small.cache.num_syndromes == 1
    assert small.cache.num_verdicts <= 1
    cache = physical.cache
    assert min(cache.num_flip_sets, cache.num_syndromes, cache.num_verdicts) > 1
    physical.cache.clear()
    assert physical.cache.num_flip_sets == physical.cache.num_syndromes == 0
    assert physical.cache.num_verdicts == 0
    assert physical.analyze(aggregate) == small.analyze(aggregate)


def test_cache_drops_its_oldest_entry() -> None:
    """A full table of the cache drops its oldest entry for each new one."""
    cache = FaultAnalysisCache(2)
    table: collections.OrderedDict[int, int] = collections.OrderedDict()
    assert [cache._store(table, key, -key) for key in range(4)] == [0, -1, -2, -3]
    assert table == {2: -2, 3: -3}


def test_no_logical_qubits_against_state_vectors() -> None:
    """Residual weights up to 1 and 2, by physical and CSS weight, without logical qubits."""
    circuit = stim.Circuit("RX 0 2\nR 1\nCX 0 1\nDEPOLARIZE1(0.1) 0 1 2\nS[T] 0\nS_DAG[T] 1")
    table = get_circuit_error_propagation_table(circuit)
    faults = list(itertools.combinations(range(table.num_circuit_errors), 2))
    expected = {1: {0, 1, None}, 2: {0, 1, 2}}
    analyses = {}
    for max_weight, css_weight in itertools.product((1, 2), (False, True)):
        analyzer = FaultAnalyzer(table, max_weight, css_weight=css_weight)
        assert not analyzer.code.logical_xs
        assert check_against_state_vectors(table, [analyzer], faults) == expected[max_weight]
        analyses[max_weight, css_weight] = [
            analyzer.analyze(analyzer.aggregate(fault)) for fault in faults
        ]
    assert analyses[2, False] != analyses[2, True]


def test_law_against_state_vectors(rng: np.random.Generator) -> None:
    """The outcomes of the measured Paulis on ``R_L†|Ψ>`` are uniform over ``A_L``."""
    circuits: list[tuple[stim.Circuit, list[int]]] = [
        (get_random_preparation(rng, base), []) for base in get_random_bases(rng)
    ]
    fixed = [
        # a flip set whose rows need a full reduction, with pivots past bit 63
        (get_steane_preparation_with_more_detectors(), [0b1100000000]),
        (stim.Circuit(_FLIPPED_DETECTOR), []),
        # 66 axes, and an axis past axis 63 with χ_l = -1
        (stim.Circuit("H 0\n" + "S[T] 0\n" * 66), []),
        (
            stim.Circuit("H 0 1\nSPP_DAG[T] Z0*X1\n" + "S[T] 0\n" * 63 + "S_DAG[T] 0\nS[T] 0"),
            [],
        ),
    ]
    for circuit, fixed_flip_sets in [*circuits, *fixed]:
        table = get_circuit_error_propagation_table(circuit)
        analyzer = FaultAnalyzer(table, 0)
        code = analyzer.code
        noiseless = get_state(table)
        measured = get_measured_paulis(code)
        axes = code.end_frame_t_axes
        # For circuits with at most three axes, check every subset.  Otherwise check the empty
        # and full sets and a random nonempty proper subset, which can be wider than 64 bits.
        full = (1 << len(axes)) - 1
        if len(axes) <= 3:
            flip_sets = set(range(full + 1))
        else:
            wide_rng = random.Random(int(rng.integers(2**32)))
            flip_sets = {0, full, wide_rng.randrange(1, full)}
        for flip_set in sorted(flip_sets.union(fixed_flip_sets)):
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
    """The logical class and least weight of each syndrome's light Pauli strings, by brute force."""
    table = get_circuit_error_propagation_table(get_magic_state_preparation(code))
    analyzer = FaultAnalyzer(table, max_weight, css_weight=css_weight)
    output = analyzer.code
    num_data = len(output.data_qubits)
    stabilizers = [h * h.sign for h in output.stabilizers]
    logicals = [*output.logical_xs, *output.logical_zs]

    def get_classes(bound: int) -> Iterator[tuple[int, int]]:
        for pauli in get_light_paulis(num_data, bound, css_weight):
            yield (
                get_anticommuting_bits(pauli, stabilizers),
                get_anticommuting_bits(pauli, logicals),
            )

    # The first bound at which a syndrome appears is its least weight.
    expected: dict[int, tuple[int, int]] = {}
    for weight in range(max_weight + 1):
        for syndrome, logical_class in get_classes(weight):
            previous, _ = expected.setdefault(syndrome, (logical_class, weight))
            assert previous == logical_class
    for syndrome in range(2 ** len(stabilizers)):
        assert analyzer._corrections.get_correction(syndrome) == expected.get(syndrome)

    # At the next weight, one syndrome with two logical classes suffices to disprove uniqueness.
    classes: dict[int, int] = {}
    assert any(
        classes.setdefault(syndrome, logical_class) != logical_class
        for syndrome, logical_class in get_classes(max_weight + 1)
    )
    with pytest.raises(MaxWeightTooLargeError, match="not below the distance"):
        FaultAnalyzer(table, max_weight + 1, css_weight=css_weight)


@pytest.mark.parametrize("method", ["brouwer_zimmermann", "connected_cluster"])
@pytest.mark.parametrize(("css_weight", "weight"), [(False, 2), (True, 1)])
def test_stabilizer_state_correction(method: CosetMethod, css_weight: bool, weight: int) -> None:
    """Check bounds equal to and one below the minimum weight for flipping Z0 and X1."""
    table = get_circuit_error_propagation_table(stim.Circuit("H 1"))
    analyzer = FaultAnalyzer(table, weight, css_weight=css_weight, method=method)

    # Flipping Z0 and X1 requires X support on qubit 0 and Z support on qubit 1.
    # X0 Z1 attains both minima: two qubits in all, one in each support.
    syndrome = get_anticommuting_bits(stim.PauliString("XZ"), analyzer.code.stabilizers)
    assert analyzer._corrections.get_correction(syndrome) == (0, weight)
    below = FaultAnalyzer(table, weight - 1, css_weight=css_weight, method=method)
    assert below._corrections.get_correction(syndrome) is None


@pytest.mark.parametrize(("css_weight", "swap"), [(True, False), (False, False), (False, True)])
def test_coupled_correction_frame(css_weight: bool, swap: bool) -> None:
    """Check corrections in a logical frame with Z support on the logical X operators."""
    circuit = get_magic_state_preparation(QuantumHammingCode(4))
    output = get_output_code(get_circuit_error_propagation_table(circuit))

    # Pin one logical Z so some syndromes on Z checks have no light X part.  Put it first,
    # before the X checks, and couple two remaining logical qubits by a logical CZ.
    stabilizers = [output.logical_zs[-1], *output.stabilizers]
    xs, zs = list(output.logical_xs[:-1]), list(output.logical_zs[:-1])
    xs[0] = xs[0] * zs[1]
    xs[1] = xs[1] * zs[0]
    if swap:
        # Physical weight also accepts a logical Z with X support.  Projecting the matching
        # logical X onto its X part would now give the identity.
        xs[0], zs[0] = zs[0], xs[0]
    logicals = xs + zs

    def bits(rows: Sequence[stim.PauliString]) -> npt.NDArray[np.uint8]:
        return np.array([np.concatenate(row.to_numpy()) for row in rows], dtype=np.uint8)

    corrections = _Corrections(bits(stabilizers), bits(logicals), 1, css_weight, "auto")
    expected = {
        get_anticommuting_bits(pauli, stabilizers): (
            get_anticommuting_bits(pauli, logicals),
            int(pauli.weight != 0),
        )
        for pauli in get_light_paulis(len(output.data_qubits), 1, css_weight)
    }
    # Count the extensions searched for one nonzero, correctable syndrome.
    # Only the swapped frame needs the general search over all extensions.
    sample = next(s for s in expected if s)
    with mock.patch.object(
        CosetLeaderSearch,
        "get_min_weights",
        autospec=True,
        side_effect=CosetLeaderSearch.get_min_weights,
    ) as queries:
        assert corrections.get_correction(sample) == expected[sample]
    num_extensions = sum(len(call.args[1]) for call in queries.call_args_list)
    assert num_extensions == (1 << len(xs) if swap else 1)

    # Check every syndrome for both metrics.  For the swapped frame it suffices to check the
    # labels of light errors, since the general search already has exhaustive tests.
    for syndrome in expected if swap else range(1 << len(stabilizers)):
        assert corrections.get_correction(syndrome) == expected.get(syndrome)


@pytest.mark.parametrize("css_weight", [False, True])
def test_corrections_at_bound_two(css_weight: bool) -> None:
    """Distinguish the minimum weight from the bound on a code with two logical qubits."""
    circuit = get_magic_state_preparation(ToricCode(6))
    table = get_circuit_error_propagation_table(circuit)
    # Both complementary searches must use the requested method.
    with mock.patch.object(
        CosetLeaderSearch, "__init__", autospec=True, side_effect=CosetLeaderSearch.__init__
    ) as init:
        analyzer = FaultAnalyzer(table, 2, css_weight=css_weight, method="connected_cluster")
    methods = collections.Counter(call.kwargs["method"] for call in init.call_args_list)
    assert methods == {"connected_cluster": 2}
    output = analyzer.code
    num_data = len(output.data_qubits)

    # Each example has weight at most two.  Enumerating through weight one therefore settles
    # the minimum, including for disjoint X and Z supports, which cost one only for CSS weight.
    light = {
        get_anticommuting_bits(pauli, output.stabilizers)
        for pauli in get_light_paulis(num_data, 1, css_weight)
    }
    for letters in ("Y", "XX", "XZ"):
        pauli = stim.PauliString(letters) * stim.PauliString(num_data)
        syndrome = get_anticommuting_bits(pauli, output.stabilizers)
        assert syndrome != 0
        weight = 1 if syndrome in light else 2
        label = get_anticommuting_bits(pauli, (*output.logical_xs, *output.logical_zs))
        assert analyzer._corrections.get_correction(syndrome) == (label, weight)

    # Choose an X that anticommutes with the last logical Z.  With no flips, the correction
    # must cancel the fault's logical label, not just its syndrome.
    pauli = stim.PauliString(num_data)
    pauli[output.logical_zs[-1].pauli_indices("Z")[0]] = "X"
    syndrome = get_anticommuting_bits(pauli, output.stabilizers)
    label = get_anticommuting_bits(pauli, (*output.logical_xs, *output.logical_zs))
    matched = FaultAggregate(0, syndrome, label)
    mismatched = FaultAggregate(0, syndrome, 0)
    assert analyzer.analyze(matched).sectors == (SyndromeSector(syndrome, 1),)
    assert analyzer.analyze(mismatched).sectors == (SyndromeSector(syndrome, None),)


@pytest.mark.parametrize("css_weight", [False, True])
def test_corrections_many_logical_qubits(css_weight: bool) -> None:
    """Two Y errors agree on the Z checks but require different X supports at physical weight one.

    At CSS weight one, ``X0 Z31`` also has the syndrome of ``Y31``.
    """
    circuit = get_magic_state_preparation(QuantumHammingCode(5))
    # Add an X0 X31 stabilizer.  X0 and X31 are equivalent, but Z0 and Z31 are not.
    circuit.append("H", [31])
    circuit.append("CX", [31, 0])
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 1, css_weight=css_weight, method="connected_cluster")
    output = analyzer.code
    assert output.num_logical_qubits == 21
    for qubit in (0, 31):
        pauli = stim.PauliString(32)
        pauli[qubit] = "Y"
        syndrome = get_anticommuting_bits(pauli, output.stabilizers)
        label = get_anticommuting_bits(pauli, (*output.logical_xs, *output.logical_zs))
        assert analyzer._corrections.get_correction(syndrome) == (label, 1)


def test_automatic_weight_follows_the_stabilizer_group() -> None:
    """With ``css_weight=None``, physical weight is chosen for a code that is not CSS."""
    table = get_circuit_error_propagation_table(get_magic_state_preparation(FiveQubitCode()))
    assert FaultAnalyzer(table, 1, css_weight=None).css_weight is False


@pytest.mark.parametrize("method", ["brouwer_zimmermann", "connected_cluster"])
def test_methods(method: CosetMethod) -> None:
    """Both methods for finding light Pauli strings give the same results as the default."""
    table = get_circuit_error_propagation_table(get_noisy_steane_t_state_preparation())
    for css_weight in (False, True):
        default = FaultAnalyzer(table, 1, css_weight=css_weight)
        with mock.patch.object(
            CosetLeaderSearch, "__init__", autospec=True, side_effect=CosetLeaderSearch.__init__
        ) as init:
            analyzer = FaultAnalyzer(table, 1, css_weight=css_weight, method=method)
        assert init.call_args.kwargs["method"] == method
        residual_weights = set()
        for index in range(table.num_circuit_errors):
            aggregate = default.aggregate([index])
            result = analyzer.analyze(aggregate)
            assert result == default.analyze(aggregate)
            residual_weights |= {sector.residual_weight for sector in result.sectors}
        assert residual_weights == {0, 1, None}


def test_branches() -> None:
    """Two sectors and ``max_branches`` for an X error before ``T ⊗ T†`` on a Bell pair."""
    circuit = stim.Circuit("RX 0\nR 1\nCX 0 1\nX_ERROR(0.1) 0\nS[T] 0\nS_DAG[T] 1")
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 0)
    result = analyzer.analyze(analyzer.aggregate([0]))
    assert result.acceptance_probability == 1
    assert result.sectors == (SyndromeSector(2, None), SyndromeSector(3, None))
    assert analyzer.aggregate([]) == FaultAggregate(0, 0, 0)
    noiseless = analyzer.analyze(analyzer.aggregate([]))
    assert noiseless.acceptance_probability == 1
    assert noiseless.sectors == (SyndromeSector(0, 0),)
    capped = FaultAnalyzer(table, 0, max_branches=1)
    assert capped.get_acceptance_probability(analyzer.aggregate([0])) == 1
    with pytest.raises(TooManyBranchesError, match="2 branches"):
        capped.analyze(analyzer.aggregate([0]))
    at_cap = FaultAnalyzer(table, 0, max_branches=2)
    assert at_cap.analyze(analyzer.aggregate([0])) == result
    assert at_cap.max_branches == 2 and at_cap.max_weight == 0 and not at_cap.css_weight
    assert at_cap.table is table

    # a rejected fault is not capped
    circuit.append(stim.Circuit("X_ERROR(0.1) 2\nM 2\nDETECTOR rec[-1]"))
    capped = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0, max_branches=1)
    rejected = capped.analyze(capped.aggregate([0, 1]))
    assert rejected.acceptance_probability == 0 and rejected.sectors == ()


@pytest.mark.parametrize(
    ("circuit", "faults", "acceptance", "sectors"),
    [
        # two branches with different verdicts, in either order
        (
            "H 0\nS[T] 0\nSPP[T] Z0*X1\nZ_ERROR(0.1) 1\nSPP_DAG[T] Z0*X1\nZ_ERROR(0.1) 0\nM 1",
            ([0], [0, 1]),
            1.0,
            [(0, None)],
        ),
        # a detector row with two detector bits
        (
            "RX 0\nR 1\nCX 0 1\nY_ERROR(0.1) 0\nS[T] 0\nS_DAG[T] 1\n"
            + "MPP X0*X1\nDETECTOR rec[-1]\n" * 2,
            ([0],),
            0.5,
            [(2, None)],
        ),
        # axes with χ_0 χ_1 = -1
        (
            "H 0 1\nX_ERROR(0.1) 0\nS[T] 0\nSPP_DAG[T] Z0*X1\nMPP X0\nDETECTOR rec[-1]",
            ([0],),
            1.0,
            [(0, 0)],
        ),
        # a random detector past bit 63, from a flip set of 65 axes
        (
            "H 0 1\nS[T] 0\nX_ERROR(0.1) 0\nSPP[T] Z0*X1\n"
            + "S[T] 0\nSPP[T] Z0*X1\n" * 32
            + "M 2\n"
            + "DETECTOR rec[-1]\n" * 66
            + "MPP Y0\nDETECTOR rec[-1]",
            ([0],),
            0.5,
            [(0, 0)],
        ),
        (
            "RX 0\nR 1\nCX 0 1\nX_ERROR(0.1) 0\nS[T] 0\nS_DAG[T] 1\nM 2\n"
            + "DETECTOR rec[-1]\n" * 64,
            ([0],),
            1.0,
            [(2, None), (3, None)],
        ),
    ],
)
def test_fixed_faults(
    circuit: str,
    faults: tuple[list[int], ...],
    acceptance: float,
    sectors: list[tuple[int, int | None]],
) -> None:
    """Small faults with known acceptance and sectors at ``w = 0``."""
    table = get_circuit_error_propagation_table(stim.Circuit(circuit))
    analyzer = FaultAnalyzer(table, 0)
    for fault in faults:
        result = analyzer.analyze(analyzer.aggregate(fault))
        assert result.acceptance_probability == acceptance
        assert [dataclasses.astuple(sector) for sector in result.sectors] == sectors
    check_against_state_vectors(table, [analyzer], [tuple(fault) for fault in faults])


def test_representative_clears_logical_bits() -> None:
    """A representative without the flipped T gate, and so without logical bits, at ``w = 0``.

    The skeleton Pauli string ``P_F = X`` of the error is the skeleton stabilizer ``S`` of ``|+>``,
    so the error leaves the noiseless state ``T†|+>``.  It flips the T gate and anticommutes with
    logical operators of the output.  Its representative has ``P_F S = I`` and no flipped T gate,
    so the logical bits of ``S`` cancel those of ``P_F``, and its residual weight is 0.
    """
    table = get_circuit_error_propagation_table(stim.Circuit("H 0\nX_ERROR(0.1) 0\nS_DAG[T] 0"))
    analyzer = FaultAnalyzer(table, 0)
    check_against_state_vectors(table, [analyzer], [(0,)])
    aggregate = analyzer.aggregate([0])
    assert aggregate.flip_set == 1 and aggregate.logical_bits
    (representative,) = analyzer._get_representatives([0])
    assert representative == (0, 0, 0)
    assert analyzer.analyze(FaultAggregate(*representative)) == analyzer.analyze(aggregate)


def test_post_selection_detectors() -> None:
    """Post-selection on some of the detectors, across bit 64, against state vectors."""
    # 66 copies of a deterministic detector, then one that the fault makes random
    circuit = stim.Circuit(
        "H 0 1\nS[T] 0\nX_ERROR(0.1) 0\nSPP[T] Z0*X1\n"
        + "S[T] 0\nSPP[T] Z0*X1\n" * 32
        + "M 2\n"
        + "DETECTOR rec[-1]\n" * 66
        + "MPP Y0\nDETECTOR rec[-1]"
    )
    table = get_circuit_error_propagation_table(circuit)
    for detectors, acceptance in [((), 1.0), ((0, 65), 1.0), ((65, 66), 0.5)]:
        analyzer = FaultAnalyzer(table, 0, post_selection_detectors=detectors)
        assert analyzer.post_selection_detectors == detectors
        assert analyzer.get_acceptance_probability(analyzer.aggregate([0])) == acceptance
        check_against_state_vectors(table, [analyzer], [(0,)])

    # Only detector 64 sees the flipped readout.  Selecting it twice still rejects the fault.
    circuit = stim.Circuit(
        "M 0\n" + "DETECTOR rec[-1]\n" * 64 + "X_ERROR(0.1) 1\nM 1\nDETECTOR rec[-1]"
    )
    table = get_circuit_error_propagation_table(circuit)
    unselected, crossing = (
        FaultAnalyzer(table, 1, post_selection_detectors=detectors)
        for detectors in (range(64), [64, 63, 64])
    )
    assert crossing.post_selection_detectors == (63, 64)
    assert unselected.get_acceptance_probability(unselected.aggregate([0])) == 1
    assert crossing.get_acceptance_probability(crossing.aggregate([0])) == 0
    check_against_state_vectors(table, [unselected, crossing], [(0,)])


@pytest.mark.parametrize(
    "num_qubits, num_errors, num_measured, use_product",
    [
        (65, 0, 129, False),
        (65, 1024, 0, False),
        (65, 1024, 8, False),
        (257, 640, 129, False),  # the transpose would be too large
        (65, 1024, 130, True),
    ],
)
def test_error_measurements(
    num_qubits: int, num_errors: int, num_measured: int, use_product: bool
) -> None:
    """Packed multiplication and pairwise commutation preserve bit order across words."""
    middle = "_" * (num_qubits - 2)
    first = stim.PauliString("X" + middle + "Z")
    last = stim.PauliString("_" + middle + "Y")
    errors = [first, last, first * last, stim.PauliString(num_qubits)]
    measured = [first, -last, stim.PauliString("Z" + middle + "Y")]
    batch = list(itertools.islice(itertools.cycle(errors), num_errors))
    checks = list(itertools.islice(itertools.cycle(measured), num_measured))
    error_words = packed.from_stim_strings(batch, num_qubits)[0]
    measured_words = packed.from_stim_strings(checks, num_qubits)[0]
    error_words.flags.writeable = False

    expected = [get_anticommuting_bits(error, checks) for error in errors]
    with mock.patch.object(
        _fault_analysis, "multiply_packed", wraps=_fault_analysis.multiply_packed
    ) as product:
        actual = _fault_analysis._get_error_measurements(error_words, measured_words)
    assert actual == tuple(itertools.islice(itertools.cycle(expected), num_errors))
    assert product.called == use_product


def test_more_than_64_measured_paulis() -> None:
    """The fault of ``_FLIPPED_DETECTOR`` is accepted, also with its detector repeated 70 times."""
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
        return (
            (point & 1) * every_copy
            | (point >> 1 & 1) * every_copy << copies
            | (point >> 2) << (2 * copies)
        )

    for flip_set in range(4):
        expected = {repeat(point) for point in get_points(analyzer, flip_set)}
        assert get_points(repeated_analyzer, flip_set) == expected
    aggregate = analyzer.aggregate([0])
    assert aggregate.flip_set == 0b11 and aggregate.measured_bits & 1
    result = repeated_analyzer.analyze(repeated_analyzer.aggregate([0]))
    assert result == analyzer.analyze(aggregate)
    assert result.acceptance_probability == 1
    assert result.sectors == (SyndromeSector(0, 0),)


def test_rewritten_circuit_with_custom_data_qubits() -> None:
    """A discarded qubit, a measured qubit without a detector, and data qubits in any order."""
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


def test_affine_skeleton_words() -> None:
    """The first independent columns preserve a signed offset and unsorted pivot order."""
    bits = np.zeros((4, 130), dtype=np.uint8)
    bits[:, 1] = [1, 1, 0, 0]
    bits[:, 65] = [0, 0, 1, 0]
    bits[:, 66] = bits[:, 1] ^ bits[:, 65]
    bits[:, 129] = [0, 0, 0, 1]
    bits.flags.writeable = False
    reduced = _affine_skeleton_words(bits)
    assert reduced.tolist() == [[1], [1], [2], [4]]

    # The first two axes fix bit 0 to one.  The other axes free bits 2 and 1 in that order.
    measured = np.array([[1], [1], [4], [2]], dtype=np.uint64)
    signs = np.zeros(4, dtype=np.uint8)
    for words in (pack_bits(bits), reduced):
        offset, rows, pivots = _get_affine_space(np.arange(4), words, measured, signs, 3)
        assert offset.tolist() == [1]
        assert rows.tolist() == [[4], [2]]
        assert pivots.tolist() == [2, 1]


def test_affine_skeleton_limits() -> None:
    """Keep nonzero single-word inputs intact.  Allow zero words at rank zero."""
    for shape in ((0, 128), (3, 0), (2048, 128), (2, 16384), (3, 32)):
        bits = np.ones(shape, dtype=np.uint8)
        assert np.array_equal(_affine_skeleton_words(bits), pack_bits(bits))
    assert _affine_skeleton_words(np.zeros((2, 128), dtype=np.uint8)).shape == (2, 0)


def test_more_than_64_data_qubits() -> None:
    """Single faults of the Steane preparation give the same analyses with its qubits past 63."""
    steane = get_noisy_steane_t_state_preparation()
    order = [4, 3, 5, 6, 1, 2, 7, 8, 9, 10, 11]
    moved = with_remapped_qubits(steane, {0: 0} | {qubit: 64 + i for i, qubit in enumerate(order)})
    table = get_circuit_error_propagation_table(moved)
    steane_table = get_circuit_error_propagation_table(steane)
    assert table.num_circuit_errors == steane_table.num_circuit_errors

    def get_summary(
        analyzer: FaultAnalyzer, index: int
    ) -> tuple[float, collections.Counter[int | None]]:
        result = analyzer.analyze(analyzer.aggregate([index]))
        weights = collections.Counter(sector.residual_weight for sector in result.sectors)
        return result.acceptance_probability, weights

    for css_weight in (False, True):
        analyzer = FaultAnalyzer(table, 1, css_weight=css_weight)
        steane_analyzer = FaultAnalyzer(steane_table, 1, css_weight=css_weight)
        assert len(analyzer.code.data_qubits) == 70
        for index in range(table.num_circuit_errors):
            assert get_summary(analyzer, index) == get_summary(steane_analyzer, index)


def test_bits_past_bit_63() -> None:
    """Flip sets and logical bits of single faults past bit 63."""
    circuit = stim.Circuit(
        "H 0 1\nS[T] 0\nX_ERROR(0.1) 0\nSPP[T] Z0*X1\n" + "S[T] 0\nSPP[T] Z0*X1\n" * 32
    )
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0)
    assert analyzer.aggregate([0]).flip_set == (1 << 66) - 2

    qubits = " ".join(map(str, range(33)))
    circuit = stim.Circuit(f"H {qubits}\nS[T] {qubits}\nX_ERROR(0.1) 32")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0)
    aggregate = analyzer.aggregate([0])
    assert aggregate.logical_bits >> 64
    result = analyzer.analyze(aggregate)
    assert result.acceptance_probability == 1
    assert None in {sector.residual_weight for sector in result.sectors}


def test_residual_weights_past_bit_63() -> None:
    """Residual weights of faults on qubits 63 to 65 of ``|0>^65 |+>``, in both weights."""
    circuit = stim.Circuit("H 65\nX_ERROR(0.1) 63 64\nZ_ERROR(0.1) 65")
    table = get_circuit_error_propagation_table(circuit)
    paulis = [table.get_error_pauli(index) for index in range(table.num_circuit_errors)]
    x63, x64, z65 = (
        paulis.index(stim.PauliString(name) * stim.PauliString(66))
        for name in ("X63", "X64", "Z65")
    )
    faults: list[tuple[int, ...]] = [(x64,), (x64, z65), (x63, x64, z65)]
    expected: dict[tuple[bool, int], list[int | None]] = {
        (False, 1): [1, None, None],
        (False, 2): [1, 2, None],
        (True, 1): [1, 1, None],
        (True, 2): [1, 1, 2],
    }
    for (css_weight, max_weight), residual_weights in expected.items():
        analyzer = FaultAnalyzer(table, max_weight, css_weight=css_weight)
        code = analyzer.code
        stabilizers = [embed(h, code.data_qubits, code.num_qubits) for h in code.stabilizers]
        for fault, residual_weight in zip(faults, residual_weights):
            pauli = stim.PauliString(66)
            for index in fault:
                pauli *= paulis[index]
            syndrome = get_anticommuting_bits(pauli, stabilizers)
            assert syndrome >> 64
            result = analyzer.analyze(analyzer.aggregate(fault))
            assert result.sectors == (SyndromeSector(syndrome, residual_weight),)


def test_no_data_qubits() -> None:
    """When every qubit is measured, the only sector is the empty syndrome of the empty code."""
    table = get_circuit_error_propagation_table(
        stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
    )
    analyzer = FaultAnalyzer(table, 1)
    assert analyzer.analyze(analyzer.aggregate([0])).acceptance_probability == 0
    result = analyzer.analyze(analyzer.aggregate([]))
    assert result.acceptance_probability == 1
    assert result.sectors == (SyndromeSector(0, 0),)


@pytest.mark.parametrize(("num_qubits", "qubit"), [(1, 0), (65, 64)])
def test_residual_test_after_a_projection(num_qubits: int, qubit: int) -> None:
    """The residual test fails after projecting ``|0>`` onto either eigenstate of ``X``."""

    def get_words(letter: str, qubits: range) -> npt.NDArray[np.uint64]:
        strings = [stim.PauliString({q: letter}) * stim.PauliString(num_qubits) for q in qubits]
        return packed.from_stim_strings(strings, num_qubits)[0]

    stabilizers, destabilizers = (
        get_words("Z", range(num_qubits)),
        get_words("X", range(num_qubits)),
    )
    proxies = get_words("X", range(qubit, qubit + 1))
    phases = np.zeros(num_qubits, dtype=np.int64)
    num_words = stabilizers.shape[1]
    for outcome in (0, 1):
        assert not _restores_output(
            stabilizers,
            phases,
            destabilizers,
            np.zeros((0, num_words), dtype=np.uint64),
            np.zeros(0, dtype=np.int64),
            proxies,
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.array([outcome], dtype=np.uint8),
            np.zeros(num_words, dtype=np.uint64),
        )


def test_single_label_map() -> None:
    """The map recovers both label bits and flags inconsistent dependent columns."""
    high = 1 << 70
    axes = [(high | 1, 3), (1, 1), (high, 2), (0, 3)] + [(0, 0)] * 64 + [(high, 0)]
    labels = _SingleLabelMap(axes)
    assert [labels.label(y) for y in (0, 1, high, high | 1)] == [0, 1, 2, 3]
    assert labels.exceptions == (1 << 3) | (1 << 68)


def test_mapped_restoration() -> None:
    """Skip the shared map for unsupported branches and flip sets with a marked occurrence."""
    circuit = stim.Circuit(
        "H 0\nS[T] 0\nSPP[T] Z0*X1\nSPP_DAG[T] Z0*X1\n"
        "SPP[T] X1\nSPP_DAG[T] X1\nM 1\nDETECTOR rec[-1]"
    )
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0, max_cache_entries=1)
    logicals = (*analyzer.code.logical_xs, *analyzer.code.logical_zs)
    z = get_anticommuting_bits(stim.PauliString("Z"), logicals)
    with (
        mock.patch(f"{FaultAnalyzer.__module__}._SingleLabelMap", wraps=_SingleLabelMap) as build,
        mock.patch.object(
            analyzer, "_get_restoring_class", wraps=analyzer._get_restoring_class
        ) as solve,
    ):
        # A single flipped Z0 X1 needs Z on outcome 1.  Flipping both cancels the rotations.
        assert analyzer.analyze(FaultAggregate(2, 1, z)).sectors == (SyndromeSector(0, 0),)
        assert analyzer.analyze(FaultAggregate(2, 1, 0)).sectors == (SyndromeSector(0, None),)
        assert analyzer.analyze(FaultAggregate(6, 0, 0)).sectors == (SyndromeSector(0, 0),)
        assert not solve.called and build.call_count == 1

        # Outcome 1 sets both the detector and record bits.  This branch is in the measured
        # span but has no signed support for the pair.
        accepted = analyzer._accept(FaultAggregate(6, 0, 0))
        assert accepted is not None
        entry, _ = accepted
        assert analyzer._get_mapped_class(entry, 6, 0b11) is None
        # The pair's entry cannot verify a branch for a different flip set.
        assert analyzer._get_mapped_class(entry, 2, 0) is None

        # X1 has the same measured column but not the Z label.  Solve for this flip set.
        assert analyzer.analyze(FaultAggregate(8, 1, 0)).sectors == (SyndromeSector(0, 0),)
        assert solve.call_count == 1
        analyzer.cache.clear()
        assert analyzer.analyze(FaultAggregate(2, 1, z)).sectors == (SyndromeSector(0, 0),)
        assert build.call_count == 2 and solve.call_count == 1


def test_label_map_limits() -> None:
    """Oversized circuits use the per-flip-set solver without building the map."""
    table = get_circuit_error_propagation_table(stim.Circuit("H 0\nS[T] 0"))
    for wide in (False, True):
        analyzer = FaultAnalyzer(table, 0)
        fault = analyzer.aggregate([])
        assert analyzer.get_acceptance_probability(fault) == 1
        if wide:
            analyzer._num_measured = 32768
        else:
            analyzer._axis_bits = ((0, 0),) * 2048
        with (
            mock.patch(
                f"{FaultAnalyzer.__module__}._SingleLabelMap", wraps=_SingleLabelMap
            ) as build,
            mock.patch.object(
                analyzer, "_get_restoring_class", wraps=analyzer._get_restoring_class
            ) as solve,
        ):
            assert analyzer.analyze(fault).sectors == (SyndromeSector(0, 0),)
            assert solve.called and not build.called


def test_direct_residual_test() -> None:
    """Check when the measured qubits distinguish the terms of a rotation.

    Qubit 0 starts in |0⟩ for ``P = X`` or |+⟩ for ``P = Y`` or ``Z``, then gets a T gate about
    ``P``.
    Its logical Z operator is ``Z0``, so ``X0``, ``Y0``, and ``Z0`` have the three nonzero logical
    classes, whatever the logical X operator.  Qubits 1 and 2 are measured, and the detector is the
    outcome of qubit 2.  Each fault is an X error on qubit 1, around the T and T† gates about
    ``A = Z1*X2*P0``.  Both faults flip the outcome of qubit 1, and:

    - Before both gates, the error flips both gates, which still cancel, so the residual weight is
      0.  The two axes of its flip set have the same commutations with the measured Paulis and the
      logical operators, so the single-label test decides.
    - Between the gates, the error also rotates qubits 0 and 2 by ``(1 ± i X2 P0)/√2``.  The branch
      that flips the outcome of qubit 2 holds a logical error.  So the residual weight is 0 with
      post-selection on the detector and None without it.  The single-label test decides both cases.

    Without ``X2`` in ``A``, each axis commutes with every measured Pauli but anticommutes with a
    logical operator.  Both faults therefore require the phase test.
    """
    for pauli, record in itertools.product("XYZ", ("", "X2*")):
        prepare = "" if pauli == "X" else "H 0\n"
        axis = f"Z1*{record}{pauli}0"
        circuit = stim.Circuit(
            f"{prepare}SPP[T] {pauli}0\nX_ERROR(0.1) 1\nSPP[T] {axis}\nX_ERROR(0.1) 1\n"
            f"SPP_DAG[T] {axis}\nM 1 2\nDETECTOR rec[-1]"
        )
        table = get_circuit_error_propagation_table(circuit)
        selected, unselected = (
            FaultAnalyzer(table, 0, post_selection_detectors=detectors) for detectors in (None, ())
        )
        assert selected.code.num_logical_qubits == 1
        with (
            mock.patch.object(selected, "_test_phase", wraps=selected._test_phase) as phase,
            mock.patch.object(unselected, "_test_phase", wraps=unselected._test_phase) as hidden,
            mock.patch(
                f"{FaultAnalyzer.__module__}._restores_output", wraps=_restores_output
            ) as restores,
        ):
            weights = check_against_state_vectors(table, [selected, unselected], [(0,), (1,)])
        assert weights == {0, None}
        assert phase.called == hidden.called == (not record)
        if record:
            assert not restores.called

    # In the last circuit without post-selection, the fault between the gates has proxy outcomes
    # 0 and 2.  It flips the outcome of qubit 1, but 1 is not a supported proxy outcome.
    entry = unselected._get_flip_set_entry(unselected.aggregate([1]).flip_set)
    assert unselected._get_restoring_class(entry, 1) is None


@pytest.mark.parametrize("extra_pairs", [0, _MAX_PHASE_AXES // 2])
@pytest.mark.parametrize(("css_weight", "frame"), [(False, ""), (True, "H 0\n")])
def test_signed_restoration(css_weight: bool, frame: str, extra_pairs: int) -> None:
    """Test both lifts, both imaginary phases, and projections outside the Pauli orbit.

    The ideal state is T|+⟩ on qubit 0.  Flipping a positive or negative Z rotation alone
    translates it by X or Y, respectively.  Flipping both signs cancels, while two positive
    flips give Z.  A flipped Z0 X1 adds Z when the record changes.  Flipping Z0 X1 and X1
    together instead projects onto a Z eigenstate on either outcome.  A final Hadamard
    exchanges X and Z to exercise both logical bits.
    """
    # Put the first active detector beyond the low word and repeat it to give a dropped bit.
    # The extra inverse pairs cancel in the ideal circuit.  Flip each sign of the last pair
    # separately to check both labels beyond the first 512 axes.
    padding = 64
    circuit = stim.Circuit(
        "H 0\nS[T] 0\nS[T] 0\nS_DAG[T] 0\nSPP[T] Z0*X1\nSPP_DAG[T] Z0*X1\n"
        "SPP[T] X1\nSPP_DAG[T] X1\n"
        + "S[T] 0\nS_DAG[T] 0\n" * extra_pairs
        + f"{frame}M 1\n"
        + "DETECTOR\n" * padding
        + "DETECTOR rec[-1]\n" * 2
    )
    table = get_circuit_error_propagation_table(circuit)
    analyzer = FaultAnalyzer(table, 0, css_weight=css_weight, max_cache_entries=1)
    logicals = (*analyzer.code.logical_xs, *analyzer.code.logical_zs)
    paulis = "ZYX" if frame else "XYZ"
    x, y, z = (get_anticommuting_bits(stim.PauliString(p), logicals) for p in paulis)
    changed = 0b11 << padding
    cases = [
        (0b001001, changed, y),
        (0b001100, changed, x),
        (0b001001, 0, x),
        (0b000101, 0, 0),
        (0b000011, 0, z),
        (0b101000, changed, None),
        (0b101000, 0, None),
        (0b100001, changed, x),
    ]
    if extra_pairs:
        positive = 1 << (table.num_t_gates - 2)
        cases.extend([(positive, 0, x), (positive << 1, 0, y)])

    # Calibrate first on a translated branch, then in reverse order after clearing.  Evicting
    # individual verdicts and flip sets must not require another calibration.
    for order in (cases, cases[::-1]):
        analyzer.cache.clear()
        with mock.patch.object(analyzer, "_test_general", wraps=analyzer._test_general) as general:
            for flips, record, label in order:
                for requested in range(4):
                    result = analyzer.analyze(FaultAggregate(flips, record, requested))
                    weight = 0 if requested == label else None
                    assert result.sectors == (SyndromeSector(0, weight),)
                    # Only rotations 3 through 6 act on the record qubit.
                    assert result.acceptance_probability == (0.5 if flips & 0b1111000 else 1)
            assert general.call_count == 4

    # The measured pivot agrees, but a dropped record bit does not.  Also check cancellation
    # within the measured span: opposite Z0 X1 rotations cannot change the record.
    entry = analyzer._get_flip_set_entry(0b001001)
    full_branch = changed | (1 << circuit.num_detectors)
    inconsistent = full_branch ^ (1 << (padding + 1))
    assert analyzer._test_phase(entry, inconsistent, x) is None
    cancelled = analyzer._get_flip_set_entry(0b011001)
    assert analyzer._test_phase(cancelled, full_branch, x) is None
    assert analyzer.analyze(FaultAggregate(0b011001, changed, x)).acceptance_probability == 0

    # With no post-selection both outcomes contribute to the same sector.  Only the second
    # needs the additional Z, so a correction for the first does not restore the sector.
    hidden = FaultAnalyzer(table, 0, post_selection_detectors=())
    assert hidden.analyze(FaultAggregate(0b001001, 0, x)).sectors == (SyndromeSector(0, None),)


def test_empty_phase_calibration() -> None:
    """A calibration with no match rules out both imaginary phases without retrying."""
    circuit = stim.Circuit("H 0\nS[T] 0\nS_DAG[T] 0\nS[T] 0")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0)
    # Supply only identity representatives to construct a failed calibration.  Neither sign
    # of a quarter turn about Z preserves T|+⟩.
    analyzer._class_duals.fill(0)
    with mock.patch.object(analyzer, "_test_general", wraps=analyzer._test_general) as general:
        for flips in (1, 2):
            entry = analyzer._get_flip_set_entry(flips)
            assert analyzer._test_phase(entry, 0, 0) is False
        assert general.call_count == 4


@pytest.mark.parametrize(
    ("num_axes", "num_measured", "rank", "fits"),
    [
        (512, 8192, 509, True),  # full allowance, even above the low-rank limit
        (513, 8192, 192, True),
        (513, 8192, 320, False),  # the work fits, but the rank is too high
        (512, 8193, 1, True),
        (1024, 8192, 96, True),
        (1024, 8192, 192, False),  # more axes make rank 192 too expensive
        (1024, 16384, 32, True),
        (1024, 16384, 96, False),  # doubling the measured width rules out rank 96
        (200, 16384, 96, True),
        (200, 16384, 192, False),  # charge at least 512 axes, even for a narrow input
    ],
)
def test_phase_limits(num_axes: int, num_measured: int, rank: int, fits: bool) -> None:
    """Both active pairs cancel and share the same setup, even when setup fails."""
    circuit = stim.Circuit("H 0\nS[T] 0\nS_DAG[T] 0\nS[T] 0")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0)
    first = analyzer._get_flip_set_entry(0b011)
    second = analyzer._get_flip_set_entry(0b110)
    assert first.contains(0) and second.contains(0)
    axes = analyzer._axis_bits
    assert axes is not None

    # Introduce the last independent column last, with its pivot in the highest position.
    padding = num_axes - len(axes)
    independent = tuple((1 << i, 0) for i in range(num_measured - rank, num_measured))
    analyzer._axis_bits = axes + ((0, 0),) * (padding - rank) + independent
    analyzer._flipped_axes = np.pad(analyzer._flipped_axes, (0, padding))
    analyzer._num_measured = num_measured
    with (
        mock.patch.object(_PhaseTest, "build", wraps=_PhaseTest.build) as build,
        mock.patch.object(
            type(first), "contains", autospec=True, side_effect=type(first).contains
        ) as contains,
        mock.patch.object(analyzer, "_test_general", wraps=analyzer._test_general) as general,
    ):
        # Reuse a successful setup or skip a failed one before checking support again.
        assert analyzer._test_correction(first, 0, 0)
        assert analyzer._test_correction(second, 0, 0)
        assert build.call_count == 1
        assert contains.call_count == (2 if fits else 1)
        assert general.call_count == (0 if fits else 2)
        analyzer.cache.clear()
        assert analyzer._test_correction(first, 0, 0)
        assert build.call_count == 2


def test_phase_setup_stops_at_excess_pivot() -> None:
    """The 257th independent column rules out setup before the remaining columns are read."""
    visited = []

    class Columns(list[tuple[int, int]]):
        def __iter__(self) -> Iterator[tuple[int, int]]:
            for column in super().__iter__():
                visited.append(column)
                yield column

    # The first column supplies the invisible logical label.  The next 257 supply pivots.
    prefix = [(0, 1)] + [(1 << i, 0) for i in range(257)]
    axes = Columns(prefix + [(0, 0)] * (513 - len(prefix)))
    with mock.patch.object(
        _PhaseTest, "_project", autospec=True, side_effect=_PhaseTest._project
    ) as project:
        assert _PhaseTest.build(axes, np.zeros(len(axes), dtype=np.uint8), 257) is None
        assert visited == prefix
        assert not project.called


def test_phase_dimension_limits() -> None:
    """Reject oversized circuits before scanning even one branch."""
    circuit = stim.Circuit("H 0\nS[T] 0\nS_DAG[T] 0\nS[T] 0")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0)
    entry = analyzer._get_flip_set_entry(3)
    axes = analyzer._axis_bits
    assert axes is not None
    with mock.patch.object(type(entry), "contains", wraps=entry.contains) as contains:
        analyzer._num_measured = 2 * _MAX_PHASE_MEASURED + 1
        assert analyzer._test_phase(entry, 0, 0) is None
        analyzer.cache.clear()
        analyzer._num_measured = 1
        analyzer._axis_bits = axes + ((0, 0),) * (2 * _MAX_PHASE_AXES + 1 - len(axes))
        assert analyzer._test_phase(entry, 0, 0) is None
        assert not contains.called

    # Even an entry claiming support cannot supply a lift outside the full measured span.
    analyzer.cache.clear()
    analyzer._axis_bits = axes
    assert analyzer._test_phase(dataclasses.replace(entry, offset=1), 1, 0) is None
    assert analyzer._test_phase(entry, 0, 0)


def test_phase_active_limit() -> None:
    """A large flip set neither disables a later setup nor uses or evicts a completed one."""
    circuit = stim.Circuit("H 0\n" + "S[T] 0\nS_DAG[T] 0\n" * (_MAX_PHASE_AXES // 2) + "S[T] 0")
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0)
    pairs = analyzer._get_flip_set_entry((1 << _MAX_PHASE_AXES) - 1)
    extra = analyzer._get_flip_set_entry((1 << (_MAX_PHASE_AXES + 1)) - 1)
    with (
        mock.patch.object(_PhaseTest, "build", wraps=_PhaseTest.build) as build,
        mock.patch.object(analyzer, "_test_general", wraps=analyzer._test_general) as general,
    ):
        # The inverse pairs cancel.  Flipping the last T too changes T|+⟩ to T†|+⟩.
        for _ in range(2):
            assert not analyzer._test_correction(extra, 0, 0)
            assert analyzer._test_correction(pairs, 0, 0)
        assert build.call_count == 1
        assert general.call_count == 2


def test_restoration_without_logical_qubits() -> None:
    """A reset qubit has no logical qubits and uses the general test."""
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(stim.Circuit("R 0")), 0)
    assert analyzer._get_restoring_class(analyzer._get_flip_set_entry(0), 0) is None
    with mock.patch.object(analyzer, "_test_general", wraps=analyzer._test_general) as general:
        assert analyzer.analyze(analyzer.aggregate([])).sectors == (SyndromeSector(0, 0),)
        assert general.called


@pytest.mark.parametrize("css_weight", [False, True])
def test_multi_logical_restoration(css_weight: bool) -> None:
    """When one inverse gate flips, the proxy outcome selects the identity or Z0 X1."""
    table = get_circuit_error_propagation_table(
        stim.Circuit(
            "H 0\nS[T] 0\nZ_ERROR(0.1) 1\nSPP[T] X1\n"
            "Z_ERROR(0.1) 2\nSPP[T] Z0*X1*X2\nZ_ERROR(0.1) 2\nSPP_DAG[T] Z0*X1*X2\n"
            "X_ERROR(0.1) 2\nZ_ERROR(0.1) 0\nX_ERROR(0.1) 1\nM 2\nDETECTOR rec[-1]"
        )
    )
    analyzer = FaultAnalyzer(table, 0, css_weight=css_weight)
    assert analyzer.code.num_logical_qubits == 2
    with (
        mock.patch(f"{FaultAnalyzer.__module__}._SingleLabelMap", wraps=_SingleLabelMap) as build,
        mock.patch.object(analyzer, "_test_phase", wraps=analyzer._test_phase) as phase,
        mock.patch.object(analyzer, "_test_general", wraps=analyzer._test_general) as general,
    ):
        # Error 2 flips the inverse gate.  With X2 (3), post-selecting physical record 0
        # requires proxy outcome 1.  Restoring that branch takes both Z0 (4) and X1 (5).
        faults = [(1,), (2,), (2, 3, 4), (2, 3, 5), (2, 3, 4, 5)]
        assert check_against_state_vectors(table, [analyzer], faults) == {0, None}
        assert not general.called and not build.called

        # Error 0 flips the unmeasured X1 rotation as well as the cancelling pair.
        # A relation in the kernel has a nonzero logical label.  Yet Z1 on the initial |0⟩
        # changes nothing.
        assert check_against_state_vectors(table, [analyzer], [(0,), (0, 4)]) == {0, None}
        assert general.called and not phase.called

    # Error 1 flips both gates, which still cancel.  The proxy outcome 1 required with X2
    # lies in the measured span but has no signed support.  Without post-selection,
    # flipping just the inverse gate gives two branches.
    capped = FaultAnalyzer(table, 0, post_selection_detectors=(), max_branches=1)
    with mock.patch.object(
        FaultAnalyzer,
        "_get_restoring_class",
        autospec=True,
        side_effect=FaultAnalyzer._get_restoring_class,
    ) as solve:
        assert analyzer.analyze(analyzer.aggregate([1, 3])).acceptance_probability == 0
        with pytest.raises(TooManyBranchesError):
            capped.analyze(capped.aggregate([2]))
        assert not solve.called


def test_wide_logical_restoration() -> None:
    """Carry a logical label beyond the first 64 bits through a nonempty flip set."""
    circuit = stim.Circuit(
        "".join(f"SPP[T] X{q}\n" for q in range(40))
        + "SPP[T] X39*X40\nZ_ERROR(0.1) 40\nSPP_DAG[T] X39*X40\n"
        "X_ERROR(0.1) 40 39\nZ_ERROR(0.1) 39\nM 40\nDETECTOR rec[-1]"
    )
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 0)

    # Z40 flips the inverse gate.  With X40, post-selection requires the term X39 X40,
    # so X39 restores the data but Z39 does not.  Their labels agree in the low 64 bits.
    matched = analyzer.aggregate([0, 1, 2])
    mismatched = analyzer.aggregate([0, 1, 3])
    assert matched.flip_set == mismatched.flip_set != 0
    assert matched.logical_bits.bit_length() > 64
    assert matched.logical_bits & ((1 << 64) - 1) == mismatched.logical_bits
    with mock.patch.object(analyzer, "_test_general", wraps=analyzer._test_general) as general:
        assert analyzer.analyze(matched).sectors == (SyndromeSector(0, 0),)
        assert analyzer.analyze(mismatched).sectors == (SyndromeSector(0, None),)
        assert not general.called


def test_distance_only_for_a_positive_bound() -> None:
    """Building an analyzer computes the distance only for a positive bound and logical qubits."""
    steane = get_circuit_error_propagation_table(get_magic_state_preparation(SteaneCode()))
    bell = get_circuit_error_propagation_table(stim.Circuit("H 0\nCX 0 1"))
    with mock.patch.object(
        CSSCode, "get_distance", autospec=True, side_effect=CSSCode.get_distance
    ) as get_distance:
        FaultAnalyzer(steane, 0)
        FaultAnalyzer(bell, 1)
        assert not get_distance.called
        FaultAnalyzer(steane, 1)
        assert get_distance.called


def test_errors() -> None:
    """Invalid arguments and unsupported codes raise the documented errors."""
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
    with pytest.raises(ValueError, match="Unknown coset method"):
        FaultAnalyzer(table, 0, method="exhaustive")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        FaultAnalyzer(table, 0, post_selection_detectors=[True])
    with pytest.raises(TypeError, match="integer"):
        FaultAnalyzer(table, 0, post_selection_detectors=[0.5])  # type: ignore[list-item]
    for index in (-1, 1):
        with pytest.raises(ValueError, match="range"):
            FaultAnalyzer(table, 0, post_selection_detectors=[index])

    # errors of get_output_code propagate
    with pytest.raises(ValueError, match="distinct qubits"):
        FaultAnalyzer(table, 0, data_qubits=[0, 0])
    with pytest.raises(TypeError):
        FaultAnalyzer(table, 0, data_qubits=[0.5])  # type: ignore[list-item]
    noncommuting = get_circuit_error_propagation_table(stim.Circuit("H 0\nS[T] 0\nH 0\nS[T] 0"))
    with pytest.raises(NoncommutingAxesError):
        FaultAnalyzer(noncommuting, 0)
    nondeterministic = get_circuit_error_propagation_table(
        stim.Circuit("H 0\nM 0\nDETECTOR rec[-1]")
    )
    with pytest.raises(NondeterministicDetectorError):
        FaultAnalyzer(nondeterministic, 0, post_selection_detectors=())

    # read-only properties
    analyzer = FaultAnalyzer(table, 0)
    read_only = [
        (analyzer, "code"),
        (analyzer, "cache"),
        (analyzer, "max_weight"),
        (analyzer, "css_weight"),
        (analyzer, "max_branches"),
        (analyzer, "post_selection_detectors"),
        (analyzer, "table"),
        (analyzer.cache, "max_entries"),
    ]
    for owner, name in read_only:
        with pytest.raises(AttributeError):
            setattr(owner, name, getattr(owner, name))

    # indices of circuit errors
    num_errors = table.num_circuit_errors
    assert analyzer.aggregate([0, 0]) == analyzer.aggregate([])
    assert analyzer.aggregate([-1]) == analyzer.aggregate([num_errors - 1])
    with pytest.raises(IndexError):
        analyzer.aggregate([num_errors])

    table = get_circuit_error_propagation_table(get_magic_state_preparation(FiveQubitCode()))
    with pytest.raises(NonCssCodeError, match="CSS"):
        FaultAnalyzer(table, 1, css_weight=True)


def test_acceptance_probability_too_small_for_a_float() -> None:
    """An accepted fault raises if its acceptance probability rounds to zero; a rejected one not."""
    table = get_circuit_error_propagation_table(
        stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
    )
    analyzer = FaultAnalyzer(table, 0)
    accepted, rejected = analyzer.aggregate([]), analyzer.aggregate([0])
    assert analyzer.get_acceptance_probability(rejected) == 0

    # entries of flip sets with 1074 and 1075 random detectors, which need over 1073 qubits
    entries = analyzer.cache._flip_sets
    entries[0] = dataclasses.replace(entries[0], acceptance_probability=2.0**-1074)
    assert analyzer.get_acceptance_probability(accepted) == 2.0**-1074
    assert analyzer.analyze(accepted).acceptance_probability == 2.0**-1074
    entries[0] = dataclasses.replace(entries[0], acceptance_probability=2.0**-1075)
    with pytest.raises(FaultAnalysisError, match="rounds to zero"):
        analyzer.get_acceptance_probability(accepted)
    with pytest.raises(FaultAnalysisError, match="rounds to zero"):
        analyzer.analyze(accepted)
    assert analyzer.get_acceptance_probability(rejected) == 0
    assert analyzer.analyze(rejected).sectors == ()
