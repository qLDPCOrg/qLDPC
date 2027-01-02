# SPDX-License-Identifier: Apache-2.0

"""Tests of ``FaultEnumerator`` against a brute-force oracle."""

from __future__ import annotations

import dataclasses
import itertools
import math
import sys
from collections.abc import Generator, Sequence
from functools import reduce
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qldpc.circuits import get_encoding_circuit
from qldpc.circuits.certification import _xor_join
from qldpc.codes import GolayCode, QuantumGolayCode
from qldpc.experimental.circuits.non_clifford import (
    CircuitErrorPropagationTable,
    get_circuit_error_propagation_table,
    get_output_code,
)
from qldpc.experimental.circuits.non_clifford import _fault_enumeration as enumeration
from qldpc.experimental.circuits.non_clifford._fault_analysis import FaultAnalyzer
from qldpc.experimental.circuits.non_clifford._fault_enumeration import (
    FaultEnumerationLimitError,
    FaultEnumerator,
)
from qldpc.experimental.circuits.non_clifford.conftest import get_random_commuting_circuit

# Fixed circuits, with the rows that each lists at fault weights 1 to 4, and the post-selected
# detectors (all if None).  Each detector is on one measurement.
_FIXED_CIRCUITS: dict[str, tuple[str, dict[int, list[tuple[int, ...]]], list[int] | None]] = {
    # a value repeated at weight 2: the pair only
    "F1": ("X_ERROR(0.1) 1\nE(0.1) X0 X1\nM 1\nDETECTOR rec[-1]", {2: [(0, 1)]}, None),
    # zero extended flags: both singles, no pair
    "F2": ("X_ERROR(0.1) 0 1", {1: [(0,), (1,)]}, None),
    # the order of the last value: flags 01, 10, and 11 in one bin, the triple once
    "F3": (
        """
        X_ERROR(0.1) 0 1
        E(0.1) X0 X1
        H 0 1
        S[T] 0 1
        S_DAG[T] 0 1
        H 0 1
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        """,
        {3: [(0, 1, 2)]},
        None,
    ),
    # values local to bins: flip sets {0, 1, 2}, {1, 2}, and {2}, all flags 0; the triple listed
    "F4": (
        "X_ERROR(0.1) 0\nS[T] 0\nX_ERROR(0.1) 0\nS[T] 0\nX_ERROR(0.1) 0\nS[T] 0",
        {1: [(0,), (1,), (2,)], 2: [(0, 1), (0, 2), (1, 2)], 3: [(0, 1, 2)]},
        [],
    ),
    # an offset: the first class is accepted with o_L = 1, the second and the pair are rejected
    "F5": (
        "E(0.1) Z0 X1\nH 0\nS[T] 0\nS[T] 0\nS_DAG 0\nH 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]",
        {1: [(0,)]},
        None,
    ),
    # axis signs: o_L = 0 with the signs, 1 without them
    "F6": (
        "E(0.1) Z0 X1\nH 0\nS[T] 0\nS_DAG[T] 0\nH 0\nM 0\nDETECTOR rec[-1]",
        {1: [(0,)]},
        None,
    ),
    # several rows from one probe: one value of three classes, three pairs
    "F7": (
        "X_ERROR(0.1) 2\nE(0.1) X0 X2\nE(0.1) X1 X2\nM 2\nDETECTOR rec[-1]",
        {2: [(0, 1), (0, 2), (1, 2)]},
        None,
    ),
    # the join: bins with two values, of ρ = D1 and D2, used twice, and halves of equal nonzero ρ
    "F8": (
        """
        H 0
        S[T] 0
        S_DAG[T] 0
        H 0
        X_ERROR(0.1) 0 1 2
        E(0.1) X0 X1
        E(0.1) X0 X2
        E(0.1) X1 X2
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        """,
        {
            3: [(0, 1, 3), (0, 2, 4), (1, 2, 5), (3, 4, 5)],
            4: [(0, 1, 4, 5), (0, 2, 3, 5), (1, 2, 3, 4)],
        },
        None,
    ),
    # the stopping rule: X and Y merge into one class, and Z has output signature 0
    "F9": ("DEPOLARIZE1(0.1) 0\nS[T] 0", {1: [(0,)]}, None),
    # the rank test: flip sets {0, 1}, {1}, {0}, and {2}; the four have rank 3 and a nonzero sum
    "F10": (
        "E(0.1) X0 X1\nX_ERROR(0.1) 1\nX_ERROR(0.1) 0\nS[T] 0 1\nX_ERROR(0.1) 2\nS[T] 2",
        {
            1: [(0,), (1,), (2,), (3,)],
            2: [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
            3: [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
        },
        None,
    ),
    # a bin whose contents depend on the fault weight: flags 0, 1, 1, 0, and 1
    "F11": (
        """
        X_ERROR(0.1) 0 1
        E(0.1) X0 X1
        X_ERROR(0.1) 2
        E(0.1) X1 X2
        H 1
        S[T] 1
        S_DAG[T] 1
        H 1
        M 1
        DETECTOR rec[-1]
        """,
        {1: [(0,), (3,)], 2: [(1, 2), (1, 4), (2, 4)]},
        None,
    ),
    # reassignment: class 0, X0, on channels {0, 1} before class 2, X0 X2, on {0}; the pair has no
    # realization if each class keeps only its first channel
    "F12": (
        "DEPOLARIZE2(0.1) 2 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]",
        {1: [(1,)], 2: [(0, 2)]},
        None,
    ),
    # an accepted triple without zero subsets, X0, X1, and X0 X1, all on channel 0
    "F13": (
        "DEPOLARIZE2(0.1) 0 1\nX_ERROR(0.1) 2 3\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]",
        {1: [(3,), (4,)]},
        None,
    ),
}

# 64 trivial detectors, then 64 T and T† gates on an idle qubit, so that later bits lie past 63
_WIDE_PREFIX = "M 1\n" + "DETECTOR rec[-1]\n" * 64 + "S[T] 0\nS_DAG[T] 0\n" * 64

####################################################################################################
# helpers


def get_enumerator(
    circuit: str | stim.Circuit, post_selection_detectors: Sequence[int] | None = None
) -> tuple[FaultEnumerator, FaultAnalyzer]:
    """An enumerator of a circuit, and its analyzer."""
    table = get_circuit_error_propagation_table(stim.Circuit(str(circuit)))
    analyzer = FaultAnalyzer(table, 0, post_selection_detectors=post_selection_detectors)
    return FaultEnumerator(analyzer), analyzer


def get_class_members(table: CircuitErrorPropagationTable) -> list[npt.NDArray[np.int64]]:
    """The circuit errors of each merged class whose output signature is not 0, in order."""
    first, labels = table.get_merged_circuit_errors()
    kept = np.flatnonzero(table.output_signature_bits[first].any(axis=1))
    return [np.flatnonzero(labels == label) for label in kept]


def to_int(bits: npt.NDArray[np.bool_]) -> int:
    """Bits as an integer, with entry ``j`` in bit ``j``."""
    return sum(1 << int(index) for index in np.flatnonzero(bits))


def get_flip_set(table: CircuitErrorPropagationTable, error: int) -> int:
    """The flip set of a circuit error: the T bits of its signature."""
    later = np.arange(table.num_t_gates) >= table.num_t_gates_before[error]
    return to_int(table.error_bits[error, : table.num_t_gates] & later)


def get_flags(table: CircuitErrorPropagationTable, error: int, detectors: Sequence[int]) -> int:
    """The bits of a circuit error in some detectors."""
    return to_int(table.error_bits[error, table.num_t_gates + np.array(detectors, dtype=int)])


def get_class_bits(enumerator: FaultEnumerator, analyzer: FaultAnalyzer) -> list[tuple[int, int]]:
    """The flip set and the bits in the post-selected detectors of each class."""
    table, detectors = analyzer.table, analyzer.post_selection_detectors
    return [
        (get_flip_set(table, error), get_flags(table, error, detectors))
        for error in enumerator.first_circuit_errors
    ]


def get_rank(vectors: Sequence[int]) -> int:
    """The rank over GF(2) of vectors given as integers."""
    basis: list[int] = []
    for vector in vectors:
        for row in basis:
            vector = min(vector, vector ^ row)
        if vector:
            basis.append(vector)
    return len(basis)


def get_candidates(analyzer: FaultAnalyzer, fault_weight: int) -> list[tuple[int, ...]]:
    """The candidate faults of a fault weight, by brute force over all sets of classes."""
    table = analyzer.table
    members = get_class_members(table)
    detectors = analyzer.post_selection_detectors
    extended_flags = [
        get_flip_set(table, errors[0]) << len(detectors) | get_flags(table, errors[0], detectors)
        for errors in members
    ]
    candidates = []
    for classes in itertools.combinations(range(len(members)), fault_weight):
        realizations = (
            choice
            for choice in itertools.product(*(members[index] for index in classes))
            if len(set(table.error_channels[list(choice)])) == fault_weight
        )
        realization = next(realizations, None)
        if realization is None:
            continue
        if not analyzer.get_acceptance_probability(analyzer.aggregate(realization)):
            continue
        if any(
            not reduce(int.__xor__, (extended_flags[index] for index in subset))
            for size in range(1, fault_weight)
            for subset in itertools.combinations(classes, size)
        ):
            continue
        candidates.append(classes)
    return candidates


def get_rows(enumerator: FaultEnumerator, fault_weight: int) -> list[tuple[int, ...]]:
    """The rows of a listing, in order, after checking the shapes of its chunks."""
    rows = []
    for chunk in enumerator.list_faults(fault_weight):
        assert chunk.dtype == np.int64
        assert chunk.shape[1] == fault_weight and 1 <= len(chunk) <= enumeration._CHUNK_ROWS
        rows += [tuple(row) for row in chunk.tolist()]
    return rows


def check_listing(
    enumerator: FaultEnumerator, analyzer: FaultAnalyzer, fault_weight: int
) -> list[tuple[int, ...]]:
    """Check a listing against the oracle, and the realizations of its rows; return its rows."""
    rows = get_rows(enumerator, fault_weight)
    assert all(list(row) == sorted(set(row)) for row in rows)
    assert sorted(rows) == get_candidates(analyzer, fault_weight)

    # a realization of each row: one member of each class, on distinct channels, the same each time
    table = analyzer.table
    for row in rows:
        errors = enumerator.get_circuit_errors(np.array(row))
        assert errors == tuple(sorted(set(errors))) == enumerator.get_circuit_errors(row)
        assert sorted(enumerator.class_labels[list(errors)]) == list(row)
        assert len(set(table.error_channels[list(errors)])) == fault_weight
        first_errors = enumerator.first_circuit_errors[list(row)]
        assert analyzer.aggregate(errors) == analyzer.aggregate(first_errors)
    return rows


def get_golay_preparation() -> tuple[stim.Circuit, list[int]]:
    """``|+_L>`` of the ``[[23, 1, 7]]`` Golay code, and the support of a weight-7 logical Z.

    The logical Z is the first codeword of weight 7 of the classical Golay code whose support holds
    qubit 0, in the order of the codewords' coefficients in the generator matrix.
    """
    code = QuantumGolayCode()
    generator = np.asarray(GolayCode().generator, dtype=np.int64)
    coefficients = np.arange(2 ** len(generator))[:, None] >> np.arange(len(generator)) & 1
    codewords = coefficients @ generator % 2
    logical = next(word for word in codewords if word.sum() == 7 and word[0])
    support = np.flatnonzero(logical).tolist()

    # Z̄ is logical: it commutes with the X checks, and has odd weight, unlike the Z checks
    assert support[0] == 0 and len(support) == 7
    assert not np.any(np.asarray(code.matrix_x, dtype=np.int64) @ logical % 2)
    assert not np.any(np.asarray(code.matrix_z, dtype=np.int64).sum(axis=1) % 2)
    return stim.Circuit("H 0") + get_encoding_circuit(code), support


def get_random_circuit(rng: np.random.Generator) -> stim.Circuit:
    """A random noisy circuit with commuting end-frame axes and deterministic detectors.

    On data qubits 0 to 2, a circuit of ``get_random_commuting_circuit`` has single-qubit
    depolarizing noise after four random instructions.  Ancillas 4 and 5 each have a gadget: a T
    gate about its X, a random correlated error on it and a data qubit, the inverse T gate, and a
    detector on it, which anticommutes with the axes of the gadget.  Two detectors measure random
    stabilizers of the noiseless output of data qubits 0 to 3, products of nonempty sets of its
    independent generators.  Data qubit 3 stays idle, so that these generators exist.
    """
    base = get_random_commuting_circuit(rng, 3)
    idle = base + stim.Circuit("I 3")
    stabilizers = get_output_code(get_circuit_error_propagation_table(idle)).output_stabilizers
    noisy = set(rng.choice(len(base), size=min(4, len(base)), replace=False).tolist())
    circuit = stim.Circuit()
    for index, instruction in enumerate(base):
        circuit.append(instruction)
        if index in noisy:
            circuit.append("DEPOLARIZE1", [int(rng.integers(3))], 0.1)
    for ancilla in (4, 5):
        gates = ["SPP", "SPP_DAG"]
        rng.shuffle(gates)
        error = [
            stim.target_pauli(int(rng.integers(3)), int(rng.integers(1, 4))),
            stim.target_pauli(ancilla, int(rng.integers(1, 4))),
        ]
        circuit.append(gates[0], [stim.target_x(ancilla)], tag="T")
        circuit.append("E", error, 0.1)
        circuit.append(gates[1], [stim.target_x(ancilla)], tag="T")
    for _ in range(2):
        bits = rng.integers(2, size=len(stabilizers))
        bits[rng.integers(len(stabilizers))] = 1
        stabilizer = stim.PauliString(4)
        for generator in itertools.compress(stabilizers, bits):
            stabilizer *= generator
        circuit.append("MPP", stim.target_combined_paulis(stabilizer))
        circuit.append("DETECTOR", [stim.target_rec(-1)])
    circuit.append("M", [4, 5])
    circuit.append("DETECTOR", [stim.target_rec(-2)])
    circuit.append("DETECTOR", [stim.target_rec(-1)])
    return circuit


def observe_expansion_weights(monkeypatch: pytest.MonkeyPatch) -> set[int]:
    """Record the weights of value tuples that reach class expansion."""
    expand = enumeration._expand_hits
    weights = set[int]()

    def observe(hits: npt.NDArray[np.int64], *args: Any) -> int:
        if len(hits):
            weights.add(hits.shape[1])
        return expand(hits, *args)

    monkeypatch.setattr(enumeration, "_expand_hits", observe)
    return weights


@pytest.fixture
def small_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """One bin sequence per batch, and one row per chunk."""
    monkeypatch.setattr(enumeration, "_BATCH", 1)
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 1)


####################################################################################################
# tests


@pytest.mark.parametrize("name", sorted(_FIXED_CIRCUITS))
def test_fixed_circuits(name: str) -> None:
    """Each fixed circuit lists its candidates, the expected rows, at fault weights 1 to 4."""
    circuit, expected, detectors = _FIXED_CIRCUITS[name]
    enumerator, analyzer = get_enumerator(circuit, detectors)
    for fault_weight in range(1, 5):
        rows = check_listing(enumerator, analyzer, fault_weight)
        assert sorted(rows) == expected.get(fault_weight, [])


@pytest.mark.parametrize("detectors", [[0, 1], [1], []])
def test_representative_probes(detectors: list[int]) -> None:
    """Probing with representatives alone preserves the exact listing.

    The first two errors flip different pairs of rotations.  Clearing those flips also clears
    their detector bits, leaving the same representative as the third error.  The first two
    original extended flags are independent, so the pair must still be listed.
    """
    enumerator, analyzer = get_enumerator(
        """
        E(0.1) Z0 X2 X3
        E(0.1) Z1 X2 X3
        H 0 1
        S[T] 0 1
        S[T] 0 1
        S_DAG 0 1
        H 0 1
        E(0.1) X2 X3
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        """,
        detectors,
    )
    representatives = analyzer._get_representatives(enumerator.first_circuit_errors)
    assert len(set(representatives)) == 1
    expected = [[(0,), (1,), (2,)], [(0, 1)]]
    assert [check_listing(enumerator, analyzer, w) for w in (1, 2)] == expected
    enumerator._use_representatives(representatives)
    assert [check_listing(enumerator, analyzer, w) for w in (1, 2)] == expected


def test_pair_exclusion_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the pair only if setup fits and every pair sharing a channel can shorten."""
    singles, analyzer = get_enumerator("X_ERROR(0.1) 0 1")
    singles._exclude_shortenable_pairs(analyzer._get_representatives(singles.first_circuit_errors))
    assert get_rows(singles, 1) == [(0,), (1,)]

    circuit = "X_ERROR(0.1) 0 1\nE(0.1) X0 X1\nM 1\nDETECTOR rec[-1]"

    def search(extra: str = "") -> list[tuple[int, ...]]:
        enumerator, analyzer = get_enumerator(extra + circuit)
        reps = analyzer._get_representatives(enumerator.first_circuit_errors)
        expected = [(len(reps) - 2, len(reps) - 1)]
        assert check_listing(enumerator, analyzer, 2) == expected
        enumerator._use_representatives(reps)
        assert get_rows(enumerator, 2) == expected
        enumerator._use_representatives(reps, for_search=True)
        original = get_rows(enumerator, 1)
        enumerator._exclude_shortenable_pairs(reps)
        assert get_rows(enumerator, 1) == original
        return get_rows(enumerator, 2)

    assert search() == []
    # IX and XI share a channel, but XX is missing.  Neither alternative enters a higher bin.
    assert search("PAULI_CHANNEL_2(0.1,0,0,0.1,0,0,0,0,0,0,0,0,0,0,0) 2 3\n") == [(3, 4)]
    with monkeypatch.context() as patch:
        patch.setattr(enumeration, "_MAX_PAIR_BITS", 0)
        # Equal remainders need no pivot, even if no bit incidences fit.
        assert search() == []
        assert search("PAULI_CHANNEL_2(0.1,0,0,0.1,0,0,0,0,0,0,0,0,0,0,0) 2 3\n") == [(3, 4)]
    for budget in (0, 1):
        monkeypatch.setattr(enumeration, "_MAX_PAIR_LOOKUPS", budget)
        assert search() == [(1, 2)]


def test_pair_exclusion_full_triples() -> None:
    """A high measured or logical bit can prevent shortening even with identical flags."""
    circuit = "X_ERROR(0.1) 0 1\nE(0.1) X0 X1\nM 1\nDETECTOR rec[-1]"
    for measured, logical in [(0, 0), (1 << 80, 0), (0, 1 << 80), (0, 1 << 16384), (1 << 16384, 0)]:
        enumerator, _ = get_enumerator(circuit)
        reps = ((0, 2, 0), (0, 1, 0), (0, 3 | measured, logical))
        enumerator._exclude_shortenable_pairs(reps)
        assert get_rows(enumerator, 2) == ([(1, 2)] if measured or logical else [])


def test_sparse_wide_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sparse high bit fits, unless the workspace or full-word comparison budget runs out."""
    circuit = "X_ERROR(0.1) 0 1\nE(0.1) X0 X1\nM 1\nDETECTOR rec[-1]"
    hash_words = _xor_join.hash_words
    hashed_widths = set[int]()

    def observe(words: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
        hashed_widths.add(words.shape[1])
        return hash_words(words)

    def search(width: int = 4608) -> list[tuple[int, ...]]:
        high = 1 << (width - 1)
        reps = ((0, high, 0), (0, 1, 0), (0, high | 1, 0))
        enumerator, _ = get_enumerator(circuit)
        hashed_widths.clear()
        with monkeypatch.context() as patch:
            patch.setattr(_xor_join, "hash_words", observe)
            enumerator._exclude_shortenable_pairs(reps)
        return get_rows(enumerator, 2)

    # Pack short labels but avoid caching a 4 MiB hash table even for three wide labels.
    assert search(64) == []
    assert hashed_widths == {1}
    assert search(16384) == []
    assert not hashed_widths

    # The four packed rows alone fit in 4 KiB, but the hash scratch and offsets do not.
    # At 1200 bytes even two packed rows fit, but two sums of Python integers do not.
    with monkeypatch.context() as patch:
        patch.setattr(enumeration, "_MAX_PAIR_BYTES", 4096)
        assert search() == []
        assert not hashed_widths
        patch.setattr(enumeration, "_MAX_PAIR_BYTES", 1200)
        assert search() == [(1, 2)]

        # The budget allows 100 digits for measured bits and one for each other field per sum.
        # The single bin's remainder key needs another eight bytes.
        width = 100 * sys.int_info.bits_per_digit
        two_sums = 2 * 102 * sys.int_info.sizeof_digit
        patch.setattr(enumeration, "_MAX_PAIR_BYTES", two_sums)
        assert search(width) == [(1, 2)]
        patch.setattr(enumeration, "_MAX_PAIR_BYTES", two_sums + 8)
        assert search(width) == []

    # Three target insertions, one slot check, and four class pairs in the repeated bin.
    with monkeypatch.context() as patch:
        patch.setattr(enumeration, "_MAX_PAIR_LOOKUPS", 7)
        assert search(16384) == [(1, 2)]
        patch.setattr(enumeration, "_MAX_PAIR_LOOKUPS", 8)
        assert search(16384) == []
    monkeypatch.setattr(enumeration, "_MAX_PAIR_WORD_TESTS", 72)
    assert search() == [(1, 2)]
    assert search(16384) == [(1, 2)]


def test_wide_pair_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bins 0, 1, and 2 contain labels {1}, {2}, and {4, 3, 6}, respectively.

    Bins 0 and 1 have equal remainders.  Excluding pair (1, 2) needs a pivot.  Pairs (0, 2)
    and (2, 2) cannot shorten: both 1 XOR 6 and 4 XOR 3 require the missing label 7.
    Label 5 occurs outside the bins but matters to the common-channel test.
    """
    rhos = np.array([[1], [1], [2], [2], [2]], dtype=np.uint64)
    flips = np.array([[1], [2], [0], [0], [0]], dtype=np.uint64)
    bins = enumeration._Bins.build(np.arange(5), rhos, flips, rhos, rhos)
    channels = np.array([0, 0, 0, 1, 2, 3])
    sequences = np.array([[0, 1], [0, 2], [1, 2], [2, 2]])

    def keep(budget: int, *, missing: bool = False, slots: int = 96) -> list[bool]:
        # The nonadjacent labels 1 and 4 on channel 0 require label 5 with no logical bit.
        labels = tuple((0, m, 0) for m in (1, 2, 4, 3, 6)) + ((0, 5, int(missing) << 9000),)
        pairs = np.full(slots, -1, dtype=np.int64)
        enumeration._index_wide_pairs(labels, channels, np.arange(6), bins, 3, pairs, budget)
        return list(enumeration._keep_sequences(sequences, pairs).tolist())

    assert keep(100, missing=True) == [True] * 4
    assert keep(100) == [False, True, False, True]
    assert keep(100, slots=1).count(False) == 1
    # Channel 0 costs three sum lookups before pair (0, 1) costs a slot check and a sum lookup.
    assert keep(4) == [True] * 4
    assert keep(5) == [False, True, True, True]
    # Keep pairs (0, 2) and (2, 2) even if the budget runs out midway through a class product.
    partial = [keep(budget) for budget in range(40)]
    assert all(row[1] and row[3] for row in partial)
    monkeypatch.setattr(enumeration, "_MAX_PIVOT_CLASSES", 1)
    assert keep(100) == [False, True, True, True]


def test_wide_pair_lookup_budget() -> None:
    """A pivot match can lead to both an occupied slot and a new exclusion."""
    rhos = np.array([[1], [1], [2]], dtype=np.uint64)
    flips = np.array([[0], [1], [0]], dtype=np.uint64)
    classes = np.arange(3)
    bins = enumeration._Bins.build(classes, rhos, flips, rhos, rhos)
    labels = ((0, 1, 0), (0, 3, 0), (0, 2, 0))

    def keep(budget: int) -> list[bool]:
        pairs = np.full(96, -1, dtype=np.int64)
        enumeration._index_wide_pairs(labels, classes, classes, bins, 2, pairs, budget)
        return list(enumeration._keep_sequences(np.array([[0, 1], [0, 2]]), pairs).tolist())

    # The equal remainders cost two units and the partner index costs three.  Bin 0 tries
    # labels 1 and 3 at three lookups each.  Label 3 leads back to the occupied slot for
    # bins 0 and 1 (one unit), then its sum with label 1 identifies bin 2 (two more units).
    assert keep(13) == [False, True]
    assert keep(14) == [False, False]


def test_partial_pair_index() -> None:
    """Stopping during the channel test disables pruning.  Later stops retain verified pairs."""
    words = np.array([1, 1] + [2] * 12 + [0], dtype=np.uint64)[:, None]
    channels = np.array([0, 0, 1, 1, *range(2, 12)], dtype=np.int64)
    classes = np.arange(14)
    starts = np.array([0, 2, 14], dtype=np.int64)
    sequences = np.array([[0, 0], [1, 1]], dtype=np.int64)

    def build(budget: int) -> list[bool] | None:
        pairs = np.full(64, -1, dtype=np.int64)
        enabled = enumeration._index_pairs(
            words,
            words[:, 0].view(np.int64),
            channels,
            classes,
            starts,
            classes,
            pairs,
            budget,
        )
        if not enabled:
            return None
        return list(enumeration._keep_sequences(sequences, pairs).tolist())

    # The two channel checks must finish first.  Testing a repeated bin then costs at least
    # the square of its size: 4 class pairs in the first bin, 144 in the second.
    assert build(1) is None
    assert build(32) == [False, True]
    assert build(1000) == [False, False]


def test_pair_id_limit() -> None:
    """A bin ID can use all 16 bits, but one more bin requires a seventeenth bit."""
    assert enumeration._pair_ids_fit(65536)
    assert not enumeration._pair_ids_fit(65537)
    key = enumeration._pack_pair(65535, 65535)
    assert key == 0xFFFFFFFF
    pairs = np.array([key], dtype=np.int64)
    sequences = np.array([[65535, 65535], [0, 65535], [32767, 65535]], dtype=np.int64)
    assert enumeration._keep_sequences(sequences, pairs).tolist() == [False, True, True]


def test_wide_class_ids() -> None:
    """A replacement outside the bins can have a class ID that needs more than 16 bits."""
    circuit = "X_ERROR(0.1) 0 1\nE(0.1) X0 X1\nM 1\nDETECTOR rec[-1]"
    enumerator, _ = get_enumerator(circuit)
    assert get_rows(enumerator, 2) == [(1, 2)]
    high = 1 << 9000
    labels = ((0, 2, 0), (0, 1, 0), (0, high | 1, 0)) + ((0, 2, 0),) * (65536 - 3)
    labels += ((0, high, 0),)
    enumerator._channels = np.arange(len(labels))
    enumerator._channel_starts = np.arange(len(labels) + 1)
    enumerator._exclude_shortenable_pairs(labels)
    assert get_rows(enumerator, 2) == []


@pytest.mark.parametrize("wide", [False, True])
def test_pair_exclusion_across_values(monkeypatch: pytest.MonkeyPatch, wide: bool) -> None:
    """A repeated bin can shorten for its first value but violate for its second.

    The rotations span only detector 1.  Each error in classes 1 and 2 has detector mask 001,
    and each in classes 3 and 4 has mask 011.  Both values belong to the same bin.  The first
    pair shortens to X0, but the second flips three data qubits.  The pair in the separate bin
    on detector 2 always shortens.
    """
    circuit = stim.Circuit("""
        X_ERROR(0.1) 0 3
        E(0.1) X0 X3
        E(0.1) X3 X4
        E(0.1) X0 X1 X2 X3 X4
        X_ERROR(0.1) 5
        E(0.1) X0 X5
        SPP[T] X4
        SPP_DAG[T] X4
        M 3 4 5
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    analyzer = FaultAnalyzer(get_circuit_error_propagation_table(circuit), 2)
    enumerator = FaultEnumerator(analyzer)
    assert check_listing(enumerator, analyzer, 2) == [(5, 6), (1, 2), (3, 4)]
    reps = analyzer._get_representatives(enumerator.first_circuit_errors)
    enumerator._use_representatives(reps, for_search=True)
    if wide:
        monkeypatch.setattr(enumeration, "_MAX_PAIR_WORDS", 0)
    enumerator._exclude_shortenable_pairs(reps)
    assert get_rows(enumerator, 2) == [(1, 2), (3, 4)]
    assert analyzer.analyze(analyzer.aggregate((3, 4))).sectors[0].residual_weight is None


def test_pair_slot_collision() -> None:
    """A single occupied slot excludes only its own pair, even with colliding label hashes."""
    # The first bin has equal labels.  In the second bin only the low words agree, so their
    # sum hashes to zero but differs from zero in the high word.
    words = np.array([[1, 0], [1, 0], [2, 0], [2, 1], [0, 0]], dtype=np.uint64)
    classes = np.arange(4)
    starts = np.array([0, 2, 4], dtype=np.int64)
    pairs = np.full(1, -1, dtype=np.int64)
    assert enumeration._index_pairs(
        words, words[:, 0].view(np.int64), classes, classes, starts, classes, pairs, 100
    )
    sequences = np.array([[0, 0], [0, 1], [1, 1]], dtype=np.int64)
    assert enumeration._keep_sequences(sequences, pairs).tolist() == [False, True, True]


def test_nonadjacent_channel_alternatives() -> None:
    """On one channel, 1 and 2 shorten to 3, and 2 and 4 to 6, but 1 and 4 require 5."""
    for labels in ([1, 2, 4, 3, 6], [1, 2, 4, 3, 6, 5]):
        words = np.array([*labels, 0], dtype=np.uint64)[:, None]
        classes = np.arange(len(labels))
        channels = np.array([0, 0, 0, *range(1, len(labels) - 2)], dtype=np.int64)
        pairs = np.full(64, -1, dtype=np.int64)
        enabled = enumeration._index_pairs(
            words,
            words[:, 0].view(np.int64),
            channels,
            classes,
            np.arange(4),
            classes[:3],
            pairs,
            100,
        )
        assert enabled == (5 in labels)


def test_pair_index() -> None:
    """Discover both partners of a sum, including repeated bins."""
    # The first bin's bit is set in 3 but not 2.  The next two classes have equal labels.
    words = np.array([[1], [2], [3], [3], [0], [0]], dtype=np.uint64)
    pairs = np.full(128, -1, dtype=np.int64)
    channels = np.array([0, 0, 1, 2, 3], dtype=np.int64)
    starts = np.array([0, 1, 2, 4, 5], dtype=np.int64)
    members = np.arange(5)
    sequences = np.array([[0, 1], [0, 2], [2, 2]], dtype=np.int64)
    assert enumeration._index_pairs(
        words, words[:, 0].view(np.int64), channels, members, starts, members, pairs, 100
    )
    assert not enumeration._keep_sequences(sequences, pairs).any()

    # A zero hash for every label cannot justify replacing 1 and 2 by zero.
    hashes = np.zeros(len(words), dtype=np.int64)
    assert not enumeration._index_pairs(
        words, hashes, channels, members, starts, members, pairs, 100
    )


def test_search_rank_before_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Z component of each error flips both rotations but stabilizes the input.

    The two classes share a nonzero value, so the exact listing includes their pair.  In the
    search each class has zero extended flags after reduction.  Only the singles reach expansion.
    """
    enumerator, analyzer = get_enumerator(
        """
        E(0.1) Z0 X1
        E(0.1) Z0 X2
        SPP[T] X0
        SPP_DAG[T] X0
        """
    )
    representatives = analyzer._get_representatives(enumerator.first_circuit_errors)
    assert check_listing(enumerator, analyzer, 2) == [(0, 1)]
    enumerator._use_representatives(representatives)
    assert check_listing(enumerator, analyzer, 2) == [(0, 1)]

    weights = observe_expansion_weights(monkeypatch)
    enumerator._use_representatives(representatives, for_search=True)
    assert get_rows(enumerator, 1) == [(0,), (1,)]
    assert get_rows(enumerator, 2) == []
    assert weights == {1}


def test_search_rank_nonzero_subset(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first two columns cancel only after reduction, ruling out the triple but not the pair.

    The first two errors flip different pairs of cancelling rotations and the same detector.
    Clearing those rotation bits leaves just the detector bit in each column.  The last error
    flips only one of the two rotations on qubit 4, so one rotation bit survives reduction.
    """
    enumerator, analyzer = get_enumerator(
        """
        E(0.1) Z0 X2 X5
        E(0.1) Z1 X3 X5
        SPP[T] X0 X1 X4
        Z_ERROR(0.1) 4
        SPP_DAG[T] X0 X1 X4
        M 5
        DETECTOR rec[-1]
        """
    )
    assert check_listing(enumerator, analyzer, 2) == [(0, 1)]
    assert check_listing(enumerator, analyzer, 3) == [(0, 1, 2)]
    representatives = analyzer._get_representatives(enumerator.first_circuit_errors)
    columns = [(flips, measured & 1) for flips, measured, _ in representatives]
    assert columns[:2] == [(0, 1), (0, 1)]
    assert columns[2] in [(1 << 2, 0), (1 << 5, 0)]

    # Observe the original triple reaching expansion, then only the pair in search mode.
    weights = observe_expansion_weights(monkeypatch)
    enumerator._use_representatives(representatives)
    assert get_rows(enumerator, 3) == [(0, 1, 2)]
    assert weights == {3}
    weights.clear()
    enumerator._use_representatives(representatives, for_search=True)
    assert get_rows(enumerator, 2) == [(0, 1)]
    assert get_rows(enumerator, 3) == []
    assert weights == {2}


def test_search_rank_keeps_high_flip_bit() -> None:
    """Each reduced column has a single rotation bit above bit 63.

    Both errors flip rotation 65.  Reduction can exchange bits 64 and 65.  The columns sum
    to zero, but neither is zero unless the rank test loses the high word.
    """
    enumerator, analyzer = get_enumerator(
        "S[T] 1\nS_DAG[T] 1\n" * 32 + "SPP[T] X0\nZ_ERROR(0.1) 0\nY_ERROR(0.1) 0\nSPP_DAG[T] X0"
    )
    assert get_class_bits(enumerator, analyzer) == [(1 << 65, 0)] * 2
    representatives = analyzer._get_representatives(enumerator.first_circuit_errors)
    first, second = (flips for flips, _, _ in representatives)
    assert first == second and first in (1 << 64, 1 << 65)
    enumerator._use_representatives(representatives, for_search=True)
    assert get_rows(enumerator, 2) == [(0, 1)]


def test_signed_coset_in_pivot_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated detector adds no coordinate.  Both flips on qubit 1 fix its detector bit."""
    # A padded word alone cannot distinguish zero coordinates from one constant coordinate.
    get_coset = enumeration._get_coset
    widths: list[int] = []

    def observe(*args: Any) -> npt.NDArray[np.uint64]:
        widths.append(args[-1])
        return get_coset(*args)

    monkeypatch.setattr(enumeration, "_get_coset", observe)
    circuit = """
        H 0 1 2
        S[T] 0 1 2
        S[T] 0 1 2
        S_DAG 0 1 2
        H 0 1 2
        M 0 1 2 3
        DETECTOR rec[-1]
        DETECTOR rec[-2]
        DETECTOR rec[-2]
        DETECTOR rec[-4]
        DETECTOR rec[-3]
    """
    # The pivot detectors measure qubits 2, 0, 1 in that order.  Flip one rotation each on
    # qubits 2 and 0, giving free bits, and both on qubit 1, giving a fixed one.
    flips = np.array([0b010111], dtype=np.uint64)
    enumerator, _ = get_enumerator(circuit)
    assert enumerator._get_accepted_coset(flips).tolist() == [[4], [1], [2]]

    # With only the constant detector, the offset occupies one word but has no bits.
    constant, _ = get_enumerator(circuit, [0])
    assert constant._get_accepted_coset(flips).tolist() == [[0]]
    assert widths == [3, 0]


def test_shifted_closing_coordinates() -> None:
    """The shifted detector bit of the second error must match that of the third, not zero.

    Both Z and Y flip the rotations.  After clearing those flips, the detector bit is 0 for Z
    and 1 for Y.  Only Z is accepted alone, and only Y pairs with the final X.
    """
    enumerator, analyzer = get_enumerator(
        """
        E(0.1) Z0 X1
        E(0.1) Y0 X1
        H 0
        S[T] 0
        S[T] 0
        S_DAG 0
        H 0
        X_ERROR(0.1) 0
        M 0
        DETECTOR rec[-1]
        """
    )
    expected = [[(0,)], [(1, 2)]]
    assert [check_listing(enumerator, analyzer, w) for w in (1, 2)] == expected
    representatives = analyzer._get_representatives(enumerator.first_circuit_errors)
    enumerator._use_representatives(representatives)
    assert [check_listing(enumerator, analyzer, w) for w in (1, 2)] == expected
    enumerator._use_representatives(representatives, for_search=True)
    assert [get_rows(enumerator, w) for w in (1, 2)] == expected


@pytest.mark.parametrize("weight", [5, 6])
def test_sparse_listing(weight: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two independent listings and the half table give the same ordered candidates."""
    # A correlated error flips all the detectors.  One of two errors per detector can hide it.
    circuit = stim.Circuit()
    checks = range(2, weight + 1)
    circuit.append("E", [stim.target_x(i) for i in checks], 0.1)
    for check in checks:
        circuit.append("E", [stim.target_x(0), stim.target_x(check)], 0.1)
    circuit.append("M", checks, 0.1)
    for rec in range(1 - weight, 0):
        circuit.append("DETECTOR", [stim.target_rec(rec)])
    enumerator, analyzer = get_enumerator(circuit)
    match = _xor_join.match_sparse
    completed = []

    def observe(*args: Any, **kwargs: Any) -> npt.NDArray[np.int64] | None:
        result = match(*args, **kwargs)
        completed.append(result is not None)
        return result

    monkeypatch.setattr(_xor_join, "match_sparse", observe)
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 1)
    listing = enumerator.list_faults(weight)
    first = next(listing)
    expected = check_listing(enumerator, analyzer, weight)
    assert [tuple(row) for batch in (first, *listing) for row in batch] == expected
    assert completed and all(completed)
    monkeypatch.setattr(_xor_join, "_MAX_VISITS", 0)
    assert get_rows(enumerator, weight) == expected
    assert not completed[-1]


@pytest.mark.parametrize("weight", [5, 6])
def test_repeated_sparse_bins(weight: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A proper subset can cancel after projection, but not on the full flags."""
    # Projection drops detector 0.  For i = 1 or 2, X_i and X_0 X_i then share a bin.
    # Together they cancel the flag on detector 0 of the error on all qubits except i.
    circuit = stim.Circuit("H 0\nS[T] 0\nS_DAG[T] 0\nH 0")
    qubits = range(weight - 1)
    circuit.append("X_ERROR", qubits[1:], 0.1)
    for i in (1, 2):
        circuit.append("E", [stim.target_x(0), stim.target_x(i)], 0.1)
        circuit.append("E", [stim.target_x(q) for q in qubits if q != i], 0.1)
    circuit.append("M", qubits)
    for rec in range(1 - weight, 0):
        circuit.append("DETECTOR", [stim.target_rec(rec)])
    enumerator, analyzer = get_enumerator(circuit)
    match = _xor_join.match_sparse
    results: list[npt.NDArray[np.int64] | None] = []

    def observe(*args: Any, **kwargs: Any) -> npt.NDArray[np.int64] | None:
        result = match(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(_xor_join, "match_sparse", observe)
    expected = check_listing(enumerator, analyzer, weight)
    assert len(expected) == 2
    (hits,) = results
    assert hits is not None and len(hits) == 2
    assert all(len(set(row)) == weight - 1 for row in hits)

    # The second match overflows the buffer.  The half table must list both, in order.
    results.clear()
    monkeypatch.setattr(_xor_join, "_MAX_MATCHES", 1)
    assert get_rows(enumerator, weight) == expected
    assert results == [None]

    # The capacities alone would exceed this limit: do not start the matcher.
    results.clear()
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 8 * weight - 1)
    with pytest.raises(FaultEnumerationLimitError):
        enumerator.list_faults(weight)
    assert not results


def test_partitioned_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A later first bin that cannot fit invalidates the entire listing before iteration."""
    # Each correlated error cancels with five single faults.  The last two cancellations
    # share the same first fault, on qubit 5.
    circuit = stim.Circuit()
    # Put X_ERROR on qubit 10 before qubit 9 so the second block needs sorting.
    circuit.append("X_ERROR", [0, 5, 10, 9], 0.1)
    for support in (range(5), range(5, 10), [5, 6, 7, 8, 10]):
        circuit.append("E", [stim.target_x(q) for q in support], 0.1)
    circuit.append("M", [1, 2, 3, 4, 6, 7, 8], 0.1)
    circuit.append("M", [9, 10, 0, 5])
    for rec in range(-11, 0):
        circuit.append("DETECTOR", [stim.target_rec(rec)])
    enumerator, analyzer = get_enumerator(circuit)
    expected = get_candidates(analyzer, 6)
    assert len(expected) == 3

    # Two rows per sort suffice only with partitioning.  The ordinary table of triples
    # would take four words for each of the triples of fourteen bins, allowing repeats.
    monkeypatch.setattr(_xor_join, "_MAX_MATCHES", 2)
    monkeypatch.setattr(enumeration, "_BATCH", 2)
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 32 * math.comb(16, 3) - 1)
    assert get_rows(enumerator, 6) == expected
    monkeypatch.setattr(_xor_join, "_MAX_MATCHES", 1)
    with pytest.raises(FaultEnumerationLimitError):
        enumerator.list_faults(6)


def test_random_circuits(rng: np.random.Generator) -> None:
    """Random circuits with gadgets, with no, all, and random post-selected detectors."""
    for _ in range(3):
        circuit = get_random_circuit(rng)
        num_detectors = circuit.num_detectors
        selected = np.flatnonzero(rng.integers(2, size=num_detectors)).tolist()
        for detectors in ([], None, selected):
            enumerator, analyzer = get_enumerator(circuit, detectors)
            for fault_weight in range(1, 5):
                check_listing(enumerator, analyzer, fault_weight)


def test_classes() -> None:
    """The classes are the merged classes whose output signatures are not 0, in order."""
    # X and Y of the first channel merge, and its Z has output signature 0
    enumerator, analyzer = get_enumerator("DEPOLARIZE1(0.1) 0\nS[T] 0\nX_ERROR(0.1) 1")
    members = get_class_members(analyzer.table)
    assert [errors.tolist() for errors in members] == [[0, 1], [3]]
    assert enumerator.first_circuit_errors.tolist() == [0, 3]
    assert enumerator.class_labels.tolist() == [0, 0, -1, 1]
    assert not enumerator.first_circuit_errors.flags.writeable
    assert not enumerator.class_labels.flags.writeable


def test_suspension(small_constants: None) -> None:
    """A listing resumed chunk by chunk, keeping earlier chunks, gives its rows."""
    circuit, expected, _ = _FIXED_CIRCUITS["F7"]
    enumerator, _ = get_enumerator(circuit)
    chunks = list(enumerator.list_faults(2))
    assert all(len(chunk) == 1 for chunk in chunks)
    assert sorted(tuple(chunk[0]) for chunk in chunks) == expected[2]


def test_suspension_within_a_closing_key(small_constants: None) -> None:
    """A listing resumed between two values of one bin with the same closing key gives both."""
    circuit = "SPP[T] X0\nE(0.1) Y0\nE(0.1) Z0\nSPP_DAG[T] X0\nM 0\nDETECTOR rec[-1]"
    enumerator, analyzer = get_enumerator(circuit)
    assert get_class_bits(enumerator, analyzer) == [(0b10, 1), (0b10, 0)]
    assert sorted(check_listing(enumerator, analyzer, 1)) == [(0,), (1,)]


def test_independent_listings() -> None:
    """Listings of one enumerator, in either order, give their own rows."""
    circuit, expected, _ = _FIXED_CIRCUITS["F11"]
    for weights in ((2, 1), (1, 2)):
        enumerator, _ = get_enumerator(circuit)
        for fault_weight in weights:
            assert sorted(get_rows(enumerator, fault_weight)) == expected[fault_weight]


def test_early_stop(small_constants: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A listing computes no chunk after its first one until the next chunk is requested."""
    # with one row per chunk, each return value of 1 marks a completed chunk
    filled_rows: list[int] = []

    def expand_hits(*args: Any) -> int:
        num_rows = original(*args)
        filled_rows.append(num_rows)
        return num_rows

    original = enumeration._expand_hits
    monkeypatch.setattr(enumeration, "_expand_hits", expand_hits)
    enumerator, _ = get_enumerator(_FIXED_CIRCUITS["F4"][0])
    listing = enumerator.list_faults(2)
    next(listing)
    assert filled_rows.count(1) == 1
    assert len(list(listing)) == 2
    assert filled_rows.count(1) == 3


def test_stopping_rule() -> None:
    """``max_fault_weight`` is ``min(rank Φ + 1, C)``, and no weight above it lists anything."""
    # three classes on one channel: rank Φ + 1 = 3, and C = 1; the channel of Z_ERROR has no class
    one_channel = "DEPOLARIZE2(0.1) 0 1\nZ_ERROR(0.1) 2\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
    for circuit, expected in (
        (_FIXED_CIRCUITS["F7"][0], 2),
        (_FIXED_CIRCUITS["F9"][0], 1),
        (one_channel, 1),
    ):
        enumerator, analyzer = get_enumerator(circuit)
        num_detectors = len(analyzer.post_selection_detectors)
        rank = get_rank(
            [
                flip_set << num_detectors | flags
                for flip_set, flags in get_class_bits(enumerator, analyzer)
            ]
        )
        members = np.concatenate(get_class_members(analyzer.table))
        num_channels = len(set(analyzer.table.error_channels[members].tolist()))
        assert enumerator.max_fault_weight == min(rank + 1, num_channels) == expected
        assert not list(enumerator.list_faults(expected + 1))


def test_zero_sum_below_rank_w_minus_1() -> None:
    """Six classes with extended flags of rank 4 and sum 0 have zero subsets, so are not listed."""
    # flip sets 1, 2, 4, 8, 16, 3, and 12, without detectors
    enumerator, analyzer = get_enumerator(
        "X_ERROR(0.1) 0 1 2 3 4\nE(0.1) X0 X1\nE(0.1) X2 X3\nS[T] 0 1 2 3 4"
    )
    flip_sets = [flip_set for flip_set, _ in get_class_bits(enumerator, analyzer)]
    assert flip_sets == [1, 2, 4, 8, 16, 3, 12]
    assert enumerator.max_fault_weight == 6
    assert check_listing(enumerator, analyzer, 6) == []


def test_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fresh enumerators list the same rows in the same order, whatever their chunks."""
    circuit = _FIXED_CIRCUITS["F8"][0]
    rows = [get_rows(get_enumerator(circuit)[0], weight) for weight in (3, 4)]
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 1)
    assert [get_rows(get_enumerator(circuit)[0], weight) for weight in (3, 4)] == rows


def test_caches(small_constants: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Caches of one entry, which drop entries that the listing uses again, change no rows."""
    monkeypatch.setattr(enumeration, "_MAX_COSETS", 1)
    monkeypatch.setattr(enumeration, "_MAX_INDICES", 1)
    circuit, expected, detectors = _FIXED_CIRCUITS["F4"]
    enumerator, analyzer = get_enumerator(circuit, detectors)
    assert sorted(check_listing(enumerator, analyzer, 2)) == expected[2]


def test_golay_circuits() -> None:
    """Gadgets on a ``|T>``-type state of the Golay code list their faults."""
    preparation, support = get_golay_preparation()
    logical = "*".join(f"Z{qubit}" for qubit in support)

    # one ancilla: the pair of errors is listed at weight 2
    circuit = preparation + stim.Circuit(f"""
        SPP[T] {logical}
        SPP[T] {logical}*X23
        Z_ERROR(0.1) 23
        SPP_DAG[T] {logical}*X23
        SPP[T] X23
        Z_ERROR(0.1) 23
        SPP_DAG[T] X23
        M 23
        DETECTOR rec[-1]
    """)
    enumerator, analyzer = get_enumerator(circuit)
    assert len(enumerator.first_circuit_errors) == 2
    assert check_listing(enumerator, analyzer, 2) == [(0, 1)]

    # two ancillas: the triple of errors is listed at weight 3
    circuit = preparation + stim.Circuit(f"""
        SPP[T] {logical}
        SPP[T] {logical}*X23*X24
        Z_ERROR(0.1) 23
        SPP_DAG[T] {logical}*X23*X24
        SPP[T] X23
        Z_ERROR(0.1) 23
        SPP_DAG[T] X23
        SPP[T] X24
        Z_ERROR(0.1) 24
        SPP_DAG[T] X24
        M 23 24
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    enumerator, analyzer = get_enumerator(circuit)
    assert len(enumerator.first_circuit_errors) == 3
    assert check_listing(enumerator, analyzer, 3) == [(0, 1, 2)]

    # no detectors: the second error is X̄ at the last T gate, and the pair is listed
    spread = "CX " + " ".join(f"0 {qubit}" for qubit in support[1:])
    circuit = preparation + stim.Circuit(f"""
        SPP[T] {logical}
        X_ERROR(0.1) 0
        SPP_DAG[T] {logical}
        {spread}
        X_ERROR(0.1) 0
        {spread}
        SPP[T] {logical}
    """)
    enumerator, analyzer = get_enumerator(circuit)
    table = analyzer.table
    assert table.num_detectors == 0 and len(enumerator.first_circuit_errors) == 2
    assert get_class_bits(enumerator, analyzer) == [(0b110, 0), (0b100, 0)]
    assert check_listing(enumerator, analyzer, 2) == [(0, 1)]


def test_half_keys_past_bit_63() -> None:
    """Half keys that differ only above bit 63, with ``Γ = 0``."""
    # an error before the trivial detectors flips them all, so that keys differ in both words
    enumerator, analyzer = get_enumerator(
        "X_ERROR(0.1) 1\n"
        + _WIDE_PREFIX
        + "X_ERROR(0.1) 2 3\nE(0.1) X2 X4\nM 2 3\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
    )
    table = analyzer.table
    assert not table.t_gate_bits[:, table.num_t_gates : table.num_t_gates + 66].any()
    assert get_class_bits(enumerator, analyzer) == [
        (0, (1 << 64) - 1),
        (0, 1 << 64),
        (0, 1 << 65),
        (0, 1 << 64),
    ]
    assert check_listing(enumerator, analyzer, 2) == [(1, 3)]


def test_closing_keys_past_bit_63() -> None:
    """Closing keys and offsets whose bits that matter lie past bit 63."""
    ancillas = " ".join(f"X{ancilla}" for ancilla in range(2, 68))
    errors = " ".join(f"Y{ancilla}" for ancilla in range(2, 67))
    enumerator, analyzer = get_enumerator(
        _WIDE_PREFIX
        + f"""
        SPP[T] {ancillas}
        E(0.1) {errors}
        E(0.1) {errors} X67
        SPP_DAG[T] {ancillas}
        X_ERROR(0.1) 2 67
        E(0.1) X2 X71
        E(0.1) Z68 X69
        E(0.1) Y68 X70
        H 68
        S[T] 68
        S[T] 68
        S_DAG 68
        H 68
        M {" ".join(map(str, range(2, 69)))}
        """
        + "".join(f"DETECTOR rec[{index - 67}]\n" for index in range(67))
    )
    table = analyzer.table
    columns = table.num_t_gates + np.arange(table.num_detectors)
    axis_flags = [to_int(table.t_gate_bits[gate, columns]) for gate in range(table.num_t_gates)]
    assert get_rank(axis_flags) == 67
    flip_set = sum(1 << gate for gate in range(194, 259))
    flags = sum(1 << detector for detector in range(64, 129))
    assert get_class_bits(enumerator, analyzer) == [
        (flip_set, flags),
        (flip_set, flags | 1 << 129),
        (0, 1 << 64),
        (0, 1 << 129),
        (0, 1 << 64),
        (0b11 << 260, 1 << 130),
        (0b11 << 260, 0),
    ]
    first_error = int(enumerator.first_circuit_errors[0])
    assert analyzer.get_acceptance_probability(analyzer.aggregate([first_error])) == 2.0**-65

    # Class 0, with rank B_L = 65, reduces to 0 only through a row whose pivot is past 63, and
    # class 1 differs from it only in coordinate 65 of Γ, outside B_L.  Class 5 is accepted since
    # its offset has coordinate 66 of Γ, and the same bin holds class 6 with flags 0.
    assert sorted(check_listing(enumerator, analyzer, 1)) == [(0,), (5,)]
    # classes 2 and 4 have coordinate 0 of Γ, and class 3 coordinate 65, in the same bin
    assert (2, 4) in check_listing(enumerator, analyzer, 2)


def test_flip_sets_past_bit_63() -> None:
    """The first class is accepted only by its flip set, whose bit lies past bit 63."""
    enumerator, analyzer = get_enumerator(
        _WIDE_PREFIX + "SPP[T] X2\nE(0.1) Y2\nSPP_DAG[T] X2\nX_ERROR(0.1) 2\nM 2\nDETECTOR rec[-1]"
    )
    assert get_class_bits(enumerator, analyzer) == [(1 << 129, 1 << 64), (0, 1 << 64)]
    assert check_listing(enumerator, analyzer, 1) == [(0,)]
    # the flags cancel, so the pair is accepted even if the high flip-set bit is dropped
    assert check_listing(enumerator, analyzer, 2) == [(0, 1)]


def test_get_circuit_errors() -> None:
    """Classes and channels are matched in increasing order, with the first member on a channel."""
    enumerator, _ = get_enumerator(_FIXED_CIRCUITS["F12"][0])
    # class 0, X0, has errors 0 and 1 on channel 0 and error 15 on channel 1, and class 2, X0 X2,
    # has error 4 first on channel 0
    assert enumerator.get_circuit_errors([2, 0]) == (4, 15)
    # classes 1 and 2 are both only on channel 0
    with pytest.raises(ValueError, match="distinct channels"):
        enumerator.get_circuit_errors([1, 2])

    # each class has errors on channels 0 and 1, so class 0 takes channel 0 and class 2 channel 1
    enumerator, _ = get_enumerator(
        "DEPOLARIZE2(0.1) 2 0\nDEPOLARIZE2(0.1) 2 0\nM 0\nDETECTOR rec[-1]"
    )
    assert enumerator.get_circuit_errors([2, 0]) == (0, 15 + 4)


@pytest.fixture
def index_calls(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Record calls to the bit index builder in the three-bin join."""
    calls: list[None] = []
    get_index = _xor_join.get_bit_index

    def observe(
        keys: npt.NDArray[np.uint64],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        result = get_index(keys)
        calls.append(None)
        return result

    monkeypatch.setattr(_xor_join, "get_bit_index", observe)
    return calls


def test_three_bins(index_calls: list[None], monkeypatch: pytest.MonkeyPatch) -> None:
    """Match triples in order, even when only the last partner has the chosen bit."""
    # In (0, 1, 2), the high bit of bin 0 belongs to bin 2, not bin 1.  Repeated keys
    # on either side of a zero key also allow triples such as (0, 0, 3) and (3, 5, 5).
    # Before sorting, the high bit in bin 6 gives (0, 1, 6) after (0, 4, 5).
    high = 1 << 127
    keys = [high, 1, high + 1, 0, high, 0, high + 1, *(1 << i for i in range(3, 124))]
    rhos = np.array([[key % 2**64, key >> 64] for key in keys], dtype=np.uint64)
    expected = [
        [i, j, k]
        for i, j, k in itertools.combinations_with_replacement(range(len(keys)), 3)
        if keys[i] ^ keys[j] ^ keys[k] == 0
    ]

    # Split the six triples starting with bin 0 across batches, then test an exact boundary.
    for size in (5, len(expected)):
        monkeypatch.setattr(enumeration, "_BATCH", size)
        batches = enumeration._join_bins(rhos, 3, 1, len(keys))
        assert [batch.tolist() for batch in batches] == [
            expected[i : i + size] for i in range(0, len(expected), size)
        ]
        assert index_calls
        index_calls.clear()


def test_three_bin_routes(index_calls: list[None]) -> None:
    """Return one empty batch for sparse, crowded, and dense keys with no zero sum."""
    for keys, sparse in (
        ([1 << i for i in range(64)], True),
        ([1] * 128, False),
        ([2**64 - 1] * 128, False),
    ):
        rhos = np.array(keys, dtype=np.uint64).reshape(-1, 1)
        batches = enumeration._join_bins(rhos, 3, 1, len(keys))
        assert [batch.shape for batch in batches] == [(0, 3)]
        assert bool(index_calls) == sparse
        index_calls.clear()


def test_three_bin_limits(index_calls: list[None], monkeypatch: pytest.MonkeyPatch) -> None:
    """A tight scratch budget selects the ordinary join without losing any triples."""
    # The first zero pairs every bin with itself, filling a buffer of 64 suffixes.
    keys = [0, *(1 << i for i in range(63))]
    rhos = np.array(keys, dtype=np.uint64).reshape(-1, 1)
    monkeypatch.setattr(enumeration, "_BATCH", 8)
    for kib, sparse in ((16, True), (6, False), (1, False)):
        monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", kib * 1024)
        batches = enumeration._join_bins(rhos, 3, 1, len(keys))
        assert [row for batch in batches for row in batch.tolist()] == [
            [0, i, i] for i in range(64)
        ]
        assert bool(index_calls) == sparse
        index_calls.clear()


def test_four_bins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expand exact keys in bin order, including double pairs and repetitions across the split."""
    # The pair 0, 1 can cancel with either of two other pairs of distinct keys.
    keys = [0, 1, 2**127, 1, 2**127 + 1, 0, 1, 0, 0, 2, 3]
    capacities = [1, 1, 1, 2, 2, 2, 3, 3, 4, 1, 1]
    rhos = np.array([[key % 2**64, key >> 64] for key in keys], dtype=np.uint64)
    starts = np.cumsum([0, *capacities])
    expected = [
        list(ids)
        for ids in itertools.combinations_with_replacement(range(len(keys)), 4)
        if not reduce(int.__xor__, (keys[i] for i in ids))
        and all(ids.count(i) <= capacities[i] for i in ids)
    ]
    for size in (1, 7, len(expected)):
        monkeypatch.setattr(enumeration, "_BATCH", size)
        batches = enumeration._join_four_bins(rhos, starts, 2**20)
        assert [row for batch in batches for row in batch.tolist()] == expected


def test_four_bin_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse before iteration even when only the last sorting buffer exceeds the limit."""
    monkeypatch.setattr(enumeration, "_BATCH", 1)
    # Four bins with one value each, all in one group: six pairs and up to 4 * 6 suffixes.
    rhos = np.zeros((4, 1), dtype=np.uint64)
    starts = np.arange(5)
    base = 128 * 4 + 2048 + 32
    limit = base + 8 * (6 + 4 * 6)
    batches = enumeration._join_four_bins(rhos, starts, limit)
    assert [batch.tolist() for batch in batches] == [[[0, 1, 2, 3]]]
    for budget in (base - 1, base + 32, base + 8 * 6 - 1, limit - 1):
        with pytest.raises(FaultEnumerationLimitError):
            enumeration._join_four_bins(rhos, starts, budget)

    # Four distinct keys need hashing.  Even when those fit, the pair table might not.
    rhos[:, 0] = np.arange(4)
    with pytest.raises(FaultEnumerationLimitError):
        enumeration._join_four_bins(rhos, starts, limit)
    with pytest.raises(FaultEnumerationLimitError):
        enumeration._join_four_bins(rhos, starts, base + 8 + 64 + _xor_join.hash_table_bytes(1))


def test_weight_four_half_table_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the half table fits at the exact byte limit for the four bins of F8."""
    circuit, expected, _ = _FIXED_CIRCUITS["F8"]
    enumerator, _ = get_enumerator(circuit)
    # Ten nondecreasing pairs each take two bin indices and a one-word key.
    size = 10 * 3 * 8
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", size)
    assert sorted(get_rows(enumerator, 4)) == expected[4]
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", size - 1)
    with pytest.raises(FaultEnumerationLimitError):
        enumerator.list_faults(4)


def test_weight_four_listings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Independent listings keep their order when the half table no longer fits."""
    # Add readout faults that cannot cancel to enlarge the table without changing the candidates.
    source, expected, _ = _FIXED_CIRCUITS["F8"]
    circuit = stim.Circuit(source)
    circuit.append("M", range(3, 93), 0.1)
    for rec in range(-90, 0):
        circuit.append("DETECTOR", [stim.target_rec(rec)])
    enumerator, _ = get_enumerator(circuit)
    monkeypatch.setattr(enumeration, "_BATCH", 2)
    monkeypatch.setattr(enumeration, "_CHUNK_ROWS", 1)
    reference = get_rows(enumerator, 4)
    assert sorted(reference) == expected[4]

    # At weight five only the zero remainder and two copies each of D1 and D2 match, but the
    # full flags have rank at most three.  Allow 94 capacities, the two-word bit index with
    # offsets and cursors, the stack, and one match with sorting space.
    size = 8 * (94 + 94 * 128 + 129 + 128 + 5 * 6 + 19)
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", size)
    assert get_rows(enumerator, 5) == []
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", size - 1)
    with pytest.raises(FaultEnumerationLimitError):
        enumerator.list_faults(5)

    # Just below the half table's size, only the sparse listing fits at weight five.
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", math.comb(95, 2) * 32 - 1)
    assert get_rows(enumerator, 5) == []
    with monkeypatch.context() as limited:
        limited.setattr(_xor_join, "_MAX_MATCHES", 0)
        with pytest.raises(FaultEnumerationLimitError):
            enumerator.list_faults(5)
    listing = enumerator.list_faults(4)
    first = next(listing)
    other = enumerator.list_faults(4)
    assert np.array_equal(next(other), first)
    assert isinstance(other, Generator)
    other.close()
    assert [tuple(row) for batch in (first, *listing) for row in batch] == reference
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 80)
    with pytest.raises(FaultEnumerationLimitError):
        enumerator.list_faults(4)


def test_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid fault weights and classes, and half tables over the cap, raise errors.

    A listing whose half table is exactly at the cap succeeds, and its join resumes correctly
    between batches of one bin sequence.
    """
    circuit, expected, _ = _FIXED_CIRCUITS["F10"]
    enumerator, _ = get_enumerator(circuit)
    for boolean in (True, np.True_, np.False_):
        with pytest.raises(TypeError, match="fault_weight"):
            enumerator.list_faults(boolean)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        enumerator.list_faults(1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        enumerator.list_faults(0)
    for classes in ([0, 0], [4], [-1]):
        with pytest.raises(ValueError, match="distinct indices"):
            enumerator.get_circuit_errors(classes)

    # the half table of weight 3 holds 4 bins, each with one word for its index and one for its
    # key; with one bin sequence per batch, the join resumes within the matches for one pair
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 4 * 16)
    monkeypatch.setattr(enumeration, "_BATCH", 1)
    assert sorted(get_rows(enumerator, 3)) == expected[3]
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 4 * 16 - 1)
    with pytest.raises(FaultEnumerationLimitError):
        enumerator.list_faults(3)
    monkeypatch.setattr(enumeration, "_MAX_HALF_BYTES", 0)
    assert not list(enumerator.list_faults(5))

    # a size with more digits than Python converts to a string, from 10**8 bins at weight 2000, set
    # as private state without allocating them
    many_bins = dataclasses.replace(
        enumerator._bins[1], rhos=np.broadcast_to(np.zeros((1, 1), dtype=np.uint64), (10**8, 1))
    )
    enumerator._bins = (enumerator._bins[0], many_bins)
    enumerator._max_fault_weight = 2000
    assert math.comb(10**8 + 999, 1000) > 10**4300
    previous_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        with pytest.raises(FaultEnumerationLimitError):
            enumerator.list_faults(2000)
    finally:
        sys.set_int_max_str_digits(previous_limit)
