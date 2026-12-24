# SPDX-License-Identifier: Apache-2.0

"""Tests of the probability that a run of a noisy circuit passes post-selection."""

from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Any

import pytest
import stim

from qldpc.codes.distance import _threads, _tuning
from qldpc.codes.distance import conftest as distance_conftest
from qldpc.experimental.circuits.benchmarking import acceptance, evaluate_preparation
from qldpc.experimental.circuits.benchmarking._signed_acceptance import (
    get_signed_acceptance_probability,
)


def test_exclusive_cx_histories() -> None:
    """Enumerate all fault patterns, including independent flips of both readouts."""
    circuit = stim.Circuit("""
        R 0 1
        X_ERROR(0.10000000000000002) 0
        CX 0 1
        DEPOLARIZE2(0.25) 0 1
        TICK
        M(0.125) !0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        DETECTOR rec[-1] rec[-2]
    """)
    original = circuit.copy()

    # An X error after reset spreads through the CX to both bits.  The noiseless parities
    # are 1, 0, and 1.
    expected = Fraction()
    p = Fraction(0.10000000000000002)  # Stim prints this probability as 0.1.
    histories = itertools.product(range(2), "IXYZ", "IXYZ", range(2), range(2))
    for reset, left, right, a, b in histories:
        first = 1 ^ reset ^ (left in "XY") ^ a
        second = reset ^ (right in "XY") ^ b
        if (first, second) == (1, 0):
            cx = Fraction(3, 4) if left == right == "I" else Fraction(1, 60)
            expected += (p if reset else 1 - p) * cx * Fraction(7 ** (2 - a - b), 64)

    result = evaluate_preparation(circuit, post_select=True)
    assert result == {"acceptance": (expected, expected)}
    assert get_signed_acceptance_probability(circuit, (0, 1, 2)) == expected
    assert all(isinstance(bound, Fraction) for bound in result["acceptance"])
    assert circuit == original
    assert evaluate_preparation(circuit, post_select=[-1, 0, 2]) == result


def test_selection_and_signed_parity() -> None:
    """The Bell readouts are random, but inverting the second makes their noiseless XOR one."""
    circuit = stim.Circuit("""
        RX 0
        R 1
        CX 0 1
        M(0.25) 0
        DETECTOR rec[-1]
        M !1
        DETECTOR rec[-2] rec[-1]
        MX(1) 2
    """)
    p = Fraction(3, 4)
    assert evaluate_preparation(circuit, post_select=[-1]) == {"acceptance": (p, p)}
    assert get_signed_acceptance_probability(circuit, (1,)) == p
    assert evaluate_preparation(circuit, post_select=False) == {"acceptance": (1, 1)}
    with pytest.raises(ValueError, match="deterministic"):
        evaluate_preparation(circuit, post_select=True)
    with pytest.raises(ValueError):
        evaluate_preparation(circuit, post_select=[-3])


@pytest.mark.parametrize(
    ("program", "expected"),
    [
        ("X 0\nM 0", 1),
        ("I 0\nY 0\nZ 0\nM 0", 1),
        ("X_ERROR(0.25) 0 0\nM 0", Fraction(5, 8)),
        ("X_ERROR(1) 0\nM 0", 0),
        ("X_ERROR(1) 0\nM(1) 0", 1),
        ("RX 0\nZ_ERROR(0.25) 0\nMX 0", Fraction(3, 4)),
        ("Y_ERROR(1) 0\nM 0", 0),
        ("RX 0\nX_ERROR(1) 0\nZ_ERROR(1) 1\nMX 0\nM 1\nDETECTOR rec[-2]", 1),
        ("H 0\nS 0\nY_ERROR(1) 0\nS_DAG 0\nMX 0", 1),
        ("X_ERROR(1) 0\nR 0\nM 0", 1),
        ("X_ERROR(0) 0\nM 0", 1),
        ("X_ERROR(1) 1\nM 0", 1),  # The output on qubit 1 is wrong but undetected.
        ("DEPOLARIZE1(1) 0 1\nM 0 1\nDETECTOR rec[-2]", Fraction(1, 9)),
        ("DEPOLARIZE2(1) 0 1 2 3\nM 0 2\nDETECTOR rec[-2]", Fraction(7, 15) ** 2),
    ],
)
def test_noise_and_ideal_actions(program: str, expected: Fraction | int) -> None:
    circuit = stim.Circuit(program + "\nDETECTOR rec[-1]")
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (expected, expected)}


def test_graph_state_parity() -> None:
    """The measured X0 Z1 parity flips for Y or Z on qubit 0 and flips again for readout error."""
    circuit = stim.Circuit("""
        RX 0 1
        DEPOLARIZE1(0.25) 0
        CZ 0 1
        MX(0.125) 0
        M 1
        DETECTOR rec[-2] rec[-1]
    """)
    p = Fraction(3, 4)  # Both flips or neither: (1/6)(1/8) + (5/6)(7/8).
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (p, p)}


def test_observable_flip_masks() -> None:
    """A readout flip affects its detector and observable but not the post-measurement state."""
    circuit = stim.Circuit("""
        X_ERROR(0.25) 0
        M(0.125) 0
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
        OBSERVABLE_INCLUDE(1) Z0
    """)
    assert sorted(acceptance._clifford_draws(circuit, (0,), 2)) == [(0.125, [3]), (0.25, [7])]
    with pytest.raises(NotImplementedError):
        evaluate_preparation(circuit, post_select=True)


def test_signed_rotations() -> None:
    """Half the runs with an X fault pass.  All fault-free runs pass, giving 7/8 overall."""
    circuit = stim.Circuit("""
        H 0
        S[T:forward] 0
        X_ERROR(0.25) 0
        SPP_DAG[T] Z0
        MX 0
        DETECTOR rec[-1]
    """)
    p = Fraction(7, 8)
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (p, p)}
    assert evaluate_preparation(circuit, post_select=False) == {"acceptance": (1, 1)}


def test_large_signed_selection() -> None:
    """Repeated detectors give one constraint even beyond the direct calculation's limit."""
    circuit = stim.Circuit("""
        H 0
        S[T] 0
        X_ERROR(0.25) 0
        S_DAG[T] 0
        MX !0
    """)
    circuit += stim.Circuit("DETECTOR rec[-1]\n" * 13)
    p = Fraction(7, 8)
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (p, p)}
    for extra in ("I 128", "M" + " 0" * 128):
        with pytest.raises(OverflowError):
            evaluate_preparation(circuit + stim.Circuit(extra), post_select=True)


def test_irrelevant_channel_width() -> None:
    """The grouped calculation reserves bits even for channels on an unmeasured qubit."""
    circuit = stim.Circuit("S[T]" + " 0" * 16)
    for i in range(1, 65):
        circuit.append("X_ERROR", [1], i / 256)
    readout = stim.Circuit("M 0\nDETECTOR rec[-1]")
    assert evaluate_preparation(circuit + readout, post_select=True) == {"acceptance": (1, 1)}
    circuit.append("X_ERROR", [1], 65 / 256)
    with pytest.raises(OverflowError, match="packed exponent bits"):
        evaluate_preparation(circuit + readout, post_select=True)
    with pytest.raises(OverflowError, match="packed exponent bits"):
        evaluate_preparation(circuit + stim.Circuit("H 1\nR 1") + readout, post_select=True)
    circuit.append("R", [1])
    assert evaluate_preparation(circuit + readout, post_select=True) == {"acceptance": (1, 1)}


def test_tagged_selection() -> None:
    """Checking the control rules out an irrational probability of passing on the target."""
    controlled_h = "SPP[T] Y0\nCX 1 0\nSPP_DAG[T] Y0"
    circuit = stim.Circuit(f"""
        X_ERROR(0.25) 1
        {controlled_h}
        S_DAG[T:inverse] 0
        {controlled_h}
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    with pytest.raises(ValueError, match="irrational"):
        evaluate_preparation(circuit, post_select=[0])
    for selection in ([1], [1, 0]):
        bounds = evaluate_preparation(circuit, post_select=selection)["acceptance"]
        assert all(isinstance(bound, Fraction) for bound in bounds)
        assert bounds == (Fraction(3, 4), Fraction(3, 4))


def test_repeated_rotation_targets() -> None:
    """Distinct rotations can share a qubit, but one product cannot repeat it."""
    circuit = stim.Circuit("H 0\nSPP[T] Z0 !Z0\nMX 0\nDETECTOR rec[-1]")
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (1, 1)}
    with pytest.raises(NotImplementedError):
        evaluate_preparation(stim.Circuit("SPP[T] X0*X0*X1"), post_select=False)


def test_record_reuse() -> None:
    """The X changes both readings, the readout error only one.

    Two references to the same measurement cancel in the second detector.
    """
    circuit = stim.Circuit("""
        X_ERROR(1) 0
        M(0.25) 0
        M 0
        DETECTOR rec[-1] rec[-2]
        DETECTOR rec[-2] rec[-2]
    """)
    p = Fraction(3, 4)
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (p, p)}
    assert evaluate_preparation(circuit, post_select=[1]) == {"acceptance": (1, 1)}


def test_hidden_records() -> None:
    """The middle measurement is random and no detector uses it."""
    circuit = stim.Circuit("""
        M(1) 0
        DETECTOR rec[-1]
        MX 1
        X_ERROR(0.25) 2
        M(0.125) 2
        DETECTOR rec[-1]
    """)
    p = Fraction(3 * 7 + 1, 4 * 8)
    assert evaluate_preparation(circuit, post_select=[1]) == {"acceptance": (p, p)}
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (0, 0)}


@pytest.mark.parametrize("selection", [None, 0, [True], "0" * 2049, iter([0])])
def test_invalid_selection(selection: Any) -> None:
    with pytest.raises(TypeError):
        evaluate_preparation(stim.Circuit("DETECTOR"), post_select=selection)


def test_invalid_input() -> None:
    invalid: Any = "M 0"
    with pytest.raises(TypeError):
        evaluate_preparation(invalid, post_select=False)
    for reference in ("rec[-2]", "rec[-0]"):
        with pytest.raises(ValueError, match="earlier"):
            evaluate_preparation(stim.Circuit(f"M 0\nDETECTOR {reference}"), post_select=False)


@pytest.mark.parametrize(
    "program",
    [
        "H[T] 0",
        "S[T] 0\nS_DAG[other] 0",
        "S[T] 0\nM[T:rotation] 0",
        "SPP X0",
        "TICK[barrier]",
        "REPEAT 1000000 {\nH 0\n}",
        "M 0\nCX rec[-1] 1",
        "E(0.1) X0 Y1",
        "PAULI_CHANNEL_1(0.1,0.2,0.3) 0",
    ],
)
def test_unsupported_even_without_selection(program: str) -> None:
    with pytest.raises(NotImplementedError):
        evaluate_preparation(stim.Circuit(program), post_select=False)


@pytest.mark.parametrize(
    "program",
    [
        "TICK\n" * 513,
        "H 1000000",
        "M" + " 0" * 129,
        "DETECTOR\n" * 33,
        "I" + " 0" * 2049,
        "X_ERROR(0)" + " 0" * 257,
        "X_ERROR(1e-300)" + " 0" * 17,
    ],
)
def test_input_limits(program: str) -> None:
    with pytest.raises(OverflowError):
        evaluate_preparation(stim.Circuit(program), post_select=True)


def test_selection_limits() -> None:
    """Bound both input counts independently of the number of distinct selected detectors."""
    with pytest.raises(OverflowError):
        evaluate_preparation(stim.Circuit("DETECTOR"), post_select=[0] * 2049)
    with pytest.raises(OverflowError):
        evaluate_preparation(stim.Circuit("DETECTOR\n" * 129), post_select=False)


def test_overlapping_channels() -> None:
    """Check two equal spans, a partially overlapping span, and a repeated physical target."""
    circuit = stim.Circuit("""
        DEPOLARIZE2(1) 0 1 0 1
        DEPOLARIZE2(0.75) 1 2
        X_ERROR(0.125) 0
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    # On two measured qubits, three nonidentity Paulis leave both bits alone.  Each nonzero
    # flip pattern occurs for four Paulis.  Enumerate the observed bit flips in circuit order.
    first = [3, 4, 4, 4]
    last = [5 + 3, 4, 4, 4]
    accepted = sum(
        first[a] * first[b] * last[c] * (1 if d else 7)
        for a, b, c, d in itertools.product(range(4), range(4), range(4), range(2))
        if a ^ b ^ (c << 1) ^ d == 0
    )
    p = Fraction(accepted, 15 * 15 * 20 * 8)
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (p, p)}


def test_detector_coordinates_and_rotation_labels() -> None:
    """The calculation needs the signed rotations and records, not their labels or coordinates."""
    circuit = stim.Circuit("""
        H 0
        S[T:forward] 0
        X_ERROR(0.25) 0
        SPP[T:inverse] !Z0
        MX 0
        DETECTOR(3, 5, 7) rec[-1]
    """)
    original = circuit.copy()
    checked, has_t = acceptance._check_circuit(circuit)
    assert has_t
    assert checked == stim.Circuit("""
        H 0
        S[T] 0
        X_ERROR(0.25) 0
        SPP[T] !Z0
        MX 0
        DETECTOR rec[-1]
    """)
    p = Fraction(7, 8)
    assert evaluate_preparation(circuit, post_select=True) == {"acceptance": (p, p)}
    assert circuit == original


def test_overlapping_draws() -> None:
    """Independent fair flips keep the joint distribution uniform after adjacent pair flips."""
    singles = [(0.5, [1 << i]) for i in range(14)]
    pairs = [(0.25, [3 << i]) for i in range(13)]
    assert acceptance._contract(singles + pairs) == Fraction(1, 2**14)


def test_contraction_limits() -> None:
    """Keep many independent detector bits live across a cut, then across many successive cuts."""
    singles = [(0, 1 << i) for i in range(13)]
    pairs = [(0, (1 << i) | (1 << j)) for i, j in itertools.combinations(range(11), 2)]
    # Keep a basis of all 12 bits after the pairs: a star and one odd-weight mask.
    suffix = [(0, (1 << i) | (1 << 11)) for i in range(11)] + [(0, 7)]
    with pytest.raises(OverflowError, match="entries"):
        acceptance._plan(singles + [(0, 8191), *suffix])
    with pytest.raises(OverflowError, match="products"):
        acceptance._plan(singles[:12] + pairs + suffix)


def test_uniform_channel_limit() -> None:
    """A zero point-mass coefficient does not remove a channel from the work estimate."""
    bits = [1 << i for i in range(13)]
    masks = bits + [1 | bit for bit in bits[1:]] + [sum(bits)]
    with pytest.raises(OverflowError):
        acceptance._contract([(0.5, [mask]) for mask in masks])


def test_arithmetic_choice() -> None:
    """Only large tables of wide integers justify computing the same sum for many moduli."""
    assert acceptance._use_residues(2**12000, 50000)
    assert not acceptance._use_residues(2**12000, 100)
    assert not acceptance._use_residues(2**3500, 80000)


def test_exact_arithmetic_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check thread counts and fallback to Python integers.

    See acceptance.md#sec-thread-requirements and acceptance.md#sec-exact-arithmetic.
    """
    counts: list[int] = []
    run_work_items = _threads.run_work_items

    def record_count(num_items: int, num_threads: int, *args: Any, **kwargs: Any) -> None:
        counts.append(num_threads)
        run_work_items(num_items, num_threads, *args, **kwargs)

    monkeypatch.setattr(_threads, "run_work_items", record_count)
    test_exclusive_cx_histories()
    assert not counts
    monkeypatch.setattr(acceptance, "_MIN_MODULI", 1)
    monkeypatch.setattr(acceptance, "_MIN_RESIDUE_ENTRIES", 1)

    def check() -> None:
        for count in (1, 2, 4, 8):
            with _tuning.use_tuning(num_threads=count):
                counts.clear()
                test_exclusive_cx_histories()
                assert set(counts) == {min(count, 4)}
                assert evaluate_preparation(
                    stim.Circuit("X_ERROR(1) 0\nM 0\nDETECTOR rec[-1]"), post_select=True
                ) == {"acceptance": (0, 0)}

    distance_conftest.run_on_a_thread(check, timeout=60)
    counts.clear()
    monkeypatch.setattr(acceptance._acceptance_threads, "_MAX_CANDIDATES", 1)
    test_exclusive_cx_histories()
    assert not counts
