# SPDX-License-Identifier: Apache-2.0

"""Tests of the probability of passing post-selection for commuting rotations."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import stim

from . import _acceptance_threads, _commuting_acceptance, _signed_threads
from ._signed_acceptance import get_signed_acceptance_probability as acceptance


@pytest.mark.parametrize("location", range(3))
def test_timed_fault(location: int) -> None:
    """Only an X fault between the two rotations makes the final X readout random."""
    gates = ["S[T] 0", "SPP[T:inverse] !Z0"]
    gates.insert(location, "X_ERROR(1) 0")
    circuit = stim.Circuit("\n".join(["H 0", *gates, "MX 0", "DETECTOR rec[-1]"]))
    _compare(circuit, Fraction(1, 2) if location == 1 else Fraction(1))


def test_distinct_commuting_axes() -> None:
    """The rotations cancel on |00> but add on |10>, making the readout of qubit 1 random."""
    circuit = stim.Circuit("""
        X_ERROR(0.25) 0
        SPP[T] X0*X1 Y0*Y1
        M 1
        DETECTOR rec[-1]
    """)
    # On the odd-parity subspace XX and YY both swap |10> and |01>.  Two π/4 rotations
    # give equal probabilities for those states, so half of the faulty runs pass.
    _compare(circuit, Fraction(7, 8))


def test_clifford_frame() -> None:
    """The S maps X to Y, so the two rotations cancel unless the Z fault intervenes."""
    circuit = stim.Circuit("""
        SPP[T] X0
        S 0
        Z_ERROR(0.25) 0
        SPP_DAG[T] Y0
        M 0
        DETECTOR rec[-1]
    """)
    _compare(circuit, Fraction(7, 8))


@pytest.mark.parametrize("first, second", [(0, 0), (0, 0.25), (0.125, 0.25), (0.5, 0.5)])
def test_signed_cancellation(first: float, second: float) -> None:
    """Four T gates flip the ideal X parity.  The eight contributing terms have mixed signs."""
    # An X after one gate leaves a net ±π/2 rotation, giving a random readout regardless
    # of the second fault.  An X only after two gates cancels the rotation, so the run fails.
    circuit = stim.Circuit(f"""
        H 0
        S[T] 0
        X_ERROR({first}) 0
        S[T] 0
        X_ERROR({second}) 0
        S[T] 0 0
        MX 0
        DETECTOR rec[-1]
    """)
    _compare(circuit, Fraction(first) / 2 + (1 - Fraction(first)) * (1 - Fraction(second)))


def test_hidden_records_and_reset() -> None:
    """Two random readings have odd ideal parity.  Both or neither must flip."""
    circuit = stim.Circuit("""
        H 0
        M(0.125) 0
        S[T] 0
        M(0.25) !0
        R 0
        X_ERROR(0) 0
        M 0
        DETECTOR rec[-1]
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-2] rec[-3]
        DETECTOR rec[-3] rec[-3]
    """)
    _compare(circuit, Fraction(22, 32))


@pytest.mark.parametrize("p", [0.1234567890123456, 2.0**-1074])
@pytest.mark.parametrize(
    ("start", "axis", "readout"), [("H 0 1", "Z0*Z1", "MX"), ("", "X0*X1", "M")]
)
def test_depolarizing_characters(p: float, start: str, axis: str, readout: str) -> None:
    """Two-qubit depolarization scales three expectations by the same factor.

    These are the expectations of the two single-qubit readout observables and of their product.
    """
    circuit = stim.Circuit(f"{start}\nSPP[T] {axis}")
    circuit.append("DEPOLARIZE2", [0, 1], p)
    circuit += stim.Circuit(f"SPP_DAG[T] {axis}")
    circuit.append("DEPOLARIZE1", [0, 1], p)
    circuit += stim.Circuit(f"{readout} 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    one = 1 - 4 * Fraction(p) / 3
    two = 1 - 16 * Fraction(p) / 15
    _compare(circuit, (1 + two * (2 * one + one**2)) / 4)


def test_zero_acceptance() -> None:
    _compare(stim.Circuit("Y_ERROR(1) 0\nS[T] 0\nM 0\nDETECTOR rec[-1]"), Fraction())


def test_repeated_factors() -> None:
    """The three independent flip parities must all be even."""
    # The first factor takes every exponent from zero to three.  Empty detectors repeat
    # the same monomials across batches without changing the answer.
    circuit = stim.Circuit("""
        X_ERROR(0.75) 0 1 1
        X_ERROR(0.125) 0 2
        X_ERROR(0.375) 1
        M 0 1 2
        DETECTOR rec[-1]
        DETECTOR rec[-2]
        DETECTOR rec[-3]
    """)
    circuit += stim.Circuit("DETECTOR\n" * 6)
    _compare(circuit, Fraction(5, 16) * Fraction(17, 32) * Fraction(7, 8))


def test_packed_boundary() -> None:
    """All 64 bits can be set together.  Repeating one factor needs a 65th bit."""
    circuit = stim.Circuit()
    character = Fraction(1)
    for i in range(1, 65):
        circuit.append("X_ERROR", [0], i / 256)
        character *= 1 - Fraction(i, 128)
    readout = stim.Circuit("M 0\nDETECTOR rec[-1]")
    _compare(circuit + readout, (1 + character) / 2)
    circuit += stim.Circuit("X_ERROR(0.25) 0\nS[T]" + " 0" * 16)
    with pytest.raises(OverflowError, match="packed exponent bits"):
        acceptance(circuit + readout, (0,))


def test_empty_selection() -> None:
    assert acceptance(stim.Circuit("S[T]" + " 0" * 20), ()) == 1


def test_unsupported_parities() -> None:
    """Reject indefinite ideal parity, and decline work outside the commuting domain."""
    padding = stim.Circuit("S[T]" + " 1" * 16)
    readout = stim.Circuit("M 0\nDETECTOR rec[-1]")
    with pytest.raises(ValueError, match="deterministic"):
        acceptance(padding + stim.Circuit("SPP[T] X0") + readout, (0,))
    with pytest.raises(OverflowError, match="skeleton"):
        acceptance(padding + stim.Circuit("H 0") + readout, (0,))
    with pytest.raises(OverflowError, match="commuting"):
        acceptance(padding + stim.Circuit("S[T] 0\nH 0\nS[T] 0\nH 0") + readout, (0,))


def test_resource_limits() -> None:
    readout = stim.Circuit("M 0\nDETECTOR rec[-1]")
    for program in (
        "S[T]" + " 0" * 33,
        "SPP[T]" + " X0" * 16,
        "S[T] 0\nX_ERROR(1e-200)" + " 0" * 32,
        "S[T] 0\nX_ERROR(1e-10)" + " 0" * 1024,
    ):
        with pytest.raises(OverflowError, match="budget"):
            acceptance(stim.Circuit(program) + readout, (0,))


def test_active_set_limit() -> None:
    """Nine independent pairs of inverse rotations give 512 distinct active sets."""
    circuit = stim.Circuit()
    for q in range(9):
        circuit += stim.Circuit(f"SPP[T] X{q} !X{q}\nM {q}\nDETECTOR rec[-1]")
    with pytest.raises(OverflowError, match="active sets"):
        acceptance(circuit, tuple(range(9)))


def test_draw_work_limit() -> None:
    """Half the detector products have 128 terms and the other half have one."""
    circuit = stim.Circuit("X_ERROR(0.125)" + " 0" * 1024)
    circuit += stim.Circuit("SPP[T]" + "".join(f" X{q} !X{q}" for q in range(7)))
    records = "".join(f" rec[-{q}]" for q in range(1, 8))
    circuit += stim.Circuit("M 0 1 2 3 4 5 6\nDETECTOR" + records)
    circuit += stim.Circuit("DETECTOR\n" * 13)
    with pytest.raises(OverflowError, match="eight-draw blocks"):
        acceptance(circuit, tuple(range(14)))


def test_prefix_work_limit() -> None:
    """Reject many wide products without constructing the table of keys."""
    degrees = [(Fraction(1, 2**62), 512), (Fraction(1, 2**61), 512)]
    degrees.extend((Fraction(1, 2**k), 1) for k in range(1, 20))
    prefixes = [2**19, 2**19, *(2**k for k in range(19, 0, -1))]
    with pytest.raises(OverflowError, match="weighted prefix operations"):
        _commuting_acceptance._check_evaluation_cost(degrees, prefixes)


def test_arithmetic_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both routes sum the same polynomial and enforce the Python power-table limit."""
    keys = np.array([0, 1, 2], dtype=np.uint64)
    weights = np.array([1, 3, -2], dtype=np.int32)
    factor = Fraction(-1, 1 << 80)
    expected = 1 + 3 * factor - 2 * factor**2
    degrees = [(factor, 2)]
    assert _commuting_acceptance._evaluate(keys, weights, degrees) == expected

    # Let even this short sum use residues.  A nonzero key outside the degree is an error,
    # not a reason to retry the Python calculation.
    monkeypatch.setattr(_signed_threads, "_ENABLED", True)
    monkeypatch.setattr(_signed_threads, "_MIN_PREFIXES", 1)
    monkeypatch.setattr(_signed_threads, "_MIN_BITS", 0)
    assert _commuting_acceptance._evaluate(keys, weights, degrees) == expected
    with pytest.raises(ValueError, match="exponent"):
        _commuting_acceptance._evaluate(keys + np.uint64(1), weights, degrees)
    with pytest.raises(OverflowError, match="power table"):
        _commuting_acceptance._evaluate(keys, weights, [(Fraction(1, 1 << 30), 2048)])

    # Exhaust the shared modulus search before launch.
    monkeypatch.setattr(_acceptance_threads, "_MAX_CANDIDATES", 1)
    assert _commuting_acceptance._evaluate(keys, weights, degrees) == expected


def test_total_work_limit() -> None:
    """Any two of three blocks give 256 subsets, within the local but not the total budget."""
    # Each block has four equal X rotations on one qubit and an inverse pair on another.
    # Its kernel has dimension four.  Three of four products select two blocks.
    circuit = stim.Circuit("""
        SPP[T] X0 X0 X0 X0 X1 !X1 X2 X2 X2 X2 X3 !X3 X4 X4 X4 X4 X5 !X5
        M 0 1 2 3 4 5
        DETECTOR rec[-6] rec[-5] rec[-4] rec[-3]
        DETECTOR rec[-4] rec[-3] rec[-2] rec[-1]
    """)
    circuit += stim.Circuit("DETECTOR\n" * 12)
    with pytest.raises(OverflowError, match="surviving terms"):
        acceptance(circuit, tuple(range(14)))


def _compare(circuit: stim.Circuit, expected: Fraction) -> None:
    """Compare direct branching with the same calculation beyond its rotation budget."""
    selected = tuple(range(circuit.num_detectors))
    assert acceptance(circuit, selected) == expected
    # These rotations act on a fresh, unmeasured qubit, not on any record.
    padded = circuit + stim.Circuit("S[T]" + f" {circuit.num_qubits}" * 16)
    assert acceptance(padded, selected) == expected
