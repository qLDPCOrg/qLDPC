# SPDX-License-Identifier: Apache-2.0

"""Tests of post-selection in circuits with signed rotations."""

from __future__ import annotations

from fractions import Fraction

import pytest
import stim

from ._signed_acceptance import get_signed_acceptance_probability as acceptance


@pytest.mark.parametrize(
    ("forward", "backward"),
    [
        ("S[T] 0", "S_DAG[T:undo] 0"),
        ("SPP_DAG[T] !Z0*Z1", "SPP[T:undo] !Z0*Z1"),
        ("S[T:prepare] 0", "SPP[T] Z0*!Z1"),
    ],
)
def test_interrupted_rotation(forward: str, backward: str) -> None:
    """An X fault between T and its inverse reflects the equatorial angle π/4 to -π/4."""
    # Given the fault, the final angle is -π/2 and the run passes with probability 1/2.
    # All fault-free runs pass, giving 7/8 overall.  Replacing T by S makes every faulty run fail.
    circuit = stim.Circuit(f"H 0\n{forward}\nX_ERROR(0.25) 0\n{backward}\nMX 0\nDETECTOR rec[-1]")
    assert acceptance(circuit, (0,)) == Fraction(7, 8)
    assert acceptance(circuit.without_tags(), (0,)) == Fraction(3, 4)


def test_rotation_direction() -> None:
    """Two T rotations take the control from |+> to the +1 eigenstate of Y."""
    # With reversed T signs, S_DAG followed by H would leave the control in |1>.  The two
    # rotations on qubit 1 would then add instead of canceling, making MX random.
    circuit = stim.Circuit("""
        H 0 1
        S[T] 0 0
        S_DAG 0
        H 0
        S[T] 1
        SPP_DAG[T] Z0*Z1
        MX 1
        DETECTOR rec[-1]
    """)
    assert acceptance(circuit, (0,)) == 1


def test_irrational_character_cancellation() -> None:
    """Checking a second detector can make the probability of passing rational."""
    # Conjugating CX by opposite Y rotations makes a controlled H.  If the control flips,
    # the target undergoes H T H, passing with probability (1 + 1/sqrt(2))/2.  Otherwise
    # the target stays in |0>.  Requiring the control to pass discards the entire first case.
    controlled_h = "SPP[T] Y0\nCX 1 0\nSPP_DAG[T] Y0"
    circuit = stim.Circuit(f"""
        X_ERROR(0.25) 1
        {controlled_h}
        S[T] 0
        {controlled_h}
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    with pytest.raises(ValueError, match="irrational"):
        acceptance(circuit, (0,))
    assert acceptance(circuit, (1, 0)) == Fraction(3, 4)


def test_hidden_records_and_negative_sign() -> None:
    """The two random records have fixed noiseless parity, and the reset wire can be reused."""
    circuit = stim.Circuit("""
        H 0
        M(0.125) 0
        DETECTOR rec[-1]
        S[T] 0
        M(0.25) !0
        R 0
        DETECTOR rec[-1] rec[-2]
        M 0
        DETECTOR rec[-1]
        DETECTOR rec[-2] rec[-3]
        DETECTOR rec[-3] rec[-3]
    """)
    # The reset bit is zero.  The run passes if both readouts flip or neither does.
    assert acceptance(circuit, (1, 2, 3, 4)) == Fraction(7 * 3 + 1, 8 * 4)
    assert acceptance(circuit, ()) == 1
    with pytest.raises(ValueError, match="deterministic"):
        acceptance(circuit, (1, 0))


def test_unreferenced_measurement() -> None:
    """Measuring between two controlled H gates destroys interference on the faulty branch."""
    controlled_h = "SPP[T] Y0\nCX 1 0\nSPP_DAG[T] Y0"
    circuit = stim.Circuit(f"""
        X_ERROR(0.25) 1
        {controlled_h}
        M 0
        {controlled_h}
        M 0
        DETECTOR rec[-1]
    """)
    assert acceptance(circuit, (0,)) == Fraction(7, 8)


def test_independent_target_groups() -> None:
    """The X readout flips for an odd number of the three independent errors."""
    circuit = stim.Circuit("""
        RX 0
        Y_ERROR(0.25) 0 1
        CZ 0 1
        S[T] 0
        Z_ERROR(0.25) 0
        S_DAG[T] 0
        MX 0
        DETECTOR rec[-1]
    """)
    assert acceptance(circuit, (0,)) == Fraction(9, 16)


def test_zero_acceptance() -> None:
    certain = stim.Circuit("Y_ERROR(1) 0\nS[T] 0\nM 0\nDETECTOR rec[-1]")
    assert acceptance(certain, (0,)) == 0


def test_exact_arguments() -> None:
    """Two of three and eight of fifteen depolarizing outcomes flip the measured bit."""
    p = 0.1234567890123456
    circuit = stim.Circuit(f"""
        DEPOLARIZE1({p}) 0
        DEPOLARIZE2({p}) 1 2
        M 0 1
        M({p}) 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """)
    one = 1 - 2 * Fraction(p) / 3
    two = 1 - 8 * Fraction(p) / 15
    result = acceptance(circuit, (0, 1))
    assert isinstance(result, Fraction)
    assert result == one * two
    assert acceptance(circuit, (2,)) == two * (1 - Fraction(p)) + (1 - two) * Fraction(p)


def test_resource_refusal() -> None:
    with pytest.raises(OverflowError, match="selected"):
        acceptance(stim.Circuit("DETECTOR\n" * 15), tuple(range(15)))
    with pytest.raises(OverflowError, match="qubits"):
        acceptance(stim.Circuit("S[T] 0\nM 256"), ())
    for text in ("S[T]" + " 0" * 40, "X_ERROR(1e-200)" + " 0" * 32):
        with pytest.raises(OverflowError, match="budget"):
            acceptance(stim.Circuit(text + "\nM 0\nDETECTOR rec[-1]"), (0,))
