# SPDX-License-Identifier: Apache-2.0

"""Tests of post-selection in circuits with signed rotations."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

import pytest
import stim

from ._signed_acceptance import get_accepted_pauli_moments as moments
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
    preparation = stim.Circuit(f"""
        X_ERROR(0.25) 1
        {controlled_h}
        S[T] 0
        {controlled_h}
    """)
    # With the control unmeasured, its Z moment subtracts the passing faulty branch.
    single = preparation + stim.Circuit("M 0\nDETECTOR rec[-1]")
    probes = [stim.PauliString("I"), stim.PauliString("Z")]
    assert moments(single, (0,), [1], probes) == (
        (Fraction(7, 8), Fraction(1, 8)),
        (Fraction(5, 8), Fraction(-1, 8)),
    )

    # Acceptance alone requires the final probability to be rational.
    circuit = preparation + stim.Circuit("M 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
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
    certain.append("H", [1])
    assert moments(certain, (0,), [1], [stim.PauliString("X")]) == ((0, 0),)


def test_signed_output_without_selection() -> None:
    """The equatorial angle is -π/4, so X and -Y both have expectation 1/sqrt(2)."""
    circuit = stim.Circuit("H 0\nS_DAG[T] 0")
    probes = [stim.PauliString(p) for p in ("-Y", "-X", "Z", "X")]
    result = moments(circuit, (), [0], probes)
    assert result == ((0, 1), (0, -1), (0, 0), (0, 1))
    assert all(isinstance(value, Fraction) for pair in result for value in pair)


def test_output_order_and_resets() -> None:
    """The reset on 5 disappears, while the reset on 1 discards |1> on a fresh wire."""
    probes = [stim.PauliString(p) for p in ("ZX", "XZ", "-ZX")]
    circuit = stim.Circuit("H 1\nR 5")
    assert moments(circuit, (), (5, 1), probes) == ((1, 0), (0, 0), (-1, 0))
    reused = stim.Circuit("X 1\nR 1\nH 1\nR 5")
    assert moments(reused, (), (1, 5), probes) == ((0, 0), (1, 0), (0, 0))


def test_output_dephasing_and_record_reuse() -> None:
    """The first measurement destroys coherence even though the second CX undoes the first."""
    circuit = stim.Circuit("""
        H 0
        CX 0 1
        M 1
        DETECTOR rec[-1]
        CX 0 1
        M(0.25) !1
        R 1
        X 1
        DETECTOR rec[-1]
    """)
    # The second record is ideally one and flips independently of the random first record.
    probes = [stim.PauliString(p) for p in ("I", "X", "Z")]
    assert moments(circuit, (1,), [0], probes) == ((Fraction(3, 4), 0), (0, 0), (0, 0))
    with pytest.raises(ValueError, match="deterministic"):
        moments(circuit, (0,), [0], probes)


@pytest.mark.parametrize(
    ("extra_noise", "coefficient", "loss"),
    [
        ("", Fraction(3, 4), Fraction(1, 14)),
        ("Z_ERROR(0.125) 0", Fraction(9, 16), Fraction(5, 28)),
    ],
)
def test_correlated_output(extra_noise: str, coefficient: Fraction, loss: Fraction) -> None:
    """A phase flip can change the accepted state without changing the pass probability."""
    circuit = stim.Circuit(f"""
        H 0
        S[T] 0
        DEPOLARIZE2(0.234375) 0 1
        {extra_noise}
        M !1
        DETECTOR rec[-1]
    """)
    # Each nonidentity pair has mass 1/64.  Eight fail, and four passing pairs negate X
    # (likewise Y), leaving 1 - 8/64 - 2*4/64.  The extra Z channel multiplies both by 3/4.
    probes = [stim.PauliString(p) for p in ("I", "X", "Y")]
    identity, x, y = moments(circuit, (0,), [0], probes)
    assert identity == (Fraction(7, 8), 0)
    assert x == y == (0, coefficient)

    # The ideal T state is the +1 eigenstate of (X + Y)/sqrt(2).
    assert Fraction(1, 2) - (x[1] + y[1]) / (4 * identity[0]) == loss


@pytest.mark.parametrize(
    ("outputs", "error"),
    [
        ((), ValueError),
        ((0, 0), ValueError),
        ((-1,), ValueError),
        ((3,), ValueError),  # Fresh wire for the reset, not an original output.
        ((1,), ValueError),  # Numbering gap.
        ((2,), ValueError),  # Measured before reset.
        ((False,), TypeError),
        ({0}, TypeError),
        (range(1000), OverflowError),
    ],
)
def test_invalid_outputs(outputs: Sequence[int], error: type[Exception]) -> None:
    circuit = stim.Circuit("H 0\nMX 2\nR 2")
    with pytest.raises(error):
        moments(circuit, (), outputs, [stim.PauliString(len(outputs))])


@pytest.mark.parametrize(
    ("probes", "error"),
    [
        ([], ValueError),
        (["X"], TypeError),
        ([stim.PauliString("XX")], ValueError),
        ([stim.PauliString("-iY")], ValueError),
    ],
)
def test_invalid_probes(probes: Sequence[stim.PauliString], error: type[Exception]) -> None:
    with pytest.raises(error):
        moments(stim.Circuit("H 0"), (), [0], probes)


def test_probe_count_limit() -> None:
    circuit = stim.Circuit("H 0")
    probe = stim.PauliString("X")
    assert moments(circuit, (), [0], [probe] * 64) == ((1, 0),) * 64
    with pytest.raises(OverflowError):
        moments(circuit, (), [0], [probe] * 65)


def test_aggregate_budget() -> None:
    """The budget covers all eight detector subsets for one probe but not for 16."""
    circuit = stim.Circuit("S[T]" + " 0" * 9 + "\nM 1\n" + "DETECTOR rec[-1]\n" * 3)
    probe = stim.PauliString("Z")
    assert moments(circuit, (0, 1, 2), [0], [probe]) == ((1, 0),)
    with pytest.raises(OverflowError, match="budget"):
        moments(circuit, (0, 1, 2), [0], [probe] * 16)

    # Only the acceptance caller can fall back to grouping.
    grouped = stim.Circuit("S[T] 0\nX_ERROR(0.25) 1\nM 1\n" + "DETECTOR rec[-1]\n" * 13)
    selected = tuple(range(13))
    assert acceptance(grouped, selected) == Fraction(3, 4)
    with pytest.raises(OverflowError, match="budget"):
        moments(grouped, selected, [0], [probe])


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
