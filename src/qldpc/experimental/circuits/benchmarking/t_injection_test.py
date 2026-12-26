# SPDX-License-Identifier: Apache-2.0

"""Independent Bell controls for forward T injection."""

from __future__ import annotations

import itertools
from collections.abc import Collection, Sequence
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import stim

from qldpc import codes

from . import evaluate_t_injection

_LOSS = "conditional_entanglement_infidelity"
_OUTPUTS = (4, 1, 0)
_TINY = "H 4 0\nCX 4 1\nS[T] 0"


@pytest.mark.parametrize("incoming", ["I", "X", "Y", "Z"])
def test_noisy_bell(incoming: str) -> None:
    """Compare with the two Bell amplitudes for every CX, idle, and report outcome."""
    rate = Fraction(0.001)
    noise = None if incoming == "I" else stim.Circuit(f"{incoming}_ERROR(1) 2")
    result = _tiny(_TINY, rate=float(rate), data_noise=noise)
    assert result == {"acceptance": 1, _LOSS: 1 - _bell_overlap(rate, incoming)}


def test_fraction_components() -> None:
    """Fixed-width integers in the input fraction must not limit the calculation."""
    components: tuple[Any, Any] = np.int64(1), np.int64(1000)
    assert _tiny(_TINY, rate=Fraction(*components)) == _tiny(_TINY, rate=Fraction(1, 1000))


def test_incoming_channels() -> None:
    """A pair channel can affect a spectator and the logical site together."""
    # On sites (2, 0), IX acts only on the spectator, and YZ acts as logical Y.
    noise = stim.Circuit()
    args = [0.0] * 15
    args[0], args[10] = 0.375, 0.25
    noise.append("PAULI_CHANNEL_2", [2, 0], args)
    noise.append("PAULI_CHANNEL_1", [2], [0.125, 0.0, 0.0])
    assert _tiny(_TINY, data_noise=noise)[_LOSS] == 1 - Fraction(3, 4) * Fraction(7, 8)

    # Every nonidentity on the logical site takes the Bell pair to an orthogonal state.
    # Twelve of the fifteen two-site errors act nontrivially on that site.
    single = stim.Circuit("DEPOLARIZE1(0.25) 2")
    pair = stim.Circuit("DEPOLARIZE2(0.25) 2 0")
    assert _tiny(_TINY, data_noise=single)[_LOSS] == Fraction(1, 4)
    assert _tiny(_TINY, data_noise=pair)[_LOSS] == Fraction(1, 5)


def test_original_selection() -> None:
    """An inverted record passes on one.  Discarding it also includes the rejected histories."""
    prep = _TINY + "\nDEPOLARIZE2(0.234375) 0 3\nM !3\nDETECTOR rec[-1]"
    # Each nonidentity pair has weight 1/64.  Eight flip the flag and leave a uniform
    # logical Pauli, hence Bell success 1/2.  Of the others, Z loses 1 and X and Y lose 1/2.
    # A second, random detector must not be selected or required to have an ideal sign.
    with_random = prep + "\nH 2\nM 2\nDETECTOR rec[-1]"
    assert _tiny(with_random, post_select=(-2, 0)) == {
        "acceptance": Fraction(7, 8),
        _LOSS: Fraction(1, 14),
    }
    assert _tiny(prep, post_select=False) == {"acceptance": 1, _LOSS: Fraction(1, 8)}
    assert _tiny(prep + "\nZ_ERROR(0.125) 0") == {
        "acceptance": Fraction(7, 8),
        _LOSS: Fraction(5, 28),
    }
    assert _tiny(_TINY + "\nX_ERROR(1) 3\nM !3\nDETECTOR rec[-1]") == {
        "acceptance": 0,
        _LOSS: None,
    }


def test_steane() -> None:
    """Check the decoded S frame and faults that combine across the transversal CX."""
    # A weight-three logical X has support 3, 4, 5.  The first three sites generate the
    # uniform superposition over the check span, including the all-zero word.
    checks = [[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 1]]
    code = codes.CSSCode(checks, checks[::-1] + checks)
    prep = stim.Circuit("""
        H 3
        S[T] 3
        CX 3 4 3 5
        H 0 1 2
        CX 0 3 0 4 0 6 1 3 1 5 1 6 2 4 2 5 2 6
    """)

    def score(faults: str, incoming: str = "Z_ERROR(1) 1") -> Fraction | None:
        return evaluate_t_injection(
            prep + stim.Circuit(faults),
            code,
            output_qubits=range(7),
            post_select=False,
            use_error_probability=0,
            data_noise=stim.Circuit(incoming),
        )[_LOSS]

    # A single incoming X reverses physical parity but not the corrected logical bit on
    # either block.  Applying S to the uncorrected parity would give a phase error.
    assert score("", "X_ERROR(1) 0") == 0

    # XI cancels the resource X on the measured block.  IX leaves two flips, so decoding
    # gives the wrong decision and Bell loss 1/2.  Both survivor errors are correctable.
    pair = "PAULI_CHANNEL_2(0.5,0,0,0.5,0,0,0,0,0,0,0,0,0,0,0) 0 1"
    assert score("X_ERROR(1) 0", pair) == Fraction(1, 4)

    # A resource Z combines with the incoming Z on the survivor before terminal decoding.
    assert score("") == 0
    assert score("Z_ERROR(0.125) 0") == Fraction(1, 8)

    # Two X faults give a wrong branch.  The Z check on (0, 3, 4, 6) has negative sign.
    assert score("X_ERROR(1) 0 1") == Fraction(1, 2)
    with pytest.raises(OverflowError, match="deterministic"):
        score("X_ERROR(0.5) 0 1 2")


def test_ideal_reference() -> None:
    """Check the original output order, stabilizer signs, logical phase, and detector signs."""
    with pytest.raises(ValueError, match="positive logical T"):
        _tiny(_TINY, outputs=sorted(_OUTPUTS))
    # Flip just the Z check, X check, or logical X expectation, respectively.
    for error in ("X 4 0", "Z 4 0", "Y 0"):
        with pytest.raises(ValueError, match="positive logical T"):
            _tiny(f"{_TINY}\n{error}")
    with pytest.raises(ValueError, match="positive logical T"):
        _tiny(_TINY.replace("S[T]", "S_DAG[T]"))
    with pytest.raises(ValueError, match="deterministic"):
        _tiny(_TINY + "\nH 3\nM 3\nDETECTOR rec[-1]")
    with pytest.raises(ValueError, match="never measured"):
        _tiny(_TINY + "\nM 0")
    with pytest.raises(ValueError, match="distinct"):
        _tiny(_TINY, outputs=(1, 1, 0))
    with pytest.raises(ValueError, match="one output"):
        _tiny(_TINY, outputs=(0,))


def test_irrational_results() -> None:
    """Conjugating CX by opposite Y rotations gives a controlled H."""
    controlled_h = "SPP[T] Y2\nCX 3 2\nSPP_DAG[T] Y2"
    # When site 3 flips, the flag undergoes H T H before measurement.
    flag = f"X_ERROR(0.25) 3\n{controlled_h}\nS[T] 2\n{controlled_h}"
    with pytest.raises(ValueError, match="acceptance probability is irrational"):
        _tiny(f"{_TINY}\n{flag}\nM 2\nDETECTOR rec[-1]")

    # On a fault, T H T |+> has X and Y expectations 1/2 and -1/2.  Their contributions
    # cancel unless a further X fault reflects Y.
    source = controlled_h.replace("2", "0")
    prep = f"H 4\nCX 4 1\nX_ERROR(1) 3\n{source}\nS[T] 0\nH 0\nS[T] 0"
    assert _tiny(prep)[_LOSS] == Fraction(1, 2)
    with pytest.raises(ValueError, match="infidelity is irrational"):
        _tiny(prep + "\nX_ERROR(1) 0")


def test_code_and_budget() -> None:
    """Reject incompatible check spaces and excessive aggregate work."""
    for code in (
        codes.CSSCode([[1, 1, 0]], [[0, 0, 0]]),
        codes.CSSCode([[1, 1, 0]], [[1, 0, 1]]),
        codes.CSSCode([[1, 0, 0]], [[1, 0, 0]]),
        codes.CSSCode([[1, 1]], [[1, 1]]),
        codes.CSSCode([[1, 1, 0]], [[1, 1, 0]], field=3),
    ):
        with pytest.raises(ValueError, match="CSS"):
            evaluate_t_injection(
                stim.Circuit(_TINY),
                code,
                output_qubits=_OUTPUTS,
                post_select=False,
                use_error_probability=0,
            )
    with pytest.raises(OverflowError, match="seven sites"):
        evaluate_t_injection(
            stim.Circuit(),
            codes.CSSCode([[0] * 9], [[0] * 9]),
            output_qubits=range(9),
            post_select=False,
            use_error_probability=0,
        )
    with pytest.raises(OverflowError, match="128 checks"):
        evaluate_t_injection(
            stim.Circuit(_TINY),
            codes.CSSCode([[1, 1, 0]] * 129, [[1, 1, 0]]),
            output_qubits=_OUTPUTS,
            post_select=False,
            use_error_probability=0,
        )
    with pytest.raises(OverflowError, match="aggregate"):
        _tiny(_TINY + "\nS[T]" + " 0" * 11)


def test_invalid_arguments() -> None:
    """Reject invalid preparation arguments, operation rates, and incoming noise."""
    bad: Any = "invalid"
    with pytest.raises(TypeError, match=r"stim\.Circuit"):
        evaluate_t_injection(
            bad, _code(), output_qubits=_OUTPUTS, post_select=True, use_error_probability=0
        )
    with pytest.raises(TypeError, match="post_select"):
        _tiny(_TINY, post_select=bad)
    with pytest.raises(TypeError, match="use_error_probability"):
        _tiny(_TINY, rate=True)
    with pytest.raises(ValueError, match="use_error_probability"):
        _tiny(_TINY, rate=float("nan"))

    # Incoming noise must describe valid Pauli channels on the local data block.
    with pytest.raises(TypeError, match="data_noise"):
        _tiny(_TINY, data_noise=bad)
    with pytest.raises(ValueError, match="local"):
        _tiny(_TINY, data_noise=stim.Circuit("X_ERROR(1) 4"))
    with pytest.raises(NotImplementedError, match="Pauli channels"):
        _tiny(_TINY, data_noise=stim.Circuit("H 0"))
    with pytest.raises(NotImplementedError, match="untagged"):
        _tiny(_TINY, data_noise=stim.Circuit("X_ERROR[tag](0.5) 0"))
    with pytest.raises(NotImplementedError, match="flat"):
        _tiny(_TINY, data_noise=stim.Circuit("REPEAT 2 {\nX_ERROR(0.5) 0\n}"))
    with pytest.raises(ValueError, match="sum"):
        _tiny(_TINY, data_noise=stim.Circuit("PAULI_CHANNEL_1(1, 1e-20, 0) 0"))

    # Even valid channels can exceed the input or exact arithmetic limits.
    with pytest.raises(OverflowError, match="denominator"):
        _tiny(_TINY, rate=Fraction(1, 1 << 1075))
    with pytest.raises(OverflowError, match="instructions"):
        _tiny(_TINY, data_noise=stim.Circuit("X_ERROR(1) 0\nY_ERROR(1) 0\n" * 17))
    with pytest.raises(OverflowError, match="targets"):
        _tiny(_TINY, data_noise=stim.Circuit("X_ERROR(1)" + " 0" * 33))
    with pytest.raises(OverflowError, match="denominators"):
        _tiny(_TINY, data_noise=stim.Circuit("X_ERROR(1e-300)" + " 0" * 9))


def _code() -> codes.CSSCode:
    return codes.CSSCode([[1, 1, 0]], [[1, 1, 0]])


def _tiny(
    prep: str,
    *,
    post_select: bool | Collection[int] = True,
    outputs: Sequence[int] = _OUTPUTS,
    rate: float | Fraction = 0,
    data_noise: stim.Circuit | None = None,
) -> dict[str, Fraction | None]:
    return evaluate_t_injection(
        stim.Circuit(prep),
        _code(),
        output_qubits=outputs,
        post_select=post_select,
        use_error_probability=rate,
        data_noise=data_noise,
    )


def _bell_overlap(rate: Fraction, incoming: str) -> Fraction:
    """Sum histories on the logical site of a Bell spectator pair and a free qubit.

    The checks act only on the spectator pair.  Correction restores even spectator parity,
    so the decision and decoded logical Paulis depend only on the free site.  The spectator
    channels are independent of that site and their reports and syndromes sum to unit mass.
    The two true logical outcomes are equiprobable.  Compare the two nonzero amplitudes in each
    conditional Bell state directly, without a stabilizer or decoder expansion.
    """
    success = Fraction()
    for x, z, mx, mz, ix, iz, flip, word in itertools.product(range(2), repeat=8):
        pair = rate / 15 if x or z or mx or mz else 1 - rate
        idle = rate / 3 if ix or iz else 1 - rate
        mass = pair * idle * (rate if flip else 1 - rate) / 2
        h, g = int(incoming in "XY"), int(incoming in "YZ")
        if h ^ x ^ ix:
            continue  # The Bell state has support on 01 and 10 instead of 00 and 11.
        # Relative phase in quarter turns, after subtracting the target's eighth turn.
        # For reference bit zero, the resource bit before CX was word XOR h.
        branch = word ^ mx ^ flip
        turns = branch - (word ^ h) + 2 * (g ^ z ^ iz)
        success += mass * (2, 1, 0, 1)[turns % 4] / 2
    return success
