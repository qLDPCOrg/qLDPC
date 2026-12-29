# SPDX-License-Identifier: Apache-2.0

"""Score physical T injection with an encoded Bell input."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from fractions import Fraction

import numpy as np
import stim

from qldpc import _binary, codes
from qldpc.circuits.noise_model.channels import _PAULI_CHANNEL_1_ORDER, _PAULI_CHANNEL_2_ORDER

from . import _signed_acceptance as signed
from . import acceptance

_Moment = tuple[Fraction, Fraction]


def evaluate_t_injection(
    circuit: stim.Circuit,
    code: codes.CSSCode,
    *,
    output_qubits: Sequence[int],
    post_select: bool | Collection[int],
    use_error_probability: float | Fraction,
    data_noise: stim.Circuit | None = None,
) -> dict[str, Fraction | None]:
    r"""Compute acceptance and conditional gate entanglement infidelity for T injection.

    This API is provisional.

    The data half of a logical Bell pair controls transversal CX into the accepted resource,
    without intervening recovery.  Destructive Z readout of the resource gives a logical bit.
    For bit one, apply virtual S in the decoded logical frame of the surviving data, not to its
    physical parity before syndrome correction.  Score against ideal T on the clean Bell pair,
    including both decisions and all terminal syndromes.  Decode the word and each terminal CSS
    syndrome by minimum weight, breaking ties by smallest mask with site zero least significant.

    Args:
        circuit: Preparation in the format of ``evaluate_preparation``.  Without noise it must
            prepare the positive logical T state, with relative phase :math:`e^{i\pi/4}`.
        code: Binary self-dual CSS stabilizer code encoding one qubit.  Logical X and Z act on
            all sites, with positive signs, and logical Y is :math:`iX_L Z_L`.
        output_qubits: Distinct, touched, never measured preparation wires in code site order.
        post_select: Original detectors to match to their ideal signs, as in
            ``evaluate_preparation``.  No flags or detectors are added.
        use_error_probability: Common probability for one DEPOLARIZE2 per CX pair, one report
            flip per measured site, and one DEPOLARIZE1 per survivor site, all independent.
            A float denotes its exact binary value.
        data_noise: Optional independent Pauli channels on local data sites after Bell preparation
            and before CX.  Use a flat, untagged circuit of X_ERROR, Y_ERROR, Z_ERROR,
            DEPOLARIZE1, DEPOLARIZE2, PAULI_CHANNEL_1, or PAULI_CHANNEL_2.  None means clean data.

    Returns:
        Exact fractions under ``"acceptance"`` and ``"conditional_entanglement_infidelity"``.
        The latter is None at zero acceptance.  Irrational results raise ValueError.

    The direct calculation supports at most seven sites.  At seven it needs a nonidentity
    Z stabilizer with deterministic sign on passing runs.  Excess work raises OverflowError.
    See :guide:`experimental/circuits/benchmarking/t_injection.md#sec-limits` for the limits.
    """
    # Fraction can retain fixed-width NumPy integers, which can overflow in exact arithmetic.
    if isinstance(use_error_probability, Fraction):
        use_error_probability = Fraction(
            int(use_error_probability.numerator), int(use_error_probability.denominator)
        )

    # Bound the code and input channels before constructing any preparation probes.
    rows = _check_code(code)
    n = len(code)
    outputs = signed._bounded_sequence(output_qubits, 7, "output_qubits")
    if len(outputs) != n:
        raise ValueError("Specify one output qubit per code site")
    if isinstance(use_error_probability, bool) or not isinstance(
        use_error_probability, (float, int, Fraction)
    ):
        raise TypeError("Expected a numeric use_error_probability")
    if not 0 <= use_error_probability <= 1:
        raise ValueError("Expected use_error_probability in [0, 1]")
    rate = Fraction(use_error_probability)
    if rate.denominator.bit_length() > 1075:
        raise OverflowError("Use probability denominator exceeds 1075 bits")
    channels = _incoming_channels(data_noise, n)

    # Include acceptance in the same calculation as the resource quadratures.
    checked, selected, _ = acceptance._prepare(circuit, post_select)
    masks = [0]
    for row in rows:
        masks += [mask ^ row for mask in masks]
    probability, xs, ys = _resource_moments(checked, selected, outputs, rows, masks)
    loss = None
    if probability:
        success = _bell_mass(probability, xs, ys, rows, masks, n, rate, channels)
        loss = 1 - success / probability
    return {"acceptance": probability, "conditional_entanglement_infidelity": loss}


def _check_code(code: codes.CSSCode) -> tuple[int, ...]:
    """Check the actual row spaces, including commutation, without constructing logicals."""
    if not isinstance(code, codes.CSSCode) or code.field.order != 2:
        raise ValueError("Expected a binary CSS code")
    if len(code) > 7 or max(code.num_checks_x, code.num_checks_z) > 128:
        raise OverflowError("Expected at most seven sites and 128 checks of each type")
    x = _binary.get_independent_rows(np.asarray(code.matrix_x, dtype=np.uint8))
    z = _binary.get_independent_rows(np.asarray(code.matrix_z, dtype=np.uint8))
    if not np.array_equal(x, z) or np.any((x @ z.T) % 2) or 2 * len(x) + 1 != len(code):
        raise ValueError("Expected a self-dual CSS stabilizer code encoding one qubit")
    return _binary.row_ints(x)


def _incoming_channels(noise: stim.Circuit | None, n: int) -> list[signed._Channel]:
    """Keep mutually exclusive Pauli outcomes together, in Stim order."""
    # Check the local wire range before constructing any Pauli strings.
    channels: list[signed._Channel] = []
    if noise is None:
        return channels
    if not isinstance(noise, stim.Circuit):
        raise TypeError("Expected a stim.Circuit for data_noise")
    if len(noise) > 32:
        raise OverflowError("Expected at most 32 data noise instructions")
    if noise.num_qubits > n:
        raise ValueError("data_noise must act on local data sites")

    # Validate each instruction before expanding its target groups.
    orders: dict[str, tuple[str, ...]] = {
        "PAULI_CHANNEL_1": _PAULI_CHANNEL_1_ORDER,
        "PAULI_CHANNEL_2": _PAULI_CHANNEL_2_ORDER,
    }
    supported = signed._ORDERS.keys() | orders.keys()
    targets = bits = 0
    for op in noise:
        if isinstance(op, stim.CircuitRepeatBlock) or op.tag or op.name not in supported:
            raise NotImplementedError("Expected flat, untagged Pauli channels for data_noise")
        targets += len(op.targets_copy())
        if targets > 32:
            raise OverflowError("Expected at most 32 data noise targets")

        # Explicit channels list individual masses.  Depolarization splits one total equally.
        args = tuple(map(Fraction, op.gate_args_copy()))
        if op.name in orders:
            labels = orders[op.name]
            if sum(args) > 1:
                raise ValueError("Stored channel probabilities sum to more than one")
        else:
            labels = signed._ORDERS[op.name]
            args = (args[0] / len(labels),) * len(labels)

        # Charge the common denominator once for each independent draw.
        for group in op.target_groups():
            bits += max(p.denominator.bit_length() for p in args)
            if bits > 8192:
                raise OverflowError("Incoming channel denominators exceed 8192 bits")
            sites = [target.value for target in group]
            channels.append(
                [
                    (p, stim.PauliString(dict(zip(sites, label, strict=True))))
                    for p, label in zip(args, labels, strict=True)
                ]
            )
    return channels


def _pauli(n: int, axis: str, mask: int) -> stim.PauliString:
    return stim.PauliString("".join(axis if mask >> j & 1 else "_" for j in range(n)))


def _resource_moments(
    circuit: stim.Circuit,
    selected: tuple[int, ...],
    outputs: tuple[int, ...],
    rows: tuple[int, ...],
    masks: list[int],
) -> tuple[Fraction, list[_Moment], list[list[_Moment]]]:
    """Check the ideal state and return unnormalized physical moments on passing runs.

    See ``t_injection.md#sec-limits`` for the aggregate charge and the seven-site reduction.
    """
    # Reserve all three calls before expanding even the noiseless probes.  An extra noisy probe
    # pays for repeating the sign checks, since k <= 2**k for k selected detectors.
    n, size = len(outputs), len(masks)
    compressed = n == 7
    count_z = size if compressed else 1
    count_y = size**2 // (2 if compressed else 1)
    probes = 2 * len(rows) + 2 + count_z + size + count_y
    operations, _, _ = signed._prepare(circuit, selected)
    if probes > 64 or not signed._fits_direct_budget(operations, len(selected), probes + 1):
        raise OverflowError("T injection exceeds the aggregate direct calculation budget")

    # Both signed logical expectations are needed.  In particular, Y_L need not be Y on all sites.
    logical_x = stim.PauliString("X" * n)
    logical_y = 1j * logical_x * stim.PauliString("Z" * n)
    checks = [_pauli(n, axis, row) for axis in "XZ" for row in rows]
    ideal = signed.get_accepted_pauli_moments(
        circuit.without_noise(), (), outputs, [*checks, logical_x, logical_y]
    )
    if ideal != ((1, 0),) * len(checks) + ((0, 1), (0, 1)):
        raise ValueError("The ideal outputs must prepare the positive logical T state")

    # A deterministic accepted Z character identifies pairs of equal or opposite Y moments.
    zs = [_pauli(n, "Z", mask) for mask in masks]
    z_values = signed.get_accepted_pauli_moments(circuit, selected, outputs, zs[:count_z])
    probability, radical = z_values[0]
    if radical:
        raise ValueError("The exact acceptance probability is irrational")
    shift = 0
    sign = 1
    if compressed:
        for v, (a, b) in enumerate(z_values[1:], 1):
            if not b and abs(a) == probability:
                shift, sign = v, (-1 if a < 0 else 1)
                break
        else:
            raise OverflowError("Seven sites require a deterministic accepted Z stabilizer")

    # Measure each representative once, preserving the signs of the stabilizer products.
    xs = [logical_x * _pauli(n, "X", mask) for mask in masks]
    ys = [logical_y * _pauli(n, "X", mask) for mask in masks]
    representatives = [v for v in range(size) if v <= v ^ shift]
    batch = xs + [y * zs[v] for y in ys for v in representatives]
    values = signed.get_accepted_pauli_moments(circuit, selected, outputs, batch)
    remaining = iter(values[size:])
    y_values = []
    for _ in ys:
        row = [(Fraction(), Fraction())] * size
        for v in representatives:
            a, b = next(remaining)
            row[v] = (a, b)
            row[v ^ shift] = (sign * a, sign * b)
        y_values.append(row)
    return probability, list(values[:size]), y_values


def _decoder_coefficients(rows: tuple[int, ...], n: int) -> list[Fraction]:
    """Walsh coefficients of the minimum correction's parity sign."""
    signs: dict[int, int] = {}
    for mask in sorted(range(1 << n), key=int.bit_count):
        syndrome = sum(((mask & row).bit_count() % 2) << j for j, row in enumerate(rows))
        signs.setdefault(syndrome, 1 - 2 * (mask.bit_count() % 2))
    return [
        Fraction(sum(-s if (u & t).bit_count() % 2 else s for t, s in signs.items()), len(signs))
        for u in range(len(signs))
    ]


def _bell_mass(
    probability: Fraction,
    xs: list[_Moment],
    ys: list[list[_Moment]],
    rows: tuple[int, ...],
    masks: list[int],
    n: int,
    rate: Fraction,
    channels: list[signed._Channel],
) -> Fraction:
    """Contract the resource with the physical Bell effect of ``t_injection.md#sec-effect``."""
    coefficients = _decoder_coefficients(rows, n)
    logicals = [((1 << n) - 1) ^ mask for mask in masks]

    def phi(i: int, j: int, k: int) -> Fraction:
        # An incoming X reaches both legs.  The CX channel contributes once per pair, even
        # when several components of the character see the same pair.
        value = (1 - 16 * rate / 15) ** (i | j | k).bit_count()
        value *= (1 - 4 * rate / 3) ** (i | j).bit_count()
        value *= (1 - 2 * rate) ** k.bit_count()
        probe = _pauli(n, "Z", i ^ k) * _pauli(n, "X", j)
        for channel in channels:
            flips = sum((p for p, error in channel if not probe.commutes(error)), Fraction())
            value *= 1 - 2 * flips
        return value

    def joint(j: int, k: int) -> Fraction:
        value = phi(0, j, k)
        for w, mask in enumerate(logicals):
            value += coefficients[w] * phi(mask, j, k)
        return value / 2

    # Multiplying a + b/sqrt(2) by sqrt(2) gives b + a*sqrt(2).  Check rationality only
    # after both quadratures have contributed, since their irrational parts can cancel.
    total = 2 * probability * joint(0, 0)
    radical = Fraction()
    for u, j in enumerate(logicals):
        weight = coefficients[u] * joint(j, 0)
        a, b = xs[u]
        total += weight * b
        radical += weight * a
        for v, k in enumerate(logicals):
            weight = coefficients[u] * coefficients[v] * joint(j, k)
            a, b = ys[u][v]
            total += weight * b
            radical += weight * a
    if radical:
        raise ValueError("The exact conditional entanglement infidelity is irrational")
    return total / 4
