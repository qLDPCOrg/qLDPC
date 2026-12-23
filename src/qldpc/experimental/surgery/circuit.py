# SPDX-License-Identifier: Apache-2.0

"""Stim surgery circuit construction (single-PPM and joint-PPM).

References:
    Cain et al. arXiv:2603.28627 §B.1  — single-PPM measurement protocol.
    Webster, Smith, Cohen arXiv:2511.15989  — gadget Eqs. (1)-(4) observable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import stim

from qldpc import _deprecations
from qldpc.circuits.bookkeeping import MeasurementRecord, QubitIDs
from qldpc.circuits.memory.syndrome_measurement import EdgeColoring
from qldpc.circuits.noise_model import NoiseModel
from qldpc.codes.common import CSSCode
from qldpc.objects import Pauli, PauliXZ

from .bridge import Bridge
from .construction import _validate_logical_loss, _validate_measured_span
from .gadget import GadgetLayout

####################################################################################################
# surgery circuits


def keep_only_observable(circuit: stim.Circuit, keep_idx: int) -> stim.Circuit:
    """Copy ``circuit``, keeping only contributions to observable ``keep_idx``.

    Keep every ``OBSERVABLE_INCLUDE`` with that ID, including those inside repeat blocks.  The ID
    does not change: keeping only ID 2 gives ``num_observables == 3``.  If the ID is absent, the
    copy has no ``OBSERVABLE_INCLUDE`` instructions.

    For the logical error rate of a surgery measurement, keep ID 0 to score the protocol's readout
    alone.  ID 1 is a diagnostic based on destructive data measurements.
    """
    out = stim.Circuit()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            out.append(
                stim.CircuitRepeatBlock(
                    op.repeat_count,
                    keep_only_observable(op.body_copy(), keep_idx),
                    tag=op.tag,
                )
            )
            continue
        if op.name == "OBSERVABLE_INCLUDE" and int(op.gate_args_copy()[0]) != keep_idx:
            continue
        out.append(op)
    return out


def logical_state_init(code: CSSCode, state: str, *, log_idx: int) -> str:
    """Return a physical ``data_init`` string for ``state`` on logical qubit ``log_idx``.

    The string has one character per data qubit.  Pass it as ``data_init`` for one block or as
    one of the two initialization strings for ``build_interblock_ppm_circuit``.

    * ``"0"`` and ``"+"`` initialize every data qubit to ``|0⟩`` and ``|+⟩``, respectively.
    * ``"1"`` starts from ``"0"`` and flips the qubits in the support of logical X at ``log_idx``.
    * ``"-"`` starts from ``"+"`` and flips the signs on the support of logical Z at ``log_idx``.

    Each logical flip anticommutes with the paired logical operator and commutes with those of the
    other logical qubits.  Broadcasting ``"1"`` to all physical qubits instead would leave an
    even-weight logical Z unchanged.

    For a noiseless truth table, measure ``code.get_logical_ops(basis)[log_idx]``.  The expected
    parity bit is 0 for ``"0"`` and 1 for ``"1"`` in the Z basis, or 0 for ``"+"`` and 1 for
    ``"-"`` in the X basis.  No check enforces that the gadget measures the intended logical
    qubit.  A mismatch need not give a random result: with ``state="1"`` and ``log_idx=1``, the
    Z readout of logical qubit 0 is still 0.

    To read the truth table, use ``compile_sampler`` and XOR the measurement records named by
    ``OBSERVABLE_INCLUDE(0)`` on each shot.  ``compile_detector_sampler`` reports observable flips
    relative to a noiseless reference, so a deterministic parity of 1 gives no flip.

    Preparing the measured qubit in the complementary basis makes the readout random even without
    noise.  The detectors can still be deterministic, but Stim cannot build a detector error model
    for a random observable.

    Raises:
        ValueError: ``state`` is not one of "0", "1", "+", "-".
        IndexError: ``log_idx`` is out of range for ``code.dimension``.
    """
    if state not in ("0", "1", "+", "-"):
        raise ValueError(f"state must be one of '0', '1', '+', '-'; got {state!r}")
    if not 0 <= log_idx < code.dimension:
        raise IndexError(f"log_idx={log_idx} out of range for code with dimension={code.dimension}")
    n = code.num_qudits
    if state in ("0", "+"):
        return state * n
    if state == "1":
        flip = np.asarray(code.get_logical_ops(Pauli.X)[log_idx]).astype(np.uint8)
        flip_char, base_char = "1", "0"
    else:  # state == "-"
        flip = np.asarray(code.get_logical_ops(Pauli.Z)[log_idx]).astype(np.uint8)
        flip_char, base_char = "-", "+"
    return "".join(flip_char if flip[i] else base_char for i in range(n))


def build_single_ppm_circuit(
    gadget: GadgetLayout,
    *,
    rounds: int,
    noise_model: NoiseModel | None = None,
    data_init: str | None = None,
) -> stim.Circuit:
    """Build a circuit measuring the logical X or Z specified by ``gadget``.

    Observable 0 is the physical surgery readout: the parity of the gadget's measurement checks
    in the last QEC round (Webster, Smith, and Cohen, arXiv:2511.15989, §II A).  We have not
    verified that decoding this readout is equivalent to decoding the first-cycle readout of
    Cain et al. (arXiv:2603.28627, Appendix D).

    Observable 1 is the parity of the final destructive data measurements on ``gadget.support``
    in the gadget's basis.  It should agree with observable 0 on each noiseless shot.  To estimate
    the logical error rate of the surgery readout, exclude this diagnostic with
    ``keep_only_observable(circuit, keep_idx=0)``.

    ``data_init`` specifies physical states: ``"0"``, ``"1"``, ``"+"``, and ``"-"`` denote
    ``|0⟩``, ``|1⟩``, ``|+⟩``, and ``|-⟩``.  Supply one character per data qubit or one for all
    of them.  The default is ``"0"`` for Z and ``"+"`` for X.  Use ``logical_state_init`` to
    target one logical qubit.
    Preparing the measured qubit in the complementary basis makes the readout random.  Use
    ``compile_sampler`` for raw measurements in that case, not ``detector_error_model``.

    Raises:
        ValueError: If ``rounds`` is less than one or the gadget does not fix exactly one logical
            degree of freedom.  The merged checks must measure the requested logical operator
            and no other independent logical in either basis.  Both readouts must measure the
            requested physical operator.  An initialization string must have length 1 or
            ``gadget.code.num_qudits`` and contain only characters from "01+-".
    """
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}.")
    cone_result = gadget._get_cone_result()
    merged_code = cone_result.code
    _validate_logical_loss(
        merged_code,
        input_dimension=gadget.code.dimension,
        expected_logical_loss=cone_result.expected_logical_loss,
        operation="build_single_ppm_circuit",
    )
    _validate_measured_span(merged_code, gadget.code, gadget.x, gadget.basis)
    qubit_ids = QubitIDs.from_code(merged_code)
    meas_check_ids = _measurement_check_ids(
        merged_code, gadget.code, gadget.basis, gadget.x, gadget.support, qubit_ids
    )
    n_data = gadget.code.num_qudits
    data_ids = qubit_ids.data[:n_data]
    ancilla_ids = qubit_ids.data[n_data:]
    bridge_ids: tuple[int, ...] = ()
    resolved_data_init = _resolve_data_init(gadget, n_data, data_init)

    circuit = _surgery_qubit_coordinates(gadget, qubit_ids)
    circuit += _surgery_state_prep(
        gadget,
        data_ids,
        ancilla_ids,
        bridge_ids,
        data_init=resolved_data_init,
    )
    qec_cycle, measurement_record = _surgery_qec_cycle(
        merged_code,
        num_rounds=rounds,
        qubit_ids=qubit_ids,
        reliable_checks=_classify_reliable_round1_checks(gadget, qubit_ids, resolved_data_init),
        lane_of=_check_lane_map(gadget, qubit_ids),
    )
    circuit += qec_cycle
    circuit += _surgery_detach_and_readout(
        gadget,
        data_ids=data_ids,
        ancilla_ids=ancilla_ids,
        bridge_ids=bridge_ids,
        measurement_record=measurement_record,
    )
    circuit += _surgery_final_detectors(
        gadget,
        merged_code,
        qubit_ids,
        measurement_record=measurement_record,
    )

    circuit += _surgery_observable(
        meas_check_ids=meas_check_ids,
        data_ids=data_ids,
        support_indices=gadget.support,
        measurement_record=measurement_record,
    )

    if noise_model is not None:
        circuit = noise_model.noisy_circuit(circuit)

    return circuit


def build_intrablock_ppm_circuit(
    bridge: Bridge,
    *,
    rounds: int,
    noise_model: NoiseModel | None = None,
    data_init: str | None = None,
) -> tuple[stim.Circuit, CSSCode]:
    """Measure the product of two logical operators on one data block.

    The two gadgets of ``bridge`` share the data qubits and data-check ancillas.  Their codes
    must have the same field and identical X and Z check matrices, including row and column order.
    Build the bridge after any boosts to the gadgets.

    Supply one ``data_init`` string for the shared block, as in ``build_single_ppm_circuit``.
    The rounds, noise model, and readouts are as in :func:`build_interblock_ppm_circuit`.

    Returns:
        The measurement circuit and the merged code.

    Raises:
        ValueError: If the codes do not match, ``rounds`` is less than one, or ``data_init`` is
            an invalid string, a tuple, or a list.  The product must be logically nontrivial.
            The merged code and both readouts must satisfy the same checks as for an interblock
            measurement.
        TypeError: If ``data_init`` is not a string, tuple, list, or None.
    """
    return _build_joint_ppm_circuit(
        bridge, intercode=False, rounds=rounds, noise_model=noise_model, data_init=data_init
    )


def build_interblock_ppm_circuit(
    bridge: Bridge,
    *,
    rounds: int,
    noise_model: NoiseModel | None = None,
    data_init: str | tuple[str, ...] | list[str] | None = None,
) -> tuple[stim.Circuit, CSSCode]:
    """Measure the product of two logical operators on disjoint data blocks.

    Each gadget of ``bridge`` acts on its own block, even if both use the same code object.
    Build the bridge after any boosts to the gadgets.  To measure a product on a single block,
    use :func:`build_intrablock_ppm_circuit` instead.

    The circuit runs ``rounds`` rounds of syndrome extraction.  If supplied, ``noise_model`` adds
    noise to the assembled circuit.

    Observable 0 is the physical joint readout: the parity of both gadgets' measurement checks
    in the last QEC round (Webster, Smith, and Cohen, arXiv:2511.15989, §II B 2, crediting Cross
    et al., arXiv:2407.18393).  We have not verified that decoding this readout is equivalent to
    decoding the first-cycle readout of Cain et al. (arXiv:2603.28627, Appendix D).

    Observable 1 is the XOR of the parities of the final destructive data measurements on the two
    gadget supports in the measurement basis.  It should agree with observable 0 on each noiseless
    shot.  To estimate the logical error rate of the joint readout, exclude this diagnostic with
    ``keep_only_observable(circuit, keep_idx=0)``.

    ``data_init`` specifies physical states as in ``build_single_ppm_circuit``.  The default is
    ``"0"`` for Z and ``"+"`` for X.

    * A string gives one character for all data qubits or one per qubit, left block first.
    * A tuple or list gives one such string per block.  For example,
      ``("0", "+")`` prepares each left data qubit in ``|0⟩`` and each right one in ``|+⟩``.
      Use ``logical_state_init`` to target a logical qubit within a block.

    Preparing either block in the complementary basis makes the joint readout random.  Use
    ``compile_sampler`` for raw measurements in that case, not ``detector_error_model``.

    Returns:
        The measurement circuit and the merged code.

    Raises:
        ValueError: If ``rounds`` is less than one, an initialization string is invalid, or a
            tuple or list does not contain two entries.  The merged code must fix exactly one
            logical degree of freedom.  Its checks must measure the requested product and no
            other independent logical in either basis.  Both readouts must measure the requested
            physical product.
        TypeError: If ``data_init`` is not a string, tuple, list, or None, or an entry is not a
            string.
    """
    return _build_joint_ppm_circuit(
        bridge, intercode=True, rounds=rounds, noise_model=noise_model, data_init=data_init
    )


####################################################################################################
# helper methods


def _measurement_check_ids(
    merged_code: CSSCode,
    data_code: CSSCode,
    basis: PauliXZ,
    requested: np.ndarray,
    support: tuple[int, ...],
    qubit_ids: QubitIDs,
) -> tuple[int, ...]:
    """Select the checks for observable 0 and verify both readouts against the request."""
    # The gadgets' measurement checks immediately follow the data checks in the measured basis.
    start = len(data_code.get_matrix(basis))
    rows = slice(start, start + len(support))
    product = merged_code.get_matrix(basis)[rows].sum(axis=0)
    expected = np.pad(requested, (0, merged_code.num_qudits - data_code.num_qudits))
    # Observable 1 counts a shared data qubit twice when both gadgets include it.
    # Use the same indexing rules as the tuple of data IDs, not NumPy's boolean masking.
    diagnostic = [0] * data_code.num_qudits
    for index in support:
        if not 0 <= index < len(diagnostic):
            raise ValueError("Readout support must refer to data qubits.")
        diagnostic[index] ^= 1
    if not np.array_equal(product, expected) or not np.array_equal(diagnostic, requested):
        raise ValueError("The surgery readouts must measure the requested physical operator.")
    check_ids = qubit_ids.checks_x if basis is Pauli.X else qubit_ids.checks_z
    return tuple(check_ids[rows])


def _build_joint_ppm_circuit(
    bridge: Bridge,
    *,
    intercode: bool,
    rounds: int,
    noise_model: NoiseModel | None,
    data_init: str | tuple[str, ...] | list[str] | None,
) -> tuple[stim.Circuit, CSSCode]:
    """Build the measurement circuit from the bridge's two augmented gadgets."""
    # The bridge includes all ancillas added during boosting and bridge construction.
    g_l, g_r = bridge.g_l_aug, bridge.g_r_aug
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}.")
    joint_code = _stitch_intercode(bridge) if intercode else _stitch_intracode(bridge)
    input_dimension = g_l.code.dimension + (g_r.code.dimension if intercode else 0)
    _validate_logical_loss(
        joint_code,
        input_dimension=input_dimension,
        expected_logical_loss=1,
        operation="build_interblock_ppm_circuit" if intercode else "build_intrablock_ppm_circuit",
    )

    # Match the data order of the stitched code.  Shared qubits cancel in the product.
    if intercode:
        data_code = CSSCode.stack([g_l.code, g_r.code], inherit_logicals=False)
        product = np.concatenate([g_l.x, g_r.x])
    else:
        data_code = g_l.code
        product = g_l.x ^ g_r.x
    _validate_measured_span(joint_code, data_code, product, bridge.basis)
    qubit_ids = QubitIDs.from_code(joint_code)

    # The data block or blocks precede both gadgets' ancillas and the bridge.
    n_l = g_l.code.num_qudits
    n_r = g_r.code.num_qudits if intercode else 0
    k_l = g_l.incidence.shape[0]
    k_r = g_r.incidence.shape[0]
    w = bridge.width

    # Only disjoint blocks need an offset for the right gadget's support.
    data_ids = qubit_ids.data[: n_l + n_r]
    offset = n_l if intercode else 0
    support_combined = g_l.support + tuple(offset + i for i in g_r.support)
    meas_check_ids = _measurement_check_ids(
        joint_code, data_code, bridge.basis, product, support_combined, qubit_ids
    )
    ancilla_ids = qubit_ids.data[n_l + n_r : n_l + n_r + k_l + k_r]
    bridge_ids = qubit_ids.data[n_l + n_r + k_l + k_r :]
    assert len(bridge_ids) == w

    # Prepare the blocks, extract the joint syndrome, and measure the data.
    circuit = _surgery_qubit_coordinates(
        g_l,
        qubit_ids,
        joint=(g_r, bridge, intercode),
    )
    expanded_data_init = _expand_joint_data_init(data_init, n_l, n_r, intercode)
    resolved_data_init = _resolve_data_init(g_l, len(data_ids), expanded_data_init)
    circuit += _surgery_state_prep(
        g_l,
        data_ids,
        ancilla_ids,
        bridge_ids,
        data_init=resolved_data_init,
    )
    qec_cycle, measurement_record = _surgery_qec_cycle(
        joint_code,
        num_rounds=rounds,
        qubit_ids=qubit_ids,
        reliable_checks=_classify_reliable_round1_checks_joint(
            g_l, g_r, qubit_ids, intercode=intercode, data_init=resolved_data_init
        ),
        lane_of=_check_lane_map(g_l, qubit_ids, joint=(g_r, bridge, intercode)),
    )
    circuit += qec_cycle
    circuit += _surgery_detach_and_readout(
        g_l,
        data_ids=data_ids,
        ancilla_ids=ancilla_ids,
        bridge_ids=bridge_ids,
        measurement_record=measurement_record,
    )
    circuit += _surgery_final_detectors_joint(
        g_l,
        g_r,
        joint_code,
        bridge,
        qubit_ids,
        measurement_record=measurement_record,
        intercode=intercode,
    )

    # Record the joint readout and the diagnostic parity of the two supports.
    circuit += _surgery_observable(
        meas_check_ids=meas_check_ids,
        data_ids=data_ids,
        support_indices=support_combined,
        measurement_record=measurement_record,
    )

    if noise_model is not None:
        circuit = noise_model.noisy_circuit(circuit)
    return circuit, joint_code


def _surgery_qubit_coordinates(
    gadget: GadgetLayout,
    qubit_ids: QubitIDs,
    *,
    joint: tuple[GadgetLayout, Bridge, bool] | None = None,
) -> stim.Circuit:
    """Emit QUBIT_COORDS in surgery's 6/7-lane semantic layout.

    gadget notation: V_0 → support; κ ancillas → ancilla qubits (Q'); χ ancillas → S'_meas ancillas
    (= χ rows); G ancillas → S'_comp ancillas (= G rows).

    Lanes:
      y=0  data qubits         (qubit_ids.data holds data + κ + bridge; split across y=0/1/6)
      y=1  ancilla qubits (Q')
      y=2  data H_X ancillas   (checks_x[:m_X])
      y=3  S'_meas ancillas (= χ rows)  (basis=X: checks_x[m_X:]; basis=Z: checks_z[m_Z:])
      y=4  data H_Z ancillas   (checks_z[:m_Z])
      y=5  S'_comp ancillas (= G rows)  (basis=X: checks_z[m_Z:]; basis=Z: checks_x[m_X:])
      y=6  bridge data + bridge cycle ancillas (joint PPM only)

    In a single X measurement, lane numbers are nondecreasing in qubit ID order.  In a Z
    measurement, χ and G swap matrix slots but keep their lanes: S'_meas on 3 and S'_comp on 5.
    In a joint measurement, bridge data on lane 6 precede the check ancillas.

    `joint=None` → single PPM.  Otherwise pass (g_r, bridge, intercode).
    """
    circuit = stim.Circuit()

    # Sizes for left side (always present).
    g_l = gadget
    n_l = g_l.code.num_qudits
    m_X_l = g_l.code.matrix_x.shape[0]
    m_Z_l = g_l.code.matrix_z.shape[0]
    n_meas_l = len(g_l.support)

    # Sizes for right side, and gadget ancilla counts.  For joint PPM, the in-circuit κ and gauge
    # counts are the augmented values (the bridge may have added κ' ancillas during cellulation), so
    # use the bridge's augmented gadgets as the source of truth.
    if joint is None:
        bridge = None
        n_r = 0
        m_X_r = m_Z_r = 0
        n_meas_r = 0
        k_l, k_r = g_l.incidence.shape[0], 0
        n_gauge_l, n_gauge_r = g_l.gauge.shape[0], 0
    else:
        g_r, bridge, intercode = joint
        if intercode:
            n_r = g_r.code.num_qudits
            m_X_r = g_r.code.matrix_x.shape[0]
            m_Z_r = g_r.code.matrix_z.shape[0]
        else:  # intracode: data and data checks are shared, ancillas separate per gadget
            n_r = 0
            m_X_r = m_Z_r = 0
        n_meas_r = len(g_r.support)
        k_l, k_r = bridge.g_l_aug.incidence.shape[0], bridge.g_r_aug.incidence.shape[0]
        n_gauge_l, n_gauge_r = bridge.g_l_aug.gauge.shape[0], bridge.g_r_aug.gauge.shape[0]

    n_data_total = n_l + n_r
    w = bridge.width if bridge is not None else 0

    # y=0 data
    for i in range(n_data_total):
        circuit.append("QUBIT_COORDS", qubit_ids.data[i], (i, 0))

    # y=1 κ
    for i in range(k_l + k_r):
        circuit.append("QUBIT_COORDS", qubit_ids.data[n_data_total + i], (i, 1))

    # y=6 bridge data (joint PPM only)
    for i in range(w):
        circuit.append(
            "QUBIT_COORDS",
            qubit_ids.data[n_data_total + k_l + k_r + i],
            (i, 6),
        )

    # X-check ancillas: data H_X on y=2, then either χ on y=3 (basis=X) or G on y=5 (basis=Z).
    is_basis_x = g_l.basis is Pauli.X
    m_X_total = m_X_l + m_X_r
    n_meas_total = n_meas_l + n_meas_r
    n_gauge_total = n_gauge_l + n_gauge_r

    for i in range(m_X_total):
        circuit.append("QUBIT_COORDS", qubit_ids.checks_x[i], (i, 2))
    if is_basis_x:
        # χ rows on y=3 (within checks_x)
        for i in range(n_meas_total):
            circuit.append(
                "QUBIT_COORDS",
                qubit_ids.checks_x[m_X_total + i],
                (i, 3),
            )
    else:
        # G rows on y=5 (within checks_x for basis=Z)
        for i in range(n_gauge_total):
            circuit.append(
                "QUBIT_COORDS",
                qubit_ids.checks_x[m_X_total + i],
                (i, 5),
            )

    # Z-check ancillas: data H_Z on y=4, then either G on y=5 (basis=X) or χ on y=3 (basis=Z).
    m_Z_total = m_Z_l + m_Z_r
    for i in range(m_Z_total):
        circuit.append("QUBIT_COORDS", qubit_ids.checks_z[i], (i, 4))
    if is_basis_x:
        for i in range(n_gauge_total):
            circuit.append(
                "QUBIT_COORDS",
                qubit_ids.checks_z[m_Z_total + i],
                (i, 5),
            )
    else:
        for i in range(n_meas_total):
            circuit.append(
                "QUBIT_COORDS",
                qubit_ids.checks_z[m_Z_total + i],
                (i, 3),
            )

    # Joint PPM: bridge cycle ancillas on y=6 (sharing the row with bridge data).
    if joint is not None and w > 1:
        # The new cycle checks live at the end of checks_x (basis=Z) or checks_z (basis=X).  They're
        # (w - 1) of them.
        if is_basis_x:
            cycle_check_ids = qubit_ids.checks_z[m_Z_total + n_gauge_total :]
        else:
            cycle_check_ids = qubit_ids.checks_x[m_X_total + n_gauge_total :]
        for i, cid in enumerate(cycle_check_ids):
            circuit.append("QUBIT_COORDS", cid, (i, 6))

    return circuit


def _check_lane_map(
    gadget: GadgetLayout,
    qubit_ids: QubitIDs,
    *,
    joint: tuple[GadgetLayout, Bridge, bool] | None = None,
) -> dict[int, int]:
    """Build a {check_id: lane} map matching the lanes of the QUBIT_COORDS layout.

    Lanes for checks:
      lane=2: data H_X check ancillas (checks_x[:m_X_total])
      lane=3: χ check ancillas (basis=X: checks_x[m_X:]; basis=Z: checks_z[m_Z:])
      lane=4: data H_Z check ancillas (checks_z[:m_Z_total])
      lane=5: G check ancillas (basis=X: checks_z[m_Z:]; basis=Z: checks_x[m_X:])
      lane=6: bridge cycle check ancillas (joint PPM only).

    Detectors carry ``(round, lane, check_id)``, advanced by ``SHIFT_COORDS (1, 0, 0)`` once between
    consecutive rounds and once more before the final data readout, so the round coordinate runs 0
    through ``rounds``.  Round is coordinate 0 because that is the coordinate
    ``SlidingWindowDecoder`` reads as its time index by default, matching ``get_memory_experiment``.
    check_id is the ancilla's stim qubit id, whose QUBIT_COORDS line gives its position within the
    lane.
    """
    is_basis_x = gadget.basis is Pauli.X

    if joint is None:
        m_X_total = gadget.code.matrix_x.shape[0]
        m_Z_total = gadget.code.matrix_z.shape[0]
        n_meas_total = len(gadget.support)
        n_gauge_total = gadget.gauge.shape[0]
    else:
        g_r, bridge, intercode = joint
        m_X_total = gadget.code.matrix_x.shape[0]
        m_Z_total = gadget.code.matrix_z.shape[0]
        if intercode:
            m_X_total += g_r.code.matrix_x.shape[0]
            m_Z_total += g_r.code.matrix_z.shape[0]
        n_meas_total = len(gadget.support) + len(g_r.support)
        n_gauge_total = bridge.g_l_aug.gauge.shape[0] + bridge.g_r_aug.gauge.shape[0]

    result: dict[int, int] = {}

    # data H_X on lane=2
    for i in range(m_X_total):
        result[qubit_ids.checks_x[i]] = 2
    # data H_Z on lane=4
    for i in range(m_Z_total):
        result[qubit_ids.checks_z[i]] = 4

    if is_basis_x:
        # χ on lane=3 in checks_x[m_X:]; G on lane=5 in checks_z[m_Z:]
        for i in range(n_meas_total):
            result[qubit_ids.checks_x[m_X_total + i]] = 3
        for i in range(n_gauge_total):
            result[qubit_ids.checks_z[m_Z_total + i]] = 5
    else:
        # G on lane=5 in checks_x[m_X:]; χ on lane=3 in checks_z[m_Z:]
        for i in range(n_gauge_total):
            result[qubit_ids.checks_x[m_X_total + i]] = 5
        for i in range(n_meas_total):
            result[qubit_ids.checks_z[m_Z_total + i]] = 3

    # Joint PPM bridge cycle ancillas on lane=6.
    if joint is not None:
        if is_basis_x:
            cycle_ids = qubit_ids.checks_z[m_Z_total + n_gauge_total :]
        else:
            cycle_ids = qubit_ids.checks_x[m_X_total + n_gauge_total :]
        for cid in cycle_ids:
            result[cid] = 6

    return result


def _resolve_data_init(gadget: GadgetLayout, num_data: int, data_init: str | None) -> str:
    """Resolve and validate a data initialization to one character per physical qubit."""
    if data_init is None:
        return ("+" if gadget.basis is Pauli.X else "0") * num_data
    if len(data_init) == 1:
        data_init = data_init * num_data
    if len(data_init) != num_data:
        raise ValueError(
            f"data_init length {len(data_init)} does not match num data qubits {num_data}; "
            f"pass a length-1 string to broadcast"
        )
    invalid = sorted(set(data_init) - set("01+-"))
    if invalid:
        raise ValueError(
            f"data_init must contain only '0', '1', '+', '-'; got invalid chars {invalid}"
        )
    return data_init


def _deterministic_data_checks(
    matrix: np.ndarray,
    check_ids: tuple[int, ...],
    data_init: str,
    eigenstates: str,
) -> tuple[int, ...]:
    """Checks whose support is initialized in the check's measurement basis."""
    reliable: list[int] = []
    for row, check_id in zip(np.asarray(matrix), check_ids):
        support = np.flatnonzero(row)
        if all(data_init[int(qubit)] in eigenstates for qubit in support):
            reliable.append(check_id)
    return tuple(reliable)


def _stitch_intercode(bridge: Bridge) -> CSSCode:
    """Inter-code joint stitch with disjoint data registers.  Handles both bases."""
    g_l, g_r = bridge.g_l_aug, bridge.g_r_aug
    field = g_l.code.field

    # measured-basis abstraction: M_meas holds the new meas-basis check rows; M_comp holds the dual
    # cycle/comp-basis rows.
    if bridge.basis is Pauli.X:
        M_meas_l_src, M_comp_l_src = g_l.HX_merged, g_l.HZ_merged
        M_meas_r_src, M_comp_r_src = g_r.HX_merged, g_r.HZ_merged
        m_meas_l_data = g_l.code.matrix_x.shape[0]
        m_meas_r_data = g_r.code.matrix_x.shape[0]
        m_comp_l_data = g_l.code.matrix_z.shape[0]
        m_comp_r_data = g_r.code.matrix_z.shape[0]
    else:
        M_meas_l_src, M_comp_l_src = g_l.HZ_merged, g_l.HX_merged
        M_meas_r_src, M_comp_r_src = g_r.HZ_merged, g_r.HX_merged
        m_meas_l_data = g_l.code.matrix_z.shape[0]
        m_meas_r_data = g_r.code.matrix_z.shape[0]
        m_comp_l_data = g_l.code.matrix_x.shape[0]
        m_comp_r_data = g_r.code.matrix_x.shape[0]

    # convert the check matrices to integer arrays
    M_meas_l = np.asarray(M_meas_l_src).astype(np.int_)
    M_meas_r = np.asarray(M_meas_r_src).astype(np.int_)
    M_comp_l = np.asarray(M_comp_l_src).astype(np.int_)
    M_comp_r = np.asarray(M_comp_r_src).astype(np.int_)

    # lay out columns as left data, right data, left/right ancillas, then adapter
    n_l, n_r = g_l.code.num_qudits, g_r.code.num_qudits
    k_l, k_r = g_l.incidence.shape[0], g_r.incidence.shape[0]
    w = bridge.width
    n_merged = n_l + n_r + k_l + k_r + w
    r_l, r_r = g_l.gauge.shape[0], g_r.gauge.shape[0]

    # slice the columns of each block
    cl_data = slice(0, n_l)
    cr_data = slice(n_l, n_l + n_r)
    cl_ancilla = slice(n_l + n_r, n_l + n_r + k_l)
    cr_ancilla = slice(n_l + n_r + k_l, n_l + n_r + k_l + k_r)
    c_adapter = slice(n_l + n_r + k_l + k_r, n_merged)

    # Build M_meas: data χ-carrier rows (left & right) + χ rows + adapter Π labels.
    M_meas = np.zeros(
        (m_meas_l_data + m_meas_r_data + len(g_l.support) + len(g_r.support), n_merged),
        dtype=np.int_,
    )
    M_meas[:m_meas_l_data, cl_data] = M_meas_l[:m_meas_l_data, :n_l]
    M_meas[m_meas_l_data : m_meas_l_data + m_meas_r_data, cr_data] = M_meas_r[:m_meas_r_data, :n_r]
    meas_l_rows = M_meas_l[m_meas_l_data:, :]
    meas_r_rows = M_meas_r[m_meas_r_data:, :]
    meas_start = m_meas_l_data + m_meas_r_data
    M_meas[meas_start : meas_start + len(g_l.support), cl_data] = meas_l_rows[:, :n_l]
    M_meas[meas_start : meas_start + len(g_l.support), cl_ancilla] = meas_l_rows[:, n_l:]
    M_meas[meas_start + len(g_l.support) :, cr_data] = meas_r_rows[:, :n_r]
    M_meas[meas_start + len(g_l.support) :, cr_ancilla] = meas_r_rows[:, n_r:]
    for v_idx, lab in enumerate(bridge.label_l):
        if lab >= 0:
            M_meas[meas_start + v_idx, c_adapter.start + lab] = 1
    for v_idx, lab in enumerate(bridge.label_r):
        if lab >= 0:
            M_meas[meas_start + len(g_l.support) + v_idx, c_adapter.start + lab] = 1

    # Build M_comp: co-carrier data rows (with κ extension) + G_aug + new cycle.
    M_comp = np.zeros(
        (m_comp_l_data + m_comp_r_data + r_l + r_r + (w - 1), n_merged),
        dtype=np.int_,
    )
    M_comp[:m_comp_l_data, cl_data] = M_comp_l[:m_comp_l_data, :n_l]
    M_comp[:m_comp_l_data, cl_ancilla] = M_comp_l[:m_comp_l_data, n_l:]
    M_comp[m_comp_l_data : m_comp_l_data + m_comp_r_data, cr_data] = M_comp_r[:m_comp_r_data, :n_r]
    M_comp[m_comp_l_data : m_comp_l_data + m_comp_r_data, cr_ancilla] = M_comp_r[
        :m_comp_r_data, n_r:
    ]
    g_start = m_comp_l_data + m_comp_r_data
    M_comp[g_start : g_start + r_l, cl_ancilla] = M_comp_l[m_comp_l_data:, n_l:]
    M_comp[g_start + r_l : g_start + r_l + r_r, cr_ancilla] = M_comp_r[m_comp_r_data:, n_r:]
    cyc_start = g_start + r_l + r_r
    M_comp[cyc_start:, cl_ancilla] = bridge.T_l
    M_comp[cyc_start:, cr_ancilla] = bridge.T_r
    M_comp[cyc_start:, c_adapter] = bridge.H_R

    if bridge.basis is Pauli.X:
        return CSSCode(field(M_meas), field(M_comp), is_subsystem_code=False)
    return CSSCode(field(M_comp), field(M_meas), is_subsystem_code=False)


def _stitch_intracode(bridge: Bridge) -> CSSCode:
    """Intra-code joint stitch over one shared data register.  Handles both bases.

    Differences from _stitch_intercode:
      - Shared data check rows (count = m_meas/comp_data once, not l+r).
      - Shared data column block (n columns, not n_l + n_r).
      - χ rows from both sides write into the SAME data-column slice.
    """
    g_l, g_r = bridge.g_l_aug, bridge.g_r_aug
    same_code = (
        g_l.code.field is g_r.code.field
        and np.array_equal(g_l.code.matrix_x, g_r.code.matrix_x)
        and np.array_equal(g_l.code.matrix_z, g_r.code.matrix_z)
    )
    if not same_code:
        raise ValueError("an intra-code joint stitch requires structurally identical data codes")
    field = g_l.code.field

    if bridge.basis is Pauli.X:
        M_meas_l_src, M_comp_l_src = g_l.HX_merged, g_l.HZ_merged
        M_meas_r_src, M_comp_r_src = g_r.HX_merged, g_r.HZ_merged
        m_meas_data = g_l.code.matrix_x.shape[0]
        m_comp_data = g_l.code.matrix_z.shape[0]
    else:
        M_meas_l_src, M_comp_l_src = g_l.HZ_merged, g_l.HX_merged
        M_meas_r_src, M_comp_r_src = g_r.HZ_merged, g_r.HX_merged
        m_meas_data = g_l.code.matrix_z.shape[0]
        m_comp_data = g_l.code.matrix_x.shape[0]

    # convert the check matrices to integer arrays
    M_meas_l = np.asarray(M_meas_l_src).astype(np.int_)
    M_meas_r = np.asarray(M_meas_r_src).astype(np.int_)
    M_comp_l = np.asarray(M_comp_l_src).astype(np.int_)
    M_comp_r = np.asarray(M_comp_r_src).astype(np.int_)

    # lay out columns as shared data, left/right ancillas, then adapter
    n = g_l.code.num_qudits
    k_l, k_r = g_l.incidence.shape[0], g_r.incidence.shape[0]
    w = bridge.width
    n_merged = n + k_l + k_r + w
    r_l, r_r = g_l.gauge.shape[0], g_r.gauge.shape[0]

    # slice the columns of each block
    c_data = slice(0, n)
    cl_ancilla = slice(n, n + k_l)
    cr_ancilla = slice(n + k_l, n + k_l + k_r)
    c_adapter = slice(n + k_l + k_r, n_merged)

    # Build M_meas: shared data check rows + χ rows (both sides into shared data).
    M_meas = np.zeros(
        (m_meas_data + len(g_l.support) + len(g_r.support), n_merged),
        dtype=np.int_,
    )
    M_meas[:m_meas_data, c_data] = M_meas_l[:m_meas_data, :n]  # shared
    meas_l_rows = M_meas_l[m_meas_data:, :]
    meas_r_rows = M_meas_r[m_meas_data:, :]
    M_meas[m_meas_data : m_meas_data + len(g_l.support), c_data] = meas_l_rows[:, :n]
    M_meas[m_meas_data : m_meas_data + len(g_l.support), cl_ancilla] = meas_l_rows[:, n:]
    M_meas[m_meas_data + len(g_l.support) :, c_data] = meas_r_rows[:, :n]
    M_meas[m_meas_data + len(g_l.support) :, cr_ancilla] = meas_r_rows[:, n:]
    for v_idx, lab in enumerate(bridge.label_l):
        if lab >= 0:
            M_meas[m_meas_data + v_idx, c_adapter.start + lab] = 1
    for v_idx, lab in enumerate(bridge.label_r):
        if lab >= 0:
            M_meas[m_meas_data + len(g_l.support) + v_idx, c_adapter.start + lab] = 1

    # Build M_comp: shared data co-carrier rows with κ extension on BOTH sides, then G_l, G_r, then
    # new cycle.
    M_comp = np.zeros(
        (m_comp_data + r_l + r_r + (w - 1), n_merged),
        dtype=np.int_,
    )
    M_comp[:m_comp_data, c_data] = M_comp_l[:m_comp_data, :n]
    M_comp[:m_comp_data, cl_ancilla] = M_comp_l[:m_comp_data, n:]
    M_comp[:m_comp_data, cr_ancilla] = M_comp_r[:m_comp_data, n:]
    M_comp[m_comp_data : m_comp_data + r_l, cl_ancilla] = M_comp_l[m_comp_data:, n:]
    M_comp[m_comp_data + r_l : m_comp_data + r_l + r_r, cr_ancilla] = M_comp_r[m_comp_data:, n:]
    cyc_start = m_comp_data + r_l + r_r
    M_comp[cyc_start:, cl_ancilla] = bridge.T_l
    M_comp[cyc_start:, cr_ancilla] = bridge.T_r
    M_comp[cyc_start:, c_adapter] = bridge.H_R

    if bridge.basis is Pauli.X:
        return CSSCode(field(M_meas), field(M_comp), is_subsystem_code=False)
    return CSSCode(field(M_comp), field(M_meas), is_subsystem_code=False)


def _expand_joint_data_init(
    data_init: str | tuple[str, ...] | list[str] | None,
    n_l: int,
    n_r: int,
    intercode: bool,
) -> str | None:
    """Expand a pair of block initializations into one string, or return a string or None as is.

    A tuple or list gives one physical initialization string per block, with one character for
    the whole block or one per qubit.  This form requires disjoint data blocks.
    """
    # Pass a string or None through.
    if data_init is None or isinstance(data_init, str):
        return data_init

    # Check that a tuple or list holds one string per code, and that the PPM is inter-code.
    if not isinstance(data_init, (tuple, list)):
        raise TypeError(
            f"data_init must be str, tuple, list, or None; got {type(data_init).__name__}"
        )
    if not intercode:
        raise ValueError(
            "tuple/list data_init only valid for intercode joint PPM; "
            "intracode joint has a single data set, pass a plain string instead"
        )
    if len(data_init) != 2:
        raise ValueError(
            f"data_init tuple must have 2 entries (one per code), got {len(data_init)}"
        )
    spec_l, spec_r = data_init
    if not isinstance(spec_l, str) or not isinstance(spec_r, str):
        raise TypeError(
            f"data_init tuple entries must be str, got "
            f"({type(spec_l).__name__}, {type(spec_r).__name__})"
        )

    # Broadcast an entry of length 1, and check that each entry has one letter per data qubit.
    if len(spec_l) == 1:
        spec_l = spec_l * n_l
    if len(spec_r) == 1:
        spec_r = spec_r * n_r
    if len(spec_l) != n_l:
        raise ValueError(f"data_init[0] length {len(spec_l)} does not match c_l data count {n_l}")
    if len(spec_r) != n_r:
        raise ValueError(f"data_init[1] length {len(spec_r)} does not match c_r data count {n_r}")
    return spec_l + spec_r


def _classify_reliable_round1_checks_joint(
    g_l: GadgetLayout,
    g_r: GadgetLayout,
    qubit_ids: QubitIDs,
    *,
    intercode: bool,
    data_init: str,
) -> tuple[int, ...]:
    """Joint checks with deterministic round-1 syndrome for the requested data initialization."""
    m_X_l = g_l.code.matrix_x.shape[0]
    m_X_r = g_r.code.matrix_x.shape[0] if intercode else 0
    m_Z_l = g_l.code.matrix_z.shape[0]
    m_Z_r = g_r.code.matrix_z.shape[0] if intercode else 0
    n_l = g_l.code.num_qudits
    init_l = data_init[:n_l]
    if intercode:
        init_r = data_init[n_l:]
        reliable_data_x = _deterministic_data_checks(
            np.asarray(g_l.code.matrix_x),
            tuple(qubit_ids.checks_x[:m_X_l]),
            init_l,
            "+-",
        ) + _deterministic_data_checks(
            np.asarray(g_r.code.matrix_x),
            tuple(qubit_ids.checks_x[m_X_l : m_X_l + m_X_r]),
            init_r,
            "+-",
        )
        reliable_data_z = _deterministic_data_checks(
            np.asarray(g_l.code.matrix_z),
            tuple(qubit_ids.checks_z[:m_Z_l]),
            init_l,
            "01",
        ) + _deterministic_data_checks(
            np.asarray(g_r.code.matrix_z),
            tuple(qubit_ids.checks_z[m_Z_l : m_Z_l + m_Z_r]),
            init_r,
            "01",
        )
    else:
        reliable_data_x = _deterministic_data_checks(
            np.asarray(g_l.code.matrix_x),
            tuple(qubit_ids.checks_x[:m_X_l]),
            init_l,
            "+-",
        )
        reliable_data_z = _deterministic_data_checks(
            np.asarray(g_l.code.matrix_z),
            tuple(qubit_ids.checks_z[:m_Z_l]),
            init_l,
            "01",
        )
    if g_l.basis is Pauli.X:
        reliable_x = reliable_data_x
        reliable_z = reliable_data_z + tuple(qubit_ids.checks_z[m_Z_l + m_Z_r :])
    else:
        reliable_x = reliable_data_x + tuple(qubit_ids.checks_x[m_X_l + m_X_r :])
        reliable_z = reliable_data_z
    return tuple(reliable_x) + tuple(reliable_z)


def _surgery_final_detectors_joint(
    g_l: GadgetLayout,
    g_r: GadgetLayout,
    joint_code: CSSCode,
    bridge: Bridge,
    qubit_ids: QubitIDs,
    *,
    measurement_record: MeasurementRecord,
    intercode: bool,
) -> stim.Circuit:
    """Joint-code variant of _surgery_final_detectors.

    The final measurements determine the data checks in the measured basis and the gauge and
    cycle checks in the complementary basis, regardless of the initial state.
    """
    m_X_l = g_l.code.matrix_x.shape[0]
    m_X_r = g_r.code.matrix_x.shape[0] if intercode else 0
    m_Z_l = g_l.code.matrix_z.shape[0]
    m_Z_r = g_r.code.matrix_z.shape[0] if intercode else 0
    HX = np.asarray(joint_code.matrix_x).astype(np.uint8)
    HZ = np.asarray(joint_code.matrix_z).astype(np.uint8)

    circuit = stim.Circuit()
    lane_of = _check_lane_map(
        g_l,
        qubit_ids,
        joint=(g_r, bridge, intercode),
    )

    def _emit_detector(stab_row: np.ndarray, check_id: int) -> None:
        supp = np.where(stab_row)[0]
        targets = [measurement_record.get_target_rec(qubit_ids.data[q]) for q in supp]
        targets.append(measurement_record.get_target_rec(check_id, -1))
        circuit.append("DETECTOR", targets, (0, lane_of[check_id], check_id))

    if g_l.basis is Pauli.X:
        for kk in range(m_X_l + m_X_r):
            _emit_detector(HX[kk], qubit_ids.checks_x[kk])
        for kk in range(m_Z_l + m_Z_r, HZ.shape[0]):
            _emit_detector(HZ[kk], qubit_ids.checks_z[kk])
    else:
        for kk in range(m_Z_l + m_Z_r):
            _emit_detector(HZ[kk], qubit_ids.checks_z[kk])
        for kk in range(m_X_l + m_X_r, HX.shape[0]):
            _emit_detector(HX[kk], qubit_ids.checks_x[kk])

    return circuit


def _classify_reliable_round1_checks(
    gadget: GadgetLayout,
    qubit_ids: QubitIDs,
    data_init: str,
) -> tuple[int, ...]:
    """Check ancillas with deterministic round-1 syndrome given surgery init state."""
    m_X, m_Z = gadget.code.matrix_x.shape[0], gadget.code.matrix_z.shape[0]
    reliable_data_x = _deterministic_data_checks(
        np.asarray(gadget.code.matrix_x),
        tuple(qubit_ids.checks_x[:m_X]),
        data_init,
        "+-",
    )
    reliable_data_z = _deterministic_data_checks(
        np.asarray(gadget.code.matrix_z),
        tuple(qubit_ids.checks_z[:m_Z]),
        data_init,
        "01",
    )
    if gadget.basis is Pauli.X:
        reliable_x = reliable_data_x
        reliable_z = reliable_data_z + tuple(qubit_ids.checks_z[m_Z:])
    else:
        reliable_x = reliable_data_x + tuple(qubit_ids.checks_x[m_X:])
        reliable_z = reliable_data_z

    return tuple(reliable_x) + tuple(reliable_z)


def _surgery_state_prep(
    gadget: GadgetLayout,
    data_ids: tuple[int, ...],
    ancilla_ids: tuple[int, ...],
    bridge_ids: tuple[int, ...] = (),
    *,
    data_init: str | None = None,
) -> stim.Circuit:
    """Init data/ancilla/bridge qubits at the start of a surgery PPM circuit.

    Default (``data_init=None``):
      basis=X → data |+⟩ (RX), ancilla + bridge |0⟩ (R)
      basis=Z → data |0⟩ (R),  ancilla + bridge |+⟩ (RX)

    Optional ``data_init`` overrides per-data-qubit initial state.  Each character selects a state
    for the data qubit at the same position:

      "0" → |0⟩  (R)
      "1" → |1⟩  (R + post-init X)
      "+" → |+⟩  (RX)
      "-" → |-⟩  (RX + post-init Z)

    A length-1 string broadcasts to all data qubits; otherwise length must equal ``len(data_ids)``.
    ancilla + bridge init is independent of ``data_init`` and always follows the protocol default
    (basis-complement +1 eigenstate).
    """
    per_qubit = _resolve_data_init(gadget, len(data_ids), data_init)

    r_data: list[int] = []
    rx_data: list[int] = []
    x_after: list[int] = []
    z_after: list[int] = []
    for q, c in zip(data_ids, per_qubit):
        if c == "0":
            r_data.append(q)
        elif c == "1":
            r_data.append(q)
            x_after.append(q)
        elif c == "+":
            rx_data.append(q)
        else:  # "-"
            rx_data.append(q)
            z_after.append(q)

    circuit = stim.Circuit()
    if r_data:
        circuit.append("R", r_data)
    if rx_data:
        circuit.append("RX", rx_data)
    if x_after:
        circuit.append("X", x_after)
    if z_after:
        circuit.append("Z", z_after)

    anc_ids = list(ancilla_ids) + (list(bridge_ids) if bridge_ids else [])
    if anc_ids:
        anc_init = "R" if gadget.basis is Pauli.X else "RX"
        circuit.append(anc_init, anc_ids)

    return circuit


def _surgery_qec_cycle(
    merged_code: CSSCode,
    *,
    num_rounds: int,
    qubit_ids: QubitIDs,
    reliable_checks: tuple[int, ...],
    lane_of: dict[int, int],
) -> tuple[stim.Circuit, MeasurementRecord]:
    """Build the syndrome-extraction rounds and record their measurements."""
    one_round, round_measurement_record = EdgeColoring().get_circuit(merged_code, qubit_ids)
    all_check_ids = qubit_ids.check

    # In the first round, only checks determined by the initial state have detectors.
    reliable = set(reliable_checks)
    circuit = one_round.copy()
    measurement_record = MeasurementRecord()
    measurement_record.append(round_measurement_record)
    for check_id in all_check_ids:
        if check_id in reliable:
            circuit.append(
                "DETECTOR",
                [measurement_record.get_target_rec(check_id)],
                (0, lane_of[check_id], check_id),
            )

    # Each later round compares every check with its previous measurement.
    if num_rounds > 1:
        repeat_circuit = one_round.copy()
        measurement_record.append(round_measurement_record)
        repeat_circuit.append("SHIFT_COORDS", [], (1, 0, 0))
        for check_id in all_check_ids:
            repeat_circuit.append(
                "DETECTOR",
                [
                    measurement_record.get_target_rec(check_id, -1),
                    measurement_record.get_target_rec(check_id, -2),
                ],
                (0, lane_of[check_id], check_id),
            )
        circuit.append(stim.CircuitRepeatBlock(num_rounds - 1, repeat_circuit))
        measurement_record.append(round_measurement_record, repeat=num_rounds - 2)

    return circuit, measurement_record


def _surgery_observable(
    *,
    meas_check_ids: tuple[int, ...],
    data_ids: tuple[int, ...],
    support_indices: tuple[int, ...],
    measurement_record: MeasurementRecord,
) -> stim.Circuit:
    """Emit two OBSERVABLE_INCLUDE entries (obs0, obs1) for the surgery PPM.

    obs0 — physical readout of the logical Pauli.  The merged stabilizer group satisfies the
        single-round identity Z̄ = ∏_{v ∈ support} A_v (Webster, Smith, Cohen arXiv:2511.15989
        §II A, gadget Eqs. (1)-(4)).  We point ``OBSERVABLE_INCLUDE`` at the **last** QEC round's
        meas-check (S'_meas) outcomes — their XOR is the eigenvalue bit of Z̄ (or X̄ for basis=X).
        Detectors carry the FT load via round-to-round consistency.  Reading at the final round
        should be decoding-equivalent to Cain et al.'s first-cycle readout (arXiv:2603.28627 App. D)
        because the interface detectors telescope, so the observable's fault distance should be
        unchanged (argued, not covered by a fault-distance test).

    obs1 — Direct stim measurement of the data qubits on ``support``.  NOT a physical protocol —
        destructively projects the data — but a useful noiseless cross-check: in any noiseless shot
        ``obs0 == obs1``.

    For LER sweeps and any noisy run, keep ONLY obs0 via
    ``keep_only_observable(circuit, keep_idx=0)``.
    """
    # Precondition: every meas-check ancilla must have been measured during the QEC cycle.
    # Detach/readout only touches data + κ + bridge, never the meas-check ancillas, so
    # ``get_target_rec(cid)`` (default -1) is guaranteed to resolve to the last QEC round.  Fail
    # loudly if a future refactor breaks this.
    for cid in meas_check_ids:
        assert measurement_record[cid], (
            f"meas-check {cid} has no measurement record; "
            f"_surgery_observable expects the QEC cycle to have run first."
        )
    circuit = stim.Circuit()
    meas_targets = [measurement_record.get_target_rec(cid) for cid in meas_check_ids]
    circuit.append("OBSERVABLE_INCLUDE", meas_targets, 0)
    data_targets = [measurement_record.get_target_rec(data_ids[i]) for i in support_indices]
    circuit.append("OBSERVABLE_INCLUDE", data_targets, 1)
    return circuit


def _surgery_final_detectors(
    gadget: GadgetLayout,
    merged_code: CSSCode,
    qubit_ids: QubitIDs,
    *,
    measurement_record: MeasurementRecord,
) -> stim.Circuit:
    """Emit DETECTORs for reliable stabs inferable from final readouts.

    For basis=X: data H_X (from Mx data) + G (from Mz κ).  For basis=Z: data H_Z (from Mz data) + G
    (from Mx κ).  Each DETECTOR XORs ⊕(final M-record on stab support) ⊕ last-round syndrome.
    """
    m_X = gadget.code.matrix_x.shape[0]
    m_Z = gadget.code.matrix_z.shape[0]
    HX = np.asarray(merged_code.matrix_x).astype(np.uint8)
    HZ = np.asarray(merged_code.matrix_z).astype(np.uint8)

    circuit = stim.Circuit()
    lane_of = _check_lane_map(gadget, qubit_ids)

    def _emit_detector(stab_row: np.ndarray, check_id: int) -> None:
        supp = np.where(stab_row)[0]
        targets = [measurement_record.get_target_rec(qubit_ids.data[q]) for q in supp]
        targets.append(measurement_record.get_target_rec(check_id, -1))
        circuit.append("DETECTOR", targets, (0, lane_of[check_id], check_id))

    if gadget.basis is Pauli.X:
        for kk in range(m_X):
            _emit_detector(HX[kk], qubit_ids.checks_x[kk])
        for kk in range(m_Z, HZ.shape[0]):
            _emit_detector(HZ[kk], qubit_ids.checks_z[kk])
    else:  # Pauli.Z (symmetric: chi in HZ, G in HX)
        for kk in range(m_Z):
            _emit_detector(HZ[kk], qubit_ids.checks_z[kk])
        for kk in range(m_X, HX.shape[0]):
            _emit_detector(HX[kk], qubit_ids.checks_x[kk])

    return circuit


def _surgery_detach_and_readout(
    gadget: GadgetLayout,
    *,
    data_ids: tuple[int, ...],
    ancilla_ids: tuple[int, ...],
    bridge_ids: tuple[int, ...],
    measurement_record: MeasurementRecord,
) -> stim.Circuit:
    """Cain App. B.1 step 3 + final data measure.  Mκ then SHIFT_COORDS then Mdata."""
    circuit = stim.Circuit()
    detach_qubits = list(ancilla_ids) + list(bridge_ids)
    ancilla_op = "M" if gadget.basis is Pauli.X else "MX"
    data_op = "MX" if gadget.basis is Pauli.X else "M"
    circuit.append(ancilla_op, detach_qubits)
    measurement_record.append({q: i for i, q in enumerate(detach_qubits)})
    circuit.append("SHIFT_COORDS", [], (1, 0, 0))
    circuit.append(data_op, list(data_ids))
    measurement_record.append({q: i for i, q in enumerate(data_ids)})
    return circuit


if not TYPE_CHECKING:  # DEPRECATED: see qldpc._deprecations

    def __getattr__(name: str) -> object:
        return _deprecations.get_deprecated_attribute(__name__, name)
