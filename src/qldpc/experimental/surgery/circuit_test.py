# SPDX-License-Identifier: Apache-2.0

"""Tests for src/qldpc/experimental/surgery/circuit.py (single + joint PPM)."""

from __future__ import annotations

import collections

import numpy as np
import pytest
import stim

from qldpc import codes
from qldpc.objects import Pauli, PauliXZ

from .conftest import (
    _webster_x_bar_operator,
    build_generalised_bicycle_code,
    load_webster_seed_set,
)


def test_single_ppm_uses_stored_merged_checks_as_source_of_truth() -> None:
    """Public merged-check fields cannot be silently replaced by reconstructed matrices."""
    import dataclasses

    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    logical = np.asarray(code.get_logical_ops(Pauli.X)[0], dtype=np.uint8)
    gadget = build_gadget(code, logical, basis=Pauli.X)
    modified = dataclasses.replace(gadget, HX_merged=gadget.HX_merged[:-1])

    with pytest.raises(ValueError, match=r"logical loss 0"):
        build_single_ppm_circuit(modified, rounds=1)


def test_single_ppm_rejects_a_different_logical_at_the_same_rank() -> None:
    """The stored checks can measure the wrong logical without changing the dimension."""
    import dataclasses

    from qldpc.experimental.surgery import build_gadget, build_single_ppm_circuit

    code = codes.TrivialCode(2)
    first, second = (
        build_gadget(code, logical, basis=Pauli.X) for logical in code.get_logical_ops(Pauli.X)
    )
    wrong = dataclasses.replace(first, HX_merged=second.HX_merged, HZ_merged=second.HZ_merged)
    with pytest.raises(ValueError):
        build_single_ppm_circuit(wrong, rounds=1)


def test_readout_support_must_match_the_requested_operator() -> None:
    """An edited support cannot silently change the diagnostic or refer to another register."""
    from qldpc.circuits.bookkeeping import QubitIDs
    from qldpc.experimental.surgery.circuit import _measurement_check_ids

    data = codes.TrivialCode(2)
    merged = codes.CSSCode([[1, 0]], np.zeros((0, 2), dtype=int))
    ids = QubitIDs.from_code(merged)
    for support in [(1,), (-2,), (2,)]:
        with pytest.raises(ValueError):
            _measurement_check_ids(merged, data, Pauli.X, np.array([1, 0]), support, ids)


def test_boolean_support_does_not_mask_the_whole_register() -> None:
    """Three references to qubit 1 do not read the product on qubits 0, 1, and 2."""
    import dataclasses

    from qldpc.experimental.surgery import build_gadget, build_single_ppm_circuit

    code = codes.CSSCode(np.zeros((0, 3), dtype=int), [[1, 1, 0], [0, 1, 1]])
    gadget = build_gadget(code, np.ones(3, dtype=int), basis=Pauli.X)
    with pytest.raises(ValueError, match="readout"):
        build_single_ppm_circuit(dataclasses.replace(gadget, support=(True, True, True)), rounds=1)


def test_single_ppm_rejects_a_different_physical_representative() -> None:
    """Multiplying the readout by a stabilizer changes the physical but not the logical Pauli."""
    import dataclasses

    from qldpc.experimental.surgery import build_gadget, build_single_ppm_circuit

    code = codes.CSSCode([[1, 1]], np.zeros((0, 2), dtype=int))
    gadget = build_gadget(code, np.array([1, 0]), basis=Pauli.X)
    checks = gadget.HX_merged.copy()
    checks[1] ^= checks[0]
    with pytest.raises(ValueError, match="readout"):
        build_single_ppm_circuit(dataclasses.replace(gadget, HX_merged=checks), rounds=1)


def test_single_ppm_rejects_a_readout_with_uncanceled_ancilla() -> None:
    """Changing generators preserves the span but can change the product used for readout."""
    import dataclasses

    from qldpc.experimental.surgery import build_gadget, build_single_ppm_circuit

    code = codes.CSSCode(np.zeros((0, 2), dtype=int), [[1, 1]])
    gadget = build_gadget(code, np.array([1, 1]), basis=Pauli.X)
    checks = gadget.HX_merged.copy()
    checks[0] ^= checks[1]
    with pytest.raises(ValueError, match="readout"):
        build_single_ppm_circuit(dataclasses.replace(gadget, HX_merged=checks), rounds=1)


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_joint_ppm_rejects_an_unrequested_factor(basis: PauliXZ) -> None:
    """Both merges lose one logical qubit, but only the second measures the requested product."""
    from qldpc.experimental.surgery import build_bridge, build_gadget, build_intrablock_ppm_circuit

    pairs = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    empty = np.zeros((0, 4), dtype=int)
    code = codes.CSSCode(empty, pairs) if basis is Pauli.X else codes.CSSCode(pairs, empty)

    # Bridging only the first pair leaves the second pair measured on its own, although
    # multiplying the two identical four-qubit operators requests the identity.
    both = build_gadget(code, pairs[0] ^ pairs[1], basis=basis)
    bridge = build_bridge(both, both, port_subset_l=(0, 1), port_subset_r=(0, 1))
    with pytest.raises(ValueError):
        build_intrablock_ppm_circuit(bridge, rounds=1)

    # Cancel only the first pair so that the second pair is the requested measurement.
    left = build_gadget(code, pairs[0], basis=basis)
    bridge = build_bridge(both, left, port_subset_l=(0, 1), port_subset_r=(0, 1))
    _, merged = build_intrablock_ppm_circuit(bridge, rounds=1)
    assert merged.dimension == 1


def test_intrablock_requires_matching_check_and_qubit_order() -> None:
    """Changing the order of either set of checks or of the data qubits is incompatible."""
    from qldpc.experimental.surgery import build_bridge, build_gadget, build_intrablock_ppm_circuit

    code = codes.SteaneCode()
    left = build_gadget(code, code.get_logical_ops(Pauli.X)[0], basis=Pauli.X)
    hx, hz = code.matrix_x, code.matrix_z
    for other in (
        codes.CSSCode(hx[::-1], hz),
        codes.CSSCode(hx, hz[::-1]),
        codes.CSSCode(hx[:, ::-1], hz[:, ::-1]),
    ):
        right = build_gadget(other, other.get_logical_ops(Pauli.X)[0], basis=Pauli.X)
        with pytest.raises(ValueError, match="structurally identical"):
            build_intrablock_ppm_circuit(build_bridge(left, right), rounds=1)


def test_single_ppm_rejects_a_reducible_logical_until_boosted() -> None:
    """A circuit cannot silently fix both factors of a requested logical product."""
    from qldpc.experimental.surgery import boost_gadget
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    left, right = codes.SteaneCode(), codes.SteaneCode()
    code = codes.CSSCode.stack([left, right])
    logical_product = np.concatenate(
        [
            np.asarray(left.get_logical_ops(Pauli.X)[0]).astype(np.uint8),
            np.asarray(right.get_logical_ops(Pauli.X)[0]).astype(np.uint8),
        ]
    )
    bare = build_gadget(code, logical_product, basis=Pauli.X)
    with pytest.raises(ValueError, match=r"logical loss 2"):
        build_single_ppm_circuit(bare, rounds=1)

    boosted = boost_gadget(bare, method="combinatorial", target=1.0, seed=0)
    assert isinstance(build_single_ppm_circuit(boosted, rounds=1), stim.Circuit)


def test_single_ppm_accepts_a_logical_times_a_stabilizer() -> None:
    """Equivalent representatives do not trigger the reducible-logical guard."""
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    logical = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    stabilizer = np.asarray(code.matrix_x[0]).astype(np.uint8)
    gadget = build_gadget(code, logical ^ stabilizer, basis=Pauli.X)
    assert isinstance(build_single_ppm_circuit(gadget, rounds=1), stim.Circuit)


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_build_single_ppm_circuit_noiseless_no_detector_fires(basis: PauliXZ) -> None:
    """Without noise, no detector fires, including those of the final readout."""
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    op = code.get_logical_ops(Pauli.X)[0] if basis is Pauli.X else code.get_logical_ops(Pauli.Z)[0]
    op_arr = np.asarray(op).astype(np.uint8)
    g = build_gadget(code, op_arr, basis=basis)
    circuit = build_single_ppm_circuit(g, rounds=3, noise_model=None)
    sampler = circuit.compile_detector_sampler()
    dets, _ = sampler.sample(shots=64, separate_observables=True)
    assert not dets.any(), (
        f"basis={basis}: {dets.sum()} detector fires noiselessly across {dets.shape[0]} shots"
    )


@pytest.mark.parametrize("layout", ["single", "joint"])
def test_ppm_logical_error_rate_grows_with_p(layout: str) -> None:
    """Circuit noise flips the decoded PPM outcome far more often at p=3e-2 than at p=1e-3.

    Each cutoff asserted below lies between the logical error rates of a one-round Steane X̄ or X̄X̄
    measurement at p=1e-3 and at p=3e-2, several standard errors from each at 500 shots.
    """
    from qldpc import decoders
    from qldpc.circuits import DepolarizingNoiseModel
    from qldpc.experimental.surgery import build_bridge, build_gadget
    from qldpc.experimental.surgery.circuit import (
        build_interblock_ppm_circuit,
        build_single_ppm_circuit,
    )

    code = codes.SteaneCode()
    logical = np.asarray(code.get_logical_ops(Pauli.X)[0], dtype=np.uint8)
    g_l = build_gadget(code, logical, basis=Pauli.X)
    g_r = build_gadget(codes.SteaneCode(), logical, basis=Pauli.X)
    bridge = build_bridge(g_l, g_r)

    raw_rates, decoded_rates = [], []
    for p in (1e-3, 3e-2):
        noise_model = DepolarizingNoiseModel(p)
        if layout == "single":
            circuit = build_single_ppm_circuit(g_l, rounds=1, noise_model=noise_model)
        else:
            circuit, _ = build_interblock_ppm_circuit(bridge, rounds=1, noise_model=noise_model)
        sampler = circuit.compile_detector_sampler(seed=0)
        detectors, observables = sampler.sample(500, separate_observables=True)
        decoder = decoders.bp_osd().build_observable_decoder(circuit.detector_error_model())
        assert isinstance(decoder, decoders.BatchObservableDecoder)
        predictions = np.asarray(decoder.decode_observables_batch(detectors))
        raw_rates.append(observables[:, 0].mean())
        decoded_rates.append((predictions[:, 0] != observables[:, 0]).mean())

    assert raw_rates[1] > 0.2, f"noise rarely reaches the PPM outcome: {raw_rates}"
    assert decoded_rates[0] < 0.1, f"decoded rates: {decoded_rates}"
    assert decoded_rates[1] > 0.2, f"decoded rates: {decoded_rates}"


def test_single_ppm_decoding_corrects_errors() -> None:
    """With repeated rounds, decoding lowers the logical error rate of a single PPM.

    For a Steane X̄ measurement with three rounds at p=1e-3, the cutoff asserted below lies between
    the undecoded and decoded logical error rates, several standard errors from each at 2000 shots.
    """
    from qldpc import decoders
    from qldpc.circuits import DepolarizingNoiseModel
    from qldpc.experimental.surgery import build_gadget
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit

    # Sample a noisy X̄ measurement of the Steane code.
    code = codes.SteaneCode()
    logical = np.asarray(code.get_logical_ops(Pauli.X)[0], dtype=np.uint8)
    gadget = build_gadget(code, logical, basis=Pauli.X)
    circuit = build_single_ppm_circuit(gadget, rounds=3, noise_model=DepolarizingNoiseModel(1e-3))
    sampler = circuit.compile_detector_sampler(seed=0)
    detectors, observables = sampler.sample(2000, separate_observables=True)

    # Compare the logical error rates with and without decoding.
    decoder = decoders.bp_osd().build_observable_decoder(circuit.detector_error_model())
    assert isinstance(decoder, decoders.BatchObservableDecoder)
    predictions = np.asarray(decoder.decode_observables_batch(detectors))
    raw_rate = observables[:, 0].mean()
    decoded_rate = (predictions[:, 0] != observables[:, 0]).mean()
    assert decoded_rate < 0.015 < raw_rate, f"raw={raw_rate}, decoded={decoded_rate}"


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_stitch_intercode_both_bases_commute_and_singletons_excluded(basis: PauliXZ) -> None:
    """Inter-code Steane × Steane: commuting checks, k_l + k_r - 1, and only the joint fixed."""
    import galois

    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import _stitch_intercode
    from qldpc.experimental.surgery.gadget import build_gadget

    # Stitch two Steane codes along the same logical.
    GF2 = galois.GF2
    code = codes.SteaneCode()
    if basis is Pauli.X:
        x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    else:
        x = np.asarray(code.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g_l = build_gadget(code, x, basis=basis)
    g_r = build_gadget(codes.SteaneCode(), x, basis=basis)
    bridge = build_bridge(g_l, g_r)
    merged = _stitch_intercode(bridge)

    # The merged checks commute, and the merged code has dimension k_l + k_r - 1.
    HX = np.asarray(merged.matrix_x).astype(np.int_)
    HZ = np.asarray(merged.matrix_z).astype(np.int_)
    product = (HX @ HZ.T) % 2
    assert np.array_equal(product, np.zeros_like(product))
    assert merged.dimension == 2 * code.dimension - 1

    # The joint stabilizer (x_l, x_r, 0, ...) is in the rowspan of the check matrix that contains it
    # (HX for basis=X, HZ for Z), whereas the singletons (x_l, 0, ...) and (0, x_r, ...) are not.
    H_joint = HX if basis is Pauli.X else HZ
    n_l = code.num_qudits
    base_rank = np.linalg.matrix_rank(GF2(H_joint.tolist()))
    joint = np.zeros(H_joint.shape[1], dtype=np.int_)
    joint[: 2 * n_l] = np.concatenate([x, x])
    augmented = np.vstack([H_joint, joint.reshape(1, -1)])
    assert np.linalg.matrix_rank(GF2(augmented.tolist())) == base_rank
    for which in ("left", "right"):
        single = np.zeros(H_joint.shape[1], dtype=np.int_)
        if which == "left":
            single[:n_l] = x
        else:
            single[n_l : 2 * n_l] = x
        augmented = np.vstack([H_joint, single.reshape(1, -1)])
        assert np.linalg.matrix_rank(GF2(augmented.tolist())) == base_rank + 1, which


def test_joint_ppm_of_different_codes() -> None:
    """Inter-code Webster GB code 0 × Steane joint PPM has dimension k_l + k_r - 1 = 10.

    The other inter-code tests join two copies of one code, so they cannot tell the left code's
    sizes from the right code's.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    data = load_webster_seed_set(0)
    webster = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    z_webster = _webster_x_bar_operator(data, "Z_bar_1", pauli_type="Z")
    steane = codes.SteaneCode()
    z_steane = np.asarray(steane.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g_l = build_gadget(webster, z_webster, basis=Pauli.Z)
    g_r = build_gadget(steane, z_steane, basis=Pauli.Z)
    _, joint_code = build_interblock_ppm_circuit(build_bridge(g_l, g_r), rounds=1)
    assert joint_code.dimension == webster.dimension + steane.dimension - 1


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_stitch_intracode_both_bases_commute(basis: PauliXZ) -> None:
    """Intra-code commutation for both bases.  Use a Webster code with 2 distinct logicals.

    Steane intra-code (k=1) yields the degenerate joint X̄·X̄ = I case.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import _stitch_intracode
    from qldpc.experimental.surgery.gadget import (
        build_gadget,
    )

    # Stitch a Webster code along two distinct logicals.
    data = load_webster_seed_set(0)
    code = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    if basis is Pauli.X:
        x1 = _webster_x_bar_operator(data, "X_bar_1")
        x2 = _webster_x_bar_operator(data, "X_bar_k2p1")
    else:
        from .conftest import _webster_z_bar_operator

        x1 = _webster_z_bar_operator(data, "Z_bar_1")
        x2 = _webster_z_bar_operator(data, "Z_bar_k2p1")
    g_l = build_gadget(code, x1, basis=basis)
    g_r = build_gadget(code, x2, basis=basis)
    bridge = build_bridge(g_l, g_r)
    merged = _stitch_intracode(bridge)

    # The merged checks commute, and the merged code has one logical qubit fewer.
    HX = np.asarray(merged.matrix_x).astype(np.int_)
    HZ = np.asarray(merged.matrix_z).astype(np.int_)
    product = (HX @ HZ.T) % 2
    assert np.array_equal(product, np.zeros_like(product))
    assert merged.dimension == code.dimension - 1


def test_interblock_detectors_with_one_code_object() -> None:
    """Two disjoint blocks can use the same gadget, with no detector firing noiselessly."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    gadget = build_gadget(code, x, basis=Pauli.X)
    circuit, merged = build_interblock_ppm_circuit(build_bridge(gadget, gadget), rounds=2)
    assert merged.dimension == 2 * code.dimension - 1
    sampler = circuit.compile_detector_sampler()
    dets, _ = sampler.sample(8, separate_observables=True)
    assert dets.sum() == 0


def test_joint_ppm_rejects_an_identity_product() -> None:
    """An intracode L̄·L̄ bridge fixes no logical degree of freedom."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_intrablock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    logical = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    gadget = build_gadget(code, logical, basis=Pauli.X)

    with pytest.raises(ValueError, match=r"logical loss 0"):
        build_intrablock_ppm_circuit(build_bridge(gadget, gadget), rounds=1)


@pytest.mark.parametrize("code_index", [0, 1, 2, 3])
def test_joint_xx_in_stabilizer_on_webster_intracode(code_index: int) -> None:
    """Webster BB codes 0..3 intra-code: (x_1, x_2 padded, 0...) is in rowspan(H_X^merged).

    Pins the SkipTree adapter construction across the full Webster Table I code family rather than
    just code 0.
    """
    import galois

    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import _stitch_intracode
    from qldpc.experimental.surgery.gadget import (
        build_gadget,
    )

    # Stitch a Webster code along two distinct X-logicals.
    GF2 = galois.GF2
    data = load_webster_seed_set(code_index)
    code = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    x1 = _webster_x_bar_operator(data, "X_bar_1")
    x2 = _webster_x_bar_operator(data, "X_bar_k2p1")
    g_l = build_gadget(code, x1, basis=Pauli.X)
    g_r = build_gadget(code, x2, basis=Pauli.X)
    bridge = build_bridge(g_l, g_r)
    merged = _stitch_intracode(bridge)

    # The joint operator X̄_1 X̄_2 lies in the row space of the merged H_X.
    HX = np.asarray(merged.matrix_x).astype(np.int_)
    joint = np.zeros(HX.shape[1], dtype=np.int_)
    n = code.num_qudits
    joint[:n] = (x1 + x2) % 2
    augmented = np.vstack([HX, joint.reshape(1, -1)])
    assert np.linalg.matrix_rank(GF2(HX.tolist())) == np.linalg.matrix_rank(GF2(augmented.tolist()))


def test_intrablock_noiseless_readouts() -> None:
    """Flipping either logical X eigenvalue changes both readouts of the product."""
    from qldpc.experimental.surgery import (
        build_bridge,
        build_gadget,
        build_intrablock_ppm_circuit,
        logical_state_init,
    )

    # Two copies of the same check matrices can describe one physical block.
    code = codes.ToricCode(4)
    x1, x2 = code.get_logical_ops(Pauli.X)
    g_l = build_gadget(code, x1, basis=Pauli.X)
    g_r = build_gadget(codes.ToricCode(4), x2, basis=Pauli.X)
    bridge = build_bridge(g_l, g_r)

    for data_init, expected in (
        (None, 0),
        (logical_state_init(code, "-", log_idx=0), 1),
        (logical_state_init(code, "-", log_idx=1), 1),
    ):
        circuit, merged = build_intrablock_ppm_circuit(bridge, rounds=2, data_init=data_init)
        assert merged.dimension == code.dimension - 1
        assert not circuit.compile_detector_sampler().sample(shots=8).any()
        assert (_sample_ppm_parity(circuit, shots=8) == expected).all()


def test_single_ppm_data_init_default_matches_pre_kwarg() -> None:
    """build_single_ppm_circuit(g, rounds=3) ≡ data_init='+' for basis=X."""
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    c_no_kwarg = build_single_ppm_circuit(g, rounds=3, noise_model=None)
    c_plus = build_single_ppm_circuit(g, rounds=3, noise_model=None, data_init="+")
    assert str(c_no_kwarg) == str(c_plus), "data_init='+' broadcast must match default for basis=X"


def test_single_ppm_data_init_zero_random_outcome() -> None:
    """Both readouts of X̄ on |0⟩ are random but agree on each shot."""
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    # Measure X̄ of the Steane code on logical |0⟩, without noise.
    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    circuit = build_single_ppm_circuit(g, rounds=3, noise_model=None, data_init="0")

    # The observables are random but agree, and no detector fires.
    parity = _sample_ppm_parity(circuit, shots=1000, seed=0)
    assert 0.40 < parity.mean() < 0.60
    assert not circuit.compile_detector_sampler(seed=0).sample(shots=64).any()

    # All Z data checks are deterministic on this input, even though the X readout is not.
    coords = circuit.get_detector_coordinates().values()
    assert sum(time == 0 and lane == 4 for time, lane, _ in coords) == len(code.matrix_z)

    # Stim builds no detector error model for a circuit with random observables.
    with pytest.raises(ValueError, match="non-deterministic observables"):
        circuit.detector_error_model()


def test_joint_ppm_data_init_truth_table() -> None:
    """Joint Z̄⊗Z̄ on two Steane copies: 4 |a⟩|b⟩ inits give expected parity."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    c1, c2 = codes.SteaneCode(), codes.SteaneCode()
    z1 = np.asarray(c1.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    z2 = np.asarray(c2.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g1 = build_gadget(c1, z1, basis=Pauli.Z)
    g2 = build_gadget(c2, z2, basis=Pauli.Z)
    bridge = build_bridge(g1, g2)
    n1 = c1.num_qudits
    cases = [
        ("0" * n1 + "0" * n1, 0),
        ("0" * n1 + "1" * n1, 1),
        ("1" * n1 + "0" * n1, 1),
        ("1" * n1 + "1" * n1, 0),
    ]
    for data_init, expected in cases:
        circuit, _ = build_interblock_ppm_circuit(
            bridge,
            rounds=3,
            noise_model=None,
            data_init=data_init,
        )
        assert (_sample_ppm_parity(circuit, shots=16) == expected).all(), data_init


def test_joint_ppm_data_init_superposition() -> None:
    """c1 |0⟩ × c2 |+⟩: Z̄_2 random → obs0 ~50%, obs0 ≡ obs1 every shot."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    # Measure Z̄ ⊗ Z̄ on |0⟩ of one Steane code and |+⟩ of another, without noise.
    c1, c2 = codes.SteaneCode(), codes.SteaneCode()
    z1 = np.asarray(c1.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    z2 = np.asarray(c2.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g1 = build_gadget(c1, z1, basis=Pauli.Z)
    g2 = build_gadget(c2, z2, basis=Pauli.Z)
    bridge = build_bridge(g1, g2)
    n = c1.num_qudits
    circuit, _ = build_interblock_ppm_circuit(
        bridge,
        rounds=3,
        noise_model=None,
        data_init="0" * n + "+" * n,
    )

    # No detector fires, and Stim rejects the random observables in a detector error model.
    assert not circuit.compile_detector_sampler(seed=0).sample(shots=100).any()
    with pytest.raises(ValueError, match="non-deterministic observables"):
        circuit.detector_error_model()

    # The observables are random and agree on every shot.
    parity = _sample_ppm_parity(circuit, shots=1000, seed=0)
    assert 0.40 < parity.mean() < 0.60


def test_joint_ppm_data_init_per_qubit_entry() -> None:
    """A tuple or list may mix per-qubit and broadcast specifications."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    # Bridge the Z-logicals of two Steane codes.
    c1, c2 = codes.SteaneCode(), codes.SteaneCode()
    z1 = np.asarray(c1.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    z2 = np.asarray(c2.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g1 = build_gadget(c1, z1, basis=Pauli.Z)
    g2 = build_gadget(c2, z2, basis=Pauli.Z)
    bridge = build_bridge(g1, g2)
    n = c1.num_qudits

    # Both forms match the equivalent string.
    spec_l = "0011010"
    spec_r = "+"
    c_string, _ = build_interblock_ppm_circuit(bridge, rounds=3, data_init=spec_l + spec_r * n)
    for pair in ((spec_l, spec_r), [spec_l, spec_r]):
        circuit, _ = build_interblock_ppm_circuit(bridge, rounds=3, data_init=pair)
        assert circuit == c_string


@pytest.mark.parametrize(
    "bad_init,error_substr",
    [
        (("0",), "must have 2 entries"),
        (("00", "+"), r"data_init\[0\]"),
        (("0", "++"), r"data_init\[1\]"),
        ((0, "+"), "must be str"),
    ],
)
def test_joint_ppm_data_init_tuple_validation(bad_init: object, error_substr: str) -> None:
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    c1, c2 = codes.SteaneCode(), codes.SteaneCode()
    z1 = np.asarray(c1.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    z2 = np.asarray(c2.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g1 = build_gadget(c1, z1, basis=Pauli.Z)
    g2 = build_gadget(c2, z2, basis=Pauli.Z)
    bridge = build_bridge(g1, g2)
    expected = TypeError if "must be str" in error_substr else ValueError
    with pytest.raises(expected, match=error_substr):
        build_interblock_ppm_circuit(
            bridge,
            rounds=3,
            noise_model=None,
            data_init=bad_init,  # type: ignore[arg-type]
        )


def test_joint_ppm_data_init_tuple_rejects_intracode() -> None:
    """Tuple form is invalid for intracode joint PPM (single data set)."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_intrablock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    data = load_webster_seed_set(0)
    code = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    x1 = _webster_x_bar_operator(data, "X_bar_1")
    x2 = _webster_x_bar_operator(data, "X_bar_k2p1")
    g_l = build_gadget(code, x1, basis=Pauli.X)
    g_r = build_gadget(code, x2, basis=Pauli.X)
    bridge = build_bridge(g_l, g_r)
    with pytest.raises(ValueError, match="intracode joint has a single data set"):
        build_intrablock_ppm_circuit(
            bridge,
            rounds=3,
            noise_model=None,
            data_init=("0", "0"),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad_init,error_substr",
    [
        ("00", "does not match num data qubits"),
        ("@" * 7, "invalid chars"),
    ],
)
def test_data_init_validation(bad_init: object, error_substr: str) -> None:
    """Bad data_init raises ValueError with informative message."""
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(ValueError, match=error_substr):
        build_single_ppm_circuit(
            g,
            rounds=3,
            noise_model=None,
            data_init=bad_init,  # type: ignore[arg-type]
        )


def test_qubit_coords_layout_steane() -> None:
    """Steane single-PPM circuit emits QUBIT_COORDS in 6 semantic lanes.

    - y=0: data (Steane ids 0..6);
    - y=1: κ ancillas (3);
    - y=2: data H_X ancillas (3);
    - y=3: χ ancillas (3);
    - y=4: data H_Z ancillas (3);
    - y=5: G ancilla (1).

    The lanes are ordered so that y is monotonic in qubit ID for basis=X.
    """
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    circuit = build_single_ppm_circuit(g, rounds=1, noise_model=None)

    coord_map = {
        qid: tuple(int(v) for v in coords)
        for qid, coords in circuit.get_final_qubit_coordinates().items()
    }

    expected = {
        # data qubits on y=0
        0: (0, 0),
        1: (1, 0),
        2: (2, 0),
        3: (3, 0),
        4: (4, 0),
        5: (5, 0),
        6: (6, 0),
        # κ ancillas on y=1
        7: (0, 1),
        8: (1, 1),
        9: (2, 1),
        # data H_X ancillas on y=2
        10: (0, 2),
        11: (1, 2),
        12: (2, 2),
        # χ ancillas on y=3
        13: (0, 3),
        14: (1, 3),
        15: (2, 3),
        # data H_Z ancillas on y=4
        16: (0, 4),
        17: (1, 4),
        18: (2, 4),
        # G ancilla on y=5
        19: (0, 5),
    }
    assert coord_map == expected, f"\nexpected: {expected}\ngot:      {coord_map}"


def test_gauge_row_count_must_match_the_layout() -> None:
    """Dropping or repeating a redundant check preserves rank but changes the check IDs."""
    import dataclasses

    from qldpc.experimental.surgery import (
        build_bridge,
        build_gadget,
        build_interblock_ppm_circuit,
        build_single_ppm_circuit,
    )

    code = codes.CSSCode(np.zeros((0, 2), dtype=int), [[1, 1], [1, 1]])
    gadget = build_gadget(code, np.array([1, 1]), basis=Pauli.X)
    missing = dataclasses.replace(gadget, HZ_merged=gadget.HZ_merged[:-1])
    with pytest.raises(ValueError, match="gauge"):
        build_single_ppm_circuit(missing, rounds=1)

    bridge = build_bridge(gadget, gadget)
    right = bridge.g_r_aug
    extra = dataclasses.replace(right, HZ_merged=np.vstack([right.HZ_merged, right.HZ_merged[-1]]))
    with pytest.raises(ValueError, match="gauge"):
        build_interblock_ppm_circuit(dataclasses.replace(bridge, g_r_aug=extra), rounds=1)


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_final_detectors_require_checks_in_the_readout_basis(basis: PauliXZ) -> None:
    """Changing a data or gauge generator can invalidate a detector but not the readouts."""
    import dataclasses

    from qldpc.experimental.surgery import build_gadget, build_single_ppm_circuit

    # Two copies of the same complementary check give a cycle in either basis.
    same = [[0, 0, 1]]
    other = [[1, 1, 0], [1, 1, 0]]
    code = codes.CSSCode(same, other) if basis is Pauli.X else codes.CSSCode(other, same)
    gadget = build_gadget(code, np.array([1, 1, 0]), basis=basis)
    for pauli in (Pauli.X, Pauli.Z):
        checks = (gadget.HX_merged if pauli is Pauli.X else gadget.HZ_merged).copy()
        if pauli is basis:
            checks[0] ^= checks[len(code.get_matrix(basis))]  # Add a measurement check.
        else:
            checks[-1] ^= checks[0]  # Add an extended data check to a gauge check.
        edited = (
            dataclasses.replace(gadget, HX_merged=checks)
            if pauli is Pauli.X
            else dataclasses.replace(gadget, HZ_merged=checks)
        )
        with pytest.raises(ValueError, match="detector"):
            build_single_ppm_circuit(edited, rounds=1)


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_first_detectors_follow_the_merged_rows(basis: PauliXZ) -> None:
    """With qubits prepared in different bases, the first detector follows the reordered check."""
    import dataclasses

    from qldpc.experimental.surgery import build_gadget, build_single_ppm_circuit

    same = [[0, 0, 1, 0], [0, 0, 0, 1]]
    other = [[1, 1, 0, 0]]
    code = codes.CSSCode(same, other) if basis is Pauli.X else codes.CSSCode(other, same)
    gadget = build_gadget(code, np.array([1, 1, 0, 0]), basis=basis)
    if basis is Pauli.X:
        edited = dataclasses.replace(gadget, HX_merged=gadget.HX_merged[[1, 0, 2, 3]])
        init = "+++0"
    else:
        edited = dataclasses.replace(gadget, HZ_merged=gadget.HZ_merged[[1, 0, 2, 3]])
        init = "000+"
    circuit = build_single_ppm_circuit(edited, rounds=1, data_init=init)
    coords = circuit.get_detector_coordinates().values()
    assert sum(time == 0 for time, _, _ in coords) == 1
    circuit.detector_error_model()


def test_interblock_detectors_follow_the_stitched_rows() -> None:
    """Only the first of the four X data checks is random after reordering the left block."""
    import dataclasses

    from qldpc.circuits.bookkeeping import QubitIDs
    from qldpc.experimental.surgery import build_bridge, build_gadget, build_interblock_ppm_circuit

    code = codes.CSSCode([[0, 0, 1, 0], [0, 0, 0, 1]], [[1, 1, 0, 0]])
    gadget = build_gadget(code, np.array([1, 1, 0, 0]), basis=Pauli.X)
    bridge = build_bridge(gadget, gadget)
    left = bridge.g_l_aug
    edited = dataclasses.replace(left, HX_merged=left.HX_merged[[1, 0, 2, 3]])
    circuit, merged = build_interblock_ppm_circuit(
        dataclasses.replace(bridge, g_l_aug=edited), rounds=2, data_init=("+++0", "+")
    )
    ids = QubitIDs.from_code(merged)
    first = [q for time, _, q in circuit.get_detector_coordinates().values() if time == 0]
    assert first == [*ids.checks_x[1:4], ids.checks_z[-1]]
    circuit.detector_error_model()


def test_joint_detectors_require_a_consistent_basis() -> None:
    """Preparation, detector selection, and readout must agree about the ancilla basis."""
    import dataclasses

    from qldpc.experimental.surgery import build_bridge, build_gadget, build_interblock_ppm_circuit

    code = codes.SteaneCode()
    gadget = build_gadget(code, code.get_logical_ops(Pauli.X)[0], basis=Pauli.X)
    bridge = build_bridge(gadget, gadget)
    other = dataclasses.replace(bridge.g_l_aug, basis=Pauli.Z)
    for edited in (
        dataclasses.replace(bridge, g_l_aug=other),
        dataclasses.replace(bridge, g_r_aug=other),
        dataclasses.replace(bridge, basis=Pauli.Z),
    ):
        with pytest.raises(ValueError, match="basis"):
            build_interblock_ppm_circuit(edited, rounds=1)


def test_detector_coords_steane_round_1_reliable() -> None:
    """Steane single-PPM detector coordinates are (round, lane, check_id).

    Round 0 of a basis=X gadget has detectors for the 3 data H_X checks (lane 2) and the G check
    (lane 5).  The χ and data H_Z checks have none, since they are random on the protocol-default
    |+⟩ initialization.  The final readout re-checks the same four after one SHIFT_COORDS, so they
    reappear at round 1.

    The coordinates are:

    - coordinate 0: the round, which is the time index that the sliding-window decoders read by
      default;
    - coordinate 1: the QUBIT_COORDS lane of the check's ancilla;
    - coordinate 2: the qubit id of the check's ancilla.
    """
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    circuit = build_single_ppm_circuit(g, rounds=1, noise_model=None)

    detector_coords = {
        tuple(int(v) for v in coords) for coords in circuit.get_detector_coordinates().values()
    }
    reliable = {(2, 10), (2, 11), (2, 12), (5, 19)}
    expected = {(round_, lane, cid) for round_ in (0, 1) for lane, cid in reliable}
    assert detector_coords == expected, f"\nexpected: {expected}\ngot:      {detector_coords}"

    # Coordinate 1 really is the lane of the ancilla that coordinate 2 names.
    qubit_lane = {
        qid: int(coords[1]) for qid, coords in circuit.get_final_qubit_coordinates().items()
    }
    for _round, lane, check_id in detector_coords:
        assert qubit_lane[check_id] == lane, f"check {check_id} is on lane {qubit_lane[check_id]}"


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_joint_ppm_round_0_detectors(basis: PauliXZ) -> None:
    """A joint PPM's first round has detectors for data, gauge, and cycle checks.

    On the default product-state initialization, the deterministic checks in the first round are
    the data checks of the measured basis (lane 2 for X, lane 4 for Z), the bridge-augmented gauge
    checks (lane 5), and the bridge's cycle checks (lane 6, one per row of H_R).
    """
    from qldpc.experimental.surgery import build_bridge, build_gadget
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit

    code = codes.SteaneCode()
    logical = np.asarray(code.get_logical_ops(basis)[0]).astype(np.uint8)
    g_l = build_gadget(code, logical, basis=basis)
    g_r = build_gadget(codes.SteaneCode(), logical, basis=basis)
    bridge = build_bridge(g_l, g_r)
    circuit, _ = build_interblock_ppm_circuit(bridge, rounds=1)

    round_0_lanes = collections.Counter(
        int(coords[1]) for coords in circuit.get_detector_coordinates().values() if coords[0] == 0
    )
    data_lane = 2 if basis is Pauli.X else 4
    expected = {
        data_lane: 2 * code.get_matrix(basis).shape[0],
        5: bridge.g_l_aug.gauge.shape[0] + bridge.g_r_aug.gauge.shape[0],
        6: bridge.H_R.shape[0],
    }
    assert round_0_lanes == collections.Counter({k: v for k, v in expected.items() if v})


def test_detector_coords_basis_z_preserves_lane_semantics() -> None:
    """basis=Z: reliable detectors use lanes 4 (H_Z) and 5 (G); the readout re-checks round 0.

    For a Z measurement, G checks belong to the X check matrix but retain lane 5.
    The BBCode [[36, 8]] Z̄_0 gadget has a nonempty G, so lane 5 is populated.
    """
    import sympy

    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    xs, ys = sympy.symbols("x y")
    code = codes.BBCode({xs: 3, ys: 6}, xs**3 + ys + ys**2, ys**3 + xs + xs**2)
    z_bar = np.asarray(code.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g = build_gadget(code, z_bar, basis=Pauli.Z)
    assert g.gauge.shape[0] > 0, "test premise broken: the gadget should have a nonempty G"
    circuit = build_single_ppm_circuit(g, rounds=1, noise_model=None)

    detector_coords = {
        tuple(int(v) for v in coords) for coords in circuit.get_detector_coordinates().values()
    }
    assert {lane for _round, lane, _cid in detector_coords} == {4, 5}
    by_round = [
        {(lane, cid) for round_, lane, cid in detector_coords if round_ == r} for r in (0, 1)
    ]
    assert by_round[0] == by_round[1]


@pytest.mark.parametrize("joint", [False, True])
def test_detector_round_coordinate_advances_once_per_round(joint: bool) -> None:
    """Coordinate 0 of every detector is its round, spanning 0 through ``rounds``.

    Each builder advances it once in each of the rounds - 1 passes of its repeat block, and once
    more before the final data readout, so rounds is set above 1 to reach the advance inside the
    repeat block.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import (
        build_interblock_ppm_circuit,
        build_single_ppm_circuit,
    )
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g_l = build_gadget(code, x, basis=Pauli.X)
    if joint:
        g_r = build_gadget(codes.SteaneCode(), x, basis=Pauli.X)
        circuit, _merged = build_interblock_ppm_circuit(build_bridge(g_l, g_r), rounds=3)
    else:
        circuit = build_single_ppm_circuit(g_l, rounds=3, noise_model=None)

    rounds_seen = {int(coords[0]) for coords in circuit.get_detector_coordinates().values()}
    assert rounds_seen == {0, 1, 2, 3}


def test_sliding_window_decoder_windows_a_surgery_circuit_by_round() -> None:
    """A window decoder handed the DEM with no time mapping of its own recovers the rounds.

    SlidingWindowDecoder's default time index is coordinate 0 of each detector, which is the reason
    the round goes there.  This exercises that end to end -- through keep_only_observable and the
    DEM conversion -- rather than reading the coordinates off the circuit.  Six rounds give seven
    round values, 0 through 6, which window_size=3, stride=1 cover in five windows that slide one
    round at a time.
    """
    from qldpc.circuits.noise_model import DepolarizingNoiseModel
    from qldpc.decoders.sinter import SlidingWindowDecoder
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit, keep_only_observable
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    z = np.asarray(code.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    gadget = build_gadget(code, z, basis=Pauli.Z)
    circuit = keep_only_observable(
        build_single_ppm_circuit(gadget, rounds=6, noise_model=DepolarizingNoiseModel(p=1e-3)), 0
    )
    dem = circuit.detector_error_model(decompose_errors=False)
    round_of = {det: int(coords[0]) for det, coords in dem.get_detector_coordinates().items()}

    compiled = SlidingWindowDecoder(window_size=3, stride=1).compile_decoder_for_dem(dem)

    detectors = np.arange(dem.num_detectors)
    spans = [
        sorted({round_of[det] for det in detectors[detection]})
        for detection in compiled.window_detectors
    ]
    assert spans == [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]]


def test_joint_ppm_qubit_coords_intercode_layout() -> None:
    """Intercode joint Z̄⊗Z̄ on two Steane copies: both data blocks share lane y=0.

    n_l = n_r = 7; left data on y=0 at x=0..6; right data on y=0 at x=7..13.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    c1, c2 = codes.SteaneCode(), codes.SteaneCode()
    z1 = np.asarray(c1.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    z2 = np.asarray(c2.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g1 = build_gadget(c1, z1, basis=Pauli.Z)
    g2 = build_gadget(c2, z2, basis=Pauli.Z)
    bridge = build_bridge(g1, g2)
    circuit, _ = build_interblock_ppm_circuit(
        bridge,
        rounds=1,
        noise_model=None,
    )

    y0 = sorted(
        int(coords[0])
        for coords in circuit.get_final_qubit_coordinates().values()
        if coords[1] == 0
    )
    assert y0 == list(range(14)), f"y=0 x positions: expected 0..13, got {y0}"


def test_joint_ppm_augmented_gauge_rows_stay_in_gauge_lane() -> None:
    """Bridge-added gauge checks use lane 5; only adapter cycle checks use lane 6.

    The detectors are deterministic, including those of the bridge-added ancillas.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    from .conftest import _webster_z_bar_operator

    data = load_webster_seed_set(1)
    code_l = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    code_r = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    g_l = build_gadget(code_l, _webster_z_bar_operator(data, "Z_bar_1"), basis=Pauli.Z)
    g_r = build_gadget(code_r, _webster_z_bar_operator(data, "Z_bar_k2p1"), basis=Pauli.Z)
    bridge = build_bridge(g_l, g_r)
    bare_gauge_count = g_l.gauge.shape[0] + g_r.gauge.shape[0]
    augmented_gauge_count = bridge.g_l_aug.gauge.shape[0] + bridge.g_r_aug.gauge.shape[0]
    assert augmented_gauge_count > bare_gauge_count, "fixture must add a bridge gauge row"

    circuit, _joint_code = build_interblock_ppm_circuit(bridge, rounds=1)
    circuit.detector_error_model()  # raises if any detector is nondeterministic
    qubit_lane = {
        qid: int(coords[1]) for qid, coords in circuit.get_final_qubit_coordinates().items()
    }
    by_lane = collections.Counter(qubit_lane.values())
    assert by_lane[5] == augmented_gauge_count
    assert by_lane[6] == 2 * bridge.width - 1

    # Each detector's lane coordinate is the lane of the check ancilla that it names.
    for _round, lane, check_id in circuit.get_detector_coordinates().values():
        assert qubit_lane[int(check_id)] == int(lane), f"check {check_id} is not on lane {lane}"


def test_logical_state_init_zero_and_plus_broadcast() -> None:
    """'0' and '+' return length-n broadcast strings — trivial CSS prep."""
    from qldpc.experimental.surgery.circuit import logical_state_init

    code = codes.SteaneCode()
    n = code.num_qudits
    assert logical_state_init(code, "0", log_idx=0) == "0" * n
    assert logical_state_init(code, "+", log_idx=0) == "+" * n


def test_logical_state_init_invalid_state_raises() -> None:
    """Anything outside {'0', '1', '+', '-'} raises ValueError."""
    from qldpc.experimental.surgery.circuit import logical_state_init

    code = codes.SteaneCode()
    with pytest.raises(ValueError, match="state"):
        logical_state_init(code, "2", log_idx=0)


@pytest.mark.parametrize("state", ["1", "-"])
def test_logical_state_init_log_idx_flips_only_that_logical_qubit(state: str) -> None:
    """The flip pattern preserves every stabilizer and anticommutes with only the chosen logical.

    For "1" the X-type flips f must satisfy H_Z f = 0 and Z̄_j · f = δ_{j, log_idx}; for "-" the
    Z-type flips satisfy the analogous conditions with H_X and X̄_j.
    """
    import sympy

    from qldpc.experimental.surgery.circuit import logical_state_init

    xs, ys = sympy.symbols("x y")
    code = codes.BBCode({xs: 3, ys: 6}, xs**3 + ys + ys**2, ys**3 + xs + xs**2)
    base, checks, logicals = (
        ("0", code.matrix_z, code.get_logical_ops(Pauli.Z))
        if state == "1"
        else ("+", code.matrix_x, code.get_logical_ops(Pauli.X))
    )
    prep = logical_state_init(code, state, log_idx=3)
    assert set(prep) <= {base, state}
    flips = np.array([char == state for char in prep], dtype=np.int_)
    assert not ((np.asarray(checks, dtype=np.int_) @ flips) % 2).any()
    pairings = (np.asarray(logicals, dtype=np.int_) @ flips) % 2
    assert pairings.tolist() == [int(j == 3) for j in range(code.dimension)]


@pytest.mark.parametrize("log_idx", [-1, 1])
def test_logical_state_init_log_idx_out_of_range_raises(log_idx: int) -> None:
    """log_idx outside [0, code.dimension) raises IndexError."""
    from qldpc.experimental.surgery.circuit import logical_state_init

    code = codes.SteaneCode()  # k = 1; only log_idx=0 is valid
    with pytest.raises(IndexError, match="log_idx"):
        logical_state_init(code, "1", log_idx=log_idx)


@pytest.mark.parametrize("state,expected_obs0", [("0", 0), ("1", 1)])
def test_logical_state_init_end_to_end_bbcode_basis_z(state: str, expected_obs0: int) -> None:
    """A single-PPM circuit on BBCode [[36, 8]] reads the state that logical_state_init prepares.

    Z̄_0 has even weight here, so this code tells logical_state_init apart from preparing "1" on
    every qubit, which would give |0⟩_L rather than |1⟩_L.
    """
    import sympy

    from qldpc.experimental.surgery.circuit import (
        build_single_ppm_circuit,
        logical_state_init,
    )
    from qldpc.experimental.surgery.gadget import build_gadget

    # Measure Z̄_0 of the BBCode after preparing the logical state.
    xs, ys = sympy.symbols("x y")
    code = codes.BBCode({xs: 3, ys: 6}, xs**3 + ys + ys**2, ys**3 + xs + xs**2)
    z_bar = np.asarray(code.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    assert int(z_bar.sum()) % 2 == 0, "test premise broken: this BBCode should have even-wt Z̄_0"
    g = build_gadget(code, z_bar, basis=Pauli.Z)
    circuit = build_single_ppm_circuit(
        g,
        rounds=3,
        noise_model=None,
        data_init=logical_state_init(code, state, log_idx=0),
    )

    assert (_sample_ppm_parity(circuit, shots=16) == expected_obs0).all()


@pytest.mark.parametrize("rounds", [1, 3])
@pytest.mark.parametrize("state", ["0", "1"])
def test_multi_round_invariance_steane_basis_z(rounds: int, state: str) -> None:
    """obs0 reads the merged Z̄ eigenvalue independently of R.

    Webster, Smith, and Cohen, arXiv:2511.15989, §II A give the single-round identity
    Z̄ = ∏_{v ∈ support} A_v on the merged stabilizer group: the XOR of one round's meas-check
    outcomes equals the eigenvalue bit of Z̄.  Therefore obs0 = int(state) for every R ≥ 1, since
    |0⟩_L gives Z̄ = +1 and |1⟩_L gives Z̄ = −1.

    Noiseless rounds agree, so the parity alone cannot distinguish the last round from the first.
    Check the measurement records as well.
    """
    from qldpc.experimental.surgery.circuit import (
        build_single_ppm_circuit,
        logical_state_init,
    )
    from qldpc.experimental.surgery.gadget import build_gadget

    # Measure Z̄ of the Steane code after preparing the logical state.
    code = codes.SteaneCode()
    z_bar = np.asarray(code.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g = build_gadget(code, z_bar, basis=Pauli.Z)
    circuit = build_single_ppm_circuit(
        g,
        rounds=rounds,
        noise_model=None,
        data_init=logical_state_init(code, state, log_idx=0),
    )

    assert (_sample_ppm_parity(circuit, shots=16) == int(state)).all()

    # Observable 0 uses the last measurement of each χ ancilla (lane 3), while observable 1
    # uses the final data measurements on the logical support.
    coords = circuit.get_final_qubit_coordinates()
    last_check: dict[int, int] = {}
    last_data: dict[int, int] = {}
    readouts: dict[int, list[int]] = collections.defaultdict(list)
    count = 0
    for op in circuit.flattened():
        if op.num_measurements:
            for target in op.targets_copy():
                if coords[target.value][1] == 3:
                    last_check[target.value] = count
                if target.value in g.support:
                    last_data[target.value] = count
                count += 1
        elif op.name == "OBSERVABLE_INCLUDE":
            index = int(op.gate_args_copy()[0])
            readouts[index].extend(count + target.value for target in op.targets_copy())
    assert sorted(readouts[0]) == sorted(last_check.values())
    assert sorted(readouts[1]) == sorted(last_data.values())


@pytest.mark.parametrize("error_qubit", list(range(7)))
def test_single_qubit_x_error_triggers_only_neighboring_z_checks_steane(
    error_qubit: int,
) -> None:
    """An X error fires the round-0 detectors of exactly the Z checks whose support contains it.

    The error goes between state preparation and the first QEC round of the Steane basis=Z PPM,
    whose round-0 detectors compare the measured Z syndrome with +1.  An X error on data qubit i
    flips the parity of every Z stabilizer whose support contains i, so exactly those detectors must
    fire, and the assertion compares the fired set by row index rather than by count.

    The error is X_ERROR(1.0) rather than a change of data_init, since stim's detector sampler
    reports how each detector deviates from a noiseless reference: a change of the prepared state is
    already in that reference and fires nothing, while a noise channel is not.
    """
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    z_bar = np.asarray(code.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g = build_gadget(code, z_bar, basis=Pauli.Z)
    clean_circuit = build_single_ppm_circuit(
        g,
        rounds=1,
        noise_model=None,
        data_init="0" * 7,
    )

    # insert X_ERROR(1.0) after the last instruction of state preparation, which uses only R, RX, X,
    # and Z
    lines = str(clean_circuit).splitlines()
    prep_ops = ("R", "RX", "X", "Z")
    last_prep_idx = -1
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue  # pragma: no cover  -- stim's str() never emits blank lines today
        op = s.split()[0].split("(")[0]
        if op in prep_ops:
            last_prep_idx = i
    assert last_prep_idx >= 0, "could not locate any prep op (R/RX/X/Z) in Steane PPM circuit"
    injected_lines = (
        lines[: last_prep_idx + 1] + [f"X_ERROR(1.0) {error_qubit}"] + lines[last_prep_idx + 1 :]
    )
    injected_circuit = stim.Circuit("\n".join(injected_lines))

    sampler = injected_circuit.compile_detector_sampler()
    detection_events, _ = sampler.sample(
        shots=1,
        separate_observables=True,
    )
    events = detection_events[0]

    # Identify the round-0 detectors of the Z checks from the clean reference: the detectors with
    # round coordinate 0 that never fire without noise.  Only those are flipped by an X error after
    # state preparation: the final readout compares the data with round 0, and the error flips both,
    # so its detectors stay silent.  They are emitted in the order of the check qubits, which lists
    # the Z checks of the code in the order of the rows of H_Z, so deterministic_zero[j] belongs to
    # row j.
    clean_sampler = clean_circuit.compile_detector_sampler()
    clean_events, _ = clean_sampler.sample(
        shots=256,
        separate_observables=True,
    )
    all_det_zero = np.where(clean_events.sum(axis=0) == 0)[0]
    det_coords = clean_circuit.get_detector_coordinates()
    deterministic_zero = np.array(
        [d for d in all_det_zero if det_coords[d][0] == 0.0],
        dtype=int,
    )

    HZ = np.asarray(code.matrix_z).astype(int)
    n_reliable_z = HZ.shape[0]  # 3 for Steane
    assert len(deterministic_zero) == n_reliable_z, (
        f"expected exactly {n_reliable_z} round-0 deterministic-zero "
        f"detectors on clean Steane basis=Z PPM (rounds=1), got "
        f"{len(deterministic_zero)}"
    )

    # Steane Z-stabs touching error_qubit (row indices)
    z_stabs_touching = {int(j) for j in np.where(HZ[:, error_qubit] == 1)[0]}
    fired_z_stab_rows = {j for j in range(len(deterministic_zero)) if events[deterministic_zero[j]]}
    assert fired_z_stab_rows == z_stabs_touching, (
        f"X_ERROR on qubit {error_qubit}: expected Z-stab rows "
        f"{sorted(z_stabs_touching)} to fire, got "
        f"{sorted(fired_z_stab_rows)}"
    )


def test_joint_ppm_even_rounds_truth_table() -> None:
    """obs0 encodes the parity of logical X̄_l X̄_r at an even number of rounds.

    _surgery_observable must read a single round's product of meas-check outcomes (Webster, Smith,
    and Cohen, arXiv:2511.15989, §II A: Z̄ = ∏_v A_v).  XOR-ing across all R rounds instead would
    give R · m_v ≡ 0 mod 2 at even R, so the parity would silently vanish exactly here.  The test
    uses ``compile_sampler`` and a manual XOR to read the raw observable bit rather than stim's
    noiseless flip, which is derived from the same prediction under test.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_interblock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g_l = build_gadget(code, x, basis=Pauli.X)
    g_r = build_gadget(codes.SteaneCode(), x, basis=Pauli.X)
    bridge = build_bridge(g_l, g_r)
    # basis=X, so the cases sweep "+" and "-" on each block.  "-" flips the sign of X̄ on its block,
    # and the parity bit is that of the product X̄_l X̄_r.
    cases = [
        (("+", "+"), 0),
        (("-", "+"), 1),
        (("+", "-"), 1),
        (("-", "-"), 0),
    ]
    for data_init, expected in cases:
        circuit, _ = build_interblock_ppm_circuit(
            bridge,
            rounds=2,
            noise_model=None,
            data_init=data_init,
        )
        assert (_sample_ppm_parity(circuit, shots=16) == expected).all(), data_init


def test_single_ppm_even_rounds_truth_table() -> None:
    """obs0 encodes the single-patch X̄ (or Z̄) parity at an even number of rounds.

    This is the single-patch counterpart of test_joint_ppm_even_rounds_truth_table.  It sweeps "+"
    and "-" data inits in basis=X and "0" and "1" in basis=Z, and uses compile_sampler and a manual
    XOR for the same reason as that test.
    """
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit, logical_state_init
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    basis_cases: list[tuple[PauliXZ, list[tuple[str, int]]]] = [
        (Pauli.X, [("+", 0), ("-", 1)]),
        (Pauli.Z, [("0", 0), ("1", 1)]),
    ]
    for basis, cases in basis_cases:
        op = (
            code.get_logical_ops(Pauli.X)[0]
            if basis is Pauli.X
            else code.get_logical_ops(Pauli.Z)[0]
        )
        op_arr = np.asarray(op).astype(np.uint8)
        g = build_gadget(code, op_arr, basis=basis)
        for state, expected in cases:
            data_init = logical_state_init(code, state=state, log_idx=0)
            circuit = build_single_ppm_circuit(
                g,
                rounds=2,
                noise_model=None,
                data_init=data_init,
            )
            assert (_sample_ppm_parity(circuit, shots=16) == expected).all(), (basis, state)


def test_keep_only_observable_preserves_tagged_repeats_and_observable_id() -> None:
    """Keep every contribution to observable 2, including those inside nested repeats."""
    from qldpc.experimental.surgery.circuit import keep_only_observable

    circuit = stim.Circuit("""
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-1]
        OBSERVABLE_INCLUDE(2) rec[-2]
        REPEAT[batch] 2 {
            REPEAT[cycle] 3 {
                M 2 3
                OBSERVABLE_INCLUDE(1) rec[-2]
                OBSERVABLE_INCLUDE[parity](2) rec[-1] rec[-2]
            }
        }
    """)
    kept = keep_only_observable(circuit, keep_idx=2)
    assert kept.num_observables == 3
    assert kept[:2] == stim.Circuit("""
        M 0 1
        OBSERVABLE_INCLUDE(2) rec[-2]
    """)
    (batch,) = kept[2:]
    assert isinstance(batch, stim.CircuitRepeatBlock)
    assert (batch.repeat_count, batch.tag) == (2, "batch")
    (cycle,) = batch.body_copy()
    assert isinstance(cycle, stim.CircuitRepeatBlock)
    assert (cycle.repeat_count, cycle.tag) == (3, "cycle")
    assert cycle.body_copy() == stim.Circuit("""
        M 2 3
        OBSERVABLE_INCLUDE[parity](2) rec[-1] rec[-2]
    """)
    assert keep_only_observable(circuit, keep_idx=3).num_observables == 0


def test_expand_joint_data_init_rejects_non_str_non_seq_type() -> None:
    """_expand_joint_data_init raises TypeError on data_init that isn't str/tuple/list/None."""
    from qldpc.experimental.surgery.circuit import _expand_joint_data_init

    with pytest.raises(TypeError, match="data_init must be"):
        _expand_joint_data_init(
            {"bad": "input"},  # type: ignore[arg-type]
            n_l=4,
            n_r=4,
            intercode=True,
        )


def test_single_ppm_dem_ok_bb_36_8_with_boost() -> None:
    """Single-PPM DEM constructs cleanly on BB [[36, 8]] with boost.

    The gadget has both a boost and duplicate weight-2 rows, which joint PPMs handle in the bridge.
    Building the DEM checks that every detector of the single-PPM circuit is still deterministic.
    """
    import sympy

    from qldpc.circuits.noise_model import DepolarizingNoiseModel
    from qldpc.experimental.surgery.cheeger import boost_gadget, cheeger_constant
    from qldpc.experimental.surgery.circuit import (
        build_single_ppm_circuit,
        keep_only_observable,
    )
    from qldpc.experimental.surgery.gadget import build_gadget

    xs, ys = sympy.symbols("x y")
    code = codes.BBCode({xs: 3, ys: 6}, xs**3 + ys + ys**2, ys**3 + xs + xs**2)
    z = np.asarray(code.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g = build_gadget(code, z, basis=Pauli.Z)
    assert g.incidence.shape[0] > np.unique(g.incidence, axis=0).shape[0], (
        "test premise broken: BB [[36, 8]] Z̄_0 restriction should have duplicate κ rows"
    )
    assert cheeger_constant(g) == 1.0
    g = boost_gadget(g, method="combinatorial", target=2.0, max_extra_qubits=20, seed=3)

    noise = DepolarizingNoiseModel(1e-3, include_idling_error=False)
    circuit = build_single_ppm_circuit(g, rounds=3, noise_model=noise)
    stripped = keep_only_observable(circuit, keep_idx=0)
    dem = stripped.detector_error_model(approximate_disjoint_errors=True)
    assert dem.num_detectors > 0


def test_build_single_ppm_circuit_rejects_non_positive_rounds() -> None:
    """rounds < 1 is rejected rather than silently yielding the rounds=1 circuit."""
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(ValueError, match="rounds must be >= 1"):
        build_single_ppm_circuit(g, rounds=0, noise_model=None)


def test_intrablock_ppm_rejects_non_positive_rounds() -> None:
    """rounds < 1 is rejected on the joint-PPM path too."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import build_intrablock_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.ToricCode(4)
    left, right = (
        build_gadget(code, logical, basis=Pauli.X) for logical in code.get_logical_ops(Pauli.X)
    )
    with pytest.raises(ValueError, match="rounds must be >= 1"):
        build_intrablock_ppm_circuit(build_bridge(left, right), rounds=0)


def _sample_ppm_parity(circuit: stim.Circuit, *, shots: int, seed: int | None = None) -> np.ndarray:
    """Check that both noiseless readouts agree and return the raw parity on each shot."""
    raw = circuit.compile_sampler(seed=seed).sample(shots=shots)
    columns: dict[int, list[int]] = collections.defaultdict(list)
    count = 0
    for op in circuit.flattened():
        count += op.num_measurements
        if op.name == "OBSERVABLE_INCLUDE":
            idx = int(op.gate_args_copy()[0])
            columns[idx].extend(count + target.value for target in op.targets_copy())
    assert columns[0] and columns[1]
    obs0 = np.bitwise_xor.reduce(raw[:, columns[0]], axis=1)
    obs1 = np.bitwise_xor.reduce(raw[:, columns[1]], axis=1)
    np.testing.assert_array_equal(obs0, obs1)
    return obs0


def _lightest_undetectable_logical_fault(circuit: stim.Circuit) -> int | None:
    """Weight of the lightest undetectable fault flipping observable 0, when that weight is 1 or 2.

    Returns None when every undetectable observable-flipping fault has weight 3 or more.

    A fault goes undetected exactly when the detector flips of its error mechanisms cancel.  One
    error mechanism qualifies when it flips no detector at all; two qualify when they flip the same
    detectors.  Grouping the detector error model's error mechanisms by their detector column
    therefore settles weights 1 and 2 in a single pass, without enumerating pairs.
    """
    from qldpc.decoders.dems import DetectorErrorModelArrays
    from qldpc.experimental.surgery.circuit import keep_only_observable

    arrays = DetectorErrorModelArrays(keep_only_observable(circuit, 0))
    detector_flips, observable_flips, _ = arrays.get_arrays()
    flips = np.asarray(observable_flips.todense()).astype(np.uint8)[0]
    columns = np.asarray(detector_flips.todense()).astype(np.uint8)

    groups: dict[bytes, list[int]] = collections.defaultdict(list)
    for index in range(columns.shape[1]):
        groups[columns[:, index].tobytes()].append(index)

    silent = np.zeros(columns.shape[0], dtype=np.uint8).tobytes()
    if any(flips[index] for index in groups.get(silent, ())):
        return 1
    for members in groups.values():
        if any(flips[index] for index in members) and any(not flips[index] for index in members):
            return 2
    return None


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_repeated_rounds_close_the_single_fault_readout_path(basis: PauliXZ) -> None:
    """One error mechanism flips the PPM outcome undetectably at rounds=1, but never at rounds=3.

    obs0 is the XOR of the last QEC round's meas-check (S'_meas) outcomes, so at rounds=1 nothing
    compares that round against another and a single error mechanism on the readout suffices.  The
    repeated rounds are what supply the detector redundancy, which is the circuit's whole
    fault-tolerance argument; this pins that they deliver it.

    The weight-2 search is exhaustive, so a rounds=3 result of 2 is a genuine pair and None means
    the fault distance is at least 3.  Steane's Z̄ gadget reaches only 2, so distance preservation
    is not asserted here -- see ``cheeger_constant`` for what is and is not established.
    """
    from qldpc.circuits.noise_model import DepolarizingNoiseModel
    from qldpc.experimental.surgery.circuit import build_single_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    operator = np.asarray(code.get_logical_ops(basis)[0]).astype(np.uint8)
    gadget = build_gadget(code, operator, basis=basis)
    noise = DepolarizingNoiseModel(p=1e-3)

    single_round = build_single_ppm_circuit(gadget, rounds=1, noise_model=noise)
    assert _lightest_undetectable_logical_fault(single_round) == 1, (
        "rounds=1 should admit a single-fault readout path; the contrast below is otherwise vacuous"
    )

    repeated = build_single_ppm_circuit(gadget, rounds=3, noise_model=noise)
    assert _lightest_undetectable_logical_fault(repeated) != 1, (
        "no single fault may flip the PPM outcome undetectably once the rounds repeat"
    )
