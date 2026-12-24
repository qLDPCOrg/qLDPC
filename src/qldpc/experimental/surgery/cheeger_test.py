# SPDX-License-Identifier: Apache-2.0

"""Tests for src/qldpc/experimental/surgery/cheeger.py (cheeger_constant + boost_gadget)."""

from __future__ import annotations

import numpy as np
import pytest

from qldpc import codes
from qldpc.codes.common import CSSCode
from qldpc.experimental.surgery.gadget import GadgetLayout
from qldpc.objects import Pauli, PauliXZ

from .conftest import (
    _webster_x_bar_operator,
    build_generalised_bicycle_code,
    load_webster_seed_set,
)


def test_webster_fixture_validation() -> None:
    """Webster fixture helpers reject unknown codes and logical operators clearly."""
    with pytest.raises(IndexError, match="code_index must be"):
        load_webster_seed_set(-1)

    data = load_webster_seed_set(0)
    with pytest.raises(ValueError, match="seed not found"):
        _webster_x_bar_operator(data, name="missing")


def test_cheeger_constant_steane() -> None:
    """Steane's X̄ gadget has h(F) = 2, and boosting to the current h adds no rows.

    Steane's F on its 3 support columns is J - I (J the all-ones matrix, I the identity), so every
    singleton cut has a boundary of 2, and h = 2.
    """
    from qldpc.experimental.surgery import boost_gadget, build_gadget, cheeger_constant

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    h0 = cheeger_constant(g)
    assert h0 == 2.0
    g_noop = boost_gadget(g, method="combinatorial", target=h0, max_extra_qubits=30, seed=7)
    assert g_noop.incidence.shape[0] == g.incidence.shape[0]


def test_cheeger_boost_with_a_weight_four_check() -> None:
    """A check meeting both vertices of a pair does not contribute to its boundary."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget, cheeger_constant

    # Only edge (1, 2) contributes to the boundary of {0, 1}.  The weight-four check
    # rules out the other end pair {3, 4} as a second minimum.
    path = np.eye(4, 5, dtype=int) + np.eye(4, 5, k=1, dtype=int)
    checks = np.vstack([path, [1, 1, 1, 1, 0]])
    code = codes.CSSCode(np.zeros((0, 5), dtype=int), checks)
    gadget = build_gadget(code, np.ones(5, dtype=int), basis=Pauli.X)
    assert cheeger_constant(gadget) == 0.5

    # Either new edge from {0, 1} to vertex 4 raises the minimum to 1.
    boosted = boost_gadget(gadget, method="combinatorial", target=1, max_extra_qubits=1, seed=0)
    assert boosted.added_ancilla_incidence.shape == (1, 5)
    assert cheeger_constant(boosted) == 1


def test_boost_gadget_distance_returns_a_commuting_layout() -> None:
    """The distance method returns a layout whose merged checks commute.

    The merged code of the bare Webster gadget still encodes logical qubits, so its distance
    bounds are at least 1 whatever the BP+OSD screen samples.
    """
    from qldpc.experimental.surgery.cheeger import boost_gadget

    boosted = boost_gadget(_webster0_gadget(), method="distance", target=1.0, seed=0)
    product = (boosted.HX_merged @ boosted.HZ_merged.T) % 2
    assert np.array_equal(product, np.zeros_like(product))


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_boost_combinatorial_reaches_target(basis: PauliXZ) -> None:
    """A combinatorial boost of Webster code 0 from h(F) = 1 to 2 yields a valid merged code.

    The boost adds rows, reaches the target, keeps the basis, is reproducible for a fixed seed, and
    leaves a commuting merged code that still measures one logical (k = 10 - 1 = 9).
    """
    from qldpc.experimental.surgery import boost_gadget, build_gadget, cheeger_constant

    data = load_webster_seed_set(0)
    code = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    name = "X_bar_1" if basis is Pauli.X else "Z_bar_1"
    g = build_gadget(code, _webster_x_bar_operator(data, name, pauli_type=name[0]), basis=basis)
    assert cheeger_constant(g) < 2.0
    boosted = boost_gadget(g, method="combinatorial", target=2.0, seed=0)
    again = boost_gadget(g, method="combinatorial", target=2.0, seed=0)

    assert boosted.incidence.shape[0] > g.incidence.shape[0]
    assert cheeger_constant(boosted) >= 2.0
    assert np.array_equal(boosted.incidence, again.incidence)
    assert boosted.basis is basis
    assert not ((boosted.HX_merged @ boosted.HZ_merged.T) % 2).any()
    merged = CSSCode(boosted.HX_merged, boosted.HZ_merged, is_subsystem_code=False)
    assert merged.dimension == code.dimension - 1


def test_boost_combinatorial_rejects_non_positive_target_h() -> None:
    """_boost_gadget_cheeger_combinatorial rejects target_h <= 0."""
    from qldpc.experimental.surgery.cheeger import _boost_gadget_cheeger_combinatorial

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    from qldpc.experimental.surgery import build_gadget

    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(ValueError, match="target_h must be positive"):
        _boost_gadget_cheeger_combinatorial(g, target_h=0.0)


def test_boost_combinatorial_rejects_negative_max_extra_qubits() -> None:
    """_boost_gadget_cheeger_combinatorial rejects max_extra_qubits < 0."""
    from qldpc.experimental.surgery import build_gadget
    from qldpc.experimental.surgery.cheeger import _boost_gadget_cheeger_combinatorial

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(ValueError, match="max_extra_qubits must be >= 0"):
        _boost_gadget_cheeger_combinatorial(g, target_h=1.0, max_extra_qubits=-1)


def test_boost_distance_rejects_non_positive_target_distance() -> None:
    """_boost_gadget_distance rejects target_distance <= 0."""
    from qldpc.experimental.surgery import build_gadget
    from qldpc.experimental.surgery.cheeger import _boost_gadget_distance

    g = build_gadget(codes.TrivialCode(2), np.array([1, 0]), basis=Pauli.X)
    with pytest.raises(ValueError, match="target_distance must be positive"):
        _boost_gadget_distance(g, target_distance=0)


def test_boost_distance_rejects_negative_max_extra_qubits() -> None:
    """_boost_gadget_distance rejects max_extra_qubits < 0."""
    from qldpc.experimental.surgery import build_gadget
    from qldpc.experimental.surgery.cheeger import _boost_gadget_distance

    g = build_gadget(codes.TrivialCode(2), np.array([1, 0]), basis=Pauli.X)
    with pytest.raises(ValueError, match="max_extra_qubits must be >= 0"):
        _boost_gadget_distance(g, target_distance=2, max_extra_qubits=-1)


def test_boost_rejects_nonfinite_targets() -> None:
    """A nonfinite target cannot define a meaningful screen for either method."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    gadget = build_gadget(codes.TrivialCode(2), np.array([1, 0]), basis=Pauli.X)
    with pytest.raises(ValueError):
        boost_gadget(gadget, method="combinatorial", target=np.nan)
    with pytest.raises(ValueError):
        boost_gadget(gadget, method="distance", target=np.inf)


@pytest.mark.parametrize("count", [0, -1])
def test_boost_distance_rejects_invalid_trial_counts(count: int) -> None:
    """Check trial counts even when the bare gadget would pass the screen."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    gadget = build_gadget(codes.TrivialCode(2), np.array([1, 0]), basis=Pauli.X)
    with pytest.raises(ValueError):
        boost_gadget(gadget, method="distance", target=2, decoder_trials=count)
    with pytest.raises(ValueError):
        boost_gadget(gadget, method="distance", target=1, num_trials_per_step=count)


def test_boost_gadget_distance_rejects_too_small_a_target_by_its_own_value() -> None:
    """The rejection quotes the target the caller wrote, not what int() made of it.

    method='distance' casts the target to an int, and anything in (0, 1) casts to 0, so validating
    after the cast reports a value the caller never passed.
    """
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    g = build_gadget(codes.TrivialCode(2), np.array([1, 0]), basis=Pauli.X)
    with pytest.raises(ValueError, match=r"got 0\.9"):
        boost_gadget(g, method="distance", target=0.9)


def test_boost_gadget_rejects_unknown_method() -> None:
    """boost_gadget(method='bogus') raises ValueError."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(ValueError, match="unknown method"):
        boost_gadget(g, method="bogus", target=1.0)  # type: ignore[arg-type]


def test_boost_combinatorial_rejects_distance_only_options() -> None:
    """Method-specific options are explicit and cannot be silently ignored."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    code = codes.SteaneCode()
    logical = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    gadget = build_gadget(code, logical, basis=Pauli.X)
    with pytest.raises(ValueError, match="apply only to method='distance'"):
        boost_gadget(
            gadget,
            method="combinatorial",
            target=1.0,
            num_trials_per_step=2,
        )


def test_boost_gadget_rejects_an_already_augmented_layout() -> None:
    """A second boost is rejected instead of silently dropping rows added by the first."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    augmented = build_gadget(code, x, basis=Pauli.X).with_added_ancillas(np.array([[1, 1, 0]]))
    with pytest.raises(ValueError, match="chaining boosts is not supported"):
        boost_gadget(augmented, method="combinatorial", target=1.0, seed=0)


def test_exact_boundary_cheeger_n_V_below_2_returns_inf() -> None:
    """_exact_boundary_cheeger on a 1-column F returns (inf, [0])."""
    import galois

    from qldpc.experimental.surgery.cheeger import _exact_boundary_cheeger

    F = galois.GF2(np.array([[1]], dtype=np.int_))
    h, v_star = _exact_boundary_cheeger(F)
    assert h == float("inf")
    assert v_star.shape == (1,)
    assert int(v_star[0]) == 0


def test_exact_boundary_cheeger_rejects_n_V_above_26() -> None:
    """_exact_boundary_cheeger raises on |V| > 26 (would explode subset enumeration)."""
    import galois

    from qldpc.experimental.surgery.cheeger import _exact_boundary_cheeger

    F = galois.GF2(np.zeros((2, 27), dtype=np.int_))
    with pytest.raises(ValueError, match="requires \\|V\\| ≤ 26"):
        _exact_boundary_cheeger(F)


def test_cheeger_constant_raises_for_n_V_above_26() -> None:
    """cheeger_constant raises for |V_0| > 26 instead of returning an unsound value."""
    import dataclasses

    from qldpc.experimental.surgery import build_gadget, cheeger_constant

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    # Synthesize a gadget with wide incidence (n_V = 27) to exceed the exact-enumeration limit;
    # cheeger_constant must raise rather than substitute an approximation for h.
    wide_incidence = np.zeros((2, 27), dtype=np.uint8)
    g_wide = dataclasses.replace(g, incidence=wide_incidence)
    with pytest.raises(ValueError, match="requires \\|V_0\\| ≤ 26 for an exact value"):
        cheeger_constant(g_wide)


def test_augment_incidence_with_random_edges_adds_rows_disjoint_from_existing() -> None:
    """_augment_incidence_with_random_edges adds degree-2 rows with new endpoint pairs.

    The endpoint pairs are not already present in the base incidence.
    """
    from qldpc.experimental.surgery.cheeger import _augment_incidence_with_random_edges

    base = np.zeros((1, 5), dtype=np.int_)
    base[0, 0] = 1
    base[0, 1] = 1  # existing pair (0, 1)
    rng = np.random.default_rng(42)
    out = _augment_incidence_with_random_edges(base, n_new_edges=2, rng=rng)
    assert out is not None
    assert out.shape[0] == 3  # 1 base + 2 added
    new_rows = out[1:]
    for row in new_rows:
        ones = np.flatnonzero(row).tolist()
        assert len(ones) == 2, f"expected weight-2 row, got {row}"
        assert tuple(sorted(ones)) != (0, 1), "augmenter must skip already-present pairs"


def test_augment_incidence_with_random_edges_returns_none_when_too_few_columns() -> None:
    """Returns None if n_X < 2 (no valid degree-2 row exists)."""
    from qldpc.experimental.surgery.cheeger import _augment_incidence_with_random_edges

    base = np.zeros((1, 1), dtype=np.int_)
    out = _augment_incidence_with_random_edges(base, n_new_edges=1, rng=np.random.default_rng(0))
    assert out is None


def test_augment_incidence_with_random_edges_returns_base_when_no_new_edges_requested() -> None:
    """Returns base incidence unchanged if n_new_edges == 0."""
    from qldpc.experimental.surgery.cheeger import _augment_incidence_with_random_edges

    base = np.zeros((1, 3), dtype=np.int_)
    base[0, 0] = 1
    base[0, 2] = 1
    out = _augment_incidence_with_random_edges(base, n_new_edges=0, rng=np.random.default_rng(0))
    assert out is not None
    assert np.array_equal(out, base)


def test_augment_incidence_with_random_edges_returns_none_when_no_fresh_pair() -> None:
    """When all degree-2 pairs are already covered, the sampler exhausts and returns None."""
    from qldpc.experimental.surgery.cheeger import _augment_incidence_with_random_edges

    # 2 columns: only pair is (0,1), already present.
    base = np.zeros((1, 2), dtype=np.int_)
    base[0, 0] = 1
    base[0, 1] = 1
    out = _augment_incidence_with_random_edges(base, n_new_edges=1, rng=np.random.default_rng(0))
    assert out is None


def test_boost_combinatorial_rejects_synthetic_n_V_above_26() -> None:
    """Combinatorial boost raises on synthetic |V_0| > 26 (subset enumeration infeasible)."""
    import dataclasses

    from qldpc.experimental.surgery import build_gadget
    from qldpc.experimental.surgery.cheeger import _boost_gadget_cheeger_combinatorial

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    wide_incidence = np.zeros((2, 27), dtype=np.uint8)
    g_wide = dataclasses.replace(g, incidence=wide_incidence)
    with pytest.raises(ValueError, match="enumeration infeasible"):
        _boost_gadget_cheeger_combinatorial(g_wide, target_h=1.0)


def test_boost_combinatorial_raises_when_target_unreachable_in_budget() -> None:
    """When boost can't reach target_h within max_extra_qubits, it raises RuntimeError.

    It raises rather than silently returning an under-target (distance-degraded) gadget.  Webster0
    (h0=1) with target=10 cannot be reached in max_extra=2.
    """
    from qldpc.experimental.surgery import build_gadget
    from qldpc.experimental.surgery.cheeger import _boost_gadget_cheeger_combinatorial

    data = load_webster_seed_set(0)
    code = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    x = _webster_x_bar_operator(data)
    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(RuntimeError, match="budget of max_extra_qubits=2 is spent"):
        _boost_gadget_cheeger_combinatorial(g, target_h=10.0, max_extra_qubits=2, seed=0)


def _webster0_gadget() -> GadgetLayout:
    """Build the Webster code-0 basis=X gadget shared by the distance-boost tests."""
    from qldpc.experimental.surgery import build_gadget

    data = load_webster_seed_set(0)
    code = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    return build_gadget(code, _webster_x_bar_operator(data), basis=Pauli.X)


def _stub_distance_bound(
    monkeypatch: pytest.MonkeyPatch, bounds: list[int] | dict[PauliXZ, int]
) -> list[PauliXZ]:
    """Replace the BP+OSD distance bound with a scripted value, and record the paulis asked for.

    A list scripts consecutive calls and its last value repeats; a mapping answers by pauli, which
    pins which bound a verdict came from rather than which call.
    """
    seen: list[PauliXZ] = []

    def _bound(self: CSSCode, pauli: PauliXZ, **kwargs: object) -> int:
        seen.append(pauli)
        if isinstance(bounds, dict):
            return bounds[pauli]
        return bounds[min(len(seen) - 1, len(bounds) - 1)]

    monkeypatch.setattr(CSSCode, "get_distance_bound_with_decoder", _bound)
    return seen


def test_boost_distance_raises_when_target_unreachable_in_budget() -> None:
    """_boost_gadget_distance raises RuntimeError when nothing clears the BP+OSD screen.

    Both decoder upper bounds must meet the target.  The merged code is too short for either
    bound to reach 999.
    """
    from qldpc.experimental.surgery.cheeger import _boost_gadget_distance

    with pytest.raises(RuntimeError, match="could not reach target_distance"):
        _boost_gadget_distance(
            _webster0_gadget(),
            target_distance=999,
            max_extra_qubits=2,
            num_trials_per_step=1,
            decoder_trials=2,
            seed=0,
        )


def test_boost_distance_accepts_a_bound_equal_to_the_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both bounds equal the target after rounding down, so the bare gadget passes."""
    from qldpc.experimental.surgery import boost_gadget

    g = _webster0_gadget()
    _stub_distance_bound(monkeypatch, {Pauli.X: 5, Pauli.Z: 5})
    boosted = boost_gadget(g, method="distance", target=5.9, max_extra_qubits=0, seed=0)
    assert boosted.incidence.shape[0] == g.incidence.shape[0]


def test_boost_distance_requires_a_remaining_logical_qubit() -> None:
    """Measuring Steane's only logical qubit leaves no logical distance to screen."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    code = codes.SteaneCode()
    gadget = build_gadget(code, code.get_logical_ops(Pauli.X)[0], basis=Pauli.X)
    with pytest.raises(ValueError):
        boost_gadget(gadget, method="distance", target=1)


def test_boost_distance_skips_a_sample_with_no_fresh_pair() -> None:
    """The two support columns share a check, and the merged code is too short for a bound of 5."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    code = codes.CSSCode(np.zeros((0, 3), dtype=int), [[1, 1, 0]])
    gadget = build_gadget(code, np.array([1, 1, 0]), basis=Pauli.X)
    with pytest.raises(RuntimeError):
        boost_gadget(gadget, method="distance", target=5, max_extra_qubits=1, num_trials_per_step=1)


def test_boost_distance_moves_past_an_empty_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sample yielding no fresh degree-2 rows is skipped, and the search moves to the next sample.

    The first sample returns None and the second delegates to the real sampler, so a boosted gadget
    comes back only if the empty sample is skipped rather than ending the search.  The bound is
    scripted so that the bare gadget fails and the next candidate passes.
    """
    from qldpc.experimental.surgery import cheeger as cheeger_module

    real_augment = cheeger_module._augment_incidence_with_random_edges
    calls = [0]

    def _augment(
        incidence_base: np.ndarray, n_new_edges: int, rng: np.random.Generator
    ) -> np.ndarray | None:
        calls[0] += 1
        return None if calls[0] == 1 else real_augment(incidence_base, n_new_edges, rng)

    g = _webster0_gadget()
    _stub_distance_bound(monkeypatch, [0, 999])
    monkeypatch.setattr(cheeger_module, "_augment_incidence_with_random_edges", _augment)
    boosted = cheeger_module._boost_gadget_distance(
        g, target_distance=5, max_extra_qubits=1, num_trials_per_step=2, seed=0
    )
    assert boosted.incidence.shape[0] > g.incidence.shape[0]


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_boost_distance_measures_only_the_product(basis: PauliXZ) -> None:
    """One edge suffices to measure a two-factor product but not a three-factor product."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    # The last qubit stays free, so even a gadget that measures all three factors passes the
    # distance screen at target 1.
    code = codes.CSSCode([[1, 1, 0, 0, 0, 0]], [[1, 1, 0, 0, 0, 0]])
    triple = build_gadget(code, np.array([0, 0, 1, 1, 1, 0]), basis=basis)
    with pytest.raises(RuntimeError):
        boost_gadget(triple, method="distance", target=1, max_extra_qubits=1, seed=0)

    # With two factors the only possible edge connects them, whatever the sampler draws.
    product = np.array([0, 0, 1, 1, 0, 0])
    gadget = build_gadget(code, product, basis=basis)
    boosted = boost_gadget(gadget, method="distance", target=1, max_extra_qubits=1, seed=0)
    merged = CSSCode(boosted.HX_merged, boosted.HZ_merged)
    assert merged.dimension == code.dimension - 1
    checks = merged.get_matrix(basis)
    measured = checks[:, len(code) :].left_null_space() @ checks[:, : len(code)]
    expected = code.field(np.vstack([code.get_matrix(basis), product]))
    assert np.array_equal(measured.row_space(), expected.row_space())


@pytest.mark.parametrize("target", [10**20, 1e20])
def test_boost_combinatorial_single_column_incidence_is_a_no_op(target: float) -> None:
    """A single column admits no cut, so even a large finite target needs no extra rows."""
    from qldpc.experimental.surgery import boost_gadget, build_gadget

    # A distance-1 code has a weight-1 logical X, which reaches |V_0| = 1.
    code = codes.CSSCode([[1, 1]], np.zeros((0, 2), dtype=int))
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    assert g.incidence.shape[1] == 1, f"expected |V_0| = 1, got {g.incidence.shape}"

    out = boost_gadget(g, method="combinatorial", target=target)
    assert out.incidence.shape == g.incidence.shape, "single-column boost must add no rows"


def test_boost_combinatorial_stops_when_every_cut_edge_is_already_a_row() -> None:
    """The greedy search ends when every pair spanning the worst cut already shares a row of F.

    Steane's F is the weight-2 complement of the identity on 3 columns, so all three cut pairs are
    already present.  The budget is left generous to pin that the pair supply, not the budget, is
    what stops the search.
    """
    from qldpc.experimental.surgery import build_gadget
    from qldpc.experimental.surgery.cheeger import _boost_gadget_cheeger_combinatorial

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)

    with pytest.raises(RuntimeError, match="every pair spanning the worst cut"):
        _boost_gadget_cheeger_combinatorial(g, target_h=10.0, max_extra_qubits=50, seed=0)


@pytest.mark.parametrize("failing_basis", [Pauli.X, Pauli.Z])
def test_boost_distance_requires_both_bounds(
    monkeypatch: pytest.MonkeyPatch, failing_basis: PauliXZ
) -> None:
    """Reject a candidate when only one of the two distance bounds meets the target."""
    from qldpc.experimental.surgery.cheeger import _boost_gadget_distance

    _stub_distance_bound(monkeypatch, {failing_basis: 0, failing_basis.swap_xz(): 999})
    with pytest.raises(RuntimeError, match="could not reach target_distance"):
        _boost_gadget_distance(
            _webster0_gadget(),
            target_distance=5,
            max_extra_qubits=0,
            num_trials_per_step=1,
            seed=0,
        )
