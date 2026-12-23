# SPDX-License-Identifier: Apache-2.0

"""Tests for src/qldpc/experimental/surgery/bridge.py."""

from __future__ import annotations

import numpy as np
import pytest

from qldpc import codes
from qldpc.experimental.surgery.bridge import Bridge
from qldpc.objects import Pauli, PauliXZ

from .conftest import (
    _webster_z_bar_operator,
    build_generalised_bicycle_code,
    load_webster_seed_set,
)


def test_skip_tree_fullrank_on_K4_matches_H_R() -> None:
    """SkipTree full-rank: T_ind · G · P_ind = H_R for the complete graph K_4."""
    import networkx as nx

    from qldpc.experimental.surgery.bridge import _canonical_H_R, _skip_tree_fullrank

    G_nx = nx.complete_graph(4)
    n = 4
    edges = sorted(tuple(sorted(e)) for e in G_nx.edges())
    edge_index_verts = {e: i for i, e in enumerate(edges)}
    G_mat = np.zeros((len(edges), n), dtype=np.int_)
    for (u, v), i in edge_index_verts.items():
        G_mat[i, u] = 1
        G_mat[i, v] = 1

    T_ind, P_ind = _skip_tree_fullrank(G_nx, root=0, edge_index_verts=edge_index_verts)
    H_R = _canonical_H_R(n)

    assert T_ind.shape == (n - 1, len(edges))
    assert P_ind.shape == (n, n)
    # SkipTree key identity: T_ind · G · P_ind == H_R over GF(2)
    product = (T_ind @ G_mat @ P_ind) % 2
    assert np.array_equal(product, H_R), f"got\n{product}\nwant\n{H_R}"
    # Row weight ≤ 3 follows from Swaroop et al. arXiv:2410.03628 Thm 7 even with full-graph paths;
    # column weight ≤ 2 does not (see _skip_tree_fullrank), so K_4 checks it directly.
    assert T_ind.sum(axis=1).max() <= 3
    assert T_ind.sum(axis=0).max() <= 2


def test_build_aux_graph_filters_hyperedges() -> None:
    """F rows of weight >= 3 (hyperedges) are silently skipped; weight-2 rows survive."""
    from qldpc.experimental.surgery.bridge import _build_aux_graph_strict

    incidence = np.array(
        [
            [1, 1, 0, 0, 0],  # weight-2 → edge (0,1)
            [1, 1, 1, 1, 0],  # weight-4 hyperedge → skipped
            [0, 0, 1, 1, 0],  # weight-2 → edge (2,3)
            [0, 0, 0, 1, 1],  # weight-2 → edge (3,4)
        ],
        dtype=np.uint8,
    )
    G_nx, edge_idx = _build_aux_graph_strict(incidence)
    assert set(G_nx.nodes) == {0, 1, 2, 3, 4}
    # Three weight-2 rows → three edges; hyperedge row contributes nothing
    assert G_nx.number_of_edges() == 3
    assert (0, 1) in edge_idx
    assert (2, 3) in edge_idx
    assert (3, 4) in edge_idx
    # Hyperedge would have produced edges (0,1), (0,2), (0,3), (1,2), (1,3), (2,3) but only edges
    # from weight-2 rows are present
    assert (0, 2) not in edge_idx
    assert (0, 3) not in edge_idx
    assert (1, 3) not in edge_idx


def test_build_aux_graph_rejects_weight1_row() -> None:
    """F rows of weight 1 raise ValueError (dangling edge / no-op stabilizer)."""
    from qldpc.experimental.surgery.bridge import _build_aux_graph_strict

    incidence = np.array([[1, 1, 0, 0], [0, 0, 1, 0]], dtype=np.uint8)
    with pytest.raises(ValueError, match=r"weight 1"):
        _build_aux_graph_strict(incidence)


def test_connect_induced_subgraph_no_op_when_connected() -> None:
    """If induced subgraph is already connected, no edges are added."""
    import networkx as nx

    from qldpc.experimental.surgery.bridge import _connect_induced_subgraph

    G_aux = nx.path_graph(4)  # 0-1-2-3
    extra = _connect_induced_subgraph(G_aux, ports=(0, 1, 2, 3))
    assert extra == []
    assert {tuple(sorted(e)) for e in G_aux.edges} == {(0, 1), (1, 2), (2, 3)}


def test_connect_induced_subgraph_adds_edges_to_disconnected_components() -> None:
    """Disconnected induced subgraph gets one bridging edge per missing connection."""
    import networkx as nx

    from qldpc.experimental.surgery.bridge import _connect_induced_subgraph

    # G_aux: 0-1   2-3 (two separate components)
    G_aux = nx.Graph()
    G_aux.add_edges_from([(0, 1), (2, 3)])
    extra = _connect_induced_subgraph(G_aux, ports=(0, 1, 2, 3))
    assert len(extra) == 1  # exactly one bridge needed
    (u, v) = extra[0]
    # Endpoints must come from different original components
    assert {u, v} & {0, 1} and {u, v} & {2, 3}
    # G_aux mutated: induced subgraph now connected
    assert nx.is_connected(G_aux.subgraph((0, 1, 2, 3)))


def test_cellulate_raises_when_port_cycle_has_no_available_chord() -> None:
    """RuntimeError when a port-subgraph cycle exists but every (i, j) pair is already an edge.

    I.e. the port subgraph is complete on those vertices.
    """
    import networkx as nx

    from qldpc.experimental.surgery.bridge import _cellulate_port_subgraph

    # A triangle is complete, so max_len=2 flags its 3-cycle but no chord can be added.
    with pytest.raises(RuntimeError, match=r"No chord found"):
        _cellulate_port_subgraph(nx.complete_graph(3), (0, 1, 2), max_len=2)


def test_cellulate_port_subgraph_breaks_long_port_cycle() -> None:
    """Ports are a strict subset of vertices, with a long cycle on the port subgraph.

    Cellulation breaks the port cycle without inspecting non-port edges elsewhere in G_aux.
    """
    import networkx as nx

    from qldpc.experimental.surgery.bridge import _cellulate_port_subgraph

    G = nx.Graph()
    # 8-cycle on port vertices 0..7
    G.add_edges_from([(i, (i + 1) % 8) for i in range(8)])
    # Non-port "decoration": dangling vertex 100 attached to port 0
    G.add_edge(0, 100)
    ports = tuple(range(8))
    added = _cellulate_port_subgraph(G, ports, max_len=6)
    assert len(added) >= 1
    # All chord endpoints must be ports (cycle vertices are port vertices)
    for u, v in added:
        assert u in ports and v in ports
    # The non-port vertex 100 was not touched
    assert G.has_edge(0, 100)
    # All port-subgraph basis cycles now bounded
    sub = G.subgraph(ports)
    for c in nx.cycle_basis(sub):
        assert len(c) <= 6


def test_cellulate_port_subgraph_skips_non_port_cycle() -> None:
    """Long cycle entirely on non-port vertices is ignored; no edges added."""
    import networkx as nx

    from qldpc.experimental.surgery.bridge import _cellulate_port_subgraph

    G = nx.Graph()
    # Long non-port cycle: 10-11-12-...-17-10 (length 8)
    G.add_edges_from(
        [(10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17), (17, 10)]
    )
    # Short port cycle: triangle on 0,1,2
    G.add_edges_from([(0, 1), (1, 2), (2, 0)])
    ports = (0, 1, 2)
    n_edges_before = G.number_of_edges()
    added = _cellulate_port_subgraph(G, ports, max_len=6)
    assert added == []
    assert G.number_of_edges() == n_edges_before


def test_build_bridge_skiptree_invariant_holds() -> None:
    """T_s · G_s_aug · P_s = H_R for both sides on Steane × Steane."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g_l = build_gadget(code, x, basis=Pauli.X)
    g_r = build_gadget(code, x, basis=Pauli.X)
    bridge = build_bridge(g_l, g_r)
    assert bridge.width == len(g_l.support)
    assert bridge.basis is Pauli.X
    _assert_skiptree_identity(bridge)


def test_build_bridge_rejects_basis_mismatch() -> None:
    """Bridge requires g_l.basis == g_r.basis."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    z = np.asarray(code.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g_l = build_gadget(code, x, basis=Pauli.X)
    g_r = build_gadget(code, z, basis=Pauli.Z)
    with pytest.raises(ValueError, match=r"basis"):
        build_bridge(g_l, g_r)


def test_build_bridge_bb18_hyperedge_and_long_cycle() -> None:
    """End-to-end: Cain bb_18 exercises both a hyperedge in F and a long port-subgraph cycle.

    build_bridge must succeed and produce a merged code with k_merged = k_orig - 1 (intra-code joint
    Z̄_1 ⊗ Z̄_2).

    Two *distinct* Z-logicals are used so that the joint measurement reduces k by exactly 1.
    Z-logical 0 has a weight-4 F row, which is the hyperedge case; the pair together drives the full
    _cellulate_port_subgraph path.
    """
    import sympy

    from qldpc.experimental.surgery import build_bridge, build_gadget
    from qldpc.experimental.surgery.circuit import _stitch_intracode

    # Build gadgets on two distinct Z-logicals of bb_18.
    x, y = sympy.symbols("x y")
    code = codes.BBCode(
        {x: 31, y: 4},
        1 + x**6 * y + x**27,
        y**2 + x**15 * y**3 + x**24,
    )
    z_ops = code.get_logical_ops(Pauli.Z)
    z0 = np.asarray(z_ops[0]).astype(np.uint8)  # hyperedge logical (weight-4 F row)
    z1 = np.asarray(z_ops[1]).astype(np.uint8)  # distinct second logical
    g_l = build_gadget(code, z0, basis=Pauli.Z)
    g_r = build_gadget(code, z1, basis=Pauli.Z)

    # The left gadget carries a hyperedge.
    row_weights = np.asarray(g_l.incidence.sum(axis=1)).ravel().astype(int).tolist()
    assert max(row_weights) >= 4, "fixture must carry a hyperedge (F row of weight >= 4)"

    # Bridge the gadgets, and check the merged code.
    bridge = build_bridge(g_l, g_r)
    merged = _stitch_intracode(g_l, g_r, bridge)
    # Intra-code joint Z̄_1 ⊗ Z̄_2: k_merged == k_orig − 1
    assert merged.dimension == code.dimension - 1
    HX = np.asarray(merged.matrix_x).astype(np.int_)
    HZ = np.asarray(merged.matrix_z).astype(np.int_)
    assert not ((HX @ HZ.T) % 2).any(), "CSS commutation broken on merged code"


def test_adapter_cycle_check_weight_bounded() -> None:
    """Each new cycle-X row has weight <= 8 (SkipTree (3,2) + H_R weight 2).  Basis=Z.

    For basis=Z the new adapter cycle checks are the last w-1 rows of HX, each of the form [T_l |
    T_r | H_R]: at most 3 entries from each SkipTree block and exactly 2 from H_R.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.circuit import _stitch_intracode
    from qldpc.experimental.surgery.gadget import (
        build_gadget,
    )

    data = load_webster_seed_set(0)
    code = build_generalised_bicycle_code(data["l"], data["A"], data["B"])
    # Use Z̄_1 for both sides (intra-code, same logical) — bridge.width = |V_0| = weight of Z̄_1,
    # exercising the maximum-width cellulation path
    x = _webster_z_bar_operator(data, "Z_bar_1")
    g_l = build_gadget(code, x, basis=Pauli.Z)
    g_r = build_gadget(code, x, basis=Pauli.Z)
    bridge = build_bridge(g_l, g_r)
    merged = _stitch_intracode(g_l, g_r, bridge)
    HX = np.asarray(merged.matrix_x).astype(np.int_)
    # basis=Z: new cycle-X-checks are the last (w-1) rows of HX
    new_x_rows = HX[-(bridge.width - 1) :, :]
    max_w = int(new_x_rows.sum(axis=1).max())
    assert max_w <= 8, f"max new cycle-X weight {max_w} > 8"


@pytest.mark.parametrize("basis", [Pauli.X, Pauli.Z])
def test_cellulate_max_len_defaults_to_the_max_basis_stabilizer_weight(
    basis: PauliXZ, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default cap is the larger of the two data codes' measured-basis max row weights.

    The hypergraph-product code is not self-dual -- 5 in X, 6 in Z -- while Steane is 4 in either,
    and the bases put the heavier code on opposite sides, so the resolved cap separates reading the
    complementary matrix, taking the smaller side, and reading one side alone.  The floor of 3 is
    inactive at these weights and has its own test.
    """
    from typing import Any

    from qldpc.experimental.surgery import bridge as bridge_module
    from qldpc.experimental.surgery.gadget import build_gadget

    hgp = codes.HGPCode(codes.RepetitionCode(3), codes.HammingCode(3))
    steane = codes.SteaneCode()
    assert bridge_module._max_basis_stabilizer_weight(hgp, Pauli.X) == 5
    assert bridge_module._max_basis_stabilizer_weight(hgp, Pauli.Z) == 6
    assert bridge_module._max_basis_stabilizer_weight(steane, basis) == 4

    # Heavier code on the left in the X basis, on the right in the Z basis.
    code_l, code_r = (hgp, steane) if basis is Pauli.X else (steane, hgp)
    x_l = np.asarray(code_l.get_logical_ops(basis)[0]).astype(np.uint8)
    x_r = np.asarray(code_r.get_logical_ops(basis)[0]).astype(np.uint8)
    g_l = build_gadget(code_l, x_l, basis=basis)
    g_r = build_gadget(code_r, x_r, basis=basis)

    real_cellulate = bridge_module._cellulate_port_subgraph
    seen: list[int] = []

    def _record(G_aux: Any, ports: tuple[int, ...], *, max_len: int) -> list[tuple[int, int]]:
        seen.append(max_len)
        return real_cellulate(G_aux, ports, max_len=max_len)

    monkeypatch.setattr(bridge_module, "_cellulate_port_subgraph", _record)

    expected = 5 if basis is Pauli.X else 6
    bridge_module.build_bridge(g_l, g_r)
    assert seen == [expected, expected]

    seen.clear()
    bridge_module.build_bridge(g_l, g_r, cellulate_max_len=7)
    assert seen == [7, 7]


def test_cellulate_max_len_default_is_floored_at_3() -> None:
    """The derived default never drops below 3, which every port subgraph can meet.

    Every H_X row of this [[6,1]] code has weight 2, so the cap read off the code is 2 -- shorter
    than the 3-cycle its port subgraph carries, and a 3-cycle has no chord to split.  A cap of 2
    therefore fails, and the default succeeds only because of the floor.
    """
    from qldpc.experimental.surgery import bridge as bridge_module
    from qldpc.experimental.surgery.gadget import build_gadget

    matrix_x = np.array([[0, 0, 1, 0, 1, 0], [1, 0, 0, 0, 0, 1], [0, 1, 0, 0, 1, 0]])
    matrix_z = np.array([[0, 1, 1, 1, 1, 0], [1, 1, 1, 0, 1, 1], [1, 0, 0, 1, 0, 1]])
    code = codes.CSSCode(matrix_x, matrix_z)
    assert bridge_module._max_basis_stabilizer_weight(code, Pauli.X) == 2

    x = np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8)
    gadget = build_gadget(code, x, basis=Pauli.X)
    assert len(gadget.support) == 3

    with pytest.raises(RuntimeError, match="No chord found"):
        bridge_module.build_bridge(gadget, gadget, cellulate_max_len=2)
    bridge = bridge_module.build_bridge(gadget, gadget)
    assert bridge.width == 3

    # The floor is exactly 3.  The H_X rows of this [[8,2]] code also have weight 2, and its port
    # subgraph carries a cycle that a cap of 3 splits with a chord but a cap of 4 does not.
    matrix_x = np.array(
        [[1, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1, 1]]
    )
    matrix_z = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1, 1],
            [0, 1, 1, 0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0, 1, 0, 0],
            [1, 0, 0, 1, 1, 0, 1, 1],
        ]
    )
    x = np.array([0, 1, 1, 1, 0, 0, 0, 1], dtype=np.uint8)
    gadget = build_gadget(codes.CSSCode(matrix_x, matrix_z), x, basis=Pauli.X)
    default_rows = bridge_module.build_bridge(gadget, gadget).g_l_aug.incidence.shape[0]
    capped = bridge_module.build_bridge(gadget, gadget, cellulate_max_len=4)
    assert default_rows > capped.g_l_aug.incidence.shape[0]


def test_cellulate_max_len_default_reads_an_empty_measured_basis_as_zero() -> None:
    """A code with no measured-basis checks contributes 0 to the derived cap, not an error.

    Only the complementary basis feeds the auxiliary graph the cap governs, so such a code bridges
    normally -- on the floor of 3.
    """
    from qldpc.experimental.surgery import bridge as bridge_module
    from qldpc.experimental.surgery.gadget import build_gadget

    matrix_z = np.array([[1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]])
    code = codes.CSSCode(np.zeros((0, 6), dtype=int), matrix_z)
    assert bridge_module._max_basis_stabilizer_weight(code, Pauli.X) == 0

    x = np.asarray(code.get_logical_ops(Pauli.X)[2]).astype(np.uint8)
    gadget = build_gadget(code, x, basis=Pauli.X)
    bridge = bridge_module.build_bridge(gadget, gadget)
    assert bridge.width == len(gadget.support)


def test_canonical_H_R_rejects_w_below_2() -> None:
    """_canonical_H_R(w=1) raises (rep-code needs w >= 2)."""
    from qldpc.experimental.surgery.bridge import _canonical_H_R

    with pytest.raises(ValueError, match="w >= 2"):
        _canonical_H_R(1)


def test_skip_tree_fullrank_defaults_edge_index_when_omitted() -> None:
    """_skip_tree_fullrank indexes edges by default in the order of the graph's ``edges()``.

    With edge_index_verts=None, the result matches that of an explicit index in the order of
    ``G_nx.edges()``.
    """
    import networkx as nx

    from qldpc.experimental.surgery.bridge import _skip_tree_fullrank

    G_nx = nx.complete_graph(4)
    T_explicit, P_explicit = _skip_tree_fullrank(
        G_nx,
        root=0,
        edge_index_verts={tuple(sorted(e)): i for i, e in enumerate(G_nx.edges())},
    )
    T_default, P_default = _skip_tree_fullrank(G_nx, root=0)
    assert np.array_equal(T_default, T_explicit)
    assert np.array_equal(P_default, P_explicit)


def test_build_bridge_rejects_width_below_2() -> None:
    """build_bridge rejects port subsets that intersect to width < 2."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(ValueError, match="width must be >= 2"):
        build_bridge(g, g, port_subset_l=(0,), port_subset_r=(0,))


def test_build_bridge_rejects_spanning_tree_root_out_of_range_left() -> None:
    """build_bridge rejects spanning_tree_root_l outside [0, width)."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(ValueError, match="spanning_tree_root_l=99"):
        build_bridge(g, g, spanning_tree_root_l=99)


def test_build_bridge_rejects_spanning_tree_root_out_of_range_right() -> None:
    """build_bridge rejects spanning_tree_root_r outside [0, width)."""
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    with pytest.raises(ValueError, match="spanning_tree_root_r=99"):
        build_bridge(g, g, spanning_tree_root_r=99)


def _bb_72_12() -> codes.BBCode:
    """Bravyi et al. arXiv:2308.07915 `[[72, 12]]` bivariate-bicycle code (cheeger h<1)."""
    import sympy

    xs, ys = sympy.symbols("x y")
    return codes.BBCode({xs: 6, ys: 6}, xs**3 + ys + ys**2, ys**3 + xs + xs**2)


def test_build_bridge_skiptree_invariant_holds_after_boost() -> None:
    """T_s · F_aug · P_s = H_R must hold even when g_l/g_r are boosted.

    The boost adds κ' rows to g.incidence, so g_l_aug must be rebuilt from the boosted incidence:
    SkipTree computes T_l against the boosted G_aux, and embedding it into an unboosted
    g_l_aug.incidence would zero the tree edges running through boost-κ'.  That breaks the
    invariant, which makes the joint code's cycle stabilizers wrong and leaves a non-deterministic
    detector in the joint PPM DEM.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.cheeger import boost_gadget
    from qldpc.experimental.surgery.circuit import build_joint_ppm_circuit
    from qldpc.experimental.surgery.gadget import build_gadget

    z = np.asarray(_bb_72_12().get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g_l_raw = build_gadget(_bb_72_12(), z, basis=Pauli.Z)
    g_r_raw = build_gadget(_bb_72_12(), z, basis=Pauli.Z)
    g_l = boost_gadget(g_l_raw, method="combinatorial", target=1.0, max_extra_qubits=20, seed=3)
    g_r = boost_gadget(g_r_raw, method="combinatorial", target=1.0, max_extra_qubits=20, seed=3)
    assert g_l.incidence.shape[0] > g_l_raw.incidence.shape[0], "boost should add κ' rows"
    bridge = build_bridge(g_l, g_r)
    _assert_skiptree_identity(bridge)

    # a joint PPM built from the boosted gadgets has deterministic detectors
    circuit, _ = build_joint_ppm_circuit(g_l, g_r, bridge, shared_data=False, rounds=1)
    circuit.detector_error_model()


def _bb_36_8() -> codes.BBCode:
    """BBCode (l=3, m=6) [[36, 8]] — has *duplicate* weight-2 incidence rows.

    When restricted to Z̄_0, this exercises _run_skiptree_on_port_subgraph's duplicate-edge guard.
    """
    import sympy

    xs, ys = sympy.symbols("x y")
    return codes.BBCode({xs: 3, ys: 6}, xs**3 + ys + ys**2, ys**3 + xs + xs**2)


def test_build_bridge_skiptree_invariant_holds_with_duplicate_incidence_rows() -> None:
    """T_s · F_aug · P_s = H_R must hold when F_aug has duplicate weight-2 rows.

    BBCode [[36, 8]] restricted to Z̄_0 has h(F)=1 (no boost needed) but the restricted incidence
    has two κ rows sharing the same (u, v) support, which _build_aux_graph_strict dedups to one
    G_aux edge.  Each duplicate κ row therefore needs its own T_relab column: sharing one column
    makes their contributions to T · F_aug cancel mod 2, which breaks the invariant, makes the joint
    code's cycle stabilizer anti-commute with the gauge, and leaves a non-deterministic detector.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.gadget import build_gadget

    code_l = _bb_36_8()
    code_r = _bb_36_8()
    z = np.asarray(code_l.get_logical_ops(Pauli.Z)[0]).astype(np.uint8)
    g_l = build_gadget(code_l, z, basis=Pauli.Z)
    g_r = build_gadget(code_r, z, basis=Pauli.Z)
    inc = g_l.incidence.astype(np.int_)
    assert inc.shape[0] > np.unique(inc, axis=0).shape[0], (
        "test premise broken: BB [[36, 8]] restricted incidence should have duplicates"
    )
    bridge = build_bridge(g_l, g_r)
    _assert_skiptree_identity(bridge)


@pytest.mark.parametrize("oversized_side", ["l", "r"])
def test_build_bridge_rejects_oversized_explicit_port_subset(oversized_side: str) -> None:
    """An explicit port subset longer than the bridge width is rejected, not silently truncated.

    Truncating to the narrower side is intended when both subsets are defaulted, but dropping ports
    the caller named is a silent change of request.  Each side carries its own check, so both are
    exercised.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    n_ports = len(g.support)
    assert n_ports >= 3, f"fixture needs >= 3 ports, got {n_ports}"

    full = tuple(range(n_ports))
    short = tuple(range(n_ports - 1))
    subset_l, subset_r = (full, short) if oversized_side == "l" else (short, full)
    with pytest.raises(ValueError, match=f"port_subset_{oversized_side} lists"):
        build_bridge(g, g, port_subset_l=subset_l, port_subset_r=subset_r)


def test_build_bridge_accepts_explicit_port_subsets_of_equal_length() -> None:
    """Explicit port subsets exactly as long as the width are accepted.

    Only a subset that would lose a named port is rejected, so the equal-length case — the remedy
    the error message recommends — has to go through.
    """
    from qldpc.experimental.surgery.bridge import build_bridge
    from qldpc.experimental.surgery.gadget import build_gadget

    code = codes.SteaneCode()
    x = np.asarray(code.get_logical_ops(Pauli.X)[0]).astype(np.uint8)
    g = build_gadget(code, x, basis=Pauli.X)
    ports = tuple(range(len(g.support)))

    bridge = build_bridge(g, g, port_subset_l=ports, port_subset_r=ports)
    assert bridge.width == len(ports)


def _assert_skiptree_identity(bridge: Bridge) -> None:
    """Assert the SkipTree identity T_s · F_s_aug · P_s = H_R over GF(2) on both sides.

    F_s_aug is the augmented incidence (rows are ancilla edges, columns are support vertices), and
    P_s[v, k] = 1 iff v is a port carrying label k.
    """
    for side in ("l", "r"):
        T = getattr(bridge, f"T_{side}")
        adjacency = getattr(bridge, f"g_{side}_aug").incidence.astype(np.int_)
        P = np.zeros((adjacency.shape[1], bridge.width), dtype=np.int_)
        for v_idx, label in enumerate(getattr(bridge, f"label_{side}")):
            if label >= 0:
                P[v_idx, label] = 1
        lhs = (T @ adjacency @ P) % 2
        assert np.array_equal(lhs, bridge.H_R), f"side {side}:\n{lhs}\nvs\n{bridge.H_R}"
