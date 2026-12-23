# SPDX-License-Identifier: Apache-2.0

"""Cheeger and distance boost transformations for surgery gadgets.

References:
    Webster, Smith, Cohen arXiv:2511.15989 — boundary Cheeger constant (§II A Def 1); reaches h = 1
        by an O(n)-edge augmentation (Table I's "+n" column).

    Cross et al. arXiv:2407.18393 — Cheeger-based distance preservation (§3.3 Thm 6).

    Williamson & Yoder arXiv:2410.02213 — augmenting the auxiliary graph to preserve distance:
        random edges until h(G) ≥ 1 (proof of Thm 3 step 2), with d* ≥ min(h(G), 1)·d (Methods
        Lemma 2), and BP+OSD-screened random augmentation (Suppl. "BB code examples — Gross
        code").  That paper has no numbered sections.  The greedy worst-cut search here is neither
        paper's.
"""

from __future__ import annotations

from typing import Literal

import galois
import numpy as np

from qldpc.codes.common import CSSCode
from qldpc.objects import Pauli

from .construction import _validate_logical_loss, _validate_measured_span
from .gadget import GadgetLayout

####################################################################################################
# Cheeger constants and gadget boosts


def cheeger_constant(g: GadgetLayout) -> float:
    """Exact boundary Cheeger constant h(F) of a gadget's F matrix.

    gadget notation: F → incidence; V_0 → support (Webster-Smith-Cohen arXiv:2511.15989 §II A Def 1
    / Cross et al. arXiv:2407.18393 Def 3).

    Computed exactly by Gray-code subset enumeration, which is tractable only for ``|V_0|`` ≤ 26.

    Cross et al. arXiv:2407.18393 §3.3 Thm 6 concludes d_merged ≥ d_data when an L-layer ancilla
    system satisfies ceil(L/2) ≥ 1/h, which at the L=1 gadgets built here reduces to h ≥ 1.  Below 1
    the gadget falls outside the theorem, where distance may degrade; consider
    ``boost_gadget(g, method="combinatorial", target=1.0)``.

    Reaching h ≥ 1 is a screen, not a distance guarantee.  The theorem bounds the merged code
    distance; chained through Thm 11 that gives a phenomenological logical fault distance ≥ d, but
    nothing in the paper bounds the circuit fault distance.  Thm 6 also inherits the irreducibility
    assumption declared in §3.1 and stated in Thm 1 — no other logical of the same type has support
    inside the measured logical's support — which ``build_gadget`` does not check, and nothing here
    verifies its conclusion.  Nor does h track circuit fault distance, so a higher h is not a reason
    to expect a better circuit.

    Raises:
        ValueError: if ``|V_0|`` > 26, beyond which the exact enumeration is infeasible.
    """
    incidence = galois.GF2(np.asarray(g.incidence).astype(int))
    if incidence.shape[1] > 26:
        raise ValueError(
            f"cheeger_constant requires |V_0| ≤ 26 for an exact value; got "
            f"|V_0|={incidence.shape[1]}. Enumeration cost quadruples per additional 2 columns, "
            f"and no bound on h(F) is computed in its place, so no value can be returned; compute "
            f"the exact code distance instead."
        )
    h, _ = _exact_boundary_cheeger(incidence)
    return h


def boost_gadget(
    gadget: GadgetLayout,
    *,
    method: Literal["combinatorial", "distance"],
    target: float,
    seed: int | None = None,
    max_extra_qubits: int | None = None,
    num_trials_per_step: int | None = None,
    decoder_trials: int | None = None,
) -> GadgetLayout:
    """Boost a gadget's Cheeger constant or screen its merged code for a target distance.

    A single logical measurement reduces the number of logical qubits by one.  If the data code
    encodes only one qubit, the merged code has no logical distance to screen.  Use the
    combinatorial method to target a Cheeger constant instead.

    Args:
        gadget: a GadgetLayout from build_gadget.
        method: 'combinatorial' | 'distance'.
        target: A finite positive Cheeger constant for the combinatorial method.  The distance
            method rounds a finite target of at least 1 down to an integer.
        seed: RNG seed.
        max_extra_qubits: cap on new ancillas.  Defaults to 50 for the combinatorial method and 30
            for the distance method.
        num_trials_per_step: distance-method random augmentations per ancilla count.  Defaults
            to 20.
        decoder_trials: Number of BP+OSD trials requested separately for the X- and Z-distance
            bounds.  Defaults to 10.

    Returns:
        A new layout with the merged checks rebuilt.  The distance method requires the merged
        checks to measure exactly the requested logical operator.  It screens the merged code
        with a BP+OSD upper bound, so passing the screen does not prove that the distance meets
        the target.

    Raises:
        ValueError: If the gadget is already augmented, the method or target is invalid, or the
            ancilla budget is negative.  The distance method requires positive trial counts and
            at least two logical qubits in the data code.  The combinatorial method accepts no
            trial counts and requires a measured support of at most 26 qubits.
        RuntimeError: No candidate met the requirements of the chosen method within the budget.
            For method='distance', retrying can also succeed, since its screen is not seeded.
    """
    if gadget.is_augmented:
        raise ValueError(
            "boost_gadget requires an unaugmented layout returned directly by build_gadget; "
            "chaining boosts is not supported."
        )
    if not 0 < target < np.inf:
        raise ValueError(f"target must be finite and positive, got {target}.")

    if method == "combinatorial":
        if num_trials_per_step is not None or decoder_trials is not None:
            raise ValueError(
                "num_trials_per_step and decoder_trials apply only to method='distance'."
            )
        return _boost_gadget_cheeger_combinatorial(
            gadget,
            target_h=target,
            max_extra_qubits=50 if max_extra_qubits is None else max_extra_qubits,
            seed=seed,
        )
    if method == "distance":
        if target < 1:
            raise ValueError(
                f"target must be at least 1 for method='distance', which casts it with int(), "
                f"got {target}."
            )
        return _boost_gadget_distance(
            gadget,
            target_distance=int(target),
            max_extra_qubits=30 if max_extra_qubits is None else max_extra_qubits,
            num_trials_per_step=20 if num_trials_per_step is None else num_trials_per_step,
            decoder_trials=10 if decoder_trials is None else decoder_trials,
            seed=seed,
        )
    raise ValueError(f"unknown method: {method!r}. Allowed: 'combinatorial', 'distance'.")


####################################################################################################
# helper methods


def _exact_boundary_cheeger(incidence: galois.FieldArray) -> tuple[float, np.ndarray]:
    """Exact boundary Cheeger constant of F per Webster §II A Definition 1.

    gadget notation: V → support; C → rows of incidence; F → incidence.

    Backs ``cheeger_constant``, additionally returning the cut that attains h(F).

    For bipartite incidence F: V -> C, the boundary ∂v of v ⊆ V is the subset of C with an odd
    number of neighbours in v, and h(F) = min |∂v| / |v| over the subsets with 1 ≤ |v| ≤ |V|/2.

    Computed by Gray-code enumeration over all subsets v, as a pure-Python loop over bit-packed
    columns; cost quadruples per additional 2 columns, which is what puts the ceiling at |V| = 26.

    Args:
        incidence: GF(2) restriction matrix of shape (|C|, |V|).

    Returns:
        (h, v_star_indicator) where v_star_indicator is a length-|V| binary numpy array marking the
        worst cut.  If |V| < 2, returns (inf, zero vector) — boost is not applicable.

    Raises:
        ValueError: if |V| > 26 (exhaustive enumeration is infeasible).
    """
    incidence_arr = np.asarray(incidence).astype(np.int8)
    _n_C, n_V = incidence_arr.shape
    if n_V < 2:
        return float("inf"), np.zeros(n_V, dtype=np.int8)
    if n_V > 26:
        raise ValueError(
            f"_exact_boundary_cheeger requires |V| ≤ 26; got |V|={n_V}. "
            f"Exact boundary-Cheeger enumeration is infeasible beyond this size."
        )

    # Bit-pack F columns: incidence_col_ints[i] is a Python int with bit r set iff F[r, i] = 1.
    # Boundary as Python int allows O(1) XOR + popcount.
    incidence_col_ints = [
        int.from_bytes(np.packbits(incidence_arr[:, i][::-1]).tobytes()[::-1], "little")
        for i in range(n_V)
    ]
    boundary_int = 0
    subset_mask = 0
    half = n_V // 2
    best_h = float("inf")
    best_mask = 0
    total = 1 << n_V

    for k in range(1, total):
        bit = (k & -k).bit_length() - 1
        subset_mask ^= 1 << bit
        boundary_int ^= incidence_col_ints[bit]
        size = subset_mask.bit_count()
        if 1 <= size <= half:
            cut = boundary_int.bit_count()
            if cut < best_h * size:
                best_h = cut / size
                best_mask = subset_mask

    v_star = np.zeros(n_V, dtype=np.int8)
    for i in range(n_V):
        if best_mask & (1 << i):
            v_star[i] = 1
    return best_h, v_star


def _incidence_pairs(incidence: np.ndarray) -> set[tuple[int, int]]:
    """Column pairs that occur together in at least one incidence row."""
    pairs: set[tuple[int, int]] = set()
    for row in incidence:
        columns = np.flatnonzero(row)
        for index, left in enumerate(columns):
            for right in columns[index + 1 :]:
                pairs.add((int(left), int(right)))
    return pairs


def _augment_incidence_with_random_edges(
    incidence_base: np.ndarray,
    n_new_edges: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Add n_new_edges random degree-2 rows to F.

    Each new row connects two distinct columns not already directly connected via another existing
    row.  That restricts the search to simple-graph augmentations, narrower than the multi-graph
    ones Williamson & Yoder allow — their two-gross solution doubles an edge.

    Returns None if a collision-free sample could not be drawn within the attempt budget.
    """
    incidence = incidence_base.copy()
    n_X = incidence.shape[1]
    if n_X < 2:
        return None

    pairs = _incidence_pairs(incidence)
    new_rows: list[np.ndarray] = []
    for _ in range(n_new_edges):
        candidate = None
        for _attempt in range(n_X * 4):
            i, j = sorted(int(x) for x in rng.choice(n_X, 2, replace=False))
            if (i, j) not in pairs:
                candidate = (i, j)
                break
        if candidate is None:
            return None
        pairs.add(candidate)
        row = np.zeros(n_X, dtype=np.int_)
        row[candidate[0]] = 1
        row[candidate[1]] = 1
        new_rows.append(row)
    if not new_rows:
        return incidence
    return np.vstack([incidence, np.stack(new_rows)])


def _boost_gadget_cheeger_combinatorial(
    g: GadgetLayout,
    *,
    target_h: float = 1.0,
    max_extra_qubits: int = 50,
    seed: int | None = None,
) -> GadgetLayout:
    """Greedy combinatorial Cheeger boost toward a target h(F).

    gadget notation: F → incidence; V_0 → support; κ → ancilla.

    Computes the exact boundary Cheeger constant h(F) via subset enumeration (Webster Def 1 / Cross
    Def 3).  When h < target_h, identifies the worst cut v* and adds a κ qubit (degree-2 row of F)
    with one endpoint in v* and one outside, which monotonically increases |∂v*| by 1 without
    decreasing any other |∂v|.

    Reaching target_h = 1.0 meets the h >= 1 condition of Cross et al. arXiv:2407.18393 §3.3 Thm 6
    at L=1; see ``cheeger_constant`` for what that does and does not establish.  Unlike
    ``cheeger_constant``, this buffers every enumerated subset, so memory grows with |V_0| as well
    as time.

    Args:
        g: input gadget produced by build_gadget.
        target_h: Cheeger target.  Default 1.0 (Cross Thm 6 threshold).
        max_extra_qubits: cap on additions.  Default 50.
        seed: RNG seed for tie-breaking in edge selection.

    Returns:
        A new GadgetLayout with F augmented and its merged checks rebuilt symmetrically in X/Z.  Its
        h(F) >= target_h when ``g`` came from build_gadget.

    Raises:
        ValueError: |V_0| > 26 (enumeration infeasible) or target_h <= 0.
        RuntimeError: target_h could not be reached, either within max_extra_qubits or at all.
    """
    if target_h <= 0:
        raise ValueError(f"target_h must be positive, got {target_h}.")
    if max_extra_qubits < 0:
        raise ValueError(f"max_extra_qubits must be >= 0, got {max_extra_qubits}.")

    rng = np.random.default_rng(seed)
    incidence = np.asarray(g.incidence).astype(np.int_).copy()
    n_orig_rows = incidence.shape[0]
    n_V = incidence.shape[1]
    if n_V > 26:
        raise ValueError(
            f"|V_0| = {n_V} > 26; exact Cheeger enumeration infeasible. "
            "For data codes with at least two logical qubits, consider method='distance' instead."
        )
    if n_V < 2:
        # F has at most one column, so there is no cut to improve: rebuild the gadget unchanged.
        # Reached whenever the measured support has weight ≤ 1.
        return g.with_added_ancillas(np.zeros((0, n_V), dtype=np.uint8))

    # visit cuts in Gray-code order and cache boundaries for later edge updates
    half = n_V // 2
    incidence_col_ints = [
        int.from_bytes(np.packbits(incidence[:, i][::-1]).tobytes()[::-1], "little")
        for i in range(n_V)
    ]
    total = 1 << n_V
    masks_buf: list[int] = []
    sizes_buf: list[int] = []
    cuts_buf: list[int] = []
    boundary_int = 0
    subset_mask = 0
    for k in range(1, total):
        bit = (k & -k).bit_length() - 1
        subset_mask ^= 1 << bit
        boundary_int ^= incidence_col_ints[bit]
        size = subset_mask.bit_count()
        if 1 <= size <= half:
            masks_buf.append(subset_mask)
            sizes_buf.append(size)
            cuts_buf.append(boundary_int.bit_count())

    masks = np.array(masks_buf, dtype=np.uint64)
    sizes = np.array(sizes_buf, dtype=np.int32)
    cuts = np.array(cuts_buf, dtype=np.int32)

    extra = 0
    exhausted_pairs = False
    while True:
        h_num = cuts.astype(np.int64)
        h_den = sizes.astype(np.int64)
        idx = int(np.argmin(h_num / h_den))
        h = float(h_num[idx] / h_den[idx])
        worst_mask = int(masks[idx])

        if h >= target_h:
            break
        if extra >= max_extra_qubits:
            break

        # Both sides are non-empty: worst_mask comes from the enumeration above, which only kept
        # subsets with 1 <= |v| <= n_V // 2, and n_V >= 2 here.
        v_star_arr = np.array([(worst_mask >> i) & 1 for i in range(n_V)], dtype=np.int8)
        inside = np.flatnonzero(v_star_arr).tolist()
        outside = np.flatnonzero(1 - v_star_arr).tolist()

        rng.shuffle(inside)
        rng.shuffle(outside)
        pairs = _incidence_pairs(incidence)
        chosen = None
        for i in inside:
            for j in outside:
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in pairs:
                    chosen = (a, b)
                    break
            if chosen is not None:
                break
        if chosen is None:
            # Every pair spanning the cut already shares a row of F -- one weight-4 row blocks all
            # six of its pairs.
            exhausted_pairs = True
            break

        new_row = np.zeros(n_V, dtype=np.int_)
        new_row[chosen[0]] = 1
        new_row[chosen[1]] = 1
        incidence = np.vstack([incidence, new_row])
        extra += 1

        bit_i = ((masks >> chosen[0]) & np.uint64(1)).astype(np.int32)
        bit_j = ((masks >> chosen[1]) & np.uint64(1)).astype(np.int32)
        cuts += bit_i ^ bit_j

    if h < target_h:
        if exhausted_pairs:
            reason = (
                "every pair spanning the worst cut already shares a row of F, and the search adds "
                "no second row on a pair it already spans, so a larger budget would not help. "
                "Lower the target"
            )
        else:
            reason = (
                f"the budget of max_extra_qubits={max_extra_qubits} is spent. Increase it or lower "
                f"the target"
            )
        raise RuntimeError(
            f"combinatorial boost could not reach target_h={target_h} (reached h={h}): {reason}."
        )
    incidence_extra = incidence[n_orig_rows:].astype(np.uint8)
    return g.with_added_ancillas(incidence_extra)


def _boost_gadget_distance(
    g: GadgetLayout,
    *,
    target_distance: int,
    max_extra_qubits: int = 30,
    num_trials_per_step: int = 20,
    decoder_trials: int = 10,
    seed: int | None = None,
) -> GadgetLayout:
    """Distance-screened gadget boost (Williamson & Yoder arXiv:2410.02213).

    gadget notation: F → incidence; κ' → new ancilla qubits.

    Try the bare gadget, then add random batches of degree-2 edges to F in order of increasing
    batch size.  Discard candidates that do not measure exactly the requested logical operator.
    For the rest, reject a candidate if a BP+OSD upper bound on the merged code's X- or Z-distance
    falls below the target, as in the paper's supplement, "BB code examples — Gross code".

    Args:
        g: input gadget produced by build_gadget.
        target_distance: Minimum acceptable upper bound on each distance.
        max_extra_qubits: cap on number of new κ' qubits to consider.
        num_trials_per_step: random augmentations per n_extra value.
        decoder_trials: trials for each get_distance_bound_with_decoder call.
        seed: RNG seed for the edge sampling only.  The BP+OSD screen is unseeded, so identical
            calls with the same seed can differ in outcome.

    Returns:
        The first layout that measures only the requested logical operator and passes the screen.

    Raises:
        ValueError: If the target or a trial count is nonpositive, the ancilla budget is negative,
            or the measurement would leave no logical qubits.
        RuntimeError: No candidate met both requirements within the budget.
    """
    if target_distance <= 0:
        raise ValueError(f"target_distance must be positive, got {target_distance}.")
    if max_extra_qubits < 0:
        raise ValueError(f"max_extra_qubits must be >= 0, got {max_extra_qubits}.")
    if num_trials_per_step <= 0:
        raise ValueError(f"num_trials_per_step must be positive, got {num_trials_per_step}.")
    if decoder_trials <= 0:
        raise ValueError(f"decoder_trials must be positive, got {decoder_trials}.")
    if g.code.dimension < 2:
        raise ValueError(
            "Distance boosting requires at least two logical qubits in the data code.  "
            "Measuring the only logical qubit leaves no logical distance to screen."
        )

    rng = np.random.default_rng(seed)
    incidence_base = np.asarray(g.incidence).astype(np.int_)
    n_V = incidence_base.shape[1]

    def _passes_screen(layout: GadgetLayout) -> bool:
        # A gadget can measure a product's factors separately.  Adding an edge can prevent this.
        merged = CSSCode(layout.HX_merged, layout.HZ_merged, is_subsystem_code=False)
        try:
            _validate_logical_loss(
                merged,
                input_dimension=g.code.dimension,
                expected_logical_loss=1,
                operation="boost_gadget",
            )
            _validate_measured_span(merged, g.code, g.x, g.basis)
        except ValueError:
            return False

        # Screen the merged code's distance.
        bx = merged.get_distance_bound_with_decoder(Pauli.X, num_trials=decoder_trials)
        if bx < target_distance:
            return False
        bz = merged.get_distance_bound_with_decoder(Pauli.Z, num_trials=decoder_trials)
        return bz >= target_distance

    # n_extra = 0: bare gadget first.
    bare = g.with_added_ancillas(np.zeros((0, n_V), dtype=np.uint8))
    if _passes_screen(bare):
        return bare

    # Try augmentations in order of increasing ancilla count.
    for n_extra in range(1, max_extra_qubits + 1):
        for _trial in range(num_trials_per_step):
            incidence_extra = _augment_incidence_with_random_edges(incidence_base, n_extra, rng)
            if incidence_extra is None:
                continue
            # The sampler returns the full incidence matrix, but the layout takes only new rows.
            incidence_extra_rows = np.asarray(incidence_extra[incidence_base.shape[0] :]).astype(
                np.uint8
            )
            candidate = g.with_added_ancillas(incidence_extra_rows)
            if _passes_screen(candidate):
                return candidate

    raise RuntimeError(
        f"distance boost could not reach target_distance={target_distance} within "
        f"max_extra_qubits={max_extra_qubits}: no candidate measured exactly the requested "
        "logical operator and passed the BP+OSD screen."
    )
