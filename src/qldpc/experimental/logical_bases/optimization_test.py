# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the search for complete bases of logical operators with low weights."""

import itertools
from collections.abc import Callable, Sequence
from typing import Any, Literal
from unittest import mock

import galois
import numpy as np
import pytest

from qldpc import codes
from qldpc.objects import Pauli, PauliXZ

from . import optimization
from .conftest import get_class, get_class_weights
from .evaluation import evaluate_logical_ops
from .lightest_basis import LightestLogicalBasis, get_lightest_logical_basis
from .optimization import OptimizedLogicalBasis, _ClassSearch, optimize_logical_basis

# a [[7, 3]] code whose optimal complete basis is heavier than its lightest bases
_PAIRED_CHECKS = (
    [[0, 1, 0, 0, 0, 0, 1], [1, 1, 0, 1, 0, 0, 1]],
    [[1, 0, 1, 1, 0, 1, 0], [0, 1, 1, 0, 1, 1, 1]],
)


# an [[8, 3]] code on which _count_perturbation_searches (seed 0) rejects a draw before using up its
# budget
_REJECTING_CHECKS = (
    [[1, 1, 1, 0, 0, 1, 0, 0]],
    [
        [1, 0, 0, 0, 1, 1, 1, 0],
        [1, 1, 0, 1, 1, 0, 0, 1],
        [0, 1, 1, 1, 1, 0, 0, 0],
        [1, 0, 0, 1, 1, 1, 0, 0],
    ],
)


@pytest.fixture
def paired_code() -> codes.CSSCode:
    """A [[7, 3]] code whose optimal complete basis is heavier than its lightest bases."""
    return codes.CSSCode(*_PAIRED_CHECKS)


def _max_weight(weights_x: Sequence[int], weights_z: Sequence[int]) -> tuple[int, ...]:
    """All weights in decreasing order."""
    return tuple(sorted([*weights_x, *weights_z], reverse=True))


def _total_weight(weights_x: Sequence[int], weights_z: Sequence[int]) -> tuple[int, ...]:
    """The total weight, then all weights in decreasing order."""
    return (sum(weights_x) + sum(weights_z), *_max_weight(weights_x, weights_z))


def _z_weight(weights_x: Sequence[int], weights_z: Sequence[int]) -> int:
    """The total weight of the Z-type operators only."""
    return sum(weights_z)


@pytest.mark.parametrize(
    "objective, function",
    [("total_weight", _total_weight), (_z_weight, _z_weight)],
)
def test_optimum(
    paired_code: codes.CSSCode,
    objective: Literal["max_weight", "total_weight"] | Callable[..., Any],
    function: Callable[..., Any],
) -> None:
    """The search finds an optimal basis, which pairing makes heavier than the lightest bases."""
    result = optimize_logical_basis(paired_code, objective=objective, seed=0)
    metrics = evaluate_logical_ops(paired_code, result.logical_ops)
    value = function(metrics.x.weights.tolist(), metrics.z.weights.tolist())
    assert value == _get_brute_force_optimum(paired_code, "dressed", function)
    np.testing.assert_array_equal(result.metrics.x.weights, metrics.x.weights)
    np.testing.assert_array_equal(result.metrics.z.weights, metrics.z.weights)

    if callable(objective):
        assert result.lower_bound is None
        # The objective ignores X, but each X operator must still be lightest in its class.
        weights_x = get_class_weights(paired_code, Pauli.X, "dressed")
        for op in result.logical_ops[: paired_code.dimension, : len(paired_code)]:
            assert op.sum() == weights_x[get_class(paired_code, Pauli.X, op)]
    else:
        assert result.lower_bound == _get_lower_bound(paired_code, "dressed", function)
        assert value > result.lower_bound
    assert not result.optimal
    assert result.stop_reason == "patience"


def test_certified_optimum() -> None:
    """The search stops at the lower bound, which proves its result optimal, whatever its budget."""
    code = codes.ToricCode(2)
    with (
        mock.patch.object(
            _ClassSearch, "_improves", autospec=True, side_effect=_ClassSearch._improves
        ) as improves,
        mock.patch.object(
            _ClassSearch, "_perturb", autospec=True, side_effect=_ClassSearch._perturb
        ) as perturb,
    ):
        result = optimize_logical_basis(code)
    assert not improves.called  # the start meets the bound, so the descent tries no move
    assert not perturb.called
    assert result.optimal
    assert result.stop_reason == "optimal"
    assert result.lower_bound == (2, 2, 2, 2)
    metrics = evaluate_logical_ops(code, result.logical_ops)
    assert (metrics.x.max_weight, metrics.z.max_weight) == (2, 2)
    assert optimize_logical_basis(code, max_searches=0).optimal


@pytest.mark.parametrize("logicals", ["dressed", "bare"])
def test_subsystem_code(
    subsystem_code: codes.CSSCode, logicals: Literal["dressed", "bare"]
) -> None:
    """Dressed and bare complete bases of a subsystem code are optimal, and bare ones can be set."""
    result = optimize_logical_basis(subsystem_code, logicals=logicals, seed=0)
    metrics = evaluate_logical_ops(subsystem_code, result.logical_ops, logicals=logicals)
    value = _max_weight(metrics.x.weights.tolist(), metrics.z.weights.tolist())
    assert value == _get_brute_force_optimum(subsystem_code, logicals, _max_weight)
    assert result.lower_bound == _get_lower_bound(subsystem_code, logicals, _max_weight)
    assert result.lower_bound <= value
    assert result.optimal == (value == result.lower_bound)
    if logicals == "bare":
        subsystem_code.set_logical_ops(result.logical_ops.astype(int))


def test_local_optima(paired_code: codes.CSSCode, monkeypatch: pytest.MonkeyPatch) -> None:
    """A descent takes only improving moves, and ends at a basis that no move improves."""
    result = optimize_logical_basis(paired_code, objective=_max_weight, patience=0)
    k, n = paired_code.dimension, len(paired_code)
    classes_x = [get_class(paired_code, Pauli.X, op) for op in result.logical_ops[:k, :n]]
    classes_z = [get_class(paired_code, Pauli.Z, op) for op in result.logical_ops[k:, n:]]
    assert not _get_improving_moves(paired_code, _max_weight, classes_x, classes_z)

    # this descent from the code's own basis needs more than one move, and a descent that judged
    # moves with outdated weights would take a move here that does not lower the objective
    code = codes.CSSCode([[1, 0, 1, 1, 1, 1], [0, 1, 0, 1, 1, 1]], [[0, 1, 1, 0, 1, 0]])
    search = _ClassSearch(code, _max_weight, "dressed", None)
    moves = []
    improves = _ClassSearch._improves

    def record_move(
        self: _ClassSearch, weights_x: Any, weights_z: Any, value: Any, i: int, j: int, *rest: int
    ) -> bool:
        moves.append((i, j, improves(self, weights_x, weights_z, value, i, j, *rest)))
        return moves[-1][2]

    monkeypatch.setattr(_ClassSearch, "_improves", record_move)
    descent_x, descent_z = search._descend([1, 2, 4], [1, 2, 4])
    bits_x = [_to_bits(c, 3) for c in descent_x]
    bits_z = [_to_bits(c, 3) for c in descent_z]
    assert not _get_improving_moves(code, _max_weight, bits_x, bits_z)

    # replay the moves taken, each of which must lower the objective
    weights_x = get_class_weights(code, Pauli.X, "dressed")
    weights_z = get_class_weights(code, Pauli.Z, "dressed")
    replay_x, replay_z = [1, 2, 4], [1, 2, 4]
    taken = [(i, j) for i, j, improved in moves if improved]
    assert len(taken) > 1
    for i, j in taken:
        value = _max_weight(
            [weights_x[_to_bits(c, 3)] for c in replay_x],
            [weights_z[_to_bits(c, 3)] for c in replay_z],
        )
        replay_x[i], replay_z[j] = replay_x[i] ^ replay_x[j], replay_z[j] ^ replay_z[i]
        assert value > _max_weight(
            [weights_x[_to_bits(c, 3)] for c in replay_x],
            [weights_z[_to_bits(c, 3)] for c in replay_z],
        )
    assert (replay_x, replay_z) == (descent_x, descent_z)


def test_patience(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search stops after ``patience`` rounds in a row without improvement."""
    code = codes.CSSCode(
        [[0, 1, 0, 0, 1, 0, 1, 1, 1], [1, 1, 1, 0, 0, 1, 1, 1, 0]],
        [[0, 1, 0, 0, 0, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1, 1, 0, 1]],
    )
    descents = []
    descend = _ClassSearch._descend

    def record_descent(self: _ClassSearch, *args: Any) -> tuple[list[int], list[int]]:
        descents.append(descend(self, *args))
        return descents[-1]

    monkeypatch.setattr(_ClassSearch, "_descend", record_descent)
    patience = 2
    optimize_logical_basis(code, objective=_max_weight, patience=patience, seed=1)

    # score each descent by brute force, and count the rounds since the last improvement
    weights_x = get_class_weights(code, Pauli.X, "dressed")
    weights_z = get_class_weights(code, Pauli.Z, "dressed")
    k = code.dimension
    values = [
        _max_weight(
            [weights_x[_to_bits(c, k)] for c in classes_x],
            [weights_z[_to_bits(c, k)] for c in classes_z],
        )
        for classes_x, classes_z in descents
    ]
    stale_counts = []
    best, stale = values[0], 0
    for value in values[1:]:
        stale = 0 if value < best else stale + 1
        stale_counts.append(stale)
        best = min(best, value)
    assert stale_counts[-1] == patience
    assert max(stale_counts[:-1]) < patience
    assert any(count == 0 for count in stale_counts[1:])  # an improvement after a stale round


def test_budget(paired_code: codes.CSSCode, monkeypatch: pytest.MonkeyPatch) -> None:
    """A budget of searches stops the search early, with the best basis that it found."""
    # the first descent alone runs at least two fewer searches than the whole search, so a budget of
    # one more than the first descent stops the search early
    first_descent = optimize_logical_basis(paired_code, patience=0, seed=0)
    unbounded = optimize_logical_basis(paired_code, seed=0)
    assert first_descent.searches + 1 < unbounded.searches

    budget = first_descent.searches + 1
    searches_before_rounds = []
    perturb = _ClassSearch._perturb

    def record_round(self: _ClassSearch, *args: Any) -> tuple[list[int], list[int]]:
        searches_before_rounds.append(self.searches)
        return perturb(self, *args)

    monkeypatch.setattr(_ClassSearch, "_perturb", record_round)
    result = optimize_logical_basis(paired_code, max_searches=budget, seed=0)
    assert result.stop_reason == "max_searches"
    assert searches_before_rounds and max(searches_before_rounds) < budget
    assert result.searches < unbounded.searches
    values = []
    for basis in [result, first_descent]:
        metrics = evaluate_logical_ops(paired_code, basis.logical_ops)
        values.append(_max_weight(metrics.x.weights.tolist(), metrics.z.weights.tolist()))
    assert values[0] <= values[1]


def test_searches_and_seed(paired_code: codes.CSSCode, pytestconfig: pytest.Config) -> None:
    """The number of searches is counted exactly, and a seed makes the search reproducible."""
    seed = pytestconfig.getoption("randomly_seed")
    original_perturb = _ClassSearch._perturb

    def run() -> tuple[OptimizedLogicalBasis, list[tuple[list[int], list[int]]]]:
        """Search with the seed, and record the classes of every perturbation."""
        recorded = []

        def record(self: _ClassSearch, *args: Any) -> tuple[list[int], list[int]]:
            recorded.append(original_perturb(self, *args))
            return recorded[-1]

        with mock.patch.object(_ClassSearch, "_perturb", record):
            return optimize_logical_basis(paired_code, seed=seed), recorded

    with mock.patch.object(
        optimization,
        "get_distance_from_generators",
        side_effect=optimization.get_distance_from_generators,
    ) as search:
        result, perturbed = run()
    assert result.searches == search.call_count

    # a repeat with the same seed perturbs identically, and so finds the same basis with the same
    # searches
    repeat, repeat_perturbed = run()
    np.testing.assert_array_equal(repeat.logical_ops, result.logical_ops)
    assert repeat.searches == result.searches
    assert perturbed and repeat_perturbed == perturbed


def test_moves(paired_code: codes.CSSCode) -> None:
    """A move is taken exactly when it improves the objective, by the brute-force class weights.

    Starting from the code's own basis, some moves give an operator a class heavier than both
    classes that the move replaces.  No move lowers the Z-type weight here, and some leave it equal,
    so this checks that a tie is not an improvement; ``test_local_optima`` checks improvements.
    """
    weights_x = get_class_weights(paired_code, Pauli.X, "dressed")
    weights_z = get_class_weights(paired_code, Pauli.Z, "dressed")
    search = _ClassSearch(paired_code, _z_weight, "dressed", None)
    classes_x, classes_z = [1, 2, 4], [1, 2, 4]
    current_x = [weights_x[_to_bits(c, 3)] for c in classes_x]
    current_z = [weights_z[_to_bits(c, 3)] for c in classes_z]
    value = _z_weight(current_x, current_z)
    for i, j in itertools.permutations(range(3), 2):
        new_x, new_z = classes_x[i] ^ classes_x[j], classes_z[j] ^ classes_z[i]
        trial_x, trial_z = list(current_x), list(current_z)
        trial_x[i], trial_z[j] = weights_x[_to_bits(new_x, 3)], weights_z[_to_bits(new_z, 3)]
        improves = search._improves(current_x, current_z, value, i, j, new_x, new_z)
        assert improves == (_z_weight(trial_x, trial_z) < value)


def test_descent_stops_when_out_of_searches(paired_code: codes.CSSCode) -> None:
    """A descent tries no move once the search has used up its budget of distance searches."""
    unbudgeted = _record_descent(paired_code, budgeted=False)
    budgeted = _record_descent(paired_code, budgeted=True)
    assert budgeted and not any(budgeted)
    assert len(budgeted) < len(unbudgeted)  # the budget cut the descent short


def test_perturbation_stops_when_out_of_searches() -> None:
    """A perturbation draws no move once the search has used up its budget of distance searches.

    Each random draw searches at most the two classes that it would change, so a perturbation that
    checks the budget before each draw runs at most one search more than its budget, even when it
    rejects draws.
    """
    code = codes.CSSCode(*_REJECTING_CHECKS)
    unbudgeted, budget = _count_perturbation_searches(code, budgeted=False)
    budgeted, _ = _count_perturbation_searches(code, budgeted=True)
    assert budgeted <= budget + 1
    assert unbudgeted > budget + 1  # without the budget, the perturbation runs further


@pytest.mark.parametrize(
    "swap, objective", [(False, "max_weight"), (True, "max_weight"), (False, _z_weight)]
)
def test_start(swap: bool, objective: Literal["max_weight"] | Callable[..., int]) -> None:
    """Even with no budget for moves, the search breaks ties in maximum weight by the objective."""
    # The code's own basis has two weight-three classes.  Completing a lightest X-type basis
    # leaves only one, but completing a lightest Z-type basis gives a smaller total Z-type weight.
    # Swapping the checks and operators exchanges the roles of X and Z.
    code = codes.CSSCode(*(_PAIRED_CHECKS[::-1] if swap else _PAIRED_CHECKS))
    e = np.eye(len(code), dtype=int)
    set_ops = code.set_logical_ops_x if swap else code.set_logical_ops_z
    set_ops(np.array([e[4], e[5], e[1] + e[6]]))
    lightest_x = get_lightest_logical_basis(code, Pauli.X)
    lightest_z = get_lightest_logical_basis(code, Pauli.Z)
    starts = _get_start_weights(code, lightest_x, lightest_z)
    assert {max(x + z) for x, z in starts} == {3}

    result = optimize_logical_basis(code, objective=objective, max_searches=0)
    metrics = evaluate_logical_ops(code, result.logical_ops)
    function = _max_weight if objective == "max_weight" else _z_weight
    assert function(metrics.x.weights.tolist(), metrics.z.weights.tolist()) == min(
        function(x, z) for x, z in starts
    )


def test_start_by_max_weight() -> None:
    """The start has the smallest maximum weight, even if another start has a better objective."""
    code, lightest_x, lightest_z = _get_unique_start()
    starts = _get_start_weights(code, lightest_x, lightest_z)
    scores = [(max(x + z), sum(z)) for x, z in starts]
    assert min(scores) == (2, 8)
    assert (3, 7) in scores

    search = _ClassSearch(code, _z_weight, "dressed", None)
    classes_x, classes_z = search._get_start(lightest_x, lightest_z)
    metrics = evaluate_logical_ops(code, search.get_logical_ops(classes_x, classes_z))
    assert (max(metrics.x.max_weight, metrics.z.max_weight), metrics.z.total_weight) == min(scores)


def test_special_inputs() -> None:
    """Edge cases: no logical qubits, invalid arguments, and incomparable objective values."""
    code = codes.CSSCode([[1, 1]], [[1, 1]])
    result = optimize_logical_basis(code, objective=_z_weight)
    assert result.logical_ops.shape == (0, 4)
    assert result.optimal
    assert result.lower_bound == 0

    with pytest.raises(ValueError, match="objective"):
        optimize_logical_basis(code, objective="load")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nonnegative"):
        optimize_logical_basis(code, patience=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        optimize_logical_basis(code, max_searches=-1)

    # A unique start and no budget for moves avoid comparing objective values.  A value of None
    # does not prove optimality just because the lower bound is also None.
    code, lightest_x, lightest_z = _get_unique_start()
    search = _ClassSearch(code, lambda *weights: None, "dressed", 0)
    _, _, reason = search.run(lightest_x, lightest_z, patience=0, rng=np.random.default_rng(0))
    assert reason == "max_searches"


def _get_unique_start() -> tuple[codes.CSSCode, LightestLogicalBasis, LightestLogicalBasis]:
    """A code whose own basis has a smaller maximum weight than either completed start."""
    # Each type has just one weight-one operator.  Choose three independent weight-two operators
    # to complete each lightest basis so that its dual needs a weight-three operator.
    code = codes.CSSCode([[0, 1, 1, 1, 1, 1]], [[1, 0, 1, 1, 1, 1]])
    e = np.eye(len(code), dtype=np.uint8)
    code.set_logical_ops_x((e[0] + e[2:]).astype(int))
    lightest_x = LightestLogicalBasis(np.array([e[1], e[0] + e[2], e[3] + e[4], e[3] + e[5]]))
    lightest_z = LightestLogicalBasis(np.array([e[0], e[1] + e[2], e[3] + e[4], e[3] + e[5]]))
    return code, lightest_x, lightest_z


def _record_descent(code: codes.CSSCode, budgeted: bool) -> list[bool]:
    """Descend from the code's basis, and record before each move whether a budget is used up."""
    search, budget = _get_search_with_budget(code, budgeted)

    # pass moves through, recording before each one whether the budget is used up
    out_of_searches = []
    improves = search._improves

    def record_move(*args: Any) -> bool:
        out_of_searches.append(search.searches >= budget)
        return improves(*args)

    with mock.patch.object(search, "_improves", side_effect=record_move):
        search._descend([1, 2, 4], [1, 2, 4])
    return out_of_searches


def _count_perturbation_searches(code: codes.CSSCode, budgeted: bool) -> tuple[int, int]:
    """Perturb the code's basis, and return the total number of searches run, and a budget."""
    search, budget = _get_search_with_budget(code, budgeted)
    search._perturb([1, 2, 4], [1, 2, 4], np.random.default_rng(0))
    return search.searches, budget


def _get_search_with_budget(code: codes.CSSCode, budgeted: bool) -> tuple[_ClassSearch, int]:
    """A search that knows the weights of the code's basis, and a budget for it.

    The budget allows one search more than finding those weights took, and the search has it only if
    ``budgeted``.
    """
    search = _ClassSearch(code, _max_weight, "dressed", None)
    search._get_value([1, 2, 4], [1, 2, 4])
    budget = search.searches + 1
    if budgeted:
        search.max_searches = budget
    return search, budget


def _get_start_weights(
    code: codes.CSSCode, lightest_x: LightestLogicalBasis, lightest_z: LightestLogicalBasis
) -> list[tuple[list[int], list[int]]]:
    """The weights of all three starts, by pairing classes and enumerating their operators."""
    weights_x = get_class_weights(code, Pauli.X, "dressed")
    weights_z = get_class_weights(code, Pauli.Z, "dressed")
    own = np.eye(code.dimension, dtype=int)
    starts = [(own, own)]
    bases: list[tuple[PauliXZ, LightestLogicalBasis]] = [
        (Pauli.X, lightest_x),
        (Pauli.Z, lightest_z),
    ]
    for pauli, basis in bases:
        classes = np.array([get_class(code, pauli, op) for op in basis.logical_ops])
        duals = np.asarray(np.linalg.inv(galois.GF2(classes)).T, dtype=int)
        starts.append((classes, duals) if pauli is Pauli.X else (duals, classes))
    return [
        ([weights_x[tuple(c)] for c in classes_x], [weights_z[tuple(c)] for c in classes_z])
        for classes_x, classes_z in starts
    ]


def _get_lower_bound(
    code: codes.CSSCode, logicals: Literal["dressed", "bare"], function: Callable[..., Any]
) -> Any:
    """The objective of the lightest bases of the two Pauli types."""
    lightest_x = get_lightest_logical_basis(code, Pauli.X, logicals=logicals)
    lightest_z = get_lightest_logical_basis(code, Pauli.Z, logicals=logicals)
    return function(lightest_x.weights.tolist(), lightest_z.weights.tolist())


def _get_brute_force_optimum(
    code: codes.CSSCode, logicals: Literal["dressed", "bare"], function: Callable[..., Any]
) -> Any:
    """The best value of an objective over all complete bases, by enumerating class bases."""
    weights_x = get_class_weights(code, Pauli.X, logicals)
    weights_z = get_class_weights(code, Pauli.Z, logicals)
    k = code.dimension
    best = None
    for classes in itertools.product(list(weights_x), repeat=k):
        matrix = galois.GF2(np.array(classes, dtype=int).reshape(k, k))
        if np.linalg.matrix_rank(matrix) < k:
            continue
        duals = [tuple(int(bit) for bit in column) for column in np.linalg.inv(matrix).T]
        value = function([weights_x[c] for c in classes], [weights_z[c] for c in duals])
        best = value if best is None or value < best else best
    return best


def _get_improving_moves(
    code: codes.CSSCode,
    function: Callable[..., Any],
    classes_x: Sequence[tuple[int, ...]],
    classes_z: Sequence[tuple[int, ...]],
) -> list[tuple[int, int]]:
    """The moves that improve a class basis, by the brute-force class weights."""
    weights_x = get_class_weights(code, Pauli.X, "dressed")
    weights_z = get_class_weights(code, Pauli.Z, "dressed")
    current_x = [weights_x[c] for c in classes_x]
    current_z = [weights_z[c] for c in classes_z]
    value = function(current_x, current_z)
    moves = []
    for i, j in itertools.permutations(range(len(classes_x)), 2):
        new_x = tuple(a ^ b for a, b in zip(classes_x[i], classes_x[j]))
        new_z = tuple(a ^ b for a, b in zip(classes_z[j], classes_z[i]))
        trial_x, trial_z = list(current_x), list(current_z)
        trial_x[i], trial_z[j] = weights_x[new_x], weights_z[new_z]
        moves.append((i, j, function(trial_x, trial_z) < value))
    return [(i, j) for i, j, improves in moves if improves]


def _to_bits(c: int, k: int) -> tuple[int, ...]:
    """The bits of a class given as an integer."""
    return tuple(c >> m & 1 for m in range(k))
