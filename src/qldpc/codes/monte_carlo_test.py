# SPDX-License-Identifier: Apache-2.0

"""Unit tests for monte_carlo.py."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.stats

from qldpc.codes import monte_carlo


def test_get_error_probs_by_weight() -> None:
    """Probability of a weight-k error under an i.i.d. error model."""
    # a zero error rate puts all probability on the weight-0 error
    probs = monte_carlo._get_error_probs_by_weight(5, 0.0)
    assert probs[0] == 1 and probs[1:].sum() == 0

    # a unit error rate puts all probability on the maximum weight
    probs = monte_carlo._get_error_probs_by_weight(5, 1.0)
    assert probs.shape == (6,) and probs[5] == 1 and probs[:5].sum() == 0

    # if that weight lies above the covered range, its probability is truncated away entirely rather
    # than written past the end of the array, leaving a distribution that carries no mass at all
    probs = monte_carlo._get_error_probs_by_weight(5, 1.0, max_weight=3)
    assert probs.shape == (4,) and probs.sum() == 0

    # an intermediate error rate gives a normalized truncated binomial distribution
    probs = monte_carlo._get_error_probs_by_weight(5, 0.3, max_weight=3)
    assert probs.shape == (4,)
    assert np.isclose(probs.sum(), sum(monte_carlo._get_error_probs_by_weight(5, 0.3)[:4]))

    # max_weight=0 keeps only the weight-0 entry rather than being treated as "unset"
    probs = monte_carlo._get_error_probs_by_weight(5, 0.3, max_weight=0)
    assert probs.shape == (1,) and np.isclose(probs[0], 0.7**5)


def test_get_max_error_probs_by_weight() -> None:
    """Envelope of the weight distribution over a range of physical error rates."""
    block_length, max_error_rate = 20, 0.1
    probs = monte_carlo._get_max_error_probs_by_weight(block_length, max_error_rate, 8)
    assert probs.shape == (9,) and probs[0] == 0  # weight 0 carries no weight in an allocation

    # each entry bounds its weight's probability at every error rate in range, and is attained
    for weight in range(1, 9):
        scanned = max(
            monte_carlo._get_error_probs_by_weight(block_length, rate, weight)[weight]
            for rate in np.linspace(0, max_error_rate, 200)
        )
        assert scanned <= probs[weight] <= scanned * (1 + 1e-4)

    # the top weight's envelope is one: q_n(p) peaks at p = 1, where every location errs
    probs = monte_carlo._get_max_error_probs_by_weight(5, 1.0, 5)
    assert probs[5] == 1
    assert probs[1] == pytest.approx(5 * 0.2 * 0.8**4)  # q_1 peaks at p = 1/5


def test_get_max_error_weight() -> None:
    """Choice of the largest error weight to sample."""
    block_length, max_error_rate = 50, 0.2

    # a weight's share of the budget is taken over the weights it would cover
    envelope = monte_carlo._get_max_error_probs_by_weight(
        block_length, max_error_rate, block_length
    )
    envelope[0] = 0
    covered = np.cumsum(envelope)
    fractions = np.divide(envelope, covered, out=np.zeros_like(envelope), where=covered > 0)

    # one sample either side of the boundary changes the answer: the largest budget that leaves a
    # weight's share below half excludes that weight, and one more sample brings it in.  That
    # brackets the threshold to within one share, about 3% of a sample here, rather than pinning it
    # at exactly half -- which is a rounding choice rather than a derived quantity
    weight = 20
    just_under = int(np.floor(0.5 / fractions[weight]))
    assert fractions[weight] * just_under < 0.5 <= fractions[weight] * (just_under + 1)
    for budget, expected in [(just_under, weight - 1), (just_under + 1, weight)]:
        assert monte_carlo._get_max_error_weight(block_length, max_error_rate, budget) == expected

    # a larger budget covers more weights
    weights = [
        monte_carlo._get_max_error_weight(block_length, max_error_rate, num_samples)
        for num_samples in [1, 10**3, 10**6, 10**9]
    ]
    assert weights == sorted(weights) and weights[0] < weights[-1]

    # the smallest budget still covers a weight the decoder can fail on, so that a small budget
    # gives a poor estimate rather than none at all.  The lightest eligible weight is measured
    # against itself alone, so its share is the whole budget, which reaches half a sample whenever
    # that budget is one or more
    assert monte_carlo._get_max_error_weight(block_length, max_error_rate, 1) == 1
    assert monte_carlo._get_max_error_weight(block_length, max_error_rate, 1, 7) == 7

    # a zero error rate, or a claim that every possible weight decodes perfectly, leaves nothing
    # that can fail in range, so the whole range is covered and nothing in it is a failure
    assert monte_carlo._get_max_error_weight(block_length, 0.0, 10**9) == block_length
    assert (
        monte_carlo._get_max_error_weight(
            block_length, max_error_rate, 10**9, min_error_weight=block_length + 1
        )
        == block_length
    )

    # the heaviest qualifying weight is taken, not the end of the first unbroken run: above a
    # maximum error rate of one half the envelope turns, so weight 6 qualifies while 4 and 5 do not.
    # This is also the share rule reaching block_length, rather than the no-failure shortcut above
    assert monte_carlo._get_max_error_weight(6, 0.95, 2) == 6

    # an empty code has no error weights to cover at all
    assert monte_carlo._get_max_error_weight(0, max_error_rate, 10**9) == 0


def test_get_sample_allocation() -> None:
    """Allocation of samples across error weights."""
    allocation = monte_carlo._get_sample_allocation(1000, block_length=10, max_error_rate=0.2)
    assert allocation[0] == 0  # weight 0 (no error) is not sampled
    assert np.sum(allocation) >= 1000  # every requested sample is allocated
    assert np.all(allocation[1:] > 0)  # no sampled weight is left without data

    # the budget is apportioned in proportion to the envelope of the weight distribution: each
    # weight receives its share rounded up or down, but at least one sample, and no sample is lost
    num_samples, block_length, max_error_rate = 10**6, 40, 0.2
    allocation = monte_carlo._get_sample_allocation(num_samples, block_length, max_error_rate)
    probs = monte_carlo._get_max_error_probs_by_weight(
        block_length, max_error_rate, allocation.size - 1
    )
    shares = probs / probs.sum() * num_samples
    assert np.all(np.abs(allocation[1:] - shares[1:]) < 1)
    assert np.all(allocation[1:] >= 1)
    assert np.sum(allocation) >= num_samples

    # when every weight earns a sample outright, so that the floor never lifts one, the largest
    # remainders apportion the budget exactly rather than losing samples to rounding.  Taking the
    # floor of each share is what makes that hold, which these parameters are chosen to expose:
    # rounding to nearest instead would spend more than the budget, leaving nothing to redistribute
    num_samples, block_length = 1000, 5
    allocation = monte_carlo._get_sample_allocation(num_samples, block_length, 0.2)
    probs = monte_carlo._get_max_error_probs_by_weight(block_length, 0.2, allocation.size - 1)
    shares = probs[1:] / probs.sum() * num_samples
    assert np.min(shares) > 1 and np.round(shares).sum() > num_samples
    assert np.sum(allocation) == num_samples

    # weights that the decoder is taken to decode perfectly get no samples at all
    allocation = monte_carlo._get_sample_allocation(1000, 40, 0.2, min_error_weight=4)
    assert not allocation[:4].any() and np.all(allocation[4:] > 0)

    # weight 0 is a no-error case, so a min_error_weight below one is rejected
    with pytest.raises(ValueError, match="min_error_weight must be at least 1"):
        monte_carlo._get_sample_allocation(1000, 10, 0.2, min_error_weight=0)

    # an empty budget measures nothing, so it covers exactly the weights a caller has declared
    # cannot fail and treats every heavier error as a failure: the whole reported rate is then
    # truncation, and the declared weights stay out of it
    assert np.array_equal(monte_carlo._get_sample_allocation(0, 10, 0.2), [0])
    assert np.array_equal(monte_carlo._get_sample_allocation(0, 10, 0.2, 4), np.zeros(4))

    # a claim reaching past the block length covers the same weights as one that stops there, and is
    # clamped to it rather than sizing the returned array by the claim
    assert np.array_equal(
        monte_carlo._get_sample_allocation(0, 10, 0.2, 10**8),
        monte_carlo._get_sample_allocation(1000, 10, 0.2, 10**8),
    )

    # nothing worth sampling is a different statement: it says the weights in range do not fail, so
    # the range is covered without spending anything on it, and nothing in it is a failure
    for allocation, covered in [
        (monte_carlo._get_sample_allocation(1000, 10, 0.0), 11),  # no error possible
        (monte_carlo._get_sample_allocation(1000, 10, 0.05, 20), 11),  # none of them can fail
        (monte_carlo._get_sample_allocation(1000, 0, 0.2), 1),  # no error locations to err
    ]:
        assert np.array_equal(allocation, np.zeros(covered))

    # an error rate outside [0, 1] is rejected rather than building a nonsense weight distribution.
    # nan is the case that pins the two-sided comparison: rejecting it with "< 0 or > 1" instead
    # would silently admit it, every nan comparison being false
    for max_error_rate in [1.5, float("nan")]:
        with pytest.raises(ValueError, match=r"must lie in \[0, 1\]"):
            monte_carlo._get_sample_allocation(1000, 10, max_error_rate)


def test_jeffreys_variance() -> None:
    """Posterior variance of a binomial rate under a Jeffreys prior."""
    events = np.array([0, 0, 5])
    trials = np.array([0, 100, 100])
    variances = monte_carlo._jeffreys_variance(events, trials)

    # no data reverts to the prior variance 1/8 (Beta(1/2, 1/2))
    assert np.isclose(variances[0], 1 / 8)

    # the general entry matches mean * (1 - mean) / (n + 2) with mean = (x + 1/2) / (n + 1)
    mean = (5 + 0.5) / (100 + 1)
    assert np.isclose(variances[2], mean * (1 - mean) / (100 + 2))


def test_error_rate_func_from_sampler() -> None:
    """ErrorRateFunc.from_sampler samples each allocated weight once and stores its counts."""
    calls = []

    def sample(weight: int, num_samples: int) -> tuple[int, int]:
        calls.append((weight, num_samples))
        return num_samples // 2, num_samples % 2

    func = monte_carlo.ErrorRateFunc.from_sampler(sample, 100, 10, 0.1, min_error_weight=2)
    allocation = monte_carlo._get_sample_allocation(100, 10, 0.1, min_error_weight=2)
    assert calls == [(weight, allocation[weight]) for weight in np.nonzero(allocation)[0]]
    assert np.array_equal(func.num_samples, allocation)
    assert np.array_equal(func.num_failures, allocation // 2)
    assert np.array_equal(func.num_discards, allocation % 2)
    assert (func.num_error_locations, func.max_error_rate, func.min_error_weight) == (10, 0.1, 2)


def test_error_rate_func_validation() -> None:
    """Inconsistent count arrays are rejected at construction."""

    def make(
        samples: list[int], failures: list[int], discards: list[int], min_error_weight: int = 1
    ) -> None:
        monte_carlo.ErrorRateFunc(
            min_error_weight=min_error_weight,
            num_samples=np.array(samples),
            num_failures=np.array(failures),
            num_discards=np.array(discards),
            num_error_locations=5,
            max_error_rate=0.5,
        )

    # the count arrays must share a shape
    with pytest.raises(ValueError, match="equal shape"):
        make([10, 10], [0], [0])

    # at least one error weight is required
    with pytest.raises(ValueError, match="at least one error weight"):
        make([], [], [])

    # counts cannot be negative, on either the failure or the discard path
    with pytest.raises(ValueError, match="non-negative"):
        make([10], [-1], [0])
    with pytest.raises(ValueError, match="non-negative"):
        make([0, 10], [0, 0], [0, -1])

    # failures plus discards cannot exceed the samples at any weight
    with pytest.raises(ValueError, match="cannot exceed"):
        make([10], [7], [5])

    # weight 0 is the no-error case and cannot record failures or discards
    with pytest.raises(ValueError, match="cannot fail or be discarded"):
        make([10, 10], [3, 0], [0, 0])
    with pytest.raises(ValueError, match="cannot fail or be discarded"):
        make([10, 10], [0, 0], [3, 0])

    # neither can a heavier weight that min_error_weight claims is decoded perfectly
    with pytest.raises(ValueError, match="cannot fail or be discarded"):
        make([0, 10, 10], [0, 3, 0], [0, 0, 0], min_error_weight=2)

    # a min_error_weight below one would un-zero the no-error case
    with pytest.raises(ValueError, match="min_error_weight must be at least 1"):
        make([10], [0], [0], min_error_weight=0)

    # the maximum error rate must be a probability
    with pytest.raises(ValueError, match=r"must lie in \[0, 1\]"):
        monte_carlo.ErrorRateFunc(
            num_samples=np.array([0, 10]),
            num_failures=np.array([0, 1]),
            num_discards=np.array([0, 0]),
            num_error_locations=5,
            max_error_rate=1.5,
        )


def test_error_rate_rises_from_zero() -> None:
    """A reported rate, and the bound above it, both stay positive and grow with the error rate.

    The bound is the probability of an error heavier than the covered weights.  Taking it as one
    minus the probability of the weights below loses every significant digit once those weights hold
    nearly all of it, which is the ordinary case at a small physical error rate: the bound flattens
    onto zero and then goes negative, which no probability may do.  The counts below describe a
    decoder that corrects every error of weight at most four and fails on every heavier one.
    """
    num_samples = np.full(9, 10)
    num_samples[0] = 0
    func = monte_carlo.ErrorRateFunc(
        num_samples=num_samples,
        num_failures=np.where(np.arange(9) > 4, num_samples, 0),
        num_discards=np.zeros(9, dtype=int),
        num_error_locations=9,
        max_error_rate=0.05,
    )
    error_rates = np.logspace(-9, np.log10(0.05), 50)
    rates = np.asarray(func(error_rates)[0])
    assert np.all(rates > 0) and np.all(np.diff(rates) > 0)

    # the cancelling form reaches -2e-16 at the light end of this range, where the closed form
    # correctly reports 1e-81
    bounds = np.asarray(func.truncation_error_bound(error_rates))
    assert np.all(bounds > 0) and np.all(np.diff(bounds) > 0)

    # a covered range reaching the block length has no weight above it left to bound, including at
    # an error rate of one, where the closed form has an empty range to report
    counts = np.zeros(2, dtype=int)
    func = monte_carlo.ErrorRateFunc(counts, counts, counts, 1, 1.0)
    assert func(1.0)[0] == 0 and func.truncation_error_bound(1.0) == 0


def test_error_rate_func() -> None:
    """Convert raw failure and discard counts into error and discard rate estimates."""
    func = monte_carlo.ErrorRateFunc(
        num_samples=np.array([1, 100, 100]),
        num_failures=np.array([0, 10, 0]),
        num_discards=np.array([0, 0, 100]),  # every weight-2 sample is discarded
        num_error_locations=5,
        max_error_rate=0.5,
    )
    assert func.max_error_weight == 2

    # a weight whose samples are all discarded has an undefined infidelity, recorded as zero
    assert func.infidelities[2] == 0
    assert np.isclose(func.infidelities[1], 0.1)
    assert np.array_equal(func.discard_rates, [0, 0, 1])

    # the per-weight posterior of the failure rate is Beta(x + 1/2, n - x + 1/2), with x failures in
    # n kept samples, except at weight 0, which cannot fail
    kept = func.num_samples - func.num_discards
    variances = scipy.stats.beta(func.num_failures + 0.5, kept - func.num_failures + 0.5).var()
    assert np.allclose(func.infidelity_variances, [0, *variances[1:]])

    # an iterable of physical error rates yields arrays of rates and uncertainties
    rates, uncertainties = func([0.0, 0.1])
    rates, uncertainties = np.asarray(rates), np.asarray(uncertainties)
    assert rates.shape == (2,) and uncertainties.shape == (2,)
    assert rates[0] == 0  # a zero physical error rate gives a zero logical error rate

    # an iterable of physical error rates also yields the discard rate at each of them
    discards = func([0.1], discard_rate=True)
    assert np.array_equal(discards, [[result] for result in func(0.1, discard_rate=True)])

    # physical error rates beyond the constructed range are rejected
    with pytest.raises(ValueError, match="does not cover"):
        func(0.9)

    # an iterable input yields one bound per error rate, rather than losing entries
    assert np.asarray(func.truncation_error_bound([0.1, 0.2])).shape == (2,)


def test_error_rate_func_of_0d_array() -> None:
    """An ErrorRateFunc and its truncation_error_bound take a 0-d array to 0-d arrays.

    They do so because their overloads type a 0-d array as an iterable, which gives arrays.
    """
    counts = np.array([1, 10])
    func = monte_carlo.ErrorRateFunc(counts, np.array([0, 1]), np.zeros(2, dtype=int), 3, 0.5)
    for discard_rate in [False, True]:
        results = func(np.array(0.1), discard_rate=discard_rate)
        assert all(isinstance(result, np.ndarray) and result.shape == () for result in results)
        assert results == func(0.1, discard_rate=discard_rate)
    bound = func.truncation_error_bound(np.array(0.1))
    assert isinstance(bound, np.ndarray) and bound.shape == ()
    assert bound == func.truncation_error_bound(0.1)


def _expected_rate_and_error(
    func: monte_carlo.ErrorRateFunc, error_rate: float, *, discard_rate: bool = False
) -> tuple[float, float]:
    """Recompute a reported rate and uncertainty by an independent route.

    Everything here comes from scipy rather than from the module under test: the weight distribution
    from a binomial mass function, and each per-weight posterior from a beta or Dirichlet
    distribution.  Only the final propagation of uncertainty follows the module's formula, and
    writing it out separately here is what pins it.
    """
    weights = np.arange(func.num_samples.size)
    weight_probs = scipy.stats.binom.pmf(weights, func.num_error_locations, error_rate)
    samples, failures, discards = func.num_samples, func.num_failures, func.num_discards
    perfect = weights < func.min_error_weight

    # a weight with no samples is recorded with zero rates, but keeps the prior's variance
    safe_samples = np.where(samples > 0, samples, 1)
    failure_rates = np.where(samples > 0, failures / safe_samples, 0.0)
    discard_rates = np.where(samples > 0, discards / safe_samples, 0.0)
    if discard_rate:
        variances = scipy.stats.beta(discards + 0.5, samples - discards + 0.5).var()
        variances = np.where(perfect, 0.0, variances)
        return float(weight_probs @ discard_rates), float(np.sqrt(weight_probs**2 @ variances))

    # the rate among kept shots, with every error above the covered range a kept failure
    tail = scipy.stats.binom.sf(func.max_error_weight, func.num_error_locations, error_rate)
    kept = 1 - weight_probs @ discard_rates
    value = (weight_probs @ failure_rates + tail) / kept

    # propagate the covariance of each weight's failure and discard rates, from the Dirichlet
    # posterior of its failed, discarded and corrected samples
    variance = 0.0
    for weight in weights[~perfect]:
        gradient = weight_probs[weight] / kept * np.array([1, value])
        corrected = samples[weight] - failures[weight] - discards[weight]
        alpha = np.array([failures[weight], discards[weight], corrected]) + 0.5
        variance += gradient @ scipy.stats.dirichlet(alpha).cov()[:2, :2] @ gradient
    return float(value), float(np.sqrt(variance))


def test_reported_uncertainty_is_the_propagated_posterior() -> None:
    """A reported rate and uncertainty match an independent computation of both.

    The counts below are chosen so that the two paths cannot be confused for one another: the error
    rate counts failures among kept shots while the discard rate counts discards among all shots, so
    exchanging the paths changes both the rate and its uncertainty.  They also put a weight at each
    extreme -- one that always fails, one whose every sample is discarded and which therefore has no
    kept samples at all -- and leave weights above the covered range for the truncation term to act
    on.
    """
    cases = [
        monte_carlo.ErrorRateFunc(
            num_samples=np.array([0, 8, 5, 4]),
            num_failures=np.array([0, 3, 5, 0]),
            num_discards=np.array([0, 2, 0, 4]),
            num_error_locations=6,
            max_error_rate=0.5,
        ),
        # the same counts held to be perfectly decoded below weight two, so that the weights
        # min_error_weight excludes are the ones carrying the most probability
        monte_carlo.ErrorRateFunc(
            num_samples=np.array([0, 0, 8, 5, 4]),
            num_failures=np.array([0, 0, 3, 5, 0]),
            num_discards=np.array([0, 0, 2, 0, 4]),
            num_error_locations=7,
            max_error_rate=0.5,
            min_error_weight=2,
        ),
    ]
    error_rates = [0.05, 0.25, 0.5]
    for func in cases:
        for discards in [False, True]:
            for error_rate in error_rates:
                expected = _expected_rate_and_error(func, error_rate, discard_rate=discards)
                # atol=0 so that rtol is what gets enforced; its 1e-8 default would dominate here
                assert np.allclose(
                    func(error_rate, discard_rate=discards), expected, rtol=1e-12, atol=0
                )

        # an array argument gives the same numbers as the scalar calls, and carries discard_rate
        # through with it rather than silently reporting logical error rates
        for discards in [False, True]:
            values, errors = func(error_rates, discard_rate=discards)
            expected_pairs = [
                _expected_rate_and_error(func, rate, discard_rate=discards) for rate in error_rates
            ]
            expected_values = [pair[0] for pair in expected_pairs]
            expected_errors = [pair[1] for pair in expected_pairs]
            assert np.allclose(np.asarray(values), expected_values, rtol=1e-12, atol=0)
            assert np.allclose(np.asarray(errors), expected_errors, rtol=1e-12, atol=0)

    # the two paths genuinely differ, so the checks above would catch them being exchanged
    func = cases[0]
    (value, error), (discard_value, discard_error) = func(0.25), func(0.25, discard_rate=True)
    assert not np.isclose(value, discard_value) and not np.isclose(error, discard_error)


def test_error_rate_func_single_weight() -> None:
    """A degenerate func covering only the weight-0 bin evaluates without crashing."""
    func = monte_carlo.ErrorRateFunc(
        num_samples=np.array([0]),
        num_failures=np.array([0]),
        num_discards=np.array([0]),
        num_error_locations=5,
        max_error_rate=0.5,
    )
    assert func.max_error_weight == 0

    # every error of weight >= 1 lies outside the covered range, so nothing measured contributes and
    # the reported rate is the truncation term alone, with no uncertainty around it.  A discard rate
    # takes no such term, so it stays at zero
    truncation = func.truncation_error_bound(0.1)
    assert np.isclose(truncation, 1 - 0.9**5)
    assert func(0.1) == (truncation, 0)
    assert func(0.1, discard_rate=True) == (0, 0)


def test_error_rate_when_every_shot_is_discarded() -> None:
    """With no kept shot, the error rate is undefined."""
    counts = np.array([0, 1])
    func = monte_carlo.ErrorRateFunc(counts, np.zeros(2, dtype=int), counts, 1, 1.0)
    assert all(np.isnan(func(1.0)))
