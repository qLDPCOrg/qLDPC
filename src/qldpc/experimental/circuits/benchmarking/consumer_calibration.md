# Consumer-calibrated benchmarks of state preparation

<a name="sec-scope"></a>
## Purpose and scope

A noisy state-preparation circuit leaves a Pauli error on the code block that it prepares, and how much that error matters depends on the circuit that uses the block next, its **consumer**, such as a round of fault-tolerant error correction.
This guide, for users and contributors of `qldpc.experimental.circuits.benchmarking`, defines the consumer-calibrated figure of merit of a preparation circuit, and explains how a calibration estimates it and what it approximates.

The calibrated figure of merit, written `Φ`, is the signed change in the failure probability of a consumer that the errors of a preparation circuit cause, relative to an ideal block.
It is conditioned on the preparation passing post-selection.
The consumer's response comes either from simulating a `Consumer` or from calibration tables or profiles that the caller supplies.
One calibration of a consumer then scores any preparation circuit of the same ideal block, whatever its noise and post-selection.
The [state-preparation benchmarking notebook](../../../../../examples/experimental/logical_state_preparation.ipynb) demonstrates this workflow with [the built-in consumer](#sec-built-in-consumer).
Use the figure of merit to compare preparation circuits for one fixed consumer.
It is not a logical error rate, a fault-tolerance certificate, or a bound on the failure of a real computation.

<a name="sec-definitions"></a>
## Definitions

<a name="sec-faults"></a>
### Error mechanisms, faults, and acceptance

Stim describes the noise of a Clifford circuit by a detector error model (DEM): a list of error instructions, each with a probability and the detectors and logical observables that it flips.
These instructions are the circuit's **error mechanisms**, which are treated as independent events.
Stim represents some channels, such as the mutually exclusive components of `DEPOLARIZE1`, by independent mechanisms, which differs from the channel at second order in its probabilities.
The results called exact below are exact for the independent error mechanisms.

The **fault** of a shot is the set of error mechanisms that occur in it.
Its **fault weight** is the number of those mechanisms.
A shot of a preparation circuit is **accepted** if its fault fires no post-selected detector.
Every distribution of a preparation circuit below is conditioned on acceptance.
The **acceptance probability**, the probability that a shot is accepted, is therefore a separate result.
Report it with the figure of merit.

<a name="sec-residual-weights"></a>
### Residual weights

A Pauli error on the prepared block leaves the same state as the error times any stabilizer of the ideal state.
The **residual weight** of the error is the smallest Pauli weight among these equivalent errors.
The Pauli weight is either the CSS weight `max(|x|, |z|)` of an error with X support `x` and Z support `z`, or the number of qubits that the error acts on.
For a CSS state, the **residual weight of Pauli type `s`**, for `s = X` or `Z`, is the smallest weight of the type-`s` part of the error times any type-`s` stabilizer.
The two types describe the X and Z parts of an error separately, by their marginal distributions.

`estimate_residual_weight_histogram(circuit, ..., pauli=s)` estimates the distribution `p_s(m) = Pr[M_s = m | accepted]` of the type-`s` residual weight `M_s` of the error that the circuit leaves on its output qubits, as a `ResidualWeightHistogram`.

<a name="sec-consumers"></a>
### Consumers and profiles

A simulated `Consumer` runs a noiseless preparation of the ideal block and then a noisy Clifford circuit that uses it, and fails in a shot if its decoder mispredicts any of the circuit's observables.
For other consumers, the caller defines the failure event and supplies its probabilities.
A **profile** `c_s(m)` is the failure probability for a type-`s` block error of residual weight `m`.
It averages over the consumer's own noise and over the calibration ensemble of errors with that residual weight.
The **excess** `c_s(m) - c_s(0)` is the signed cost of residual weight `m`.
It is normally positive, but an error can occasionally turn a failure of the consumer into a success.
A measured or supplied profile therefore need not increase with `m`.

<a name="sec-figure-of-merit"></a>
## The figure of merit

For a preparation circuit, the calibrated figure of merit averages the excess cost of each Pauli type over the marginal residual-weight distribution of that type.
It then adds the contributions of the Pauli types:

```text
Φ = Σ_s Σ_m p_s(m) (c_s(m) - c_s(0)).
```

A Pauli type that a calibration leaves out contributes zero, so leave out a Pauli type that the consumer ignores.

<a name="sec-built-in-consumer"></a>
## The built-in consumer

`get_steane_swap_consumer(code, noise_model)` builds a consumer from swap-type Steane QEC, as in Figure 4d of [arXiv:2603.04584](https://arxiv.org/abs/2603.04584), whose steps teleport the logical qubits from the **current block** onto a fresh block.
A Z-correction step applies a transversal CNOT from the current block to a fresh logical `|0>` block and measures the current block in the X basis, which detects Z errors.
An X-correction step applies a transversal CNOT from a fresh logical `|+>` block to the current block and measures the current block in the Z basis, which detects X errors.
A **cycle** has one step of each kind, and so two **slots** for fresh blocks.
The consumer runs a **window** of five steps, in which the prepared block, the **block under test**, takes the place of the fresh block of the middle **entry step**: a logical `|0>` block with `basis="Z"`, or a logical `|+>` block with `basis="X"`.
The window starts with the logical qubits on an ideal **data block** in logical `|0>`, and ends with a noiseless **final readout** of the checks of the **last block**, which holds them after the last step.
For `basis="Z"`:

| Step | −2 | −1 | 0 (entry) | +1 | +2 |
| --- | --- | --- | --- | --- | --- |
| Kind | Z-correction | X-correction | Z-correction | X-correction | Z-correction |
| Fresh block | logical 0 | logical + | block under test | logical + | logical 0 |
| Errors of the block under test that this step decodes | none | none | Z, first decoding | X | Z, second decoding |

Each observable compares a logical operator of the data block with the same operator of the last block, and includes the logical outcomes that the steps measure in place of the corrections of teleportation, so it is deterministic without noise.

<a name="sec-window"></a>
### The window

A transversal CNOT copies X errors from its control block to its target block, and Z errors from its target to its control, so a step decodes an error of the block under test only as the last row of the table shows, with X and Z exchanged for `basis="X"`.
Suppose that the consumer decodes each step on its own, and that the prediction of each per-step decoder depends on its syndrome alone; a randomized or stateful decoder breaks both guarantees below.

First, without faults of the consumer, the two decodings of a twice-decoded error see the same syndrome, and both their predictions and the logical outcomes that the error flips cancel in the observables.
So Z errors on a fresh `|0>` block, and X errors on a fresh `|+>` block, cause a failure only together with faults of the consumer.

Second, if each per-step decoder also corrects every single-qubit error, which needs a code of distance at least 3, further noisy steps before or after the window change the excesses `c_s(m) - c_s(0)`, and so `Φ`, only at second order in the consumer's error probabilities.
The noise of a step leaves errors that that step, one of the next two, or the final readout decodes, so only the noise of steps −2 to +2 is decoded together with the errors of the block under test, and the window runs exactly these steps.
A single fault in a further step leaves, since the steps are transversal, at most one erroneous qubit on each block that a step measures, which such a decoder corrects without changing the cost of the block's errors.
For a code of distance less than 3, further steps can change the excesses at first order.
The bound concerns the excesses summed over all fault weights: the single term `Pr[g = 0] Δ_s(m, 0)` that `max_fault_weight=0` keeps ([the stratified calibration](#sec-estimand)) changes at first order through `Pr[g = 0]`.

<a name="sec-calibration-measures"></a>
### What a calibration measures

A calibration of the consumer measures the cost of one imperfect fresh block in the slot of the block under test.
It makes these approximations of how the consumer stands in for a larger computation:

- The window is finite: it starts from an ideal data block and ends with a noiseless readout.
  [The window](#sec-window) says when this matters only at second order in the consumer's error probabilities.
- The consumer prepares the data block and every fresh block other than the block under test without noise, so they are ideal.
  The block under test also starts in its ideal state, and the calibration adds its errors.
- Only one fresh block is imperfect at a time, so the calibration neglects the interplay of errors on several fresh blocks.
- Noise acts on the CNOTs and measurements of each step, and any idle noise that the noise model specifies acts on the two blocks of the step.
  Noise outside the steps is neglected, such as the idling of the data block while a fresh block is prepared, or of a fresh block before its step.

For a self-dual code whose noise model and decoder are symmetric under exchanging X and Z, as `DepolarizingNoiseModel` is, the two slots have the same costs, with X and Z exchanged.

<a name="sec-decoders"></a>
### Decoders

Per-step decoding is the reference for comparing preparation circuits, since only it has [the window's guarantees](#sec-window); decoding the whole window together has neither, and its results can depend on the window's length.
The consumer decodes every syndrome of one type of check, in each step and in the final readout, with the same decoder.
For a decoder whose predictions depend on the syndrome alone, checking it on no error and on the single-qubit errors of one code block therefore checks every step, as the consumer does when it checks that each per-step decoder corrects every single-qubit error.

<a name="sec-stratified-calibration"></a>
## The stratified calibration

<a name="sec-estimand"></a>
### What is estimated

Let `g` be the fault weight of the consumer, the number of its own error mechanisms that occur.
Let `G` be the largest fault weight to calibrate.
Write

```text
f_s(m, g) = Pr[consumer fails | type-s block error of residual weight m, consumer fault weight g]
```

for the failure probability of the consumer in one stratum `g`.
For each Pauli type `s`, a `ConsumerCalibration` holds the table of **excesses**

```text
Δ_s(m, g) = f_s(m, g) - f_s(0, g)
```

Each table has a row for each residual weight `m = 1, 2, ...` and a column for each fault weight `g = 0, ..., G`.
The calibration also holds the **baseline** `f(0, g) = f_s(0, g)`, the failure probability without a block error, which all Pauli types share.
It also holds the probability of each error mechanism of the consumer.
These probabilities determine the Poisson-binomial distribution `Pr[g]` exactly, so that

```text
c_s(m) - c_s(0) = Σ_{g ≤ G} Pr[g] Δ_s(m, g),
c(0) = c_s(0) = Σ_{g ≤ G} Pr[g] f(0, g) + Pr[g > G].
```

Consumer fault weights above `G` count as certain failure both with and without a block error.
They add `Pr[g > G]` to every `c_s(m)` and cancel from the excesses.
A large `truncated_probability` `Pr[g > G]` indicates that `G` is too small.
Residual weights beyond the table of their Pauli type count as certain failure, with excess `1 - c(0)`.
Stratifying by `g` computes `Pr[g]` exactly, so only the conditional quantities `Δ_s(m, g)` and `f(0, g)` need estimates.

<a name="sec-sampling"></a>
### How it is sampled

For each requested Pauli type `s`, calibrated fault weight `g`, and physical error weight `w = 1, ..., min(max_residual_weight + 1, n)`, for `n` block qubits, `Consumer.calibrate` draws `num_samples` samples, each of two parts:

1. A set of exactly `g` error mechanisms of the consumer, from their distribution given that exactly `g` occur, in which a set has probability proportional to the product of the odds `p / (1 - p)` of its mechanisms, which needs `p < 1`.
   Scaling all odds by a common factor keeps this distribution, so the shots with exactly `g` mechanisms of independent Bernoulli samples with suitably scaled odds are exact samples.
2. A uniformly random type-`s` error of weight `w` on the block, whose residual weight `m` is at most `w`.

Each sample is decoded with and without its block error, which share the consumer's faults, and its paired change in failure is `-1`, `0`, or `1`.
The excess `Δ_s(m, g)` is the mean paired change over the samples whose block errors have residual weight `m`, and the baseline `f(0, g)` is the fraction of all samples of fault weight `g` that fail without their block errors.
A cell `(m, g)` that no sample reaches counts as certain failure, with the excess `1 - f(0, g)` and a standard error and sample count of zero.
This is conservative, and changes nothing for a residual weight that no error has; for a reachable one, it calls for more samples, or a smaller `max_residual_weight` or `G`.

`Δ_s(m, g)` thus averages over an ensemble that gives each physical weight the same number of trials and pools those that reduce to residual weight `m`.
It differs from a uniform distribution over the equivalence classes of residual weight `m`, and from the errors that a particular preparation circuit leaves, which approximation 3 [below](#sec-approximations) concerns.

<a name="sec-standard-errors"></a>
### Standard errors of a simulated calibration

The standard errors of `Consumer.calibrate` are posterior standard deviations under a Jeffreys prior, so they are positive for every sampled cell and baseline, even when no sample changed or failed.
If `k` of the `K` samples of fault weight `g` fail, the baseline has the posterior `Beta(k + 1/2, K - k + 1/2)`.
If `n₊`, `n₀`, and `n₋` samples of a cell have the paired changes `1`, `0`, and `-1`, their probabilities have the posterior `Dirichlet(a₊, n₀ + 1/2, a₋)` with `a₊ = n₊ + 1/2` and `a₋ = n₋ + 1/2`, and from the Dirichlet variances and covariance, the excess `p₊ - p₋` has the posterior variance

```text
Var(p₊ - p₋) = [(a₊ + a₋) A - (a₊ - a₋)²] / (A² (A + 1)),   A = n₊ + n₀ + n₋ + 3/2,
```

which with `a₊ = k + 1/2`, `a₋ = 0`, and `A = K + 1` is also the variance of the baseline.
The point estimates are the sample means; the prior changes only the standard errors.
The posterior of a cell treats its samples as independent draws, which is approximate, and typically conservative, because the calibration draws a fixed number of samples for each physical error weight `w`; cells of one `w` are also not exactly independent, and the baseline shares their samples.

The direct estimate of `Consumer.estimate_excess_failure_probability` uses the same posterior for the paired changes of its accepted shots.
Under the Jeffreys prior `Dirichlet(1/2, 1/2, 1/2, 1/2)` over rejection and the three changes, the changes conditioned on acceptance have the posterior `Dirichlet(n₊ + 1/2, n₀ + 1/2, n₋ + 1/2)` of the accepted counts, since three components of a Dirichlet distribution, divided by their sum, are independent of the fourth, so rejected shots do not affect it.

<a name="sec-approximations"></a>
## Approximations and uncertainty

`Φ` estimates the change in the failure probability of the calibrated consumer, per accepted preparation, relative to an ideal block, under the approximations below.
How well a consumer stands in for a larger computation is a separate question.
For the built-in consumer, [What a calibration measures](#sec-calibration-measures) lists the approximations of this second kind.

1. **Independent error mechanisms.**
   The consumer's and the preparation's noise channels are replaced by independent DEM mechanisms, as described [above](#sec-faults).
2. **Separate Pauli types.**
   The X and Z contributions are added, which neglects their interaction when both parts of an error occur in one shot.
   Examples are the two parts of a Y error, and X and Z errors that one fault leaves on different qubits.
3. **The calibration ensemble.**
   Each excess `c_s(m) - c(0)` averages over the [calibration's errors](#sec-sampling) of residual weight `m`, not over those of the preparation circuit.
4. **Truncation.**
   Consumer fault weights above `G` count as certain failure, which cancels from the excesses.
   This drops the excesses of those fault weights, so it can move the term of each Pauli type in `Φ` either way, by at most `truncated_probability`.
   Preparation faults above the histogram's largest fault weight count as overflow, which counts as certain failure, like residual weights above the largest residual weight tabulated for their Pauli type and unsampled cells.
   Apart from the statistical error of the baseline, these certain failures can only overstate `Φ`.
5. **Rescaling.**
   `ConsumerCalibration.rescaled` reuses the excesses and the baseline at scaled error probabilities.
   For fixed `g`, the distribution of the sets of mechanisms that occur depends only on ratios of their odds.
   These ratios change little when all probabilities are small.
   DEM probabilities are also only approximately proportional to the rates of a noise model.
   Rescaling therefore suits nearby low error rates.

The standard errors cover the sampling of the calibration and of the histograms, propagated to first order.
They exclude the approximations above.
Every certain failure, whether beyond a table or in a cell with a sample count of zero, depends on the baseline, so the error of each baseline `f(0, g)` adds linearly across its uses before the independent contributions are added in quadrature.
A calibration supplies only marginal standard errors.
The calculation therefore omits covariances between excess cells and the pooled baseline, and any covariance among excess cells.
Its reported uncertainty is approximate when those terms matter.

An error of a cell or of the baseline moves the scores of all circuits that one calibration scores, so it largely cancels from the difference of two scores whose circuits have similar residual-weight distributions; the standard error of `ConsumerCalibration.get_excess_failure_probability_difference` keeps this cancellation.
The truncations of approximation 4 are a bias that no standard error includes.
Certain failures beyond a table or in an unsampled cell can only raise each score, apart from the statistical error of the baseline, but they can move a difference either way.
