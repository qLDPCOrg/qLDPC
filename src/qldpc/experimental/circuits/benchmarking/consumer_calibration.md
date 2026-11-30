# Consumer-calibrated benchmarks of state preparation

<a name="sec-scope"></a>
## Purpose and scope

A noisy state-preparation circuit leaves a Pauli error on the code block that it prepares.
How much that error matters depends on the circuit that uses the block next, which we call its **consumer**, such as a round of fault-tolerant error correction.
A logical-observable readout of the prepared state detects only the errors that anticommute with the chosen observable.
A [bounded-fault-propagation certificate](../../../circuits/certification/fault_propagation.md) determines whether small faults can leave disproportionately heavy residual errors.
Consumer calibration instead measures how preparation errors change the failure probability of a specified consumer.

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
Stim approximates some noise channels by independent error mechanisms.
For example, it represents the mutually exclusive components of a `DEPOLARIZE1` instruction as independent mechanisms.
This approximation differs from the channel at second order in its probabilities.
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
Its docstring describes the exact enumeration and importance sampling by fault weight that it uses.

<a name="sec-consumers"></a>
### Consumers and profiles

A `Consumer` is a simulated consumer.
It runs a noiseless circuit that prepares the ideal block, and then a noisy Clifford circuit that uses the block.
A decoder predicts the flips of the circuit's observables from its detectors.
The `Consumer` docstring states the requirements on these observables, which need not be logical operators.
The consumer fails in a shot if the decoder mispredicts any of these observables.
For other consumers, the caller defines the failure event and supplies its probabilities.
A **profile** `c_s(m)` is the failure probability for a type-`s` block error of residual weight `m`.
It averages over the consumer's own noise and over the calibration ensemble of errors with that residual weight.
The **excess** `c_s(m) - c_s(0)` is the signed cost of residual weight `m`.
It is normally positive, but an error can occasionally turn a failure of the consumer into a success.
A measured or supplied profile therefore need not increase with `m`.

<a name="sec-built-in-consumer"></a>
## The built-in consumer

`get_steane_swap_consumer(code, noise_model)` builds a consumer from swap-type Steane QEC, as in Figure 4d of [arXiv:2603.04584](https://arxiv.org/abs/2603.04584).
Swap-type Steane QEC teleports the logical qubits of a CSS code from block to block.
The **current block** holds the logical qubits.
Each step teleports them onto a fresh block, which becomes the current block of the next step.
Steps come in two kinds:

- A Z-correction step applies a transversal CNOT from the current block to a fresh logical `|0>` block, and measures the current block in the X basis.
  The X-type checks of the measured block define detectors, which detect Z errors.
- An X-correction step applies a transversal CNOT from a fresh logical `|+>` block to the current block, and measures the current block in the Z basis.
  The Z-type checks of the measured block define detectors, which detect X errors.

A **cycle** of the protocol has one step of each kind, so it consumes one fresh `|0>` block and one fresh `|+>` block.
We call these two places for fresh blocks the **slots** of the cycle.
The consumer runs a **window**, a short run of consecutive steps.
The prepared block, which we call the **block under test**, takes the place of one fresh block: a fresh logical `|0>` block with `basis="Z"`, or a fresh logical `|+>` block with `basis="X"`.
It enters the window as the fresh block of its **entry step**.
The window starts with the logical qubits on an ideal **data block** in logical `|0>`.
It ends with a noiseless **final readout**, which measures the checks of the **last block** to define detectors.
The last block is the block that holds the logical qubits after the last step.
For `basis="Z"`, the following table numbers the steps of the window relative to the entry step.
The [window section](#sec-window) explains its last row.

| Step | −2 | −1 | 0 (entry) | +1 | +2 |
| --- | --- | --- | --- | --- | --- |
| Kind | Z-correction | X-correction | Z-correction | X-correction | Z-correction |
| Fresh block | logical 0 | logical + | block under test | logical + | logical 0 |
| Errors of the block under test that this step decodes | none | none | Z, first decoding | X | Z, second decoding |

The steps do not apply the logical Pauli corrections that teleportation calls for.
Instead, each observable includes the logical outcomes that the steps measure, which tracks these corrections in software.
Each observable compares a logical X or Z operator of the data block, at the start of the window, with the same operator of the last block.
Without noise, the window acts as the identity on the logical qubits, so each observable is deterministic.

<a name="sec-window"></a>
### The window

A step decodes an error on the block under test when the block that it measures carries the error, or a copy that a CNOT made, and its measurement detects the error's type.
A transversal CNOT copies X errors from its control block to its target block, and Z errors from its target block to its control block.
So for `basis="Z"`, steps 0 and +2 both decode the block's Z errors, and step +1 decodes its X errors, as the last row of the table lists.
For `basis="X"`, X and Z are exchanged.
No error on the block under test reaches the steps before entry or the final readout.

Suppose that the consumer decodes each step on its own, and that the prediction of each per-step decoder depends on its syndrome alone.
The window then has two guarantees.
First, without faults of the consumer, its two decodings of the twice-decoded errors see the same syndrome, so they make the same prediction, and the two predictions cancel in the observables.
The errors also flip the logical outcomes that the two steps measure, and these flips cancel too.
So Z errors on a fresh `|0>` block, and X errors on a fresh `|+>` block, cause a failure only together with faults of the consumer that make the two decodings differ.
A randomized or stateful decoder can predict different flips for the same syndrome, and then neither guarantee need hold.

The errors that noise in a step leaves are decoded in that step, in one of the next two steps, or in the final readout.
The errors of the block under test are decoded in steps 0 to +2, so noise in steps −2 to +2 can leave errors that one of steps 0 to +2 also decodes, and noise in other steps cannot.
The window runs these five steps, each with the noise of the noise model.
A further noisy step before or after the window adds noise whose errors no step decodes together with the block's errors.
The steps are transversal, so a fault of weight one leaves an error on at most one qubit of each block that a step measures.
A per-step decoder that corrects every single-qubit error therefore corrects a fault of weight one in a further step, when it is the consumer's only fault, without changing the cost of the block's errors.

Second, if each per-step decoder also corrects every single-qubit error, which needs a code of distance at least 3, further steps change the excesses `c_s(m) - c_s(0)`, and so `Φ`, only at second order in the consumer's error probabilities.
For a code of distance less than 3, no decoder corrects every single-qubit error, and further steps can change the excesses at first order.
This second-order bound concerns the excesses summed over all fault weights.
A calibration with `max_fault_weight=0`, which sets `G = 0` in [the stratified calibration](#sec-estimand), keeps only the term `Pr[g = 0] Δ_s(m, 0)`.
Further steps change `Pr[g = 0]`, the probability that the consumer has no fault, and so this truncated excess, at first order.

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

To score a scheme that prepares blocks for both slots, calibrate both slots, with `basis="Z"` and `basis="X"`.
Score the `|0>` preparation circuit with the first calibration and the `|+>` preparation circuit with the second, then add the two scores.
Suppose that the code is self-dual, such as the Steane code, and that transversal Hadamard gates leave the noise model unchanged, as for `DepolarizingNoiseModel`.
Then, with the default decoder, the two slots have the same costs, with X and Z exchanged.
For comparison, the [Steane-QEC notebook](../../../../../examples/logical_error_rates/6_steane_qec.ipynb) simulates a full cycle, with noisy flagged preparations of all its fresh blocks at once.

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
The figure of merit depends on differences of these probabilities.
For each Pauli type `s`, a `ConsumerCalibration` therefore holds the table of **excesses**

```text
Δ_s(m, g) = f_s(m, g) - f_s(0, g)
```

Each table has a row for each residual weight `m = 1, 2, ...` and a column for each fault weight `g = 0, ..., G`.
The largest tabulated residual weight can differ between Pauli types.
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
A cell `(m, g)` that no sample of the consumer reached also counts as certain failure, with excess `1 - f(0, g)`.
Stratifying by `g` computes `Pr[g]` exactly, so only the conditional quantities `Δ_s(m, g)` and `f(0, g)` need estimates.
Rare fault weights therefore need no naive sampling.
The conditional quantities can still need many samples when failure within a stratum is rare.

<a name="sec-sampling"></a>
### How it is sampled

`Consumer.calibrate` estimates a calibration by simulation.
Its sampling uses the odds `p / (1 - p)` of each error mechanism of the consumer, which needs `p < 1`.
For each requested Pauli type `s`, calibrated fault weight `g`, and physical error weight `w = 1, ..., min(max_residual_weight + 1, n)`, where `n` is the number of block qubits, it draws `num_samples` samples.
Each sample has two parts:

1. A set of exactly `g` error mechanisms of the consumer, drawn from their conditional distribution given that exactly `g` occur.
   In this distribution, a set has probability proportional to the product of the odds `p / (1 - p)` of its mechanisms.
   Scaling all odds by a common factor keeps this distribution.
   The shots with exactly `g` mechanisms of independent Bernoulli samples with suitably scaled odds are therefore exact samples.
2. A uniformly random type-`s` error of weight `w` on the block, whose residual weight `m` is at most `w`.

Each sample is decoded with and without its block error.
Its paired change in failure, with the block error minus without it, is `-1`, `0`, or `1`.
The excess `Δ_s(m, g)` is the mean paired change over the samples whose block errors have residual weight `m`.
The two decodings of a sample share the consumer's faults.
Pairing reduces the variance of an excess when the failures with and without the block error are positively correlated, as when the consumer's own faults cause most failures.
It does not guarantee a smaller standard error than independent estimates.
The baseline `f(0, g)` is the fraction of all samples of fault weight `g`, across all requested Pauli types and sampled physical error weights, that fail without their block errors.
Each sample contributes to one excess cell at most, and to the baseline.

A cell `(m, g)` that no sample reaches counts as certain failure.
It gets the excess `1 - f(0, g)`, a standard error of zero, and a sample count of zero in `excess_num_samples`, so its uncertainty is that of `f(0, g)`.
This choice is conservative.
Some residual weights have no errors, such as the Z-type residual weight 2 of the Steane code's logical `|0>` state.
Every histogram gives such a residual weight probability zero, so its unsampled cells do not change `Φ`.
For a reachable residual weight, a zero count means that the calibration needs more samples, or a smaller `max_residual_weight` or `G`.

`Δ_s(m, g)` averages over the errors of residual weight `m` that this procedure draws.
The procedure gives each sampled physical weight the same number of trials and samples uniformly within that weight.
It then pools the trials whose errors reduce to residual weight `m`.
This ensemble generally differs from a uniform distribution over the equivalence classes of residual weight `m`.
It also differs from the errors that a particular preparation circuit leaves, which approximation 3 [below](#sec-approximations) concerns.

<a name="sec-standard-errors"></a>
### Standard errors of a simulated calibration

The standard errors of `Consumer.calibrate` are posterior standard deviations under a Jeffreys prior.
A cell in which no sample changed, or a baseline without observed failures, does not show that a probability is zero.
These standard errors are therefore positive for every sampled cell and baseline, even for a single sample.
If `k` of the `K` samples of fault weight `g` fail, the baseline has the posterior `Beta(k + 1/2, K - k + 1/2)`.
If `n₊`, `n₀`, and `n₋` samples of a cell have the paired changes `1`, `0`, and `-1`, the probabilities `p₊`, `p₀`, and `p₋` of these changes have the posterior `Dirichlet(n₊ + 1/2, n₀ + 1/2, n₋ + 1/2)`.
The excess of the cell is `p₊ - p₋`.
With `a₊ = n₊ + 1/2`, `a₋ = n₋ + 1/2`, and `A = n₊ + n₀ + n₋ + 3/2`, its posterior variance is

```text
Var(p₊ - p₋) = [a₊ (A - a₊) + a₋ (A - a₋) + 2 a₊ a₋] / (A² (A + 1))
             = [(a₊ + a₋) A - (a₊ - a₋)²] / (A² (A + 1)).
```

This follows from the Dirichlet variances `a (A - a) / (A² (A + 1))` of `p₊` and `p₋`, for `a = a₊` and `a = a₋`, and their covariance `-a₊ a₋ / (A² (A + 1))`.
With `a₊ = k + 1/2`, `a₋ = 0`, and `A = K + 1`, the same expression is the variance of the baseline's posterior `Beta(k + 1/2, K - k + 1/2)`.

The point estimates are the sample means: the mean paired change for an excess, and the failure fraction for the baseline.
The prior changes only the standard errors.

The posterior of a cell treats its samples as independent draws from the calibration ensemble of residual weight `m`.
This is approximate, because the calibration draws a fixed number of samples for each physical error weight `w`, rather than a random `w` for each sample.
The fixed numbers remove the variation in the mix of physical weights, so the standard error is typically conservative.
Within one physical weight `w`, the numbers of samples that reach the residual weights are multinomial.
Excess cells of different residual weights are therefore not exactly independent, and the baseline shares their samples.

The direct estimate of `Consumer.estimate_excess_failure_probability` uses the same posterior for the paired changes of its accepted shots.
Each of its shots is rejected, or accepted with a paired change of `1`, `0`, or `-1`.
The Jeffreys prior `Dirichlet(1/2, 1/2, 1/2, 1/2)` over these four outcomes gives the probabilities of the changes, conditioned on acceptance, the posterior `Dirichlet(n₊ + 1/2, n₀ + 1/2, n₋ + 1/2)`.
Here `n₊`, `n₀`, and `n₋` count the accepted shots with each change.
Three components of a Dirichlet distribution, divided by their sum, have the Dirichlet distribution of their parameters, independently of the fourth component.
Rejected shots therefore do not affect this posterior.

<a name="sec-figure-of-merit"></a>
## The figure of merit

For a preparation circuit, the calibrated figure of merit averages the excess cost of each Pauli type over the marginal residual-weight distribution of that type.
It then adds the contributions of the Pauli types:

```text
Φ = Σ_s Σ_m p_s(m) (c_s(m) - c_s(0)).
```

A Pauli type without a table contributes zero, so omit the table of a Pauli type for a consumer that ignores errors of that type.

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
   Calibrating a consumer built at the target noise avoids this approximation.

The standard errors cover the sampling of the calibration and of the histograms, propagated to first order.
They exclude the approximations above.
Every certain failure, whether beyond a table or in a cell with a sample count of zero, depends on the baseline, so the error of each baseline `f(0, g)` adds linearly across its uses before the independent contributions are added in quadrature.
A calibration supplies only marginal standard errors.
The calculation therefore omits covariances between excess cells and the pooled baseline, and any covariance among excess cells.
Its reported uncertainty is approximate when those terms matter.

An error of a cell or of the baseline moves the scores of all circuits that one calibration scores, so it largely cancels from the difference of two scores whose circuits have similar residual-weight distributions; the standard error of `ConsumerCalibration.get_excess_failure_probability_difference` keeps this cancellation.
The truncations of approximation 4 are a bias that no standard error includes.
Certain failures beyond a table or in an unsampled cell can only raise each score, apart from the statistical error of the baseline, but they can move a difference either way.
