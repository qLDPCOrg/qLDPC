# How the package turns problems into searches

This guide is for contributors to the distance package.
It explains how the package answers each problem of [the grid](README.md#sec-grid): how `method="auto"` chooses the method of each search, how `CosetLeaderSearch` answers its queries with coset searches, and how the MacWilliams method counts logical operators.
[brouwer_zimmermann.md](brouwer_zimmermann.md) and [connected_cluster.md](connected_cluster.md) explain the searches themselves.

<a name="sec-choosing-a-method"></a>
## Choosing a method

Each problem's method type has its own `"auto"`, which chooses among that problem's methods.
For the coset searches of `CosetLeaderSearch` and for counts, `"auto"` takes the Brouwer-Zimmermann (BZ) method (`coset_leaders.py` and `logical_counts.py`).
For distances, `distances.py` chooses a method for each search that a distance function runs.
The rule aims to avoid a very slow method, not to find the fastest, and uses no fitted thresholds.

1. Brute force runs if it examines at most `auto_brute_force_max_words` packed 64-bit integers.
   Unlike that of the other methods, its cost is known before it runs.
2. Otherwise, a search of binary words that excludes no nonzero word, as for a classical code, takes the BZ method, and so does every search of a function that takes generators, since it has no checks.
3. Every other search, as of a quantum code or of the faults of a circuit, runs the search by cost of `_auto.py`.
   It advances a connected-cluster search for a witness, a nontrivial word, one weight limit at a time, as [From a search to the distance](connected_cluster.md#sec-search-to-distance) describes.
   It counts work in BZ candidate/set evaluations ([The stopping certificate](brouwer_zimmermann.md#sec-stopping-certificate) in `brouwer_zimmermann.md`), a state being `connected_cluster_state_evaluations` of them.
   The expected work of a limit is the work that the search has spent plus the predicted work of that limit.
   - In its free phase, the search runs on until the expected work of its next limit exceeds `auto_free_work`, and its result is the answer if it finishes first.
     Below that, fixed costs that the estimates leave out, such as setup, dominate the costs that a switch would compare.
     A first limit that `cutoff` raises has no prediction, which counts as `2**62 - 1` states ([Symmetries](connected_cluster.md#sec-symmetries) and [Threads](connected_cluster.md#sec-threads) in `connected_cluster.md`), so such a limit ends the free phase at once.
   - A probe then runs a BZ search by whole layers within `auto_probe_work`.
     If the probe finishes, its result is the answer.
     Otherwise, its shared upper bound `U`, the weight of a nontrivial word that it has found or the caller's upper bound if that is less, caps the connected-cluster search, which then stops once its lower bounds reach `U`.
   - Before each limit whose expected work exceeds `auto_free_work`, starting with the limit that ended the free phase, the search by cost may switch to a BZ search with the full tuning and the upper bound `U`.
     The level of a limit is the weight that it certifies, one weight divisor above the limit ("Weight divisor" in [From a search to the distance](connected_cluster.md#sec-search-to-distance)).
     The search switches if its spent and projected work to certify the level of its next limit exceeds the estimated work of BZ.
     Otherwise, it switches if its spent and projected work to reach `U` exceeds that of BZ, but only while the search of its next limit grows faster per unit of weight than BZ's would at the level of that limit.
     The growth test is needed only there, since the projection to `U` extrapolates that growth over every limit below `U`.
     The search can switch only once the search of its next limit has a growth, which takes two limits without a witness, so a search with a cutoff runs through the cutoff and one more limit first, and with a cutoff within about two weight divisors of the distance it may never switch.

The choice keeps every result exact, and `cutoff` and `upper_bound` mean what they mean for each method: `U` is the weight of a nontrivial word or the caller's upper bound, and a BZ search that replaces the connected-cluster search searches the same sectors, in the same order, and takes nothing from it but `U`.
The tuning of the probe changes only its family of information sets and their certificate, which no result depends on.

The estimates are crude.
The connected-cluster search predicts the states of a limit from those of the last two limits ([Symmetries](connected_cluster.md#sec-symmetries) in `connected_cluster.md`), and later extrapolates the growth of its states per unit of weight.
The cost model of `_auto.py` estimates the work of BZ from the rank `r` and width `n` of each basis alone, for a family that covers the columns evenly and scans one search basis.
No family certifies more than such a family ([The certificate of an automorphism family](brouwer_zimmermann.md#sec-automorphism-certificate) in `brouwer_zimmermann.md`), and a family of several search bases scans more supports, so the model can count too little work; but it leaves out completion tables, so it can overestimate a hard BZ search.
The projection to `U` counts half of the states of the limit at weight `U`, which a search with `U` as its upper bound never reaches, so it overestimates the connected-cluster work.
These two overestimates push the choice in opposite directions, so a refinement that removes one should remove the other.

<a name="sec-refining-the-choice"></a>
### Refining the choice

The known ways for the rule to lose are these:

- A classical code whose checks are sparse enough for a connected-cluster search to be much faster takes BZ.
- A classical code of high relative distance whose space exceeds `auto_brute_force_max_words` takes BZ, which can be slower than enumerating it.
- A quantum code on which BZ is much faster pays for the connected-cluster search up to the switch, the probe, and the setup of a BZ search that starts again, since the switch discards the probe.
- A quantum code on which the connected-cluster search would win switches to BZ if the estimates make BZ look cheaper than it is, as when a basis has columns that its information sets cannot cover evenly.
  The comparison at the level of the next limit does not ask for faster growth, so such an estimate alone can make it switch.
- A search with a cutoff near the distance may never switch (see above).
  It then pays for the whole connected-cluster search unless its probe finishes.

A refinement must read from a search only what is the same on any number of threads, as [Correctness requirements](brouwer_zimmermann_code.md#sec-requirements) in `brouwer_zimmermann_code.md` and [Correctness requirements](connected_cluster.md#sec-requirements) in `connected_cluster.md` require ("Decide only from what a layer leaves the same on any number of threads" in the first).
To check a refinement, record its choice and its predicted cost for each code before you time it, and then time it on codes other than those it was designed on, against each method alone.
A refinement should never make a choice that is much slower, in absolute time, than the one it replaces.

<a name="sec-one-sector"></a>
### Searching one sector of a CSS code

The distance of a CSS code is the smaller of the distances of its X and Z sectors.
If a qubit permutation swaps the row spaces of the X-type and Z-type gauge generators, it maps the nontrivial words of each sector onto those of the other without changing their weights, so the two sectors have the same distance.
`get_distance_css`, and `get_distance_pauli` on checks that generate a CSS group, then search only the X sector, with the same meaning of `cutoff` and `upper_bound`.
`_sector_maps.py` looks for such a permutation and can miss one, in which case the search covers both sectors.
Brute force never looks, so that it checks the other methods independently.

<a name="sec-coset-leader-search"></a>
## The coset-leader search

`CosetLeaderSearch` answers each query, by physical weight or by CSS weight `max(|x|, |z|)` for an error with X part `x` and Z part `z`, with one or two coset searches, each over the cosets of a binary code.

- In general, one search of the Pauli errors, modulo the stabilizers, answers a query.
- On a CSS state, whose pure-X and pure-Z stabilizers generate its stabilizer group (exactly when their dimensions add up to `n`, since they meet only in the identity), two classical searches on `n` columns answer a query by CSS weight.
  The stabilizers add independent words of `C_X`, the X parts of the pure-X stabilizers, and `C_Z`, the Z parts of the pure-Z stabilizers, to the X part `x` and Z part `z` of an error, so its smallest CSS weight is the larger of the smallest weights in `x + C_X` and `z + C_Z`.
  The syndrome of `x` for a pure-Z stabilizer is the sum of the bits of the given syndrome for the given stabilizers whose product it is, and likewise for `z`.
  `get_min_weights` searches the Z part of an error only if its X part is within `max_weight`, with the weight of the X part as the floor of that search.

For a single query, a BZ search by CSS weight on a stabilizer state that is not CSS also looks for the errors `X_i Z_j`, which have CSS weight one.

With `method="connected_cluster"`, each `CosetLeaderSearch` builds its own coset searches, the connected-cluster coset searches of `_connected_cluster/coset.py` ([Vectors with a given syndrome](connected_cluster.md#sec-syndromes) in `connected_cluster.md`); their checks are the stabilizers for Pauli errors, the pure-Z stabilizers for X parts, and the pure-X stabilizers for Z parts.
`CosetLeaderSearch` runs the batch queries of these searches as it runs those of BZ searches, with the same maps of syndromes to X and Z parts and the same floors.

The table "Routes and the names that control them" of [Exact-search performance and tuning](../../../../docs/source/exact_search_tuning.rst) names the fields that configure the searches of `CosetLeaderSearch`.

<a name="sec-macwilliams"></a>
## The MacWilliams method

For a stabilizer code on `n` qubits with checks `H_X` and `H_Z`, `method="macwilliams"` of [_counting/macwilliams.py](_counting/macwilliams.py) counts from the weight distributions `A_X` of `row(H_X)` and `A_Z` of `row(H_Z)`.
The nontrivial X logicals are the words of `ker(H_Z)` outside `row(H_X)`.
Since `ker(H_Z)` is the dual of `row(H_Z)`, the MacWilliams identity ([References](#sec-references)) gives their number of weight `w`:

$$
N_X(w) = 2^{-\operatorname{rank}(H_Z)} \sum_j K_w(j)\,A_Z(j) - A_X(w),
$$

where the [binary Krawtchouk polynomial](https://en.wikipedia.org/wiki/Kravchuk_polynomials) `K_w(j)` is the sum of `(-1)^(x·y)` over the words `x` of weight `w`, for any `y` of weight `j`.
The Z counts exchange X and Z.
A Gray-code walk over the `2^r` words of a row space of rank `r` gives its distribution `A`, so the cost is exponential in the ranks of the checks rather than in the number of logical qubits.
Since `|K_w(j)| ≤ binom(n, w)` and `A` sums to `2^r`, no term, partial sum, or divisor exceeds `2^r binom(n, w)` in magnitude, so the counts are exact in signed 64-bit integers at every weight `w` with `2^r binom(n, w) < 2^63`.

<a name="sec-references"></a>
## References

- J. MacWilliams, "A theorem on the distribution of weights in a systematic code," *Bell System Technical Journal* 42(1), 79-94, 1963 ([doi:10.1002/j.1538-7305.1963.tb04003.x](https://doi.org/10.1002/j.1538-7305.1963.tb04003.x)): the MacWilliams identity of [The MacWilliams method](#sec-macwilliams).
