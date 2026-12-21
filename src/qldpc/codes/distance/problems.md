# Exact answers to the problems of the `distance` package

<a name="sec-scope"></a>
## Purpose and scope

The `distance` package answers four problems exactly:

- the distance of a code;
- the distance of a vector from a classical code;
- the lightest errors with a given syndrome;
- the number of logical operators of a given weight.

It reduces each to searches for light words, which [brouwer_zimmermann.md](brouwer_zimmermann.md) and [connected_cluster.md](connected_cluster.md) prove exact.
This guide argues that each reduction keeps the answer exact, and that the automatic choice of a method keeps the guarantees that every method gives, including those of an early exit and a weight limit.
It is for contributors who change how a problem is reduced to searches or which method solves it.

## The distance of a code

<a name="sec-choosing-a-method"></a>
### Choosing a method

For each search of a distance function, `method="auto"` runs brute force, the Brouwer-Zimmermann (BZ) method, or a connected-cluster search that may probe with a BZ search and switch to one (`DistanceMethod` says when, and [`_auto.py`](_auto.py) how).
The choice keeps the guarantees that every method gives, as `get_distance_from_generators` states them.
An input without nontrivial words gives `NO_DISTANCE` before any choice.
For any other input, let `d` be the distance, and let the cap `B` be `max_weight + 1`, or infinity if `max_weight` is not given.
Every method returns `min(d, B)`, unless it exits early.
An early exit returns the weight of a nontrivial word that the search found, which is at most `cutoff` but can exceed `d`.
The probe is a BZ search with the same `cutoff` and cap `B`, whose tuning changes only its family of information sets, so if it finishes, its result meets the same guarantees.
Otherwise, let `U` be the upper bound that the probe reports, which is at most `B`, and is either `B` or the weight of a nontrivial word that the probe found.
The connected-cluster search takes the cap `U` in place of `B`.
A BZ search that replaces it searches the same sectors with the cap `U`, and takes nothing else from the probe or the connected-cluster search.
Since no nontrivial word weighs less than `d`, `min(d, U) = min(d, B)`, so both searches return `min(d, B)` unless they exit early.
Since the probe did not exit early, and `max_weight` caps `cutoff`, `U` exceeds `cutoff`, so an early exit still returns the weight of a nontrivial word that the search found.

<a name="sec-one-sector"></a>
### Searching one sector of a CSS code

The distance of a CSS code is the smaller of the distances of its X and Z sectors.
If a qubit permutation swaps the row spaces of the X-type and Z-type gauge generators, it maps the nontrivial words of each sector onto those of the other without changing their weights, so the two sectors have the same distance.
`get_distance_css`, and `get_distance_pauli` on checks that generate a CSS group, then search only the X sector, with the same meaning of `cutoff` and `max_weight`.
[`_sector_maps.py`](_sector_maps.py) looks for such a permutation and can miss one, in which case the search covers both sectors.
Brute force never looks, so that it checks the other methods independently.

<a name="sec-vector-distance"></a>
## The distance of a vector from a classical code

For a vector `v` not in a binary classical code `C`, the distance of `v` from `C` is the least weight in the coset `v + C`.
A distance search whose only generator is `v`, and whose excluded words are those of `C`, searches the words spanned by `v` and `C` outside `C`, which over GF(2) are exactly the words of `v + C`.

<a name="sec-coset-leader-search"></a>
## The lightest errors with a given syndrome

`CosetLeaderSearch` weighs an error by its physical weight or by its CSS weight `max(|x|, |z|)`, for an error with X part `x` and Z part `z`.
On a CSS state, whose pure-X and pure-Z stabilizers generate its stabilizer group (exactly when their dimensions add up to `n`, since they meet only in the identity), two classical searches on `n` columns answer a query by CSS weight:

- Errors with the same syndrome differ by a stabilizer, which adds independent words of `C_X`, the X parts of the pure-X stabilizers, and `C_Z`, the Z parts of the pure-Z stabilizers, to `x` and `z`, so the smallest CSS weight with a given syndrome is the larger of the smallest weights in `x + C_X` and `z + C_Z`.
- A pure-Z stabilizer is a product of some of the given stabilizers, and the syndrome bit of `x` for it is the sum of the bits of the given syndrome for those stabilizers; likewise for `z`.
- `get_min_weights` searches the Z part of an error only if its X part is within `max_weight`, with the weight of the X part as the floor of that search, at or below which any word ends it, since a Z part no heavier than the X part leaves the CSS weight that of the X part, and an X part above `max_weight` already puts the error above it.

<a name="sec-macwilliams"></a>
## The number of logical operators of a given weight

For a CSS code on `n` qubits with checks `H_X` and `H_Z`, let `r = rank(H_Z)`.
`method="macwilliams"` of [_counting/macwilliams.py](_counting/macwilliams.py) counts from the weight distributions `A_X` of `row(H_X)` and `A_Z` of `row(H_Z)`.
The nontrivial X logicals are the words of `ker(H_Z)` outside `row(H_X)`.
Since `ker(H_Z)` is the dual of `row(H_Z)`, the MacWilliams identity ([References](#sec-references)) gives their number of weight `w`:

$$
N_X(w) = 2^{-r} \sum_j K_w(j)\,A_Z(j) - A_X(w),
$$

where the [binary Krawtchouk polynomial](https://en.wikipedia.org/wiki/Kravchuk_polynomials) `K_w(j)` is the sum of `(-1)^(x·y)` over the words `x` of weight `w`, for any `y` of weight `j`.
The Z counts exchange X and Z.
Since `|K_w(j)| ≤ binom(n, w)` and `A_Z` sums to `2^r`, no term, partial sum, or divisor exceeds `2^r binom(n, w)` in magnitude, so the counts are exact in signed 64-bit integers at every weight `w` with `2^r binom(n, w) < 2^63`.

<a name="sec-references"></a>
## References

- J. MacWilliams, "A theorem on the distribution of weights in a systematic code," *Bell System Technical Journal* 42(1), 79-94, 1963 ([doi:10.1002/j.1538-7305.1963.tb04003.x](https://doi.org/10.1002/j.1538-7305.1963.tb04003.x)): the MacWilliams identity of [The number of logical operators of a given weight](#sec-macwilliams).
