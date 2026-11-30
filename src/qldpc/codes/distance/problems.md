# Exact answers to the package's problems

<a name="sec-scope"></a>
## Purpose and scope

This guide gives the arguments that the package's answers to its public problems are exact, wherever an answer rests on more than the correctness of a single search.
It is for contributors who change how a problem is set up, reduced to searches, or assigned a method.
It does not explain the searches themselves, or how the package estimates which method is faster.

## Distances

<a name="sec-choosing-a-method"></a>
### Choosing a method

Each problem's method type has its own `"auto"`; for the coset searches of `CosetLeaderSearch` and for counts, it takes the Brouwer-Zimmermann (BZ) method.
For each search that a distance function runs, `distances.py` takes:

1. brute force, if it examines at most `auto_brute_force_max_words` packed 64-bit integers;
2. otherwise BZ, for a search that excludes no nonzero word, as of a classical code, and for every search of a function that takes generators;
3. otherwise a connected-cluster search that may probe with a BZ search and switch to BZ, by the rule of `_auto.py`.

The choice keeps every result exact, and `cutoff` and `upper_bound` mean what they mean for each method.
The probe's upper bound `U` is the weight of a nontrivial word that it found, or the caller's upper bound if that is less, so a search capped at `U` returns the smaller of the distance and the caller's upper bound, as a search without the cap does.
A BZ search that replaces the connected-cluster search searches the same sectors, in the same order, with `U` as its upper bound, and takes nothing else from it.
The tuning of the probe changes only its family of information sets and their certificate, which no result depends on.

<a name="sec-one-sector"></a>
### Searching one sector of a CSS code

The distance of a CSS code is the smaller of the distances of its X and Z sectors.
If a qubit permutation swaps the row spaces of the X-type and Z-type gauge generators, it maps the nontrivial words of each sector onto those of the other without changing their weights, so the two sectors have the same distance.
`get_distance_css`, and `get_distance_pauli` on checks that generate a CSS group, then search only the X sector, with the same meaning of `cutoff` and `upper_bound`.
`_sector_maps.py` looks for such a permutation and can miss one, in which case the search covers both sectors.
Brute force never looks, so that it checks the other methods independently.

<a name="sec-vector-distance"></a>
### The distance of a vector from a code

The distance of a vector `v` from a binary classical code `C` is the least weight in the coset `v + C`.
A distance search whose only generator is `v`, and whose excluded words are those of `C`, searches the words spanned by `v` and `C` outside `C`, which over GF(2) are exactly the words of `v + C`.

## Coset leaders

<a name="sec-coset-leader-search"></a>
### The coset-leader search

`CosetLeaderSearch` weighs an error by its physical weight or by its CSS weight `max(|x|, |z|)`, for an error with X part `x` and Z part `z`.
In general, one search of the Pauli errors, modulo the stabilizers, answers a query.
On a CSS state, whose pure-X and pure-Z stabilizers generate its stabilizer group (exactly when their dimensions add up to `n`, since they meet only in the identity), two classical searches on `n` columns answer a query by CSS weight:

- The stabilizers add independent words of `C_X`, the X parts of the pure-X stabilizers, and `C_Z`, the Z parts of the pure-Z stabilizers, to `x` and `z`, so the smallest CSS weight with a given syndrome is the larger of the smallest weights in `x + C_X` and `z + C_Z`.
- The syndrome of `x` for a pure-Z stabilizer is the sum of the bits of the given syndrome for the given stabilizers whose product it is, and likewise for `z`.
- `get_min_weights` searches the Z part of an error only if its X part is within `max_weight`, with the weight of the X part as the floor of that search.

## Counts

<a name="sec-macwilliams"></a>
### The MacWilliams method

For a stabilizer code on `n` qubits with checks `H_X` and `H_Z`, `method="macwilliams"` of [_counting/macwilliams.py](_counting/macwilliams.py) counts from the weight distributions `A_X` of `row(H_X)` and `A_Z` of `row(H_Z)`.
The nontrivial X logicals are the words of `ker(H_Z)` outside `row(H_X)`.
Since `ker(H_Z)` is the dual of `row(H_Z)`, the MacWilliams identity ([References](#sec-references)) gives their number of weight `w`:

$$
N_X(w) = 2^{-\mathrm{rank}(H_Z)} \sum_j K_w(j)\,A_Z(j) - A_X(w),
$$

where the [binary Krawtchouk polynomial](https://en.wikipedia.org/wiki/Kravchuk_polynomials) `K_w(j)` is the sum of `(-1)^(x·y)` over the words `x` of weight `w`, for any `y` of weight `j`.
The Z counts exchange X and Z.
Since `|K_w(j)| ≤ binom(n, w)` and `A_Z` sums to `2^r`, for `r = rank(H_Z)`, no term, partial sum, or divisor exceeds `2^r binom(n, w)` in magnitude, so the counts are exact in signed 64-bit integers at every weight `w` with `2^r binom(n, w) < 2^63`.

<a name="sec-references"></a>
## References

- J. MacWilliams, "A theorem on the distribution of weights in a systematic code," *Bell System Technical Journal* 42(1), 79-94, 1963 ([doi:10.1002/j.1538-7305.1963.tb04003.x](https://doi.org/10.1002/j.1538-7305.1963.tb04003.x)): the MacWilliams identity of [The MacWilliams method](#sec-macwilliams).
