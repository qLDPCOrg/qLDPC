# Exact answers to the problems of the `distance` package

<a name="sec-scope"></a>
## Purpose and scope

The `distance` package answers four problems exactly:

- the distance of a code;
- the distance of a vector from a classical code;
- the lightest errors with a given syndrome;
- the number of logical operators of a given weight.

This guide explains how qLDPC reduces these problems to searches for light words or, for some counts, to weight distributions.
It shows why the reductions preserve the answers and why switching search methods preserves the guarantees for early exits and weight limits.
For the correctness of the searches themselves, see [brouwer_zimmermann.md](brouwer_zimmermann.md) and [connected_cluster.md](connected_cluster.md).

## The distance of a code

<a name="sec-choosing-a-method"></a>
### Choosing a method

The distance functions return `NO_DISTANCE` before choosing a method if there are no nontrivial words.
Otherwise, let `d` be the distance and `B` the cap: `max_weight + 1` if a limit is given, and infinity otherwise.
Every method returns `min(d, B)` unless it exits early (see `get_distance_from_generators`).
An early exit returns the weight of a nontrivial word, which can exceed `d` but cannot exceed the cutoff.
Here and below, the cutoff is `cutoff` capped at `max_weight` if given.

With `method="auto"`, a search can use brute force, the Brouwer-Zimmermann (BZ) method, or the connected-cluster method.
The last can run a short BZ search (a **probe**) and switch to BZ (`DistanceMethod` describes when, and [`_auto.py`](_auto.py) how).
The probe uses the same cutoff and cap `B`.
Its tuning changes only the choice of information sets, so a finished probe gives a valid answer.

An unfinished probe supplies a new cap `U`: either `B` itself or the weight of a nontrivial word no heavier than `B`.
The connected-cluster search continues with cap `U`.
If the search switches to BZ, it restarts on the same sectors and carries over only `U`.
Both searches preserve the original guarantees:

- The cap gives the same result because `min(d, U) = min(d, B)`: no nontrivial word weighs less than `d`.
- The cap cannot trigger an early exit by itself.
  Both `B` and `U` exceed the cutoff, since `max_weight` caps the cutoff and the probe did not exit early.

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
On a CSS state of `n` qubits, two classical searches on `n` columns suffice to minimize the CSS weight.
A state is CSS if its pure-X and pure-Z stabilizers generate the stabilizer group.
Since the two subgroups intersect only at the identity, this holds exactly when their dimensions sum to `n`.

Let `C_X` and `C_Z` be the X parts of the pure-X stabilizers and the Z parts of the pure-Z stabilizers, respectively.
Errors with a given syndrome differ by a stabilizer, so their parts range independently over `x + C_X` and `z + C_Z`.
The minimum CSS weight is therefore the larger of the two minimum weights.
To obtain the syndrome of `x` for a pure-Z stabilizer, express the stabilizer as a product of the given generators and sum the corresponding syndrome bits modulo two.
Exchange X and Z to obtain the syndrome of `z`.

`get_min_weights` searches the X part first.
If its minimum weight exceeds `max_weight`, so does the CSS weight.
Otherwise, that minimum is a floor for the Z search.
Any Z part at or below the floor ends the search: it attains the minimum CSS weight even if a lighter Z part exists.

<a name="sec-macwilliams"></a>
## The number of logical operators of a given weight

For a CSS stabilizer code on `n` qubits with commuting checks `H_X` and `H_Z`, let `r = rank(H_Z)`.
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
